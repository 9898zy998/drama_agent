"""模块 4：基于 world_bible + character_bible 生成 story_plan，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_STORY_PLAN_JUDGE_MODEL, DEFAULT_STORY_PLAN_MODEL
from modules.m02a_tone_card import load_tone_card
from modules.m02b_world_reversal import load_world_bible, overview_body
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

STORY_PLAN_FILENAME = "story_plan.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
RETRIEVAL_EMOTION_FILENAME = "retrieval_emotion.md"
WORKER_PROMPT = "stages/04_story_plan.md"
JUDGE_PROMPT = "judges/04_story_plan_logic.md"
WORKER_PROMPT_NOEMO = "stages/04_story_plan_noemo.md"
JUDGE_PROMPT_NOEMO = "judges/04_story_plan_logic_noemo.md"
WORLD_CLAIMS_PROMPT = "stages/04_world_claims.md"
CLAIM_JUDGE_PROMPT = "judges/04_story_plan_claims.md"
CLAIM_REPAIR_PROMPT = "stages/04_story_plan_claim_repair.md"
WORLD_CLAIMS_FILENAME = "world_claims.md"
STATE_LEDGER_PROMPT = "stages/04_state_ledger.md"
STATE_JUDGE_PROMPT = "judges/04_state_continuity.md"
STATE_REPAIR_PROMPT = "stages/04_state_repair.md"
STATE_LEDGER_FILENAME = "state_ledger.md"
FLASHBACK_TIME_UNSTATED = "闪回，时点未写明"
TIME_MARKERS = (
    "次日清晨",
    "清晨六点",
    "半小时前",
    "数日前",
    "数日后",
    "大白天",
    "晨光初现",
    "晨光",
    "夜色",
    "今晚",
    "昨夜",
    "隔日",
    "次日",
    "今日",
    "今天",
    "刚才",
    "当晚",
    "深夜",
    "清晨",
)
PLACE_MARKERS = (
    "唯一的逃生通道",
    "唯一逃生通道",
    "二楼茶水间",
    "酒店门前",
    "酒店包厢",
    "走向宅门",
    "宅门",
    "二楼",
    "下楼",
    "侧门",
    "酒店",
)
OBJECT_MARKERS = (
    "反扣在床头柜",
    "偷拍照片",
    "定亲玉镯",
    "西装衣襟",
    "平板电脑",
    "铁棍",
    "骑装",
    "反锁",
    "拧开",
    "反扣",
)
INJURY_MARKERS = (
    "刮破手臂",
    "刮伤的手腕",
    "巴掌",
    "拳头",
    "手臂",
    "手腕",
)
DONE_MARKERS = (
    "夺过车钥匙",
    "抓起车钥匙",
    "画作均已就位",
    "全部叫停",
    "就可以停",
    "按倒在地",
    "单膝跪地",
    "当面登记",
    "接过手帕",
    "按上手印",
)
KNOWN_MARKERS = (
    "未及谋面",
    "正经女朋友",
    "暂不公开",
    "先收着点",
    "女朋友",
    "九球",
    "黑八",
)
FACT_MARKERS = (
    ("时间", TIME_MARKERS),
    ("地点", PLACE_MARKERS),
    ("物件", OBJECT_MARKERS),
    ("伤处", INJURY_MARKERS),
    ("已做", DONE_MARKERS),
    ("已知", KNOWN_MARKERS),
)
STATE_KINDS = ("时间", "地点", "物件", "伤处", "已做", "已知")
STATE_KIND_ALIASES = {
    "道具": "物件",
    "已经做过的事": "已做",
    "已知信息": "已知",
    "当时已经知道的信息": "已知",
}

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 80
DEFAULT_EPISODE_START = 1
DEFAULT_EPISODE_END = 10


_RANGE_RE = re.compile(r"第\s*(\d+)\s*[-－~～至到]\s*(\d+)\s*集")


def parse_episode_range(worldview: str, default: tuple[int, int] | None = None) -> tuple[int, int]:
    """从世界观原文首部解析集数范围，如「# 炽爱危局 第1-10集」→ (1, 10)。

    只看前 5 行；解析失败返回 default（默认 (1, 10)）。
    """
    fallback = default or (DEFAULT_EPISODE_START, DEFAULT_EPISODE_END)
    head = "\n".join((worldview or "").strip().splitlines()[:5])
    m = _RANGE_RE.search(head)
    if not m:
        return fallback
    start, end = int(m.group(1)), int(m.group(2))
    if start < 1 or end < start:
        return fallback
    return start, end


def format_episode_range(start: int, end: int) -> str:
    """生成写进 prompt 的集数范围说明，worker 与 judge 共用。"""
    count = end - start + 1
    return (
        f"第 {start} 集至第 {end} 集，共 {count} 集。"
        f"必须恰好输出 {count} 个节点，一集一个，标题从「### 第{start}集」到「### 第{end}集」。"
    )


_TYPE_LINE = re.compile(r"(?m)^-\s*类型：\s*(.+?)\s*$")
_SEPARATE_GENRES = (
    ("身份隐藏", ("马甲", "身份隐藏", "隐藏身份", "假身份", "假千金")),
    ("悬疑权谋", ("悬疑", "权谋", "权斗")),
    ("复仇逆袭", ("复仇", "逆袭")),
)
_GENRE_POLICY = {
    "复仇逆袭": (
        "本批主类型是复仇、逆袭。允许双方连续几集不同场，各自推进冲突。"
        "每一集必须改变双方的博弈局势，不要求男女主同场。"
        "主角可以与同伴布局，对手可以与同伙加码；不能只靠隔空观察、赶路或重复嘲讽凑集。"
    ),
    "身份隐藏": (
        "本批主类型是马甲、身份隐藏。优先维护身份信息差，按表面身份行动，"
        "揭露前不得由旁人、巧遇或道具提前掉马。"
        "每一集必须改变双方的博弈局势，不要求男女主同场。"
    ),
    "悬疑权谋": (
        "本批主类型是悬疑、权谋。优先维护人物认知和调查进度，区分猜测与证实。"
        "每一集必须改变双方的博弈局势：线索、筹码、选择或阵营要有实质变化，不要求男女主同场。"
    ),
}


def story_genre(tone_card: str) -> str:
    """按调性卡主类型决定是否取消每集强制同场。甜宠、恋爱及其他类型返回空串。"""
    match = _TYPE_LINE.search(tone_card or "")
    if not match:
        return ""
    primary = re.split(r"\s*[+＋]\s*|次类型|（次）|\(次\)", match.group(1), maxsplit=1)[0]
    primary = re.sub(r"[（(]主[）)]", "", primary)
    for genre, keys in _SEPARATE_GENRES:
        if any(key in primary for key in keys):
            return genre
    return ""


def _genre_rules(genre: str, *, judge: bool) -> str:
    policy = _GENRE_POLICY.get(genre, "")
    if not policy:
        return ""
    text = f"\n\n## 本批题材\n{policy}\n"
    if judge:
        text += (
            "评审增加一项，claim 必须含「局势变化」，不可并进其他命题："
            "逐集写出这一集改变了双方的什么筹码、线索、选择、关系或调查进度。"
            "没有实质变化，或整集只有赶路、隔空观察、重复嘲讽，判为缺少关键条件，blocking=true。"
            "男女主这一集没有同场，不能据此阻断。\n"
        )
    return text


def build_story_plan_worker_prompt(
    *,
    world_bible: str,
    character_bible: str,
    retrieval_emotion: str = "",
    previous_output: str = "",
    feedback: str = "",
    use_emotion: bool = True,
    episode_range: str = "",
    genre: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT if use_emotion else WORKER_PROMPT_NOEMO,
        omit_sections=("copresence",) if genre in _GENRE_POLICY else (),
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        RETRIEVAL_EMOTION=retrieval_emotion.strip() or "（无 retrieval_emotion）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
        EPISODE_RANGE=episode_range.strip()
        or format_episode_range(DEFAULT_EPISODE_START, DEFAULT_EPISODE_END),
    ) + _genre_rules(genre, judge=False)


def build_story_plan_judge_prompt(
    *, source: str, output: str, use_emotion: bool = True, genre: str = "",
) -> str:
    return render_prompt(
        JUDGE_PROMPT if use_emotion else JUDGE_PROMPT_NOEMO,
        omit_sections=("copresence",) if genre in _GENRE_POLICY else (),
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
    ) + _genre_rules(genre, judge=True)


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_STORY_PLAN_MODEL).strip() or DEFAULT_STORY_PLAN_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("story_plan LLM failed: %s", type(exc).__name__)
        return ""


def _normalize_markdown(body: str, title: str = "story_plan") -> str:
    text = (body or "").strip()
    if not text:
        return f"# {title}\n\n生成失败：模型返回为空。"
    if not text.lstrip().startswith("#"):
        return f"# {title}\n\n{text}"
    return text


def _parse_judge_verdict(text: str, *, separate: bool = False) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    score_raw = data.get("score", 0)
    try:
        score = int(score_raw)
    except (TypeError, ValueError):
        score = 0
    done = bool(data.get("done")) and score > JUDGE_PASS_SCORE
    feedback = str(data.get("feedback", "") or "").strip()
    if not feedback and not done:
        feedback = "Judge 未返回有效 JSON，请按主线计划要求重写。"

    checks = data.get("checks", [])
    if not isinstance(checks, list):
        checks = []

    blocking = False
    boundary_checked = False
    required = {"场景跨集": False, "亲密越级": False, "集尾": False, "动作重复": False}
    if separate:
        required["局势变化"] = False
    for item in checks:
        if not isinstance(item, dict):
            continue
        if item.get("blocking"):
            blocking = True
        claim = str(item.get("claim", ""))
        if "结局边界" in claim:
            boundary_checked = True
        for key in required:
            if key in claim:
                required[key] = True
    missing = [key for key, seen in required.items() if not seen]
    if missing:
        blocking = True
        note = (
            f"缺少「{'」「'.join(missing)}」检查：逐集写出场景，同一场景最多 3 集；亲密动作不超过梗概写到的最亲密那一步；"
            "逐集判断「结果」是不是有新的东西进来；同一个动作不在两集里重复。"
        )
        if "局势变化" in missing:
            note += "逐集写出这一集改变了双方的什么筹码、线索、选择、关系或调查进度；男女主不同场不能单独作为阻断理由。"
        feedback = f"{note}\n{feedback}".strip() if feedback else note
    if not boundary_checked:
        blocking = True
        score = min(score, 40)
        note = (
            "结局边界未核验通过：详细梗概最后一个具体事件必须只在本段最后一集完成。"
            "若该事件已在更早集数完成，把它移到最后一集，删掉其后的结盟、入驻、摊牌，"
            "并把空档改成结局之前、不同角色在不同场景推进的剧情。"
        )
        feedback = f"{note}\n{feedback}".strip() if feedback else note
    elif blocking:
        score = min(score, 60)
    done = bool(data.get("done")) and score > JUDGE_PASS_SCORE and not blocking

    verdict = {
        "checks": checks,
        "done": done,
        "score": score,
        "feedback": feedback,
    }
    if separate:
        verdict["missing_checks"] = ["局势变化"] if "局势变化" in missing else []
    return verdict


def _episode_plan(story_plan: str) -> str:
    match = re.search(r"(?m)^##\s*逐集计划\s*\n([\s\S]*?)(?=^##\s+|\Z)", story_plan or "")
    return match.group(1).strip() if match else ""


_FIELD_MARK = re.compile(r"\*+|[-•]?(?:起因|行动|回应|结果)[:：]")


def _quote_in_text(text: str, quote: str, minimum: int) -> bool:
    """依据要从逐集计划里原样抄出。跨过「回应」「结果」等字段时，按句切开，每段都要原样出现。"""
    quote_norm = _FIELD_MARK.sub("", re.sub(r"\s+", "", quote or ""))
    text_norm = _FIELD_MARK.sub("", re.sub(r"\s+", "", text or ""))
    if len(quote_norm) < minimum:
        return False
    if quote_norm in text_norm:
        return True
    parts = [part for part in re.split(r"[。；;！？!?]", quote_norm) if part]
    return (
        len(parts) > 1
        and all(part in text_norm for part in parts)
        and any(len(part) >= minimum for part in parts)
    )


def extract_world_claims(overview: str, *, model: str, temperature: float = 0.0) -> list[dict[str, Any]]:
    """从详细梗概抽出原子主张，每条写清人物状态和事件。"""
    from utils import extract_json_from_advice_file

    body = overview_body(overview)
    if not body:
        return []
    raw = _call_llm(
        render_prompt(WORLD_CLAIMS_PROMPT, OVERVIEW=body),
        model=model,
        temperature=temperature,
    )
    try:
        data = extract_json_from_advice_file(raw)
    except Exception:
        data = {}
    items = data.get("主张") if isinstance(data, dict) else None
    claims: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        state = str(item.get("人物状态") or "").strip()
        event = str(item.get("事件") or "").strip()
        if len(state) < 4 or len(event) < 8:
            continue
        claims.append({"人物状态": state, "事件": event})
    for index, claim in enumerate(claims, 1):
        claim["id"] = index
    return claims


def format_world_claims(claims: list[dict[str, Any]]) -> str:
    lines = ["# 原子主张", ""]
    for claim in claims:
        lines.append(f"{claim['id']}. 人物状态：{claim['人物状态']}")
        lines.append(f"   事件：{claim['事件']}")
    return "\n".join(lines).strip() + "\n"


def claim_is_covered(mentioned: object, quote_ok: bool, contradiction: object) -> bool:
    """事件写上、依据是原文，且行动和主张不打架，才算这条主张已经对齐。"""
    return mentioned is True and quote_ok and contradiction is not True


def _append_world_claims(prompt: str, claims: list[dict[str, Any]]) -> str:
    if not claims:
        return prompt
    lines = "\n".join(
        f"{claim['id']}. 人物状态：{claim['人物状态']}。事件：{claim['事件']}"
        for claim in claims
    )
    return (
        prompt
        + "\n\n## 必须写进逐集计划的原子主张\n"
        + "下面每条都来自详细梗概。按时间并进某一集已有的起因、行动、回应或结果，"
        + "不能只写在进入状态、主线或文末总结里。"
        + "时间上连着、仍是同一场戏的几条，写进同一集的同一次行动，不按条数拆成连续多集，也不另开一集。"
        + "同一件事已经写过就不要再写一遍。"
        + "人物状态并进这件事所在的那一句：行动必须是当时做得到的，用到的信息必须在这一集或更早已经出现来源。"
        + "状态和行动对不上时，改这一集里接不上的句子，不要为了状态再加一场戏。只复述情绪、不推进这件事的句子不要加。\n"
        + lines
        + "\n"
    )


def check_world_claim_coverage(
    *,
    story_plan: str,
    claims: list[dict[str, Any]],
    model: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """核对每条概述主张是否写进逐集计划。事件和人物状态都要有原句依据。"""
    from utils import extract_json_from_advice_file

    if not claims:
        return {"missing": [], "hits": []}
    episode_plan = _episode_plan(story_plan)
    prompt = render_prompt(
        CLAIM_JUDGE_PROMPT,
        CLAIMS=format_world_claims(claims),
        OUTPUT=episode_plan or "（逐集计划为空）",
    )
    try:
        data = extract_json_from_advice_file(
            _call_llm(prompt, model=model, temperature=temperature)
        )
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    by_id: dict[int, dict[str, Any]] = {}
    for item in data.get("核对") or []:
        if not isinstance(item, dict):
            continue
        try:
            by_id[int(item.get("id"))] = item
        except (TypeError, ValueError):
            continue
    missing: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for claim in claims:
        item = by_id.get(int(claim["id"]), {})
        event_quote = str(item.get("事件依据") or "").strip()
        if claim_is_covered(
            item.get("提到"),
            _quote_in_text(episode_plan, event_quote, 8),
            item.get("矛盾"),
        ):
            hits.append({**claim, "事件依据": event_quote})
        else:
            missing.append(claim)
    return {"missing": missing, "hits": hits}


def _repair_missing_world_claims(
    story_plan: str,
    missing: list[dict[str, Any]],
    *,
    model: str,
    temperature: float,
    rules: str = "",
) -> str:
    if not missing:
        return story_plan
    listed = "\n".join(
        f"{claim['id']}. 人物状态：{claim['人物状态']}。事件：{claim['事件']}"
        for claim in missing
    )
    raw = _call_llm(
        render_prompt(CLAIM_REPAIR_PROMPT, STORY_PLAN=story_plan.strip(), MISSING=listed) + rules,
        model=model,
        temperature=temperature,
    )
    return _normalize_markdown(raw) if raw.strip() else story_plan


def judge_story_plan(
    *,
    source: str,
    output: str,
    model: str,
    temperature: float = 0.0,
    use_emotion: bool = True,
    claims: list[dict[str, Any]] | None = None,
    genre: str = "",
) -> dict[str, Any]:
    prompt = build_story_plan_judge_prompt(
        source=source, output=output, use_emotion=use_emotion, genre=genre,
    )
    raw = _call_llm(prompt, model=model, temperature=temperature)
    verdict = _parse_judge_verdict(raw, separate=bool(genre))
    if verdict.get("missing_checks"):
        # 漏检是评审输出的问题，不要直接要求 Worker 重写剧情。保留原有阻断项。
        missing = "、".join(verdict["missing_checks"])
        retry = _call_llm(
            prompt + f"\n上次缺少独立核验：{missing}。对同一份正文重新完整评审，每项单列。",
            model=model, temperature=temperature,
        )
        reviewed = _parse_judge_verdict(retry, separate=True)
        if not reviewed["missing_checks"]:
            blockers = [c for c in verdict["checks"] if isinstance(c, dict) and c.get("blocking")]
            if blockers:
                reviewed["checks"].extend(blockers)
                reviewed["done"] = False
                reviewed["score"] = min(reviewed["score"], 60)
                reviewed["feedback"] += "\n首次评审阻断：" + json.dumps(blockers, ensure_ascii=False)
            verdict = reviewed
    coverage = check_world_claim_coverage(
        story_plan=output,
        claims=claims or [],
        model=model,
        temperature=temperature,
    )
    return attach_claim_coverage(verdict, coverage)


def attach_claim_coverage(verdict: dict[str, Any], coverage: dict[str, Any]) -> dict[str, Any]:
    """记录主张覆盖。缺主张不改评审是否通过，也不写进打回反馈。"""
    verdict["missing_claims"] = list(coverage.get("missing") or [])
    verdict["claim_hits"] = len(coverage.get("hits") or [])
    return verdict


_FLASHBACK_BLOCK = re.compile(r"【闪回】([\s\S]*?)【闪回结束】")
_EPISODE_TIME = re.compile(r"^第\s*\d+\s*集$")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _quote_inside_flashback(text: str, quote: str) -> bool:
    """依据落在闪回标记里，这条状态属于闪回的时间点。"""
    quote_norm = _compact(quote)
    if len(quote_norm) < 8:
        return False
    return any(quote_norm in _compact(block) for block in _FLASHBACK_BLOCK.findall(text or ""))


def normalize_state_record(item: object, text: str) -> dict[str, Any] | None:
    """留下正文里抄得出的叙事事实。闪回里的时间点不用它所在这一集的现在。"""
    if not isinstance(item, dict):
        return None
    name = str(item.get("道具或地点") or item.get("对象") or "").strip()
    kind = str(item.get("种类") or "").strip()
    kind = STATE_KIND_ALIASES.get(kind, kind)
    state = str(item.get("状态") or "").strip()
    quote = str(item.get("依据") or "").strip()
    when = str(item.get("时间点") or "").strip()
    place = str(item.get("位置") or "").strip()
    if kind not in STATE_KINDS or not name or len(state) < 2:
        return None
    if not _quote_in_text(text, quote, 8):
        return None
    flash = _quote_inside_flashback(text, quote)
    if flash and (not when or _EPISODE_TIME.match(when)):
        when = FLASHBACK_TIME_UNSTATED
    if not flash and not when:
        when = place or "现在"
    return {
        "道具或地点": name,
        "种类": kind,
        "时间点": when,
        "闪回": flash,
        "位置": place,
        "状态": state,
        "依据": quote,
    }


def normalize_state_break(item: object, text: str) -> dict[str, Any] | None:
    """断开必须指回正文里的原句，并写明改哪一句。"""
    if not isinstance(item, dict):
        return None
    name = str(item.get("道具或地点") or item.get("对象") or "").strip()
    previous = str(item.get("上一条") or "").strip()
    following = str(item.get("下一条") or "").strip()
    where = str(item.get("改哪里") or "").strip()
    quote = str(item.get("依据") or "").strip()
    fix = str(item.get("改法") or "").strip()
    if not name or not where or not fix:
        return None
    if not all(_quote_in_text(text, part, 8) for part in (previous, following, quote)):
        return None
    return {
        "道具或地点": name,
        "上一条": previous,
        "下一条": following,
        "改哪里": where,
        "依据": quote,
        "改法": fix,
    }


def extract_state_ledger(text: str, *, model: str, temperature: float = 0.0) -> list[dict[str, Any]]:
    """从正文记下时间、地点、物件、伤处、已做之事和已知信息。闪回事实记在闪回自己的时间点。"""
    from utils import extract_json_from_advice_file

    body = (text or "").strip()
    if not body:
        return []
    raw = _call_llm(
        render_prompt(STATE_LEDGER_PROMPT, TEXT=body),
        model=model,
        temperature=temperature,
    )
    try:
        data = extract_json_from_advice_file(raw)
    except Exception:
        data = {}
    items = data.get("状态") if isinstance(data, dict) else None
    records = []
    for item in items if isinstance(items, list) else []:
        record = normalize_state_record(item, body)
        if record:
            records.append(record)
    return supplement_fact_records(body, records)


def _time_quote(text: str, start: int, end: int) -> str:
    """截出含时点的原句，至少 8 个字。"""
    left = start
    while left > 0 and text[left - 1] not in "。！？\n":
        left -= 1
    right = end
    while right < len(text) and text[right] not in "。！？\n":
        right += 1
    if right < len(text) and text[right] in "。！？":
        right += 1
    quote = text[left:right].strip()
    if len(re.sub(r"\s+", "", quote)) >= 8:
        return quote
    pad_left = max(0, start - 8)
    pad_right = min(len(text), end + 8)
    return text[pad_left:pad_right].strip()


def supplement_marker_records(
    text: str,
    records: list[dict[str, Any]],
    kind: str,
    markers: tuple[str, ...],
) -> list[dict[str, Any]]:
    """正文写出的关键事实如果没被记成对应种类，补一条。写进别的种类不算已经记下。"""
    body = text or ""
    extra = []
    occupied: list[tuple[int, int]] = []
    for marker in markers:
        start = 0
        while True:
            index = body.find(marker, start)
            if index < 0:
                break
            end = index + len(marker)
            start = end
            if any(index < stop and end > begin for begin, stop in occupied):
                continue
            quote = _time_quote(body, index, end)
            if not _quote_in_text(body, quote, 8):
                continue
            if _marker_already_recorded(records + extra, kind, marker, quote):
                occupied.append((index, end))
                continue
            record = normalize_state_record(
                {
                    "道具或地点": marker,
                    "种类": kind,
                    "时间点": marker if kind == "时间" else "",
                    "位置": "",
                    "状态": f"正文写明{marker}",
                    "依据": quote,
                },
                body,
            )
            if record:
                extra.append(record)
                occupied.append((index, end))
    return records + extra


def _marker_already_recorded(
    records: list[dict[str, Any]],
    kind: str,
    marker: str,
    quote: str,
) -> bool:
    """同一句里已经按这个词记下的同类事实，不再补一条。同句里的另一个词仍要补。"""
    marker_norm = _compact(marker)
    quote_norm = _compact(quote)
    for item in records:
        if item.get("种类") != kind:
            continue
        name = _compact(str(item.get("道具或地点") or ""))
        existing = _compact(str(item.get("依据") or ""))
        if marker_norm not in existing:
            continue
        if not (quote_norm in existing or existing in quote_norm):
            continue
        if name == marker_norm or marker_norm in name or name in marker_norm:
            return True
    return False


def supplement_time_records(text: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """正文写出的时点如果没被记成时间，补一条。地点或物件里夹带的时点不算已经记下。"""
    return supplement_marker_records(text, records, "时间", TIME_MARKERS)


def supplement_fact_records(text: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把正文里写死、却容易漏记的时间、地点、物件、伤处、已做和已知补进账本。"""
    updated = list(records)
    for kind, markers in FACT_MARKERS:
        updated = supplement_marker_records(text, updated, kind, markers)
    return updated


def format_state_ledger(
    records: list[dict[str, Any]],
    breaks: list[dict[str, Any]] | None = None,
    *,
    with_breaks: bool = True,
) -> str:
    lines = ["# 叙事事实", ""]
    if not records:
        lines.append("（没有记下叙事事实）")
    for index, item in enumerate(records, 1):
        flash = "；闪回" if item.get("闪回") else ""
        lines.append(
            f"{index}. {item['道具或地点']}（{item['种类']}）"
            f"｜时间点：{item['时间点']}{flash}｜位置：{item.get('位置', '')}"
        )
        lines.append(f"   状态：{item['状态']}")
        lines.append(f"   依据：{item['依据']}")
    if not with_breaks:
        return "\n".join(lines).strip() + "\n"
    lines.extend(["", "## 接不上、要改的地方", ""])
    if not breaks:
        lines.append("没有。")
    else:
        for item in breaks:
            lines.append(f"- {item['道具或地点']}｜改哪里：{item['改哪里']}")
            lines.append(f"  上一条：{item['上一条']}")
            lines.append(f"  下一条：{item['下一条']}")
            lines.append(f"  依据：{item['依据']}")
            lines.append(f"  改法：{item['改法']}")
    return "\n".join(lines).strip() + "\n"


def _format_state_breaks(breaks: list[dict[str, Any]]) -> str:
    lines = []
    for item in breaks:
        lines.append(
            f"- {item['道具或地点']}｜改哪里：{item['改哪里']}\n"
            f"  上一条：{item['上一条']}\n"
            f"  下一条：{item['下一条']}\n"
            f"  依据：{item['依据']}\n"
            f"  改法：{item['改法']}"
        )
    return "\n".join(lines)


def check_state_continuity(
    *,
    text: str,
    records: list[dict[str, Any]],
    model: str,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    """对照状态记录。接不上时指出要改的那一句。"""
    from utils import extract_json_from_advice_file

    body = (text or "").strip()
    if not body or not records:
        return []
    prompt = render_prompt(
        STATE_JUDGE_PROMPT,
        LEDGER=format_state_ledger(records, with_breaks=False),
        TEXT=body,
    )
    try:
        data = extract_json_from_advice_file(
            _call_llm(prompt, model=model, temperature=temperature)
        )
    except Exception:
        data = {}
    items = data.get("断开") if isinstance(data, dict) else None
    breaks = []
    for item in items if isinstance(items, list) else []:
        row = normalize_state_break(item, body)
        if row:
            breaks.append(row)
    return breaks


def repair_state_breaks(
    text: str,
    breaks: list[dict[str, Any]],
    *,
    model: str,
    temperature: float,
) -> str:
    """只改接不上的那一句。改完过短或为空时保留原文。"""
    if not breaks:
        return text
    raw = _call_llm(
        render_prompt(
            STATE_REPAIR_PROMPT,
            TEXT=text.strip(),
            BREAKS=_format_state_breaks(breaks),
        ),
        model=model,
        temperature=temperature,
    )
    revised = (raw or "").strip()
    if len(revised) < len(text.strip()) * 0.5:
        return text
    if text.lstrip().startswith("#") and not revised.lstrip().startswith("#"):
        revised = text.strip().splitlines()[0] + "\n\n" + revised
    return revised


def align_state(
    text: str,
    verdict: dict[str, Any],
    *,
    model: str,
    judge_model: str,
    temperature: float,
) -> tuple[str, dict[str, Any]]:
    """记下叙事事实，接不上就改指出的那一句，最多两轮。"""
    records = extract_state_ledger(text, model=judge_model)
    breaks = check_state_continuity(text=text, records=records, model=judge_model)
    updated = {**verdict, "state_records": records, "state_breaks": breaks}
    for _ in range(2):
        if not breaks:
            break
        revised = repair_state_breaks(text, breaks, model=model, temperature=temperature)
        if revised == text:
            break
        text = revised
        records = extract_state_ledger(text, model=judge_model)
        breaks = check_state_continuity(text=text, records=records, model=judge_model)
        updated = {
            **updated,
            "state_records": records,
            "state_breaks": breaks,
            "state_repair": True,
        }
        logger.info("state continuity repair breaks=%s", len(breaks))
    return text, updated


def realign_text_state(
    text_path: str | Path,
    ledger_path: str | Path,
    *,
    model: str,
    judge_model: str,
    temperature: float = 0.2,
) -> Path:
    """按当前正文核对叙事事实，接不上就改指出的那一句。"""
    out_path = Path(text_path)
    text = out_path.read_text(encoding="utf-8")
    revised, verdict = align_state(
        text,
        {},
        model=model,
        judge_model=judge_model,
        temperature=temperature,
    )
    if revised != text:
        out_path.write_text(revised, encoding="utf-8")
    Path(ledger_path).write_text(
        format_state_ledger(
            list(verdict.get("state_records") or []),
            list(verdict.get("state_breaks") or []),
        ),
        encoding="utf-8",
    )
    logger.info(
        "%s state realign records=%s breaks=%s",
        out_path.name,
        len(verdict.get("state_records") or []),
        len(verdict.get("state_breaks") or []),
    )
    return out_path


def realign_outline_state(
    workspace_dir: str | Path,
    *,
    model: str,
    judge_model: str,
    temperature: float = 0.2,
) -> Path:
    """边界裁剪和闪回之后，再按当前大纲核对叙事事实并改接不上的句子。"""
    workspace = Path(workspace_dir)
    return realign_text_state(
        workspace / "outline_E1-E10.md",
        workspace / "outline_state_ledger.md",
        model=model,
        judge_model=judge_model,
        temperature=temperature,
    )


MISSING_CLAIMS_HEADER = "逐集计划未写上的原子主张。"


def _missing_claims_feedback(missing: list[dict[str, Any]]) -> str:
    listed = "\n".join(f"- 人物状态：{item['人物状态']}。事件：{item['事件']}" for item in missing)
    return (
        f"\n\n{MISSING_CLAIMS_HEADER}并进时间对得上的那一集已有的行动或结果。"
        "已经写过的不要再写一遍。和这一集的行动对不上时，只改这一集里接不上的句子："
        "人要做得到，信息要有来源，同一件事只发生一次。"
        "不另开一集，不把同一场戏拆进更多集，不新编主张之外的事件：\n"
        + listed
    )


def run_story_plan(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_STORY_PLAN_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    use_emotion: bool = True,
    use_claims: bool = False,
    use_judge: bool = False,
    episode_start: int = DEFAULT_EPISODE_START,
    episode_end: int = DEFAULT_EPISODE_END,
) -> Path:
    """生成主线，并按开关决定是否读感情库、是否抽取和核对原子主张。

    use_emotion=False 不读 retrieval_emotion，改用 *_noemo prompt。
    use_claims=False 不抽原子主张，也不做主张核对和补写。
    use_judge=False 不做主线逻辑评审。原子主张的核对和补写仍由 use_claims 决定。
    episode_start/episode_end 指定本段集数范围，写进 worker 与 judge 的输入。
    调性卡主类型为复仇逆袭、身份隐藏或悬疑权谋时，取消每集强制同场。
    """
    episode_range = format_episode_range(int(episode_start), int(episode_end))
    workspace = Path(workspace_dir)
    genre = story_genre(load_tone_card(workspace))
    rules = _genre_rules(genre, judge=False)
    workspace.mkdir(parents=True, exist_ok=True)
    character_bible_path = workspace / CHARACTER_BIBLE_FILENAME
    emotion_path = workspace / RETRIEVAL_EMOTION_FILENAME
    out_path = workspace / STORY_PLAN_FILENAME

    if not character_bible_path.is_file():
        raise FileNotFoundError(f"缺少 character_bible：{character_bible_path}")

    world_bible = load_world_bible(workspace)
    character_bible = character_bible_path.read_text(encoding="utf-8")
    retrieval_emotion = (
        emotion_path.read_text(encoding="utf-8")
        if use_emotion and emotion_path.is_file()
        else ""
    )
    source = (
        f"## 集数范围\n\n{episode_range}\n\n"
        f"## world_bible\n\n{world_bible.strip()}\n\n"
        f"## character_bible\n\n{character_bible.strip()}"
    )
    if use_emotion:
        source += f"\n\n## retrieval_emotion\n\n{retrieval_emotion.strip() or '（无）'}"

    judge_model_name = (judge_model or model or DEFAULT_STORY_PLAN_MODEL).strip()
    claims: list[dict[str, Any]] = []
    if use_claims:
        claims = extract_world_claims(world_bible, model=model)
        if overview_body(world_bible) and not claims:
            claims = extract_world_claims(world_bible, model=model)
        if overview_body(world_bible) and not claims:
            raise RuntimeError("没有从详细梗概里抽出原子主张")
        (workspace / WORLD_CLAIMS_FILENAME).write_text(
            format_world_claims(claims), encoding="utf-8"
        )
        logger.info("story_plan world claims=%s", len(claims))
    previous = ""
    feedback = ""
    final_body = ""
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}
    best_key: tuple[int, int, int] | None = None

    attempts = max(1, int(max_retries)) if use_judge else 1
    for round_idx in range(attempts):
        worker_prompt = _append_world_claims(
            build_story_plan_worker_prompt(
                world_bible=world_bible,
                character_bible=character_bible,
                retrieval_emotion=retrieval_emotion,
                previous_output=previous,
                feedback=feedback,
                use_emotion=use_emotion,
                episode_range=episode_range,
                genre=genre,
            ),
            claims,
        )
        raw = _call_llm(worker_prompt, model=model, temperature=temperature)
        body = _normalize_markdown(raw)
        previous = body

        if not use_judge:
            coverage = check_world_claim_coverage(
                story_plan=body, claims=claims, model=judge_model_name
            ) if use_claims else {"missing": [], "hits": []}
            final_body = body
            last_verdict = {
                "done": True,
                "score": 0,
                "feedback": "",
                "judge": False,
                "missing_claims": coverage["missing"],
                "claim_hits": len(coverage["hits"]),
                "round": 1,
            }
            break
        verdict = judge_story_plan(
            source=source,
            output=body,
            model=judge_model_name,
            use_emotion=use_emotion,
            claims=claims,
            genre=genre,
        )
        missing_n = len(verdict.get("missing_claims") or [])
        key = (int(verdict["done"]), int(verdict["score"]))
        if best_key is None or key > best_key:
            best_key = key
            final_body = body
            last_verdict = {**verdict, "round": round_idx + 1}
        logger.info(
            "story_plan judge round=%s done=%s score=%s missing=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            missing_n,
        )
        if verdict["done"]:
            break
        feedback = verdict["feedback"]

    for _ in range(2):
        missing = list(last_verdict.get("missing_claims") or [])
        if not missing or not final_body:
            break
        final_body = _repair_missing_world_claims(
            final_body, missing, model=model, temperature=temperature, rules=rules,
        )
        coverage = check_world_claim_coverage(
            story_plan=final_body, claims=claims, model=judge_model_name
        )
        feedback_text = str(last_verdict.get("feedback") or "").split(MISSING_CLAIMS_HEADER)[0].strip()
        if coverage["missing"]:
            feedback_text = (feedback_text + _missing_claims_feedback(coverage["missing"])).strip()
        last_verdict = {
            **last_verdict,
            "feedback": feedback_text,
            "missing_claims": coverage["missing"],
            "claim_hits": len(coverage["hits"]),
            "claim_repair": True,
        }
        logger.info("story_plan claim repair missing=%s", len(coverage["missing"]))
        if coverage["missing"]:
            continue
        blocking = any(
            isinstance(item, dict) and item.get("blocking")
            for item in last_verdict.get("checks") or []
        )
        if not blocking and int(last_verdict.get("score") or 0) > JUDGE_PASS_SCORE:
            last_verdict["done"] = True
        break

    if use_claims and final_body and "生成失败" not in final_body[:80]:
        final_body, last_verdict = align_state(
            final_body,
            last_verdict,
            model=model,
            judge_model=judge_model_name,
            temperature=temperature,
        )
        (workspace / STATE_LEDGER_FILENAME).write_text(
            format_state_ledger(
                list(last_verdict.get("state_records") or []),
                list(last_verdict.get("state_breaks") or []),
            ),
            encoding="utf-8",
        )
        logger.info(
            "story_plan state records=%s breaks=%s",
            len(last_verdict.get("state_records") or []),
            len(last_verdict.get("state_breaks") or []),
        )

    out_path.write_text(final_body, encoding="utf-8")
    meta_path = workspace / "story_plan_judge.json"
    try:
        meta_path.write_text(
            json.dumps(last_verdict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    if use_emotion:
        from modules.m05_retrieve_emotion import check_emotion_landing

        try:
            check_emotion_landing(workspace, model=judge_model_name)
        except Exception as exc:
            logger.warning("素材落地检查失败: %s", type(exc).__name__)
    return out_path
