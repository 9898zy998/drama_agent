"""模块 7：把 outline 划分到 E1-En（每集连续叙事 + 【信息差】），并做 Judge 面板迭代。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import (
    HOOK_SKILL_PATH,
    JUDGE_PASS_SCORE,
    REVERSAL_SKILL_PATH,
    STAGE_DIVISION,
    call_llm,
    episode_set_issues,
    scope_text,
    load_skill,
    normalize_markdown,
    run_judge_panel,
    split_episodes,
)
from modules.m01_plan import (
    DEFAULT_DIVISION_MODEL,
    DEFAULT_EPISODE_COUNT,
    DEFAULT_EPISODE_JUDGE_MODEL,
)
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import backstory_enabled, load_prompt, render_prompt

logger = logging.getLogger(__name__)

DIVISION_FILENAME = "division_E1-E10.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
OUTLINE_FILENAME = "outline_E1-E10.md"

PACING = os.environ.get("DIVISION_PACING") == "1"
WORKER_PROMPT = "stages/07_division_pacing.md" if PACING else "stages/07_division.md"
GENERAL_JUDGE_PROMPT = "judges/07_division_logic_pacing.md" if PACING else "judges/07_division_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
FORBIDDEN_FIELDS = ("【正文】", "【反转】", "【钩子】")
INFO_GAP_ITEMS = ("信息差互动", "钩子信息差")
HALF_LINE_ENDINGS = ("——", "…")
CLOSING_QUOTES = "”」』\"'"
CUT_MARK = "〔切点〕"
BEAT_TOLERANCE = 2.0
PARAGRAPH_END_BONUS = 1.5
TYPE_WEIGHTS = {"证据": 0.3, "收尾": 0.5, "展开": 2.0}
BEATS_VERSION = "v8"
BEATS_FILENAME = "division_beats.json"
BEATS_PROMPT = "stages/07_division_beats_pacing.md" if PACING else "stages/07_division_beats.md"


def _ends_half_line(body: str) -> bool:
    narrative = body.split("【信息差】", 1)[0].rstrip().rstrip(CLOSING_QUOTES).rstrip()
    return narrative.endswith(HALF_LINE_ENDINGS)


def _narrative_len(body: str) -> int:
    return len(re.sub(r"\s+", "", body.split("【信息差】", 1)[0]))


def _plain(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")


INTERLUDE_RE = re.compile(r"【(闪回|梦境)】.*?【\1结束】", re.S)
DREAM_RE = re.compile(r"【梦境】.*?【梦境结束】", re.S)


def protect_interludes(text: str) -> tuple[str, dict[str, str]]:
    """闪回、梦境块换成〔插叙N〕，避免划分改写后丢掉这段镜头。闪回关闭时不锁【闪回】。"""
    pattern = INTERLUDE_RE if backstory_enabled() else DREAM_RE
    blocks: dict[str, str] = {}

    def swap(m: re.Match[str]) -> str:
        token = f"〔插叙{len(blocks) + 1}〕"
        blocks[token] = m.group(0)
        return token

    return pattern.sub(swap, text), blocks


def restore_interludes(text: str, blocks: dict[str, str]) -> tuple[str, list[str]]:
    """换回原块，返回（换回后的文本，丢失或重复的占位符）。"""
    lost = [t for t in blocks if text.count(t) != 1]
    for token, block in blocks.items():
        text = text.replace(token, block)
    return text, lost


def interlude_issues(text: str, blocks: dict[str, str], opening_tokens: set[str]) -> list[str]:
    """占位符出现在【信息差】或标题里，不算演在了分集正文中。"""
    if not blocks:
        return []
    sections = {n: body.split("【信息差】", 1)[0] for n, body in split_episodes(text).items()}
    story = "".join(sections[n] for n in sorted(sections))
    issues = []
    for token in blocks:
        if story.count(token) != 1:
            issues.append(f"{token}须在正文里出现一次，不能只写进信息差或标题")
        elif token in opening_tokens and token not in sections.get(1, ""):
            issues.append(f"{token}交代开篇身份，必须留在第1集正文")
    if not issues and sorted(blocks, key=story.index) != list(blocks):
        issues.append("插叙顺序与大纲不符，按编号先后写回原位置")
    return issues


def count_beats(
    outline: str,
    events: list[dict[str, Any]],
    *,
    workspace: Path,
    model: str,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    """给大纲每一句数节拍（改变局面的一拍），过渡、重复、背景交代记 0。按大纲内容缓存在 workspace。

    「权重」是切集用的戏份，按 TYPE_WEIGHTS：证据拍、主角占上风后的收尾拍轻，能演成闪回或一场戏的「展开」重，交锋按节拍算。
    「可删」是同一场冲突里重复的证据回合，划分前从大纲里去掉；大纲最后一句和带插叙、人物视角标记的句子不删。
    """
    from modules.m06b_backstory import numbered_outline

    cache_path = workspace / BEATS_FILENAME
    key = hashlib.md5(((BEATS_VERSION if PACING else "") + outline).encode("utf-8")).hexdigest()
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("outline_hash") == key and len(cached.get("beats") or []) == len(events):
                return cached["beats"]
        except Exception:
            pass
    rows: dict[int, dict[str, Any]] = {}
    for _ in range(2):
        raw = call_llm(
            render_prompt(BEATS_PROMPT, OUTLINE=numbered_outline(outline, events).strip()),
            model,
            temperature,
            tag="division_beats",
        )
        data = _parse_json(raw)
        for row in data.get("句子") or []:
            if isinstance(row, dict):
                try:
                    rows[int(row.get("id"))] = row
                except (TypeError, ValueError):
                    continue
        if all(ev["id"] in rows for ev in events):
            break
    beats = []
    for ev in events:
        row = rows.get(ev["id"])
        try:
            n = max(0, min(3, int(row.get("节拍")))) if row else (1 if len(ev["text"]) > 30 else 0)
        except (TypeError, ValueError):
            n = 0
        kind = str((row or {}).get("类型") or "").strip()
        if kind == "展开":
            n = max(1, n)
        elif not n:
            kind = ""
        weight = n * TYPE_WEIGHTS.get(kind, 1.0)
        note = str((row or {}).get("说明") or "").strip()
        droppable = (
            bool((row or {}).get("可删") is True)
            and ev is not events[-1]
            and "【" not in ev["text"]
            and not re.search(r"认出|相认|误认|对上名字|核对姓名|确认身份", note)
        )
        beats.append({
            "id": ev["id"],
            "节拍": n,
            "类型": kind,
            "权重": round(weight, 2),
            "可删": droppable,
            "说明": note,
        })
    try:
        cache_path.write_text(
            json.dumps({"outline_hash": key, "beats": beats}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass
    return beats


def _parse_json(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def _weight(beat: dict[str, Any]) -> float:
    return float(beat.get("权重", beat["节拍"]))


def episode_target_text(beats: list[dict[str, Any]], episode_count: int) -> str:
    total = sum(_weight(b) for b in beats)
    per = total / max(1, episode_count)
    text = (
        f"大纲共 {total:g} 个节拍，{episode_count} 集平均每集约 {per:.1f} 个；"
        f"每集的节拍数与平均数相差不超过 {BEAT_TOLERANCE:g}。按节拍分，不按字数分：走路、靠近、看见这类过渡句再长也不算信息量。"
    )
    if PACING:
        text += (
            f"节拍按戏份算：出示证据的一拍算 {TYPE_WEIGHTS['证据']:g}，主角占上风后对手抵赖、认怂、交出东西的一拍算 {TYPE_WEIGHTS['收尾']:g}，"
            f"能演成闪回、人物视角或一场戏的过往和过程算 {TYPE_WEIGHTS['展开']:g}，要在这一集里真的演出来。"
        )
    return text


def _assign_events(episodes: dict[int, str], events: list[dict[str, Any]]) -> dict[int, int]:
    """把大纲每一句对到它被分进的那一集：取句子开头一段文字，在各集叙事里找。"""
    plains = {n: _plain(body.split("【信息差】", 1)[0]) for n, body in episodes.items()}
    owner: dict[int, int] = {}
    for ev in events:
        text = _plain(ev["text"])
        probe = text[:12] if len(text) >= 12 else text
        if len(probe) < 4:
            continue
        hits = [n for n, body in plains.items() if probe in body]
        if hits:
            owner[ev["id"]] = hits[0]
    return owner


def balance_issues(
    episodes: dict[int, str],
    episode_count: int,
    *,
    events: list[dict[str, Any]],
    beats: list[dict[str, Any]],
) -> tuple[list[str], dict[int, float]]:
    """按节拍查各集信息量：每集节拍数与目标相差不超过 BEAT_TOLERANCE；字数只拦极端情况。"""
    by_id = {b["id"]: b for b in beats}
    owner = _assign_events(episodes, events)
    per_episode: dict[int, float] = {n: 0.0 for n in range(1, episode_count + 1)}
    names: dict[int, list[str]] = {n: [] for n in per_episode}
    for eid, n in owner.items():
        if n in per_episode and by_id[eid]["节拍"]:
            per_episode[n] += _weight(by_id[eid])
            names[n].append(by_id[eid]["说明"] or "一拍")
    total = sum(_weight(b) for b in beats)
    matched = sum(per_episode.values())
    if not total or matched < total * 0.7:
        return [], per_episode
    mean = total / episode_count
    issues = []
    for n, count in per_episode.items():
        if count < mean - BEAT_TOLERANCE:
            donors = [m for m in (n - 1, n + 1) if m in per_episode and per_episode[m] > mean]
            hint = "；".join(
                f"E{m} 的{'最后' if m < n else '开头'}几拍（{'、'.join(names[m][-2:] if m < n else names[m][:2])}）"
                for m in donors
            ) or "相邻集的节拍"
            issues.append(f"E{n} 只有 {count:g} 个节拍（{'、'.join(names[n]) or '无'}），均值 {mean:.1f}；把 {hint} 挪进来")
        elif count > mean + BEAT_TOLERANCE:
            issues.append(
                f"E{n} 有 {count:g} 个节拍，均值 {mean:.1f}；把开头或结尾的一两拍（{'、'.join(names[n][:1] + names[n][-1:])}）挪到相邻集"
            )
    if PACING:
        return issues, per_episode
    lengths = {n: _narrative_len(episodes[n]) for n in per_episode if n in episodes}
    mean_len = sum(lengths.values()) / max(1, len(lengths))
    for n, size in lengths.items():
        if size < mean_len * 0.5:
            issues.append(f"E{n} 叙事只有 {size} 字，不到均值 {mean_len:.0f} 字的一半")
        elif size > mean_len * 1.6:
            issues.append(f"E{n} 叙事 {size} 字，超过均值 {mean_len:.0f} 字的 1.6 倍")
    return issues, per_episode


def half_line_issues(episodes: dict[int, str], episode_count: int) -> list[str]:
    """台词半句切是受限手法：每 5 集最多 1 集（至少允许 1 集），且不能相邻。"""
    cut = [n for n in range(1, episode_count + 1) if n in episodes and _ends_half_line(episodes[n])]
    limit = max(1, episode_count // 5)
    issues = []
    if len(cut) > limit:
        issues.append(
            f"集尾台词半句切用了 {len(cut)} 集（E{'、E'.join(map(str, cut))}），最多 {limit} 集；"
            "其余集尾改成完整动作、完整说出的台词或人物现身"
        )
    adjacent = [f"E{a}/E{b}" for a, b in zip(cut, cut[1:]) if b == a + 1]
    if adjacent:
        issues.append(f"相邻两集都用台词半句切：{'、'.join(adjacent)}")
    return issues


def flatten_outline(outline: str) -> str:
    """去掉 outline 的分段，段尾钩子句后标 CUT_MARK。

    分段是按集写的，留着会让划分照段落一段切一集，密度无法平铺；段尾句是写好的钩子，标出来供优先切。
    """
    lines = [line.strip() for line in outline.splitlines()]
    title = [line for line in lines if line.startswith("#")]
    paragraphs = [line for line in lines if line and not line.startswith("#")]
    body = "".join(p + CUT_MARK for p in paragraphs[:-1]) + "".join(paragraphs[-1:])
    return "\n\n".join([*title, body]) if body else outline


def balanced_cuts(
    outline: str,
    episode_count: int,
    events: list[dict[str, Any]],
    beats: list[dict[str, Any]],
) -> tuple[str, str]:
    """按节拍均分出参考切点，返回（只在参考切点后标 CUT_MARK 的大纲，逐集参考起止和节拍）。

    照段落或字数切，会把过渡句写满的集也当成信息量够。切点取离 k/n 节拍数最近的句尾；
    段落结尾是写好的钩子，离目标不超过 PARAGRAPH_END_BONUS 个节拍就切在段尾，其次本身是一拍的句子，不切在过渡句后。
    """
    if len(events) < episode_count:
        return flatten_outline(outline), ""
    counts = [_weight(b) for b in beats]
    total = sum(counts) or len(events)
    if not sum(counts):
        counts = [1] * len(events)
    per = total / episode_count
    ends, acc = [], 0
    for c in counts:
        acc += c
        ends.append(acc)
    cuts: list[int] = []
    for k in range(1, episode_count):
        target = k * per
        lo = (cuts[-1] + 1) if cuts else 0
        hi = len(events) - (episode_count - k) - 1
        options = range(lo, hi + 1)
        if not options:
            break

        def score(i: int) -> float:
            return abs(ends[i] - target) - (PARAGRAPH_END_BONUS if events[i]["last"] else 0) - (0.2 if counts[i] else 0)

        cuts.append(min(options, key=score))
    cut_set = set(cuts)

    title = [line.strip() for line in outline.splitlines() if line.strip().startswith("#")]
    starts = [0] + [c + 1 for c in cuts]
    stops = cuts + [len(events) - 1]
    if PACING:
        body = "\n\n".join(
            f"### E{n} 素材\n" + "".join(ev["text"] for ev in events[a : b + 1])
            for n, (a, b) in enumerate(zip(starts, stops), 1)
        )
    else:
        body = "".join(ev["text"] + (CUT_MARK if i in cut_set else "") for i, ev in enumerate(events))
    marked = "\n\n".join([*title, body])

    lines = []
    for n, (a, b) in enumerate(zip(starts, stops), 1):
        names = [
            ("展开：" if beats[i].get("类型") == "展开" else "") + beats[i]["说明"]
            for i in range(a, b + 1) if counts[i] and beats[i]["说明"]
        ]
        lines.append(
            f"- E{n}（{sum(counts[a : b + 1]):g} 个节拍：{'、'.join(names) or '无'}）："
            f"从「{events[a]['text'][:20]}」到「{events[b]['text'][-24:]}」"
        )
    if PACING:
        plan = (
            "大纲已经按下面的切分分成了「E1 素材」「E2 素材」……每集只写自己那一组素材；"
            "为了让集尾落在合格的钩子上，最多把下一组的第一句挪进本集，或把本组最后一句挪到下一集：\n"
            + "\n".join(lines)
        )
    else:
        plan = (
            "下面是按节拍均分算好的参考切分，大纲里的「〔切点〕」就标在这些位置。"
            f"为了让集尾落在合格的钩子上，每个切点可以前后挪一两句，但每集节拍数要保持在平均数 ±{BEAT_TOLERANCE:g} 以内：\n"
            + "\n".join(lines)
        )
    return marked, plan


def build_division_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    character_bible: str,
    story_plan: str,
    outline: str,
    previous_output: str = "",
    feedback: str = "",
    episode_target: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        EPISODE_TARGET=episode_target,
        SHORT_DRAMA_SOCIAL_RULES=load_prompt("common/short_drama_social_rules.md").strip(),
        DRAMA_QUALITY_RULES=load_prompt("common/drama_quality_rules.md").strip(),
        FIDELITY_RULES=load_prompt("common/fidelity_rules.md").strip(),
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        OUTLINE=outline.strip() or "（无 outline）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def check_division_structure(
    text: str, episode_count: int = DEFAULT_EPISODE_COUNT
) -> list[str]:
    """程序化硬检查：恰好 E1-En，每集有完整【信息差】、不按正文/反转/钩子分条，台词半句切不超限。"""
    episodes = split_episodes(text)
    issues = episode_set_issues(episodes, episode_count)
    for n in range(1, episode_count + 1):
        body = episodes.get(n)
        if body is None:
            continue
        if "【信息差】" not in body:
            issues.append(f"E{n} 缺少【信息差】字段")
        else:
            missing = [item for item in INFO_GAP_ITEMS if item not in body]
            if missing:
                issues.append(f"E{n} 的【信息差】缺少：{'、'.join(missing)}")
        forbidden = [f for f in FORBIDDEN_FIELDS if f in body]
        if forbidden:
            issues.append(f"E{n} 不得按正文/反转/钩子分条，出现了：{'、'.join(forbidden)}")
    issues.extend(half_line_issues(episodes, episode_count))
    return issues


def run_division(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_DIVISION_MODEL,
    judge_model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.1,
    judge_temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
    use_judge: bool = False,
) -> Path:
    """读 world_bible + character_bible + story_plan + outline → 逐集划分。use_judge=True 才跑评审面板。

    全部轮次都未通过时，保留结构合格且得分最高的一稿。
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    input_paths = {
        name: workspace / name
        for name in (
            CHARACTER_BIBLE_FILENAME,
            STORY_PLAN_FILENAME,
            OUTLINE_FILENAME,
        )
    }
    missing = [str(p) for p in input_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")
    texts = {name: p.read_text(encoding="utf-8") for name, p in input_paths.items()}
    world_bible = load_world_bible(workspace)
    out_path = workspace / DIVISION_FILENAME

    reversal_skill = load_skill(REVERSAL_SKILL_PATH)
    hook_skill = load_skill(HOOK_SKILL_PATH)
    from modules.m06b_backstory import is_opening, opening_events, split_events

    events = split_events(texts[OUTLINE_FILENAME])
    opening = opening_events(events) if is_opening(worldview, texts[STORY_PLAN_FILENAME]) else []
    beats = count_beats(texts[OUTLINE_FILENAME], events, workspace=workspace, model=model)
    dropped = [ev["text"] for ev, b in zip(events, beats) if b.get("可删")]
    if len(events) - len(dropped) >= episode_count:
        kept = [(ev, b) for ev, b in zip(events, beats) if not b.get("可删")]
        events, beats = [ev for ev, _ in kept], [b for _, b in kept]
    else:
        dropped = []
    logger.info("division dropped %s evidence sentences", len(dropped))
    story_plan = texts[STORY_PLAN_FILENAME]
    for text in dropped:
        story_plan = story_plan.replace(text, "")
    outline, cut_plan = balanced_cuts(texts[OUTLINE_FILENAME], episode_count, events, beats)
    source = f"### 批次大纲 {OUTLINE_FILENAME}\n{outline.strip()}"
    outline, interludes = protect_interludes(outline)

    episode_target = episode_target_text(beats, episode_count)
    if cut_plan:
        episode_target += "\n" + cut_plan + "\n"
    opening_tokens = set()
    if interludes:
        # 只读对照：模型需要知道插叙里谁已知道什么，否则会补第二次出场或写回旧台词。
        episode_target += "\n插叙内容仅供衔接，正文只写对应占位符，不再复述：\n"
        for token, block in interludes.items():
            episode_target += f"{token}：{block}\n"
        if opening:
            count = sum(ev["text"].startswith(("【闪回】", "【梦境】")) for ev in opening)
            opening_tokens = {t for t, block in list(interludes.items())[:count] if block.startswith("【闪回】")}
            if opening_tokens:
                episode_target += f"开场的{'、'.join(sorted(opening_tokens))}必须保留在第1集正文。\n"
    previous = ""
    feedback = ""
    best: dict[str, Any] | None = None
    final: dict[str, Any] | None = None

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = scope_text(build_division_worker_prompt(
            worldview=worldview,
            world_bible=world_bible,
            character_bible=texts[CHARACTER_BIBLE_FILENAME],
            story_plan=story_plan,
            outline=outline,
            previous_output=previous,
            feedback=feedback,
            episode_target=episode_target,
        ), episode_count)
        raw = call_llm(worker_prompt, model, temperature, tag="division")
        previous = normalize_markdown(raw, f"division_E1-E{episode_count}").replace(CUT_MARK, "")
        body, lost = restore_interludes(previous, interludes)

        interlude_errors = interlude_issues(previous, interludes, opening_tokens)
        interlude_errors.extend(f"{t}只能原样出现一次" for t in lost if previous.count(t) > 1)
        structure_issues = check_division_structure(body, episode_count) + interlude_errors
        if structure_issues:
            # 结构不合格时不调用 Judge，直接把硬检查问题作为反馈
            verdict: dict[str, Any] = {
                "done": False,
                "score": 0,
                "feedback": "结构检查未通过：" + "；".join(structure_issues),
            }
        elif use_judge:
            verdict = run_judge_panel(
                stage=STAGE_DIVISION,
                general_prompt=GENERAL_JUDGE_PROMPT,
                source=source,
                output=body,
                reversal_skill=reversal_skill,
                hook_skill=hook_skill,
                model=judge_model,
                temperature=judge_temperature,
                episode_count=episode_count,
            )
        else:
            verdict = {"done": True, "score": 0, "feedback": "", "judge": False}
        # 字数均衡不作为结构硬伤：照常让 Judge 打分，但不均衡的一轮不能通过。
        balance, beat_counts = (
            ([], {})
            if structure_issues
            else balance_issues(split_episodes(body), episode_count, events=events, beats=beats)
        )
        if balance:
            verdict["done"] = False
            verdict["feedback"] = (
                str(verdict.get("feedback") or "") + "\n\n各集信息量不均：\n" + "\n".join(f"- {x}" for x in balance)
            ).strip()
        logger.info(
            "division judge round=%s done=%s score=%s structure_issues=%s balance_issues=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(structure_issues),
            len(balance),
        )
        candidate = {
            "round": round_idx + 1,
            "body": body,
            "verdict": verdict,
            "structure_issues": structure_issues,
            "balance_issues": balance,
            "beat_counts": beat_counts,
        }
        if interlude_errors:
            feedback = verdict["feedback"]
            continue
        if best is None or (not structure_issues, -len(balance), verdict["score"]) > (
            not best["structure_issues"],
            -len(best["balance_issues"]),
            best["verdict"]["score"],
        ):
            best = candidate
        if verdict["done"] and (not use_judge or verdict["score"] > JUDGE_PASS_SCORE):
            final = candidate
            break
        feedback = verdict["feedback"]

    chosen = final or best
    if chosen is None:
        raise ValueError(f"分集未能保留大纲插叙：{feedback}")
    out_path.write_text(chosen["body"], encoding="utf-8")
    meta_path = workspace / "division_judge.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **chosen["verdict"],
                    "structure_issues": chosen["structure_issues"],
                    "balance_issues": chosen["balance_issues"],
                    "episode_beats": [round(chosen["beat_counts"].get(n, 0), 2) for n in range(1, episode_count + 1)],
                    "episode_lengths": [
                        _narrative_len(b) for _, b in sorted(split_episodes(chosen["body"]).items())
                    ],
                    "chosen_round": chosen["round"],
                    "dropped_sentences": dropped,
                    "passed": final is not None,
                    "model": model,
                    "judge_model": judge_model,
                    "output": str(out_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
