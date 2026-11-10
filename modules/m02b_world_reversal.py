"""模块 2b：问概述还能加什么，检索反转，打分后融进五个事件，写出新概述。

处境匹配每个处境最多留两条，再随机抽若干条。模型把候选改写进主线后，
先看这句的结果后文接不接得住，再按逻辑性和合理性打分。接不住的不入选。
同一处境不超过两条。入选不足五条时，按同一随机顺序再往后抽。
打分和检查都对照先提取的人物意图。入选后拼回主线整篇再查，删掉互相冲突的。
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

from modules.m01_plan import DEFAULT_WORLD_MODEL
from modules.m05b_retrieve_reversal import _embed, _load_embedder
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

LIBRARY_PATH = Path(
    "/data/flux/zhangruizhi/Agent数据集/反转dpo/dpo_reversal_chosen_aligned_v4_gemini.json"
)
INDEX_PATH = LIBRARY_PATH.with_name("dpo_reversal_bg_bge_m3.npz")

BASE_FILENAME = "world_bible.md"
ENRICHED_FILENAME = "world_bible_enriched.md"
QA_FILENAME = "world_reversal_qa.md"
META_FILENAME = "retrieval_world_reversal_meta.json"
PROMPT_PATH = "stages/02b_world_reversal.md"
SCORE_PROMPT_PATH = "stages/02b_world_reversal_score.md"
REPAIR_PROMPT_PATH = "stages/02b_world_reversal_repair.md"
CHECK_PROMPT_PATH = "stages/02b_world_reversal_check.md"
INTENT_PROMPT_PATH = "stages/02b_world_reversal_intent.md"
SET_CHECK_PROMPT_PATH = "stages/02b_world_reversal_set_check.md"
BACKGROUND_PROMPT_PATH = "stages/02b_world_reversal_background.md"

HIT_COUNT = 10
SITUATION_CAP = 2
RANDOM_COUNT = 6
SELECT_COUNT = 5
MIN_LOGIC = 80
MIN_FIT = 75
EXTRA_RANDOM_ROUNDS = 3
# 两句原句之间可以发生不止一件小事，但同一个空档最多插两处，且地点不同
ANCHOR_CAP = 2
# 同一个背景检索来的反转，最多入选这么多条
TAG_CAP = 2
MAX_BACKGROUNDS = 4
# 入选后整篇检查删掉冲突条目、再补选的轮数。最后一轮只删不补，补进来的没人查过。
SET_CHECK_ROUNDS = 2
# 背景向量高过这个值，视为同一部剧的前后段，只留更接近当前概述的一条
SAME_STORY_COS = 0.86

_SECTION_RE = re.compile(
    r"【已有背景】(.*?)【前置事件】(.*?)【结束边界】(.*)\s*\Z",
    re.S,
)
_SUMMARY_RE = re.compile(r"【新概述】\s*(.*)\Z", re.S)
_HEADING_RE = re.compile(r"^#+\s*[^\n]*\n+")


def world_bible_path(workspace_dir: str | Path) -> Path:
    """有补过事件的概述就用它，否则用模块 2 的原稿。"""
    workspace = Path(workspace_dir)
    enriched = workspace / ENRICHED_FILENAME
    if enriched.is_file():
        return enriched
    return workspace / BASE_FILENAME


def load_world_bible(workspace_dir: str | Path) -> str:
    path = world_bible_path(workspace_dir)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 world_bible：{path}")
    return path.read_text(encoding="utf-8")


def overview_body(markdown: str) -> str:
    """去掉标题，只留概述正文，供检索和改写。"""
    text = _HEADING_RE.sub("", (markdown or "").strip())
    return text.strip()


def _plain(text: str) -> str:
    return (text or "").replace("<<", "〈").replace(">>", "〉").strip()


def load_reversal_rows(path: Path = LIBRARY_PATH) -> list[dict[str, str]]:
    """读 DPO chosen。没有「已有背景」时用前置事件当背景。相同反转只留一条。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"反转 DPO 应为数组: {path}")
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        conversations = item.get("conversations")
        chosen = item.get("chosen")
        if not isinstance(conversations, list) or not conversations:
            continue
        if not isinstance(chosen, dict):
            continue
        prompt = str(conversations[0].get("value", ""))
        event = str(chosen.get("value", "")).strip()
        matched = _SECTION_RE.search(prompt)
        if not matched or not event:
            continue
        background = matched.group(1).strip() or matched.group(2).strip()
        if not background or event in seen:
            continue
        seen.add(event)
        rows.append({"背景": background, "反转事件": event})
    if not rows:
        raise ValueError(f"反转 DPO 中没有可用样本: {path}")
    return rows


def _library_digest(rows: list[dict[str, str]]) -> str:
    blob = "\n".join(row["背景"] + "\t" + row["反转事件"] for row in rows)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_ANCIENT = ("王府", "皇上", "公主", "丞相", "太子", "王妃", "侍卫", "朝堂", "嫁衣", "相府", "侯爷", "王爷")
_MODERN = ("公司", "医院", "酒店", "手机", "总裁", "警察", "集团", "董事", "秘书", "刑警", "董事会")
# 身份词只收设定本身。不把单独的「保护」算进去，避免凡是有人出手的故事都被当成护卫。
_FACETS: dict[str, tuple[str, ...]] = {
    "护卫": ("保镖", "贴身", "护卫", "护送"),
    "豪门": ("豪门", "千金", "董事", "集团", "家产", "董事长", "继承"),
    "黑道": ("黑帮", "黑道", "毒品", "杀手", "枪战", "暗杀"),
    "医护": ("医院", "医生", "护士", "手术"),
    "宫廷": ("王府", "皇上", "公主", "丞相", "太子", "王妃"),
    "警务": ("警察", "刑警", "派出所", "缉毒"),
}


def background_profile(text: str) -> tuple[str, set[str]]:
    """抽出时代和身份，用来对齐「都是言情、都是保镖」这种背景，而不是对齐整段情节。"""
    ancient = any(word in text for word in _ANCIENT)
    modern = any(word in text for word in _MODERN)
    if ancient and not modern:
        era = "古代"
    elif modern and not ancient:
        era = "现代"
    elif ancient and modern:
        era = "混"
    else:
        era = ""
    facets = {
        name
        for name, words in _FACETS.items()
        if any(word in text for word in words)
    }
    return era, facets


def _pick_diverse(order: list[int], emb: np.ndarray, k: int) -> list[int]:
    """按给定顺序取背景彼此不太像的样本，不够再按原顺序补满。"""
    picked: list[int] = []
    for idx in order:
        if any(float(emb[idx] @ emb[prev]) >= SAME_STORY_COS for prev in picked):
            continue
        picked.append(idx)
        if len(picked) >= k:
            return picked
    for idx in order:
        if idx in picked:
            continue
        picked.append(idx)
        if len(picked) >= k:
            break
    return picked


def _situation_level(text: str, situation: dict[str, Any]) -> int:
    if any(word in text for word in situation["strong"]):
        return 2
    if any(word in text for word in situation["weak"]) and any(
        word in text for word in situation["weak_with"]
    ):
        return 2
    return 0


def _situation_sentences(text: str, situation: dict[str, Any]) -> str:
    words = situation["strong"] + situation["weak"]
    parts = [
        part.strip()
        for part in re.findall(r"[^。！？\n]+[。！？]?", text or "")
        if part.strip() and any(word in part for word in words)
    ]
    return "。".join(parts)


def _hit(
    row: dict[str, str],
    idx: int,
    *,
    source: str,
    tag: str,
    score: float | None,
) -> dict[str, Any]:
    return {
        "候选": 0,
        "库序号": idx,
        "相似度": None if score is None else round(score, 4),
        "来源": source,
        "背景标签": tag,
        "概述背景": "",
        "背景": row["背景"],
        "反转事件": row["反转事件"],
        "改写": "",
        "有铺垫": False,
        "铺垫": "",
        "翻转": "",
        "机制": "",
        "地点": "",
        "漏洞": [],
        "新奇度": 0,
        "铺垫句号": 0,
        "铺垫句": -1,
        "重复": [],
        "接后文": False,
        "逻辑性": 0,
        "合理性": 0,
        "理由": "",
        "入选": False,
    }


def _retrieve_by_situation(
    rows: list[dict[str, str]],
    overview: str,
    situations: list[dict[str, Any]],
    *,
    cap: int,
) -> list[dict[str, Any]]:
    """每个处境最多取 cap 条。用反转事件里写这件事的句子和概述对齐。"""
    query_era, _ = background_profile(overview)
    queries = [_situation_sentences(overview, item) or overview for item in situations]
    candidates: list[list[tuple[int, int, str]]] = []
    doc_texts: list[str] = []
    for situation in situations:
        group: list[tuple[int, int, str]] = []
        for idx, row in enumerate(rows):
            era, _ = background_profile(row["背景"])
            if query_era in ("现代", "古代") and era not in (query_era, "", "混"):
                continue
            # 反转事件本身要在写这个处境。背景里提过一句、事件却是另一场戏的，不收。
            if _situation_level(row["反转事件"], situation) <= 0:
                continue
            snippet = _situation_sentences(row["反转事件"], situation) or row["反转事件"]
            group.append((2, idx, snippet))
            doc_texts.append(snippet)
        candidates.append(group)

    model, tokenizer, device = _load_embedder()
    vectors = _embed(model, tokenizer, device, queries + doc_texts)
    query_vectors = vectors[: len(queries)]
    cursor = len(queries)
    picked_rows: set[int] = set()
    hits: list[dict[str, Any]] = []

    for offset, (situation, group) in enumerate(zip(situations, candidates)):
        count = len(group)
        group_vectors = vectors[cursor : cursor + count]
        cursor += count
        scored = sorted(
            (
                (level, float(group_vectors[pos] @ query_vectors[offset]), idx, snippet)
                for pos, (level, idx, snippet) in enumerate(group)
                if idx not in picked_rows
            ),
            key=lambda item: (-item[0], -item[1]),
        )
        take = cap
        vector_of: dict[int, np.ndarray] = {}
        for pos, (_level, idx, _snippet) in enumerate(group):
            vector_of[idx] = group_vectors[pos]
        chosen: list[int] = []
        for _level, score, idx, _snippet in scored:
            if idx in picked_rows:
                continue
            if any(float(vector_of[idx] @ vector_of[prev]) >= SAME_STORY_COS for prev in chosen):
                continue
            chosen.append(idx)
            picked_rows.add(idx)
            hits.append(
                _hit(
                    rows[idx],
                    idx,
                    source=f"处境/{situation['name']}",
                    tag=situation["name"],
                    score=score,
                )
            )
            if len(chosen) >= take:
                break

    return hits


def _sample_random(
    rows: list[dict[str, str]],
    overview: str,
    exclude: set[int],
    n: int,
    *,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """同时代里随机抽反转，用来补处境检索挤在同一类上的空档。

    排除集必须在洗牌前固定。后补的轮次用 offset 取同一条随机序列的下一段，
    不能把已经抽中的序号再放进排除集，否则洗牌顺序会变。
    """
    query_era, _ = background_profile(overview)
    pool = []
    for idx, row in enumerate(rows):
        if idx in exclude or len(row["反转事件"]) < 40:
            continue
        era, _ = background_profile(row["背景"])
        if query_era in ("现代", "古代") and era not in (query_era, "", "混"):
            continue
        pool.append(idx)
    seed = int(hashlib.sha256(overview.encode("utf-8")).hexdigest()[:8], 16)
    random.Random(seed).shuffle(pool)
    return [
        _hit(rows[idx], idx, source="随机", tag="随机", score=None)
        for idx in pool[offset : offset + n]
    ]


def _rank_by_background(
    rows: list[dict[str, str]], scores: np.ndarray, overview: str
) -> tuple[list[tuple[int, set[str]]], str]:
    """同时代优先，身份重合多的排前面，重合数相同再用向量相似度。"""
    query_era, query_facets = background_profile(overview)
    label = "、".join(part for part in (query_era, *sorted(query_facets)) if part) or "未识别"

    def collect(min_overlap: int, filter_era: bool) -> list[tuple[int, int, float, set[str]]]:
        found = []
        for idx, row in enumerate(rows):
            era, facets = background_profile(row["背景"])
            if filter_era and query_era in ("现代", "古代") and era not in (query_era, "", "混"):
                continue
            overlap = query_facets & facets
            if len(overlap) < min_overlap:
                continue
            found.append((len(overlap), idx, float(scores[idx]), overlap))
        found.sort(key=lambda item: (-item[0], -item[2]))
        return found

    min_overlap = 2 if len(query_facets) >= 2 else 1
    ranked = collect(min_overlap, True)
    if len(ranked) < HIT_COUNT:
        ranked = collect(1 if query_facets else 0, True)
    if len(ranked) < HIT_COUNT:
        ranked = collect(0, False)
    return [(idx, overlap) for _, idx, _, overlap in ranked], label


def retrieve_similar(
    overview: str,
    *,
    library_path: Path = LIBRARY_PATH,
    index_path: Path = INDEX_PATH,
    k: int = HIT_COUNT,
    backgrounds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按模型列出的背景检索；一个背景都没对上库里的事件时，退回按整段概述的向量检索。"""
    rows = load_reversal_rows(library_path)
    label = "、".join(item["name"] for item in backgrounds or [])
    if backgrounds:
        hits = _retrieve_by_situation(rows, overview, backgrounds, cap=SITUATION_CAP)
        if hits:
            hits.extend(
                _sample_random(rows, overview, {hit["库序号"] for hit in hits}, RANDOM_COUNT)
            )
            for rank, hit in enumerate(hits, start=1):
                hit["候选"] = rank
                hit["概述背景"] = label
            return hits

    digest = _library_digest(rows)
    emb = None
    if index_path.is_file():
        cached = np.load(index_path, allow_pickle=False)
        meta = json.loads(str(cached["meta"]))
        if meta.get("digest") == digest and int(cached["emb"].shape[0]) == len(rows):
            emb = cached["emb"]

    model, tokenizer, device = _load_embedder()
    if emb is None:
        emb = _embed(model, tokenizer, device, [row["背景"] for row in rows])
        index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            index_path,
            emb=emb,
            meta=np.array(json.dumps({"digest": digest, "count": len(rows)}, ensure_ascii=False)),
        )
        logger.info("概述反转索引已写入 %s （%s 条）", index_path, len(rows))
    query = _embed(model, tokenizer, device, [overview.strip()])[0]
    scores = emb @ query
    ranked, profile_label = _rank_by_background(rows, scores, overview)
    label = label or profile_label
    order = [idx for idx, _ in ranked]
    overlap_of = {idx: overlap for idx, overlap in ranked}
    hits = []
    for rank, idx in enumerate(_pick_diverse(order, emb, k), start=1):
        row = rows[idx]
        tags = "、".join(sorted(overlap_of.get(idx, set()))) or "题材相近"
        hit = _hit(row, idx, source="处境", tag=tags, score=float(scores[idx]))
        hit["候选"] = rank
        hit["概述背景"] = label
        hits.append(hit)
    hits.extend(_sample_random(rows, overview, {hit["库序号"] for hit in hits}, RANDOM_COUNT))
    for rank, hit in enumerate(hits, start=1):
        hit["候选"] = rank
    return hits


def frozen_sentences(overview: str) -> str:
    """原稿里已经写完的句子，新概述必须原样保留。"""
    parts = re.findall(r"[^。！？\n]+[。！？]", overview or "")
    lines = [part.strip() for part in parts if part.strip()]
    if not lines:
        return "- （无）"
    return "\n".join(f"- {line}" for line in lines)


def _format_retrieval(
    hits: list[dict[str, Any]],
    *,
    background_limit: int | None = None,
    with_score: bool = False,
) -> str:
    if not hits:
        return "（未检索到反转）"
    blocks = []
    for hit in hits:
        background = hit["背景"]
        if background_limit is not None:
            background = background[:background_limit]
        head = f"### 候选{hit['候选']}（来源：{hit.get('来源') or hit.get('背景标签', '')}"
        if hit.get("相似度") is not None:
            head += f"，相似度 {hit['相似度']}"
        if with_score:
            head += "，有铺垫" if hit.get("有铺垫") else "，没有铺垫"
            if hit.get("重复"):
                head += "，重复原稿"
            head += "，接后文" if hit.get("接后文") else "，接不上后文"
            head += f"，新奇度 {hit.get('新奇度', 0)}，逻辑性 {hit.get('逻辑性', 0)}，合理性 {hit.get('合理性', 0)}"
            head += "，入选" if hit.get("入选") else "，未入选"
        head += "）"
        lines = [
            head,
            f"- 背景：{_plain(background)}",
            f"- 反转事件：{_plain(hit['反转事件'])}",
        ]
        if with_score and hit.get("机制"):
            lines.append(f"- 机制：{_plain(hit['机制'])}")
        if with_score and hit.get("地点"):
            lines.append(f"- 地点：{_plain(hit['地点'])}")
        if with_score and int(hit.get("铺垫句", -1)) >= 0:
            lines.append(f"- 插入位置：第{int(hit['铺垫句']) + 1}句后面")
        if with_score and hit.get("铺垫"):
            lines.append(f"- 铺垫：{_plain(hit['铺垫'])}")
        if with_score and hit.get("翻转"):
            lines.append(f"- 翻转：{_plain(hit['翻转'])}")
        if with_score and hit.get("理由"):
            lines.append(f"- 评分理由：{_plain(hit['理由'])}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _format_selected(selected: list[dict[str, Any]], overview: str) -> str:
    sentences = _overview_sentences(overview)
    blocks = []
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        before = sentences[anchor] if 0 <= anchor < len(sentences) else ""
        blocks.append(
            f"### 候选{hit['候选']}（新奇度 {hit.get('新奇度', 0)}）\n"
            f"- 接在第{anchor + 1}句后面：{_plain(before)}\n"
            f"- 地点：{_plain(hit.get('地点', ''))}\n"
            f"- 铺垫：{_plain(hit['铺垫'])}\n"
            f"- 翻转：{_plain(hit['翻转'])}"
        )
    return "\n\n".join(blocks) or "（无）"


def _candidate_block(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(
            f"### 候选{hit['候选']}（{hit.get('来源', '')}）\n"
            f"- 反转事件：{_plain(hit['反转事件'])}"
        )
    return "\n\n".join(blocks)


def _clamp_score(value: Any) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, score))


_DOWN_RE = re.compile(
    r"被撞成重伤|撞成重伤|身负重伤|身受重伤|重伤垂危|重伤昏迷|不省人事|奄奄一息|被送医|无法行动|无法出场|下不了场|昏迷不醒|重伤|昏迷|离队|退出行动"
)
_AGENT_MARK = "为在借将把正已咬踹发现派带赶调看抱护"
_NAME_STOP = frozenset({"心腹", "助理", "秘书", "股东", "刑警", "黑帮", "杀手", "继母", "董事", "代理", "公司"})


def _story_names(overview: str) -> list[str]:
    """概述里会亲自行动、后文还要出场的人。"""
    found = re.findall(rf"([\u4e00-\u9fff]{{2,3}})(?=[{_AGENT_MARK}])", overview or "")
    names: list[str] = []
    for name in found:
        if name in _NAME_STOP or (overview or "").count(name) < 2 or name in names:
            continue
        names.append(name)
    names.sort(key=len, reverse=True)
    kept: list[str] = []
    for name in names:
        if any(name != other and name in other for other in kept):
            continue
        kept.append(name)
    return kept


def _downed_names(rewrite: str, names: list[str]) -> list[str]:
    """重伤、昏迷、离队落在哪个人身上。"""
    found: list[str] = []
    for matched in _DOWN_RE.finditer(rewrite or ""):
        before = rewrite[: matched.start()]
        after = rewrite[matched.end() : matched.end() + 6]
        nearest = ""
        pos = -1
        for name in names:
            here = before.rfind(name)
            if here > pos:
                pos, nearest = here, name
        if not nearest:
            for name in names:
                if name in after:
                    nearest = name
                    break
        if nearest and nearest not in found:
            found.append(nearest)
    return found


def _later_appearance_block(rewrite: str, overview: str) -> str:
    """后文还要这个人出场时，改写不能让他重伤或退出。"""
    names = _story_names(overview)
    blocked = [name for name in _downed_names(rewrite, names) if name in (overview or "")]
    if not blocked:
        return ""
    return f"{'、'.join(blocked)}在后文还要出场，不能写成重伤、昏迷或离场"


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "否", "0", "no", "")
    return bool(value)


def _apply_scores(hits: list[dict[str, Any]], raw: str) -> bool:
    from utils import extract_json_from_advice_file

    data = extract_json_from_advice_file(raw)
    items = data.get("候选") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return False
    by_id: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            by_id[int(item.get("id", item.get("候选")))] = item
        except (TypeError, ValueError):
            continue
    if not by_id:
        return False
    for hit in hits:
        item = by_id.get(int(hit["候选"]))
        if not item:
            continue
        _set_beats(hit, item)
        try:
            hit["铺垫句号"] = int(item.get("插入位置", item.get("铺垫句")))
        except (TypeError, ValueError):
            hit["铺垫句号"] = 0
        hit["机制"] = str(item.get("机制", "")).strip()
        hit["地点"] = str(item.get("地点", "")).strip()
        hit["逻辑性"] = _clamp_score(item.get("逻辑性"))
        hit["合理性"] = _clamp_score(item.get("合理性"))
        hit["新奇度"] = _clamp_score(item.get("新奇度"))
        hit["理由"] = str(item.get("理由", "")).strip()
        linked = item.get("接后文", item.get("衔接"))
        hit["接后文"] = _as_bool(linked)
        hit["重复动作"] = _as_bool(item.get("重复动作", False))
        if not hit["接后文"] or not hit["有铺垫"]:
            hit["逻辑性"] = min(hit["逻辑性"], MIN_LOGIC - 1)
    return any(hit["改写"] for hit in hits)


def _end_sentence(text: str) -> str:
    text = (text or "").strip()
    if text and text[-1] not in "。！？":
        text += "。"
    return text


def _set_beats(hit: dict[str, Any], item: dict[str, Any]) -> None:
    """两拍：同场新写的铺垫先让人信一个判断，翻转再把它推翻。插进概述的是两拍连写。"""
    setup = _end_sentence(str(item.get("铺垫", "")))
    turn = _end_sentence(str(item.get("翻转", item.get("改写", ""))))
    hit["铺垫"] = setup
    hit["翻转"] = turn
    hit["有铺垫"] = bool(setup and turn)
    hit["改写"] = setup + turn if setup and turn else turn


def _overview_sentences(overview: str) -> list[str]:
    return [part.strip() for part in re.findall(r"[^。！？\n]+[。！？]", overview or "") if part.strip()]


def _numbered_sentences(overview: str) -> str:
    return "\n".join(
        f"{idx}. {_plain(sentence)}"
        for idx, sentence in enumerate(_overview_sentences(overview), start=1)
    )


def assemble_summary(overview: str, selected: list[dict[str, Any]]) -> str:
    """原句一字不动，每条改写接在它的铺垫句后面。"""
    sentences = _overview_sentences(overview)
    after: dict[int, list[str]] = {}
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        text = str(hit.get("改写") or "").strip()
        if not text or not 0 <= anchor < len(sentences):
            continue
        if text[-1] not in "。！？":
            text += "。"
        after.setdefault(anchor, []).append(text)
    parts: list[str] = []
    for idx, sentence in enumerate(sentences):
        parts.append(sentence)
        parts.extend(after.get(idx, []))
    return "".join(parts)


def summary_problems(overview: str, summary: str, selected: list[dict[str, Any]]) -> list[str]:
    """检查原句是否原样按顺序保留，新句是否落在铺垫句和下一句原句之间。"""
    sentences = _overview_sentences(overview)
    problems: list[str] = []
    cursor = 0
    starts: list[int] = []
    for idx, sentence in enumerate(sentences, start=1):
        pos = summary.find(sentence, cursor)
        if pos < 0:
            problems.append(f"第{idx}句原句没有原样保留")
            return problems
        starts.append(pos)
        cursor = pos + len(sentence)
    ends = [start + len(sentence) for start, sentence in zip(starts, sentences)]
    names = _story_names(overview)
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        if not 0 <= anchor < len(sentences):
            continue
        gap_end = starts[anchor + 1] if anchor + 1 < len(sentences) else len(summary)
        gap = _strip_names(summary[ends[anchor] : gap_end], names)
        probe = _grams(_strip_names(str(hit.get("改写") or ""), names), 4)
        if probe and len(probe & _grams(gap, 4)) < len(probe) * 0.5:
            problems.append(f"候选{hit['候选']}没有接在第{anchor + 1}句后面")
    return problems


def _strip_names(text: str, names: list[str]) -> str:
    for name in names:
        text = text.replace(name, "")
    return re.sub(r"[，。、；：“”‘’！？「」\s]", "", text)


def _grams(text: str, size: int) -> set[str]:
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def _repeated_phrases(rewrite: str, sentences: list[str], anchor: int, names: list[str]) -> list[str]:
    """改写里照搬原稿的四字片段。铺垫句一处就算重复，别的句子要两处以上。"""
    probe = _grams(_strip_names(rewrite, names), 4)
    found: list[str] = []
    for idx, sentence in enumerate(sentences):
        shared = sorted(probe & _grams(_strip_names(sentence, names), 4))
        if idx == anchor or len(shared) >= 2:
            found.extend(item for item in shared if item not in found)
    return found


def _mark_repeats(hits: list[dict[str, Any]], overview: str) -> None:
    sentences = _overview_sentences(overview)
    names = _story_names(overview)
    for hit in hits:
        number = int(hit.get("铺垫句号") or 0)
        hit["铺垫句"] = number - 1 if 1 <= number <= len(sentences) else -1
        hit["重复"] = _repeated_phrases(str(hit.get("改写") or ""), sentences, hit["铺垫句"], names)
        if hit.get("重复动作") and not hit["重复"]:
            hit["重复"] = ["原句里已经做过的动作"]
        if sentences and hit["铺垫句"] == len(sentences) - 1:
            hit["接后文"] = False
            hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
            hit["理由"] = "接在结尾那句后面，会改掉原稿停住的地方"


def _usable(hit: dict[str, Any]) -> bool:
    return bool(
        hit.get("改写")
        and hit.get("有铺垫")
        and hit.get("接后文")
        and int(hit.get("逻辑性") or 0) >= MIN_LOGIC
        and int(hit.get("合理性") or 0) >= MIN_FIT
    )


def _repair_repeats(overview: str, hits: list[dict[str, Any]], *, model: str) -> None:
    """改写照搬了铺垫里的动作时，让模型去掉这些片段重写一次。还重复的不入选。"""
    _mark_repeats(hits, overview)
    todo = [hit for hit in hits if _usable(hit) and hit["重复"]]
    if not todo:
        return
    blocks = []
    for hit in todo:
        blocks.append(
            f"### 候选{hit['候选']}（插在第{int(hit.get('铺垫句', -1)) + 1}句后面）\n"
            f"- 机制：{_plain(hit.get('机制', ''))}\n"
            f"- 铺垫：{_plain(hit['铺垫'])}\n"
            f"- 翻转：{_plain(hit['翻转'])}\n"
            f"- 不能再出现：{'、'.join(hit['重复'])}"
        )
    prompt = render_prompt(
        REPAIR_PROMPT_PATH,
        OVERVIEW=_plain(overview),
        CANDIDATES="\n\n".join(blocks),
    )
    from utils import extract_json_from_advice_file

    data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.2))
    items = data.get("候选") if isinstance(data, dict) else None
    by_id: dict[int, dict[str, Any]] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            by_id[int(item.get("id", item.get("候选")))] = item
        except (TypeError, ValueError):
            continue
    for hit in todo:
        item = by_id.get(int(hit["候选"]))
        if item and str(item.get("翻转", "")).strip():
            _set_beats(hit, item)
            hit["重复动作"] = _as_bool(item.get("重复动作", False))
    _mark_repeats(hits, overview)
    for hit in hits:
        if hit["重复"]:
            hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
            hit["理由"] = f"改写照搬了原稿：{'、'.join(hit['重复'])}"


def _enforce_later_appearance(hits: list[dict[str, Any]], overview: str) -> None:
    for hit in hits:
        reason = _later_appearance_block(str(hit.get("改写") or ""), overview)
        if not reason:
            continue
        hit["接后文"] = False
        hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
        hit["理由"] = reason


def _parse_by_id(raw: str, key: str) -> dict[int, dict[str, Any]]:
    from utils import extract_json_from_advice_file

    data = extract_json_from_advice_file(raw)
    items = data.get(key) if isinstance(data, dict) else None
    by_id: dict[int, dict[str, Any]] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            by_id[int(item.get("id", item.get("候选")))] = item
        except (TypeError, ValueError):
            continue
    return by_id


def extract_backgrounds(overview: str, *, model: str) -> list[dict[str, Any]]:
    """让模型列出概述可能的背景和每个背景的检索词，检索按这些背景去反转库里找同类情节。"""
    from utils import extract_json_from_advice_file

    prompt = render_prompt(BACKGROUND_PROMPT_PATH, OVERVIEW=_plain(overview))
    try:
        data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.0))
    except Exception as exc:
        logger.warning("背景提取失败：%s", type(exc).__name__)
        data = {}
    items = data.get("背景") if isinstance(data, dict) else None
    backgrounds: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        name = _plain(str(item.get("名称", "")))
        words = item.get("检索词") or []
        if isinstance(words, str):
            words = re.split(r"[、，,\s]+", words)
        words = tuple(dict.fromkeys(w for w in (_plain(str(x)) for x in words) if len(w) >= 2))
        if not name or not words or name in seen:
            continue
        seen.add(name)
        backgrounds.append(
            {
                "name": name,
                "basis": _plain(str(item.get("依据", ""))),
                "strong": words,
                "weak": (),
                "weak_with": (),
            }
        )
        if len(backgrounds) >= MAX_BACKGROUNDS:
            break
    if not backgrounds:
        logger.warning("没有提取到概述背景，检索退回按整段概述的向量相似度")
    return backgrounds


def _format_backgrounds(backgrounds: list[dict[str, Any]]) -> str:
    if not backgrounds:
        return "（模型未列出背景，按整段概述的向量相似度检索）"
    return "\n".join(
        f"- {item['name']}：依据「{item['basis'] or '无'}」；检索词：{'、'.join(item['strong'])}"
        for item in backgrounds
    )


def extract_intents(overview: str, *, model: str) -> str:
    """主线里每个人的目标和不会做的事。打分和检查都拿它判断两拍里的动作像不像这个人。"""
    from utils import extract_json_from_advice_file

    prompt = render_prompt(INTENT_PROMPT_PATH, SENTENCES=_numbered_sentences(overview))
    data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.0))
    people = data.get("人物") if isinstance(data, dict) else None
    lines = []
    for person in people if isinstance(people, list) else []:
        if not isinstance(person, dict) or not str(person.get("名字", "")).strip():
            continue
        avoid = person.get("不会做") or []
        if isinstance(avoid, str):
            avoid = [avoid]
        lines.append(
            f"- {_plain(str(person['名字']))}：目标是{_plain(str(person.get('目标', '')))}；"
            f"手段是{_plain(str(person.get('手段', '')))}；"
            f"不会做：{'、'.join(_plain(str(x)) for x in avoid) or '无'}；"
            f"结尾前不知道：{_plain(str(person.get('结尾前不知道', '无')))}"
        )
    if not lines:
        logger.warning("人物意图没有提取到，打分时只看主线原句")
        return "（未提取到，按主线原句判断）"
    return "\n".join(lines)


def score_hits(
    overview: str,
    hits: list[dict[str, Any]],
    *,
    model: str,
    intents: str,
) -> list[dict[str, Any]]:
    """把每条反转改写进主线，再给改写后的逻辑性和合理性打分。"""
    prompt = render_prompt(
        SCORE_PROMPT_PATH,
        OVERVIEW=_plain(overview),
        INTENTS=intents,
        SENTENCES=_numbered_sentences(overview),
        CANDIDATES=_candidate_block(hits),
    )
    raw = _call_llm(prompt, model=model, temperature=0.2)
    if not _apply_scores(hits, raw) or not any(hit.get("有铺垫") for hit in hits):
        raw = _call_llm(
            prompt + "\n\n每条都要有「插入位置」「铺垫」「翻转」「新奇度」「接后文」。铺垫和翻转各写一句。请只输出 JSON。",
            model=model,
            temperature=0.2,
        )
        _apply_scores(hits, raw)
    _enforce_later_appearance(hits, overview)
    _repair_repeats(overview, hits, model=model)
    _enforce_later_appearance(hits, overview)
    _check_logic(overview, hits, model=model, intents=intents)
    return hits


def _check_logic(overview: str, hits: list[dict[str, Any]], *, model: str, intents: str) -> None:
    """写两拍的模型给自己打分偏宽。另起一次调用只找因果漏洞，逻辑性取两次里低的那个。"""
    todo = [hit for hit in hits if _usable(hit) and not hit.get("重复")]
    if not todo:
        return
    blocks = []
    for hit in todo:
        blocks.append(
            f"### 候选{hit['候选']}（插在第{int(hit['铺垫句']) + 1}句后面，地点：{_plain(hit.get('地点', ''))}）\n"
            f"- 铺垫：{_plain(hit['铺垫'])}\n"
            f"- 翻转：{_plain(hit['翻转'])}"
        )
    prompt = render_prompt(
        CHECK_PROMPT_PATH,
        INTENTS=intents,
        SENTENCES=_numbered_sentences(overview),
        CANDIDATES="\n\n".join(blocks),
    )
    by_id = _parse_by_id(_call_llm(prompt, model=model, temperature=0.0), "候选")
    for hit in todo:
        item = by_id.get(int(hit["候选"]))
        if not item:
            hit["逻辑性"] = min(int(hit["逻辑性"]), MIN_LOGIC - 1)
            hit["理由"] = "逻辑检查没有返回这条"
            continue
        holes = [str(x).strip() for x in item.get("漏洞") or [] if str(x).strip()]
        hit["漏洞"] = holes
        hit["逻辑性"] = min(int(hit["逻辑性"]), _clamp_score(item.get("逻辑性")))
        if holes:
            hit["理由"] = "逻辑检查：" + "；".join(holes)


def _limit_tag(hit: dict[str, Any], backgrounds: list[dict[str, Any]]) -> str:
    """随机抽到的句子如果其实在写某个背景，也算进这个背景的上限。"""
    tag = str(hit.get("背景标签") or "")
    if tag in {item["name"] for item in backgrounds}:
        return tag
    text = str(hit.get("改写") or "")
    for item in backgrounds:
        if _situation_level(text, item) > 0:
            return item["name"]
    return tag


def select_hits(
    hits: list[dict[str, Any]],
    k: int = SELECT_COUNT,
    backgrounds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """逻辑性、合理性只做门槛，过了门槛的按新奇度从高到低取。接不上后文的不拿来凑数。"""
    ranked = sorted(
        hits,
        key=lambda hit: (
            -int(hit.get("新奇度") or 0),
            -(hit["逻辑性"] + hit["合理性"]),
            -int(bool(hit["改写"])),
        ),
    )
    picked: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    places: dict[int, list[str]] = {}
    for hit in ranked:
        if not _usable(hit) or hit.get("重复"):
            continue
        anchor = int(hit.get("铺垫句", -1))
        if anchor < 0:
            continue
        used = places.get(anchor, [])
        place = str(hit.get("地点") or "")
        if len(used) >= ANCHOR_CAP or (used and (not place or place in used)):
            continue
        tag = _limit_tag(hit, backgrounds or [])
        cap = TAG_CAP if tag in {item["name"] for item in backgrounds or []} else k
        if counts.get(tag, 0) >= cap:
            continue
        picked.append(hit)
        places.setdefault(anchor, []).append(place)
        counts[tag] = counts.get(tag, 0) + 1
        if len(picked) >= k:
            break
    chosen = {id(hit) for hit in picked}
    for hit in hits:
        hit["入选"] = id(hit) in chosen
    return picked


def _marked_draft(overview: str, selected: list[dict[str, Any]]) -> str:
    sentences = _overview_sentences(overview)
    after: dict[int, list[str]] = {}
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        if 0 <= anchor < len(sentences):
            after.setdefault(anchor, []).append(
                f"【插入·候选{hit['候选']}】{_plain(hit['改写'])}【/插入】"
            )
    parts: list[str] = []
    for idx, sentence in enumerate(sentences):
        parts.append(_plain(sentence))
        parts.extend(after.get(idx, []))
    return "".join(parts)


def _check_set(
    overview: str,
    selected: list[dict[str, Any]],
    *,
    model: str,
    intents: str,
) -> list[tuple[dict[str, Any], str]]:
    """单条都过了检查，放在一起才看得出的冲突：同一物件两用、地点来回跳、时间倒回去。"""
    if not selected:
        return []
    prompt = render_prompt(
        SET_CHECK_PROMPT_PATH,
        INTENTS=intents,
        DRAFT=_marked_draft(overview, selected),
    )
    by_id = _parse_by_id(_call_llm(prompt, model=model, temperature=0.0), "删除")
    drops = []
    for hit in selected:
        item = by_id.get(int(hit["候选"]))
        if item is not None:
            drops.append((hit, str(item.get("原因", "")).strip() or "整篇检查认为和别的插入冲突"))
    return drops


def _drop(hit: dict[str, Any], reason: str) -> None:
    hit["入选"] = False
    hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
    hit["漏洞"] = [*hit.get("漏洞", []), reason]
    hit["理由"] = "整篇检查：" + reason


def check_selected(
    overview: str,
    hits: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    *,
    model: str,
    intents: str,
    backgrounds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """入选的几条拼回主线整篇查，删掉冲突的再补选，补进来的下一轮接着查。"""
    for round_index in range(SET_CHECK_ROUNDS + 1):
        drops = _check_set(overview, selected, model=model, intents=intents)
        if not drops:
            return selected
        for hit, reason in drops:
            logger.info("整篇检查删掉候选%s：%s", hit["候选"], reason)
            _drop(hit, reason)
        if round_index == SET_CHECK_ROUNDS:
            return [hit for hit in selected if hit.get("入选")]
        selected = select_hits(hits, backgrounds=backgrounds)
    return selected


def _split_output(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:markdown|md|text)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()
    matched = _SUMMARY_RE.search(raw)
    if not matched:
        return "", raw
    summary = matched.group(1).strip()
    answer = raw[: matched.start()].strip()
    answer = re.sub(r"^【回答】\s*", "", answer).strip()
    return answer, summary


def _normalize_summary(summary: str) -> str:
    text = _HEADING_RE.sub("", (summary or "").strip()).strip()
    if not text:
        raise RuntimeError("概述补事件失败：模型没有返回新概述")
    return f"# world_bible\n\n{text}\n"


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    _, text = code_lab(prompt, model=model_name, temperature=temperature)
    return (text or "").strip()


def _format_qa(
    overview: str,
    hits: list[dict[str, Any]],
    answer: str,
    summary: str,
    intents: str,
    backgrounds: list[dict[str, Any]] | None = None,
) -> str:
    profile = hits[0]["概述背景"] if hits else ""
    lines = [
        "# 概述补事件 QA",
        "",
        "## 问",
        "",
        "这个概述有什么可以增加的吗？",
        "",
        f"当前概述的背景：{profile}" if profile else "",
        "",
        overview.strip(),
        "",
        "## 概述背景（模型列出）",
        "",
        _format_backgrounds(backgrounds or []),
        "",
        "## 人物意图",
        "",
        intents,
        "",
        "## 候选与评分",
        "",
        _format_retrieval(hits, with_score=True),
        "",
        "## 答",
        "",
        answer.strip() or "（模型未单独写出五条事件，事件直接写在新概述里）",
        "",
        "## 新概述",
        "",
        summary.strip(),
        "",
    ]
    return "\n".join(lines)


def run_world_reversal(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_WORLD_MODEL,
    temperature: float = 0.3,
    library_path: Path = LIBRARY_PATH,
    index_path: Path = INDEX_PATH,
) -> Path:
    """读 world_bible.md → 检索相似背景反转 → 写入新概述和 QA。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    source_path = workspace / BASE_FILENAME
    if not source_path.is_file():
        raise FileNotFoundError(f"缺少 world_bible：{source_path}")

    overview = overview_body(source_path.read_text(encoding="utf-8"))
    if not overview:
        raise ValueError(f"world_bible 正文为空：{source_path}")

    backgrounds = extract_backgrounds(overview, model=model)
    hits = retrieve_similar(
        overview, library_path=library_path, index_path=index_path, backgrounds=backgrounds
    )
    rows = load_reversal_rows(library_path)
    situation_ids = {
        int(hit["库序号"])
        for hit in hits
        if str(hit.get("来源", "")).startswith("处境")
    }
    intents = extract_intents(overview, model=model)
    score_hits(overview, hits, model=model, intents=intents)
    selected = select_hits(hits, backgrounds=backgrounds)
    for round_index in range(1, EXTRA_RANDOM_ROUNDS + 1):
        if len(selected) >= SELECT_COUNT:
            break
        more = _sample_random(
            rows,
            overview,
            situation_ids,
            RANDOM_COUNT,
            offset=RANDOM_COUNT * round_index,
        )
        if not more:
            break
        hits.extend(more)
        for rank, hit in enumerate(hits, start=1):
            hit["候选"] = rank
        score_hits(overview, more, model=model, intents=intents)
        selected = select_hits(hits, backgrounds=backgrounds)
    selected = check_selected(
        overview, hits, selected, model=model, intents=intents, backgrounds=backgrounds
    )
    if not selected:
        raise RuntimeError("概述补事件失败：没有接得上后文的反转")
    selected.sort(key=lambda hit: int(hit.get("铺垫句", -1)))
    prompt = render_prompt(
        PROMPT_PATH,
        OVERVIEW=_plain(overview),
        FROZEN=frozen_sentences(overview),
        RETRIEVAL=_format_selected(selected, overview),
    )
    raw = _call_llm(prompt, model=model, temperature=temperature)
    answer, summary = _split_output(raw)
    problems = summary_problems(overview, summary, selected) if summary else ["没有输出新概述"]
    if problems:
        raw = _call_llm(
            prompt
            + "\n\n上次的新概述有这些问题："
            + "；".join(problems)
            + "。原句一字不改、按原顺序保留；每条新事件只放在它的铺垫句后面、下一句原句前面。请只重写【回答】和【新概述】。",
            model=model,
            temperature=temperature,
        )
        answer, summary = _split_output(raw)
        problems = summary_problems(overview, summary, selected) if summary else ["没有输出新概述"]
    if problems:
        logger.warning("新概述位置不对，改为按铺垫句拼接：%s", "；".join(problems))
        summary = assemble_summary(overview, selected)
        answer = "\n".join(
            f"{idx}. {hit['改写']}（改编自候选{hit['候选']}）"
            for idx, hit in enumerate(selected, start=1)
        )
    body = _normalize_summary(summary)

    out_path = workspace / ENRICHED_FILENAME
    out_path.write_text(body, encoding="utf-8")
    qa_path = workspace / QA_FILENAME
    qa_path.write_text(
        _format_qa(overview, hits, answer, overview_body(body), intents, backgrounds),
        encoding="utf-8",
    )
    try:
        (workspace / META_FILENAME).write_text(
            json.dumps(
                {
                    "概述字数": len(overview),
                    "新概述字数": len(overview_body(body)),
                    "人物意图": intents,
                    "概述背景": [
                        {"名称": b["name"], "依据": b["basis"], "检索词": list(b["strong"])}
                        for b in backgrounds
                    ],
                    "候选": [
                        {
                            "候选": hit["候选"],
                            "来源": hit.get("来源", ""),
                            "相似度": hit.get("相似度"),
                            "背景标签": hit.get("背景标签", ""),
                            "有铺垫": bool(hit.get("有铺垫")),
                            "机制": hit.get("机制", ""),
                            "地点": hit.get("地点", ""),
                            "漏洞": hit.get("漏洞", []),
                            "新奇度": hit.get("新奇度", 0),
                            "铺垫句": hit.get("铺垫句", -1),
                            "重复": hit.get("重复", []),
                            "接后文": bool(hit.get("接后文")),
                            "逻辑性": hit.get("逻辑性", 0),
                            "合理性": hit.get("合理性", 0),
                            "入选": bool(hit.get("入选")),
                            "事件开头": hit["反转事件"][:40],
                        }
                        for hit in hits
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        logger.warning("概述反转检索 meta 写入失败", exc_info=True)
    logger.info("概述补事件完成：候选 %s 条，新概述 %s 字", len(hits), len(overview_body(body)))
    return out_path
