"""模块 2b：检索相似素材 → 按当前故事改写 → 再判断改写是否适合。

源机制只根据源素材提取并缓存，不受目标剧情影响。改写用这份机制作参考，
人物、物件和场面按当前概述重写。每个双人场先取最相似的 10 条，再随机抽 10 条，
逐条改写后只留最合理、最有逻辑的。没有通过核验的改写时，原样保留基础梗概。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from modules.m01_plan import DEFAULT_WORLD_MODEL
from modules.m05b_retrieve_reversal import _embed, _load_embedder
from prompt_loader import load_prompt, render_prompt, set_prompt_context

logger = logging.getLogger(__name__)

LIBRARY_PATH = Path(__file__).resolve().parents[1] / "event_response_tagged.json"
INDEX_PATH = LIBRARY_PATH.with_name("event_response_tagged_bge_m3.npz")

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
EVENT_PROMPT_PATH = "stages/02b_world_reversal_events.md"
SOURCE_PROMPT_PATH = "stages/02b_world_reversal_source.md"
MATCH_PROMPT_PATH = "stages/02b_world_reversal_match.md"
SOURCE_CACHE_FILENAME = "world_reversal_source_cache.json"
SOURCE_FIELDS = ("标签", "事件", "回应", "备注")
SOURCE_BATCH_SIZE = 4
MIN_COMPATIBILITY = 80
PIPELINE_VERSION = "event-response-v2"

HIT_COUNT = 40
SITUATION_CAP = 10
SIMILAR_PER_CLAIM = 10
RANDOM_PER_CLAIM = 10
# 调性卡写了误会时，每场另从台词误会条目里取的条数。
GAP_PER_CLAIM = 5
GAP_TAG = "台词误会"
_GAP_NARRATION = re.compile(r"误以为|以为|只当|误当|认定|误认为|当成|看成|听成|脑补")
SELECT_COUNT = 8
MIN_LOGIC = 90
MIN_FIT = 75
# 同一句原句只留一条。相邻两句可以同时留。
ANCHOR_CAP = 1
# 同一个局部处境只留一条。
TAG_CAP = 1
# 入选后整篇检查删掉冲突条目、再补选的轮数。最后一轮只删不补，补进来的没人查过。
SET_CHECK_ROUNDS = 2
_SUMMARY_RE = re.compile(r"【新概述】\s*(.*)\Z", re.S)
_HEADING_RE = re.compile(r"^#+\s*[^\n]*\n+")


def world_bible_path(workspace_dir: str | Path) -> Path:
    """有补过事件的概述就用它，否则用模块 2 的原稿。"""
    workspace = Path(workspace_dir)
    enriched = workspace / ENRICHED_FILENAME
    if enriched.is_file():
        meta_path = workspace / META_FILENAME
        base = workspace / BASE_FILENAME
        if meta_path.is_file() and base.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                source_digest = meta.get("基础梗概SHA256") if isinstance(meta, dict) else None
                if source_digest and source_digest != hashlib.sha256(base.read_text(encoding="utf-8").encode("utf-8")).hexdigest():
                    logger.warning("基础梗概已变化，忽略旧的 world_bible_enriched")
                    return base
            except (ValueError, OSError):
                logger.warning("扩写元数据不可读，使用基础梗概")
                return base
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


def load_reversal_rows(path: Path = LIBRARY_PATH) -> list[dict[str, Any]]:
    """读取标签版事件回应库；坏记录显式报错，避免悄悄漏召回。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"事件回应库必须是非空数组：{path}")
    rows = []
    seen = set()
    for number, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise ValueError(f"事件回应库第{number}条不是对象")
        source_id = item.get("id")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in seen:
            raise ValueError(f"事件回应库第{number}条 id 缺失或重复")
        for key in ("事件", "回应", "备注"):
            if not isinstance(item.get(key), str) or (key != "备注" and not item[key].strip()):
                raise ValueError(f"事件回应库 {source_id} 的{key}无效")
        tags = item.get("标签")
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag.strip() for tag in tags):
            raise ValueError(f"事件回应库 {source_id} 的标签无效")
        seen.add(source_id)
        context = {key: item[key] for key in SOURCE_FIELDS}
        rows.append({**context, "素材ID": source_id, "背景": item["事件"],
                     "源内容SHA256": hashlib.sha256(json.dumps(context, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()})
    return rows


def _library_digest(rows: list[dict[str, Any]]) -> str:
    from modules import m05b_retrieve_reversal as encoder
    blob = json.dumps({"version": PIPELINE_VERSION, "model": encoder.MODEL_PATH,
                       "max_length": encoder.MAX_LENGTH,
                       "texts": [(row["素材ID"], _retrieval_text(row)) for row in rows]},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _retrieval_text(row: dict[str, Any]) -> str:
    """只匹配回应发生前的处境；结果及迁移提醒留给适配阶段。台词误会条目另带双方各自的理解。"""
    tags = [tag for tag in row.get("标签", [])
            if tag.startswith(("关系：", "情境：", "触发：", "关系:", "情境:", "触发:"))]
    gap = [line.strip() for line in (row.get("备注") or "").splitlines()
           if line.strip().startswith(("误会：", "双方理解："))]
    return ("事件：" + row["事件"] + ("\n处境标签：" + "；".join(tags) if tags else "")
            + ("\n" + "\n".join(gap) if gap else ""))


def _is_gap_row(row: dict[str, Any]) -> bool:
    return GAP_TAG in row.get("标签", []) and "原台词" in (row.get("备注") or "")


def misunderstanding_frame(tone_card: str) -> str:
    """调性卡里的「误会写法」一段；写的是「无」或没有这一段时返回空串。"""
    match = re.search(r"^- 误会写法：[ \t]*(.*?)(?=^- [^\n]*：|\Z)", tone_card or "", re.M | re.S)
    text = match.group(1).strip() if match else ""
    return "" if not text or text.startswith("无") else text


def _gap_query(frame: str) -> str:
    """误会写法第 1 点写的是双方各自的认知和误会来源，作信息差检索的查询。"""
    first = re.search(r"^\s*1\.\s*(.+)$", frame, re.M)
    return (first.group(1) if first else frame.splitlines()[0]).strip()


def _encode_retrieval(texts: list[str], backend: str) -> np.ndarray:
    """BGE 为默认；显式 lexical 模式用于无本地模型的环境，不静默降级。"""
    if backend == "bge":
        model, tokenizer, device = _load_embedder()
        return _embed(model, tokenizer, device, texts)
    if backend != "lexical":
        raise ValueError(f"未知召回方式：{backend}")
    # 确定性的字符二元组 TF-IDF，固定维度限制本地内存；不是语义向量。
    vectors = np.zeros((len(texts), 4096), dtype=np.float32)
    for row, text in enumerate(texts):
        text = re.sub(r"[\W_]+", "", text.lower())
        for offset in range(max(0, len(text) - 1)):
            bucket = zlib.crc32(text[offset : offset + 2].encode("utf-8")) % vectors.shape[1]
            vectors[row, bucket] += 1
    nonzero = vectors > 0
    vectors[nonzero] = 1 + np.log(vectors[nonzero])
    vectors *= np.log((1 + len(texts)) / (1 + nonzero.sum(axis=0))) + 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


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
        "素材ID": row["素材ID"],
        "源内容SHA256": row["源内容SHA256"],
        "背景": row["背景"],
        **{key: row.get(key, "") for key in SOURCE_FIELDS},
        "源机制": {},
        "源机制有效": False,
        "适配通过": False,
        "适配度": 0,
        "适配位置": 0,
        "角色映射": [],
        "目标依据": [],
        "缺失前提": [],
        "拒绝原因": [],
        "核验通过": False,
        "核验": {},
        "改写": "",
        "有回应": False,
        "衔接": "",
        "回应展开": "",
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


def retrieve_similar(
    overview: str, *, library_path: Path = LIBRARY_PATH,
    index_path: Path = INDEX_PATH, k: int = HIT_COUNT,
    backgrounds: list[dict[str, Any]] | None = None, backend: str = "bge",
    per_situation: int | None = None, random_per_situation: int = 0, unique: bool = True,
    gap_query: str = "", gap_per_situation: int = 0,
) -> list[dict[str, Any]]:
    """每个局部处境先取最相似的若干条，再从其余条目里随机抽若干条。各场名额互不挤掉。
    给了 gap_query 时，每场再用「这一场＋双方各自的认知」从台词误会条目里取 gap_per_situation 条。"""
    if k <= 0:
        return []
    if backend not in ("bge", "lexical"):
        raise ValueError(f"未知召回方式：{backend}")
    rows = load_reversal_rows(library_path)
    if backgrounds is None:
        situations = [
            {"name": f"原句{i}", "query": sentence, "basis": sentence, "position": i}
            for i, sentence in enumerate(_overview_sentences(overview)[:-1], 1)
        ]
    else:
        situations = backgrounds
    if not situations:
        return []
    queries = [item["query"] for item in situations]
    gap_cap = max(0, gap_per_situation) if gap_query else 0
    if gap_cap:
        queries += [item["query"] + "\n双方各自的理解：" + gap_query for item in situations]
    texts = [_retrieval_text(row) for row in rows]
    digest = _library_digest(rows)
    emb = None
    index_path = Path(index_path)
    if backend == "bge" and index_path.is_file():
        try:
            with np.load(index_path, allow_pickle=False) as cached:
                meta = json.loads(str(cached["meta"]))
                candidate = cached["emb"]
                if (meta.get("digest") == digest and candidate.ndim == 2
                        and candidate.shape[0] == len(rows) and np.isfinite(candidate).all()):
                    emb = candidate
        except (ValueError, OSError, KeyError):
            logger.warning("事件索引不可读，将重新编码")
    if backend == "lexical":
        vectors = _encode_retrieval(queries + texts, backend)
        query_vectors, emb = vectors[:len(queries)], vectors[len(queries):]
    else:
        model, tokenizer, device = _load_embedder()
        if emb is None:
            emb = _embed(model, tokenizer, device, texts)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(index_path, emb=emb, meta=np.array(json.dumps({"digest": digest, "count": len(rows)})))
            logger.info("事件回应索引已写入 %s（%s 条）", index_path, len(rows))
        query_vectors = _embed(model, tokenizer, device, queries)
    scores = query_vectors @ emb.T
    gap_scores = scores[len(situations):]
    scores = scores[:len(situations)]
    similar_cap = per_situation if per_situation else SITUATION_CAP
    random_cap = max(0, random_per_situation)
    if per_situation or random_cap or gap_cap:
        k = max(k, len(situations) * (similar_cap + random_cap + gap_cap))
    orders = np.argsort(-scores, axis=1, kind="stable")
    rng = np.random.default_rng(zlib.crc32((overview or "").encode("utf-8")) & 0xFFFFFFFF)
    hits = []
    seen = {}
    profile = "、".join(item["name"] for item in situations)

    def take(q: int, situation: dict[str, Any], idx: int, kind: str) -> bool:
        if len(hits) >= k:
            return False
        score = float((gap_scores if kind == "信息差" else scores)[q, idx])
        match = {"名称": situation["name"], "查询": situation["query"],
                 "位置": situation.get("position", 0),
                 "相似度": round(score, 4), "召回": kind}
        if unique and idx in seen:
            seen[idx]["命中处境"].append(match)
            return False
        hit = _hit(rows[idx], idx, source=f"处境/{situation['name']}",
                   tag=situation["name"], score=score)
        hit.update({"候选": len(hits) + 1, "概述背景": profile,
                    "查询": situation["query"], "查询位置": situation.get("position", 0),
                    "召回": kind, "命中处境": [match]})
        seen[idx] = hit
        hits.append(hit)
        return True

    # 双方认知对各场相同，不去重的话各场会取到同一批台词误会条目。
    gap_taken: set[int] = set()
    for q, situation in enumerate(situations):
        ranking = [int(idx) for idx in orders[q]]
        used: set[int] = set()
        got = 0
        for idx in ranking:
            if got >= similar_cap:
                break
            used.add(idx)
            if take(q, situation, idx, "相似"):
                got += 1
        if gap_cap:
            got = 0
            for idx in np.argsort(-gap_scores[q], kind="stable"):
                idx = int(idx)
                if got >= gap_cap:
                    break
                if idx in used or idx in gap_taken or not _is_gap_row(rows[idx]):
                    continue
                used.add(idx)
                gap_taken.add(idx)
                if take(q, situation, idx, "信息差"):
                    got += 1
        pool = [idx for idx in ranking if idx not in used]
        draw = min(random_cap, len(pool))
        if draw:
            picked = rng.choice(pool, size=draw, replace=False)
            for idx in np.atleast_1d(picked):
                take(q, situation, int(idx), "随机")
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
        if hit.get("召回"):
            head += f"，{hit['召回']}"
        if hit.get("相似度") is not None:
            head += f"，相似度 {hit['相似度']}"
        if with_score:
            head += "，有回应" if hit.get("有回应") else "，没有回应"
            if hit.get("重复"):
                head += "，重复原稿"
            head += "，接后文" if hit.get("接后文") else "，接不上后文"
            head += f"，新奇度 {hit.get('新奇度', 0)}，逻辑性 {hit.get('逻辑性', 0)}，合理性 {hit.get('合理性', 0)}"
            head += "，入选" if hit.get("入选") else "，未入选"
        head += "）"
        lines = [
            head,
            f"- 素材ID：{hit['素材ID']}",
            f"- 事件：{_plain(background)}",
            f"- 检索查询：{_plain(hit.get('查询', ''))}",
            f"- 标签：{'；'.join(hit['标签'])}",
            f"- 回应：{_plain(hit['回应'])}",
            f"- 备注：{_plain(hit['备注'])}",
        ]
        if with_score:
            lines.append(f"- 核验通过：{bool(hit.get('核验通过'))}")
            if hit.get("源机制"):
                lines.append("- 源机制记录：" + json.dumps(hit["源机制"], ensure_ascii=False))
            if hit.get("角色映射"):
                lines.append("- 角色映射：" + json.dumps(hit["角色映射"], ensure_ascii=False))
            if hit.get("拒绝原因"):
                lines.append("- 拒绝原因：" + "；".join(hit["拒绝原因"]))
        if with_score and hit.get("机制"):
            lines.append(f"- 机制：{_plain(hit['机制'])}")
        if with_score and hit.get("地点"):
            lines.append(f"- 地点：{_plain(hit['地点'])}")
        if with_score and int(hit.get("铺垫句", -1)) >= 0:
            lines.append(f"- 插入位置：{_place_label(hit)}")
        if with_score and hit.get("衔接"):
            lines.append(f"- 衔接：{_plain(hit['衔接'])}")
        if with_score and hit.get("回应展开"):
            lines.append(f"- 回应展开：{_plain(hit['回应展开'])}")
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
            f"- {_place_label(hit)}：{_plain(before)}\n"
            f"- 地点：{_plain(hit.get('地点', ''))}\n"
            f"- 衔接：{_plain(hit['衔接'])}\n"
            f"- 回应展开：{_plain(hit['回应展开'])}"
        )
    return "\n\n".join(blocks) or "（无）"


def _candidate_block(hits: list[dict[str, Any]]) -> str:
    """改写与核验共享完整源上下文及固定的机制、角色映射。"""
    keys = (*SOURCE_FIELDS, "素材ID", "源机制", "适配位置", "角色映射", "目标依据", "查询", "查询位置", "命中处境")
    return _plain(json.dumps(
        [{"id": hit["候选"], **{key: hit.get(key) for key in keys}} for hit in hits],
        ensure_ascii=False, indent=2,
    ))


def _reject(hit: dict[str, Any], reason: str) -> None:
    hit["入选"] = False
    hit["核验通过"] = False
    if reason not in hit["拒绝原因"]:
        hit["拒绝原因"].append(reason)


def _strict_items(raw: str, key: str, expected: set[int], *, complete: bool = True) -> dict[int, dict[str, Any]]:
    """技术失败显式报错；不能把坏 JSON、漏条目误当成没有合适素材。"""
    from utils import extract_json_from_advice_file

    data = extract_json_from_advice_file(raw)
    items = data.get(key) if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise RuntimeError(f"反转流程响应缺少数组字段：{key}")
    by_id: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("id"), bool):
            raise RuntimeError(f"反转流程 {key} 条目格式错误")
        try:
            index = int(item["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"反转流程 {key} 缺少有效 id") from exc
        if index not in expected or index in by_id:
            raise RuntimeError(f"反转流程 {key} 返回未知或重复 id：{index}")
        by_id[index] = item
    if complete and set(by_id) != expected:
        raise RuntimeError(f"反转流程 {key} 漏掉候选：{sorted(expected - set(by_id))}")
    return by_id


def _call_strict(
    prompt: str,
    *,
    model: str,
    temperature: float,
    key: str,
    expected: set[int],
    complete: bool = True,
    attempts: int = 3,
) -> tuple[str, dict[int, dict[str, Any]]]:
    """模型偶发返回坏条目时重试，不把格式错误当成整部失败。"""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        raw = _call_llm(prompt, model=model, temperature=temperature)
        try:
            return raw, _strict_items(raw, key, expected, complete=complete)
        except RuntimeError as exc:
            last_error = exc
            logger.warning("反转流程 %s 第 %s/%s 次格式不合格：%s", key, attempt, attempts, exc)
    raise RuntimeError(f"反转流程 {key} 连续 {attempts} 次格式不合格") from last_error


def _source_errors(card: dict[str, Any], hit: dict[str, Any]) -> list[str]:
    """核对源机制引用是否真实存在。语义蕴含仍由后续独立核验负责。"""
    if card.get("类型") not in ("行动回应", "情绪反应", "外援介入", "关系互动", "认知反转", "其他回应"):
        return [str(card.get("理由") or "源片段没有可迁移的事件回应")]
    if any(not isinstance(card.get(key), str) or not card[key].strip()
           for key in ("机制", "触发", "后果")):
        return ["源机制缺少机制、触发或后果"]
    roles = card.get("参与角色")
    source = "\n".join(hit.get(key, "") for key in ("事件", "回应"))
    if (not isinstance(roles, list) or not roles
            or any(not isinstance(role, str) or not role.strip()
                   or (role != "观众" and role not in source) for role in roles)):
        return ["源角色未在素材中出现"]
    conditions = card.get("成立条件")
    if not isinstance(conditions, list) or not conditions or any(
        not isinstance(value, str) or not value.strip() for value in conditions
    ):
        return ["源机制缺少成立条件"]
    evidence = card.get("证据")
    if not isinstance(evidence, dict):
        return ["源机制缺少原文证据"]
    for kind in ("触发", "后果"):
        quotes = evidence.get(kind)
        if not isinstance(quotes, list) or not quotes:
            return [f"源机制缺少{kind}的原文证据"]
        for quote in quotes:
            if not isinstance(quote, dict):
                return [f"源机制{kind}的证据格式错误"]
            field, text = quote.get("字段"), quote.get("原文")
            if (field not in ("事件", "回应") or not isinstance(text, str)
                    or len(text.strip()) < 4 or text not in hit.get(field, "")):
                return [f"源机制{kind}的引文不在对应原文中"]
    return []


def extract_source_mechanisms(
    hits: list[dict[str, Any]], *, model: str, cache_path: Path | None = None,
) -> None:
    """独立于目标剧情提取源机制，按完整素材 ID、模型和提示版本缓存。"""
    if not hits:
        return
    signature = hashlib.sha256(
        (PIPELINE_VERSION + model + load_prompt(SOURCE_PROMPT_PATH)).encode("utf-8")
    ).hexdigest()
    cache: dict[str, Any] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("signature") == signature:
                cache = saved.get("entries", {})
                if not isinstance(cache, dict):
                    cache = {}
        except (ValueError, OSError):
            logger.warning("源机制缓存不可读，将重新提取")
    pending = []
    for hit in hits:
        card = cache.get(hit["源内容SHA256"])
        if isinstance(card, dict) and not _source_errors(card, hit):
            hit["源机制"] = card
            hit["机制"] = card["机制"]
            hit["源机制有效"] = True
        else:
            pending.append(hit)
    def extract(batch: list[dict[str, Any]]) -> dict[str, Any]:
        # 只传源素材及原有标签，不传目标查询、梗概或人物意图。
        source = [{"id": hit["候选"], **{key: hit[key] for key in SOURCE_FIELDS}} for hit in batch]
        prompt = render_prompt(SOURCE_PROMPT_PATH, SOURCES=_plain(json.dumps(source, ensure_ascii=False)))
        _, cards = _call_strict(
            prompt, model=model, temperature=0.0, key="候选", expected={hit["候选"] for hit in batch},
        )
        return cards

    for start in range(0, len(pending), SOURCE_BATCH_SIZE):
        batch = pending[start : start + SOURCE_BATCH_SIZE]
        try:
            cards = extract(batch)
        except RuntimeError:
            # 网关会因内容审核拦下整批回答：拆成单条重试，仍被拦的素材弃用。
            cards = {}
            for hit in batch:
                try:
                    cards.update(extract([hit]))
                except RuntimeError as exc:
                    logger.warning("源机制提取失败，弃用素材 %s：%s", hit["候选"], exc)
            batch = [hit for hit in batch if hit["候选"] in cards or _reject(hit, "源机制：模型调用失败")]
        for hit in batch:
            card = {key: value for key, value in cards[hit["候选"]].items() if key != "id"}
            hit["源机制"] = card
            errors = _source_errors(card, hit)
            if errors:
                _reject(hit, "源机制：" + "；".join(errors))
                continue
            hit["源机制有效"] = True
            hit["机制"] = card["机制"]
            cache[hit["源内容SHA256"]] = card
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"signature": signature, "entries": cache}, ensure_ascii=False, indent=2), encoding="utf-8")


def match_hits(overview: str, hits: list[dict[str, Any]], *, model: str, intents: str) -> None:
    """先选择可落地的局部插入位置并映射角色，拒绝缺失关键前提的素材。"""
    todo = [hit for hit in hits if hit["源机制有效"]]
    sentences = _overview_sentences(overview)
    for start in range(0, len(todo), SOURCE_BATCH_SIZE):
        batch = todo[start : start + SOURCE_BATCH_SIZE]
        prompt = render_prompt(
            MATCH_PROMPT_PATH, SENTENCES=_numbered_sentences(overview),
            INTENTS=intents, CANDIDATES=_candidate_block(batch),
        )
        _, matches = _call_strict(
            prompt, model=model, temperature=0.0, key="候选", expected={hit["候选"] for hit in batch},
        )
        for hit in batch:
            item = matches[hit["候选"]]
            hit["适配度"] = _clamp_score(item.get("适配度"))
            hit["适配理由"] = str(item.get("理由") or "")
            hit["缺失前提"] = item.get("缺失前提")
            if not _as_bool(item.get("可迁移")):
                _reject(hit, "不适配：" + (hit["适配理由"] or "模型判断不可迁移"))
                continue
            try:
                anchor = int(item.get("插入位置", 0))
            except (TypeError, ValueError):
                anchor = 0
            hit["适配位置"] = anchor
            hit["角色映射"] = item.get("角色映射")
            hit["目标依据"] = item.get("目标依据")
            roles, quotes = hit["角色映射"], hit["目标依据"]
            valid_roles = isinstance(roles, list) and bool(roles) and all(
                isinstance(role, dict)
                and role.get("源角色") in hit["源机制"]["参与角色"]
                and isinstance(role.get("目标角色"), str) and bool(role["目标角色"])
                and (role["目标角色"] == "观众" or role["目标角色"] in overview)
                for role in roles
            )
            mapped = {role["源角色"] for role in roles} if valid_roles else set()
            if valid_roles:
                valid_roles = (
                    len(mapped) == len(roles)
                    and len({role["目标角色"] for role in roles}) == len(roles)
                    and all((role["源角色"] == "观众") == (role["目标角色"] == "观众") for role in roles)
                )
            valid_quotes = isinstance(quotes, list) and bool(quotes) and all(
                isinstance(quote, str) and len(quote.strip()) >= 4 and quote in overview for quote in quotes
            )
            # 旁人可以在改写时删掉，不要求源素材里的每个角色都在主线里有对应。
            if (hit["适配度"] < MIN_COMPATIBILITY or not 1 <= anchor < len(sentences)
                    or not valid_roles or not valid_quotes or hit["缺失前提"] != []):
                _reject(hit, "适配证据不足、关键前提缺失或插入位置无效")
                continue
            hit["适配通过"] = True


def _clamp_score(value: Any) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, score))


_DOWN_RE = re.compile(
    r"被撞成重伤|撞成重伤|身负重伤|身受重伤|重伤垂危|重伤昏迷|不省人事|奄奄一息|被送医|无法行动|无法出场|下不了场|昏迷不醒|重伤|昏迷|离队|退出行动"
)
_NAME_BOUND = set("，。！？、；：\n“”「」\"'（）()《》【】—…的把被让向对给跟与和替为将从在")
_NAME_TITLE = set("员师母夫教哥姐弟妹叔伯父母长总董爷奶嫂")
_NOT_ACTION = set("的了着过与和或及之在把被让向对给跟从")
_NAME_STOP = frozenset({
    "心腹", "助理", "秘书", "股东", "刑警", "黑帮", "杀手", "继母", "董事", "代理", "公司",
    "母亲", "父亲", "两人", "星星", "老宅", "集团", "叶家", "手机", "客厅", "打火机",
    "气球", "大衣", "风雪", "毒品", "回国", "商会", "试探", "性格", "常年", "扫码", "故意", "当年", "调香",
    "当场", "当众", "甚至", "对方", "关系", "弟弟", "哥哥", "姐姐", "妹妹", "自己的", "她的", "他的", "骨灰", "骨灰盒",
})


def _story_names(overview: str) -> list[str]:
    """概述里反复出现、前面是停顿或称呼的人名。短名被更长的人名包住时丢掉。"""
    text = overview or ""
    counts: dict[str, int] = {}
    for size in (2, 3):
        for index in range(len(text) - size + 1):
            token = text[index:index + size]
            if re.fullmatch(r"[\u4e00-\u9fff]+", token):
                counts[token] = counts.get(token, 0) + 1
    names = [token for token, count in counts.items() if count >= 2 and token not in _NAME_STOP]
    kept: list[str] = []
    for name in sorted(names, key=lambda token: (-len(token), -counts[token])):
        if any(name in other and counts[other] >= counts[name] * 0.8 for other in kept):
            continue
        hits = [match.start() for match in re.finditer(re.escape(name), text)]
        bounded = sum(
            1 for index in hits
            if index == 0 or text[index - 1] in _NAME_BOUND or text[index - 1] in _NAME_TITLE
        )
        if bounded >= 2 and (bounded / len(hits) >= 0.5 or (len(name) == 3 and len(hits) >= 3)):
            kept.append(name)
    return kept


def _name_actions(overview: str, name: str) -> int:
    """名字后面直接跟着动作，才算这个人在做事。"""
    total = 0
    for match in re.finditer(re.escape(name), overview or ""):
        index = match.end()
        if index >= len(overview or ""):
            continue
        char = overview[index]
        if re.fullmatch(r"[\u4e00-\u9fff]", char) and char not in _NOT_ACTION:
            total += 1
    return total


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
        return value.strip().lower() in ("true", "是", "1", "yes")
    return value is True or (type(value) is int and value == 1)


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
        if not hit.get("有回应"):
            _reject(hit, "改写放弃：" + str(item.get("理由") or "铺垫或翻转没写成"))
            continue
        try:
            hit["铺垫句号"] = int(item.get("插入位置", item.get("铺垫句")))
        except (TypeError, ValueError):
            hit["铺垫句号"] = 0
        hit["落点"] = _place_mode(item.get("落点"))
        # 插入位置由改写按当前故事选定，核验看的是写成之后的文本。
        hit["适配位置"] = hit["铺垫句号"]
        hit["适配通过"] = bool(hit.get("有回应"))
        added = item.get("新增条件")
        if not isinstance(added, list):
            added = []
        hit["新增条件"] = [value for value in added if isinstance(value, str) and value.strip()]
        hit["地点"] = str(item.get("地点", "")).strip()
        hit["逻辑性"] = _clamp_score(item.get("逻辑性"))
        hit["合理性"] = _clamp_score(item.get("合理性"))
        hit["新奇度"] = _clamp_score(item.get("新奇度"))
        hit["理由"] = str(item.get("理由", "")).strip()
        linked = item.get("接后文")
        hit["接后文"] = _as_bool(linked)
        hit["重复动作"] = _as_bool(item.get("重复动作", False))
    return any(hit["改写"] for hit in hits)


def _place_mode(value: Any) -> str:
    """后面接在该句之后，前面接在该句之前，替换换掉该句。"""
    text = str(value or "").strip()
    if text in ("前面", "之前", "前"):
        return "前面"
    if text in ("替换", "替换原句"):
        return "替换"
    return "后面"


def _place_label(hit: dict[str, Any]) -> str:
    number = int(hit.get("铺垫句", -1)) + 1
    mode = _place_mode(hit.get("落点"))
    if mode == "替换":
        return f"替换第{number}句"
    if mode == "前面":
        return f"第{number}句前面"
    return f"第{number}句后面"


def _end_sentence(text: str) -> str:
    text = (text or "").strip()
    if text and text[-1] not in "。！？":
        text += "。"
    return text


def _set_beats(hit: dict[str, Any], item: dict[str, Any]) -> None:
    """铺垫写在改写前一句，翻转写在后一句。铺垫为空则后面的翻转没有可推翻的判断。"""
    setup, response = item.get("衔接", ""), item.get("回应展开")
    valid = (
        isinstance(setup, str) and bool(setup.strip())
        and isinstance(response, str) and bool(response.strip())
    )
    hit["衔接"] = _end_sentence(setup) if isinstance(setup, str) else ""
    hit["回应展开"] = _end_sentence(response) if isinstance(response, str) else ""
    hit["有回应"] = bool(valid)
    hit["改写"] = hit["衔接"] + hit["回应展开"] if valid else ""


def _overview_sentences(overview: str) -> list[str]:
    return [match.group().strip() for match in _overview_spans(overview)]


def _overview_spans(overview: str) -> list[re.Match[str]]:
    """保留无句末标点的尾句和对白闭引号；插入时按原文偏移拼接。"""
    return [match for match in re.finditer(r'[^。！？\n]+[。！？]*[”’」』"]*', overview or "")
            if match.group().strip()]


_EVENT_GAP = set("，。！？、；： \n\t“”‘’「」『』")


def _events_are_verbatim(overview: str, events: list[str]) -> bool:
    """拆开的每一段都必须是原文里的连续片段，中间只允许原来的标点。"""
    cursor = 0
    for event in events:
        piece = event.strip()
        if len(piece) < 4:
            return False
        pos = overview.find(piece, cursor)
        if pos < 0:
            return False
        if any(ch not in _EVENT_GAP for ch in overview[cursor:pos]):
            return False
        cursor = pos + len(piece)
    return not any(ch not in _EVENT_GAP for ch in overview[cursor:])


def _join_events(events: list[str]) -> str:
    parts = []
    for event in events:
        text = event.strip().rstrip("，。！？、；：")
        if text:
            parts.append(text + "。")
    return "".join(parts)


def split_overview_events(overview: str, *, model: str) -> str:
    """长句里的两件事先拆开，插入才能落在前一件和后一件之间。拆不开就保持原句。"""
    sentences = _overview_sentences(overview)
    if not any("，" in sentence and len(sentence) >= 30 for sentence in sentences):
        return overview
    from utils import extract_json_from_advice_file

    prompt = render_prompt(EVENT_PROMPT_PATH, SENTENCES=_numbered_sentences(overview))
    try:
        data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.0))
        events = data.get("事件") if isinstance(data, dict) else None
        if (not isinstance(events, list) or len(events) < len(sentences)
                or not all(isinstance(item, str) and item.strip() for item in events)):
            raise RuntimeError("事件拆分格式错误")
        if not _events_are_verbatim(overview, events):
            raise RuntimeError("事件拆分没有保住原文")
        joined = _join_events(events)
        if len(_overview_sentences(joined)) < len(sentences):
            raise RuntimeError("事件拆分比原句更少")
        if joined != overview:
            logger.info("长句拆成 %s 件事", len(_overview_sentences(joined)))
        return joined
    except Exception:
        logger.warning("长句没有拆开，仍按原句插入", exc_info=True)
        return overview


def _numbered_sentences(overview: str) -> str:
    return "\n".join(
        f"{idx}. {_plain(sentence)}"
        for idx, sentence in enumerate(_overview_sentences(overview), start=1)
    )


def assemble_summary(overview: str, selected: list[dict[str, Any]]) -> str:
    """按落点把改写放在原句前面、后面，或换掉这一句。"""
    spans = _overview_spans(overview)
    before: dict[int, list[str]] = {}
    after: dict[int, list[str]] = {}
    replaced: dict[int, str] = {}
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        text = str(hit.get("改写") or "").strip()
        if not text or not 0 <= anchor < len(spans):
            continue
        if text[-1] not in "。！？":
            text += "。"
        mode = _place_mode(hit.get("落点"))
        if mode == "前面":
            before.setdefault(anchor, []).append(text)
        elif mode == "替换":
            replaced[anchor] = text
        else:
            after.setdefault(anchor, []).append(text)
    parts: list[str] = []
    cursor = 0
    for idx, span in enumerate(spans):
        parts.extend(before.get(idx, []))
        if idx in replaced:
            parts.append(overview[cursor : span.start()])
            parts.append(replaced[idx])
        else:
            parts.append(overview[cursor : span.end()])
        parts.extend(after.get(idx, []))
        cursor = span.end()
    parts.append(overview[cursor:])
    return "".join(parts)


def summary_problems(overview: str, summary: str, selected: list[dict[str, Any]]) -> list[str]:
    """没被替换的原句必须原样留下。改写要落在所选落点上。"""
    sentences = _overview_sentences(overview)
    replaced = {
        int(hit.get("铺垫句", -1))
        for hit in selected
        if _place_mode(hit.get("落点")) == "替换"
    }
    problems: list[str] = []
    cursor = 0
    starts: list[int] = []
    for idx, sentence in enumerate(sentences):
        if idx in replaced:
            starts.append(-1)
            continue
        pos = summary.find(sentence, cursor)
        if pos < 0:
            problems.append(f"第{idx + 1}句原句没有原样保留")
            return problems
        starts.append(pos)
        cursor = pos + len(sentence)
    names = _story_names(overview)
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        if not 0 <= anchor < len(sentences):
            continue
        mode = _place_mode(hit.get("落点"))
        probe = _grams(_strip_names(str(hit.get("改写") or ""), names), 4)

        def kept_end_before(index: int) -> int:
            for prev in range(index - 1, -1, -1):
                if starts[prev] >= 0:
                    return starts[prev] + len(sentences[prev])
            return 0

        def kept_start_after(index: int) -> int:
            for nxt in range(index + 1, len(starts)):
                if starts[nxt] >= 0:
                    return starts[nxt]
            return len(summary)

        if mode == "前面":
            gap_start = kept_end_before(anchor)
            gap_end = starts[anchor] if starts[anchor] >= 0 else kept_start_after(anchor)
            where = f"第{anchor + 1}句前面"
        elif mode == "替换":
            gap_start = kept_end_before(anchor)
            gap_end = kept_start_after(anchor)
            where = f"替换第{anchor + 1}句的位置"
        else:
            if starts[anchor] < 0:
                continue
            gap_start = starts[anchor] + len(sentences[anchor])
            gap_end = kept_start_after(anchor)
            where = f"第{anchor + 1}句后面"
        gap = _strip_names(summary[gap_start:gap_end], names)
        if probe and len(probe & _grams(gap, 4)) < len(probe) * 0.5:
            problems.append(f"候选{hit['候选']}没有落在{where}")
    return problems


def _strip_names(text: str, names: list[str]) -> str:
    for name in names:
        text = text.replace(name, "")
    return re.sub(r"[，。、；：“”‘’！？「」\s]", "", text)


def _grams(text: str, size: int) -> set[str]:
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def _repeated_phrases(
    rewrite: str, sentences: list[str], anchor: int, names: list[str], *, skip_anchor: int = -2,
) -> list[str]:
    """改写里照搬原稿的四字片段。锚点句一处就算重复，别的句子要两处以上。替换时锚点句的开头和结尾必须留下，不算重复。"""
    probe = _grams(_strip_names(rewrite, names), 4)
    found: list[str] = []
    for idx, sentence in enumerate(sentences):
        if idx == skip_anchor:
            continue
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
        skip = hit["铺垫句"] if _place_mode(hit.get("落点")) == "替换" else -2
        hit["重复"] = _repeated_phrases(
            str(hit.get("改写") or ""), sentences, hit["铺垫句"], names, skip_anchor=skip,
        )
        if hit.get("重复动作") and not hit["重复"]:
            hit["重复"] = ["原句里已经做过的动作"]
        if (sentences and hit["铺垫句"] == len(sentences) - 1
                and _place_mode(hit.get("落点")) == "后面"):
            hit["接后文"] = False
            hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
            hit["理由"] = "接在结尾那句后面，会改掉原稿停住的地方"


def _rewrite_eligible(hit: dict[str, Any]) -> bool:
    """已经按当前故事写成一场，就可以交给核验。分数不在这里淘汰。"""
    return bool(
        hit.get("源机制有效")
        and hit.get("适配通过")
        and not hit.get("拒绝原因")
        and hit.get("改写")
        and hit.get("有回应")
    )


def _usable(hit: dict[str, Any]) -> bool:
    """核验通过，并且合理性达到门槛。合理性首先看接不接得上后文。"""
    return (
        _rewrite_eligible(hit)
        and bool(hit.get("核验通过"))
        and not hit.get("漏洞")
        and int(hit.get("合理性") or 0) >= MIN_FIT
    )


def _repair_repeats(overview: str, hits: list[dict[str, Any]], *, model: str) -> None:
    """改写照搬了铺垫里的动作时，让模型去掉这些片段重写一次。还重复的不入选。"""
    _mark_repeats(hits, overview)
    todo = [hit for hit in hits if _rewrite_eligible(hit) and hit["重复"]]
    if not todo:
        return
    from utils import extract_json_from_advice_file

    by_id: dict[int, dict[str, Any]] = {}
    for start in range(0, len(todo), SOURCE_BATCH_SIZE):
        batch = todo[start : start + SOURCE_BATCH_SIZE]
        blocks = []
        for hit in batch:
            blocks.append(
                f"### 候选{hit['候选']}（{_place_label(hit)}）\n"
                f"- 完整源素材和映射：{_candidate_block([hit])}\n"
                f"- 声明新增条件：{json.dumps(hit.get('新增条件'), ensure_ascii=False)}\n"
                f"- 机制：{_plain(hit.get('机制', ''))}\n"
                f"- 衔接：{_plain(hit['衔接'])}\n"
                f"- 回应展开：{_plain(hit['回应展开'])}\n"
                f"- 不能再出现：{'、'.join(hit['重复'])}"
            )
        prompt = render_prompt(
            REPAIR_PROMPT_PATH,
            OVERVIEW=_plain(overview),
            CANDIDATES="\n\n".join(blocks),
        )
        data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.2))
        items = data.get("候选") if isinstance(data, dict) else None
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                by_id[int(item.get("id", item.get("候选")))] = item
            except (TypeError, ValueError):
                continue
    for hit in todo:
        item = by_id.get(int(hit["候选"]))
        if item and str(item.get("回应展开", "")).strip():
            _set_beats(hit, item)
            hit["重复动作"] = _as_bool(item.get("重复动作", False))
    _mark_repeats(hits, overview)
    for hit in hits:
        if hit["重复"]:
            hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
            hit["理由"] = f"改写照搬了原稿：{'、'.join(hit['重复'])}"


def _enforce_later_appearance(hits: list[dict[str, Any]], overview: str) -> None:
    for hit in hits:
        if not _rewrite_eligible(hit):
            continue
        reason = _later_appearance_block(str(hit.get("改写") or ""), overview)
        if not reason:
            continue
        hit["接后文"] = False
        hit["逻辑性"] = min(int(hit.get("逻辑性") or 0), MIN_LOGIC - 1)
        hit["理由"] = reason
        _reject(hit, reason)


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


_SPLIT_HINT = re.compile(r"分开|分头|独自|一个人|去找|找去|先行离开|先走|没跟|没有跟着|不在场|不在身边")
_PAIR_WORD = re.compile(r"两人|二人|俩人|两个人|他们|她们|双方|彼此")


def _explicit_split(text: str) -> bool:
    """概述写明男女主不在同一处时才算分开。只点了一个人的名字不算。"""
    return bool(_SPLIT_HINT.search(text or ""))


def _lead_pair(overview: str) -> tuple[str, str]:
    """出现最多的是女主，动手最多的另一个人是男主。"""
    names = _story_names(overview)
    if len(names) < 2:
        text = overview or ""
        frequent = {
            text[i:i + 3] for i in range(len(text) - 2)
            if re.fullmatch(r"[\u4e00-\u9fff]{3}", text[i:i + 3]) and text[i:i + 3] not in _NAME_STOP
        }
        names += sorted(
            (token for token in frequent if text.count(token) >= 2 and token not in names),
            key=lambda token: -text.count(token),
        )[:2 - len(names)]
    if len(names) < 2:
        raise RuntimeError("正则没有从概述里找到两个人名")
    female = max(names, key=lambda name: (overview.count(name), _name_actions(overview, name)))
    male = max(
        (name for name in names if name != female),
        key=lambda name: (_name_actions(overview, name), overview.count(name), -overview.find(name)),
    )
    return male, female


def extract_copresent_claims(overview: str) -> list[dict[str, Any]]:
    """用正则抽出男女主都在场的句子。碰面后默认还在一起，写明分开才断开。"""
    sentences = _overview_sentences(overview)
    male, female = _lead_pair(overview)
    together = False
    claims = []
    for position, sentence in enumerate(sentences, start=1):
        has_both = male in sentence and female in sentence
        if not has_both and _PAIR_WORD.search(sentence):
            nearby = (sentences[position - 2] if position > 1 else "") + sentence
            has_both = male in nearby and female in nearby
        split = _explicit_split(sentence)
        if has_both and not split:
            together = True
        present = bool(has_both and not split) or (together and not split)
        if split:
            together = False
        if not present or position == len(sentences):
            continue
        claims.append({
            "index": len(claims) + 1,
            "when": "",
            "place": "",
            "people": [male, female],
            "claim": sentence.strip(),
            "basis": sentence.strip(),
            "position": position,
            "apart": False,
            "together": True,
            "male": male,
            "female": female,
            "name": f"第{position}句",
            "query": sentence.strip(),
        })
    return claims


def extract_backgrounds(overview: str, *, model: str) -> list[dict[str, Any]]:
    """按时间列出原子主张。男女主碰面后默认还在一起，除非这一条写明分开。"""
    from utils import extract_json_from_advice_file
    prompt = render_prompt(BACKGROUND_PROMPT_PATH, OVERVIEW=_numbered_sentences(overview))
    data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.0))
    if not isinstance(data, dict):
        raise RuntimeError("原子主张响应不是对象")
    male, female = str(data.get("男主") or "").strip(), str(data.get("女主") or "").strip()
    if not male or not female or male == female or male not in overview or female not in overview:
        raise RuntimeError("男女主必须是概述里两个不同的人")
    items = data.get("主张")
    if not isinstance(items, list) or not items:
        raise RuntimeError("原子主张响应缺少主张数组")
    sentences = _overview_sentences(overview)
    parsed = []
    for item in items:
        if not isinstance(item, dict):
            raise RuntimeError("原子主张条目不是对象")
        when, where, statement, basis = (item.get(key) for key in ("时间", "地点", "主张", "依据"))
        people = item.get("人物")
        position = item.get("位置")
        apart = item.get("分开")
        if (not all(isinstance(value, str) and value.strip() for value in (when, where, statement, basis))
                or not isinstance(people, list) or not people
                or any(not isinstance(name, str) or not name.strip() or name not in overview for name in people)
                or type(position) is not int or not 1 <= position <= len(sentences)
                or basis not in sentences[position - 1]
                or apart not in (True, False)):
            raise RuntimeError("原子主张缺少有效的时间、地点、人物、依据或位置")
        parsed.append({
            "when": when.strip(), "place": where.strip(), "people": [name.strip() for name in people],
            "claim": statement.strip(), "basis": basis, "position": position,
            "apart": apart or _explicit_split(statement + basis),
            "male": male, "female": female,
        })
    parsed.sort(key=lambda item: item["position"])
    seen = {male: False, female: False}
    result = []
    for index, item in enumerate(parsed, start=1):
        covered = "".join(sentences[: item["position"]])
        seen[male] = seen[male] or male in covered
        seen[female] = seen[female] or female in covered
        together = seen[male] and seen[female] and not item["apart"]
        if together:
            for name in (male, female):
                if name not in item["people"]:
                    item["people"].append(name)
        query = ""
        if together and item["position"] < len(sentences):
            query = f"{item['when']}，{item['place']}。{male}与{female}正在：{item['claim']}"
        result.append({
            **item,
            "index": index,
            "together": together,
            "name": f"{item['when']}·{item['place']}",
            "query": query,
        })
    return result


def _format_backgrounds(backgrounds: list[dict[str, Any]]) -> str:
    if not backgrounds:
        return "（正则没有抽出男女主都在场的句子）"
    male, female = backgrounds[0].get("male", ""), backgrounds[0].get("female", "")
    lines = [f"男主：{male}", f"女主：{female}", ""]
    for item in backgrounds:
        people = "、".join(item.get("people") or [])
        lines.append(
            f"{item.get('index', '')}. 第{item['position']}句｜人物：{people}\n"
            f"   原文：{item.get('claim', '')}"
        )
        lines.append(
            f"   正则：男女主都在场，相似 {SIMILAR_PER_CLAIM} 条，另随机 {RANDOM_PER_CLAIM} 条"
        )
    return "\n".join(lines)


def extract_intents(overview: str, *, model: str) -> str:
    """主线里每个人的目标和不会做的事。打分和检查都拿它判断回应里的动作像不像这个人。"""
    from utils import extract_json_from_advice_file

    prompt = render_prompt(INTENT_PROMPT_PATH, SENTENCES=_numbered_sentences(overview))
    data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=0.0))
    people = data.get("人物") if isinstance(data, dict) else None
    if not isinstance(people, list):
        raise RuntimeError("人物意图提取响应缺少人物数组")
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
    cache_path: Path | None = None,
    temperature: float = 0.2,
    frame: str = "",
) -> list[dict[str, Any]]:
    """先按检索到的相似素材改写进当前故事，再把适合与否交给核验。"""
    extract_source_mechanisms(hits, model=model, cache_path=cache_path)
    usable = [hit for hit in hits if hit.get("源机制有效") and not hit.get("拒绝原因")]
    for start in range(0, len(usable), SOURCE_BATCH_SIZE):
        batch = usable[start : start + SOURCE_BATCH_SIZE]
        prompt = render_prompt(
            SCORE_PROMPT_PATH,
            OVERVIEW=_plain(overview),
            INTENTS=intents,
            FRAME=frame or "（本剧没有误会设定，忽略第 8 条）",
            SENTENCES=_numbered_sentences(overview),
            CANDIDATES=_candidate_block(batch),
        )
        raw, _ = _call_strict(
            prompt, model=model, temperature=temperature, key="候选",
            expected={hit["候选"] for hit in batch},
        )
        _apply_scores(batch, raw)
    # 修复重复动作时也会把模型给的一基句号转换成核验和选入使用的下标。
    _repair_repeats(overview, usable, model=model)
    last_anchor = len(_overview_sentences(overview)) - 1
    for hit in usable:
        if not _rewrite_eligible(hit):
            continue
        anchor = hit["铺垫句"]
        if anchor < 0:
            _reject(hit, "插入位置不在当前概述内")
        elif anchor == last_anchor and _place_mode(hit.get("落点")) == "后面":
            _reject(hit, "接在结尾那句后面，会改掉原稿停住的地方")
    # 对修复后的文本做硬检查，避免后续模型打分覆盖拒绝结果。
    _enforce_later_appearance(usable, overview)
    if frame:
        _enforce_spoken_gap(usable)
    _check_logic(overview, hits, model=model, intents=intents)
    return hits


def _enforce_spoken_gap(hits: list[dict[str, Any]]) -> None:
    """调性卡写了误会时，误会不能用旁白交代谁怎么想；借台词误会的改写还要写出双方的台词。"""
    for hit in hits:
        if not hit.get("改写"):
            continue
        text = hit["改写"]
        if _is_gap_row(hit) and text.count("「") + text.count("“") < 2:
            _reject(hit, "信息差：没有写出双方的台词")
        elif _GAP_NARRATION.search(re.sub(r"「[^」]*」|“[^”]*”", "", text)):
            _reject(hit, "信息差：用旁白交代了误会")


def _check_logic(overview: str, hits: list[dict[str, Any]], *, model: str, intents: str) -> None:
    """独立核验源机制保真与目标行动成立，任何漏洞均拒绝，不允许分数抵消。"""
    todo = [hit for hit in hits if _rewrite_eligible(hit) and not hit.get("重复")]
    if not todo:
        return
    by_id: dict[int, dict[str, Any]] = {}
    for start in range(0, len(todo), SOURCE_BATCH_SIZE):
        batch = todo[start : start + SOURCE_BATCH_SIZE]
        blocks = []
        for hit in batch:
            blocks.append(
                f"### 候选{hit['候选']}（{_place_label(hit)}，地点：{_plain(hit.get('地点', ''))}）\n"
                f"- 完整源素材和映射：{_candidate_block([hit])}\n"
                f"- 声明新增条件：{json.dumps(hit.get('新增条件'), ensure_ascii=False)}\n"
                f"- 衔接：{_plain(hit['衔接'])}\n"
                f"- 回应展开：{_plain(hit['回应展开'])}"
            )
        prompt = render_prompt(
            CHECK_PROMPT_PATH,
            INTENTS=intents,
            SENTENCES=_numbered_sentences(overview),
            CANDIDATES="\n\n".join(blocks),
        )
        _, found = _call_strict(
            prompt, model=model, temperature=0.0, key="候选", expected={hit["候选"] for hit in batch},
        )
        by_id.update(found)
    for hit in todo:
        item = by_id.get(int(hit["候选"]))
        holes = item.get("漏洞")
        if not isinstance(holes, list) or any(not isinstance(value, str) or not value.strip() for value in holes):
            raise RuntimeError(f"候选{hit['候选']}核验响应缺少有效漏洞数组")
        hit["核验"] = item
        hit["漏洞"] = holes
        hit["逻辑性"] = _clamp_score(item.get("逻辑性"))
        verified = all(_as_bool(item.get(key)) for key in ("源机制一致", "人物行动成立", "接后文"))
        hit["接后文"] = _as_bool(item.get("接后文"))
        if not hit["接后文"]:
            hit["合理性"] = min(int(hit.get("合理性") or 0), MIN_FIT - 1)
        hit["核验通过"] = verified and not holes and hit["逻辑性"] >= MIN_LOGIC
        if not hit["核验通过"]:
            reason = "；".join(holes) or "源机制、行动条件或后续衔接未通过核验"
            hit["理由"] = "逻辑检查：" + reason
            _reject(hit, hit["理由"])


def _limit_tag(hit: dict[str, Any], backgrounds: list[dict[str, Any]]) -> str:
    """按已匹配位置归组，避免相同位置因查询不同绕过数量限制。"""
    position = hit.get("适配位置")
    for item in backgrounds:
        if position == item.get("position"):
            return item["name"]
    return str(hit.get("背景标签") or "")


def select_hits(
    hits: list[dict[str, Any]],
    k: int = SELECT_COUNT,
    backgrounds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """只选核验通过且合理性达标的候选。同一场留合理性最高、逻辑性次之的一条；k 是上限。"""
    for hit in hits:
        score = int(hit.get("合理性") or 0)
        if hit.get("核验通过") and not hit.get("漏洞") and score < MIN_FIT:
            reason = f"合理性 {score} 低于 {MIN_FIT}：接不上后文，或不是这一场男女主做得到的事"
            if reason not in hit["拒绝原因"]:
                hit["拒绝原因"].append(reason)
    ranked = sorted(
        hits,
        key=lambda hit: (
            -int(hit.get("合理性") or 0),
            -int(hit.get("逻辑性") or 0),
            -int(hit.get("新奇度") or 0),
        ),
    )
    picked: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    places: dict[int, list[str]] = {}
    for hit in ranked:
        if len(picked) >= k:
            break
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
    before: dict[int, list[str]] = {}
    after: dict[int, list[str]] = {}
    replaced: dict[int, str] = {}
    for hit in selected:
        anchor = int(hit.get("铺垫句", -1))
        if not 0 <= anchor < len(sentences):
            continue
        mark = f"【{_place_label(hit)}·候选{hit['候选']}】{_plain(hit['改写'])}【/改写】"
        mode = _place_mode(hit.get("落点"))
        if mode == "前面":
            before.setdefault(anchor, []).append(mark)
        elif mode == "替换":
            replaced[anchor] = mark
        else:
            after.setdefault(anchor, []).append(mark)
    parts: list[str] = []
    for idx, sentence in enumerate(sentences):
        parts.extend(before.get(idx, []))
        parts.append(replaced.get(idx, _plain(sentence)))
        parts.extend(after.get(idx, []))
    return "".join(parts)


def _object_drops(
    overview: str,
    selected: list[dict[str, Any]],
    *,
    model: str,
) -> list[tuple[dict[str, Any], str]]:
    """成稿里的物件对不上部件或做不到该动作时，删掉写出这句话的插入。"""
    if not selected:
        return []
    from modules.object_check import object_use_problems

    problems = object_use_problems(assemble_summary(overview, selected), model=model)
    drops: list[tuple[dict[str, Any], str]] = []
    seen: set[int] = set()
    for problem in problems:
        quote = str(problem.get("原文") or "")
        name = str(problem.get("名称") or "")
        part = str(problem.get("部件") or "")
        reason = "物件不成立：" + str(problem.get("理由") or f"{name}不能这样用")
        for hit in selected:
            if int(hit["候选"]) in seen:
                continue
            rewrite = str(hit.get("改写") or "")
            quoted = bool(quote) and quote in rewrite
            named = bool(name) and name in rewrite and (not part or part in rewrite)
            if not quoted and not named:
                continue
            seen.add(int(hit["候选"]))
            drops.append((hit, reason))
    return drops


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
    _, by_id = _call_strict(
        prompt, model=model, temperature=0.0, key="删除",
        expected={hit["候选"] for hit in selected}, complete=False,
    )
    drops = []
    for hit in selected:
        item = by_id.get(int(hit["候选"]))
        if item is not None:
            drops.append((hit, str(item.get("原因", "")).strip() or "整篇检查认为和别的插入冲突"))
    return drops


def _drop(hit: dict[str, Any], reason: str) -> None:
    _reject(hit, "整篇检查：" + reason)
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
    k: int = SELECT_COUNT,
) -> list[dict[str, Any]]:
    """入选的几条拼回主线整篇查，删掉冲突的再补选，补进来的下一轮接着查。"""
    for round_index in range(SET_CHECK_ROUNDS + 1):
        drops = _check_set(overview, selected, model=model, intents=intents)
        drops.extend(_object_drops(overview, selected, model=model))
        if not drops:
            return selected
        for hit, reason in drops:
            logger.info("整篇检查删掉候选%s：%s", hit["候选"], reason)
            _drop(hit, reason)
        if round_index == SET_CHECK_ROUNDS:
            return [hit for hit in selected if hit.get("入选")]
        selected = select_hits(hits, k=k, backgrounds=backgrounds)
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
        "## 正则抽出的双人场",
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
        answer.strip() or "（没有合适的插入，保留基础梗概）",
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
    max_insertions: int = SELECT_COUNT,
    retrieval_backend: str = "bge",
) -> Path:
    """检索、适配和核验后至多插入 max_insertions 条；无合适素材时原样输出。"""
    if type(max_insertions) is not int or max_insertions < 0:
        raise ValueError("max_insertions 必须是非负整数")
    if retrieval_backend not in ("bge", "lexical"):
        raise ValueError(f"未知召回方式：{retrieval_backend}")
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    source_path = workspace / BASE_FILENAME
    if not source_path.is_file():
        raise FileNotFoundError(f"缺少 world_bible：{source_path}")

    from modules.m02_world_bible import load_synopsis

    set_prompt_context(ORIGINAL_SYNOPSIS=load_synopsis(workspace))
    source_text = source_path.read_text(encoding="utf-8")
    overview = overview_body(source_text)
    if not overview:
        raise ValueError(f"world_bible 正文为空：{source_path}")
    if max_insertions:
        overview = split_overview_events(overview, model=model)

    backgrounds: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    intents = "（未插入事件）"
    tone_path = workspace / "tone_card.md"
    frame = misunderstanding_frame(tone_path.read_text(encoding="utf-8") if tone_path.is_file() else "")
    if max_insertions:
        backgrounds = extract_copresent_claims(overview)
        retrieval = [item for item in backgrounds if item.get("query")]
        hits = retrieve_similar(
            overview, library_path=library_path, index_path=index_path, backgrounds=retrieval,
            per_situation=SIMILAR_PER_CLAIM, random_per_situation=RANDOM_PER_CLAIM,
            unique=False, backend=retrieval_backend,
            gap_query=_gap_query(frame) if frame else "", gap_per_situation=GAP_PER_CLAIM,
        )
        if hits:
            intents = extract_intents(overview, model=model)
            score_hits(
                overview, hits, model=model, intents=intents, temperature=temperature,
                cache_path=workspace / SOURCE_CACHE_FILENAME, frame=frame,
            )
            selected = select_hits(hits, backgrounds=backgrounds, k=max_insertions)
            selected = check_selected(
                overview, hits, selected, model=model, intents=intents,
                backgrounds=backgrounds, k=max_insertions,
            )
    if selected:
        selected.sort(key=lambda hit: int(hit.get("铺垫句", -1)))
        # 全篇检查验收的就是这份拼接结果；不再允许模型二次改写。
        summary = assemble_summary(overview, selected)
        body = _normalize_summary(summary)
        answer = "\n".join(
            f"{idx}. {hit['改写']}（改编自候选{hit['候选']}）"
            for idx, hit in enumerate(selected, start=1)
        )
    else:
        body = source_text
        answer = "没有通过适配和核验的候选，保留基础梗概。" if max_insertions else "已关闭概述插入，保留基础梗概。"

    from modules.sentence_check import drop_illogical_sentences

    body, dropped_sentences, repaired_sentences = drop_illogical_sentences(
        body, model=model, overview=overview if selected else "", selected=selected,
    )
    if repaired_sentences:
        answer = (answer or "").rstrip() + "\n\n补上主语：\n" + "\n".join(
            f"- {item['补主语']}{item['原文']}" for item in repaired_sentences
        )
    if dropped_sentences:
        answer = (answer or "").rstrip() + "\n\n删掉不符合逻辑的句子：\n" + "\n".join(
            f"- {item['原文']}（{item['问题']}）" for item in dropped_sentences
        )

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
                    "流程版本": PIPELINE_VERSION,
                    "模型": model,
                    "状态": "已插入" if selected else "保留原稿",
                    "基础梗概SHA256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
                    "最多插入": max_insertions,
                    "实际插入": len(selected),
                    "随机补抽": True,
                    "每场相似": SIMILAR_PER_CLAIM,
                    "每场随机": RANDOM_PER_CLAIM,
                    "召回方式": retrieval_backend,
                    "概述字数": len(overview),
                    "新概述字数": len(overview_body(body)),
                    "人物意图": intents,
                    "原子主张": [
                        {
                            "序号": b.get("index"), "时间": b.get("when"), "地点": b.get("place"),
                            "人物": b.get("people"), "主张": b.get("claim"), "位置": b["position"],
                            "检索": bool(b.get("query")),
                        }
                        for b in backgrounds
                    ],
                    "候选": hits,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        logger.warning("概述反转检索 meta 写入失败", exc_info=True)
    logger.info("概述补事件完成：候选 %s 条，通过 %s 条，新概述 %s 字", len(hits), len(selected), len(overview_body(body)))
    return out_path
