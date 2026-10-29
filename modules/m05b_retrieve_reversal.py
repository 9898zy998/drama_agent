"""按 story_plan 逐集处境，从反转库检索主反转，写入 retrieval_reversal.md。

查询文本只用该集的事件名、起因、行动，不含结果，避免检索到结局已经相同的样本。
男女主感情阶段先缩小候选：两侧都相同优先；不足时放宽到相邻阶段；再不足则不限阶段。
排序用 bge-m3 对「事件摘要」的余弦相似度。索引缓存在反转库目录，库文件不变则复用。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from modules.m05_retrieve_emotion import STAGE_PROGRESSION, parse_directed_stage_arcs

logger = logging.getLogger(__name__)

LIBRARY_PATH = Path("/data/flux/zhangruizhi/Agent数据集/反转库/反转库.json")
INDEX_PATH = LIBRARY_PATH.with_name("主反转_bge_m3.npz")
MODEL_PATH = "/data/flux/model/bge-m3"
MAX_LENGTH = 512
EMBED_BATCH = 16
MIN_CANDIDATES = 20
HITS_PER_EPISODE = 2

RETRIEVAL_FILENAME = "retrieval_reversal.md"
META_FILENAME = "retrieval_reversal_meta.json"
STORY_PLAN_FILENAME = "story_plan.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"

# 疏离不在推进序列里，只和确认、深情相邻
_ISOLATED = "疏离"

_EP_RE = re.compile(r"^###\s*第\s*(\d+)\s*集[：:]\s*(.+)$", re.M)
_FIELD_RE = re.compile(r"^-\s*\*\*(起因|行动)\*\*[：:]\s*(.+)$", re.M)
_STAGE_RE = re.compile(
    r"^[ \t]*[-*+][ \t]*\**[ \t]*([^\n：:*]+?)\s*对\s*([^\n：:*]+?)"
    r"[ \t]*\**[ \t]*[：:][ \t]*\**\s*(\S+)",
    re.M,
)
_ROLE_RE = re.compile(r"^##\s*\d*\.?\s*(.+)$", re.M)


def _neighbors(stage: str) -> set[str]:
    if stage == _ISOLATED:
        return {"确认", "深情"}
    if stage not in STAGE_PROGRESSION:
        return set()
    i = STAGE_PROGRESSION.index(stage)
    near = set()
    if i > 0:
        near.add(STAGE_PROGRESSION[i - 1])
    if i + 1 < len(STAGE_PROGRESSION):
        near.add(STAGE_PROGRESSION[i + 1])
    if stage in ("确认", "深情"):
        near.add(_ISOLATED)
    return near


def _library_digest(rows: list[dict[str, Any]]) -> str:
    blob = "\n".join(str(r.get("事件摘要", "")) for r in rows)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_main_reversals(path: Path = LIBRARY_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("反转") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"反转库缺少「反转」数组: {path}")
    main = []
    for row in rows:
        if not isinstance(row, dict) or row.get("强度") != "主反转":
            continue
        summary = str(row.get("事件摘要", "")).strip()
        if not summary:
            continue
        relation = row.get("男女主关系") or {}
        main.append(
            {
                "剧": str(row.get("剧", "")),
                "集号": row.get("集号"),
                "场景类型": str(row.get("场景类型", "")).strip(),
                "事件摘要": summary,
                "反转前": str(row.get("反转前", "")).strip(),
                "反转后结果": str(row.get("反转后结果", "")).strip(),
                "男主对女主阶段": str(relation.get("男主对女主阶段", "")),
                "女主对男主阶段": str(relation.get("女主对男主阶段", "")),
            }
        )
    if not main:
        raise ValueError(f"反转库中没有主反转: {path}")
    return main


def _load_embedder():
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("加载 bge-m3: %s -> %s", MODEL_PATH, device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModel.from_config(config)
    state = torch.load(
        f"{MODEL_PATH}/pytorch_model.bin", map_location=device, weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model, tokenizer, device


def _embed(model, tokenizer, device, texts: list[str]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    chunks = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state[:, 0, :]
        chunks.append(F.normalize(hidden, p=2, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def ensure_index(
    library_path: Path = LIBRARY_PATH, index_path: Path = INDEX_PATH
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """返回主反转记录与已归一化的向量。库内容变化时重建索引。"""
    rows = load_main_reversals(library_path)
    digest = _library_digest(rows)
    if index_path.is_file():
        cached = np.load(index_path, allow_pickle=False)
        meta = json.loads(str(cached["meta"]))
        if meta.get("digest") == digest and int(cached["emb"].shape[0]) == len(rows):
            return rows, cached["emb"]

    if not Path(MODEL_PATH).is_dir():
        raise FileNotFoundError(f"找不到 bge-m3: {MODEL_PATH}")
    model, tokenizer, device = _load_embedder()
    emb = _embed(model, tokenizer, device, [r["事件摘要"] for r in rows])
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        index_path,
        emb=emb,
        meta=np.array(json.dumps({"digest": digest, "count": len(rows)}, ensure_ascii=False)),
    )
    logger.info("反转索引已写入 %s （%s 条）", index_path, len(rows))
    return rows, emb


def parse_leads(character_bible: str) -> tuple[str, str]:
    """从 character_bible 取定位为男主、女主的姓名。找不到返回空串。"""
    male = female = ""
    for match in _ROLE_RE.finditer(character_bible or ""):
        name = match.group(1).strip()
        end = character_bible.find("\n## ", match.end())
        block = character_bible[match.end() : end if end != -1 else len(character_bible)]
        role = ""
        role_m = re.search(r"定位\**[ \t]*[：:][ \t]*([^\n]+)", block)
        if role_m:
            role = role_m.group(1).split("、", 1)[0].strip()
        if role == "男主" and not male:
            male = name
        elif role == "女主" and not female:
            female = name
    return male, female


def parse_opening_stages(story_plan: str, male: str, female: str) -> tuple[str, str] | None:
    """读 story_plan「进入状态」里男女主互指的阶段，返回 (男主对女主, 女主对男主)。"""
    if not male or not female:
        return None
    section = story_plan or ""
    head = re.search(r"^##\s*进入状态\s*$", section, re.M)
    if head:
        tail = re.search(r"^##\s+", section[head.end() :], re.M)
        section = section[head.end() : head.end() + tail.start()] if tail else section[head.end() :]
    directed: dict[tuple[str, str], str] = {}
    for match in _STAGE_RE.finditer(section):
        directed[(match.group(1).strip(), match.group(2).strip())] = match.group(3).strip()
    m2f = directed.get((male, female))
    f2m = directed.get((female, male))
    if not m2f or not f2m:
        return None
    return m2f, f2m


def lead_stage_arc(character_bible: str, male: str, female: str) -> tuple[str, str] | None:
    """返回 (男主对女主的结束阶段, 女主对男主的结束阶段)。解析不到返回 None。"""
    m2f = f2m = None
    for arc in parse_directed_stage_arcs(character_bible or ""):
        if {arc.a_name, arc.b_name} != {male, female}:
            continue
        if arc.a_name == male and arc.b_name == female:
            m2f = arc.end
        elif arc.a_name == female and arc.b_name == male:
            f2m = arc.end
    if m2f and f2m:
        return m2f, f2m
    return None


def parse_episode_queries(story_plan: str) -> list[dict[str, Any]]:
    """逐集取出事件名、起因、行动，拼成检索查询。不含回应和结果。"""
    matches = list(_EP_RE.finditer(story_plan or ""))
    episodes = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(story_plan)
        block = story_plan[match.end() : end]
        fields = {m.group(1): m.group(2).strip() for m in _FIELD_RE.finditer(block)}
        title = re.sub(r"（改编素材[^）]*）", "", match.group(2)).strip()
        title = re.sub(r"【[^】]*】", "", title).strip()
        cause = fields.get("起因", "")
        action = fields.get("行动", "")
        query = f"{title}。起因：{cause}。行动：{action}".strip("。")
        episodes.append(
            {"集号": int(match.group(1)), "标题": title, "查询": query}
        )
    return episodes


def _candidate_indices(
    rows: list[dict[str, Any]], stage: tuple[str, str] | None
) -> tuple[list[int], str]:
    all_idx = list(range(len(rows)))
    if stage is None:
        return all_idx, "不限阶段"
    male_stage, female_stage = stage
    exact = [
        i
        for i, row in enumerate(rows)
        if row["男主对女主阶段"] == male_stage and row["女主对男主阶段"] == female_stage
    ]
    if len(exact) >= MIN_CANDIDATES:
        return exact, f"{male_stage}|{female_stage}"
    male_ok = {male_stage, *_neighbors(male_stage)}
    female_ok = {female_stage, *_neighbors(female_stage)}
    widened = [
        i
        for i, row in enumerate(rows)
        if row["男主对女主阶段"] in male_ok and row["女主对男主阶段"] in female_ok
    ]
    if len(widened) >= MIN_CANDIDATES:
        return widened, f"{male_stage}|{female_stage}及相邻"
    return all_idx, "不限阶段"


def _pick_many(
    ranked: list[tuple[float, int]],
    used: set[int],
    k: int,
) -> list[tuple[float, int]]:
    """按相似度从高到低取 k 条，已用过的不重复。"""
    picked = []
    for item in ranked:
        if item[1] in used:
            continue
        picked.append(item)
        if len(picked) >= k:
            break
    return picked


def retrieve(
    story_plan: str,
    character_bible: str,
    *,
    library_path: Path = LIBRARY_PATH,
    index_path: Path = INDEX_PATH,
    hits_per_episode: int = HITS_PER_EPISODE,
    rows: list[dict[str, Any]] | None = None,
    emb: np.ndarray | None = None,
    query_emb: np.ndarray | None = None,
) -> tuple[str, dict[str, Any]]:
    if rows is None or emb is None:
        rows, emb = ensure_index(library_path, index_path)
    episodes = parse_episode_queries(story_plan)
    male, female = parse_leads(character_bible)
    opening = parse_opening_stages(story_plan, male, female)
    ending = lead_stage_arc(character_bible, male, female)
    if not episodes:
        pack = (
            "# 反转素材（retrieve_reversal）\n\n"
            "（未能从 story_plan 解析出逐集节点，本段不使用反转素材）"
        )
        return pack, {"男主": male, "女主": female, "样本": []}

    if query_emb is None:
        model, tokenizer, device = _load_embedder()
        query_emb = _embed(model, tokenizer, device, [ep["查询"] for ep in episodes])
    queries = query_emb
    half = episodes[len(episodes) // 2]["集号"] if ending and ending != opening else None

    used: set[int] = set()
    chosen = []
    for ep, query_vec in zip(episodes, queries):
        stage = opening
        if half is not None and ep["集号"] > half and ending:
            stage = ending
        pool, stage_label = _candidate_indices(rows, stage)
        scores = emb[pool] @ query_vec
        order = np.argsort(-scores)
        ranked = [(float(scores[pos]), pool[int(pos)]) for pos in order]
        hits = _pick_many(ranked, used, hits_per_episode)
        for rank, (score, idx) in enumerate(hits, start=1):
            used.add(idx)
            row = rows[idx]
            chosen.append(
                {
                    "集号": ep["集号"],
                    "标题": ep["标题"],
                    "候选": rank,
                    "查询": ep["查询"],
                    "阶段": stage_label,
                    "相似度": round(score, 4),
                    "来源剧": row["剧"],
                    "来源集号": row["集号"],
                    "场景类型": row["场景类型"],
                    "事件摘要": row["事件摘要"],
                    "反转前": row["反转前"],
                    "反转后结果": row["反转后结果"],
                }
            )
    meta = {
        "男主": male,
        "女主": female,
        "开场阶段": list(opening) if opening else None,
        "结束阶段": list(ending) if ending else None,
        "样本": [
            {
                "集号": item["集号"],
                "标题": item["标题"],
                "候选": item["候选"],
                "阶段": item["阶段"],
                "相似度": item["相似度"],
                "来源剧": item["来源剧"],
                "来源集号": item["来源集号"],
                "场景类型": item["场景类型"],
            }
            for item in chosen
        ],
    }
    return _format_pack(chosen, male, female, hits_per_episode), meta


def _format_pack(
    chosen: list[dict[str, Any]], male: str, female: str, hits_per_episode: int
) -> str:
    if hits_per_episode <= 1:
        how = "每集一条候选。"
        pick = "还没有翻转的集，用这条改编。场景对不上也不要整条弃用。"
    else:
        how = f"每集{hits_per_episode}条候选，按贴合程度排列。"
        pick = (
            f"还没有翻转的集，从这{hits_per_episode}条里选更贴的一条改编，不要多条都写进去。"
            "场景对不上也不要整条弃用。"
        )
    lines = [
        "# 反转素材（retrieve_reversal）",
        "",
        f"- {how}只借「反转前的旧判断 → 反转后的当场后果」这一落差。",
        "- 人物、道具、起因换成本剧的。不把样本里的情节再演一遍，不因此改掉主线已经规定的关键结果。",
        f"- 该集主线里已经有翻转的，候选不必再套。{pick}",
        "",
    ]
    if male and female:
        lines.append(f"- 男主：{male}；女主：{female}。样本里的「男主」「女主」落地时换成这两人。")
        lines.append("")
    if not chosen:
        lines.append("（未检索到可用样本）")
        return "\n".join(lines)
    for item in chosen:
        head = f"## 第{item['集号']}集 {item['标题']}"
        if hits_per_episode > 1:
            head += f" · 候选{item['候选']}"
        lines.append(head)
        lines.append(f"- 场景类型：{item['场景类型']}")
        lines.append(f"- 事件摘要：{item['事件摘要']}")
        lines.append(f"- 反转前：{item['反转前']}")
        lines.append(f"- 反转后结果：{item['反转后结果']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_retrieve_reversal(
    workspace_dir: str | Path,
    *,
    library_path: Path = LIBRARY_PATH,
    index_path: Path = INDEX_PATH,
) -> Path:
    """读 story_plan + character_bible → 逐集检索主反转 → 落盘 retrieval_reversal.md。"""
    workspace = Path(workspace_dir)
    story_path = workspace / STORY_PLAN_FILENAME
    character_path = workspace / CHARACTER_BIBLE_FILENAME
    missing = [str(p) for p in (story_path, character_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    pack, meta = retrieve(
        story_path.read_text(encoding="utf-8"),
        character_path.read_text(encoding="utf-8"),
        library_path=library_path,
        index_path=index_path,
    )
    out_path = workspace / RETRIEVAL_FILENAME
    out_path.write_text(pack, encoding="utf-8")
    try:
        (workspace / META_FILENAME).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        logger.warning("反转检索 meta 写入失败", exc_info=True)
    return out_path
