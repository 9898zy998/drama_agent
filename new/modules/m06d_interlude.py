"""模块 6d：在大纲里插闪回、梦境，切开连续几集同一地点的戏，补人物过往。"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm
from modules.m01_plan import DEFAULT_OUTLINE_MODEL
from modules.m02b_world_reversal import load_world_bible
from modules.m06b_backstory import (
    KIND_DREAM,
    KIND_FLASHBACK,
    MARKERS,
    SENTENCE_END,
    _parse_json,
    _plain,
    _quoted,
    split_events,
)
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OUTLINE_FILENAME = "outline_E1-E10.md"
RAW_OUTLINE_FILENAME = "outline_E1-E10_pre_interlude.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
META_FILENAME = "interlude.json"
PROMPT = "stages/06d_interlude.md"

KINDS = (KIND_FLASHBACK, KIND_DREAM)
MAX_COUNT = 3
MAX_CHARS = 100
MAX_REACTION_CHARS = 50
# 连续这么多集在同一地点，中间必须插一条。
LONG_RUN = 3
MAX_ATTEMPTS = 2


def _hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _with_episodes(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    episode = 1
    for ev in events:
        ev["集"] = episode
        if ev["last"]:
            episode += 1
    return events


def _numbered(events: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for ev in events:
        if not lines or ev["集"] != events[ev["id"] - 2]["集"]:
            lines.append(f"E{ev['集']}：")
        lines[-1] += f"[{ev['id']}]{ev['text']}"
    return "\n\n".join(lines)


def _is_block(text: str) -> bool:
    return any(text.startswith(open_tag) for open_tag, _ in MARKERS.values())


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def long_runs(scenes: dict[int, str], episode_count: int) -> list[list[int]]:
    """连续 LONG_RUN 集及以上在同一地点的段。地点名互相包含或前两个字相同（超市货架区/超市零食区）就算同一处。"""

    def same(a: str, b: str) -> bool:
        a, b = _plain(a), _plain(b)
        return bool(a and b) and (a in b or b in a or a[:2] == b[:2])

    runs: list[list[int]] = []
    current: list[int] = []
    for n in range(1, episode_count + 1):
        if current and same(scenes.get(current[-1], ""), scenes.get(n, "")):
            current.append(n)
        else:
            current = [n]
            runs.append(current)
    return [r for r in runs if len(r) >= LONG_RUN]


def check_items(
    items: list[Any], *, events: list[dict[str, Any]], sources: str, character_bible: str
) -> tuple[list[dict[str, Any]], list[str]]:
    by_id = {ev["id"]: ev for ev in events}
    passed: list[dict[str, Any]] = []
    issues: list[str] = []
    used: set[int] = set()
    for i, raw in enumerate(items, 1):
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("类型") or "").strip()
        text = str(raw.get("插叙") or "").strip()
        for pair in MARKERS.values():
            for tag in pair:
                text = text.replace(tag, "")
        reaction = str(raw.get("反应") or "").strip()
        viewer = str(raw.get("视角人物") or "").strip()
        at = by_id.get(_as_int(raw.get("插在")) or 0)
        label = f"第{i}条插叙"
        if kind not in KINDS:
            issues.append(f"{label}类型只能是闪回或梦境")
            continue
        if at is None or _is_block(at["text"]):
            issues.append(f"{label}的「插在」要填大纲里一句普通叙述的编号")
            continue
        if at["last"]:
            issues.append(f"{label}插在 E{at['集']} 最后一句之后，会顶掉集尾钩子；换成这一集更前面的句子")
            continue
        if at["集"] in used:
            issues.append(f"E{at['集']} 已经有一条插叙，每集最多一条")
            continue
        if not text or len(text) > MAX_CHARS:
            issues.append(f"{label}有 {len(text)} 字，要写 1–2 个镜头，不超过 {MAX_CHARS} 字")
            continue
        if not reaction or len(reaction) > MAX_REACTION_CHARS:
            issues.append(f"{label}的「反应」要写一句，不超过 {MAX_REACTION_CHARS} 字")
            continue
        if not viewer or viewer not in character_bible or viewer not in text:
            issues.append(f"{label}的视角人物「{viewer}」要是人物设定里的人，并写进插叙")
            continue
        if kind == KIND_FLASHBACK:
            basis = raw.get("依据")
            src = by_id.get(_as_int(basis) or 0)
            if src is not None:
                if src["集"] >= at["集"]:
                    issues.append(f"{label}的依据第{src['id']}句不在更早的集里；闪回要回到前面几集演过的戏或设定里的过往")
                    continue
            elif not _quoted(str(basis or ""), sources):
                issues.append(f"{label}的依据「{str(basis or '')[:30]}」既不是前面的句子编号，也不是设定原文")
                continue
        drop = by_id.get(_as_int(raw.get("替换")) or 0)
        if drop is not None and (drop["集"] != at["集"] or drop["last"] or drop["id"] == at["id"] or _is_block(drop["text"])):
            drop = None
        if reaction[-1] not in SENTENCE_END + "”」":
            reaction += "。"
        open_tag, close_tag = MARKERS[kind]
        used.add(at["集"])
        passed.append(
            {
                "类型": kind,
                "集": at["集"],
                "插在id": at["id"],
                "插在": at["text"],
                "视角人物": viewer,
                "插叙": text,
                "反应": reaction,
                "依据": raw.get("依据"),
                "替换": drop["text"] if drop else "",
                "_insert": (at["end"], f"{open_tag}{text}{close_tag}{reaction}"),
                "_drop": (drop["start"], drop["end"]) if drop else None,
            }
        )
    return passed[:MAX_COUNT], issues


def apply_items(outline: str, items: list[dict[str, Any]]) -> str:
    edits: list[tuple[int, int, str]] = []
    for it in items:
        pos, text = it["_insert"]
        edits.append((pos, pos, text))
        if it["_drop"]:
            edits.append((*it["_drop"], ""))
    for start, end, text in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        outline = outline[:start] + text + outline[end:]
    return outline


def _load_raw_outline(workspace: Path) -> str:
    current = (workspace / OUTLINE_FILENAME).read_text(encoding="utf-8")
    raw_path, meta_path = workspace / RAW_OUTLINE_FILENAME, workspace / META_FILENAME
    if raw_path.is_file() and meta_path.is_file():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("output_hash") == _hash(current):
                return raw_path.read_text(encoding="utf-8")
        except Exception:
            pass
    raw_path.write_text(current, encoding="utf-8")
    return current


def run_interlude(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_OUTLINE_MODEL,
    temperature: float = 0.3,
    episode_count: int = 10,
) -> Path:
    workspace = Path(workspace_dir)
    outline = _load_raw_outline(workspace)
    character_path = workspace / CHARACTER_BIBLE_FILENAME
    character_bible = character_path.read_text(encoding="utf-8") if character_path.is_file() else ""
    world_bible = load_world_bible(workspace)
    if worldview.strip():
        world_bible = f"### 世界观原文\n{worldview.strip()}\n\n### 扩写设定\n{world_bible.strip()}"
    sources = "\n".join([world_bible, character_bible])
    events = _with_episodes(split_events(outline))

    feedback = ""
    best: tuple[tuple[int, int], list[dict[str, Any]], dict[int, str], list[str]] | None = None
    for attempt in range(MAX_ATTEMPTS):
        prompt = render_prompt(
            PROMPT,
            CHARACTER_BIBLE=character_bible.strip() or "（无）",
            WORLD_BIBLE=world_bible.strip() or "（无）",
            OUTLINE=_numbered(events),
            FEEDBACK=feedback or "（无）",
            MAX_COUNT=str(MAX_COUNT),
            MAX_CHARS=str(MAX_CHARS),
        )
        data = _parse_json(call_llm(prompt, model, temperature, tag="interlude"))
        raw_scenes = data.get("逐集场景") if isinstance(data.get("逐集场景"), dict) else {}
        scenes = {n: str(v) for k, v in raw_scenes.items() if (n := _as_int(k)) is not None}
        items, issues = check_items(
            data.get("插叙") or [], events=events, sources=sources, character_bible=character_bible
        )
        covered = {it["集"] for it in items}
        for run in long_runs(scenes, episode_count):
            if not covered & set(run[1:]):
                issues.append(
                    f"E{run[0]}-E{run[-1]} 连续 {len(run)} 集都在「{scenes[run[0]]}」，"
                    f"要在 E{run[1]}-E{run[-1]} 里插一条把这场戏切开"
                )
        rank = (-len([x for x in issues if "连续" in x]), len(items))
        if best is None or rank > best[0]:
            best = (rank, items, scenes, issues)
        logger.info("interlude attempt=%s items=%s issues=%s", attempt + 1, len(items), len(issues))
        if not issues:
            break
        feedback = "\n".join(f"- {x}" for x in issues)

    assert best is not None
    _, items, scenes, issues = best
    result = apply_items(outline, items)
    out_path = workspace / OUTLINE_FILENAME
    out_path.write_text(result, encoding="utf-8")
    (workspace / META_FILENAME).write_text(
        json.dumps(
            {
                "逐集场景": scenes,
                "插叙": [{k: v for k, v in it.items() if not k.startswith("_")} for it in items],
                "issues": issues,
                "model": model,
                "output_hash": _hash(result),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path
