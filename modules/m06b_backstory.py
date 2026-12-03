"""模块 6b：从 outline 结尾往开头逐句检查背景和动机是否已在前文交代，缺的就在前面补上，再基于补完的大纲继续往前查。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm
from modules.m01_plan import DEFAULT_EPISODE_COUNT, DEFAULT_OUTLINE_MODEL
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OUTLINE_FILENAME = "outline_E1-E10.md"
RAW_OUTLINE_FILENAME = "outline_E1-E10_pre_backstory.md"
STORY_PLAN_FILENAME = "story_plan.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
META_FILENAME = "backstory_judge.json"

WORKER_PROMPT = "stages/06b_backstory_check.md"
JUDGE_PROMPT = "judges/06b_backstory_judge.md"

KIND_NOTE = "交代"
KIND_FLASHBACK = "闪回"
KIND_VILLAIN = "反派布局"
KIND_POV = "人物视角"
MAX_CHARS = {KIND_NOTE: 60, KIND_FLASHBACK: 120, KIND_VILLAIN: 100, KIND_POV: 100}
MARKERS = {
    KIND_FLASHBACK: ("【闪回】", "【闪回结束】"),
    KIND_VILLAIN: ("【反派视角】", "【反派视角结束】"),
    KIND_POV: ("【人物视角】", "【人物视角结束】"),
}
# 需要指明视角人物的类型：闪回是谁在回忆，人物视角是谁的动机，反派布局是谁在布局。
VIEWER_KINDS = (KIND_FLASHBACK, KIND_VILLAIN, KIND_POV)
SECTION_BACKGROUND = "背景"
SECTION_MOTIVE = "动机"
SECTIONS = (SECTION_BACKGROUND, SECTION_MOTIVE)
# 每一项判「不缺」时看的字段：背景看依赖，动机看做事的人。
SECTION_SUBJECT = {SECTION_BACKGROUND: "依赖", SECTION_MOTIVE: "人物"}
SECTION_DEFAULT_KIND = {SECTION_BACKGROUND: KIND_NOTE, SECTION_MOTIVE: KIND_POV}
# 每次往前查的句数：窗口里找最靠后的缺口，补完后窗口里更前的判断作废、基于新大纲重查。
WINDOW = 8
# 原句深度 0；为原句写的补充深度 1，也要查；为补充写的补充深度 2，不再查，避免越补越多。
MAX_CHECK_DEPTH = 1
MAX_ATTEMPTS = 2
SENTENCE_END = "。！？!?"
OPEN_QUOTES = "“「『"
CLOSE_QUOTES = "”」』"


def _parse_json(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def _plain(text: str) -> str:
    """只留文字，用来核对摘抄：模型抄原文时常改动标点和空格。"""
    return re.sub(r"[\s\W_]+", "", text or "")


def _quoted(quote: str, text: str, *, min_ratio: float = 0.7) -> bool:
    """摘抄是否出自 text。模型常把几句连着抄、带上 [编号] 或「人名：」前缀，按片段核对，七成字数对得上就算。"""
    pieces = [p for p in (_plain(x) for x in re.split(r"\[\d+\]|[。！？；;，,、：:…\s]+", quote or "")) if len(p) >= 4]
    total = sum(len(p) for p in pieces)
    if total < 6:
        return False
    plain_text = _plain(text)
    found = sum(len(p) for p in pieces if p in plain_text)
    return found >= min_ratio * total


def _hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def split_events(outline: str) -> list[dict[str, Any]]:
    """按句切出事件，记下在 outline 里的起止位置；引号里的句号不断句，闪回整段算一句。"""
    events: list[dict[str, Any]] = []
    offset = 0
    for line in outline.splitlines(keepends=True):
        body = line.rstrip("\n")
        if body.strip() and not body.lstrip().startswith("#"):
            line_events: list[dict[str, Any]] = []
            i, start, depth = 0, None, 0
            while i < len(body):
                if start is None:
                    if body[i].isspace():
                        i += 1
                        continue
                    start = i
                block = next(
                    (pair for pair in MARKERS.values() if depth == 0 and body.startswith(pair[0], i)),
                    None,
                )
                if block:
                    close = body.find(block[1], i)
                    if close != -1:
                        i = close + len(block[1])
                        line_events.append({"start": start, "end": i})
                        start = None
                        continue
                ch = body[i]
                if ch in OPEN_QUOTES:
                    depth += 1
                elif ch in CLOSE_QUOTES and depth > 0:
                    depth -= 1
                    if depth == 0 and i > 0 and body[i - 1] in SENTENCE_END:
                        nxt = body[i + 1 : i + 2]
                        if not nxt or nxt not in "，,、：:；;":
                            line_events.append({"start": start, "end": i + 1})
                            start = None
                elif depth == 0 and ch in SENTENCE_END:
                    end = i + 1
                    while end < len(body) and body[end] in SENTENCE_END + CLOSE_QUOTES:
                        end += 1
                    line_events.append({"start": start, "end": end})
                    start, i = None, end
                    continue
                i += 1
            if start is not None and body[start:].strip():
                line_events.append({"start": start, "end": len(body.rstrip())})
            for n, ev in enumerate(line_events):
                events.append(
                    {
                        "start": offset + ev["start"],
                        "end": offset + ev["end"],
                        "text": body[ev["start"] : ev["end"]].strip(),
                        "last": n == len(line_events) - 1,
                    }
                )
        offset += len(line)
    for index, ev in enumerate(events, 1):
        ev["id"] = index
    return events


def numbered_outline(outline: str, events: list[dict[str, Any]]) -> str:
    out, cursor = [], 0
    for ev in events:
        out.append(outline[cursor : ev["start"]])
        out.append(f"[{ev['id']}]{ev['text']}")
        cursor = ev["end"]
    out.append(outline[cursor:])
    return "".join(out)


def _check_batch(
    ids: list[int],
    *,
    base: dict[str, str],
    feedback: str,
    model: str,
    temperature: float,
) -> dict[int, dict[str, Any]]:
    prompt = render_prompt(
        WORKER_PROMPT,
        **base,
        IDS="、".join(map(str, ids)),
        FEEDBACK=feedback or "（无）",
        MAX_NOTE=str(MAX_CHARS[KIND_NOTE]),
        MAX_FLASHBACK=str(MAX_CHARS[KIND_FLASHBACK]),
        MAX_VILLAIN=str(MAX_CHARS[KIND_VILLAIN]),
        MAX_POV=str(MAX_CHARS[KIND_POV]),
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="backstory_check"))
    rows: dict[int, dict[str, Any]] = {}
    for row in data.get("事件") or []:
        if not isinstance(row, dict):
            continue
        try:
            rid = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if rid in ids:
            rows[rid] = row
    return rows


def _verify_rows(
    rows: dict[int, dict[str, Any]],
    ids: list[int],
    *,
    outline: str,
    events: dict[int, dict[str, Any]],
) -> dict[int, str]:
    """返回要重查的句子和原因：漏判、缺背景或动机一项的，以及说「前文已交代」但引文不在这句及之前的。"""
    bad: dict[int, str] = {}
    for eid in ids:
        row = rows.get(eid)
        if row is None:
            bad[eid] = "漏了这一句，没有给判断"
            continue
        reasons = []
        for name in SECTIONS:
            sec = row.get(name)
            if not isinstance(sec, dict):
                reasons.append(f"缺「{name}」这一项")
                continue
            subject = str(sec.get(SECTION_SUBJECT[name]) or "").strip()
            if subject in ("", "无") or sec.get("前文已交代") is not True:
                continue
            quote = sec.get("前文依据") or ""
            if isinstance(quote, list):
                quote = "。".join(map(str, quote))
            if not _quoted(str(quote), outline[: events[eid]["end"]]):
                what = f"{subject}的动机「{sec.get('为什么', '')}」" if name == SECTION_MOTIVE else f"「{subject}」"
                reasons.append(
                    f"{name}：你说{what}前文已交代，但引的「{str(sec.get('前文依据') or '')[:40]}」"
                    "不在这句及之前的大纲里。找不到原文就是没交代，要写补充"
                )
        if reasons:
            bad[eid] = "；".join(reasons)
    return bad


def _section_gaps(row: dict[str, Any] | None) -> list[tuple[str, dict[str, Any]]]:
    """这一句判为「前文没交代」的项：(背景/动机, 该项内容)。"""
    out = []
    for name in SECTIONS:
        sec = (row or {}).get(name)
        if not isinstance(sec, dict) or sec.get("前文已交代") is not False:
            continue
        if str(sec.get(SECTION_SUBJECT[name]) or "").strip() in ("", "无"):
            continue
        out.append((name, sec))
    return out


def latest_gap(
    rows: dict[int, dict[str, Any]], ids: list[int]
) -> tuple[int, list[tuple[int, str, dict[str, Any]]]] | None:
    """窗口里最靠后的、有缺口的句子，和它要补的项 (写补充的句子, 背景/动机, 该项内容)。

    填了「同」的项指向窗口里更前那句的补充：用那句的补充，插在那句之前。
    """
    for eid in sorted(ids, reverse=True):
        gaps = _section_gaps(rows.get(eid))
        if not gaps:
            continue
        out = []
        for name, sec in gaps:
            if sec.get("同") in (None, ""):
                out.append((eid, name, sec))
                continue
            try:
                src = int(sec.get("同"))
            except (TypeError, ValueError):
                src = -1
            src_sec = (rows.get(src) or {}).get(name)
            if src < eid and isinstance(src_sec, dict) and src_sec.get("同") in (None, "") and src_sec.get("补充"):
                out.append((src, name, src_sec))
            else:
                out.append((eid, name, {**sec, "同": None}))
        return eid, out
    return None


def check_events(
    outline: str,
    events: list[dict[str, Any]],
    ids: list[int],
    *,
    base: dict[str, str],
    feedback: str,
    model: str,
    temperature: float,
) -> tuple[dict[int, dict[str, Any]], list[int]]:
    """ids 里每一句都要有判断；漏判或引文对不上的句子再单独查一次。"""
    by_id = {ev["id"]: ev for ev in events}
    rows = _check_batch(ids, base=base, feedback=feedback, model=model, temperature=temperature)
    bad = _verify_rows(rows, ids, outline=outline, events=by_id)
    if bad:
        recheck_ids = sorted(bad)
        note = "\n".join(f"- 第{eid}句：{reason}" for eid, reason in bad.items())
        retry = _check_batch(
            recheck_ids,
            base=base,
            feedback=(feedback + "\n" + note).strip(),
            model=model,
            temperature=temperature,
        )
        for eid in recheck_ids:
            rows.pop(eid, None)
        rows.update(retry)
        bad = _verify_rows(rows, recheck_ids, outline=outline, events=by_id)
    return rows, sorted(bad)


def build_supplements(
    gaps: list[tuple[int, str, dict[str, Any]]],
    *,
    events: list[dict[str, Any]],
    sources: str,
    character_bible: str = "",
) -> tuple[list[dict[str, Any]], list[str]]:
    """把「前文没交代」的项变成待插补充；硬检查插入位置、字数、设定依据和视角人物。"""
    by_id = {ev["id"]: ev for ev in events}
    character_names = character_bible or sources
    out: list[dict[str, Any]] = []
    issues: list[str] = []
    for eid, section, row in gaps:
        event = by_id[eid]
        kind = str(row.get("类型") or "").strip()
        kind = kind if kind in MAX_CHARS else SECTION_DEFAULT_KIND[section]
        text = str(row.get("补充") or "")
        for tag in (t for pair in MARKERS.values() for t in pair):
            text = text.replace(tag, "")
        text = text.strip()
        label = f"第{eid}句「{event['text'][:24]}」的{section}补充"
        actor = str(row.get("人物") or "").strip() if section == SECTION_MOTIVE else ""
        if not text:
            issues.append(f"{label}：说缺「{row.get('缺什么', '')}」但没写补充")
            continue
        if len(text) > MAX_CHARS[kind]:
            issues.append(f"{label}有 {len(text)} 字，{kind}最多 {MAX_CHARS[kind]} 字")
            continue
        try:
            at = int(row.get("插在", eid))
        except (TypeError, ValueError):
            at = eid
        if not 1 <= at <= eid:
            issues.append(f"{label}插在第{at}句之前，晚于事件本身，只能插在第{eid}句或更早")
            continue
        basis = str(row.get("设定依据") or "").strip()
        if basis and not _quoted(basis, sources):
            issues.append(f"{label}的设定依据「{basis[:30]}」不是设定原文；设定里没有就留空")
            continue
        viewer = str(row.get("视角人物") or "").strip() or (actor if kind in VIEWER_KINDS else "")
        if kind in (KIND_POV, KIND_VILLAIN) and actor and viewer != actor:
            issues.append(f"{label}补的是「{actor}」的动机，{kind}的视角人物应是{actor}，写成了「{viewer}」")
            continue
        if kind in VIEWER_KINDS:
            if not viewer or viewer not in character_names:
                issues.append(f"{label}是{kind}，视角人物「{viewer}」不是人物设定里的人")
                continue
            if viewer not in text:
                issues.append(f"{label}是{kind}，正文里要写出视角人物「{viewer}」")
                continue
        plain_text = _plain(text)
        if any(plain_text in _plain(it["补充"]) or _plain(it["补充"]) in plain_text for it in out):
            continue
        if kind == KIND_NOTE and text[-1] not in SENTENCE_END + CLOSE_QUOTES:
            text += "。"
        out.append(
            {
                "事件id": eid,
                "事件": event["text"],
                "检查项": section,
                "缺什么": str(row.get("缺什么") or "").strip()
                or (f"{actor}为什么{row.get('做了什么', '')}" if actor else ""),
                "类型": kind,
                "视角人物": viewer,
                "插在id": at,
                "插在": by_id[at]["text"],
                "补充": text,
                "设定依据": basis,
                "_pos": by_id[at]["start"],
            }
        )
    return out, issues


def _render(item: dict[str, Any]) -> str:
    if item["类型"] in MARKERS:
        open_tag, close_tag = MARKERS[item["类型"]]
        return f"{open_tag}{item['补充']}{close_tag}"
    return item["补充"]


def insert_supplements(outline: str, items: list[dict[str, Any]], *, for_review: bool = False) -> str:
    """for_review 时用〔待审补充N〕包起来，评审才分得清哪些是大纲原有的、哪些是正在审的。"""
    out = outline
    numbered = list(enumerate(items, 1))
    # 同一位置插多条时，先插事件靠后的，最后读起来按事件顺序排。
    for n, item in sorted(numbered, key=lambda x: (x[1]["_pos"], x[1]["事件id"]), reverse=True):
        pos = item["_pos"]
        text = f"〔待审补充{n}〕{_render(item)}〔/待审补充{n}〕" if for_review else _render(item)
        out = out[:pos] + text + out[pos:]
    return out


def _mark_inserted(outline: str, inserted: list[dict[str, Any]]) -> str:
    """把之前已插入的补充用〔已插补充M〕标出来，评审要判断重复、矛盾和被新补充覆盖。"""
    out = outline
    for m, item in enumerate(inserted, 1):
        rendered = _render(item)
        idx = out.find(rendered)
        if idx != -1:
            out = out[:idx] + f"〔已插补充{m}〕{rendered}〔/已插补充{m}〕" + out[idx + len(rendered) :]
    return out


def judge_supplements(
    items: list[dict[str, Any]],
    *,
    outline: str,
    inserted: list[dict[str, Any]],
    base: dict[str, str],
    model: str,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], list[str], list[int]]:
    """返回 (通过的补充, 未通过的原因, 被这次补充完全覆盖、可以删掉的已插补充下标)。"""
    if not items:
        return [], [], []
    listed = "\n".join(
        f"{i}. 事件：{it['事件']}\n   检查项：{it['检查项']}；缺什么：{it['缺什么']}\n"
        f"   类型：{it['类型']}{('（视角人物：' + it['视角人物'] + '）') if it['视角人物'] else ''}；插在「{it['插在'][:40]}」之前\n"
        f"   补充：{it['补充']}\n   设定依据：{it['设定依据'] or '（推断）'}"
        for i, it in enumerate(items, 1)
    )
    prior = "\n".join(f"{m}. {it['补充']}" for m, it in enumerate(inserted, 1)) or "（无）"
    prompt = render_prompt(
        JUDGE_PROMPT,
        WORLD_BIBLE=base["WORLD_BIBLE"],
        CHARACTER_BIBLE=base["CHARACTER_BIBLE"],
        STORY_PLAN=base["STORY_PLAN"],
        OUTLINE=_mark_inserted(insert_supplements(outline, items, for_review=True), inserted).strip(),
        SUPPLEMENTS=listed,
        INSERTED=prior,
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="backstory_judge"))
    by_id: dict[int, dict[str, Any]] = {}
    for row in data.get("核对") or []:
        if isinstance(row, dict):
            try:
                by_id[int(row.get("id"))] = row
            except (TypeError, ValueError):
                continue
    passed: list[dict[str, Any]] = []
    problems: list[str] = []
    for i, item in enumerate(items, 1):
        row = by_id.get(i, {})
        if row.get("通过") is True:
            passed.append(item)
        else:
            note = str(row.get("问题") or "评审没有给出结论").strip()
            problems.append(f"「{item['事件'][:24]}」缺「{item['缺什么']}」的补充「{item['补充'][:30]}」未通过：{note}")
    covered: list[int] = []
    if passed:
        for value in data.get("被覆盖") or []:
            try:
                m = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= m <= len(inserted) and m - 1 not in covered:
                covered.append(m - 1)
    return passed, problems, covered


def _load_raw_outline(workspace: Path) -> str:
    """当前大纲就是本步上次的产出时，从插入前的备份重来；否则当前大纲是新的，覆盖备份。"""
    current = (workspace / OUTLINE_FILENAME).read_text(encoding="utf-8")
    raw_path = workspace / RAW_OUTLINE_FILENAME
    meta_path = workspace / META_FILENAME
    if raw_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        if meta.get("output_hash") == _hash(current):
            return raw_path.read_text(encoding="utf-8")
    raw_path.write_text(current, encoding="utf-8")
    return current


def _public(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def run_backstory(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_OUTLINE_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """读 outline + 设定 → 从结尾往开头查 → 找到最靠后的缺口就写补充、硬检查 + Judge、插回 → 基于补完的大纲继续往前查。

    boundary 之后的句子都已查过；每补一次，boundary 移到这个事件开头，它前面（含刚插的补充）基于新大纲重查。
    插入前的大纲另存为 outline_E1-E10_pre_backstory.md。
    """
    workspace = Path(workspace_dir)
    required = [workspace / OUTLINE_FILENAME, workspace / STORY_PLAN_FILENAME]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    raw_outline = _load_raw_outline(workspace)
    story_plan = (workspace / STORY_PLAN_FILENAME).read_text(encoding="utf-8")
    character_path = workspace / CHARACTER_BIBLE_FILENAME
    character_bible = character_path.read_text(encoding="utf-8") if character_path.is_file() else ""
    world_bible = load_world_bible(workspace)
    if worldview.strip():
        world_bible = f"### 世界观原文\n{worldview.strip()}\n\n### 扩写设定\n{world_bible.strip()}"
    sources = "\n".join([world_bible, character_bible, story_plan])
    judge_model_name = (judge_model or model or DEFAULT_OUTLINE_MODEL).strip()
    settings = {
        "WORLD_BIBLE": world_bible.strip() or "（无）",
        "CHARACTER_BIBLE": character_bible.strip() or "（无）",
        "STORY_PLAN": story_plan.strip(),
    }

    outline = raw_outline
    boundary = len(outline)
    depth: dict[str, int] = {}
    inserted: list[dict[str, Any]] = []
    replaced: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    max_steps = 4 * len(split_events(raw_outline)) + 10
    while len(steps) < max_steps:
        events = split_events(outline)
        pending = [ev for ev in events if ev["end"] <= boundary and depth.get(ev["text"], 0) <= MAX_CHECK_DEPTH]
        if not pending:
            break
        window = pending[-WINDOW:]
        ids = [ev["id"] for ev in window]
        by_id = {ev["id"]: ev for ev in events}
        base = {**settings, "OUTLINE": numbered_outline(outline, events).strip()}
        rows, unverified = check_events(
            outline, events, ids, base=base, feedback="", model=model, temperature=temperature
        )
        step: dict[str, Any] = {"step": len(steps) + 1, "checked": ids, "unverified": unverified}
        steps.append(step)
        found = latest_gap(rows, ids)
        if found is None:
            boundary = window[0]["start"]
            logger.info("backstory step=%s ids=%s-%s no gap", step["step"], ids[0], ids[-1])
            continue

        eid, gaps = found
        event = by_id[eid]
        step["event"] = {"id": eid, "text": event["text"]}
        passed: list[dict[str, Any]] = []
        covered: list[int] = []
        rejected: list[str] = []
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                rows, _ = check_events(
                    outline,
                    events,
                    [eid],
                    base=base,
                    feedback="\n".join(f"- {line}" for line in rejected[-6:]),
                    model=model,
                    temperature=temperature,
                )
                again = latest_gap(rows, [eid])
                if again is None:
                    break
                gaps = again[1]
            candidates, issues = build_supplements(
                gaps, events=events, sources=sources, character_bible=character_bible
            )
            passed, problems, covered = judge_supplements(
                candidates, outline=outline, inserted=inserted, base=base, model=judge_model_name
            )
            rejected.extend(issues + problems)
            if passed:
                break

        before = len(outline)
        if passed:
            outline = insert_supplements(outline, passed)
            boundary = event["start"] + len(outline) - before
            for idx in sorted(covered, reverse=True):
                old = inserted[idx]
                rendered = _render(old)
                pos = outline.find(rendered, boundary)
                if pos == -1:
                    continue
                outline = outline[:pos] + outline[pos + len(rendered) :]
                replaced.append({**_public(old), "被第几步取代": step["step"]})
                inserted.pop(idx)
            child_depth = depth.get(event["text"], 0) + 1
            for it in passed:
                rendered = _render(it)
                for piece in [rendered, *(ev["text"] for ev in split_events(rendered))]:
                    depth[piece] = child_depth
                inserted.append({**it, "步骤": step["step"]})
        else:
            boundary = event["start"]
        step.update(
            {
                "gaps": len(gaps),
                "passed": [it["补充"] for it in passed],
                "replaced": len([r for r in replaced if r["被第几步取代"] == step["step"]]),
                "rejected": rejected,
            }
        )
        logger.info(
            "backstory step=%s event=%s gaps=%s passed=%s replaced=%s rejected=%s",
            step["step"],
            eid,
            len(gaps),
            len(passed),
            step["replaced"],
            len(rejected),
        )

    out_path = workspace / OUTLINE_FILENAME
    out_path.write_text(outline, encoding="utf-8")
    skipped = [s for s in steps if s.get("event") and not s.get("passed")]
    try:
        (workspace / META_FILENAME).write_text(
            json.dumps(
                {
                    "inserted": [_public(it) for it in inserted],
                    "replaced": replaced,
                    "steps": steps,
                    "remaining_gaps": len(skipped),
                    "feedback": "\n".join(line for s in skipped for line in s["rejected"]),
                    "added_chars": len(outline) - len(raw_outline),
                    "output": str(out_path),
                    "output_hash": _hash(outline),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
