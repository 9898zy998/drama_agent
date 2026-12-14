"""模块 6b：先按播放顺序盲看并修正出场戏，再从结尾倒查背景与动机，最后补互动铺垫。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm
from modules.m01_plan import DEFAULT_EPISODE_COUNT, DEFAULT_OUTLINE_MODEL
from modules.m02_world_bible import load_synopsis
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
SETUP_PROMPT = "stages/06b_setup.md"
SETUP_MAX = 180
MAX_SETUPS = 8
MAX_SETUPS_PER_EVENT = 3
_SETTLED_RELATIONSHIP = re.compile(
    r"求婚|领证|结婚证|结婚登记|答应[^。\n]{0,12}婚|公开(?:恋情|关系)|"
    r"确定关系|成为(?:夫妻|伴侣)|彼此承认|双方都承认|关系就此定下|隐婚|"
    r"情感阶段(?:.|\n){0,240}?确认"
)

KIND_NOTE = "交代"
KIND_FLASHBACK = "闪回"
KIND_VILLAIN = "反派布局"
KIND_POV = "人物视角"
KIND_DREAM = "梦境"
MAX_CHARS = {KIND_NOTE: 60, KIND_FLASHBACK: 120, KIND_VILLAIN: 100, KIND_POV: 100}
MARKERS = {
    KIND_FLASHBACK: ("【闪回】", "【闪回结束】"),
    KIND_DREAM: ("【梦境】", "【梦境结束】"),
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
EXPOSITION = re.compile(r"(?:旁白|内心独白|画外音|心想|心中暗想|心里盘算|\bOS)\s*[：:）】]", re.I)
FLASHBACK = re.compile(r"【闪回】([^【】]+)【闪回结束】")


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
                        if start < i:
                            line_events.append({"start": start, "end": i})
                            start = i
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


def is_opening(worldview: str, story_plan: str) -> bool:
    from modules.m04_story_plan import parse_episode_range

    first = re.search(r"(?m)^###\s*第\s*(\d+)\s*集", story_plan)
    start = int(first[1]) if first else 1
    return parse_episode_range(worldview.replace("—", "-"), (start, start))[0] == 1


def opening_events(events: list[dict]) -> list[dict]:
    """长段落也只取开头一个窗口，避免把后几集的事件当成开场。"""
    end = next((i + 1 for i, ev in enumerate(events[:WINDOW]) if ev["last"]), WINDOW)
    return events[:end]


def _valid_rows(rows: Any, ids: set[int], *fields: str) -> bool:
    return isinstance(rows, list) and all(
        isinstance(row, dict) and type(row.get("id")) is int and row["id"] in ids
        and all(isinstance(row.get(key), str) and row[key].strip() for key in fields)
        for row in rows
    )


def _viewer_read(events: list[dict], start: str, model: str) -> tuple[list[dict], list[dict], list[str]]:
    """盲读不传设定、标题或后文。开场单独看，后续每次只新增一小段戏。"""
    questions, readings, errors = [], [], []
    past = ""
    cursor = 0
    while cursor < len(events):
        end = min(len(events), cursor + 2 * WINDOW)
        if not cursor:
            end = len(opening_events(events))
        window = events[cursor:end]
        current = "\n".join(f"[{ev['id']}]{ev['text']}" for ev in window)
        ids = {ev["id"] for ev in window}
        prompt = render_prompt("stages/06b_viewer.md", START=start, PAST=past or "（无）", CURRENT=current)
        for _ in range(MAX_ATTEMPTS):
            data = _parse_json(call_llm(prompt, model, 0.0, tag="backstory_viewer"))
            if _valid_rows(data.get("疑问"), ids, "问题") and _valid_rows(data.get("理解"), ids, "理解", "依据"):
                questions.extend(data["疑问"])
                readings.extend(data["理解"])
                break
            prompt += "\n请重答，只用本窗口中的数字编号，按要求输出 JSON。"
        else:
            errors.append(f"初看第{cursor + 1}至{end}句未返回有效判断")
        past += current + "\n"
        cursor = end
    return questions, readings, errors


def _judge_readings(numbered: str, events: list[dict], readings: list[dict], questions: list[dict],
                    settings: dict[str, str], start: str, model: str) -> tuple[list[dict], list[str]]:
    """独立对照编剧本意；没有疑问也可能是观众确信了错误的关系。"""
    if not events:
        return [], []
    prompt = render_prompt(
        "judges/06b_viewer_alignment.md", **settings, START=start, OUTLINE=numbered,
        READINGS=json.dumps({"理解": readings, "疑问": questions}, ensure_ascii=False),
    )
    ids = {ev["id"] for ev in events}
    for _ in range(MAX_ATTEMPTS):
        rows = _parse_json(call_llm(prompt, model, 0.0, tag="backstory_viewer_alignment")).get("矛盾")
        if _valid_rows(rows, ids, "观众理解", "编剧本意", "误导依据", "修改建议"):
            return rows, []
        prompt += "\n请重答，每一项必须有有效数字编号、观众理解、编剧本意、误导依据和修改建议。"
    return [], ["观众理解与编剧本意对照未返回有效判断"]


def _viewer_edits(data: dict, events: list[dict], questions: list[dict]) -> tuple[dict[int, str], list[str]]:
    """同一批编辑共用原始编号，避免改完前一句后错改后句。"""
    edits, pending = {}, []
    expected = {q["id"] for q in questions}
    must_fix = {q["id"] for q in questions if "编剧本意" in q}
    accounted = set()
    for row in data.get("替换", []):
        eid, text = row["id"], row["正文"].strip()
        if type(eid) is not int or not 1 <= eid <= len(events) or eid in edits:
            raise ValueError(f"替换编号无效或重复：{eid}")
        if not text or len(text) > 240 or re.search(r"[\r\n#]|\[\d+\]|〔插叙", text) or EXPOSITION.search(text):
            raise ValueError(f"第{eid}句请写成单行短戏，不能有旁白、心理解释或编号")
        if re.search("[【】]", FLASHBACK.sub("", text)):
            raise ValueError(f"第{eid}句标记不完整，只能用成对闪回标记")
        scenes = FLASHBACK.findall(text)
        if len(scenes) > 1:
            raise ValueError(f"第{eid}句叠了两段闪回，同一件事只留一段")
        if any(not scene.strip() for scene in scenes):
            raise ValueError(f"第{eid}句闪回内容为空")
        if not isinstance(row["解决"], list) or any(type(i) is not int for i in row["解决"]):
            raise ValueError(f"第{eid}句的解决项必须是问题编号列表")
        edits[eid] = text
        accounted.update(row["解决"])
        if text != events[eid - 1]["text"]:
            must_fix.difference_update(qid for qid in row["解决"] if eid <= qid)
    for row in data.get("保留", []):
        if type(row["id"]) is not int or not isinstance(row["原因"], str) or not row["原因"].strip():
            raise ValueError("保留项要写明问题编号与原因")
        accounted.add(row["id"])
        pending.append(f"第{row['id']}句：{row['原因']}")
    if expected != accounted:
        raise ValueError(f"解决或保留必须覆盖初看疑问编号，编号差异：{expected ^ accounted}")
    if must_fix:
        raise ValueError(f"必须在误读发生当句或之前改掉误导线索，不能保留或事后解释：{sorted(must_fix)}")
    return edits, pending


def review_first_view(outline: str, settings: dict[str, str], *, opening: bool,
                      model: str, judge_model: str, temperature: float) -> tuple[str, dict]:
    events = split_events(outline)
    start = "这是全剧第1集起的开篇。" if opening else "这是续集，只查本段新出场和新变化，不重讲开篇。"
    questions, readings, errors = _viewer_read(events, start, model)
    numbered = numbered_outline(outline, events)
    mismatches, failures = _judge_readings(numbered, events, readings, questions, settings, start, judge_model)
    errors.extend(failures)
    report = {"questions": questions, "readings": readings, "mismatches": mismatches,
              "edits": [], "remaining": errors, "rejected": []}
    questions = questions + [
        {**row, "问题": f"观众误读为「{row['观众理解']}」，本意是「{row['编剧本意']}」：{row['修改建议']}"}
        for row in mismatches
    ]
    if not questions:
        return outline, report
    for _ in range(MAX_ATTEMPTS + 1):
        prompt = render_prompt(
            "stages/06b_viewer_repair.md", **settings, START=start,
            OUTLINE=numbered, QUESTIONS=json.dumps(questions, ensure_ascii=False),
            FEEDBACK="\n".join(report["rejected"]) or "无",
        )
        data = _parse_json(call_llm(prompt, model, temperature, tag="backstory_viewer_repair"))
        try:
            edits, pending = _viewer_edits(data, events, questions)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            report["rejected"].append(f"格式错误：{exc}")
            continue
        if not edits and pending and not report["rejected"]:
            report["rejected"].append("请优先演出有依据的关系，不能全部跳过：" + "；".join(pending))
            continue
        candidate = outline
        for eid in sorted(edits, reverse=True):
            ev = events[eid - 1]
            candidate = candidate[:ev["start"]] + edits[eid] + candidate[ev["end"]:]
        if edits:
            changes = [{**row, "原句": events[row["id"] - 1]["text"]} for row in data["替换"]]
            prompt = render_prompt(
                "judges/06b_viewer_judge.md", **settings, START=start,
                OUTLINE=numbered_outline(outline, [{**ev, "text": edits.get(ev["id"], ev["text"])} for ev in events]),
                EDITS=json.dumps({"疑问": questions, "替换": changes}, ensure_ascii=False),
            )
            verdict = _parse_json(call_llm(prompt, judge_model, 0.0, tag="backstory_viewer_judge"))
            if verdict.get("通过") is not True:
                report["rejected"].append(str(verdict.get("问题") or "评审未通过，请重新核实改动"))
                continue
            report["edits"] = changes
        errors.extend(pending)
        return candidate, report
    errors.extend(f"第{q['id']}句：{q['问题']}" for q in questions)
    return outline, report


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
        if EXPOSITION.search(text):
            issues.append(f"{label}：用戏内动作和台词，不要旁白或心理说明")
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
        prev = by_id.get(eid - 1, {}).get("text", "")
        if kind == KIND_FLASHBACK and ("【闪回】" in event["text"] or prev.startswith("【闪回】")):
            issues.append(f"{label}：这里已经有闪回，不要再补一段相同的前史")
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


def _people(value: Any) -> list[str]:
    if isinstance(value, list):
        parts = [str(x).strip() for x in value]
    else:
        parts = re.split(r"[、,，/]|和|与", str(value or ""))
    seen: list[str] = []
    for part in parts:
        name = part.strip()
        if len(name) >= 2 and name not in seen:
            seen.append(name)
    return seen


def _same_scene(a: str, b: str) -> bool:
    left, right = _plain(a), _plain(b)
    if len(left) < 8 or len(right) < 8:
        return False
    return left in right or right in left


def build_setup_items(
    rows: list[dict[str, Any]],
    *,
    events: list[dict[str, Any]],
    sources: str,
    character_bible: str = "",
) -> tuple[list[dict[str, Any]], list[str]]:
    """把铺垫提案收成待插补充。必须是相关的人之间的互动，而且插在它所服务的行为之前。"""
    by_id = {ev["id"]: ev for ev in events}
    names = character_bible or sources
    out: list[dict[str, Any]] = []
    issues: list[str] = []
    existing = [ev["text"] for ev in events]
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            serve = int(row.get("服务"))
            at = int(row.get("插在", serve))
        except (TypeError, ValueError):
            issues.append("铺垫缺了有效的「服务」或「插在」编号")
            continue
        label = f"服务第{serve}句的铺垫"
        if serve not in by_id or at not in by_id:
            issues.append(f"{label}的编号不在大纲里")
            continue
        if at > serve:
            issues.append(f"{label}插在第{at}句，晚于它要铺垫的第{serve}句")
            continue
        kind = str(row.get("类型") or "").strip()
        if kind not in MAX_CHARS:
            issues.append(f"{label}的类型「{kind}」不是交代、闪回、人物视角或反派布局")
            continue
        text = str(row.get("补充") or "")
        for tag in (t for pair in MARKERS.values() for t in pair):
            text = text.replace(tag, "")
        text = text.strip()
        if not text:
            issues.append(f"{label}没有正文")
            continue
        if EXPOSITION.search(text):
            issues.append(f"{label}：用互动，不要旁白或心理说明")
            continue
        if len(text) > SETUP_MAX:
            issues.append(f"{label}有 {len(text)} 字，最多 {SETUP_MAX} 字")
            continue
        people = _people(row.get("人物"))
        viewer = str(row.get("视角人物") or "").strip() or (people[0] if people else "")
        present = [name for name in people if name in text]
        if len(present) < 2:
            issues.append(f"{label}不是互动：正文里要同时写出相关的人，现在只有「{'、'.join(present) or '无人'}」")
            continue
        if kind in VIEWER_KINDS:
            if not viewer or viewer not in names:
                issues.append(f"{label}是{kind}，视角人物「{viewer}」不是人物设定里的人")
                continue
            if viewer not in text:
                issues.append(f"{label}是{kind}，正文里要写出视角人物「{viewer}」")
                continue
        basis = str(row.get("设定依据") or "").strip()
        if basis and not _quoted(basis, sources):
            issues.append(f"{label}的设定依据「{basis[:30]}」不是设定原文；设定里没有就留空")
            continue
        if any(_same_scene(text, prior) for prior in existing + [it["补充"] for it in out]):
            issues.append(f"{label}和已有的一场戏重复")
            continue
        if kind == KIND_NOTE and text[-1] not in SENTENCE_END + CLOSE_QUOTES:
            text += "。"
        out.append(
            {
                "事件id": serve,
                "事件": by_id[serve]["text"],
                "检查项": "铺垫",
                "缺什么": f"为第{serve}句铺垫",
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


def _limit_setups(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """结尾更重要的行为优先留，同一个行为最多三场，一批最多八场。"""
    ranked = sorted(items, key=lambda it: (-it["事件id"], it["插在id"]))
    kept: list[dict[str, Any]] = []
    per: dict[int, int] = {}
    for item in ranked:
        eid = item["事件id"]
        if per.get(eid, 0) >= MAX_SETUPS_PER_EVENT or len(kept) >= MAX_SETUPS:
            continue
        per[eid] = per.get(eid, 0) + 1
        kept.append(item)
    return kept


def liking_gap(outline: str, story_plan: str, accepted: list[dict[str, Any]]) -> str:
    """本批关系会落地、落地之前却还没有两段旧事闪回时，返回要补的说明。"""
    if not _SETTLED_RELATIONSHIP.search(f"{outline}\n{story_plan}"):
        return ""
    landing = _SETTLED_RELATIONSHIP.search(outline)
    cut = landing.start() if landing else len(outline)
    shown = 0
    for it in accepted:
        if it.get("类型") != KIND_FLASHBACK:
            continue
        text = str(it.get("补充") or "").strip()
        pos = outline.find(text) if text else -1
        if 0 <= pos < cut:
            shown += 1
    if shown >= 2:
        return ""
    return (
        "本批两人的关系会落地。求婚被答应、领证、结婚、公开，或双方用别的方式承认关系，都算落地。"
        "开场已经有一方动心、设定里写了暗恋，也不能只用一句感情判断或当场拿出信物代替。"
        "落地那句之前必须有两段闪回，类型填闪回。两段是不同的旧事，一段看出其中一方为什么认定对方，"
        "另一段看出另一方的原因。每段是当时两人的互动。"
    )


def _propose_setups(
    outline: str,
    events: list[dict[str, Any]],
    *,
    base: dict[str, str],
    feedback: str,
    model: str,
    temperature: float,
) -> list[dict[str, Any]]:
    prompt = render_prompt(
        SETUP_PROMPT,
        **base,
        OUTLINE=numbered_outline(outline, events).strip(),
        FEEDBACK=feedback or "（无）",
        MAX_SETUP=str(SETUP_MAX),
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="backstory_setup"))
    rows = data.get("铺垫") or []
    return [row for row in rows if isinstance(row, dict)]


def add_setups(
    outline: str,
    *,
    base: dict[str, str],
    sources: str,
    character_bible: str,
    model: str,
    judge_model: str,
    temperature: float = 0.2,
) -> tuple[str, list[dict[str, Any]]]:
    """第三步：从结尾倒推，给后面的行为补和相关的人的互动；重要行为可以有多场。"""
    feedback = ""
    accepted: list[dict[str, Any]] = []
    for _attempt in range(MAX_ATTEMPTS):
        events = split_events(outline)
        rows = _propose_setups(
            outline, events, base=base, feedback=feedback, model=model, temperature=temperature
        )
        items, issues = build_setup_items(
            rows, events=events, sources=sources, character_bible=character_bible
        )
        items = _limit_setups(items)
        passed, problems, _covered = judge_supplements(
            items, outline=outline, inserted=[], base=base, model=judge_model
        )
        if passed:
            outline = insert_supplements(outline, passed)
            accepted.extend(passed)
        feedback = "\n".join(f"- {line}" for line in (issues + problems)[-8:])
        gap = liking_gap(outline, base.get("STORY_PLAN", ""), accepted)
        if gap:
            feedback = f"{feedback}\n- {gap}".strip()
        if not feedback:
            break
    return outline, accepted


def run_backstory(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_OUTLINE_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """先顺看出场戏，再倒查依赖，最后从结尾补互动铺垫。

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
    worldview = worldview.strip() or load_synopsis(workspace)
    if worldview:
        world_bible = f"### 世界观原文\n{worldview.strip()}\n\n### 扩写设定\n{world_bible.strip()}"
    sources = "\n".join([world_bible, character_bible, story_plan])
    judge_model_name = (judge_model or model or DEFAULT_OUTLINE_MODEL).strip()
    settings = {
        "WORLD_BIBLE": world_bible.strip() or "（无）",
        "CHARACTER_BIBLE": character_bible.strip() or "（无）",
        "STORY_PLAN": story_plan.strip(),
    }

    outline, viewer = review_first_view(
        raw_outline, settings, opening=is_opening(worldview, story_plan),
        model=model, judge_model=judge_model_name, temperature=temperature,
    )
    logger.info("backstory viewer questions=%d mismatches=%d edits=%d remaining=%s",
                len(viewer["questions"]), len(viewer["mismatches"]), len(viewer["edits"]), viewer["remaining"])
    boundary = len(outline)
    depth: dict[str, int] = {}
    inserted: list[dict[str, Any]] = []
    replaced: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    max_steps = 4 * len(split_events(raw_outline)) + 10
    while len(steps) < max_steps:
        events = split_events(outline)
        pending = [ev for ev in events if ev["end"] <= boundary and depth.get(ev["text"], 0) <= MAX_CHECK_DEPTH
                   and not ev["text"].startswith("【闪回】")]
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

    outline, setups = add_setups(
        outline,
        base=settings,
        sources=sources,
        character_bible=character_bible,
        model=model,
        judge_model=judge_model_name,
        temperature=temperature,
    )
    logger.info("backstory setups=%d", len(setups))

    out_path = workspace / OUTLINE_FILENAME
    out_path.write_text(outline, encoding="utf-8")
    skipped = [s for s in steps if s.get("event") and not s.get("passed")]
    try:
        (workspace / META_FILENAME).write_text(
            json.dumps(
                {
                    "viewer": viewer,
                    "inserted": [_public(it) for it in inserted],
                    "setups": [_public(it) for it in setups],
                    "replaced": replaced,
                    "steps": steps,
                    "remaining_gaps": len(skipped) + len(viewer["remaining"]),
                    "feedback": "\n".join(viewer["remaining"] + [line for s in skipped for line in s["rejected"]]),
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
