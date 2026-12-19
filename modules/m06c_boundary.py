"""模块 6c：按故事计划的「剧情落点」「禁止提前描写内容」检查 outline，越界的部分裁掉。

落点之后的句子整段删掉；落点之前提前写了禁止项的，删整句或只删越界的分句。只删不改写，删前经 Judge 复核。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm
from modules.m01_plan import DEFAULT_OUTLINE_MODEL
from modules.m02_world_bible import load_synopsis, synopsis_ending
from modules.m06b_backstory import _quoted, numbered_outline, split_events
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OUTLINE_FILENAME = "outline_E1-E10.md"
RAW_OUTLINE_FILENAME = "outline_E1-E10_pre_boundary.md"
STORY_PLAN_FILENAME = "story_plan.md"
META_FILENAME = "boundary_judge.json"

WORKER_PROMPT = "stages/06c_boundary_check.md"
JUDGE_PROMPT = "judges/06c_boundary_judge.md"

DEFAULT_MAX_ROUNDS = 2
# 落点之后要删的句子超过这个比例，多半是落点认错了，不删，只记下来。
MAX_TAIL_RATIO = 0.3
CUT_SENTENCE = "删句"
CUT_CLAUSE = "删分句"


def _parse_json(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def _plain(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")


def _hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _field(story_plan: str, name: str) -> str:
    match = re.search(rf"(?m)^- \*\*{re.escape(name)}\*\*[：:]?", story_plan or "")
    if not match:
        return ""
    rest = story_plan[match.end() :]
    stop = re.search(r"(?m)^(- \*\*|---|##)", rest)
    return (rest[: stop.start()] if stop else rest).strip()


def parse_boundary(story_plan: str) -> tuple[str, str]:
    return _field(story_plan, "剧情落点"), _field(story_plan, "禁止提前描写内容")


def synopsis_landing(synopsis: str, plan_landing: str) -> str:
    """落点以原始梗概最后一句为准；故事计划写的落点只作参考，它常把扩写稿续写的场面当成结尾。"""
    ending = synopsis_ending(synopsis)
    if not ending:
        return plan_landing
    text = (
        f"原始梗概的结尾：「{ending}」。落点是这件事写到的最后一个动作、那句话或那个发现发生的那一刻；"
        "这一刻之后的反应、对峙、追问、后续安排都在落点之后。"
    )
    if plan_landing:
        text += f"（故事计划写的落点：{plan_landing}。和梗概结尾不一致时以梗概结尾为准。）"
    return text


def _is_deletion(kept: str, original: str) -> bool:
    """「保留」只能是从原句里删掉若干字得到的：按标点切开的每一段都要原样出现在原句里，且确实变短。"""
    pieces = [_plain(p) for p in re.split(r"[。！？；;，,、：:…\s“”「」]+", kept or "")]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    plain_original = _plain(original)
    return all(p in plain_original for p in pieces) and len(_plain(kept)) <= len(plain_original) - 4


def propose_cuts(
    outline: str,
    events: list[dict[str, Any]],
    *,
    story_plan: str,
    landing: str,
    forbidden: str,
    feedback: str,
    model: str,
    temperature: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """让模型找落点和禁止项，代码核对后返回拟删清单和不能采用的原因。"""
    prompt = render_prompt(
        WORKER_PROMPT,
        STORY_PLAN=story_plan.strip(),
        LANDING=landing or "（故事计划未写剧情落点）",
        FORBIDDEN=forbidden or "（无）",
        OUTLINE=numbered_outline(outline, events).strip(),
        FEEDBACK=feedback or "（无）",
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="boundary_check"))
    by_id = {ev["id"]: ev for ev in events}
    cuts: list[dict[str, Any]] = []
    issues: list[str] = []

    landing_row = data.get("落点") if isinstance(data.get("落点"), dict) else {}
    try:
        landing_id = int(landing_row.get("id"))
    except (TypeError, ValueError):
        landing_id = 0
    quote = str(landing_row.get("原句") or "")
    if quote and landing_id in by_id and not _quoted(quote, by_id[landing_id]["text"], min_ratio=0.5):
        # 编号和引文对不上时以引文为准：模型数编号常差一两句，抄原文更可靠。
        matches = [ev["id"] for ev in events if _quoted(quote, ev["text"], min_ratio=0.5)]
        landing_id = matches[-1] if matches else -1
    if landing_id == -1:
        issues.append("落点的「原句」在大纲里找不到，请原样摘抄落点那一句")
    elif landing_id in by_id:
        tail = [ev for ev in events if ev["id"] > landing_id]
        if len(tail) > len(events) * MAX_TAIL_RATIO:
            issues.append(
                f"落点认在第{landing_id}句，之后还有 {len(tail)} 句（超过三成），多半认错了；"
                "落点之后不删，请重新确认落点"
            )
            tail = []
        for ev in tail:
            cuts.append(
                {
                    "id": ev["id"],
                    "原句": ev["text"],
                    "违反": "剧情落点之后",
                    "原因": "落点之后剧情继续往前走",
                    "处理": CUT_SENTENCE,
                    "保留": "",
                }
            )
    elif events:
        issues.append("没有给出有效的落点编号")

    tail_ids = {c["id"] for c in cuts}
    for row in data.get("越界") or []:
        if not isinstance(row, dict):
            continue
        try:
            eid = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if eid not in by_id or eid in tail_ids:
            continue
        original = by_id[eid]["text"]
        mode = str(row.get("处理") or CUT_SENTENCE).strip()
        kept = str(row.get("保留") or "").strip()
        if mode == CUT_CLAUSE:
            if not _is_deletion(kept, original):
                issues.append(f"第{eid}句删分句后的「保留」不是从原句里只删字得到的，必须原样照抄剩下的部分")
                continue
        else:
            mode, kept = CUT_SENTENCE, ""
        cuts.append(
            {
                "id": eid,
                "原句": original,
                "违反": str(row.get("违反") or "").strip(),
                "原因": str(row.get("原因") or "").strip(),
                "处理": mode,
                "保留": kept,
            }
        )
    return sorted(cuts, key=lambda c: c["id"]), issues


def confirm_cuts(
    cuts: list[dict[str, Any]],
    *,
    outline: str,
    story_plan: str,
    landing: str,
    forbidden: str,
    model: str,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Judge 逐条复核，落点之后的句子按一组审，免得几十句逐条审。"""
    if not cuts:
        return [], []
    tail = [c for c in cuts if c["违反"] == "剧情落点之后"]
    others = [c for c in cuts if c["违反"] != "剧情落点之后"]
    groups: list[list[dict[str, Any]]] = ([tail] if tail else []) + [[c] for c in others]
    lines = []
    for n, group in enumerate(groups, 1):
        if group is tail:
            body = "".join(c["原句"] for c in group)
            lines.append(f"{n}. 删掉剧情落点之后的全部内容（第{group[0]['id']}–{group[-1]['id']}句）：{body}")
        else:
            c = group[0]
            action = f"删分句，保留「{c['保留']}」" if c["处理"] == CUT_CLAUSE else "删整句"
            lines.append(f"{n}. 第{c['id']}句「{c['原句']}」；违反：{c['违反']}；原因：{c['原因']}；{action}")
    prompt = render_prompt(
        JUDGE_PROMPT,
        STORY_PLAN=story_plan.strip(),
        LANDING=landing or "（无）",
        FORBIDDEN=forbidden or "（无）",
        OUTLINE=outline.strip(),
        CUTS="\n".join(lines),
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="boundary_judge"))
    verdict: dict[int, dict[str, Any]] = {}
    for row in data.get("核对") or []:
        if isinstance(row, dict):
            try:
                verdict[int(row.get("id"))] = row
            except (TypeError, ValueError):
                continue
    passed: list[dict[str, Any]] = []
    problems: list[str] = []
    for n, group in enumerate(groups, 1):
        row = verdict.get(n, {})
        if row.get("该删") is True:
            passed.extend(group)
        else:
            note = str(row.get("问题") or "复核没有给出结论").strip()
            problems.append(f"第{group[0]['id']}句起的删除未通过复核：{note}")
    return sorted(passed, key=lambda c: c["id"]), problems


def apply_cuts(outline: str, events: list[dict[str, Any]], cuts: list[dict[str, Any]]) -> str:
    by_id = {ev["id"]: ev for ev in events}
    out = outline
    for cut in sorted(cuts, key=lambda c: by_id[c["id"]]["start"], reverse=True):
        ev = by_id[cut["id"]]
        out = out[: ev["start"]] + (cut["保留"] if cut["处理"] == CUT_CLAUSE else "") + out[ev["end"] :]
    lines = [line.rstrip() for line in out.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def _load_raw_outline(workspace: Path) -> str:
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


def run_boundary(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_OUTLINE_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.0,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    use_judge: bool = False,
) -> Path:
    """读 outline + story_plan 的边界，找落点和禁止项并裁掉越界部分。use_judge=True 才复核每一处裁剪。

    裁剪前的大纲另存为 outline_E1-E10_pre_boundary.md；故事计划没写边界时原样保留。
    """
    workspace = Path(workspace_dir)
    required = [workspace / OUTLINE_FILENAME, workspace / STORY_PLAN_FILENAME]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    raw_outline = _load_raw_outline(workspace)
    story_plan = (workspace / STORY_PLAN_FILENAME).read_text(encoding="utf-8")
    landing, forbidden = parse_boundary(story_plan)
    landing = synopsis_landing(load_synopsis(workspace), landing)
    judge_model_name = (judge_model or model or DEFAULT_OUTLINE_MODEL).strip()

    outline = raw_outline
    removed: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []
    feedback = ""
    if landing or forbidden:
        for round_idx in range(max(1, int(max_rounds))):
            events = split_events(outline)
            cuts, issues = propose_cuts(
                outline,
                events,
                story_plan=story_plan,
                landing=landing,
                forbidden=forbidden,
                feedback=feedback,
                model=model,
                temperature=temperature,
            )
            if use_judge:
                passed, problems = confirm_cuts(
                    cuts,
                    outline=outline,
                    story_plan=story_plan,
                    landing=landing,
                    forbidden=forbidden,
                    model=judge_model_name,
                )
            else:
                passed, problems = cuts, []
            if passed:
                outline = apply_cuts(outline, events, passed)
                removed.extend({**c, "轮次": round_idx + 1} for c in passed)
            rejected = issues + problems
            rounds.append({"round": round_idx + 1, "proposed": len(cuts), "removed": len(passed), "rejected": rejected})
            logger.info(
                "boundary round=%s proposed=%s removed=%s rejected=%s",
                round_idx + 1,
                len(cuts),
                len(passed),
                len(rejected),
            )
            # 删完一轮后再查一次，确认没有新的越界；本轮什么都没删也没有问题就停。
            if not passed and not issues:
                break
            feedback = "\n".join(f"- {line}" for line in rejected)

    out_path = workspace / OUTLINE_FILENAME
    out_path.write_text(outline, encoding="utf-8")
    try:
        (workspace / META_FILENAME).write_text(
            json.dumps(
                {
                    "landing": landing,
                    "forbidden": forbidden,
                    "removed": removed,
                    "rounds": rounds,
                    "removed_chars": len(_plain(raw_outline)) - len(_plain(outline)),
                    "feedback": "\n".join(rounds[-1]["rejected"]) if rounds else "",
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
