"""模块 2：对世界观做 QA 扩写产出 world_bible.md，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_WORLD_MODEL
from prompt_loader import render_prompt, set_prompt_context

logger = logging.getLogger(__name__)

WORLD_BIBLE_FILENAME = "world_bible.md"
SYNOPSIS_FILENAME = "synopsis.md"
PROMPT_PATH = "stages/02_world_bible.md"
JUDGE_PROMPT = "judges/02_world_bible_logic.md"
JUDGE_META_FILENAME = "world_bible_judge.json"

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 85
# 梗概最后一句最多占的集数比例；人工剧本里结尾那件事多数只占 1-2 集，带走人质这类会延续到 4 集。
LAST_CLAUSE_RATIO = 0.4
ALLOCATION_FAIL_SCORE = 70

_ALLOC_HEAD = "【分集分配】"
_BODY_HEAD = "【扩写】"
_ALLOC_LINE_RE = re.compile(r"第\s*(\d+)\s*(?:[-－—~～至到]\s*(\d+))?\s*集[^\d\n]*?第?\s*([\d、,，\s和及-]+)\s*句")


def synopsis_body(worldview: str) -> str:
    """去掉首行「# 剧名 第a-b集」，只留梗概正文。"""
    lines = [line for line in (worldview or "").strip().splitlines() if not line.lstrip().startswith("#")]
    return "\n".join(lines).strip()


def synopsis_clauses(worldview: str) -> list[str]:
    """按句号、分号切梗概；分号前后常是两件事，分开分配集数。"""
    return [part.strip() for part in re.split(r"[。！？；;]+", synopsis_body(worldview)) if part.strip()]


def synopsis_ending(worldview: str) -> str:
    """梗概最后一个整句（按句号切），即这一批的结尾断点。"""
    sentences = [part.strip() for part in re.split(r"[。！？]+", synopsis_body(worldview)) if part.strip()]
    return sentences[-1] if sentences else ""


def save_synopsis(worldview: str, workspace_dir: str | Path) -> None:
    """原始梗概落盘并设为全局 prompt 变量，后面各模块对照它而不是对照扩写稿。"""
    body = synopsis_body(worldview)
    if not body:
        return
    (Path(workspace_dir) / SYNOPSIS_FILENAME).write_text(body + "\n", encoding="utf-8")
    set_prompt_context(ORIGINAL_SYNOPSIS=body)


def load_synopsis(workspace_dir: str | Path) -> str:
    path = Path(workspace_dir) / SYNOPSIS_FILENAME
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def _numbered_clauses(clauses: list[str]) -> str:
    return "\n".join(f"{i}. {clause}" for i, clause in enumerate(clauses, 1))


def split_allocation(text: str) -> tuple[str, str]:
    """模型输出拆成（分集分配，扩写正文）；没写分配段时分配为空、全文当正文。"""
    raw = (text or "").strip()
    if _ALLOC_HEAD not in raw:
        return "", raw
    after = raw.split(_ALLOC_HEAD, 1)[1]
    if _BODY_HEAD in after:
        allocation, body = after.split(_BODY_HEAD, 1)
    else:
        allocation, body = after, ""
    return allocation.strip(), body.strip()


def allocation_problems(allocation: str, clauses: list[str], start: int, end: int) -> list[str]:
    """每集只出现一次、覆盖全部集数，每句梗概至少分到一集、按顺序推进，最后一句不超过 LAST_CLAUSE_RATIO。"""
    if not clauses:
        return []
    if not allocation:
        return [f"没有输出{_ALLOC_HEAD}，先按梗概分句给每一集分配要写的事，再写{_BODY_HEAD}"]
    episodes = list(range(start, end + 1))
    owner: dict[int, list[int]] = {}
    problems: list[str] = []
    for match in _ALLOC_LINE_RE.finditer(allocation):
        a = int(match.group(1))
        b = int(match.group(2) or a)
        ids = sorted({int(x) for x in re.findall(r"\d+", match.group(3))})
        for ep in range(a, b + 1):
            if ep in owner:
                problems.append(f"第{ep}集分配了两次")
            owner[ep] = ids
    missing = [ep for ep in episodes if ep not in owner]
    if missing:
        problems.append(f"这些集没有分配：{'、'.join(f'第{ep}集' for ep in missing)}；分配表要覆盖第{start}-{end}集")
    extra = [ep for ep in owner if ep not in episodes]
    if extra:
        problems.append(f"分配表写到了本批以外的集：{'、'.join(f'第{ep}集' for ep in sorted(extra))}")
    used = {i for ids in owner.values() for i in ids}
    unassigned = [i for i in range(1, len(clauses) + 1) if i not in used]
    if unassigned:
        problems.append(
            "梗概这几句没有分到集数：" + "；".join(f"第{i}句「{clauses[i - 1]}」" for i in unassigned)
            + "。每句梗概至少演一集，「联姻」「同住」「回国借住」这类交代状态的句子也要演成具体事件"
        )
    last_min = 0
    for ep in episodes:
        ids = owner.get(ep) or []
        if ids and min(ids) < last_min:
            problems.append(f"第{ep}集回到了梗概第{min(ids)}句，分配要按梗概顺序往后走")
            break
        if ids:
            last_min = min(ids)
    last = len(clauses)
    last_eps = [ep for ep in episodes if last in (owner.get(ep) or [])]
    cap = max(1, round(len(episodes) * LAST_CLAUSE_RATIO))
    if len(last_eps) > cap:
        problems.append(
            f"梗概最后一句「{clauses[-1]}」占了 {len(last_eps)} 集，最多 {cap} 集。"
            "把篇幅挪给前面的句子，结尾那件事放在最后几集"
        )
    if episodes and last not in (owner.get(end) or []):
        problems.append(f"第{end}集没有落在梗概最后一句上，最后一集要写到梗概结尾那件事")
    return problems

REVISION_TEMPLATE = """

【上一版产出】

{previous}

【逻辑审校反馈】

{feedback}

请在保留原文事实的前提下，逐条修正上面指出的逻辑硬伤，用最平常的办法一句话补上缺口，不要为此设计巧合或刻意的线索，按输出格式重新输出【分集分配】和完整的【扩写】。"""


def build_world_bible_prompt(worldview: str, previous_output: str = "", feedback: str = "") -> str:
    excerpt = worldview.strip() if worldview and worldview.strip() else "（无世界观正文）"
    from modules.episode_judges import scope_text
    from modules.m04_story_plan import parse_episode_range

    start, end = parse_episode_range(worldview or "")
    prompt = scope_text(
        render_prompt(
            PROMPT_PATH,
            WORLDVIEW_EXCERPT=excerpt,
            SYNOPSIS_CLAUSES=_numbered_clauses(synopsis_clauses(worldview)) or "（无）",
            EPISODE_START=str(start),
            EPISODE_END=str(end),
        ),
        end - start + 1,
    )
    if feedback.strip():
        prompt += REVISION_TEMPLATE.format(
            previous=previous_output.strip() or "（无）",
            feedback=feedback.strip(),
        )
    return prompt


def build_world_bible_judge_prompt(*, source: str, output: str) -> str:
    return render_prompt(
        JUDGE_PROMPT,
        SOURCE=source.strip() or "（无世界观原文）",
        OUTPUT=output.strip() or "（无产出）",
    )


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("world_bible LLM failed: %s", type(exc).__name__)
        return ""


def _normalize_markdown(body: str) -> str:
    text = (body or "").strip()
    if not text:
        return "# world_bible\n\n扩写失败：模型返回为空。"
    if not text.lstrip().startswith("#"):
        return f"# world_bible\n\n{text}"
    return text


def _format_feedback(data: dict[str, Any]) -> str:
    """Judge 的 issues 比 feedback 更具体，一并交给下一轮重写。"""
    lines: list[str] = []
    issues = data.get("issues")
    if isinstance(issues, list):
        for i, issue in enumerate(issues, 1):
            if not isinstance(issue, dict):
                continue
            lines.append(
                f"{i}. [{issue.get('type', '')}] 原句：{issue.get('quote', '')}\n"
                f"   问题：{issue.get('problem', '')}\n"
                f"   改法：{issue.get('fix', '')}"
            )
    feedback = str(data.get("feedback", "") or "").strip()
    if feedback:
        lines.append(f"总体意见：{feedback}")
    return "\n".join(lines)


def _parse_judge_verdict(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    done = bool(data.get("done")) and score > JUDGE_PASS_SCORE
    feedback = _format_feedback(data)
    if not feedback and not done:
        feedback = "Judge 未返回有效 JSON，请检查剧情的可行性与前后因果后重写。"
    issues = data.get("issues") if isinstance(data.get("issues"), list) else []
    return {"done": done, "score": score, "issues": issues, "feedback": feedback}


def judge_world_bible(*, source: str, output: str, model: str, temperature: float = 0.0) -> dict[str, Any]:
    from modules.object_check import format_object_feedback, object_use_problems

    prompt = build_world_bible_judge_prompt(source=source, output=output)
    raw = _call_llm(prompt, model=model, temperature=temperature)
    verdict = _parse_judge_verdict(raw)
    problems = object_use_problems(output, model=model)
    if not problems:
        return verdict
    note = format_object_feedback(problems)
    verdict["score"] = min(int(verdict.get("score") or 0), 60)
    verdict["done"] = False
    verdict["feedback"] = f"{note}\n{verdict.get('feedback', '')}".strip()
    issues = verdict.get("issues") if isinstance(verdict.get("issues"), list) else []
    for item in problems:
        issues.append({
            "type": "物件不成立",
            "quote": item["原文"],
            "problem": item["理由"],
            "fix": "删掉这个部件，或改成这件东西实际能做的动作。",
        })
    verdict["issues"] = issues
    return verdict


def run_world_bible(
    worldview: str,
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_WORLD_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    use_judge: bool = False,
) -> Path:
    """扩写概述。use_judge=True 才做逻辑评审并按反馈重写；否则生成后只按分集分配检查。"""
    from modules.m04_story_plan import parse_episode_range

    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    save_synopsis(worldview, workspace)
    out_path = workspace / WORLD_BIBLE_FILENAME
    judge_model_name = (judge_model or model or DEFAULT_WORLD_MODEL).strip()
    clauses = synopsis_clauses(worldview)
    start, end = parse_episode_range(worldview or "")

    previous = ""
    feedback = ""
    best_body = ""
    best_verdict: dict[str, Any] = {"done": False, "score": -1, "feedback": ""}
    rounds: list[dict[str, Any]] = []

    for round_idx in range(max(1, int(max_retries))):
        prompt = build_world_bible_prompt(worldview, previous_output=previous, feedback=feedback)
        allocation, text = split_allocation(_call_llm(prompt, model=model, temperature=temperature))
        body = _normalize_markdown(text)
        if use_judge:
            verdict = judge_world_bible(source=worldview, output=body, model=judge_model_name)
        else:
            verdict = {"done": True, "score": 0, "feedback": "", "judge": False}
        alloc_issues = allocation_problems(allocation, clauses, start, end)
        if alloc_issues:
            verdict["done"] = False
            verdict["score"] = min(int(verdict.get("score") or 0), ALLOCATION_FAIL_SCORE)
            note = "分集分配不合格：\n" + "\n".join(f"- {line}" for line in alloc_issues)
            verdict["feedback"] = f"{note}\n{verdict.get('feedback', '')}".strip()
        rounds.append({"round": round_idx + 1, "allocation": allocation, "allocation_issues": alloc_issues, "output": body, **verdict})
        logger.info(
            "world_bible judge round=%s done=%s score=%s",
            round_idx + 1, verdict["done"], verdict["score"],
        )
        if verdict["score"] > best_verdict["score"] or verdict["done"]:
            best_body, best_verdict = body, verdict
        if verdict["done"]:
            break
        previous = f"{_ALLOC_HEAD}\n{allocation or '（未输出）'}\n\n{_BODY_HEAD}\n{body}"
        feedback = verdict["feedback"]

    out_path.write_text(best_body, encoding="utf-8")
    try:
        (workspace / JUDGE_META_FILENAME).write_text(
            json.dumps({**best_verdict, "rounds": rounds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
