"""模块 2：对世界观做 QA 扩写产出 world_bible.md，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_WORLD_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

WORLD_BIBLE_FILENAME = "world_bible.md"
PROMPT_PATH = "stages/02_world_bible.md"
JUDGE_PROMPT = "judges/02_world_bible_logic.md"
JUDGE_META_FILENAME = "world_bible_judge.json"

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 85

REVISION_TEMPLATE = """

【上一版产出】

{previous}

【逻辑审校反馈】

{feedback}

请在保留原文事实的前提下，逐条修正上面指出的逻辑硬伤，用最平常的办法一句话补上缺口，不要为此设计巧合或刻意的线索，重新输出完整正文。"""


def build_world_bible_prompt(worldview: str, previous_output: str = "", feedback: str = "") -> str:
    excerpt = worldview.strip() if worldview and worldview.strip() else "（无世界观正文）"
    from modules.episode_judges import scope_text
    from modules.m04_story_plan import parse_episode_range

    start, end = parse_episode_range(worldview or "")
    prompt = scope_text(render_prompt(PROMPT_PATH, WORLDVIEW_EXCERPT=excerpt), end - start + 1)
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
) -> Path:
    """扩写 → 逻辑 Judge → 带反馈重写，落盘得分最高的一版 world_bible.md。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    out_path = workspace / WORLD_BIBLE_FILENAME
    judge_model_name = (judge_model or model or DEFAULT_WORLD_MODEL).strip()

    previous = ""
    feedback = ""
    best_body = ""
    best_verdict: dict[str, Any] = {"done": False, "score": -1, "feedback": ""}
    rounds: list[dict[str, Any]] = []

    for round_idx in range(max(1, int(max_retries))):
        prompt = build_world_bible_prompt(worldview, previous_output=previous, feedback=feedback)
        body = _normalize_markdown(_call_llm(prompt, model=model, temperature=temperature))
        verdict = judge_world_bible(source=worldview, output=body, model=judge_model_name)
        rounds.append({"round": round_idx + 1, "output": body, **verdict})
        logger.info(
            "world_bible judge round=%s done=%s score=%s",
            round_idx + 1, verdict["done"], verdict["score"],
        )
        if verdict["score"] > best_verdict["score"] or verdict["done"]:
            best_body, best_verdict = body, verdict
        if verdict["done"]:
            break
        previous, feedback = body, verdict["feedback"]

    out_path.write_text(best_body, encoding="utf-8")
    try:
        (workspace / JUDGE_META_FILENAME).write_text(
            json.dumps({**best_verdict, "rounds": rounds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
