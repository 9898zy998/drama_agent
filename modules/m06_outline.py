"""模块 6：基于 world_bible + story_plan + retrieval_emotion + retrieval_reversal 生成 outline，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_OUTLINE_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OUTLINE_FILENAME = "outline_E1-E10.md"
WORLD_BIBLE_FILENAME = "world_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
RETRIEVAL_EMOTION_FILENAME = "retrieval_emotion.md"
RETRIEVAL_REVERSAL_FILENAME = "retrieval_reversal.md"

WORKER_PROMPT = "stages/06_outline.md"
JUDGE_PROMPT = "judges/06_outline_logic.md"
WORKER_PROMPT_NOEMO = "stages/06_outline_noemo.md"
JUDGE_PROMPT_NOEMO = "judges/06_outline_logic_noemo.md"
WORKER_PROMPT_NOREV = "stages/06_outline_norev.md"
WORKER_PROMPT_NOEMO_NOREV = "stages/06_outline_noemo_norev.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 85


def build_outline_worker_prompt(
    *,
    world_bible: str,
    story_plan: str,
    retrieval_emotion: str,
    retrieval_reversal: str,
    previous_output: str = "",
    feedback: str = "",
    use_emotion: bool = True,
    use_reversal: bool = True,
    worker_prompt_name: str | None = None,
) -> str:
    if worker_prompt_name:
        prompt_name = worker_prompt_name
    elif use_emotion and use_reversal:
        prompt_name = WORKER_PROMPT
    elif use_emotion:
        prompt_name = WORKER_PROMPT_NOREV
    elif use_reversal:
        prompt_name = WORKER_PROMPT_NOEMO
    else:
        prompt_name = WORKER_PROMPT_NOEMO_NOREV
    return render_prompt(
        prompt_name,
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        RETRIEVAL_EMOTION=retrieval_emotion.strip() or "（无 retrieval_emotion）",
        RETRIEVAL_REVERSAL=retrieval_reversal.strip() or "（无反转素材）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


_REVERSAL_CHECK_ON = (
    "5. 按故事主线逐集对齐大纲里的对应段落。每一集都必须有一处反转："
    "一个已经成立的旧判断，被一个当场可见的事实推翻。大的小的都可以。"
    "主线该集「回应」或「结果」里已经有的翻转，算这一集的反转。"
    "某一集从头到尾只是顺着既定结果往下走、没有任何判断被推翻，判不通过，"
    "feedback 写明是第几集。关键结果被反过来，也判不通过。"
)
_REVERSAL_CHECK_OFF = "5. 不强制每一集都有反转。某一集没有翻转，不算失败。"


def build_outline_judge_prompt(
    *,
    source: str,
    output: str,
    use_emotion: bool = True,
    use_reversal: bool = True,
) -> str:
    return render_prompt(
        JUDGE_PROMPT if use_emotion else JUDGE_PROMPT_NOEMO,
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
        REVERSAL_CHECK=_REVERSAL_CHECK_ON if use_reversal else _REVERSAL_CHECK_OFF,
    )


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_OUTLINE_MODEL).strip() or DEFAULT_OUTLINE_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("outline LLM failed: %s", type(exc).__name__)
        return ""


def _normalize_markdown(body: str, title: str = "outline") -> str:
    text = (body or "").strip()
    if not text:
        return f"# {title}\n\n生成失败：模型返回为空。"
    if not text.lstrip().startswith("#"):
        return f"# {title}\n\n{text}"
    return text


def _parse_judge_verdict(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    score_raw = data.get("score", 0)
    try:
        score = int(score_raw)
    except (TypeError, ValueError):
        score = 0
    done = bool(data.get("done")) and score > JUDGE_PASS_SCORE
    feedback = str(data.get("feedback", "") or "").strip()
    if not feedback and not done:
        feedback = "Judge 未返回有效 JSON，请按大纲要求重写。"
    return {"done": done, "score": score, "feedback": feedback}


def judge_outline(
    *,
    source: str,
    output: str,
    model: str,
    temperature: float = 0.0,
    use_emotion: bool = True,
    use_reversal: bool = True,
) -> dict[str, Any]:
    prompt = build_outline_judge_prompt(
        source=source,
        output=output,
        use_emotion=use_emotion,
        use_reversal=use_reversal,
    )
    raw = _call_llm(prompt, model=model, temperature=temperature)
    return _parse_judge_verdict(raw)


def run_outline(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_OUTLINE_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    use_emotion: bool = True,
    use_reversal: bool = True,
    output_filename: str = OUTLINE_FILENAME,
    judge_meta_filename: str = "outline_judge.json",
    reversal_filename: str = RETRIEVAL_REVERSAL_FILENAME,
    worker_prompt_name: str | None = None,
) -> Path:
    """读 world_bible + story_plan + retrieval_emotion（+ retrieval_reversal）→ 扩写大纲 → Judge 迭代 → 落盘。

    use_emotion=False 不读 retrieval_emotion。use_reversal=False 不读 retrieval_reversal，并改用去掉反转用法的 prompt。
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    world_bible_path = workspace / WORLD_BIBLE_FILENAME
    story_plan_path = workspace / STORY_PLAN_FILENAME
    emotion_path = workspace / RETRIEVAL_EMOTION_FILENAME
    out_path = workspace / output_filename

    required = [world_bible_path, story_plan_path]
    if use_emotion:
        required.append(emotion_path)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    world_bible = world_bible_path.read_text(encoding="utf-8")
    story_plan = story_plan_path.read_text(encoding="utf-8")
    retrieval_emotion = (
        emotion_path.read_text(encoding="utf-8") if use_emotion else ""
    )
    reversal_path = workspace / reversal_filename
    retrieval_reversal = ""
    if use_reversal:
        if not reversal_path.is_file():
            raise FileNotFoundError(f"缺少输入文件: {reversal_path}")
        retrieval_reversal = reversal_path.read_text(encoding="utf-8")
    source = (
        f"## world_bible\n\n{world_bible.strip()}\n\n"
        f"## story_plan\n\n{story_plan.strip()}"
    )
    if use_emotion:
        source += f"\n\n## retrieval_emotion\n\n{retrieval_emotion.strip()}"

    judge_model_name = (judge_model or model or DEFAULT_OUTLINE_MODEL).strip()
    previous = ""
    feedback = ""
    final_body = ""
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = build_outline_worker_prompt(
            world_bible=world_bible,
            story_plan=story_plan,
            retrieval_emotion=retrieval_emotion,
            retrieval_reversal=retrieval_reversal,
            previous_output=previous,
            feedback=feedback,
            use_emotion=use_emotion,
            use_reversal=use_reversal,
            worker_prompt_name=worker_prompt_name,
        )
        raw = _call_llm(worker_prompt, model=model, temperature=temperature)
        body = _normalize_markdown(raw)
        previous = body
        final_body = body

        verdict = judge_outline(
            source=source,
            output=body,
            model=judge_model_name,
            use_emotion=use_emotion,
            use_reversal=use_reversal,
        )
        last_verdict = verdict
        logger.info(
            "outline judge reversal=%s round=%s done=%s score=%s chars=%s",
            use_reversal,
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(body),
        )
        if verdict["done"]:
            break
        feedback = verdict["feedback"]

    out_path.write_text(final_body, encoding="utf-8")
    meta_path = workspace / judge_meta_filename
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **last_verdict,
                    "use_reversal": use_reversal,
                    "char_count": len(final_body),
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
