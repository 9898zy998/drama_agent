"""模块 3：基于 world_bible 生成 character_bible，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_CHARACTER_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

CHARACTER_BIBLE_FILENAME = "character_bible.md"
WORLD_BIBLE_FILENAME = "world_bible.md"
WORKER_PROMPT = "stages/03_character_bible.md"
JUDGE_PROMPT = "judges/03_character_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 85


def build_character_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    previous_output: str = "",
    feedback: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def build_character_judge_prompt(*, source: str, output: str) -> str:
    return render_prompt(
        JUDGE_PROMPT,
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
    )


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_CHARACTER_MODEL).strip() or DEFAULT_CHARACTER_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("character_bible LLM failed: %s", type(exc).__name__)
        return ""


def _normalize_markdown(body: str, title: str = "character_bible") -> str:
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
        feedback = "Judge 未返回有效 JSON，请按人设要求重写。"
    return {"done": done, "score": score, "feedback": feedback}


def judge_character_bible(
    *,
    source: str,
    output: str,
    model: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    prompt = build_character_judge_prompt(source=source, output=output)
    raw = _call_llm(prompt, model=model, temperature=temperature)
    return _parse_judge_verdict(raw)


def run_character_bible(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_CHARACTER_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
) -> Path:
    """读 world_bible → 生成人设 → 逻辑 Judge 迭代 → 落盘 character_bible.md。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    world_bible_path = workspace / WORLD_BIBLE_FILENAME
    out_path = workspace / CHARACTER_BIBLE_FILENAME

    if not world_bible_path.is_file():
        raise FileNotFoundError(f"缺少 world_bible：{world_bible_path}")
    world_bible = world_bible_path.read_text(encoding="utf-8")

    judge_model_name = (judge_model or model or DEFAULT_CHARACTER_MODEL).strip()
    previous = ""
    feedback = ""
    final_body = ""
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = build_character_worker_prompt(
            worldview=worldview,
            world_bible=world_bible,
            previous_output=previous,
            feedback=feedback,
        )
        raw = _call_llm(worker_prompt, model=model, temperature=temperature)
        body = _normalize_markdown(raw)
        previous = body
        final_body = body

        verdict = judge_character_bible(
            source=world_bible,
            output=body,
            model=judge_model_name,
        )
        last_verdict = verdict
        logger.info(
            "character_bible judge round=%s done=%s score=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
        )
        if verdict["done"]:
            break
        feedback = verdict["feedback"]

    out_path.write_text(final_body, encoding="utf-8")
    # 把末轮 judge 摘要附在同目录旁路文件，便于排查（不污染主产物结构时可忽略）
    meta_path = workspace / "character_bible_judge.json"
    try:
        import json

        meta_path.write_text(
            json.dumps(last_verdict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
