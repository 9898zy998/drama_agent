"""模块 2a：从简短梗概和剧名定出调性卡 tone_card.md，供后续每一步的 worker 与 judge 使用。"""

from __future__ import annotations

import logging
from pathlib import Path

from modules.m01_plan import DEFAULT_WORLD_MODEL
from prompt_loader import render_prompt, set_prompt_context

logger = logging.getLogger(__name__)

TONE_CARD_FILENAME = "tone_card.md"
PROMPT_PATH = "stages/02a_tone_card.md"
MAX_ATTEMPTS = 2


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("tone_card LLM failed: %s", type(exc).__name__)
        return ""


def _clean(text: str) -> str:
    body = (text or "").strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0]
    body = body.strip()
    start = body.find("# 调性卡")
    return body[start:].strip() if start >= 0 else body


def run_tone_card(
    worldview: str,
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_WORLD_MODEL,
    temperature: float = 0.0,
) -> Path:
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    out_path = workspace / TONE_CARD_FILENAME
    prompt = render_prompt(PROMPT_PATH, WORLDVIEW_EXCERPT=worldview.strip() or "（无梗概）")

    card = ""
    for _ in range(MAX_ATTEMPTS):
        card = _clean(_call_llm(prompt, model=model, temperature=temperature))
        if "类型" in card and "不要写" in card:
            break
    if not card:
        raise RuntimeError("调性卡生成失败：模型返回为空")
    out_path.write_text(card + "\n", encoding="utf-8")
    set_prompt_context(TONE_CARD=card)
    return out_path


def load_tone_card(workspace_dir: str | Path) -> str:
    """读取工作区里已有的调性卡并设为当前 prompt 上下文；没有时返回空串，prompt 里填默认占位。"""
    path = Path(workspace_dir) / TONE_CARD_FILENAME
    card = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    set_prompt_context(TONE_CARD=card)
    return card
