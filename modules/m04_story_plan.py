"""模块 4：基于 world_bible + character_bible 生成 story_plan，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_STORY_PLAN_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

STORY_PLAN_FILENAME = "story_plan.md"
WORLD_BIBLE_FILENAME = "world_bible.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
RETRIEVAL_EMOTION_FILENAME = "retrieval_emotion.md"
WORKER_PROMPT = "stages/04_story_plan.md"
JUDGE_PROMPT = "judges/04_story_plan_logic.md"
WORKER_PROMPT_NOEMO = "stages/04_story_plan_noemo.md"
JUDGE_PROMPT_NOEMO = "judges/04_story_plan_logic_noemo.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
JUDGE_PASS_SCORE = 80
DEFAULT_EPISODE_START = 1
DEFAULT_EPISODE_END = 10


_RANGE_RE = re.compile(r"第\s*(\d+)\s*[-－~～至到]\s*(\d+)\s*集")


def parse_episode_range(worldview: str, default: tuple[int, int] | None = None) -> tuple[int, int]:
    """从世界观原文首部解析集数范围，如「# 炽爱危局 第1-10集」→ (1, 10)。

    只看前 5 行；解析失败返回 default（默认 (1, 10)）。
    """
    fallback = default or (DEFAULT_EPISODE_START, DEFAULT_EPISODE_END)
    head = "\n".join((worldview or "").strip().splitlines()[:5])
    m = _RANGE_RE.search(head)
    if not m:
        return fallback
    start, end = int(m.group(1)), int(m.group(2))
    if start < 1 or end < start:
        return fallback
    return start, end


def format_episode_range(start: int, end: int) -> str:
    """生成写进 prompt 的集数范围说明，worker 与 judge 共用。"""
    count = end - start + 1
    return (
        f"第 {start} 集至第 {end} 集，共 {count} 集。"
        f"必须恰好输出 {count} 个节点，一集一个，标题从「### 第{start}集」到「### 第{end}集」。"
    )


def build_story_plan_worker_prompt(
    *,
    world_bible: str,
    character_bible: str,
    retrieval_emotion: str = "",
    previous_output: str = "",
    feedback: str = "",
    use_emotion: bool = True,
    episode_range: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT if use_emotion else WORKER_PROMPT_NOEMO,
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        RETRIEVAL_EMOTION=retrieval_emotion.strip() or "（无 retrieval_emotion）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
        EPISODE_RANGE=episode_range.strip()
        or format_episode_range(DEFAULT_EPISODE_START, DEFAULT_EPISODE_END),
    )


def build_story_plan_judge_prompt(
    *, source: str, output: str, use_emotion: bool = True
) -> str:
    return render_prompt(
        JUDGE_PROMPT if use_emotion else JUDGE_PROMPT_NOEMO,
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
    )


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    model_name = (model or DEFAULT_STORY_PLAN_MODEL).strip() or DEFAULT_STORY_PLAN_MODEL
    try:
        _, text = code_lab(prompt, model=model_name, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("story_plan LLM failed: %s", type(exc).__name__)
        return ""


def _normalize_markdown(body: str, title: str = "story_plan") -> str:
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
        feedback = "Judge 未返回有效 JSON，请按主线计划要求重写。"

    checks = data.get("checks", [])
    if not isinstance(checks, list):
        checks = []

    blocking = False
    boundary_checked = False
    for item in checks:
        if not isinstance(item, dict):
            continue
        if item.get("blocking"):
            blocking = True
        if "结局边界" in str(item.get("claim", "")):
            boundary_checked = True
    if not boundary_checked:
        blocking = True
        score = min(score, 40)
        note = (
            "结局边界未核验通过：详细梗概最后一个具体事件必须只在本段最后一集完成。"
            "若该事件已在更早集数完成，把它移到最后一集，删掉其后的结盟、入驻、摊牌，"
            "并把空档改成结局之前、不同角色在不同场景推进的剧情。"
        )
        feedback = f"{note}\n{feedback}".strip() if feedback else note
    elif blocking:
        score = min(score, 60)
    done = bool(data.get("done")) and score > JUDGE_PASS_SCORE and not blocking

    return {
        "checks": checks,
        "done": done,
        "score": score,
        "feedback": feedback,
    }


def judge_story_plan(
    *,
    source: str,
    output: str,
    model: str,
    temperature: float = 0.0,
    use_emotion: bool = True,
) -> dict[str, Any]:
    prompt = build_story_plan_judge_prompt(
        source=source, output=output, use_emotion=use_emotion
    )
    raw = _call_llm(prompt, model=model, temperature=temperature)
    return _parse_judge_verdict(raw)


def run_story_plan(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_STORY_PLAN_MODEL,
    judge_model: str | None = None,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    use_emotion: bool = True,
    episode_start: int = DEFAULT_EPISODE_START,
    episode_end: int = DEFAULT_EPISODE_END,
) -> Path:
    """读 world_bible + character_bible + retrieval_emotion → 生成主线 → Judge 迭代。

    use_emotion=False 为消融：不读 retrieval_emotion，改用 *_noemo prompt。
    episode_start/episode_end 指定本段集数范围，写进 worker 与 judge 的输入。
    """
    episode_range = format_episode_range(int(episode_start), int(episode_end))
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    world_bible_path = workspace / WORLD_BIBLE_FILENAME
    character_bible_path = workspace / CHARACTER_BIBLE_FILENAME
    emotion_path = workspace / RETRIEVAL_EMOTION_FILENAME
    out_path = workspace / STORY_PLAN_FILENAME

    if not world_bible_path.is_file():
        raise FileNotFoundError(f"缺少 world_bible：{world_bible_path}")
    if not character_bible_path.is_file():
        raise FileNotFoundError(f"缺少 character_bible：{character_bible_path}")

    world_bible = world_bible_path.read_text(encoding="utf-8")
    character_bible = character_bible_path.read_text(encoding="utf-8")
    retrieval_emotion = (
        emotion_path.read_text(encoding="utf-8")
        if use_emotion and emotion_path.is_file()
        else ""
    )
    source = (
        f"## 集数范围\n\n{episode_range}\n\n"
        f"## world_bible\n\n{world_bible.strip()}\n\n"
        f"## character_bible\n\n{character_bible.strip()}"
    )
    if use_emotion:
        source += f"\n\n## retrieval_emotion\n\n{retrieval_emotion.strip() or '（无）'}"

    judge_model_name = (judge_model or model or DEFAULT_STORY_PLAN_MODEL).strip()
    previous = ""
    feedback = ""
    final_body = ""
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = build_story_plan_worker_prompt(
            world_bible=world_bible,
            character_bible=character_bible,
            retrieval_emotion=retrieval_emotion,
            previous_output=previous,
            feedback=feedback,
            use_emotion=use_emotion,
            episode_range=episode_range,
        )
        raw = _call_llm(worker_prompt, model=model, temperature=temperature)
        body = _normalize_markdown(raw)
        previous = body
        final_body = body

        verdict = judge_story_plan(
            source=source,
            output=body,
            model=judge_model_name,
            use_emotion=use_emotion,
        )
        last_verdict = verdict
        logger.info(
            "story_plan judge round=%s done=%s score=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
        )
        if verdict["done"]:
            break
        feedback = verdict["feedback"]

    out_path.write_text(final_body, encoding="utf-8")
    meta_path = workspace / "story_plan_judge.json"
    try:
        meta_path.write_text(
            json.dumps(last_verdict, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path
