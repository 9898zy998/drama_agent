"""模块 6：基于 world_bible + story_plan + retrieval_emotion + retrieval_reversal 生成 outline，并做逻辑 Judge 迭代。"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_EPISODE_COUNT, DEFAULT_OUTLINE_MODEL
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OUTLINE_FILENAME = "outline_E1-E10.md"
STORY_PLAN_FILENAME = "story_plan.md"
RETRIEVAL_EMOTION_FILENAME = "retrieval_emotion.md"
RETRIEVAL_REVERSAL_FILENAME = "retrieval_reversal.md"

WORKER_PROMPT = "stages/06_outline.md"
JUDGE_PROMPT = "judges/06_outline_logic.md"
WORKER_PROMPT_NOEMO = "stages/06_outline_noemo.md"
JUDGE_PROMPT_NOEMO = "judges/06_outline_logic_noemo.md"
MOTIVE_JUDGE_PROMPT = "judges/06_outline_motive.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
WORKER_PROMPT_NOREV = "stages/06_outline_norev.md"
WORKER_PROMPT_NOEMO_NOREV = "stages/06_outline_noemo_norev.md"

DEFAULT_MAX_JUDGE_RETRIES = 5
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
    episode_count: int = DEFAULT_EPISODE_COUNT,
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
        **_batch_values(episode_count),
    )


def _batch_values(episode_count: int) -> dict[str, str]:
    """按集数生成 prompt 里的批次说法；10 集时与原 prompt 逐字一致。"""
    n = max(1, int(episode_count))
    return {
        "OUTLINE_LENGTH": f"{180 * n}–{200 * n}",
        "BATCH": "十集" if n == 10 else f"这{n}集",
        "EMO_MIN": str(_emotion_min(n)),
    }


def _emotion_min(episode_count: int) -> int:
    return max(1, math.ceil(episode_count * 0.7))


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
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> str:
    batch = _batch_values(episode_count)
    return render_prompt(
        JUDGE_PROMPT if use_emotion else JUDGE_PROMPT_NOEMO,
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
        REVERSAL_CHECK=_REVERSAL_CHECK_ON if use_reversal else _REVERSAL_CHECK_OFF,
        BATCH=batch["BATCH"],
        EMO_MIN=batch["EMO_MIN"],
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


def _parse_judge_verdict(text: str, episode_count: int = DEFAULT_EPISODE_COUNT) -> dict[str, Any]:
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
    hook_problems = _hook_problems(
        data.get("钩子"), max_non_emotion=episode_count - _emotion_min(episode_count)
    )
    if hook_problems:
        done = False
        feedback = (feedback + "\n\n钩子不合格：\n" + "\n".join(hook_problems)).strip()
    if not feedback and not done:
        feedback = "Judge 未返回有效 JSON，请按大纲要求重写。"
    return {"done": done, "score": score, "feedback": feedback, "hook_problems": len(hook_problems)}


_BAD_HOOK_TYPES = ("流程预告", "已收束")
_HOOK_FORMS = ("动作", "来人", "台词")


def _hook_problems(items: Any, *, max_non_emotion: int = 3) -> list[str]:
    """Judge 逐段列出的集尾。总分给得宽也不行，有一段没切在兑现前、下一段没接住，就不通过。"""
    if not isinstance(items, list):
        return []
    problems: list[str] = []
    previous_type = ""
    for item in items:
        if not isinstance(item, dict):
            continue
        label = f"第{item.get('段', '?')}段结尾「{str(item.get('结尾', '')).strip()[:60]}」"
        kind = str(item.get("类型", "")).strip()
        reasons = []
        if kind in _BAD_HOOK_TYPES:
            reasons.append(f"是{kind}，不是钩子")
        if item.get("兑现前") is False:
            reasons.append("结果已经演完")
        if item.get("下一段接住") is False:
            reasons.append("下一段开头没有接住")
        if kind and kind == previous_type and kind not in _BAD_HOOK_TYPES:
            reasons.append(f"和上一段同为{kind}")
        form = str(item.get("结尾形式", "")).strip()
        if form and form not in _HOOK_FORMS:
            reasons.append("最后一句不是动作、来人或台词")
        if item.get("人物会这么做") is False:
            reasons.append("人物在当时的身份和目标下不会这么做")
        if "原因" in item and not str(item.get("原因") or "").strip():
            reasons.append("本段前文找不到这个结尾发生的原因")
        previous_type = kind
        if reasons:
            note = str(item.get("问题", "")).strip()
            problems.append(f"- {label}：{'；'.join(reasons)}" + (f"。{note}" if note else ""))
    flat = [
        str(item.get("段", "?"))
        for item in items
        if isinstance(item, dict) and item.get("情感相关") is False
    ]
    if len(flat) > max_non_emotion:
        problems.append(
            f"- 第{'、'.join(flat)}段结尾没有落在人物关系上，"
            f"情感无关的钩子最多 {max_non_emotion} 段，其余要改成背叛、有人出现、拒绝、越界等情感钩子"
        )
    return problems


def judge_outline(
    *,
    source: str,
    output: str,
    model: str,
    temperature: float = 0.0,
    use_emotion: bool = True,
    use_reversal: bool = True,
    characters: str = "",
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> dict[str, Any]:
    prompt = build_outline_judge_prompt(
        source=source,
        output=output,
        use_emotion=use_emotion,
        use_reversal=use_reversal,
        episode_count=episode_count,
    )
    raw = _call_llm(prompt, model=model, temperature=temperature)
    verdict = _parse_judge_verdict(raw, episode_count)
    motive = judge_motive(
        source=source,
        output=output,
        characters=characters,
        model=model,
        temperature=temperature,
    )
    if motive["problems"]:
        verdict["done"] = False
        verdict["feedback"] = (
            verdict["feedback"] + "\n\n人物动机不合逻辑：\n" + "\n".join(motive["problems"])
        ).strip()
    verdict["motive_problems"] = len(motive["problems"])
    verdict["motive_score"] = motive["score"]
    return verdict


def judge_motive(
    *,
    source: str,
    output: str,
    characters: str,
    model: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """逻辑 Judge 一次查七八项，人物动机常被放过。单独一次调用逐句问「他为什么这么做」。"""
    from utils import extract_json_from_advice_file

    prompt = render_prompt(
        MOTIVE_JUDGE_PROMPT,
        CHARACTERS=characters.strip() or "（无人物设定，按故事主线里的人物动机判断）",
        SOURCE=source.strip() or "（无源材料）",
        OUTPUT=output.strip() or "（无产出）",
    )
    try:
        data = extract_json_from_advice_file(_call_llm(prompt, model=model, temperature=temperature))
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    problems: list[str] = []
    for item in data.get("动作") or []:
        if not isinstance(item, dict) or item.get("合逻辑") is not False:
            continue
        line = f"- 第{item.get('段', '?')}段 {str(item.get('人物', '')).strip()}「{str(item.get('原文', '')).strip()[:60]}」"
        detail = "；".join(
            part
            for part in (str(item.get("问题", "")).strip(), f"改法：{str(item.get('改法', '')).strip()}" if str(item.get("改法", "")).strip() else "")
            if part
        )
        problems.append(f"{line}：{detail}" if detail else line)
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    return {"problems": problems, "score": score}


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
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """读 world_bible + story_plan + retrieval_emotion（+ retrieval_reversal）→ 扩写大纲 → Judge 迭代 → 落盘。

    use_emotion=False 不读 retrieval_emotion。use_reversal=False 不读 retrieval_reversal，并改用去掉反转用法的 prompt。
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    story_plan_path = workspace / STORY_PLAN_FILENAME
    emotion_path = workspace / RETRIEVAL_EMOTION_FILENAME
    out_path = workspace / output_filename

    required = [story_plan_path]
    if use_emotion:
        required.append(emotion_path)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    world_bible = load_world_bible(workspace)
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

    character_path = workspace / CHARACTER_BIBLE_FILENAME
    characters = character_path.read_text(encoding="utf-8") if character_path.is_file() else ""

    judge_model_name = (judge_model or model or DEFAULT_OUTLINE_MODEL).strip()
    previous = ""
    feedback = ""
    final_body = ""
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}
    best_key: tuple[int, int, int] | None = None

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
            episode_count=episode_count,
        )
        raw = _call_llm(worker_prompt, model=model, temperature=temperature)
        body = _normalize_markdown(raw)
        previous = body

        verdict = judge_outline(
            source=source,
            output=body,
            model=judge_model_name,
            use_emotion=use_emotion,
            use_reversal=use_reversal,
            characters=characters,
            episode_count=episode_count,
        )
        # 改一轮可能把上一轮改好的钩子又改坏，落盘的是评审最好的一轮，不是最后一轮。
        problems = int(verdict.get("hook_problems", 0)) + int(verdict.get("motive_problems", 0))
        key = (int(verdict["done"]), -problems, int(verdict["score"]))
        if best_key is None or key > best_key:
            best_key = key
            final_body = body
            last_verdict = {**verdict, "round": round_idx + 1}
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
