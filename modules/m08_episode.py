"""模块 8：按 division 逐集撰写【正文】【反转】【钩子】，并做 Judge 面板迭代。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import (
    HOOK_SKILL_PATH,
    JUDGE_PASS_SCORE,
    REVERSAL_SKILL_PATH,
    STAGE_EPISODE,
    call_llm,
    episode_set_issues,
    load_skill,
    normalize_markdown,
    run_judge_panel,
    split_episodes,
)
from modules.m01_plan import (
    DEFAULT_EPISODE_COUNT,
    DEFAULT_EPISODE_JUDGE_MODEL,
    DEFAULT_EPISODE_MODEL,
)
from prompt_loader import load_prompt, render_prompt

logger = logging.getLogger(__name__)

EPISODES_FILENAME = "episodes_E1-E10.md"
WORLD_BIBLE_FILENAME = "world_bible.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
OUTLINE_FILENAME = "outline_E1-E10.md"
DIVISION_FILENAME = "division_E1-E10.md"

WORKER_PROMPT = "stages/08_episode.md"
GENERAL_JUDGE_PROMPT = "judges/08_episode_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
REQUIRED_FIELDS = ("【正文】", "【反转】", "【钩子】")


def build_episode_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    character_bible: str,
    story_plan: str,
    outline: str,
    division: str,
    reversal_skill: str,
    hook_skill: str,
    previous_output: str = "",
    feedback: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        REVERSAL_SKILL=reversal_skill,
        HOOK_SKILL=hook_skill,
        SHORT_DRAMA_SOCIAL_RULES=load_prompt("common/short_drama_social_rules.md").strip(),
        DRAMA_QUALITY_RULES=load_prompt("common/drama_quality_rules.md").strip(),
        FIDELITY_RULES=load_prompt("common/fidelity_rules.md").strip(),
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        OUTLINE=outline.strip() or "（无 outline）",
        DIVISION=division.strip() or "（无 division）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def check_episode_structure(
    text: str, episode_count: int = DEFAULT_EPISODE_COUNT
) -> list[str]:
    """程序化硬检查：恰好 E1-En，每集有正文/反转/钩子且只有一个主反转字段。"""
    episodes = split_episodes(text)
    issues = episode_set_issues(episodes, episode_count)
    for n in range(1, episode_count + 1):
        body = episodes.get(n)
        if body is None:
            continue
        missing = [f for f in REQUIRED_FIELDS if f not in body]
        if missing:
            issues.append(f"E{n} 缺少字段：{'、'.join(missing)}")
        if re.search(r"反转\s*[123一二三]", body) or re.search(r"【反转[123一二三]】", body):
            issues.append(f"E{n} 禁止输出多个主反转字段（反转1/2/3）；每集仅1个【反转】")
    return issues


def run_episodes(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_EPISODE_MODEL,
    judge_model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.1,
    judge_temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """读 bible + story_plan + outline + division → 逐集撰写 → Judge 面板迭代 → 落盘。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    input_paths = {
        name: workspace / name
        for name in (
            WORLD_BIBLE_FILENAME,
            CHARACTER_BIBLE_FILENAME,
            STORY_PLAN_FILENAME,
            OUTLINE_FILENAME,
            DIVISION_FILENAME,
        )
    }
    missing = [str(p) for p in input_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")
    texts = {name: p.read_text(encoding="utf-8") for name, p in input_paths.items()}
    out_path = workspace / EPISODES_FILENAME

    reversal_skill = load_skill(REVERSAL_SKILL_PATH)
    hook_skill = load_skill(HOOK_SKILL_PATH)
    source = "\n\n".join(
        [
            f"### 全剧计划 {STORY_PLAN_FILENAME}\n{texts[STORY_PLAN_FILENAME].strip()}",
            f"### 批次大纲 {OUTLINE_FILENAME}\n{texts[OUTLINE_FILENAME].strip()}",
            f"### 逐集划分 {DIVISION_FILENAME}\n{texts[DIVISION_FILENAME].strip()}",
            f"### {REVERSAL_SKILL_PATH.name}\n{reversal_skill}",
            f"### {HOOK_SKILL_PATH.name}\n{hook_skill}",
        ]
    )

    previous = ""
    feedback = ""
    final_body = ""
    structure_issues: list[str] = []
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = build_episode_worker_prompt(
            worldview=worldview,
            world_bible=texts[WORLD_BIBLE_FILENAME],
            character_bible=texts[CHARACTER_BIBLE_FILENAME],
            story_plan=texts[STORY_PLAN_FILENAME],
            outline=texts[OUTLINE_FILENAME],
            division=texts[DIVISION_FILENAME],
            reversal_skill=reversal_skill,
            hook_skill=hook_skill,
            previous_output=previous,
            feedback=feedback,
        )
        raw = call_llm(worker_prompt, model, temperature, tag="episode")
        body = normalize_markdown(raw, "episodes_E1-E10")
        previous = body
        final_body = body

        structure_issues = check_episode_structure(body, episode_count)
        if structure_issues:
            # 结构不合格时不调用 Judge，直接把硬检查问题作为反馈
            verdict: dict[str, Any] = {
                "done": False,
                "score": 0,
                "feedback": "结构检查未通过：" + "；".join(structure_issues),
            }
        else:
            verdict = run_judge_panel(
                stage=STAGE_EPISODE,
                general_prompt=GENERAL_JUDGE_PROMPT,
                source=source,
                output=body,
                reversal_skill=reversal_skill,
                hook_skill=hook_skill,
                model=judge_model,
                temperature=judge_temperature,
            )
        last_verdict = verdict
        logger.info(
            "episode judge round=%s done=%s score=%s structure_issues=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(structure_issues),
        )
        if verdict["done"] and verdict["score"] > JUDGE_PASS_SCORE:
            break
        feedback = verdict["feedback"]

    out_path.write_text(final_body, encoding="utf-8")
    meta_path = workspace / "episodes_judge.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **last_verdict,
                    "structure_issues": structure_issues,
                    "model": model,
                    "judge_model": judge_model,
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
