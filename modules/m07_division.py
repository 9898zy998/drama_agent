"""模块 7：把 outline 划分到 E1-En（每集连续叙事 + 【信息差】），并做 Judge 面板迭代。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from modules.episode_judges import (
    HOOK_SKILL_PATH,
    JUDGE_PASS_SCORE,
    REVERSAL_SKILL_PATH,
    STAGE_DIVISION,
    call_llm,
    episode_set_issues,
    scope_text,
    load_skill,
    normalize_markdown,
    run_judge_panel,
    split_episodes,
)
from modules.m01_plan import (
    DEFAULT_DIVISION_MODEL,
    DEFAULT_EPISODE_COUNT,
    DEFAULT_EPISODE_JUDGE_MODEL,
)
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import load_prompt, render_prompt

logger = logging.getLogger(__name__)

DIVISION_FILENAME = "division_E1-E10.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
OUTLINE_FILENAME = "outline_E1-E10.md"

WORKER_PROMPT = "stages/07_division.md"
GENERAL_JUDGE_PROMPT = "judges/07_division_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
FORBIDDEN_FIELDS = ("【正文】", "【反转】", "【钩子】")
INFO_GAP_ITEMS = ("信息差互动", "钩子信息差")
HALF_LINE_ENDINGS = ("——", "…")
CLOSING_QUOTES = "”」』\"'"
CUT_MARK = "〔切点〕"


def _ends_half_line(body: str) -> bool:
    narrative = body.split("【信息差】", 1)[0].rstrip().rstrip(CLOSING_QUOTES).rstrip()
    return narrative.endswith(HALF_LINE_ENDINGS)


def half_line_issues(episodes: dict[int, str], episode_count: int) -> list[str]:
    """台词半句切是受限手法：每 5 集最多 1 集（至少允许 1 集），且不能相邻。"""
    cut = [n for n in range(1, episode_count + 1) if n in episodes and _ends_half_line(episodes[n])]
    limit = max(1, episode_count // 5)
    issues = []
    if len(cut) > limit:
        issues.append(
            f"集尾台词半句切用了 {len(cut)} 集（E{'、E'.join(map(str, cut))}），最多 {limit} 集；"
            "其余集尾改成完整动作、完整说出的台词或人物现身"
        )
    adjacent = [f"E{a}/E{b}" for a, b in zip(cut, cut[1:]) if b == a + 1]
    if adjacent:
        issues.append(f"相邻两集都用台词半句切：{'、'.join(adjacent)}")
    return issues


def flatten_outline(outline: str) -> str:
    """去掉 outline 的分段，段尾钩子句后标 CUT_MARK。

    分段是按集写的，留着会让划分照段落一段切一集，密度无法平铺；段尾句是写好的钩子，标出来供优先切。
    """
    lines = [line.strip() for line in outline.splitlines()]
    title = [line for line in lines if line.startswith("#")]
    paragraphs = [line for line in lines if line and not line.startswith("#")]
    body = "".join(p + CUT_MARK for p in paragraphs[:-1]) + "".join(paragraphs[-1:])
    return "\n\n".join([*title, body]) if body else outline


def build_division_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    character_bible: str,
    story_plan: str,
    outline: str,
    previous_output: str = "",
    feedback: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        SHORT_DRAMA_SOCIAL_RULES=load_prompt("common/short_drama_social_rules.md").strip(),
        DRAMA_QUALITY_RULES=load_prompt("common/drama_quality_rules.md").strip(),
        FIDELITY_RULES=load_prompt("common/fidelity_rules.md").strip(),
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        OUTLINE=outline.strip() or "（无 outline）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def check_division_structure(
    text: str, episode_count: int = DEFAULT_EPISODE_COUNT
) -> list[str]:
    """程序化硬检查：恰好 E1-En，每集有完整【信息差】、不按正文/反转/钩子分条，台词半句切不超限。"""
    episodes = split_episodes(text)
    issues = episode_set_issues(episodes, episode_count)
    for n in range(1, episode_count + 1):
        body = episodes.get(n)
        if body is None:
            continue
        if "【信息差】" not in body:
            issues.append(f"E{n} 缺少【信息差】字段")
        else:
            missing = [item for item in INFO_GAP_ITEMS if item not in body]
            if missing:
                issues.append(f"E{n} 的【信息差】缺少：{'、'.join(missing)}")
        forbidden = [f for f in FORBIDDEN_FIELDS if f in body]
        if forbidden:
            issues.append(f"E{n} 不得按正文/反转/钩子分条，出现了：{'、'.join(forbidden)}")
    issues.extend(half_line_issues(episodes, episode_count))
    return issues


def run_division(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_DIVISION_MODEL,
    judge_model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.1,
    judge_temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """读 world_bible + character_bible + story_plan + outline → 逐集划分 → Judge 面板迭代 → 落盘。

    全部轮次都未通过时，保留结构合格且得分最高的一稿。
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    input_paths = {
        name: workspace / name
        for name in (
            CHARACTER_BIBLE_FILENAME,
            STORY_PLAN_FILENAME,
            OUTLINE_FILENAME,
        )
    }
    missing = [str(p) for p in input_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")
    texts = {name: p.read_text(encoding="utf-8") for name, p in input_paths.items()}
    world_bible = load_world_bible(workspace)
    out_path = workspace / DIVISION_FILENAME

    reversal_skill = load_skill(REVERSAL_SKILL_PATH)
    hook_skill = load_skill(HOOK_SKILL_PATH)
    outline = flatten_outline(texts[OUTLINE_FILENAME])
    source = f"### 批次大纲 {OUTLINE_FILENAME}\n{outline.strip()}"

    previous = ""
    feedback = ""
    best: dict[str, Any] | None = None
    final: dict[str, Any] | None = None

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = scope_text(build_division_worker_prompt(
            worldview=worldview,
            world_bible=world_bible,
            character_bible=texts[CHARACTER_BIBLE_FILENAME],
            story_plan=texts[STORY_PLAN_FILENAME],
            outline=outline,
            previous_output=previous,
            feedback=feedback,
        ), episode_count)
        raw = call_llm(worker_prompt, model, temperature, tag="division")
        body = normalize_markdown(raw, f"division_E1-E{episode_count}").replace(CUT_MARK, "")
        previous = body

        structure_issues = check_division_structure(body, episode_count)
        if structure_issues:
            # 结构不合格时不调用 Judge，直接把硬检查问题作为反馈
            verdict: dict[str, Any] = {
                "done": False,
                "score": 0,
                "feedback": "结构检查未通过：" + "；".join(structure_issues),
            }
        else:
            verdict = run_judge_panel(
                stage=STAGE_DIVISION,
                general_prompt=GENERAL_JUDGE_PROMPT,
                source=source,
                output=body,
                reversal_skill=reversal_skill,
                hook_skill=hook_skill,
                model=judge_model,
                temperature=judge_temperature,
                episode_count=episode_count,
            )
        logger.info(
            "division judge round=%s done=%s score=%s structure_issues=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(structure_issues),
        )
        candidate = {
            "round": round_idx + 1,
            "body": body,
            "verdict": verdict,
            "structure_issues": structure_issues,
        }
        if best is None or (not structure_issues, verdict["score"]) > (
            not best["structure_issues"],
            best["verdict"]["score"],
        ):
            best = candidate
        if verdict["done"] and verdict["score"] > JUDGE_PASS_SCORE:
            final = candidate
            break
        feedback = verdict["feedback"]

    chosen = final or best
    assert chosen is not None
    out_path.write_text(chosen["body"], encoding="utf-8")
    meta_path = workspace / "division_judge.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **chosen["verdict"],
                    "structure_issues": chosen["structure_issues"],
                    "chosen_round": chosen["round"],
                    "passed": final is not None,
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
