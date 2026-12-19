"""短剧 Agent 入口：模块 1–8（至 episodes）。"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path

from modules.m01_plan import (
    DEFAULT_DIVISION_MODEL,
    DEFAULT_EPISODE_MODEL,
    DEFAULT_OUTLINE_MODEL,
    DEFAULT_STORY_PLAN_JUDGE_MODEL,
    Plan,
    PlanStep,
    StepStatus,
    build_drama_plan,
)
from modules.m02a_tone_card import load_tone_card, run_tone_card
from modules.m02_world_bible import run_world_bible
from modules.m02b_world_reversal import run_world_reversal
from modules.m03_character_bible import run_character_bible
from modules.m04_story_plan import (
    parse_episode_range,
    realign_outline_state,
    realign_text_state,
    run_story_plan,
)
from modules.m05_retrieve_emotion import run_retrieve_emotion
from modules.m05b_retrieve_reversal import run_retrieve_reversal
from modules.m06_outline import run_outline
from modules.m06b_backstory import run_backstory
from modules.m06c_boundary import run_boundary
from modules.m07_division import run_division
from modules.m08_episode import run_episodes
from modules.m09_episode_polish import FLUENT_FILENAME, run_episode_polish
from prompt_loader import configure_backstory

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_PLAN_STORE = ROOT_DIR / "plan_store"
DEFAULT_WORKSPACE = ROOT_DIR / "agent_workspace"
DEFAULT_WORKSPACE_NOEMO = ROOT_DIR / "agent_workspace_noemo"


def _new_plan_id() -> str:
    return uuid.uuid4().hex[:12]


def save_plan(plan: Plan, plan_store_dir: Path) -> Path:
    plan_store_dir.mkdir(parents=True, exist_ok=True)
    plan.updated_at = time.time()
    path = plan_store_dir / f"plan_{plan.plan_id}.json"
    path.write_text(
        json.dumps(plan.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def build_and_save_plan(
    input_content: str = "",
    *,
    plan_id: str | None = None,
    plan_store_dir: Path | None = None,
    source_files: dict[str, str] | None = None,
) -> tuple[Plan, Path]:
    start, end = parse_episode_range(input_content)
    plan = build_drama_plan(
        plan_id=plan_id or _new_plan_id(),
        input_content=input_content,
        episode_count=end - start + 1,
        source_files=source_files,
    )
    out_dir = plan_store_dir or DEFAULT_PLAN_STORE
    path = save_plan(plan, out_dir)
    return plan, path


# ================================== 上面是模块1 ==================================


def _find_step(plan: Plan, step_type: str) -> PlanStep | None:
    for step in plan.steps:
        if step.step_type == step_type:
            return step
    return None


def run_module2a_tone_card(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
) -> Path:
    """执行 tone_card：定出调性卡并设为后续所有 prompt 的 TONE_CARD。"""
    step = _find_step(plan, "tone_card")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=tone_card 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_tone_card(plan.input_content, workspace_dir, model=step.model)
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块2a ==================================


def run_module2_world_bible(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_judge: bool = False,
) -> Path:
    """执行计划中的 world_enrichment 步，写入 world_bible.md 并回写 plan。"""
    step = _find_step(plan, "world_enrichment")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=world_enrichment 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_world_bible(
            plan.input_content,
            workspace_dir,
            model=step.model,
            use_judge=use_judge,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "world_bible_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


def run_module2b_world_reversal(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
) -> Path:
    """执行 world_reversal：按局部处境检索事件回应，通过适配核验后融入概述。"""
    step = _find_step(plan, "world_reversal")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=world_reversal 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_world_reversal(workspace_dir, model=step.model)
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


def skip_module2b_world_reversal(plan: Plan, *, plan_store_dir: Path) -> None:
    """默认关闭模块2b：将 world_reversal 步标记为 skipped。"""
    step = _find_step(plan, "world_reversal")
    if step is None:
        return
    step.status = StepStatus.SKIPPED.value
    step.judge_feedback = "disabled by default (use --world-reversal to enable)"
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)


# ================================== 上面是模块2 ==================================


def run_module3_character_bible(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_judge: bool = False,
) -> Path:
    """执行计划中的 character_enrichment 步，写入 character_bible.md 并回写 plan。"""
    step = _find_step(plan, "character_enrichment")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=character_enrichment 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_character_bible(
            workspace_dir,
            worldview=plan.input_content,
            model=step.model,
            use_judge=use_judge,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "character_bible_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块3 ==================================


def run_module5_retrieve_emotion(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
) -> Path:
    """执行计划中的 retrieve_emotion 步：按场景确定副标签，并检索改写素材。"""
    step = _find_step(plan, "retrieve_emotion")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=retrieve_emotion 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_retrieve_emotion(workspace_dir)
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块5 ==================================


def skip_module5_retrieve_emotion(plan: Plan, *, plan_store_dir: Path) -> None:
    """消融：不抽感情库，将 retrieve_emotion 步标记为 skipped。"""
    step = _find_step(plan, "retrieve_emotion")
    if step is None:
        return
    step.status = StepStatus.SKIPPED.value
    step.judge_feedback = "disabled by default (use --emotion to enable)"
    save_plan(plan, plan_store_dir)


def run_module4_story_plan(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_emotion: bool = True,
    use_claims: bool = False,
    use_judge: bool = False,
) -> Path:
    """执行计划中的 story_planning 步，写入 story_plan.md 并回写 plan。"""
    step = _find_step(plan, "story_planning")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=story_planning 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    # 集数范围以世界观首行为准（如「# 炽爱危局 第1-10集」），解析失败回退到 1..episode_count
    episode_start, episode_end = parse_episode_range(
        plan.input_content, default=(1, int(plan.episode_count))
    )
    try:
        out_path = run_story_plan(
            workspace_dir,
            model=step.model,
            judge_model=DEFAULT_STORY_PLAN_JUDGE_MODEL,
            use_emotion=use_emotion,
            use_claims=use_claims,
            use_judge=use_judge,
            episode_start=episode_start,
            episode_end=episode_end,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "story_plan_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块4 ==================================


def run_module6_outline(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_emotion: bool = True,
    use_reversal: bool = False,
    use_claims: bool = False,
    use_judge: bool = False,
) -> Path:
    """执行计划中的 outline_batch 步，写入 outline_E1-E10.md 并回写 plan。"""
    step = _find_step(plan, "outline_batch")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=outline_batch 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_outline(
            workspace_dir,
            model=step.model,
            use_emotion=use_emotion,
            use_reversal=use_reversal,
            use_claims=use_claims,
            use_judge=use_judge,
            episode_count=int(plan.episode_count),
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "outline_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块6 ==================================


def run_module6c_boundary(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_judge: bool = False,
) -> Path:
    """执行 outline_boundary：按 story_plan 的剧情落点和禁止提前描写内容，裁掉 outline 越界的部分。"""
    step = _find_step(plan, "outline_boundary")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=outline_boundary 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_boundary(workspace_dir, model=step.model, use_judge=use_judge)
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "boundary_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


def run_module6b_backstory(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
) -> Path:
    """执行 outline_backstory：检查每个事件是否缺前情，需要的在 outline 里插入闪回。"""
    step = _find_step(plan, "outline_backstory")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=outline_backstory 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_backstory(
            workspace_dir,
            worldview=plan.input_content,
            model=step.model,
            episode_count=int(plan.episode_count),
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "backstory_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


def skip_module6b_backstory(plan: Plan, *, plan_store_dir: Path) -> None:
    step = _find_step(plan, "outline_backstory")
    if step is None:
        return
    step.status = StepStatus.SKIPPED.value
    step.judge_feedback = "disabled by default (use --backstory to enable)"
    save_plan(plan, plan_store_dir)


# ================================== 上面是模块6b ==================================


def run_module7_division(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_judge: bool = False,
) -> Path:
    """执行计划中的 episode_division 步：把 outline 划分到各集，写入 division_E1-E10.md。"""
    step = _find_step(plan, "episode_division")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=episode_division 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        out_path = run_division(
            workspace_dir,
            worldview=plan.input_content,
            model=step.model,
            episode_count=int(plan.episode_count),
            use_judge=use_judge,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "division_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块7 ==================================


def run_module8_episode(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
) -> Path:
    """执行计划中的 episode_writing 步：按 division 逐集写正文/反转/钩子，写入 episodes_E1-E10.md。"""
    step = _find_step(plan, "episode_writing")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=episode_writing 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        episode_start, _ = parse_episode_range(
            plan.input_content, default=(1, int(plan.episode_count))
        )
        out_path = run_episodes(
            workspace_dir,
            worldview=plan.input_content,
            model=step.model,
            episode_count=int(plan.episode_count),
            episode_start=episode_start,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "episodes_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


def run_module9_episode_polish(
    plan: Plan,
    *,
    workspace_dir: Path,
    plan_store_dir: Path,
    use_judge: bool = False,
) -> Path:
    """执行 episode_polish：把各集正文改得更有逻辑、更流畅，不改已发生的事。"""
    step = _find_step(plan, "episode_polish")
    if step is None:
        raise RuntimeError("计划中缺少 step_type=episode_polish 的步骤")

    step.status = StepStatus.IN_PROGRESS.value
    save_plan(plan, plan_store_dir)

    try:
        episode_start, _ = parse_episode_range(
            plan.input_content, default=(1, int(plan.episode_count))
        )
        out_path = run_episode_polish(
            workspace_dir,
            model=step.model,
            episode_count=int(plan.episode_count),
            episode_start=episode_start,
            use_judge=use_judge,
        )
    except Exception as exc:
        step.status = StepStatus.FAILED.value
        step.judge_feedback = str(exc)
        save_plan(plan, plan_store_dir)
        raise

    step.status = StepStatus.COMPLETED.value
    step.result = str(out_path)
    meta = workspace_dir / "episodes_fluent_judge.json"
    if meta.is_file():
        try:
            verdict = json.loads(meta.read_text(encoding="utf-8"))
            step.judge_feedback = str(verdict.get("feedback", "") or "")
        except Exception:
            pass
    plan.current_step_index = max(plan.current_step_index, step.id)
    save_plan(plan, plan_store_dir)
    return out_path


# ================================== 上面是模块9 ==================================


def run_outline_from_candidates(workspace_dir: Path, k: int, *, use_claims: bool = False, use_judge: bool = False) -> None:
    """用已写好的 10 条或 20 条反转候选，只重跑 outline。"""
    src = f"retrieval_reversal_{k}.md"
    out = f"outline_E1-E10_k{k}.md"
    meta = f"outline_k{k}_judge.json"
    if not (workspace_dir / src).is_file():
        raise FileNotFoundError(f"缺少候选文件: {workspace_dir / src}")
    print(f"[候选{k}] {src}")
    path = run_outline(
        workspace_dir,
        use_emotion=True,
        use_reversal=True,
        use_claims=use_claims,
        use_judge=use_judge,
        reversal_filename=src,
        output_filename=out,
        judge_meta_filename=meta,
    )
    print(f"[候选{k}] outline -> {path}")


def run_reversal_ablation(workspace_dir: Path, *, use_claims: bool = False, use_judge: bool = False) -> None:
    """同一份 story_plan 上各跑一遍有反转、无反转的 outline，不重跑前面的模块。"""
    print(f"[消融] 工作区 {workspace_dir}")
    rev_path = run_outline(
        workspace_dir,
        use_emotion=True,
        use_reversal=True,
        use_claims=use_claims,
        use_judge=use_judge,
        output_filename="outline_E1-E10_rev.md",
        judge_meta_filename="outline_rev_judge.json",
    )
    print(f"[消融] 有反转 -> {rev_path}")
    norev_path = run_outline(
        workspace_dir,
        use_emotion=True,
        use_reversal=False,
        use_claims=use_claims,
        use_judge=use_judge,
        output_filename="outline_E1-E10_norev.md",
        judge_meta_filename="outline_norev_judge.json",
    )
    print(f"[消融] 无反转 -> {norev_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="短剧 Agent：plan → … → emotion → story_plan → reversal → outline → division → episodes"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default="",
        help="世界观文件路径。--ablation-reversal 时不需要",
    )
    parser.add_argument(
        "--plan-id",
        type=str,
        default="",
        help="可选：指定 plan_id；默认随机 12 位 hex",
    )
    parser.add_argument(
        "--plan-store",
        type=str,
        default=str(DEFAULT_PLAN_STORE),
        help="计划表 JSON 保存目录",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default="",
        help=(
            "中间产物目录（world_bible.md 等）；默认 agent_workspace，"
            "未加 --emotion 时默认 agent_workspace_noemo"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="最终稿文件路径。跑完后把 episodes 复制到这里，父目录不存在会创建。",
    )
    parser.add_argument(
        "--emotion",
        action="store_true",
        help="开启模块5：检索感情关系库，故事主线和大纲使用含感情素材的提示词（默认关闭）",
    )
    parser.add_argument(
        "--claims",
        action="store_true",
        help="开启原子主张：从梗概和故事主线抽取主张，并在主线与大纲里核对、补写（默认关闭）",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="开启概述、人设、主线、大纲、越界、分集和润色的评审。默认关闭。原子主张、闪回和情感检索库的核对仍由各自的开关决定",
    )
    parser.add_argument(
        "--world-reversal",
        action="store_true",
        help="开启模块2b：从反转库检索事件融入 world_bible_enriched（默认关闭）",
    )
    parser.add_argument(
        "--reversal",
        action="store_true",
        help="开启模块5b：检索反转库并在 outline 中使用 retrieval_reversal（默认关闭）",
    )
    parser.add_argument(
        "--outline-k",
        type=int,
        choices=(10, 20),
        default=None,
        help="只用已有的 retrieval_reversal_10.md 或 retrieval_reversal_20.md 重跑 outline 后退出",
    )
    parser.add_argument(
        "--ablation-reversal",
        action="store_true",
        help=(
            "只用已有 workspace 的 world_bible、story_plan、retrieval_emotion、retrieval_reversal，"
            "各写一份有反转和无反转的 outline 后退出"
        ),
    )
    parser.add_argument(
        "--backstory",
        action="store_true",
        help="开启闪回：模块6b，以及故事计划、大纲、分集、正文和润色里的闪回写法（默认关闭，关闭后这些环节都不写闪回）",
    )
    parser.add_argument(
        "--backstory-only",
        action="store_true",
        help="只在已有 workspace 的 outline 上跑一遍前情闪回检查后退出（需要 --workspace）",
    )
    args = parser.parse_args()
    configure_backstory(args.backstory or args.backstory_only)
    use_emotion = args.emotion
    use_claims = args.claims
    use_reversal = args.reversal
    use_judge = args.judge

    if args.backstory_only:
        workspace_dir = Path(args.workspace) if args.workspace else DEFAULT_WORKSPACE
        load_tone_card(workspace_dir)
        worldview = Path(args.input_file).read_text(encoding="utf-8") if args.input_file else ""
        start, end = parse_episode_range(worldview) if worldview else (1, 10)
        path = run_backstory(workspace_dir, worldview=worldview, episode_count=end - start + 1)
        print(f"[模块6b] outline（含闪回） -> {path}")
        return

    if args.outline_k or args.ablation_reversal:
        workspace_dir = Path(args.workspace) if args.workspace else DEFAULT_WORKSPACE
        load_tone_card(workspace_dir)
        if args.outline_k:
            run_outline_from_candidates(workspace_dir, args.outline_k, use_claims=use_claims, use_judge=use_judge)
        if args.ablation_reversal:
            run_reversal_ablation(workspace_dir, use_claims=use_claims, use_judge=use_judge)
        return

    if not args.input_file:
        parser.error("缺少 --input-file")
    input_path = Path(args.input_file).expanduser().resolve()
    input_content = input_path.read_text(encoding="utf-8")
    source_files = {"worldview": str(input_path)}
    plan_store_dir = Path(args.plan_store)
    if args.workspace:
        workspace_dir = Path(args.workspace)
    elif not use_emotion:
        workspace_dir = DEFAULT_WORKSPACE_NOEMO
    else:
        workspace_dir = DEFAULT_WORKSPACE

    plan, plan_path = build_and_save_plan(
        input_content=input_content,
        plan_id=args.plan_id or None,
        plan_store_dir=plan_store_dir,
        source_files=source_files,
    )

    print(f"[模块1] plan -> {plan_path}")
    if use_judge:
        print("[评审] 已开启")
    else:
        print("[评审] 已跳过（加 --judge 开启）；原子主张、闪回、情感检索库仍按各自开关运行")
    tone_path = run_module2a_tone_card(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
    )
    print(f"[模块2a] tone_card -> {tone_path}")

    world_path = run_module2_world_bible(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_judge=use_judge,
    )
    print(f"[模块2] world_bible -> {world_path}")

    if args.world_reversal:
        enriched_path = run_module2b_world_reversal(
            plan,
            workspace_dir=workspace_dir,
            plan_store_dir=plan_store_dir,
        )
        print(f"[模块2b] world_bible_enriched -> {enriched_path}")
    else:
        skip_module2b_world_reversal(plan, plan_store_dir=plan_store_dir)
        print("[模块2b] 已跳过（加 --world-reversal 开启）")

    character_path = run_module3_character_bible(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_judge=use_judge,
    )
    print(f"[模块3] character_bible -> {character_path}")

    # story_plan prompt 依赖 retrieval_emotion，须先抽感情库再生成主线
    if use_emotion:
        emotion_path = run_module5_retrieve_emotion(
            plan,
            workspace_dir=workspace_dir,
            plan_store_dir=plan_store_dir,
        )
        print(f"[模块5] retrieval_emotion -> {emotion_path}")
    else:
        skip_module5_retrieve_emotion(plan, plan_store_dir=plan_store_dir)
        print("[模块5] 已跳过（加 --emotion 开启）")

    story_path = run_module4_story_plan(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_emotion=use_emotion,
        use_claims=use_claims,
        use_judge=use_judge,
    )
    print(f"[模块4] story_plan -> {story_path}")

    if use_reversal:
        reversal_path = run_retrieve_reversal(workspace_dir)
        print(f"[模块5b] retrieval_reversal -> {reversal_path}")
    else:
        print("[模块5b] 已跳过（加 --reversal 开启）")

    outline_path = run_module6_outline(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_emotion=use_emotion,
        use_reversal=use_reversal,
        use_claims=use_claims,
        use_judge=use_judge,
    )
    print(f"[模块6] outline -> {outline_path}")

    boundary_path = run_module6c_boundary(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_judge=use_judge,
    )
    print(f"[模块6c] outline（已裁越界） -> {boundary_path}")

    if not args.backstory:
        skip_module6b_backstory(plan, plan_store_dir=plan_store_dir)
        print("[模块6b] 已跳过（加 --backstory 开启）")
    else:
        backstory_path = run_module6b_backstory(
            plan,
            workspace_dir=workspace_dir,
            plan_store_dir=plan_store_dir,
        )
        print(f"[模块6b] outline（含闪回） -> {backstory_path}")

    if use_claims:
        outline_step = _find_step(plan, "outline_batch")
        outline_model = outline_step.model if outline_step is not None else DEFAULT_OUTLINE_MODEL
        realigned = realign_outline_state(
            workspace_dir,
            model=outline_model,
            judge_model=outline_model,
        )
        print(f"[模块6d] outline（叙事事实已核对） -> {realigned}")

    division_path = run_module7_division(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_judge=use_judge,
    )
    print(f"[模块7] division -> {division_path}")

    if use_claims:
        division_step = _find_step(plan, "episode_division")
        division_model = division_step.model if division_step is not None else DEFAULT_DIVISION_MODEL
        realign_text_state(
            division_path,
            Path(workspace_dir) / "division_state_ledger.md",
            model=division_model,
            judge_model=division_model,
        )
        print(f"[模块7d] division（叙事事实已核对） -> {division_path}")

    episodes_path = run_module8_episode(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
    )
    print(f"[模块8] episodes -> {episodes_path}")

    fluent_path = run_module9_episode_polish(
        plan,
        workspace_dir=workspace_dir,
        plan_store_dir=plan_store_dir,
        use_judge=use_judge,
    )
    print(f"[模块9] {FLUENT_FILENAME} -> {fluent_path}")
    if use_claims:
        polish_step = _find_step(plan, "episode_polish")
        polish_model = polish_step.model if polish_step is not None else DEFAULT_EPISODE_MODEL
        realign_text_state(
            fluent_path,
            Path(workspace_dir) / "fluent_state_ledger.md",
            model=polish_model,
            judge_model=polish_model,
        )
        print(f"[模块9d] {FLUENT_FILENAME}（叙事事实已核对） -> {fluent_path}")
    if args.output:
        dest = Path(args.output).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fluent_path, dest)
        print(f"[输出] {dest}")


if __name__ == "__main__":
    main()

#cd /data/flux/zhangruizhi/agent_new && python agent.py --input-file 世界观.txt

# cd /data/flux/zhangruizhi/agent_new && python agent.py --input-file 世界观.txt --emotion --claims --backstory

# cd /data/flux/zhangruizhi/agent_new
# python agent.py --ablation-reversal --workspace /data/flux/zhangruizhi/agent_new/agent_workspace

# cd /data/flux/zhangruizhi/agent_new

# python agent.py --outline-k 10 --workspace /data/flux/zhangruizhi/agent_new/agent_workspace

# python agent.py --outline-k 20 --workspace /data/flux/zhangruizhi/agent_new/agent_workspace
