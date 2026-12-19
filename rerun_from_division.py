"""复制已跑完的 workspace，从模块4（故事主线）或 7（分集）重跑到模块9，之前的产物沿用。"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (
    run_module4_story_plan,
    run_module6_outline,
    run_module6b_backstory,
    run_module6c_boundary,
    run_module7_division,
    run_module8_episode,
    run_module9_episode_polish,
)
from modules.m01_plan import DEFAULT_DIVISION_MODEL, DEFAULT_EPISODE_MODEL, DEFAULT_OUTLINE_MODEL, Plan
from modules.m04_story_plan import realign_outline_state, realign_text_state
from modules.m02a_tone_card import load_tone_card
from prompt_loader import configure_backstory

ROOT_DIR = Path(__file__).resolve().parent
DROP_PREFIXES = ("division_", "episodes_")
STORY_PLAN_DROP = ("story_plan", "world_claims", "outline", "boundary", "backstory")


def rerun(
    src: Path,
    dst: Path,
    output_dir: Path,
    plan_store: Path,
    start: str,
    *,
    use_emotion: bool,
    use_claims: bool,
    use_backstory: bool,
    use_judge: bool,
) -> str:
    configure_backstory(use_backstory)
    log = (src / "run.log").read_text(encoding="utf-8")
    plan_path = Path(re.search(r"\[模块1\] plan -> (\S+)", log).group(1))
    plan = Plan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))

    if dst.exists():
        shutil.rmtree(dst)
    drop = DROP_PREFIXES + (STORY_PLAN_DROP if start == "story_plan" else ())
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*(p + "*" for p in drop)))
    load_tone_card(dst)
    if start == "story_plan":
        run_module4_story_plan(
            plan, workspace_dir=dst, plan_store_dir=plan_store,
            use_emotion=use_emotion, use_claims=use_claims, use_judge=use_judge,
        )
        run_module6_outline(
            plan, workspace_dir=dst, plan_store_dir=plan_store,
            use_emotion=use_emotion, use_reversal=False, use_claims=use_claims, use_judge=use_judge,
        )
        run_module6c_boundary(plan, workspace_dir=dst, plan_store_dir=plan_store, use_judge=use_judge)
        if use_backstory:
            run_module6b_backstory(plan, workspace_dir=dst, plan_store_dir=plan_store)
        if use_claims:
            realign_outline_state(
                dst,
                model=DEFAULT_OUTLINE_MODEL,
                judge_model=DEFAULT_OUTLINE_MODEL,
            )
    division = run_module7_division(plan, workspace_dir=dst, plan_store_dir=plan_store, use_judge=use_judge)
    if use_claims:
        realign_text_state(
            division,
            dst / "division_state_ledger.md",
            model=DEFAULT_DIVISION_MODEL,
            judge_model=DEFAULT_DIVISION_MODEL,
        )
    run_module8_episode(plan, workspace_dir=dst, plan_store_dir=plan_store)
    fluent = run_module9_episode_polish(plan, workspace_dir=dst, plan_store_dir=plan_store, use_judge=use_judge)
    if use_claims:
        realign_text_state(
            fluent,
            dst / "fluent_state_ledger.md",
            model=DEFAULT_EPISODE_MODEL,
            judge_model=DEFAULT_EPISODE_MODEL,
        )
    shutil.copyfile(fluent, output_dir / f"{src.name}.md")
    return src.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", required=True)
    parser.add_argument("--dst-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--plan-store", default=str(ROOT_DIR / "plan_store_rerun"))
    parser.add_argument("--only", default="")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", choices=("story_plan", "division"), default="division")
    parser.add_argument("--emotion", action="store_true", help="重跑故事主线时开启感情库（默认关闭）")
    parser.add_argument("--claims", action="store_true", help="重跑故事主线和大纲时开启原子主张（默认关闭）")
    parser.add_argument("--backstory", action="store_true", help="从故事主线重跑时开启观众闪回（默认关闭）")
    parser.add_argument("--judge", action="store_true", help="开启主线、大纲、越界、分集和润色的评审（默认关闭）")
    args = parser.parse_args()

    src_root, dst_root, output_dir, plan_store = map(
        Path, (args.src_root, args.dst_root, args.output_dir, args.plan_store)
    )
    for d in (dst_root, output_dir, plan_store):
        d.mkdir(parents=True, exist_ok=True)
    names = [n.strip().removesuffix(".md") for n in args.only.split(",") if n.strip()]
    srcs = [src_root / n for n in names] if names else sorted(p for p in src_root.iterdir() if p.is_dir())
    srcs = [s for s in srcs if s.is_dir()]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                rerun, s, dst_root / s.name, output_dir, plan_store, args.start,
                use_emotion=args.emotion, use_claims=args.claims, use_backstory=args.backstory,
                use_judge=args.judge,
            ): s
            for s in srcs
        }
        for fut in as_completed(futures):
            try:
                print(f"[完成] {fut.result()}", flush=True)
            except Exception as exc:
                print(f"[失败] {futures[fut].name}: {exc!r}", flush=True)


if __name__ == "__main__":
    main()
