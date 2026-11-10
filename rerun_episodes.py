"""只重跑批量结果的最后一步（episode 标注），前面各步沿用 batch_workspace 里的产物。"""

from __future__ import annotations

import argparse
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from batch_run import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_WORKSPACE_ROOT, EPISODES_FILENAME
from modules.m01_plan import DEFAULT_EPISODE_MODEL
from modules.m04_story_plan import parse_episode_range
from modules.m08_episode import run_episodes


def rerun_one(input_path: Path, workspace_root: Path, output_dir: Path) -> str:
    workspace = workspace_root / input_path.stem
    if not (workspace / "division_E1-E10.md").is_file():
        raise FileNotFoundError(f"没有 division：{workspace}")
    start, end = parse_episode_range(input_path.read_text(encoding="utf-8"))
    run_episodes(
        workspace,
        model=DEFAULT_EPISODE_MODEL,
        episode_count=end - start + 1,
        episode_start=start,
    )
    shutil.copyfile(workspace / EPISODES_FILENAME, output_dir / input_path.name)
    return input_path.name


def main() -> None:
    parser = argparse.ArgumentParser(description="只重跑 episode 标注")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    inputs = sorted(DEFAULT_INPUT_DIR.glob("*.md"))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(rerun_one, p, DEFAULT_WORKSPACE_ROOT, DEFAULT_OUTPUT_DIR): p for p in inputs
        }
        for future in as_completed(futures):
            try:
                print(f"OK {future.result()}", flush=True)
            except Exception as exc:
                print(f"FAIL {futures[future].name}: {exc}", flush=True)


if __name__ == "__main__":
    main()
