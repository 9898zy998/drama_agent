"""在已有批量 workspace 的 outline 上补背景与动机（模块 6b），再重跑 division → episodes → polish。

源 workspace 不动，复制到新目录里跑；每篇一个子进程，日志写在各自 workspace 的 backstory_run.log。
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from batch_run import DEFAULT_INPUT_DIR

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_ROOT = ROOT_DIR / "batch_workspace_norev_v3"
DEFAULT_WORKSPACE_ROOT = ROOT_DIR / "batch_workspace_norev_v3_backstory"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "batch_output_norev_v3_backstory"
DOWNSTREAM_OUTPUTS = (
    "division_E1-E10.md",
    "division_judge.json",
    "episodes_E1-E10.md",
    "episodes_judge.json",
    "episodes_fluent_E1-E10.md",
    "episodes_fluent_judge.json",
)


def run_single(workspace: Path, input_path: Path, skip_backstory: bool = False, use_judge: bool = False) -> None:
    from modules.m01_plan import DEFAULT_DIVISION_MODEL, DEFAULT_EPISODE_MODEL, DEFAULT_OUTLINE_MODEL
    from modules.m04_story_plan import parse_episode_range
    from modules.m06b_backstory import run_backstory
    from modules.m07_division import run_division
    from modules.m08_episode import run_episodes
    from modules.m09_episode_polish import run_episode_polish
    from prompt_loader import configure_backstory

    configure_backstory(not skip_backstory)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    worldview = input_path.read_text(encoding="utf-8")
    start, end = parse_episode_range(worldview)
    count = end - start + 1
    if not skip_backstory:
        from modules.m06c_boundary import run_boundary

        print(f"[6c] {run_boundary(workspace, model=DEFAULT_OUTLINE_MODEL, use_judge=use_judge)}", flush=True)
        print(f"[6b] {run_backstory(workspace, worldview=worldview, model=DEFAULT_OUTLINE_MODEL, episode_count=count)}", flush=True)
    print(f"[7] {run_division(workspace, worldview=worldview, model=DEFAULT_DIVISION_MODEL, episode_count=count, use_judge=use_judge)}", flush=True)
    print(
        f"[8] {run_episodes(workspace, worldview=worldview, model=DEFAULT_EPISODE_MODEL, episode_count=count, episode_start=start)}",
        flush=True,
    )
    print(
        f"[9] {run_episode_polish(workspace, model=DEFAULT_EPISODE_MODEL, episode_count=count, episode_start=start, use_judge=use_judge)}",
        flush=True,
    )


def prepare(source: Path, workspace: Path, force: bool) -> None:
    if workspace.exists() and not force:
        return
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(source, workspace)
    for name in DOWNSTREAM_OUTPUTS:
        (workspace / name).unlink(missing_ok=True)


def run_one(
    source: Path, input_path: Path, workspace_root: Path, output_dir: Path, force: bool, skip_backstory: bool,
    use_judge: bool = False,
) -> dict:
    workspace = workspace_root / source.name
    prepare(source, workspace, force)
    started = time.time()
    cmd = [sys.executable, "-u", __file__, "--single", str(workspace), "--input-file", str(input_path)]
    if skip_backstory:
        cmd.append("--skip-backstory")
    if use_judge:
        cmd.append("--judge")
    with (workspace / "backstory_run.log").open("a" if skip_backstory else "w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            cwd=ROOT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    fluent = workspace / "episodes_fluent_E1-E10.md"
    ok = proc.returncode == 0 and fluent.is_file()
    if ok:
        shutil.copyfile(fluent, output_dir / f"{source.name}.md")
    meta = {}
    if (workspace / "backstory_judge.json").is_file():
        meta = json.loads((workspace / "backstory_judge.json").read_text(encoding="utf-8"))
    return {
        "name": source.name,
        "ok": ok,
        "returncode": proc.returncode,
        "minutes": round((time.time() - started) / 60, 1),
        "inserted": len(meta.get("inserted") or []),
        "added_chars": meta.get("added_chars"),
        "log": str(workspace / "backstory_run.log"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="批量：补背景与动机后重跑 division → episodes → polish")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--workspace-root", default=str(DEFAULT_WORKSPACE_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="新目录已存在也从源目录重新复制")
    parser.add_argument(
        "--skip-backstory",
        action="store_true",
        help="沿用新目录里已补好的 outline，只重跑 division → episodes → polish",
    )
    parser.add_argument("--judge", action="store_true", help="开启越界、分集和润色的评审（默认关闭）")
    parser.add_argument("--single", default="", help=argparse.SUPPRESS)
    parser.add_argument("--input-file", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single:
        run_single(
            Path(args.single),
            Path(args.input_file),
            skip_backstory=args.skip_backstory,
            use_judge=args.judge,
        )
        return

    source_root = Path(args.source_root)
    workspace_root = Path(args.workspace_root)
    output_dir = Path(args.output_dir)
    input_dir = Path(args.input_dir)
    workspace_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for source in sorted(p for p in source_root.iterdir() if (p / "outline_E1-E10.md").is_file()):
        input_path = input_dir / f"{source.name}.md"
        if not input_path.is_file():
            print(f"跳过 {source.name}：找不到输入 {input_path}", flush=True)
            continue
        todo.append((source, input_path))
    print(f"共 {len(todo)} 篇，并发 {args.workers}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                run_one, source, input_path, workspace_root, output_dir, args.force, args.skip_backstory,
                args.judge,
            ): source
            for source, input_path in todo
        }
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                result = future.result()
            except Exception as exc:
                result = {"name": futures[future].name, "ok": False, "error": repr(exc)}
            results.append(result)
            status = "OK" if result["ok"] else "FAIL"
            print(
                f"[{done}/{len(todo)}] {status} {result['name']} {result.get('minutes', '')}min "
                f"补充 {result.get('inserted', '?')} 条 +{result.get('added_chars', '?')} 字",
                flush=True,
            )

    (output_dir / "batch_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failed = [r["name"] for r in results if not r["ok"]]
    print(f"完成 {len(results) - len(failed)}/{len(results)}；失败：{failed or '无'}", flush=True)


if __name__ == "__main__":
    main()
