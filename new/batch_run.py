"""批量跑测试集：每个梗概一个独立 workspace，跑完把 episodes 复制成与输入同名的文件。"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT_DIR.parent / "Agent数据集" / "测试集10集简短故事梗概"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "batch_output"
DEFAULT_WORKSPACE_ROOT = ROOT_DIR / "batch_workspace"
EPISODES_FILENAME = "episodes_E1-E10.md"
FLUENT_FILENAME = "episodes_fluent_E1-E10.md"


def run_one(input_path: Path, workspace_root: Path, output_dir: Path, extra_args: list[str]) -> dict:
    workspace = workspace_root / input_path.stem
    workspace.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / input_path.name
    started = time.time()
    with (workspace / "run.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                "agent.py",
                "--input-file",
                str(input_path),
                "--workspace",
                str(workspace),
                *extra_args,
            ],
            cwd=ROOT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    episodes = workspace / FLUENT_FILENAME
    if not episodes.is_file():
        episodes = workspace / EPISODES_FILENAME
    ok = proc.returncode == 0 and episodes.is_file()
    if ok:
        shutil.copyfile(episodes, out_path)
    return {
        "file": input_path.name,
        "ok": ok,
        "returncode": proc.returncode,
        "minutes": round((time.time() - started) / 60, 1),
        "log": str(workspace / "run.log"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="批量跑测试集梗概")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir")
    parser.add_argument("--workspace-root")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="已有产出也重跑")
    parser.add_argument("--only", default="", help="只跑这些梗概文件名（不带 .md 也可），逗号分隔")
    args, extra_args = parser.parse_known_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir or str(DEFAULT_OUTPUT_DIR))
    workspace_root = Path(args.workspace_root or str(DEFAULT_WORKSPACE_ROOT))
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace_root.mkdir(parents=True, exist_ok=True)

    inputs = sorted(input_dir.glob("*.md"))
    if args.only:
        wanted = {name.strip().removesuffix(".md") for name in args.only.split(",") if name.strip()}
        inputs = [p for p in inputs if p.stem in wanted]
        missing = wanted - {p.stem for p in inputs}
        if missing:
            raise FileNotFoundError(f"输入目录里没有：{sorted(missing)}")
    todo = [p for p in inputs if args.force or not (output_dir / p.name).is_file()]
    print(f"共 {len(inputs)} 个，待跑 {len(todo)} 个，并发 {args.workers}，透传参数 {extra_args}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one, p, workspace_root, output_dir, extra_args): p for p in todo}
        for done_count, future in enumerate(as_completed(futures), start=1):
            try:
                result = future.result()
            except Exception as exc:
                result = {"file": futures[future].name, "ok": False, "error": repr(exc)}
            results.append(result)
            status = "OK" if result["ok"] else "FAIL"
            print(f"[{done_count}/{len(todo)}] {status} {result['file']} {result.get('minutes', '')}min", flush=True)

    (output_dir / "batch_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failed = [r["file"] for r in results if not r["ok"]]
    print(f"完成 {len(results) - len(failed)}/{len(results)}；失败：{failed or '无'}", flush=True)


if __name__ == "__main__":
    main()
