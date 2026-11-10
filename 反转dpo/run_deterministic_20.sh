#!/bin/bash
set -u
PY="/root/miniconda3/envs/py311/bin/python"
SCRIPT="/data/flux/zhangruizhi/Agent数据集/反转dpo/infer_deterministic_20.py"
DIR="/data/flux/zhangruizhi/Agent数据集/反转dpo"

run_one() {
  local gpu="$1" name="$2" kind="$3" model="$4"
  PYTHONUNBUFFERED=1 "$PY" "$SCRIPT" \
    --gpu "$gpu" \
    --name "$name" \
    --kind "$kind" \
    --model "$model" \
    --output "$DIR/对比20_确定性_${name}.json" \
    > "$DIR/对比20_确定性_${name}.log" 2>&1 &
  echo "$!:$name:$gpu"
}

wait_done() {
  local name="$1"
  local log="$DIR/对比20_确定性_${name}.log"
  while true; do
    if grep -q "已写入" "$log" 2>/dev/null; then
      return 0
    fi
    if grep -Eq "Traceback|CUDA out of memory|OutOfMemory" "$log" 2>/dev/null; then
      echo "失败 ${name}" >&2
      return 1
    fi
    if ! pgrep -f -- "--name ${name} " >/dev/null; then
      sleep 2
      if grep -q "已写入" "$log" 2>/dev/null; then
        return 0
      fi
      echo "进程退出但未写完 ${name}" >&2
      return 1
    fi
    sleep 20
  done
}

echo "启动 base / sft_v4 / dpo_ckpt100"
run_one 1 base base "/data/flux/model/Qwen/Qwen3.8-27B-FP8"
run_one 2 sft_v4 full "/data/flux/zhangruizhi/Agent数据集/反转dpo/saves/qwen3_8_27b/full/sft_v4"
run_one 3 dpo_ckpt100 full "/data/flux/zhangruizhi/Agent数据集/反转dpo/saves/qwen3_8_27b/full/dpo_v4/checkpoint-100"

wait_done sft_v4 || exit 1
sleep 20
echo "sft_v4 结束，在 2 号卡启动 dpo_v4"
run_one 2 dpo_v4 full "/data/flux/zhangruizhi/Agent数据集/反转dpo/saves/qwen3_8_27b/full/dpo_v4"

wait_done base || exit 1
wait_done dpo_ckpt100 || exit 1
wait_done dpo_v4 || exit 1

"$PY" - << 'PY'
import json
from pathlib import Path
directory = Path("/data/flux/zhangruizhi/Agent数据集/反转dpo")
names = ["base", "sft_v4", "dpo_ckpt100", "dpo_v4"]
loaded = {name: json.loads((directory / f"对比20_确定性_{name}.json").read_text()) for name in names}
count = len(loaded["base"]["items"])
items = []
for index in range(count):
    row = {
        "index": index,
        "boundary": loaded["base"]["items"][index]["boundary"],
        "chosen": loaded["base"]["items"][index]["chosen"],
        "prompt": loaded["base"]["items"][index]["prompt"],
    }
    for name in names:
        row[name] = loaded[name]["items"][index]["output"]
    items.append(row)
summary = {}
for name in names:
    rows = [item[name] for item in items]
    total = len(rows)
    completed = sum(1 for row in rows if row["completed"])
    summary[name] = {
        "count": total,
        "completed": completed,
        "rate": round(completed / total, 4) if total else 0.0,
        "prose_ok": sum(1 for row in rows if row["prose_ok"]),
        "length_ok": sum(1 for row in rows if row["length_ok"]),
        "boundary_ok": sum(1 for row in rows if row["boundary_ok"]),
        "model": loaded[name]["model"],
    }
out = {
    "request": loaded["base"]["request"],
    "summary": summary,
    "items": items,
}
target = directory / "对比20_确定性.json"
target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"已合并 {target}")
PY
