#!/usr/bin/env python3
"""同一批 20 条输入上，用贪心解码比较四个 27B 检查点。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DATA_DIR = Path("/data/flux/zhangruizhi/Agent数据集")
OUT_DIR = DATA_DIR / "反转dpo"
REQUEST = {
    "template": "qwen3_8",
    "enable_thinking": False,
    "infer_backend": "huggingface",
    "max_new_tokens": 2048,
    "do_sample": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--name", required=True)
    parser.add_argument("--kind", choices=["base", "full"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(DATA_DIR))
    from 反转推理 import assess, build_chat, load_samples

    samples = load_samples()[: args.limit]
    print(f"待推理 {len(samples)} 条 name={args.name} gpu={args.gpu} model={args.model}", flush=True)
    chat = build_chat(args.kind, OUT_DIR, Path(args.model), args.model, REQUEST["template"])
    items = []
    for index, sample in enumerate(samples):
        response = chat.chat(
            [{"role": "user", "content": sample["prompt"]}],
            max_new_tokens=REQUEST["max_new_tokens"],
            do_sample=REQUEST["do_sample"],
        )[0]
        judged = assess(response.response_text, sample["chosen"], sample["boundary"])
        judged["finish_reason"] = response.finish_reason
        items.append(
            {
                "index": index,
                "boundary": sample["boundary"],
                "chosen": sample["chosen"],
                "prompt": sample["prompt"],
                "output": judged,
            }
        )
        mark = "完成" if judged["completed"] else "未完成"
        print(
            f"[{args.name}] {index + 1}/{len(samples)} {mark} {judged['length']}字 "
            f"边界覆盖{judged['boundary_cover']}",
            flush=True,
        )
        payload = {
            "name": args.name,
            "model": args.model,
            "request": REQUEST,
            "items": items,
        }
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写入 {args.output}", flush=True)


if __name__ == "__main__":
    main()
