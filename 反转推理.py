#!/usr/bin/env python3
"""用训练数据检验 LoRA DPO 和全参 DPO 能否完成“补写中间剧情概述”。

同一条输入只测一次。完成需同时满足：
正文非空且是连贯概述；长度落在对应正例的 0.4 到 2.5 倍；
结束边界去掉虚词后的二字片段，至少有 40% 出现在生成里。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "反转dpo" / "dpo_73_synopsis_v2_gemini.json"
RESULT_PATH = BASE_DIR / "反转dpo" / "推理结果.json"
BASE_MODEL = "/data/flux/model/Qwen3_5-9B"
LORA_DIR = BASE_DIR / "反转dpo" / "saves" / "qwen3_5" / "lora" / "dpo"
FULL_DIR = BASE_DIR / "反转dpo" / "saves" / "qwen3_5" / "full" / "dpo"
MODELS = ("lora", "full")
FUNCTION_CHARS = set("的了是在和与及把被就也都而或这那其又将要让给对从向把")
BOUNDARY_RE = re.compile(r"【结束边界】(.*)\s*$", re.S)


def load_samples() -> list[dict]:
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    samples = []
    seen = set()
    for record in records:
        prompt = record["conversations"][0]["value"].strip()
        if prompt in seen:
            continue
        seen.add(prompt)
        match = BOUNDARY_RE.search(prompt)
        if not match:
            raise ValueError("提示里没有结束边界")
        samples.append({
            "prompt": prompt,
            "chosen": record["chosen"]["value"].strip(),
            "boundary": match.group(1).strip(),
        })
    return samples


def content_grams(text: str) -> set[str]:
    chars = [char for char in text if "\u4e00" <= char <= "\u9fff" and char not in FUNCTION_CHARS]
    compact = "".join(chars)
    return {compact[index:index + 2] for index in range(len(compact) - 1)}


def assess(prediction: str, chosen: str, boundary: str) -> dict:
    text = prediction.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    chosen_len = len(chosen)
    pred_len = len(text)
    boundary_grams = content_grams(boundary)
    covered = len(boundary_grams & content_grams(text)) / len(boundary_grams) if boundary_grams else 0.0
    length_ok = chosen_len > 0 and 0.4 * chosen_len <= pred_len <= 2.5 * chosen_len
    prose_ok = pred_len >= 40 and "。" in text
    boundary_ok = covered >= 0.4
    return {
        "text": text,
        "length": pred_len,
        "length_ok": length_ok,
        "prose_ok": prose_ok,
        "boundary_cover": round(covered, 4),
        "boundary_ok": boundary_ok,
        "completed": bool(length_ok and prose_ok and boundary_ok),
    }


def build_chat(kind: str, lora_dir: Path, full_dir: Path, base_model: str, template_name: str):
    from llamafactory.chat import ChatModel

    if kind == "lora":
        model_path, finetuning_type = base_model, "lora"
    elif kind == "full":
        model_path, finetuning_type = str(full_dir), "full"
    elif kind == "base":
        model_path, finetuning_type = base_model, "full"
    else:
        raise ValueError(f"未知模型：{kind}")
    args = {
        "model_name_or_path": model_path,
        "template": template_name,
        "infer_backend": "huggingface",
        "trust_remote_code": True,
        "finetuning_type": finetuning_type,
        "enable_thinking": False,
    }
    if kind == "lora":
        args["adapter_name_or_path"] = str(lora_dir)
    return ChatModel(args)


def generate(chat, prompt: str) -> str:
    responses = chat.chat(
        [{"role": "user", "content": prompt}],
        max_new_tokens=2048,
        temperature=0.1,
        top_p=0.9,
        do_sample=True,
    )
    return responses[0].response_text


def summarize(rows: list[dict], kind: str) -> dict:
    total = len(rows)
    completed = sum(1 for row in rows if row[kind]["completed"])
    return {
        "count": total,
        "completed": completed,
        "rate": round(completed / total, 4) if total else 0.0,
        "prose_ok": sum(1 for row in rows if row[kind]["prose_ok"]),
        "length_ok": sum(1 for row in rows if row[kind]["length_ok"]),
        "boundary_ok": sum(1 for row in rows if row[kind]["boundary_ok"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="检验两个 DPO 模型能否补写剧情概述")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", default="lora,full")
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    parser.add_argument("--lora-dir", type=Path, default=LORA_DIR)
    parser.add_argument("--full-dir", type=Path, default=FULL_DIR)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--template", default="qwen3_5")
    args = parser.parse_args()
    kinds = [item.strip() for item in args.models.split(",") if item.strip()]
    samples = load_samples()
    if args.limit is not None:
        samples = samples[:args.limit]
    print(f"待推理输入 {len(samples)} 条，模型 {kinds}", flush=True)

    rows = [
        {"index": index, "boundary": sample["boundary"], "chosen": sample["chosen"]}
        for index, sample in enumerate(samples)
    ]
    for kind in kinds:
        print(
            f"加载 {kind} base={args.base_model} template={args.template} "
            f"lora={args.lora_dir} full={args.full_dir}",
            flush=True,
        )
        chat = build_chat(kind, args.lora_dir, args.full_dir, args.base_model, args.template)
        for index, sample in enumerate(samples):
            raw = generate(chat, sample["prompt"])
            rows[index][kind] = assess(raw, sample["chosen"], sample["boundary"])
            mark = "完成" if rows[index][kind]["completed"] else "未完成"
            print(
                f"[{kind}] {index + 1}/{len(samples)} {mark} "
                f"{rows[index][kind]['length']}字 边界覆盖{rows[index][kind]['boundary_cover']}",
                flush=True,
            )
            done = [row for row in rows if kind in row]
            args.output.write_text(
                json.dumps(
                    {"summary": {kind: summarize(done, kind)}, "items": rows},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        del chat
        import torch
        torch.cuda.empty_cache()

    result = {"summary": {kind: summarize(rows, kind) for kind in kinds}, "items": rows}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"已写入 {args.output}", flush=True)


if __name__ == "__main__":
    main()
