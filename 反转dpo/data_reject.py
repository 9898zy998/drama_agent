#!/usr/bin/env python3
"""计算同一条输入下 chosen 与 rejected 的事件向量相似度。

把剧情概述按句切成事件，用本地 Qwen3-Embedding-0.6B 取每句末 token 向量。
同一侧的事件向量取平均，得到这条概述的事件向量，再与另一侧做余弦相似度。
另外计算事件对齐分：每个事件在对方事件里的最高相似度，两侧平均。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dpo_73_synopsis_v2_gemini.json"
RESULT_PATH = BASE_DIR / "event_similarity.json"
VECTOR_PATH = BASE_DIR / "event_vectors.npz"
MODEL_PATH = Path("/data/flux/model/Qwen3-Embedding-0.6B")
SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")


def split_events(text: str) -> list[str]:
    text = text.strip()
    events = [part.strip() for part in SENTENCE_RE.findall(text) if part.strip()]
    return events or [text]


def encode_events(texts: list[str], tokenizer, model, device: torch.device, batch_size: int) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded, output_hidden_states=True).hidden_states[-1]
        last_index = encoded["attention_mask"].sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=device), last_index]
        pooled = F.normalize(pooled.float(), p=2, dim=1)
        vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


def alignment_score(left: np.ndarray, right: np.ndarray) -> float:
    scores = left @ right.T
    forward = float(scores.max(axis=1).mean())
    backward = float(scores.max(axis=0).mean())
    return (forward + backward) / 2


def summarize(items: list[dict]) -> dict:
    scores = [item["similarity"] for item in items]
    by_generator = {}
    for name in sorted({item["generator"] for item in items}):
        group = [item["similarity"] for item in items if item["generator"] == name]
        by_generator[name] = {
            "count": len(group),
            "mean": round(sum(group) / len(group), 4),
            "min": round(min(group), 4),
            "max": round(max(group), 4),
        }
    return {
        "count": len(scores),
        "mean": round(sum(scores) / len(scores), 4),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
        "by_generator": by_generator,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="计算 chosen 与 rejected 的事件向量相似度")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size 必须大于 0")

    records = json.loads(args.data.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("数据集不是非空列表")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right", trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.eval().to(device)

    jobs = []
    flat_events = []
    for index, record in enumerate(records):
        chosen_events = split_events(record["chosen"]["value"])
        rejected_events = split_events(record["rejected"]["value"])
        jobs.append({
            "index": index,
            "generator": record["rejected"].get("generator", ""),
            "chosen_events": chosen_events,
            "rejected_events": rejected_events,
            "chosen_offset": len(flat_events),
        })
        flat_events.extend(chosen_events)
        jobs[-1]["rejected_offset"] = len(flat_events)
        flat_events.extend(rejected_events)

    vectors = encode_events(flat_events, tokenizer, model, device, args.batch_size)
    items = []
    stored = {}
    for job in jobs:
        chosen_count = len(job["chosen_events"])
        rejected_count = len(job["rejected_events"])
        chosen_vectors = vectors[job["chosen_offset"]:job["chosen_offset"] + chosen_count]
        rejected_vectors = vectors[job["rejected_offset"]:job["rejected_offset"] + rejected_count]
        chosen_pool = chosen_vectors.mean(axis=0)
        rejected_pool = rejected_vectors.mean(axis=0)
        chosen_pool = chosen_pool / np.linalg.norm(chosen_pool)
        rejected_pool = rejected_pool / np.linalg.norm(rejected_pool)
        similarity = cosine(chosen_pool, rejected_pool)
        matched = alignment_score(chosen_vectors, rejected_vectors)
        items.append({
            "index": job["index"],
            "generator": job["generator"],
            "chosen_events": job["chosen_events"],
            "rejected_events": job["rejected_events"],
            "similarity": round(similarity, 4),
            "event_alignment": round(matched, 4),
        })
        prefix = f"{job['index']:03d}_{job['generator'] or 'rejected'}"
        stored[f"{prefix}_chosen"] = chosen_vectors.astype(np.float32)
        stored[f"{prefix}_rejected"] = rejected_vectors.astype(np.float32)
        stored[f"{prefix}_chosen_pool"] = chosen_pool.astype(np.float32)
        stored[f"{prefix}_rejected_pool"] = rejected_pool.astype(np.float32)

    summary = summarize(items)
    result = {
        "model": str(args.model),
        "method": "按句切分事件，句向量取平均后计算余弦相似度；event_alignment 是两侧事件的最佳匹配平均分",
        "summary": summary,
        "items": items,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(VECTOR_PATH, **stored)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"已写入 {RESULT_PATH.name} 和 {VECTOR_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
