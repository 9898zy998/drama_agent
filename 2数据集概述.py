"""按每 10 集切分剧本正文，调用 LLM 生成简短 / 详细故事梗概。

任务1（short）：每 10 集 50-100 字梗概
任务2（detail）：每 10 集 300 字左右梗概
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "agent_new"))

from utils import code_lab  # noqa: E402

CHUNK_SIZE = 10
DEFAULT_MODEL = "gemini-3.7-flash"

SPLITS = {
    "测试集": {
        "input": "测试集正文",
        "short": "测试集10集简短故事梗概",
        "detail": "测试集10集详细故事梗概",
    },
    "训练集": {
        "input": "训练集正文",
        "short": "训练集简短故事梗概",
        "detail": "训练集详细故事梗概",
        "detail_extra": [
            "梗概的第一句话必须直接概括第{start}集的剧情（这一集里发生了什么事），"
            "不要用人物介绍、前情回顾或背景铺垫开头；",
            "如果正文中出现亲密、暧昧或软色情擦边的情节（如亲吻、拥抱、同床、肢体纠缠、调情挑逗、"
            "宽衣解带、浴室或床戏暗示等），也要如实写进梗概，写明是谁和谁、在什么情形下发生了什么，"
            "不要回避或省略；",
        ],
        "detail_first_ep": {
            "min": 320,
            "max": 600,
            "desc": "400字左右",
            "extra": [
                "第1集要用150字左右详细概括：按剧情顺序写清第1集发生的每一个事件"
                "（在什么场合、谁做了什么、起因和结果），并在叙述这些事件时交代出场人物的身份背景"
                "（职业、家世、处境、过往经历等）和人物之间的关系（亲属、夫妻/恋人、朋友、上下级、仇敌等）；"
                "第1集概括完后，再按时间顺序概括第2集及之后的剧情。",
            ],
        },
    },
}

TASKS = {
    "short": {"min": 50, "max": 140, "desc": "50-100字", "requirement": "每个事件都要简短地提到"},
    "detail": {"min": 250, "max": 500, "desc": "300字左右", "requirement": "每个事件都要提到"},
}

EP_HEADER = re.compile(r"^\s*#*\s*第\s*(\d+)\s*集\s*$", re.M)

PROMPT_TEMPLATE = """你是专业的短剧剧本编辑。下面是短剧《{name}》第{start}-{end}集的剧本正文。

请为这{count}集写一段{desc}的故事梗概，要求：
1. 按时间顺序概括这{count}集发生的主要事件，{requirement}，不要遗漏关键情节转折；
2. 使用剧中人物的真实姓名，客观叙述，不做评价；
3. 最后必须交代第{end}集结尾剧情中断在哪里（停在什么情节或悬念上）；
4. 字数严格控制在{desc}（按汉字计），只输出一段纯文本梗概，不要标题、不要分点、不要markdown。
{extra}{feedback}
【剧本正文】
{content}
"""


def parse_name(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    m = re.search(r"[《]?([^《》（(]+?)[》]?（\d+集）", stem)
    if m:
        name = m.group(1)
    else:
        name = re.sub(r"_(全\d+集剧本|正文|剧本正文)$", "", stem)
    name = re.sub(r"^[\d\-.]+", "", name)
    return name.strip("《》 ")


def split_episodes(text: str) -> dict[int, str]:
    """按集标题切分，同一集号的多段内容合并。"""
    episodes: dict[int, list[str]] = {}
    matches = list(EP_HEADER.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        episodes.setdefault(int(m.group(1)), [])
        if body:
            episodes[int(m.group(1))].append(body)
    return {ep: "\n".join(parts) for ep, parts in sorted(episodes.items())}


def build_chunks(episodes: dict[int, str]) -> list[tuple[int, int, str]]:
    if not episodes:
        return []
    last = max(episodes)
    chunks = []
    for start in range(1, last + 1, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE - 1, last)
        eps = [ep for ep in range(start, end + 1) if ep in episodes]
        if not eps:
            continue
        content = "\n\n".join(f"第{ep}集\n{episodes[ep]}" for ep in eps)
        chunks.append((start, end, content))
    return chunks


def count_chars(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff\d]", text))


def clean_output(text: str) -> str:
    text = re.sub(r"^#+.*$", "", text.strip(), flags=re.M)
    return re.sub(r"\s+", "", text).strip()


def summarize_chunk(
    name: str, start: int, end: int, content: str, task: str, model: str, override: dict | None = None
) -> str:
    cfg = {"extra": "", **TASKS[task], **(override or {})}
    feedback = ""
    summary = ""
    for _ in range(3):
        prompt = PROMPT_TEMPLATE.format(
            name=name,
            start=start,
            end=end,
            count=end - start + 1,
            desc=cfg["desc"],
            requirement=cfg["requirement"],
            extra=cfg["extra"],
            feedback=feedback,
            content=content,
        )
        _, text = code_lab(prompt, model=model, temperature=0.3)
        summary = clean_output(text)
        n = count_chars(summary)
        if cfg["min"] <= n <= cfg["max"]:
            return summary
        feedback = f"\n注意：你上一次输出了{n}字，不符合{cfg['desc']}的要求，请重新控制字数。\n"
    return summary


def process_split(split: str, tasks: list[str], model: str, workers: int, overwrite: bool) -> None:
    cfg = SPLITS[split]
    input_dir = os.path.join(ROOT, cfg["input"])
    files = sorted(f for f in os.listdir(input_dir) if f.endswith((".md", ".txt")))

    jobs = []
    for fn in files:
        name = parse_name(fn)
        with open(os.path.join(input_dir, fn), encoding="utf-8", errors="ignore") as f:
            chunks = build_chunks(split_episodes(f.read()))
        for task in tasks:
            for start, end, content in chunks:
                out_path = os.path.join(ROOT, cfg[task], f"{name}_第{start}-{end}集.md")
                if os.path.exists(out_path) and not overwrite:
                    print(f"[跳过] {out_path} 已存在")
                    continue
                extras = list(cfg.get(f"{task}_extra", []))
                override = {}
                if start == 1 and f"{task}_first_ep" in cfg:
                    first = cfg[f"{task}_first_ep"]
                    override = {k: v for k, v in first.items() if k != "extra"}
                    extras += first.get("extra", [])
                override["extra"] = "".join(
                    f"{i}. {rule.format(start=start)}\n" for i, rule in enumerate(extras, 5)
                )
                jobs.append((name, task, start, end, content, out_path, override))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(summarize_chunk, name, start, end, content, task, model, override): (
                name, task, start, end, out_path
            )
            for name, task, start, end, content, out_path, override in jobs
        }
        for fut in as_completed(futures):
            name, task, start, end, out_path = futures[fut]
            try:
                summary = fut.result()
            except Exception as exc:
                print(f"[失败] {split}/{task} {name} 第{start}-{end}集：{exc}")
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"# {name} 第{start}-{end}集\n\n{summary}\n")
            print(f"[写入] {out_path}（{count_chars(summary)}字）")


def main() -> None:
    parser = argparse.ArgumentParser(description="每 10 集生成故事梗概")
    parser.add_argument("--task", choices=["short", "detail", "all"], default="all")
    parser.add_argument("--split", choices=["测试集", "训练集", "all"], default="all")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    tasks = list(TASKS) if args.task == "all" else [args.task]
    splits = list(SPLITS) if args.split == "all" else [args.split]
    for split in splits:
        process_split(split, tasks, args.model, args.workers, args.overwrite)


if __name__ == "__main__":
    main()
