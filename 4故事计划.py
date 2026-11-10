"""按每 10 集切分训练集剧本正文，调用 LLM 反推每 10 集的故事计划（story_plan）。"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))

_spec = importlib.util.spec_from_file_location("summary_mod", os.path.join(ROOT, "2数据集概述.py"))
_summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_summary)
parse_name = _summary.parse_name
split_episodes = _summary.split_episodes
build_chunks = _summary.build_chunks
code_lab = _summary.code_lab

DEFAULT_MODEL = "deepseek-v4-flash"
INPUT_DIR = os.path.join(ROOT, "训练集正文")
CHARACTER_DIR = os.path.join(ROOT, "训练集人物设定")
OUTPUT_DIR = os.path.join(ROOT, "训练集故事计划")

EPISODE_FIELDS = ["起因", "行动", "回应", "结果"]

PROMPT_TEMPLATE = """你是专业的短剧剧本编辑。下面是短剧《{name}》第{start}-{end}集的剧本正文。

请根据这{count}集的正文，反推出这{count}集的故事计划（story_plan），要求：
1. 进入状态：写第{start}集开场时（本段剧情发生之前）的状态，逐项写清：
   - 外部环境：时代/行业/场景背景，以及主要人物此刻身处的外部处境与压力；
   - 人物目标：男女主及关键配角在本段开始时各自想要达成的事；
   - 人物关系：主要人物之间的身份关系（夫妻、上下级、仇敌、旧识等），以及男女主开场时是否相识、关系因何成立；
   - 情感阶段：男女主（及其他存在感情线的角色）在第{start}集开场时彼此的感情阶段，两个方向分开写，格式如"甲对乙：阶段名；乙对甲：阶段名"，并用一句话说明依据。阶段名只能从"无感、排斥、敌对、注意、在意、动心、确认、深情、疏离"中选择，尚未产生感情时写"无感"；
2. 主线：用一段话按时间顺序讲这{count}集发生的主要事件，即外部冲突如何推进、男女主关系如何发展。只讲事件，不要写"本段承担……作用""本段围绕……展开""为后续……奠定基础"之类的概括和评价；
3. 连续因果链：第{start}集到第{end}集每集单独一个标题，格式固定为"### 第N集"，其下逐项写清：
   - 起因：直接写第N集开篇发生了什么事、引出本集事件，不要写"承接上一集""接续……""延续……""第X集结果——""进入状态描述的时点"之类的衔接语；
   - 行动：谁为了什么做了什么具体的事；
   - 回应：对方或其他人如何接招，局面因此如何改变；
   - 结果：本集结束时局面落到哪里，留下什么影响，为下一集提供什么起因；
   - 行动或回应中如果包含反转（人物或观众原本的判断被新事实推翻），直接写进"行动"或"回应"里，写清翻转前以为是什么、翻转后实际是什么；
   - 结果中如果包含钩子（本集结尾悬而未决、逼着观众看下一集的切断点），直接写进"结果"里，写清停在哪个动作、发现或台词上；
   - 不要单开"反转""钩子"字段，也不要用"反转：""钩子："这样的小标签；
   - 每集写具体发生的事，不写小说式修辞、环境描写和心理独白；
4. 边界事件：明确本段在第{end}集结束时停在哪个具体动作、发现或台词上，不越过这一点；
5. 禁止提前描写内容：列出截至第{end}集仍未发生、未揭晓或未确认的内容（如尚未揭开的秘密与身份、尚未确认的感情、尚未解决的冲突与真相），这些内容不能在本段提前写出；
6. 人物与状态变化：总结这{count}集中男女主及关键配角在处境、目标、认知和感情上的变化，写明第{end}集结束时的感情阶段（阶段名同上），只总结已被正文事件支持的变化，不凭空宣布信任或动心；
7. 所有内容必须以正文为依据，使用剧中人物的真实姓名，不要编造正文中没有的情节；
8. 按下面的 markdown 格式输出，不要输出任何其他说明文字：

## 进入状态
- **外部环境**：
- **人物目标**：
- **人物关系**：
- **情感阶段**：

## 主线

## 连续因果链
{episode_template}

## 边界事件

## 禁止提前描写内容

## 人物与状态变化
{reference}
【剧本正文】
{content}
"""

REFERENCE_TEMPLATE = """
【人物情感参考】
以下是已有的人物情感分析，仅作为判断情感阶段的参考，与正文冲突时以正文为准：
{parts}
"""


def clean_output(text: str) -> str:
    text = re.sub(r"^```(?:markdown|md)?\s*$", "", text.strip(), flags=re.M | re.I)
    return text.strip()


def chunk_episodes(content: str) -> list[int]:
    return [int(n) for n in re.findall(r"^第(\d+)集$", content, flags=re.M)]


def episode_template(episodes: list[int]) -> str:
    fields = "\n".join(f"- **{f}**：" for f in EPISODE_FIELDS)
    return "\n\n".join(f"### 第{ep}集\n{fields}" for ep in episodes)


def load_emotions(name: str, start: int, end: int) -> str:
    """读取人物设定文件中"## 人物情感"部分。"""
    path = os.path.join(CHARACTER_DIR, f"{name}_第{start}-{end}集.md")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    m = re.search(r"^##\s*人物情感\s*$", text, flags=re.M)
    return text[m.end():].strip() if m else ""


def build_reference(name: str, start: int, end: int, prev: tuple[int, int] | None) -> str:
    parts = []
    if prev:
        emotions = load_emotions(name, *prev)
        if emotions:
            parts.append(f"第{prev[0]}-{prev[1]}集结束时的人物情感（用于判断进入状态）：\n{emotions}")
    emotions = load_emotions(name, start, end)
    if emotions:
        parts.append(f"第{start}-{end}集的人物情感（用于判断人物与状态变化）：\n{emotions}")
    return REFERENCE_TEMPLATE.format(parts="\n\n".join(parts)) if parts else ""


def extract_story_plan(
    name: str, start: int, end: int, content: str, reference: str, model: str
) -> str:
    episodes = chunk_episodes(content) or list(range(start, end + 1))
    prompt = PROMPT_TEMPLATE.format(
        name=name,
        start=start,
        end=end,
        count=end - start + 1,
        episode_template=episode_template(episodes),
        reference=reference,
        content=content,
    )
    _, text = code_lab(prompt, model=model, temperature=0.3)
    return clean_output(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="每 10 集反推训练集故事计划")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith((".md", ".txt")))
    jobs = []
    for fn in files:
        name = parse_name(fn)
        with open(os.path.join(INPUT_DIR, fn), encoding="utf-8", errors="ignore") as f:
            chunks = build_chunks(split_episodes(f.read()))
        prev = None
        for start, end, content in chunks:
            out_path = os.path.join(OUTPUT_DIR, f"{name}_第{start}-{end}集.md")
            reference = build_reference(name, start, end, prev)
            prev = (start, end)
            if os.path.exists(out_path) and not args.overwrite:
                print(f"[跳过] {out_path} 已存在")
                continue
            jobs.append((name, start, end, content, reference, out_path))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(extract_story_plan, name, start, end, content, reference, args.model): (
                name, start, end, content, out_path
            )
            for name, start, end, content, reference, out_path in jobs
        }
        for fut in as_completed(futures):
            name, start, end, content, out_path = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                print(f"[失败] {name} 第{start}-{end}集：{exc}")
                continue
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"# {name} 第{start}-{end}集 故事计划\n\n{result}\n")
            print(f"[写入] {out_path}")


if __name__ == "__main__":
    main()

#python "/data/flux/zhangruizhi/Agent数据集/4故事计划.py"