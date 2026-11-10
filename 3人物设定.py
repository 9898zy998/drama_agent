"""按每 10 集切分训练集剧本正文，调用 LLM 提取主要角色与关键配角的人物设定。"""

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

DEFAULT_MODEL = "gemini-3.7-flash"
INPUT_DIR = os.path.join(ROOT, "训练集正文")
OUTPUT_DIR = os.path.join(ROOT, "训练集人物设定")

FIELDS = [
    "性别",
    "定位",
    "性格",
    "身份与处境",
    "外部目标",
    "内在需要",
    "错误认知",
    "能力与限制",
    "资源与欠缺",
    "行为底线",
    "说话方式",
    "秘密或信息差",
    "体现性格的事件",
]

FIELD_TEMPLATE = "\n".join(f"- **{f}**：" for f in FIELDS)

PROMPT_TEMPLATE = """你是专业的短剧剧本编辑。下面是短剧《{name}》第{start}-{end}集的剧本正文。

请根据这{count}集的正文，整理出其中的主要角色与关键配角的人物设定，以及角色之间的情感状态，要求：
1. 只收录在这{count}集中推动剧情的主要角色与关键配角，路人、一次性龙套不要写；
2. 每个角色必须逐项写清以下字段，不得遗漏任何字段：
   - 性别：男/女；
   - 定位：角色在剧中的功能定位，如男主、女主、男二、女二、反派、男主助理、女主闺蜜、女主父亲等；
   - 性格：核心性格特质，以及表面性格与真实性格的反差（如有）；
   - 身份与处境：职业、家世、社会关系，以及在这{count}集中所处的处境与困境；
   - 外部目标：角色在剧情中明确想要达成的事；
   - 内在需要：角色内心真正缺失、真正需要的东西（往往与外部目标不同）；
   - 错误认知：角色对自己、他人或世界的误解与执念；
   - 能力与限制：擅长什么，以及能力的边界、短板、软肋；
   - 资源与欠缺：可调动的人脉、财富、权力、信息，以及缺少的东西；
   - 行为底线：无论如何都不会做的事，或被逼到极限时的选择；
   - 说话方式：语气、口头禅、措辞习惯，可引用一两句原台词佐证；
   - 秘密或信息差：角色隐瞒的秘密，或角色知道/不知道而观众或他人知道的信息；
   - 体现性格的事件：列出2-4个这{count}集中能体现其性格的具体事件，不要标注集数；
3. 人物设定之后，写男女主以及其他存在感情线的角色之间的情感状态：
   - 每一对角色单独一个标题，格式固定为"### 甲 与 乙"；
   - 其下分别写"**甲对乙**：阶段名"和"**乙对甲**：阶段名"，即这{count}集中甲对乙的感情、乙对甲的感情（两个方向可以处于不同阶段），并各自附上体现该感情的具体行为表现；
   - 阶段名只能从以下六个中选择：
     - 注意：一方或双方开始觉得对方"有点意思"，会观察其能力、习惯或行事风格，并可能主动寻找合理话题；
     - 在意：对方开始影响自己的情绪和生活节奏，会在意对方的评价，遇到有趣的事情会想到对方，也会产生克制的关心；
     - 动心：已经产生明确但尚未正式确认的感情，身体接触时会僵硬、躲闪，会因对方疏远而失落、因对方关注而窃喜，常见笨拙暧昧、克制吃醋、嘴硬否认、试探性表态、危机中护短；
     - 确认：已经通过告白、婚约、契约、公开站队等方式确认特殊关系，有明确行动或台词、对方正面回应、新身份、旁人后续反应；
     - 深情：双方拥有稳定归属感和高度默契，宠溺建立在已确认的关系上；
     - 疏离：只能发生在动心、确认或深情之后，必须有具体原因（误会、背叛、身份揭穿等）；
4. 所有内容必须以正文为依据，使用剧中人物的真实姓名；正文中确实没有体现的字段写"本段未体现"，不要编造；
5. 按下面的 markdown 格式输出，先写主要角色再写关键配角，不要输出任何其他说明文字：

## 人物设定

### 角色名
{field_template}

## 人物情感

### 甲 与 乙
- **甲对乙**：阶段名。行为表现
- **乙对甲**：阶段名。行为表现
{feedback}
【剧本正文】
{content}
"""


def clean_output(text: str) -> str:
    text = re.sub(r"^```(?:markdown|md)?\s*$", "", text.strip(), flags=re.M | re.I)
    return text.strip()


def split_sections(text: str) -> tuple[str, str]:
    """拆出"人物设定"与"人物情感"两部分正文。"""
    m = re.search(r"^##\s*人物情感\s*$", text, flags=re.M)
    if not m:
        return text, ""
    return text[:m.start()], text[m.end():]


def character_blocks(text: str) -> list[str]:
    profiles, _ = split_sections(text)
    return [b for b in re.split(r"^###\s+", profiles, flags=re.M)[1:] if b.strip()]


def find_problems(text: str) -> list[str]:
    blocks = character_blocks(text)
    if not blocks:
        return ["没有按\"### 角色名\"格式输出人物设定"]
    problems = []
    missing = [f for f in FIELDS if any(not re.search(rf"{f}\**\s*[：:]", b) for b in blocks)]
    if missing:
        problems.append(f"部分角色缺少以下字段：{'、'.join(missing)}")
    _, emotions = split_sections(text)
    pairs = emotion_pairs(emotions)
    if not pairs:
        problems.append("缺少\"## 人物情感\"部分或其下没有\"### 甲 与 乙\"格式的情感条目")
    for a, b, body in pairs:
        for x, y in ((a, b), (b, a)):
            if not re.search(rf"{re.escape(x)}\s*对\s*{re.escape(y)}\**\s*[：:]", body):
                problems.append(f"\"{a} 与 {b}\"下缺少\"**{x}对{y}**\"")
    return problems


def emotion_pairs(emotions: str) -> list[tuple[str, str, str]]:
    heads = list(re.finditer(r"^###\s+(.+?)\s*与\s*(.+?)\s*$", emotions, flags=re.M))
    return [
        (m.group(1), m.group(2), emotions[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(emotions)])
        for i, m in enumerate(heads)
    ]


def extract_characters(name: str, start: int, end: int, content: str, model: str) -> str:
    feedback = ""
    result = ""
    for _ in range(3):
        prompt = PROMPT_TEMPLATE.format(
            name=name,
            start=start,
            end=end,
            count=end - start + 1,
            field_template=FIELD_TEMPLATE,
            feedback=feedback,
            content=content,
        )
        _, text = code_lab(prompt, model=model, temperature=0.3)
        result = clean_output(text)
        problems = find_problems(result)
        if not problems:
            return result
        feedback = f"\n注意：你上一次的输出存在以下问题：{'；'.join(problems)}。请严格按格式完整输出。\n"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="每 10 集提取训练集人物设定")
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
        for start, end, content in chunks:
            out_path = os.path.join(OUTPUT_DIR, f"{name}_第{start}-{end}集.md")
            if os.path.exists(out_path) and not args.overwrite:
                print(f"[跳过] {out_path} 已存在")
                continue
            jobs.append((name, start, end, content, out_path))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(extract_characters, name, start, end, content, args.model): (name, start, end, out_path)
            for name, start, end, content, out_path in jobs
        }
        for fut in as_completed(futures):
            name, start, end, out_path = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                print(f"[失败] {name} 第{start}-{end}集：{exc}")
                continue
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"# {name} 第{start}-{end}集 人物设定\n\n{result}\n")
            n_pairs = len(emotion_pairs(split_sections(result)[1]))
            print(f"[写入] {out_path}（{len(character_blocks(result))}个角色，{n_pairs}对情感）")


if __name__ == "__main__":
    main()
