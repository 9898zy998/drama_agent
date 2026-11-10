import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = ["训练集", "测试集"]

EP_HEADER = re.compile(r"^\s*#*\s*第\s*(\d+)\s*集", re.M)


def parse_name(filename):
    stem = os.path.splitext(filename)[0]
    m = re.search(r"[《]?([^《》（(]+?)[》]?（\d+集）", stem)
    if m:
        name = m.group(1)
    else:
        name = re.sub(r"_(全\d+集剧本|正文|剧本正文)$", "", stem)
    name = re.sub(r"^[\d\-.]+", "", name)
    return name.strip("《》 ")


def count_episodes(path, filename):
    m = re.search(r"（(\d+)集）", filename) or re.search(r"全(\d+)集", filename)
    if m:
        return int(m.group(1))
    with open(path, encoding="utf-8", errors="ignore") as f:
        return len(set(EP_HEADER.findall(f.read())))


def main():
    for split in SPLITS:
        split_dir = os.path.join(ROOT, split)
        files = sorted(f for f in os.listdir(split_dir) if f.endswith((".md", ".txt")))
        total = 0
        print(f"===== {split}（{len(files)} 部）=====")
        for i, fn in enumerate(files, 1):
            n = count_episodes(os.path.join(split_dir, fn), fn)
            total += n
            print(f"{i:>2}. {parse_name(fn)}\t{n}集")
        print(f"合计：{total} 集\n")


if __name__ == "__main__":
    main()
