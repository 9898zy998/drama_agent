import re
import sys
from pathlib import Path

SRC = Path("/data/flux/zhangruizhi/Agent数据集/测试集正文")
DST = Path("/data/flux/zhangruizhi/Agent数据集/测试集正文_10集切分")
CHUNK = 10
HEADER = re.compile(r"^\s*第\s*(\d+)\s*集\s*$")
TRAILING_HEADER = re.compile(r"^(.*\S)\s*第\s*(\d+)\s*集\s*$")
SCENE = re.compile(r"^\s*(\d+)-\d+\s")


def drama_name(path: Path) -> str:
    stem = path.stem
    m = re.search(r"《(.+?)》", stem)
    if m:
        return m.group(1)
    m = re.match(r"^\d+-(.+?)（\d+集）", stem)
    if m:
        return m.group(1)
    raise ValueError(f"无法解析剧名: {path.name}")


def split_episodes(text: str) -> dict[int, list[str]]:
    episodes: dict[int, list[str]] = {}
    current = None
    lines = text.splitlines()
    headed = set()
    for line in lines:
        m = HEADER.match(line) or TRAILING_HEADER.match(line)
        if m:
            headed.add(int(m.groups()[-1]))

    def start(num: int):
        nonlocal current
        if num in episodes:
            raise ValueError(f"第{num}集重复出现")
        current = num
        episodes[num] = []

    for line in lines:
        m = HEADER.match(line)
        if m:
            num = int(m.group(1))
            if num != current:
                start(num)
            continue
        m = TRAILING_HEADER.match(line)
        if m and current is not None and int(m.group(2)) == current + 1:
            episodes[current].append(m.group(1))
            start(current + 1)
            continue
        m = SCENE.match(line)
        if m and current is not None and int(m.group(1)) == current + 1 and current + 1 not in headed:
            print(f"[提示] 第{current + 1}集缺少集标题，从场次行开始: {line.strip()}", file=sys.stderr)
            start(current + 1)
        if current is not None:
            episodes[current].append(line)
    return episodes


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for path in sorted(SRC.iterdir()):
        if path.suffix not in (".md", ".txt"):
            continue
        name = drama_name(path)
        episodes = split_episodes(path.read_text(encoding="utf-8"))
        nums = sorted(episodes)
        if nums != list(range(1, len(nums) + 1)):
            missing = sorted(set(range(1, nums[-1] + 1)) - set(nums))
            print(f"[警告] {name} 集号不连续，缺失: {missing}", file=sys.stderr)
        total = nums[-1]
        for start in range(1, total + 1, CHUNK):
            end = min(start + CHUNK - 1, total)
            parts = []
            for n in range(start, end + 1):
                if n not in episodes:
                    continue
                body = "\n".join(episodes[n]).strip("\n")
                parts.append(f"第{n}集\n\n{body}\n")
            out = DST / f"{name}_第{start}-{end}集.md"
            out.write_text("\n".join(parts), encoding="utf-8")
        print(f"{name}: {total}集 -> {(total + CHUNK - 1) // CHUNK}个文件")


if __name__ == "__main__":
    main()
