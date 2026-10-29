from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any


PROMPT_ROOT = Path(__file__).resolve().parent / "prompt"


@lru_cache(maxsize=None)
def load_prompt(relative_path: str) -> str:
    """读取 prompt 文件；进程重启后采用最新文本。"""
    path = (PROMPT_ROOT / relative_path).resolve()
    if PROMPT_ROOT.resolve() not in path.parents:
        raise ValueError(f"Prompt 路径越界: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Prompt 不存在: {relative_path}")
    return path.read_text(encoding="utf-8")


def render_prompt(relative_path: str, **values: Any) -> str:
    """替换 <<PLACEHOLDER>>；不会误伤 prompt 里的 JSON 大括号。"""
    text = load_prompt(relative_path)
    for key, value in values.items():
        text = text.replace(f"<<{key}>>", str(value))
    missing = re.findall(r"<<[A-Z][A-Z0-9_]*>>", text)
    if missing:
        raise KeyError(f"Prompt 缺少模板变量: {', '.join(sorted(set(missing)))}")
    return text
