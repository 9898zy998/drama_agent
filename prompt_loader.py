from __future__ import annotations

import re
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any


PROMPT_ROOT = Path(__file__).resolve().parent / "prompt"
CONTEXT_DEFAULTS = {
    "TONE_CARD": "（未生成调性卡，按梗概自行判断调性）",
    "ORIGINAL_SYNOPSIS": "（未提供原始梗概，按主线原句判断）",
}
# 按线程隔离：rerun 脚本会在同一进程里并发跑多个 workspace。
_CONTEXT: ContextVar[dict[str, str]] = ContextVar("prompt_context", default={})
# 默认关掉闪回段。configure_backstory(True) 才保留写闪回的段落。
_OMIT: ContextVar[frozenset[str]] = ContextVar("prompt_omit", default=frozenset({"backstory"}))


def set_prompt_context(**values: str) -> None:
    """设置当前线程所有 prompt 共用的变量；空值回落到默认占位。"""
    merged = dict(_CONTEXT.get())
    for key, value in values.items():
        text = str(value or "").strip()
        if text:
            merged[key] = text
        else:
            merged.pop(key, None)
    _CONTEXT.set(merged)


@lru_cache(maxsize=None)
def load_prompt(relative_path: str) -> str:
    """读取 prompt 文件；进程重启后采用最新文本。"""
    path = (PROMPT_ROOT / relative_path).resolve()
    if PROMPT_ROOT.resolve() not in path.parents:
        raise ValueError(f"Prompt 路径越界: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Prompt 不存在: {relative_path}")
    return path.read_text(encoding="utf-8")


def configure_backstory(enabled: bool) -> None:
    """闪回总开关。开：故事计划、大纲、分集、正文和润色都按闪回写。关：这些环节都不写闪回。"""
    _OMIT.set(frozenset({"nobackstory"} if enabled else {"backstory"}))


def backstory_enabled() -> bool:
    """当前线程是否允许写闪回。默认关闭。"""
    return "backstory" not in _OMIT.get()


def render_prompt(relative_path: str, *, omit_sections: tuple[str, ...] = (), **values: Any) -> str:
    """先处理模板内的可选段（默认保留），再替换变量，不解释用户资料里的标记。"""
    text = load_prompt(relative_path)
    omitted = frozenset(omit_sections) | _OMIT.get()
    if "<!--optional:" in text:
        text = re.sub(
            r"<!--optional:(\w+)-->(.*?)<!--/optional-->",
            lambda m: "" if m[1] in omitted else m[2],
            text, flags=re.S,
        )
    for key, value in values.items():
        text = text.replace(f"<<{key}>>", str(value))
    for key, value in {**CONTEXT_DEFAULTS, **_CONTEXT.get()}.items():
        if key not in values:
            text = text.replace(f"<<{key}>>", value)
    missing = re.findall(r"<<[A-Z][A-Z0-9_]*>>", text)
    if missing:
        raise KeyError(f"Prompt 缺少模板变量: {', '.join(sorted(set(missing)))}")
    return text
