"""从成稿里抽出被操作的物件，核对部件是否存在、动作是否做得成。"""

from __future__ import annotations

import logging
from typing import Any

from modules.m01_plan import DEFAULT_WORLD_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

OBJECT_PROMPT_PATH = "stages/02b_object_use.md"


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "是", "1", "yes")
    return value is True or (type(value) is int and value == 1)


def object_use_problems(text: str, *, model: str) -> list[dict[str, Any]]:
    """返回必须改写的物件用法。模型没按格式回答时不阻断，避免误杀整篇。"""
    body = (text or "").strip()
    if len(body) < 8:
        return []
    from utils import code_lab, extract_json_from_advice_file

    prompt = render_prompt(OBJECT_PROMPT_PATH, TEXT=body)
    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    try:
        _, raw = code_lab(prompt, model=model_name, temperature=0.0)
        data = extract_json_from_advice_file(raw or "")
    except Exception:
        logger.warning("物件核对没有返回可解析结果", exc_info=True)
        return []
    items = data.get("物件") if isinstance(data, dict) else None
    if not isinstance(items, list):
        logger.warning("物件核对响应缺少物件数组")
        return []
    problems = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("名称") or "").strip()
        part = str(item.get("部件") or "").strip()
        action = str(item.get("动作") or "").strip()
        quote = str(item.get("原文") or "").strip()
        if not name or not action or len(quote) < 4 or quote not in body:
            continue
        has_thing = _as_bool(item.get("有这个东西", True))
        has_part = True if not part else _as_bool(item.get("有这个部件", True))
        can_do = _as_bool(item.get("动作做得到", True))
        if has_thing and has_part and can_do:
            continue
        reason = str(item.get("理由") or "").strip()
        if not has_thing:
            reason = reason or f"{name}不是这样一件能被这样使用的东西"
        elif not has_part:
            reason = reason or f"{name}没有{part}"
        else:
            reason = reason or f"不能对{name}做「{action}」"
        problems.append({
            "名称": name,
            "部件": part,
            "动作": action,
            "原文": quote,
            "理由": reason,
        })
    return problems


def format_object_feedback(problems: list[dict[str, Any]]) -> str:
    lines = ["物件用法不成立，必须改写这些句子："]
    for item in problems:
        target = item["名称"] + (item["部件"] or "")
        lines.append(f"- 「{item['原文']}」{target}：{item['理由']}。删掉这个部件，或改成这件东西实际能做的动作。")
    return "\n".join(lines)
