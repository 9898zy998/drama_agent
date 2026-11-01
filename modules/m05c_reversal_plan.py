"""模块 5c：先逐集判断有没有反转，只给没有的集设计新增。

产物 reversal_plan.json 留在工作区，供 outline 照着落地。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_OUTLINE_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

STORY_PLAN_FILENAME = "story_plan.md"
RETRIEVAL_FILENAME = "retrieval_reversal.md"
PLAN_FILENAME = "reversal_plan.json"
WORKER_PROMPT = "stages/05c_reversal_plan.md"

MAX_ATTEMPTS = 3

_FIELDS = (
    "对应集数",
    "素材ID",
    "原主线已有反转",
    "原素材的机制",
    "新增铺垫",
    "新增翻转事实",
    "即时后果",
    "后续承接",
    "删除检验",
)


def _call_llm(prompt: str, model: str, temperature: float) -> str:
    from utils import code_lab

    _, text = code_lab(prompt, model=model, temperature=temperature)
    return (text or "").strip()


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text in {"是", "有", "true", "True"}:
            return True
        if text in {"否", "无", "false", "False"}:
            return False
    return None


def _issues(data: dict[str, Any], episode_ids: list[int]) -> list[str]:
    judgments = data.get("逐集判断")
    items = data.get("新增反转")
    issues: list[str] = []
    if not isinstance(judgments, list):
        return ["缺少「逐集判断」数组"]
    if not isinstance(items, list):
        return ["缺少「新增反转」数组"]

    judged: dict[int, bool] = {}
    for i, row in enumerate(judgments, start=1):
        if not isinstance(row, dict):
            issues.append(f"逐集判断第{i}条不是对象")
            continue
        ep = row.get("对应集数")
        flag = _as_bool(row.get("是否已有反转"))
        if isinstance(ep, bool) or not isinstance(ep, int):
            issues.append(f"逐集判断第{i}条「对应集数」必须是整数")
            continue
        if flag is None:
            issues.append(f"第{ep}集「是否已有反转」必须是 true 或 false")
            continue
        if ep in judged:
            issues.append(f"第{ep}集的判断重复")
        judged[ep] = flag
        if not str(row.get("依据", "")).strip():
            issues.append(f"第{ep}集缺少判断依据")

    missing = [ep for ep in episode_ids if ep not in judged]
    if missing:
        issues.append("逐集判断缺少：" + "、".join(f"第{ep}集" for ep in missing))
    extra = [ep for ep in judged if ep not in episode_ids]
    if extra:
        issues.append("逐集判断多出：" + "、".join(f"第{ep}集" for ep in extra))

    need = {ep for ep, flag in judged.items() if not flag}
    seen_ep: set[int] = set()
    seen_material: set[str] = set()
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            issues.append(f"新增反转第{i}处不是对象")
            continue
        ep = item.get("对应集数")
        if isinstance(ep, bool) or not isinstance(ep, int):
            issues.append(f"新增反转第{i}处「对应集数」必须是整数")
            continue
        if ep in judged and judged[ep]:
            issues.append(f"第{ep}集已有反转，不能再新增")
        if ep not in need:
            issues.append(f"第{ep}集不在「没有反转」的集里")
        if ep in seen_ep:
            issues.append(f"第{ep}集的新增重复")
        seen_ep.add(ep)
        for field in _FIELDS:
            if field == "对应集数":
                continue
            if not str(item.get(field, "")).strip():
                issues.append(f"第{ep}集新增缺少「{field}」")
        material = str(item.get("素材ID", "")).strip()
        if material:
            if material in seen_material:
                issues.append(f"素材ID重复：{material}")
            seen_material.add(material)
    forgot = sorted(need - seen_ep)
    if forgot:
        issues.append("没有反转却未设计新增：" + "、".join(f"第{ep}集" for ep in forgot))
    return issues


def run_reversal_plan(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_OUTLINE_MODEL,
    temperature: float = 0.2,
) -> Path:
    """读 story_plan + retrieval_reversal → 设计新增反转 → 落盘 reversal_plan.json。"""
    workspace = Path(workspace_dir)
    story_path = workspace / STORY_PLAN_FILENAME
    retrieval_path = workspace / RETRIEVAL_FILENAME
    missing = [str(p) for p in (story_path, retrieval_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")

    story_plan = story_path.read_text(encoding="utf-8")
    retrieval = retrieval_path.read_text(encoding="utf-8")
    from modules.m05b_retrieve_reversal import parse_episode_queries

    episode_ids = [ep["集号"] for ep in parse_episode_queries(story_plan)]
    if not episode_ids:
        raise ValueError("story_plan 里没有逐集节点，无法判断哪一集已有反转")
    previous = ""
    feedback = ""
    last: dict[str, Any] = {}
    issues: list[str] = ["尚未生成"]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        prompt = render_prompt(
            WORKER_PROMPT,
            STORY_PLAN=story_plan.strip() or "（无 story_plan）",
            RETRIEVAL_REVERSAL=retrieval.strip() or "（无反转素材）",
            PREVIOUS_OUTPUT=previous or "（无）",
            FEEDBACK=feedback or "（无）",
        )
        raw = _call_llm(prompt, model=model, temperature=temperature)
        previous = raw
        from utils import extract_json_from_advice_file

        data = extract_json_from_advice_file(raw)
        last = data if isinstance(data, dict) else {}
        issues = _issues(last, episode_ids)
        logger.info(
            "reversal_plan attempt=%s ok=%s issues=%s",
            attempt,
            not issues,
            len(issues),
        )
        if not issues:
            break
        feedback = "；".join(issues) + "。请只改 JSON，仍输出完整对象。"

    if issues:
        raise RuntimeError("反转设计未通过校验：" + "；".join(issues))

    out_path = workspace / PLAN_FILENAME
    out_path.write_text(
        json.dumps(last, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path
