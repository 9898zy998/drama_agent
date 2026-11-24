"""Run a bounded, model-directed review of a continuous outline."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from prompt_loader import load_prompt

DEFAULT_MAX_STEPS = 10
MAX_READS_PER_ISSUE = 2
MAX_PATCHES_PER_PARAGRAPH = 2
MAX_PATCH_CHARS = 300
_PARAGRAPH_SEPARATORS = re.compile(r"(\n(?:[ \t]*\n)+|(?m:^[ \t]{0,3}#{1,6}[ \t]+[^\n]*\n?))")


def _action_schema(name: str, fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"action": {"const": name}, **fields},
        "required": ["action", *fields],
        "additionalProperties": False,
    }


_ISSUE_FIELDS = {
    "paragraph": {"type": "integer", "minimum": 1},
    "issue": {"type": "string", "minLength": 1, "maxLength": 160},
    "evidence": {"type": "string", "minLength": 1, "maxLength": 180},
}
REVIEW_ACTION_SCHEMA = {
    "anyOf": [
        _action_schema("read_context", {
            **_ISSUE_FIELDS, "source": {"const": "outline"}, "radius": {"enum": [1, 2]},
        }),
        _action_schema("read_context", {
            **_ISSUE_FIELDS, "source": {"type": "string"}, "query": {"type": "string", "maxLength": 60},
        }),
        _action_schema("patch_segment", {
            **_ISSUE_FIELDS,
            "before": {"type": "string", "minLength": 1, "maxLength": MAX_PATCH_CHARS},
            "after": {"type": "string", "maxLength": MAX_PATCH_CHARS},
        }),
        _action_schema("delete_duplicate", {
            "paragraph": _ISSUE_FIELDS["paragraph"],
        }),
        _action_schema("close_issue", {"resolution": {"enum": ["fixed", "no_issue", "unresolved"]}}),
        _action_schema("finish", {}),
    ]
}


@dataclass
class OutlineReview:
    body: str
    stop_reason: str
    actions: list[dict[str, Any]]
    unresolved: list[dict[str, Any]]
    repeated_paragraphs: list[list[int]]
    body_char_count: int


def parse_json_reply(text: str) -> dict[str, Any]:
    """Accept one JSON object, optionally inside a Markdown fence."""
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", text, re.IGNORECASE)
    data = json.loads(fenced.group(1) if fenced else text)
    if not isinstance(data, dict):
        raise ValueError("请返回单个 JSON 对象。")
    return data


def _text(action: dict[str, Any], key: str, limit: int) -> str:
    value = action.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{key} 必须是 1 到 {limit} 字符的非空字符串。")
    return value


def _numbered(paragraphs: list[str], first: int, last: int) -> dict[int, str]:
    return {index + 1: paragraphs[index].strip() for index in range(first, last) if paragraphs[index]}


def _body_chars(text: str) -> int:
    return sum(len(word) for word in text.split())


def _repeated_paragraphs(paragraphs: list[str]) -> list[list[int]]:
    positions: dict[str, list[int]] = {}
    for number, paragraph in enumerate(paragraphs, 1):
        text = paragraph.strip()
        if len(text) >= 40:
            positions.setdefault(text, []).append(number)
    return [numbers for numbers in positions.values() if len(numbers) > 1]


def _read_context(
    action: dict[str, Any],
    paragraphs: list[str],
    focus: int,
    sources: Mapping[str, str],
) -> dict[str, Any]:
    source = _text(action, "source", 40)
    if source == "outline":
        radius = action.get("radius", 1)
        if type(radius) is not int or radius not in (1, 2):
            raise ValueError("大纲查阅半径只能是 1 或 2 段。")
        first = max(0, focus - radius)
        last = min(len(paragraphs), focus + radius + 1)
        return {"paragraphs": _numbered(paragraphs, first, last)}

    if source not in sources:
        raise ValueError("请选择已提供的资料。")
    query = _text(action, "query", 60).strip()
    excerpts = []
    end = 0
    for match in re.finditer(re.escape(query), sources[source], re.IGNORECASE):
        if match.start() < end:
            continue
        start = max(0, match.start() - 220)
        end = match.end() + 220
        excerpts.append(sources[source][start:end])
        if len(excerpts) == 2:
            break
    return {"source": source, "query": query, "excerpts": excerpts}


def _patch_segment(action: dict[str, Any], paragraph: str) -> tuple[str, str, str]:
    before = _text(action, "before", MAX_PATCH_CHARS)
    after = action.get("after")
    if not isinstance(after, str) or len(after) > MAX_PATCH_CHARS:
        raise ValueError(f"after 必须是至多 {MAX_PATCH_CHARS} 字符的字符串。")
    if any(char in before or char in after for char in "\r\n") or re.match(
        r"\s*(?:#{1,6}(?:\s|$)|\x60{3}|~{3})", after
    ):
        raise ValueError("修改限于段内文字，不能插入标题、代码围栏或换行。")
    start = paragraph.find(before)
    if before == after or start < 0 or start != paragraph.rfind(before):
        raise ValueError("原文必须在目标段中精确匹配一次，且替换文本须有实际改动。")
    updated = paragraph.replace(before, after, 1)
    if not updated.strip():
        raise ValueError("局部修改须保留段落正文。删除整段重复请使用 delete_duplicate。")
    return updated, before, after


def review_outline(
    draft: str,
    *,
    sources: Mapping[str, str],
    call_model: Callable[[str], str],
    require_reversal: bool,
    min_body_chars: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> OutlineReview:
    """Expose a full scan and let the model choose one scoped action per call."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("ReAct 调用预算必须是正整数。")

    parts = _PARAGRAPH_SEPARATORS.split(draft)
    slots = [index for index in range(0, len(parts), 2) if parts[index].strip()]
    paragraphs = [parts[index] for index in slots]
    instructions = load_prompt("stages/06_outline_review.md")
    actions: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    reads: set[tuple[str, str | tuple[int, ...]]] = set()
    patch_counts: Counter[int] = Counter()
    focus: int | None = None
    issue = ""
    evidence = ""
    previous_rejection: dict[str, Any] | str | None = None
    stop_reason = "budget_exhausted"

    for step in range(max_steps):
        if not paragraphs:
            stop_reason = "no_paragraphs"
            break
        visible = (
            _numbered(paragraphs, 0, len(paragraphs))
            if focus is None
            else _numbered(paragraphs, max(0, focus - 1), min(len(paragraphs), focus + 2))
        )
        body_char_count = sum(map(_body_chars, paragraphs))
        repeated = _repeated_paragraphs(paragraphs)
        state = {
            "remaining_calls": max_steps - step,
            "require_reversal": require_reversal,
            "sources": ["outline", *sources],
            "paragraphs": visible,
            "focus": None if focus is None else focus + 1,
            "issue": issue,
            "evidence": evidence,
            "reads_remaining": MAX_READS_PER_ISSUE - len(reads),
            "repeated_paragraphs": repeated,
            "body_char_count": body_char_count,
            "min_body_chars": min_body_chars,
            "body_chars_shortfall": max(0, min_body_chars - body_char_count),
            "max_patch_chars": MAX_PATCH_CHARS,
            "patches_remaining": {
                index: MAX_PATCHES_PER_PARAGRAPH - patch_counts[index - 1] for index in visible
            },
            "closed_issues": [entry for entry in actions if entry["action"] == "close_issue"],
            "observations": observations,
        }
        reply = call_model(f"{instructions}\n\n{json.dumps(state, ensure_ascii=False)}")
        if not reply.strip():
            actions.append({"action": "model_unavailable", "step": step + 1})
            stop_reason = "model_unavailable"
            break

        action: dict[str, Any] | str = reply.strip()
        try:
            action = parse_json_reply(reply)
            kind = action.get("action")
            if kind == "finish":
                if focus is not None:
                    raise ValueError("请先结束当前疑点，再提交大纲。")
                actions.append({"action": "finish", "step": step + 1})
                stop_reason = "finished"
                break

            if kind == "close_issue":
                if focus is None:
                    raise ValueError("当前没有正在处理的疑点。")
                resolution = action.get("resolution")
                if resolution not in ("fixed", "no_issue", "unresolved"):
                    raise ValueError("请选择有效的疑点处理结果。")
                entry = {
                    "action": kind, "step": step + 1, "paragraph": focus + 1,
                    "issue": issue, "evidence": evidence, "resolution": resolution,
                }
                actions.append(entry)
                if resolution == "unresolved":
                    unresolved.append({"paragraph": focus + 1, "issue": issue, "evidence": evidence})
                focus, issue, evidence = None, "", ""
                observations.clear()
                reads.clear()
                previous_rejection = None
                continue

            if kind not in ("read_context", "patch_segment", "delete_duplicate"):
                raise ValueError("请从给定动作中选择一个。")
            paragraph_id = action.get("paragraph")
            if type(paragraph_id) is not int or not 1 <= paragraph_id <= len(paragraphs):
                raise ValueError("请指定现有段落编号。")
            index = paragraph_id - 1
            if not paragraphs[index]:
                raise ValueError("这个段落已删除，请选择现存段落。")
            if kind == "delete_duplicate":
                group = next((group for group in repeated if paragraph_id in group), None)
                if group is None:
                    raise ValueError("只可删除 repeated_paragraphs 中的一份重复段落。")
                if focus is not None and focus + 1 not in group:
                    raise ValueError("请先结束当前疑点，再处理另一组重复段落。")
                keep = next(number for number in group if number != paragraph_id)
                entry = {
                    "action": kind, "step": step + 1, "paragraph": paragraph_id,
                    "keep_paragraph": keep, "body_char_delta": -_body_chars(paragraphs[index]),
                }
                paragraphs[index] = ""
                actions.append(entry)
                observations = [{"deleted_paragraph": paragraph_id, "kept_paragraph": keep}]
                focus, issue, evidence = None, "", ""
                reads.clear()
                previous_rejection = None
                continue
            if focus is not None and focus != index:
                raise ValueError("请先结束当前疑点，再更换目标段落。")
            current_issue, current_evidence = issue, evidence
            if focus is None:
                current_issue = _text(action, "issue", 160).strip()
                current_evidence = _text(action, "evidence", 180).strip()
                if current_evidence not in paragraphs[index]:
                    raise ValueError("evidence 必须逐字引用目标段落里的文字。请根据初稿重新定位疑点。")
            entry = {
                "action": kind, "step": step + 1, "paragraph": paragraph_id,
                "issue": current_issue, "evidence": current_evidence,
            }

            if kind == "read_context":
                if len(reads) >= MAX_READS_PER_ISSUE:
                    raise ValueError("本疑点查阅次数已用完。请根据现有证据修改或关闭疑点。")
                observation = _read_context(action, paragraphs, index, sources)
                entry["source"] = action["source"]
                if "query" in observation:
                    lookup = (observation["source"], observation["query"].casefold())
                    entry["query"] = observation["query"]
                    entry["matches"] = len(observation["excerpts"])
                else:
                    lookup = ("outline", tuple(observation["paragraphs"]))
                    entry["read_paragraphs"] = list(observation["paragraphs"])
                if lookup in reads:
                    raise ValueError("已查过相同内容。请用已有观察结果修改、换查证范围或关闭疑点。")
                reads.add(lookup)
            else:
                if patch_counts[index] >= MAX_PATCHES_PER_PARAGRAPH:
                    raise ValueError("本段修改次数已达上限。")
                paragraphs[index], before, after = _patch_segment(action, paragraphs[index])
                patch_counts[index] += 1
                entry.update(before=before, after=after, body_char_delta=_body_chars(after) - _body_chars(before))
                observation = {"patched_paragraph": paragraph_id, "before": before, "after": after}

            focus, issue, evidence = index, current_issue, current_evidence
            actions.append(entry)
            observations.append(observation)
            previous_rejection = None
        except ValueError as exc:
            observation = {"error": str(exc)}
            actions.append({"action": "rejected", "step": step + 1, **observation})
            observations.append(observation)
            if action == previous_rejection:
                stop_reason = "repeated_invalid_action"
                break
            previous_rejection = action

    if focus is not None:
        unresolved.append({"paragraph": focus + 1, "issue": issue, "evidence": evidence})
    for slot, paragraph in zip(slots, paragraphs):
        parts[slot] = paragraph
        if not paragraph:
            for neighbor in (slot - 1, slot + 1):
                if 0 <= neighbor < len(parts) and parts[neighbor].isspace():
                    parts[neighbor] = ""
                    break
    return OutlineReview(
        body="".join(parts),
        stop_reason=stop_reason,
        actions=actions,
        unresolved=unresolved,
        repeated_paragraphs=_repeated_paragraphs(paragraphs),
        body_char_count=sum(map(_body_chars, paragraphs)),
    )
