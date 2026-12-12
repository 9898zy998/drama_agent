"""逐句核对作用。没有作用可以留下；只缺主语就补上。只删检索插进去的句子，主线原句不删。"""

from __future__ import annotations

import logging
import re
from typing import Any

from modules.m01_plan import DEFAULT_WORLD_MODEL
from prompt_loader import render_prompt

logger = logging.getLogger(__name__)

FUNCTION_PROMPT_PATH = "stages/02_sentence_function.md"
REPAIR_PROMPT_PATH = "stages/02_sentence_repair.md"
_HEADING_RE = re.compile(r"^#+\s*[^\n]*\n+")
_SENTENCE_RE = re.compile(r'[^。！？\n]+[。！？]*[”’」』"]*')
_SUBJECT_ISSUE = re.compile(r"主语|发出者|句子结构|成分残缺|结构残缺")
_LOGIC_ISSUE = re.compile(r"矛盾|铺垫|看不懂|看不出|对不上|做不到|没有交代|前文没有|毫无|接不上|时间倒流|不可能")


def split_sentences(text: str) -> list[str]:
    body = _HEADING_RE.sub("", (text or "").strip())
    return [match.group().strip() for match in _SENTENCE_RE.finditer(body) if match.group().strip()]


def _is_subject_only(problem: str) -> bool:
    return bool(problem) and bool(_SUBJECT_ISSUE.search(problem)) and not _LOGIC_ISSUE.search(problem)


def _subject_to_add(name: str, sentence: str, earlier: str) -> str:
    name = re.sub(r"\s+", "", name or "")
    if not name or len(name) > 12 or not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9]+", name):
        return ""
    if name not in earlier or sentence.startswith(name):
        return ""
    return name


def insertion_sentences(overview: str, selected: list[dict[str, Any]] | None) -> set[str]:
    """检索改写插进去的句子。和主线原句完全相同的不归在这里。"""
    original = set(split_sentences(overview))
    found: set[str] = set()
    for hit in selected or []:
        for sentence in split_sentences(str(hit.get("改写") or "")):
            if sentence and sentence not in original:
                found.add(sentence)
    return found


def sentence_function_problems(
    text: str,
    *,
    model: str,
    deletable: set[str] | None = None,
) -> list[dict[str, str]]:
    """返回要处理的句子。没按格式回答时不阻断。"""
    sentences = split_sentences(text)
    if not sentences:
        return []
    from utils import code_lab, extract_json_from_advice_file

    marks = deletable or set()
    numbered = "\n".join(
        f"{idx}. {'【检索插入】' if sentence in marks else ''}{sentence}"
        for idx, sentence in enumerate(sentences, start=1)
    )
    prompt = render_prompt(FUNCTION_PROMPT_PATH, SENTENCES=numbered)
    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    try:
        _, raw = code_lab(prompt, model=model_name, temperature=0.0)
        data = extract_json_from_advice_file(raw or "")
    except Exception:
        logger.warning("逐句核对没有返回可解析结果", exc_info=True)
        return []
    items = data.get("句子") if isinstance(data, dict) else None
    if not isinstance(items, list):
        logger.warning("逐句核对响应缺少句子数组")
        return []
    problems = []
    for item in items:
        if not isinstance(item, dict):
            continue
        problem = str(item.get("问题") or "").strip()
        subject = str(item.get("补主语") or "").strip()
        if not problem and not subject:
            continue
        try:
            index = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if not 1 <= index <= len(sentences):
            continue
        problems.append({
            "id": index,
            "原文": sentences[index - 1],
            "作用": str(item.get("作用") or "").strip(),
            "问题": problem,
            "补主语": subject,
        })
    return problems


def drop_illogical_sentences(
    text: str,
    *,
    model: str,
    overview: str = "",
    selected: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    """只删检索插进去的矛盾、毫无铺垫或羞辱落空的句子。主线原句只补主语。"""
    deletable = insertion_sentences(overview, selected)
    notes = sentence_function_problems(text, model=model, deletable=deletable)
    if not notes:
        return text, [], []
    raw = (text or "").strip()
    heading = ""
    matched = _HEADING_RE.match(raw)
    body = raw
    if matched:
        heading = matched.group()
        body = raw[matched.end():].strip()
    sentences = split_sentences(body)
    drop_ids: set[int] = set()
    add_subject: dict[int, str] = {}
    dropped: list[dict[str, str]] = []
    repaired: list[dict[str, str]] = []
    for item in notes:
        index = int(item["id"])
        sentence = sentences[index - 1]
        earlier = "".join(sentences[: index - 1])
        problem = item["问题"]
        if problem and not _is_subject_only(problem):
            if sentence not in deletable:
                logger.info("主线原句不删：%s", sentence)
                continue
            drop_ids.add(index)
            dropped.append(item)
            logger.info("删掉不符合逻辑的句子：%s", sentence)
            continue
        name = _subject_to_add(item["补主语"], sentence, earlier)
        if not name:
            continue
        add_subject[index] = name
        repaired.append({**item, "补主语": name, "改后": f"{name}{sentence}"})
        logger.info("补上主语：%s%s", name, sentence)
    if not drop_ids and not add_subject:
        return text, [], []
    kept = []
    for index, sentence in enumerate(sentences, start=1):
        if index in drop_ids:
            continue
        name = add_subject.get(index, "")
        kept.append(f"{name}{sentence}" if name else sentence)
    rewritten = "".join(kept)
    if heading:
        rewritten = f"{heading.strip()}\n\n{rewritten}"
    if rewritten and not rewritten.endswith("\n"):
        rewritten += "\n"
    return rewritten, dropped, repaired


def format_sentence_feedback(problems: list[dict[str, str]]) -> str:
    lines = ["这句的手段看不懂，必须改写："]
    for item in problems:
        lines.append(f"- 「{item['原文']}」{item['问题']}。改成当场能看懂的动作，或在它前面写明这个手段为什么对这个人有效。")
    return "\n".join(lines)


def repair_unclear_sentences(text: str, problems: list[dict[str, str]], *, model: str) -> str:
    """只改被点名的句子。没被点名的句子若没原样留下，放弃这次修改。"""
    if not problems:
        return text
    from utils import code_lab

    body = _HEADING_RE.sub("", (text or "").strip())
    kept = [sentence for sentence in split_sentences(body) if sentence not in {item["原文"] for item in problems}]
    listed = "\n".join(f"- 「{item['原文']}」{item['问题']}" for item in problems)
    prompt = render_prompt(REPAIR_PROMPT_PATH, PROBLEMS=listed, TEXT=body)
    model_name = (model or DEFAULT_WORLD_MODEL).strip() or DEFAULT_WORLD_MODEL
    try:
        _, raw = code_lab(prompt, model=model_name, temperature=0.2)
    except Exception:
        logger.warning("看不懂的句子没有改成", exc_info=True)
        return text
    revised = _HEADING_RE.sub("", (raw or "").strip())
    revised = re.sub(r"^```(?:markdown|md|text)?\s*", "", revised)
    revised = re.sub(r"\s*```$", "", revised).strip()
    cursor = 0
    for sentence in kept:
        pos = revised.find(sentence, cursor)
        if pos < 0:
            logger.warning("改写动了不该动的句子，保留原文")
            return text
        cursor = pos + len(sentence)
    if not revised or revised == body:
        return text
    return revised
