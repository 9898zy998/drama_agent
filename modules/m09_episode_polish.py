"""模块 9：在分集定稿后改写法。事件结果不动，动作和台词改到说得通。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm, split_episodes
from modules.m01_plan import DEFAULT_EPISODE_COUNT, DEFAULT_EPISODE_MODEL
from modules.m08_episode import (
    STORY_PLAN_FILENAME,
    _as_int,
    _episodes_block,
    _format_episodes,
    _one_line,
    _sentences,
    annotation_problems,
)
from prompt_loader import backstory_enabled, render_prompt

logger = logging.getLogger(__name__)

EPISODES_FILENAME = "episodes_E1-E10.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
FLUENT_FILENAME = "episodes_fluent_E1-E10.md"
POLISH_PROMPT = "stages/09_episode_polish.md"
LINE_PROMPT = "stages/09_episode_polish_lines.md"
_QUOTE_RE = re.compile(r"“([^”]*)”|「([^」]*)」|\"([^\"]*)\"")
_SPEECH_PREFIX_RE = re.compile(r"(?:说|道|问|喊|喝|称|一句|警告|声明|反问|吩咐|命令)[：:]*$")
CHECK_PROMPT = "stages/09_episode_polish_check.md"
ANNOTATE_PROMPT = "stages/08_episode_annotate.md"
DEFAULT_POLISH_RETRIES = 2
DEFAULT_POLISH_FIX_ROUNDS = 3
_FIELD_RE = re.compile(r"【(正文|反转|钩子|重点)】")


def parse_episode_file(text: str) -> dict[int, dict[str, str]]:
    """读 episodes 定稿，按集取出标题和四个字段。"""
    parsed: dict[int, dict[str, str]] = {}
    for n, body in split_episodes(text).items():
        title = ""
        header = re.search(rf"^##\s*E{n}[：:](.*)$", text, re.M)
        if header:
            title = header.group(1).strip()
        parts = _FIELD_RE.split(body)
        fields = {"标题": title}
        keys = iter(parts[1:])
        for key, value in zip(keys, keys):
            fields[key] = value.strip().strip("-").strip()
        parsed[n] = fields
    return parsed


def extract_language(text: str) -> list[dict[str, Any]]:
    """抽出当下说出口的话。闪回中的原话留在背景中，避免用当前身份和认知改写过去。"""
    lines: list[dict[str, Any]] = []
    flashbacks = (
        [m.span() for m in re.finditer(r"【闪回】.*?【闪回结束】", text or "", re.S)]
        if backstory_enabled()
        else []
    )
    for match in _QUOTE_RE.finditer(text or ""):
        if any(start <= match.start() < end for start, end in flashbacks):
            continue
        inner = next(group for group in match.groups() if group is not None).strip()
        prefix = text[max(0, match.start() - 8) : match.start()]
        spoken = bool(_SPEECH_PREFIX_RE.search(prefix))
        if spoken and len(inner) < 2:
            continue
        if not spoken and len(inner) < 8:
            continue
        lines.append(
            {
                "id": len(lines) + 1,
                "原文": inner,
                "start": match.start(),
                "end": match.end(),
                "open": text[match.start()],
                "close": text[match.end() - 1],
                "前文": prefix.strip(),
            }
        )
    return lines


def _with_slots(text: str, lines: list[dict[str, Any]]) -> str:
    out = text
    for line in reversed(lines):
        out = out[: line["start"]] + f"〔语言{line['id']}〕" + out[line["end"] :]
    return out


def _apply_lines(text: str, lines: list[dict[str, Any]], revised: dict[int, str]) -> str:
    out = text
    for line in reversed(lines):
        words = revised.get(line["id"], "").strip().strip("“”「」\"")
        if not words:
            continue
        out = out[: line["start"]] + f"{line['open']}{words}{line['close']}" + out[line["end"] :]
    return out


def _parse_line_edits(raw: str) -> dict[int, str]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(raw or "")
    except Exception:
        data = {}
    edits: dict[int, str] = {}
    items = data.get("语言") if isinstance(data, dict) else None
    for item in items or []:
        if not isinstance(item, dict):
            continue
        number = _as_int(item.get("id"))
        if number is None:
            continue
        edits[number] = str(item.get("改") or "").strip()
    return edits


def _feedback_for_episode(feedback: str, number: int) -> str:
    """只留下点名这一集的问题，避免 E1 被误当成 E10。"""
    pattern = re.compile(rf"(?:^|\s)(?:E{number}|第{number}集)[：:]")
    picked = [line.strip() for line in (feedback or "").splitlines() if pattern.search(line)]
    return "\n".join(picked)


def _revise_episode_lines(
    episodes: dict[int, dict[str, str]],
    *,
    model: str,
    temperature: float,
    feedback: str,
) -> dict[int, str]:
    """每集抽出语言，连同本集背景交给模型，只替换这些话。

    已有判定意见时，只重改被点名的集，而且改的是上一轮正文里的那句话。
    """
    revised: dict[int, str] = {}
    ordered = sorted(episodes)
    for index, number in enumerate(ordered):
        body = episodes[number].get("正文", "")
        episode_feedback = _feedback_for_episode(feedback, number) if feedback.strip() else ""
        if feedback.strip() and not episode_feedback:
            revised[number] = body
            continue
        lines = extract_language(body)
        logger.info("episode polish lines E%s count=%s", number, len(lines))
        if not lines:
            revised[number] = body
            continue
        previous = ""
        if index:
            earlier = _sentences(episodes[ordered[index - 1]].get("正文", ""))
            previous = earlier[-1] if earlier else ""
        listed = "\n".join(
            f"{line['id']}. 前文：{line['前文'] or '（无）'} 原话：{line['原文']}" for line in lines
        )
        shown_feedback = episode_feedback or "（无）"
        if episode_feedback:
            shown_feedback += "\n点名的原话必须改掉，不能原样再输出。"
        raw = call_llm(
            render_prompt(
                LINE_PROMPT,
                PREVIOUS=previous or "（无，这是第一集）",
                BACKGROUND=_with_slots(body, lines),
                LINES=listed,
                FEEDBACK=shown_feedback,
            ),
            model,
            temperature,
            tag="episode-polish-lines",
        )
        revised[number] = _apply_lines(body, lines, _parse_line_edits(raw))
    return revised


def _show(episodes: dict[int, dict[str, str]], field: str = "正文") -> str:
    return "\n\n".join(
        f"## E{n}\n{episodes[n].get(field, '').strip()}" for n in sorted(episodes)
    )


def _length_problems(
    original: dict[int, dict[str, str]], revised: dict[int, str]
) -> list[str]:
    problems = []
    for n, fields in original.items():
        new = revised.get(n, "").strip()
        if not new:
            problems.append(f"E{n} 没有返回正文")
            continue
        old_count = len(_sentences(fields.get("正文", "")))
        new_count = len(_sentences(new))
        if new_count < max(2, int(old_count * 0.6)) or new_count > int(old_count * 1.8) + 2:
            problems.append(f"E{n} 句数从 {old_count} 变成 {new_count}，只改说法，不要增删事件")
    return problems


def _check_problems(
    original: dict[int, dict[str, str]], revised: dict[int, str], characters: str, model: str
) -> list[str]:
    raw = call_llm(
        render_prompt(
            CHECK_PROMPT,
            CHARACTERS=characters.strip() or "（无）",
            ORIGINAL=_show(original),
            REVISED=_show({n: {"正文": revised[n]} for n in revised}),
        ),
        model,
        0.1,
        tag="episode-polish-check",
    )
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(raw)
    except Exception:
        data = {}
    found = data.get("问题") if isinstance(data, dict) else None
    return [str(item).strip() for item in found or [] if str(item).strip()]


def _annotate(
    episodes: dict[int, dict[str, str]], story_plan: str, model: str
) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """正文改完后按原标注规则重写反转、钩子、重点，保证钩子仍落在最后一句。"""
    from utils import extract_json_from_advice_file

    feedback = ""
    best: tuple[int, dict[int, dict[str, Any]]] | None = None
    block = {n: {"正文": episodes[n]["正文"], "信息差": "（无）"} for n in episodes}
    for _ in range(DEFAULT_POLISH_RETRIES):
        raw = call_llm(
            render_prompt(
                ANNOTATE_PROMPT,
                FEEDBACK=feedback or "（无）",
                STORY_PLAN=story_plan.strip() or "（无）",
                EPISODES=_episodes_block(block),
            ),
            model,
            0.1,
            tag="episode-polish-annotate",
        )
        try:
            data = extract_json_from_advice_file(raw)
        except Exception:
            data = {}
        notes: dict[int, dict[str, Any]] = {}
        items = data.get("集") if isinstance(data, dict) else None
        if not isinstance(items, list):
            items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            n = _as_int(item.get("集"))
            if n is None:
                continue
            reversal = item.get("反转") if isinstance(item.get("反转"), dict) else {}
            hook = item.get("钩子") if isinstance(item.get("钩子"), dict) else {}
            notes[n] = {
                "标题": episodes.get(n, {}).get("标题") or _one_line(item.get("标题")),
                "重点": _one_line(item.get("重点")),
                "反转": _one_line(reversal.get("内容")),
                "_爆发句": _as_int(reversal.get("爆发句")),
                "钩子": _one_line(hook.get("内容")),
                "_钩子": {key: _one_line(hook.get(key)) for key in ("原文", "形式")},
            }
        problems = annotation_problems(block, notes)
        if best is None or len(problems) < best[0]:
            best = (len(problems), notes)
        if not problems:
            break
        feedback = "\n".join(f"- {item}" for item in problems)
    if best is None:
        return {}, ["标注没有返回"]
    return best[1], [] if best[0] == 0 else [f"重标后仍有 {best[0]} 处标注问题"]


def run_episode_polish(
    workspace_dir: str | Path,
    *,
    model: str = DEFAULT_EPISODE_MODEL,
    temperature: float = 0.2,
    max_retries: int = DEFAULT_POLISH_FIX_ROUNDS,
    episode_count: int = DEFAULT_EPISODE_COUNT,
    episode_start: int = 1,
    use_judge: bool = False,
    **_ignored: Any,
) -> Path:
    """读 episodes 定稿，抽出每集的话连同背景改顺，再重标反转、钩子、重点。use_judge=True 才做改写后的核对。"""
    workspace = Path(workspace_dir)
    source_path = workspace / EPISODES_FILENAME
    if not source_path.is_file():
        raise FileNotFoundError(f"缺少输入文件: {source_path}")
    original = parse_episode_file(source_path.read_text(encoding="utf-8"))
    numbers = sorted(original)
    expected = list(range(episode_start, episode_start + episode_count))
    if numbers != expected:
        found = "、".join(f"E{n}" for n in numbers) or "无"
        raise ValueError(f"episodes 集数不对：当前为 {found}，应为 E{expected[0]}-E{expected[-1]}")
    story_plan_path = workspace / STORY_PLAN_FILENAME
    story_plan = story_plan_path.read_text(encoding="utf-8") if story_plan_path.is_file() else ""
    character_path = workspace / CHARACTER_BIBLE_FILENAME
    characters = character_path.read_text(encoding="utf-8") if character_path.is_file() else ""

    feedback = ""
    best_text: dict[int, str] | None = None
    best_problems: list[str] | None = None
    current = {n: dict(fields) for n, fields in original.items()}
    for round_idx in range(max(1, int(max_retries))):
        revised_abs = {
            n: _one_line_keep_sentences(text)
            for n, text in _revise_episode_lines(
                current, model=model, temperature=temperature, feedback=feedback
            ).items()
        }
        problems = _length_problems(original, revised_abs)
        if use_judge and not problems and len(revised_abs) == len(original):
            problems = _check_problems(original, revised_abs, characters, model)
        logger.info("episode polish round=%s problems=%s", round_idx + 1, len(problems))
        if best_problems is None or len(problems) <= len(best_problems):
            best_text = revised_abs
            best_problems = problems
        if not problems:
            break
        feedback = "\n".join(f"- {item}" for item in problems)
        current = {
            n: {**original[n], "正文": revised_abs.get(n, current[n].get("正文", ""))}
            for n in numbers
        }

    chosen = best_text or {}
    polished = {
        n - episode_start + 1: {"正文": chosen.get(n) or original[n].get("正文", ""), "标题": original[n].get("标题", "")}
        for n in numbers
    }
    notes, annotate_problems = _annotate(polished, story_plan, model)
    for n, fields in polished.items():
        notes.setdefault(n, {})["标题"] = fields.get("标题") or notes.get(n, {}).get("标题", "")
    out_path = workspace / FLUENT_FILENAME
    out_path.write_text(_format_episodes(polished, notes, episode_start), encoding="utf-8")
    try:
        (workspace / "episodes_fluent_judge.json").write_text(
            json.dumps(
                {
                    "done": not best_problems and not annotate_problems,
                    "problems": (best_problems or []) + annotate_problems,
                    "model": model,
                    "output": str(out_path),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path


def _one_line_keep_sentences(value: Any) -> str:
    text = str(value or "").replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+", "", text)
    text = re.sub(r"\n+", "", text)
    return text
