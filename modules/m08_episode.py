"""模块 8：【正文】直接取 division，模型补【反转】【钩子】【重点】，代码核对。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import (
    HOOK_SKILL_PATH,
    JUDGE_PASS_SCORE,
    REVERSAL_SKILL_PATH,
    STAGE_EPISODE,
    call_llm,
    episode_set_issues,
    load_skill,
    normalize_markdown,
    run_judge_panel,
    split_episodes,
)
from modules.m01_plan import (
    DEFAULT_EPISODE_COUNT,
    DEFAULT_EPISODE_JUDGE_MODEL,
    DEFAULT_EPISODE_MODEL,
)
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import load_prompt, render_prompt

logger = logging.getLogger(__name__)

EPISODES_FILENAME = "episodes_E1-E10.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
OUTLINE_FILENAME = "outline_E1-E10.md"
DIVISION_FILENAME = "division_E1-E10.md"

WORKER_PROMPT = "stages/08_episode.md"
GENERAL_JUDGE_PROMPT = "judges/08_episode_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
REQUIRED_FIELDS = ("【正文】", "【反转】", "【钩子】")


def build_episode_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    character_bible: str,
    story_plan: str,
    outline: str,
    division: str,
    reversal_skill: str,
    hook_skill: str,
    previous_output: str = "",
    feedback: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        REVERSAL_SKILL=reversal_skill,
        HOOK_SKILL=hook_skill,
        SHORT_DRAMA_SOCIAL_RULES=load_prompt("common/short_drama_social_rules.md").strip(),
        DRAMA_QUALITY_RULES=load_prompt("common/drama_quality_rules.md").strip(),
        FIDELITY_RULES=load_prompt("common/fidelity_rules.md").strip(),
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        OUTLINE=outline.strip() or "（无 outline）",
        DIVISION=division.strip() or "（无 division）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def check_episode_structure(
    text: str, episode_count: int = DEFAULT_EPISODE_COUNT
) -> list[str]:
    """程序化硬检查：恰好 E1-En，每集有正文/反转/钩子且只有一个主反转字段。"""
    episodes = split_episodes(text)
    issues = episode_set_issues(episodes, episode_count)
    for n in range(1, episode_count + 1):
        body = episodes.get(n)
        if body is None:
            continue
        missing = [f for f in REQUIRED_FIELDS if f not in body]
        if missing:
            issues.append(f"E{n} 缺少字段：{'、'.join(missing)}")
        if re.search(r"反转\s*[123一二三]", body) or re.search(r"【反转[123一二三]】", body):
            issues.append(f"E{n} 禁止输出多个主反转字段（反转1/2/3）；每集仅1个【反转】")
    return issues


ANNOTATE_PROMPT = "stages/08_episode_annotate.md"
DEFAULT_ANNOTATE_RETRIES = 2
_DIVISION_EP_RE = re.compile(r"^##\s*E(\d+)[^\n]*\n(.*?)(?=^##\s*E\d+|\Z)", re.S | re.M)
_SENTENCE_RE = re.compile(r"[^。！？]+[。！？]+[”」]?")


def parse_division(text: str) -> dict[int, dict[str, str]]:
    """division 每集拆成正文和信息差。正文原样保留，后面直接当分集【正文】。"""
    episodes: dict[int, dict[str, str]] = {}
    for matched in _DIVISION_EP_RE.finditer(text or ""):
        body = matched.group(2).strip()
        head, _, info = body.partition("【信息差】")
        episodes[int(matched.group(1))] = {"正文": head.strip(), "信息差": info.strip()}
    return episodes


def _sentences(text: str) -> list[str]:
    found = [part.strip() for part in _SENTENCE_RE.findall(text or "") if part.strip()]
    return found or ([text.strip()] if text.strip() else [])


def _episodes_block(episodes: dict[int, dict[str, str]]) -> str:
    blocks = []
    for n in sorted(episodes):
        numbered = "\n".join(
            f"{idx}. {sentence}" for idx, sentence in enumerate(_sentences(episodes[n]["正文"]), start=1)
        )
        info = episodes[n]["信息差"] or "（无）"
        blocks.append(f"### E{n}\n【正文】\n{numbered}\n【信息差】\n{info}")
    return "\n\n".join(blocks)


def _one_line(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def annotation_problems(
    episodes: dict[int, dict[str, str]], notes: dict[int, dict[str, Any]]
) -> list[str]:
    """反转、钩子必须指向正文里真实存在的句子，钩子切在正文最后一句。"""
    problems: list[str] = []
    for n in sorted(episodes):
        note = notes.get(n)
        if not note:
            problems.append(f"E{n} 没有返回标注")
            continue
        total = len(_sentences(episodes[n]["正文"]))
        for field in ("反转", "钩子", "重点"):
            if not note.get(field):
                problems.append(f"E{n} 缺少【{field}】")
        for field in ("反转", "钩子"):
            if any(mark in note.get(field, "") for mark in _SEPARATOR_MARKS):
                problems.append(f"E{n}【{field}】直接写内容，不要用斜杠或竖线分隔")
            labels = [word for word in _LABEL_WORDS if word in note.get(field, "")]
            if labels:
                problems.append(f"E{n}【{field}】不要写类别名称：{'、'.join(labels)}")
        burst = note.get("_爆发句")
        if not isinstance(burst, int) or not 1 <= burst <= total:
            problems.append(f"E{n}【反转】爆发句要填正文 1 到 {total} 句中的一句")
        hook = note.get("_钩子") or {}
        last = _squash(_sentences(episodes[n]["正文"])[-1]) if total else ""
        if hook.get("形式") not in _HOOK_FORMS:
            problems.append(f"E{n}【钩子】形式只能是动作、来人或台词")
        quote = _squash(hook.get("原文", "")).strip("“”\"「」")
        if not quote or quote not in last:
            problems.append(f"E{n}【钩子】原文必须从正文最后一句原样摘出：{last}")
        vague = [word for word in _VAGUE_HOOK_WORDS if word in note.get("钩子", "")]
        if vague:
            problems.append(f"E{n}【钩子】写能拍出来的动作、来人或台词，不要用「{'」「'.join(vague)}」")
    return problems


_HOOK_FORMS = ("动作", "来人", "台词")
_SEPARATOR_MARKS = ("/", "／", "|", "｜")
_LABEL_WORDS = ("反转类型", "钩子类型", "类型：", "形式：", "切断点", "铺垫：", "爆发：")
_VAGUE_HOOK_WORDS = (
    "能否", "是否", "如何", "会不会", "到底", "采取行动", "展开调查", "悬而未决",
    "没落地", "未落地", "还没回应", "尚未回应",
)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_episodes(
    episodes: dict[int, dict[str, str]], notes: dict[int, dict[str, Any]], episode_start: int = 1
) -> str:
    offset = episode_start - 1
    last = offset + max(episodes)
    parts = [f"# episodes_E{episode_start}-E{last}", ""]
    for n in sorted(episodes):
        note = notes.get(n, {})
        title = note.get("标题") or f"第{n + offset}集"
        parts.extend(
            [
                f"## E{n + offset}：{title}",
                "【正文】",
                episodes[n]["正文"],
                "",
                "【反转】",
                note.get("反转", ""),
                "",
                "【钩子】",
                note.get("钩子", ""),
                "",
                "【重点】",
                note.get("重点", ""),
                "",
                "---",
                "",
            ]
        )
    return "\n".join(parts).rstrip("-\n ") + "\n"


def run_episodes(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_EPISODE_MODEL,
    temperature: float = 0.1,
    max_retries: int = DEFAULT_ANNOTATE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
    episode_start: int = 1,
    **_ignored: Any,
) -> Path:
    """正文直接取 division，模型只写【反转】【钩子】【重点】和标题，代码核对标注指向的句子。"""
    from utils import extract_json_from_advice_file

    workspace = Path(workspace_dir)
    division_path = workspace / DIVISION_FILENAME
    story_plan_path = workspace / STORY_PLAN_FILENAME
    for path in (division_path, story_plan_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少输入文件: {path}")
    episodes = parse_division(division_path.read_text(encoding="utf-8"))
    set_issues = episode_set_issues({n: ep["正文"] for n, ep in episodes.items()}, episode_count)
    if set_issues:
        raise ValueError("division 集数不对：" + "；".join(set_issues))

    feedback = ""
    best: tuple[int, dict[int, dict[str, Any]], list[str]] | None = None
    for round_idx in range(max(1, int(max_retries))):
        prompt = render_prompt(
            ANNOTATE_PROMPT,
            FEEDBACK=feedback or "（无）",
            STORY_PLAN=story_plan_path.read_text(encoding="utf-8").strip(),
            EPISODES=_episodes_block(episodes),
        )
        raw = call_llm(prompt, model, temperature, tag="episode")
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
            try:
                n = int(item.get("集"))
            except (TypeError, ValueError):
                continue
            reversal = item.get("反转") if isinstance(item.get("反转"), dict) else {}
            hook = item.get("钩子") if isinstance(item.get("钩子"), dict) else {}
            notes[n] = {
                "标题": _one_line(item.get("标题")),
                "重点": _one_line(item.get("重点")),
                "反转": _one_line(reversal.get("内容")),
                "_爆发句": _as_int(reversal.get("爆发句")),
                "钩子": _one_line(hook.get("内容")),
                "_钩子": {key: _one_line(hook.get(key)) for key in ("原文", "形式")},
            }
        problems = annotation_problems(episodes, notes)
        logger.info("episode annotate round=%s problems=%s", round_idx + 1, len(problems))
        if best is None or len(problems) < best[0]:
            best = (len(problems), notes, problems)
        if not problems:
            break
        feedback = "\n".join(f"- {p}" for p in problems)

    _, notes, problems = best
    out_path = workspace / EPISODES_FILENAME
    out_path.write_text(_format_episodes(episodes, notes, episode_start), encoding="utf-8")
    try:
        (workspace / "episodes_judge.json").write_text(
            json.dumps(
                {"done": not problems, "problems": problems, "model": model, "output": str(out_path)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return out_path


def run_episodes_rewrite(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_EPISODE_MODEL,
    judge_model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.1,
    judge_temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """旧流程：读 bible + story_plan + outline + division → 模型重写整集 → Judge 面板迭代 → 落盘。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    input_paths = {
        name: workspace / name
        for name in (
            CHARACTER_BIBLE_FILENAME,
            STORY_PLAN_FILENAME,
            OUTLINE_FILENAME,
            DIVISION_FILENAME,
        )
    }
    missing = [str(p) for p in input_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")
    texts = {name: p.read_text(encoding="utf-8") for name, p in input_paths.items()}
    world_bible = load_world_bible(workspace)
    out_path = workspace / EPISODES_FILENAME

    reversal_skill = load_skill(REVERSAL_SKILL_PATH)
    hook_skill = load_skill(HOOK_SKILL_PATH)
    source = "\n\n".join(
        [
            f"### 全剧计划 {STORY_PLAN_FILENAME}\n{texts[STORY_PLAN_FILENAME].strip()}",
            f"### 批次大纲 {OUTLINE_FILENAME}\n{texts[OUTLINE_FILENAME].strip()}",
            f"### 逐集划分 {DIVISION_FILENAME}\n{texts[DIVISION_FILENAME].strip()}",
            f"### {REVERSAL_SKILL_PATH.name}\n{reversal_skill}",
            f"### {HOOK_SKILL_PATH.name}\n{hook_skill}",
        ]
    )

    previous = ""
    feedback = ""
    final_body = ""
    structure_issues: list[str] = []
    last_verdict: dict[str, Any] = {"done": False, "score": 0, "feedback": ""}

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = build_episode_worker_prompt(
            worldview=worldview,
            world_bible=world_bible,
            character_bible=texts[CHARACTER_BIBLE_FILENAME],
            story_plan=texts[STORY_PLAN_FILENAME],
            outline=texts[OUTLINE_FILENAME],
            division=texts[DIVISION_FILENAME],
            reversal_skill=reversal_skill,
            hook_skill=hook_skill,
            previous_output=previous,
            feedback=feedback,
        )
        raw = call_llm(worker_prompt, model, temperature, tag="episode")
        body = normalize_markdown(raw, "episodes_E1-E10")
        previous = body
        final_body = body

        structure_issues = check_episode_structure(body, episode_count)
        if structure_issues:
            # 结构不合格时不调用 Judge，直接把硬检查问题作为反馈
            verdict: dict[str, Any] = {
                "done": False,
                "score": 0,
                "feedback": "结构检查未通过：" + "；".join(structure_issues),
            }
        else:
            verdict = run_judge_panel(
                stage=STAGE_EPISODE,
                general_prompt=GENERAL_JUDGE_PROMPT,
                source=source,
                output=body,
                reversal_skill=reversal_skill,
                hook_skill=hook_skill,
                model=judge_model,
                temperature=judge_temperature,
            )
        last_verdict = verdict
        logger.info(
            "episode judge round=%s done=%s score=%s structure_issues=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(structure_issues),
        )
        if verdict["done"] and verdict["score"] > JUDGE_PASS_SCORE:
            break
        feedback = verdict["feedback"]

    out_path.write_text(final_body, encoding="utf-8")
    meta_path = workspace / "episodes_judge.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **last_verdict,
                    "structure_issues": structure_issues,
                    "model": model,
                    "judge_model": judge_model,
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
