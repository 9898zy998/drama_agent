"""模块 7：把 outline 划分到 E1-En（每集连续叙事 + 【信息差】），并做 Judge 面板迭代。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import (
    HOOK_SKILL_PATH,
    JUDGE_PASS_SCORE,
    REVERSAL_SKILL_PATH,
    STAGE_DIVISION,
    call_llm,
    episode_set_issues,
    scope_text,
    load_skill,
    normalize_markdown,
    run_judge_panel,
    split_episodes,
)
from modules.m01_plan import (
    DEFAULT_DIVISION_MODEL,
    DEFAULT_EPISODE_COUNT,
    DEFAULT_EPISODE_JUDGE_MODEL,
)
from modules.m02b_world_reversal import load_world_bible
from prompt_loader import load_prompt, render_prompt

logger = logging.getLogger(__name__)

DIVISION_FILENAME = "division_E1-E10.md"
CHARACTER_BIBLE_FILENAME = "character_bible.md"
STORY_PLAN_FILENAME = "story_plan.md"
OUTLINE_FILENAME = "outline_E1-E10.md"

WORKER_PROMPT = "stages/07_division.md"
GENERAL_JUDGE_PROMPT = "judges/07_division_logic.md"

DEFAULT_MAX_JUDGE_RETRIES = 3
FORBIDDEN_FIELDS = ("【正文】", "【反转】", "【钩子】")
INFO_GAP_ITEMS = ("信息差互动", "钩子信息差")
HALF_LINE_ENDINGS = ("——", "…")
CLOSING_QUOTES = "”」』\"'"
CUT_MARK = "〔切点〕"
BEAT_TOLERANCE = 1.0
BEATS_FILENAME = "division_beats.json"
BEATS_PROMPT = "stages/07_division_beats.md"


def _ends_half_line(body: str) -> bool:
    narrative = body.split("【信息差】", 1)[0].rstrip().rstrip(CLOSING_QUOTES).rstrip()
    return narrative.endswith(HALF_LINE_ENDINGS)


def _narrative_len(body: str) -> int:
    return len(re.sub(r"\s+", "", body.split("【信息差】", 1)[0]))


def _plain(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")


def count_beats(
    outline: str,
    events: list[dict[str, Any]],
    *,
    workspace: Path,
    model: str,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    """给大纲每一句数节拍（改变局面的一拍），过渡、重复、背景交代记 0。按大纲内容缓存在 workspace。"""
    from modules.m06b_backstory import numbered_outline

    cache_path = workspace / BEATS_FILENAME
    key = hashlib.md5(outline.encode("utf-8")).hexdigest()
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("outline_hash") == key and len(cached.get("beats") or []) == len(events):
                return cached["beats"]
        except Exception:
            pass
    rows: dict[int, dict[str, Any]] = {}
    for _ in range(2):
        raw = call_llm(
            render_prompt(BEATS_PROMPT, OUTLINE=numbered_outline(outline, events).strip()),
            model,
            temperature,
            tag="division_beats",
        )
        data = _parse_json(raw)
        for row in data.get("句子") or []:
            if isinstance(row, dict):
                try:
                    rows[int(row.get("id"))] = row
                except (TypeError, ValueError):
                    continue
        if all(ev["id"] in rows for ev in events):
            break
    beats = []
    for ev in events:
        row = rows.get(ev["id"])
        try:
            n = max(0, min(3, int(row.get("节拍")))) if row else (1 if len(ev["text"]) > 30 else 0)
        except (TypeError, ValueError):
            n = 0
        beats.append({"id": ev["id"], "节拍": n, "说明": str((row or {}).get("说明") or "").strip()})
    try:
        cache_path.write_text(
            json.dumps({"outline_hash": key, "beats": beats}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass
    return beats


def _parse_json(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def episode_target_text(beats: list[dict[str, Any]], episode_count: int) -> str:
    total = sum(b["节拍"] for b in beats)
    per = total / max(1, episode_count)
    return (
        f"大纲共 {total} 个节拍，{episode_count} 集平均每集约 {per:.1f} 个；"
        "每集的节拍数与平均数相差不超过 1。按节拍分，不按字数分：走路、靠近、看见这类过渡句再长也不算信息量。"
    )


def _assign_events(episodes: dict[int, str], events: list[dict[str, Any]]) -> dict[int, int]:
    """把大纲每一句对到它被分进的那一集：取句子开头一段文字，在各集叙事里找。"""
    plains = {n: _plain(body.split("【信息差】", 1)[0]) for n, body in episodes.items()}
    owner: dict[int, int] = {}
    for ev in events:
        text = _plain(ev["text"])
        probe = text[:12] if len(text) >= 12 else text
        if len(probe) < 4:
            continue
        hits = [n for n, body in plains.items() if probe in body]
        if hits:
            owner[ev["id"]] = hits[0]
    return owner


def balance_issues(
    episodes: dict[int, str],
    episode_count: int,
    *,
    events: list[dict[str, Any]],
    beats: list[dict[str, Any]],
) -> tuple[list[str], dict[int, int]]:
    """按节拍查各集信息量：每集节拍数与均值相差不超过 BEAT_TOLERANCE；字数只拦极端情况。"""
    by_id = {b["id"]: b for b in beats}
    owner = _assign_events(episodes, events)
    per_episode = {n: 0 for n in range(1, episode_count + 1)}
    names: dict[int, list[str]] = {n: [] for n in per_episode}
    for eid, n in owner.items():
        if n in per_episode and by_id[eid]["节拍"]:
            per_episode[n] += by_id[eid]["节拍"]
            names[n].append(by_id[eid]["说明"] or "一拍")
    total = sum(b["节拍"] for b in beats)
    matched = sum(per_episode.values())
    if not total or matched < total * 0.7:
        return [], per_episode
    mean = total / episode_count
    issues = []
    for n, count in per_episode.items():
        if count < mean - BEAT_TOLERANCE:
            donors = [m for m in (n - 1, n + 1) if m in per_episode and per_episode[m] > mean]
            hint = "；".join(
                f"E{m} 的{'最后' if m < n else '开头'}几拍（{'、'.join(names[m][-2:] if m < n else names[m][:2])}）"
                for m in donors
            ) or "相邻集的节拍"
            issues.append(f"E{n} 只有 {count} 个节拍（{'、'.join(names[n]) or '无'}），均值 {mean:.1f}；把 {hint} 挪进来")
        elif count > mean + BEAT_TOLERANCE:
            issues.append(
                f"E{n} 有 {count} 个节拍，均值 {mean:.1f}；把开头或结尾的一两拍（{'、'.join(names[n][:1] + names[n][-1:])}）挪到相邻集"
            )
    lengths = {n: _narrative_len(episodes[n]) for n in per_episode if n in episodes}
    mean_len = sum(lengths.values()) / max(1, len(lengths))
    for n, size in lengths.items():
        if size < mean_len * 0.5:
            issues.append(f"E{n} 叙事只有 {size} 字，不到均值 {mean_len:.0f} 字的一半")
        elif size > mean_len * 1.6:
            issues.append(f"E{n} 叙事 {size} 字，超过均值 {mean_len:.0f} 字的 1.6 倍")
    return issues, per_episode


def half_line_issues(episodes: dict[int, str], episode_count: int) -> list[str]:
    """台词半句切是受限手法：每 5 集最多 1 集（至少允许 1 集），且不能相邻。"""
    cut = [n for n in range(1, episode_count + 1) if n in episodes and _ends_half_line(episodes[n])]
    limit = max(1, episode_count // 5)
    issues = []
    if len(cut) > limit:
        issues.append(
            f"集尾台词半句切用了 {len(cut)} 集（E{'、E'.join(map(str, cut))}），最多 {limit} 集；"
            "其余集尾改成完整动作、完整说出的台词或人物现身"
        )
    adjacent = [f"E{a}/E{b}" for a, b in zip(cut, cut[1:]) if b == a + 1]
    if adjacent:
        issues.append(f"相邻两集都用台词半句切：{'、'.join(adjacent)}")
    return issues


def flatten_outline(outline: str) -> str:
    """去掉 outline 的分段，段尾钩子句后标 CUT_MARK。

    分段是按集写的，留着会让划分照段落一段切一集，密度无法平铺；段尾句是写好的钩子，标出来供优先切。
    """
    lines = [line.strip() for line in outline.splitlines()]
    title = [line for line in lines if line.startswith("#")]
    paragraphs = [line for line in lines if line and not line.startswith("#")]
    body = "".join(p + CUT_MARK for p in paragraphs[:-1]) + "".join(paragraphs[-1:])
    return "\n\n".join([*title, body]) if body else outline


def balanced_cuts(
    outline: str, episode_count: int, events: list[dict[str, Any]], beats: list[dict[str, Any]]
) -> tuple[str, str]:
    """按节拍均分出参考切点，返回（只在参考切点后标 CUT_MARK 的大纲，逐集参考起止和节拍）。

    照段落或字数切，会把过渡句写满的集也当成信息量够。切点取离 k/n 节拍数最近的句尾；
    同样接近时，优先段落结尾（写好的钩子），其次本身是一拍的句子，不切在过渡句后。
    """
    if len(events) < episode_count:
        return flatten_outline(outline), ""
    counts = [b["节拍"] for b in beats]
    total = sum(counts) or len(events)
    if not sum(counts):
        counts = [1] * len(events)
    per = total / episode_count
    ends, acc = [], 0
    for c in counts:
        acc += c
        ends.append(acc)
    cuts: list[int] = []
    for k in range(1, episode_count):
        target = k * per
        lo = (cuts[-1] + 1) if cuts else 0
        hi = len(events) - (episode_count - k) - 1
        options = range(lo, hi + 1)
        if not options:
            break

        def score(i: int) -> float:
            return abs(ends[i] - target) - (0.4 if events[i]["last"] else 0) - (0.2 if counts[i] else 0)

        cuts.append(min(options, key=score))
    cut_set = set(cuts)

    title = [line.strip() for line in outline.splitlines() if line.strip().startswith("#")]
    body = "".join(ev["text"] + (CUT_MARK if i in cut_set else "") for i, ev in enumerate(events))
    marked = "\n\n".join([*title, body])

    lines = []
    starts = [0] + [c + 1 for c in cuts]
    stops = cuts + [len(events) - 1]
    for n, (a, b) in enumerate(zip(starts, stops), 1):
        names = [beats[i]["说明"] for i in range(a, b + 1) if counts[i] and beats[i]["说明"]]
        lines.append(
            f"- E{n}（{sum(counts[a : b + 1])} 个节拍：{'、'.join(names) or '无'}）："
            f"从「{events[a]['text'][:20]}」到「{events[b]['text'][-24:]}」"
        )
    plan = (
        "下面是按节拍均分算好的参考切分，大纲里的「〔切点〕」就标在这些位置。"
        "为了让集尾落在合格的钩子上，每个切点可以前后挪一两句，但每集节拍数要保持在平均数 ±1 以内：\n"
        + "\n".join(lines)
    )
    return marked, plan


def build_division_worker_prompt(
    *,
    worldview: str,
    world_bible: str,
    character_bible: str,
    story_plan: str,
    outline: str,
    previous_output: str = "",
    feedback: str = "",
    episode_target: str = "",
) -> str:
    return render_prompt(
        WORKER_PROMPT,
        EPISODE_TARGET=episode_target,
        SHORT_DRAMA_SOCIAL_RULES=load_prompt("common/short_drama_social_rules.md").strip(),
        DRAMA_QUALITY_RULES=load_prompt("common/drama_quality_rules.md").strip(),
        FIDELITY_RULES=load_prompt("common/fidelity_rules.md").strip(),
        WORLDVIEW=worldview.strip() or "（无世界观原文）",
        WORLD_BIBLE=world_bible.strip() or "（无 world_bible）",
        CHARACTER_BIBLE=character_bible.strip() or "（无 character_bible）",
        STORY_PLAN=story_plan.strip() or "（无 story_plan）",
        OUTLINE=outline.strip() or "（无 outline）",
        PREVIOUS_OUTPUT=previous_output.strip() or "（无）",
        FEEDBACK=feedback.strip() or "（无）",
    )


def check_division_structure(
    text: str, episode_count: int = DEFAULT_EPISODE_COUNT
) -> list[str]:
    """程序化硬检查：恰好 E1-En，每集有完整【信息差】、不按正文/反转/钩子分条，台词半句切不超限。"""
    episodes = split_episodes(text)
    issues = episode_set_issues(episodes, episode_count)
    for n in range(1, episode_count + 1):
        body = episodes.get(n)
        if body is None:
            continue
        if "【信息差】" not in body:
            issues.append(f"E{n} 缺少【信息差】字段")
        else:
            missing = [item for item in INFO_GAP_ITEMS if item not in body]
            if missing:
                issues.append(f"E{n} 的【信息差】缺少：{'、'.join(missing)}")
        forbidden = [f for f in FORBIDDEN_FIELDS if f in body]
        if forbidden:
            issues.append(f"E{n} 不得按正文/反转/钩子分条，出现了：{'、'.join(forbidden)}")
    issues.extend(half_line_issues(episodes, episode_count))
    return issues


def run_division(
    workspace_dir: str | Path,
    *,
    worldview: str = "",
    model: str = DEFAULT_DIVISION_MODEL,
    judge_model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.1,
    judge_temperature: float = 0.2,
    max_retries: int = DEFAULT_MAX_JUDGE_RETRIES,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> Path:
    """读 world_bible + character_bible + story_plan + outline → 逐集划分 → Judge 面板迭代 → 落盘。

    全部轮次都未通过时，保留结构合格且得分最高的一稿。
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    input_paths = {
        name: workspace / name
        for name in (
            CHARACTER_BIBLE_FILENAME,
            STORY_PLAN_FILENAME,
            OUTLINE_FILENAME,
        )
    }
    missing = [str(p) for p in input_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少输入文件: {', '.join(missing)}")
    texts = {name: p.read_text(encoding="utf-8") for name, p in input_paths.items()}
    world_bible = load_world_bible(workspace)
    out_path = workspace / DIVISION_FILENAME

    reversal_skill = load_skill(REVERSAL_SKILL_PATH)
    hook_skill = load_skill(HOOK_SKILL_PATH)
    from modules.m06b_backstory import split_events

    events = split_events(texts[OUTLINE_FILENAME])
    beats = count_beats(texts[OUTLINE_FILENAME], events, workspace=workspace, model=model)
    outline, cut_plan = balanced_cuts(texts[OUTLINE_FILENAME], episode_count, events, beats)
    source = f"### 批次大纲 {OUTLINE_FILENAME}\n{outline.strip()}"

    episode_target = episode_target_text(beats, episode_count)
    if cut_plan:
        episode_target += "\n" + cut_plan + "\n"
    previous = ""
    feedback = ""
    best: dict[str, Any] | None = None
    final: dict[str, Any] | None = None

    attempts = max(1, int(max_retries))
    for round_idx in range(attempts):
        worker_prompt = scope_text(build_division_worker_prompt(
            worldview=worldview,
            world_bible=world_bible,
            character_bible=texts[CHARACTER_BIBLE_FILENAME],
            story_plan=texts[STORY_PLAN_FILENAME],
            outline=outline,
            previous_output=previous,
            feedback=feedback,
            episode_target=episode_target,
        ), episode_count)
        raw = call_llm(worker_prompt, model, temperature, tag="division")
        body = normalize_markdown(raw, f"division_E1-E{episode_count}").replace(CUT_MARK, "")
        previous = body

        structure_issues = check_division_structure(body, episode_count)
        if structure_issues:
            # 结构不合格时不调用 Judge，直接把硬检查问题作为反馈
            verdict: dict[str, Any] = {
                "done": False,
                "score": 0,
                "feedback": "结构检查未通过：" + "；".join(structure_issues),
            }
        else:
            verdict = run_judge_panel(
                stage=STAGE_DIVISION,
                general_prompt=GENERAL_JUDGE_PROMPT,
                source=source,
                output=body,
                reversal_skill=reversal_skill,
                hook_skill=hook_skill,
                model=judge_model,
                temperature=judge_temperature,
                episode_count=episode_count,
            )
        # 字数均衡不作为结构硬伤：照常让 Judge 打分，但不均衡的一轮不能通过。
        balance, beat_counts = (
            ([], {})
            if structure_issues
            else balance_issues(split_episodes(body), episode_count, events=events, beats=beats)
        )
        if balance:
            verdict["done"] = False
            verdict["feedback"] = (
                str(verdict.get("feedback") or "") + "\n\n各集信息量不均：\n" + "\n".join(f"- {x}" for x in balance)
            ).strip()
        logger.info(
            "division judge round=%s done=%s score=%s structure_issues=%s balance_issues=%s",
            round_idx + 1,
            verdict["done"],
            verdict["score"],
            len(structure_issues),
            len(balance),
        )
        candidate = {
            "round": round_idx + 1,
            "body": body,
            "verdict": verdict,
            "structure_issues": structure_issues,
            "balance_issues": balance,
            "beat_counts": beat_counts,
        }
        if best is None or (not structure_issues, -len(balance), verdict["score"]) > (
            not best["structure_issues"],
            -len(best["balance_issues"]),
            best["verdict"]["score"],
        ):
            best = candidate
        if verdict["done"] and verdict["score"] > JUDGE_PASS_SCORE:
            final = candidate
            break
        feedback = verdict["feedback"]

    chosen = final or best
    assert chosen is not None
    out_path.write_text(chosen["body"], encoding="utf-8")
    meta_path = workspace / "division_judge.json"
    try:
        meta_path.write_text(
            json.dumps(
                {
                    **chosen["verdict"],
                    "structure_issues": chosen["structure_issues"],
                    "balance_issues": chosen["balance_issues"],
                    "episode_beats": [chosen["beat_counts"].get(n, 0) for n in range(1, episode_count + 1)],
                    "episode_lengths": [
                        _narrative_len(b) for _, b in sorted(split_episodes(chosen["body"]).items())
                    ],
                    "chosen_round": chosen["round"],
                    "passed": final is not None,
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
