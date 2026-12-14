"""模块 7/8 共用的 Judge 面板：总体/忠实度 Judge + 分集语义维度 Judge（反转/钩子/分工/密度/人物）。"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modules.m01_plan import DEFAULT_EPISODE_JUDGE_MODEL
from prompt_loader import load_prompt, render_prompt

logger = logging.getLogger(__name__)

JUDGE_PASS_SCORE = 85

SKILL_DIR = Path(__file__).resolve().parent.parent
HOOK_SKILL_PATH = SKILL_DIR / "hook_SKILL.md"
REVERSAL_SKILL_PATH = SKILL_DIR / "reversal_SKILL.md"

DIMENSION_JUDGE_PROMPT = "judges/episode_dimension_judge.md"
DIMENSION_PROMPT_DIR = "judges/episode_dimensions"

STAGE_DIVISION = "division"
STAGE_EPISODE = "episode"
STAGE_STEP_NAMES = {
    STAGE_DIVISION: "E1-E10 逐集内容划分",
    STAGE_EPISODE: "E1-E10 逐集详细大纲撰写",
}


def scope_text(text: str, episode_count: int) -> str:
    """prompt 按 10 集一批写成；其它集数时把批次说法换成实际集数，10 集时原样返回。"""
    n = int(episode_count)
    if n == 10:
        return text
    for old, new in (
        ("E1-E10", f"E1-E{n}"),
        ("E1–E10", f"E1–E{n}"),
        ("共 10 集", f"共 {n} 集"),
        ("第 10 集（本批末集）", f"第 {n} 集（本批末集）"),
        ("十集", f"{n}集"),
    ):
        text = text.replace(old, new)
    return text


@dataclass(frozen=True)
class DimensionSpec:
    key: str
    title: str
    skill_kind: str = ""


DIMENSION_SPECS: tuple[DimensionSpec, ...] = (
    DimensionSpec("reversal", "反转 Judge", "reversal"),
    DimensionSpec("hook", "钩子 Judge", "hook"),
    DimensionSpec("separation", "正文分工 Judge"),
    DimensionSpec("pacing", "冲突与情绪密度 Judge"),
    DimensionSpec("character_agency", "人物动机与关系对抗 Judge"),
)

# 划分表没有【正文】【反转】【钩子】字段，不跑「正文分工」维度
STAGE_DIMENSIONS = {
    STAGE_DIVISION: ("reversal", "hook", "pacing", "character_agency"),
    STAGE_EPISODE: ("reversal", "hook", "separation", "pacing", "character_agency"),
}

READING_METHOD = {
    STAGE_DIVISION: "必须逐集通读该集叙事正文与【信息差】字段",
    STAGE_EPISODE: (
        "必须逐集阅读【正文】后再看标注，不能因为存在类型名、ID、“S级”或"
        "“下一集必须承接”字样就判合格。"
    ),
}

_DEFAULT_AUDIT_INSTRUCTION = (
    "episode_audits 必须逐集填写本维度的正文证据、标注证据和 pass/fail，不能只给批次级印象。"
)
_DEFAULT_AUDIT_EXAMPLE = (
    '"episode_audits": {"1": {"body_evidence": "正文定位", '
    '"label_evidence": "标注定位", "verdict": "pass"}},'
)
AUDIT_INSTRUCTION: dict[tuple[str, str], str] = {
    ("reversal", STAGE_DIVISION): (
        "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
        "setup_A（叙事中的旧判断依据）、fact_B（可验证翻转事实）、"
        "consequence_C（即时局面改变）、deletion_test（删掉后能否按原计划继续）、"
        "verdict（pass/fail）。证据一律定位到叙事正文，不要要求【反转】字段。"
    ),
    ("reversal", STAGE_EPISODE): (
        "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
        "setup_A（正文中的旧判断依据）、fact_B（可验证翻转事实）、"
        "consequence_C（即时局面改变）、deletion_test（删掉后能否按原计划继续）、"
        "verdict（pass/fail）。"
    ),
    ("hook", STAGE_DIVISION): (
        "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
        "trigger（叙事末尾已发生的动作/台词/可见结果）、unresolved（对象与具体卡点）、"
        "compulsory_action（下一集首个强制动作）、cutoff（本集切断位置）、"
        "verdict（pass/fail）。证据一律定位到叙事正文，不要要求【钩子】字段。"
    ),
    ("hook", STAGE_EPISODE): (
        "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
        "trigger（正文已发生的动作/台词/可见结果）、unresolved（对象与具体卡点）、"
        "compulsory_action（下一集首个强制动作）、cutoff（正文切断位置）、"
        "verdict（pass/fail）。"
    ),
    ("pacing", STAGE_DIVISION): (
        "episode_audits 必须逐集填写：atomic_beats（原子节拍数估计）、"
        "state_changes（有效状态变化及类型）、prep_only（是否准备独占集 true/false）、"
        "merged_enough（素材是否够密 true/false）、verdict（pass/fail）。"
    ),
    ("pacing", STAGE_DIVISION + "_pacing"): (
        "episode_audits 必须逐集填写：atomic_beats（原子节拍数估计）、"
        "state_changes（有效状态变化及类型，铺垫集可写「施压」）、verdict（pass/fail）。"
    ),
    ("pacing", STAGE_EPISODE): (
        "episode_audits 必须逐集填写：body_chars（正文汉字约数）、"
        "sentences（句数）、micro_turns（微转折数）、"
        "main_reversal（是否仅1个主反转）、state_changes（有效状态变化）、"
        "verdict（pass/fail）。"
    ),
}
_REVERSAL_EXAMPLE = (
    '"episode_audits": {"1": {"skill_type": "真相与阴谋揭露", '
    '"setup_A": "正文事实定位", "fact_B": "正文事实定位", '
    '"consequence_C": "正文事实定位", "deletion_test": "不能继续原计划", '
    '"verdict": "pass"}},'
)
_HOOK_EXAMPLE = (
    '"episode_audits": {"1": {"skill_type": "危机与对抗", '
    '"trigger": "正文事实定位", "unresolved": "对象与卡点", '
    '"compulsory_action": "下一集首动作", "cutoff": "末尾动作/台词", '
    '"verdict": "pass"}},'
)
AUDIT_EXAMPLE: dict[tuple[str, str], str] = {
    ("reversal", STAGE_DIVISION): _REVERSAL_EXAMPLE,
    ("reversal", STAGE_EPISODE): _REVERSAL_EXAMPLE,
    ("hook", STAGE_DIVISION): _HOOK_EXAMPLE,
    ("hook", STAGE_EPISODE): _HOOK_EXAMPLE,
    ("pacing", STAGE_DIVISION): (
        '"episode_audits": {"1": {"atomic_beats": 5, '
        '"state_changes": "资源+认知", "prep_only": false, '
        '"merged_enough": true, "verdict": "pass"}},'
    ),
    ("pacing", STAGE_DIVISION + "_pacing"): (
        '"episode_audits": {"1": {"atomic_beats": 5, '
        '"state_changes": "施压+认知", "verdict": "pass"}},'
    ),
    ("pacing", STAGE_EPISODE): (
        '"episode_audits": {"1": {"body_chars": 185, "sentences": 5, '
        '"micro_turns": 3, "main_reversal": true, '
        '"state_changes": "资源+目标", "verdict": "pass"}},'
    ),
}


def load_skill(path: Path) -> str:
    """读取 SKILL 文件并去掉 YAML front matter。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少 SKILL 文件：{path}")
    text = path.read_text(encoding="utf-8")
    return re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.S).strip()


def split_episodes(text: str) -> dict[int, str]:
    """按 `## En` 标题切分，返回 {集数: 该集内容}；重复集号只保留首次。"""
    matches = list(re.finditer(r"^##\s*E(\d+)(?!\d)[^\n]*$", text or "", re.M))
    episodes: dict[int, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        episodes.setdefault(int(m.group(1)), text[m.end() : end])
    return episodes


def episode_set_issues(episodes: dict[int, str], episode_count: int) -> list[str]:
    expected = list(range(1, episode_count + 1))
    if sorted(episodes) == expected:
        return []
    found = "、".join(f"E{n}" for n in sorted(episodes)) or "无"
    return [f"集数必须恰好为 E1-E{episode_count}，当前为：{found}"]


def call_llm(prompt: str, model: str, temperature: float, *, tag: str) -> str:
    from utils import code_lab

    try:
        _, text = code_lab(prompt, model=model, temperature=temperature)
        return (text or "").strip()
    except Exception as exc:
        logger.warning("%s LLM failed: %s", tag, type(exc).__name__)
        return ""


def normalize_markdown(body: str, title: str) -> str:
    text = (body or "").strip()
    if not text:
        return f"# {title}\n\n生成失败：模型返回为空。"
    if not text.lstrip().startswith("#") or text.lstrip().startswith("##"):
        return f"# {title}\n\n{text}"
    return text


def _parse_json(text: str) -> dict[str, Any]:
    from utils import extract_json_from_advice_file

    try:
        data = extract_json_from_advice_file(text or "")
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def _safe_score(value: Any) -> int:
    try:
        return max(0, min(100, int(value)))
    except (TypeError, ValueError):
        return 0


def _clean_fixes(raw: Any) -> dict[int, str]:
    if not isinstance(raw, dict):
        return {}
    fixes: dict[int, str] = {}
    for key, value in raw.items():
        text = str(value or "").strip()
        if str(key).strip().isdigit() and text:
            fixes[int(str(key).strip())] = text
    return fixes


def evaluate_general(
    prompt_file: str,
    *,
    source: str,
    output: str,
    model: str,
    temperature: float,
    episode_count: int = 10,
) -> dict[str, Any]:
    """总体/忠实度 Judge：fidelity_ok=false 时强制不通过。"""
    prompt = scope_text(
        render_prompt(
            prompt_file,
            SOURCE=source.strip() or "（无源材料）",
            OUTPUT=output.strip() or "（无产出）",
        ),
        episode_count,
    )
    data = _parse_json(call_llm(prompt, model, temperature, tag="general judge"))
    if "done" not in data:
        return {
            "done": False,
            "score": 0,
            "feedback": "判断 Agent 返回格式异常，请继续完善产出。",
            "summary": "",
            "fidelity_ok": False,
            "fidelity_issues": [],
            "episode_fixes": {},
        }
    feedback = str(data.get("feedback", "") or "").strip()
    done = bool(data.get("done"))
    issues = data.get("fidelity_issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    fidelity_ok = data.get("fidelity_ok") is not False
    if not fidelity_ok:
        issue_text = "；".join(str(i) for i in issues) if issues else "产出与源文件不一致"
        done = False
        feedback = f"忠实度未通过：{issue_text}。{feedback}"
    return {
        "done": done,
        "score": _safe_score(data.get("score", 0)),
        "feedback": feedback,
        "summary": str(data.get("summary", "") or "").strip(),
        "fidelity_ok": fidelity_ok,
        "fidelity_issues": [str(i) for i in issues],
        "episode_fixes": _clean_fixes(data.get("episode_fixes")),
    }


def evaluate_dimension(
    spec: DimensionSpec,
    *,
    stage: str,
    output: str,
    skill_content: str,
    model: str,
    temperature: float,
    episode_count: int = 10,
) -> dict[str, Any]:
    """单维度语义 Judge：有 episode_fixes 即不通过，分数封顶 JUDGE_PASS_SCORE。"""
    skill_block = (
        f"\n## 对应写作 Skill（本 Judge 的权威判据）\n{skill_content}\n"
        if skill_content.strip()
        else ""
    )
    pacing = stage == STAGE_DIVISION and os.environ.get("DIVISION_PACING") == "1"
    suffix = "_pacing" if pacing else ""
    audit_key = (spec.key, stage + suffix)
    prompt = render_prompt(
        DIMENSION_JUDGE_PROMPT,
        SELF_SPEC_TITLE=spec.title,
        STEP_NAME=STAGE_STEP_NAMES[stage],
        STAGE_NOTE=render_prompt(f"{DIMENSION_PROMPT_DIR}/stage_{stage}{suffix}.md").strip(),
        SELF_SPEC_CRITERIA=load_prompt(f"{DIMENSION_PROMPT_DIR}/{spec.key}.md").strip(),
        READING_METHOD=READING_METHOD[stage],
        AUDIT_INSTRUCTION=AUDIT_INSTRUCTION.get(
            audit_key, AUDIT_INSTRUCTION.get((spec.key, stage), _DEFAULT_AUDIT_INSTRUCTION)
        ),
        REVISION_RULES=load_prompt(f"{DIMENSION_PROMPT_DIR}/revision_{stage}{suffix}.md").strip(),
        SKILL_BLOCK=skill_block,
        OUTPUT=output.strip() or "（无产出）",
        AUDIT_EXAMPLE=AUDIT_EXAMPLE.get(
            audit_key, AUDIT_EXAMPLE.get((spec.key, stage), _DEFAULT_AUDIT_EXAMPLE)
        ),
    )
    prompt = scope_text(prompt, episode_count)
    data = _parse_json(call_llm(prompt, model, temperature, tag=spec.title))
    if "done" not in data:
        return {
            "done": False,
            "score": 0,
            "feedback": f"{spec.title} 返回格式异常，无法确认本维度合格。",
            "episode_fixes": {},
        }
    fixes = _clean_fixes(data.get("episode_fixes"))
    score = _safe_score(data.get("score", 0))
    done = bool(data.get("done"))
    if fixes:
        done = False
        score = min(score, JUDGE_PASS_SCORE)
    return {
        "done": done,
        "score": score,
        "feedback": str(data.get("feedback", "") or "").strip(),
        "episode_fixes": fixes,
    }


def _merge_verdicts(
    base: dict[str, Any], dimensions: list[tuple[DimensionSpec, dict[str, Any]]]
) -> dict[str, Any]:
    """全部 Judge 都通过且分数 > JUDGE_PASS_SCORE 才算通过；分数取最低分，修订意见按集合并。"""
    combined_fixes: dict[int, list[str]] = {
        ep: [f"【总体/忠实度 Judge】{text}"] for ep, text in base["episode_fixes"].items()
    }
    scores = [base["score"]]
    all_done = base["done"] and base["score"] > JUDGE_PASS_SCORE
    failed_feedback: list[str] = []
    breakdown: dict[str, dict[str, Any]] = {
        "general": {
            "title": "总体/忠实度 Judge",
            "done": base["done"],
            "score": base["score"],
            "feedback": base["feedback"],
        }
    }
    for spec, verdict in dimensions:
        score = verdict["score"]
        fixes = verdict["episode_fixes"]
        dimension_done = verdict["done"] and score > JUDGE_PASS_SCORE and not fixes
        scores.append(score)
        all_done = all_done and dimension_done
        breakdown[spec.key] = {
            "title": spec.title,
            "done": dimension_done,
            "score": score,
            "feedback": verdict["feedback"],
        }
        for ep, text in fixes.items():
            combined_fixes.setdefault(ep, []).append(f"【{spec.title}】{text}")
        if not dimension_done:
            failed_feedback.append(f"【{spec.title}】{verdict['feedback'] or '本维度未通过'}")

    feedback_parts: list[str] = []
    if combined_fixes:
        guide = "\n".join(
            f"E{ep}：{' '.join(parts)}" for ep, parts in sorted(combined_fixes.items())
        )
        feedback_parts.append(f"【分集修订指引】\n{guide}")
    if not base["done"] and base["feedback"]:
        feedback_parts.append(f"【总体/忠实度 Judge】{base['feedback']}")
    feedback_parts.extend(failed_feedback)
    feedback = "\n\n".join(feedback_parts) or base["feedback"]

    return {
        "done": all_done,
        "score": min(scores),
        "feedback": feedback,
        "summary": base["summary"],
        "fidelity_ok": base["fidelity_ok"],
        "fidelity_issues": base["fidelity_issues"],
        "episode_fixes": {
            str(ep): " ".join(parts) for ep, parts in sorted(combined_fixes.items())
        },
        "judge_breakdown": breakdown,
    }


def run_judge_panel(
    *,
    stage: str,
    general_prompt: str,
    source: str,
    output: str,
    reversal_skill: str,
    hook_skill: str,
    model: str = DEFAULT_EPISODE_JUDGE_MODEL,
    temperature: float = 0.2,
    episode_count: int = 10,
) -> dict[str, Any]:
    """并发调用总体 Judge 与本阶段的全部维度 Judge，合并为一个 verdict。"""
    skills = {"reversal": reversal_skill, "hook": hook_skill}
    specs = [s for s in DIMENSION_SPECS if s.key in STAGE_DIMENSIONS[stage]]
    with ThreadPoolExecutor(max_workers=len(specs) + 1) as pool:
        base_future = pool.submit(
            evaluate_general,
            general_prompt,
            source=source,
            output=output,
            model=model,
            temperature=temperature,
            episode_count=episode_count,
        )
        dim_futures = [
            (
                spec,
                pool.submit(
                    evaluate_dimension,
                    spec,
                    stage=stage,
                    output=output,
                    skill_content=skills.get(spec.skill_kind, ""),
                    model=model,
                    temperature=temperature,
                    episode_count=episode_count,
                ),
            )
            for spec in specs
        ]
        base = base_future.result()
        dimensions = [(spec, future.result()) for spec, future in dim_futures]

    logger.info(
        "%s judge general done=%s score=%s", stage, base["done"], base["score"]
    )
    for spec, verdict in dimensions:
        logger.info(
            "%s judge %s done=%s score=%s fixes=%s",
            stage,
            spec.key,
            verdict["done"],
            verdict["score"],
            len(verdict["episode_fixes"]),
        )
    return _merge_verdicts(base, dimensions)
