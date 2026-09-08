"""按故事弧评估「正文/反转/钩子」多集大纲（默认 E1–E10 一起评）。

用法示例：
  python -m pinggu.evaluate_outline --genre 甜宠
  python -m pinggu.evaluate_outline --genre 甜宠 --out pinggu/eval_results.json
  python -m pinggu.evaluate_outline --from 1 --to 10 --genre 甜宠+悬疑
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .evaluator_engine import EvaluatorEngine
from .rubric_loader import RubricLoader

# 跨集故事弧默认 Rubric：关注承接、分层信息、隐藏动机、反转加压、权力重排
DEFAULT_ARC_RUBRICS = [
    "hook_inheritance_micro_arc",
    "layered_character_information_gap",
    "hidden_motive_psychological_probe",
    "uncertainty_grows_with_reversal",
    "reversal_reorders_power",
    "relationship_boundary_cliffhanger",
]


def parse_outline(text: str) -> dict[int, str]:
    """解析「第N集 + 正文/反转/钩子」大纲为 {集号: 切片文本}。"""
    pattern = re.compile(
        r"第\s*(\d+)\s*集\s*\n(.*?)(?=\n第\s*\d+\s*集\s*\n|\Z)",
        re.DOTALL,
    )
    episodes: dict[int, str] = {}
    for match in pattern.finditer(text.strip() + "\n"):
        ep = int(match.group(1))
        body = match.group(2).strip()
        episodes[ep] = f"第{ep}集\n{body}"
    if not episodes:
        raise ValueError("未能解析出任何集；请确认格式为「第N集」+ 正文/反转/钩子")
    return episodes


def format_arc_slice(
    episodes: dict[int, str],
    *,
    start: int | None = None,
    end: int | None = None,
) -> tuple[str, str, list[int]]:
    """把连续多集拼成一个评估单元文本。"""
    ids = sorted(episodes)
    lo = start if start is not None else ids[0]
    hi = end if end is not None else ids[-1]
    selected = [ep for ep in ids if lo <= ep <= hi]
    if not selected:
        raise ValueError(f"范围内无集可评：{lo}-{hi}")
    missing = [ep for ep in range(selected[0], selected[-1] + 1) if ep not in episodes]
    if missing:
        raise KeyError(f"大纲缺少连续集：{missing}")

    parts = [episodes[ep] for ep in selected]
    unit_label = f"E{selected[0]}-E{selected[-1]}"
    return unit_label, "\n\n".join(parts), selected


def arc_rubrics(
    loader: RubricLoader,
    rule_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    return loader.get_many(rule_ids or DEFAULT_ARC_RUBRICS)


def evaluate_arc(
    episodes: dict[int, str],
    *,
    script_genre: str,
    start: int | None = None,
    end: int | None = None,
    rule_ids: list[str] | None = None,
    model: str = "deepseek-r1",
) -> dict[str, Any]:
    """对连续多集做一次整体弧评估。"""
    unit_label, script, selected = format_arc_slice(
        episodes, start=start, end=end
    )
    loader = RubricLoader()
    engine = EvaluatorEngine(model=model)
    rubrics = arc_rubrics(loader, rule_ids)
    verdict = engine.evaluate(
        script,
        rubrics,
        script_genre=script_genre,
        unit_label=unit_label,
    )
    return {
        "unit_label": unit_label,
        "script_genre": script_genre.strip(),
        "episode_range": selected,
        "rubric_ids": [r["rule_id"] for r in rubrics],
        "result": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按故事弧评估多集大纲（默认整段一起评）")
    parser.add_argument(
        "--outline",
        type=Path,
        default=("/data/flux/zhangruizhi/agentx_v3_publish/pinggu/gpt_gen/sample_outline_20_纯爱_gpt.txt"),
        help="大纲文本路径",
    )
    parser.add_argument("--from", dest="start", type=int, default=None, help="起始集")
    parser.add_argument("--to", dest="end", type=int, default=None, help="结束集")
    parser.add_argument(
        "--rubrics",
        default=",".join(DEFAULT_ARC_RUBRICS),
        help="逗号分隔的 rule_id，默认 6 条跨集规则",
    )
    parser.add_argument(
        "--genre",
        dest="script_genre",
        default="甜宠",
        help="剧本类型（权威前提，默认甜宠；可用 甜宠+悬疑 等）",
    )
    parser.add_argument("--model", default="deepseek-r1")
    parser.add_argument("--out", type=Path, default=None, help="结果 JSON 输出路径")
    args = parser.parse_args(argv)

    text = args.outline.read_text(encoding="utf-8")# 把这个大纲文本读取出来
    episodes = parse_outline(text)# 把这个大纲文本解析成{集号: 切片文本}
    rule_ids = [x.strip() for x in args.rubrics.split(",") if x.strip()]# ['hook_inheritance_micro_arc', 'layered_character_information_gap', 'hidden_motive_psychological_probe', 'uncertainty_grows_with_reversal','reversal_reorders_power', 'relationship_boundary_cliffhanger']

    #print(rule_ids)

    result = evaluate_arc(
        episodes,
        script_genre=args.script_genre,
        start=args.start,
        end=args.end,
        rule_ids=rule_ids,
        model=args.model,
    )
    print(result)

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        print(f"已写入 {args.out}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# python -m pinggu.single.evaluate_outline --from 1 --to 10 --genre 纯爱