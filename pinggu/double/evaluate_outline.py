"""双大纲对比评估：同一集数范围、同一 Rubric，对 A/B 两稿成对打分并判定胜负。

用法示例：
  python -m pinggu.double.evaluate_outline \\
    --outline-a pinggu/gpt_gen/sample_outline_20_纯爱_gpt.txt \\
    --outline-b pinggu/gpt_gen/sample_gemini_20_纯爱.txt \\
    --from 11 --to 20 --genre 纯爱

  python -m pinggu.double.evaluate_outline \\
    --outline-a path/a.txt --outline-b path/b.txt \\
    --label-a gpt --label-b gemini --genre 甜宠 --out pinggu/dual_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pinggu.single.evaluate_outline import (
    DEFAULT_ARC_RUBRICS,
    arc_rubrics,
    format_arc_slice,
    parse_outline,
)
from pinggu.single.rubric_loader import RubricLoader

from .evaluator_engine import DualEvaluatorEngine


def evaluate_arc_pair(
    episodes_a: dict[int, str],
    episodes_b: dict[int, str],
    *,
    script_genre: str,
    start: int | None = None,
    end: int | None = None,
    rule_ids: list[str] | None = None,
    model: str = "deepseek-r1",
    label_a: str = "A",
    label_b: str = "B",
    swap_order: bool = True,
    use_cache: bool = True,
) -> dict[str, Any]:
    """对两份连续多集大纲做整体弧对比评估（默认 AB/BA 换序各一轮）。"""
    unit_a, script_a, selected_a = format_arc_slice(
        episodes_a, start=start, end=end
    )
    unit_b, script_b, selected_b = format_arc_slice(
        episodes_b, start=start, end=end
    )
    if selected_a != selected_b:
        raise ValueError(
            f"A/B 选出的集号不一致：A={selected_a} B={selected_b}；"
            "请保证两份大纲在 --from/--to 范围内集号对齐"
        )

    loader = RubricLoader()
    engine = DualEvaluatorEngine(
        model=model, swap_order=swap_order, use_cache=use_cache
    )
    rubrics = arc_rubrics(loader, rule_ids)
    verdict = engine.evaluate(
        script_a,
        script_b,
        rubrics,
        script_genre=script_genre,
        unit_label=unit_a,
        label_a=label_a,
        label_b=label_b,
        swap_order=swap_order,
    )
    return {
        "unit_label": unit_a,
        "script_genre": script_genre.strip(),
        "episode_range": selected_a,
        "label_a": label_a,
        "label_b": label_b,
        "swap_order": swap_order,
        "rubric_ids": [r["rule_id"] for r in rubrics],
        "result": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="双大纲对比评估（同一 Rubric 下判定 A/B 胜负）"
    )
    default_a = (
        "/data/flux/zhangruizhi/agentx_v3_publish/pinggu/gpt_gen/"
        "sample_outline_20_纯爱_gpt.txt"
    )
    default_b = (
        "/data/flux/zhangruizhi/agentx_v3_publish/pinggu/gpt_gen/"
        "sample_gemini_20_纯爱.txt"
    )
    parser.add_argument("--outline-a", type=Path, default=default_a, help="大纲 A 路径")
    parser.add_argument("--outline-b", type=Path, default=default_b, help="大纲 B 路径")
    parser.add_argument("--label-a", default="gpt", help="大纲 A 显示标签")
    parser.add_argument("--label-b", default="gemini", help="大纲 B 显示标签")
    parser.add_argument("--from", dest="start", type=int, default=None, help="起始集")
    parser.add_argument("--to", dest="end", type=int, default=None, help="结束集")
    parser.add_argument(
        "--rubrics",
        default=",".join(DEFAULT_ARC_RUBRICS),
        help="逗号分隔的 rule_id，默认与单评分相同的 6 条跨集规则",
    )
    parser.add_argument(
        "--genre",
        dest="script_genre",
        default="纯爱",
        help="剧本类型（权威前提）",
    )
    parser.add_argument("--model", default="deepseek-r1")
    parser.add_argument(
        "--no-swap-order",
        action="store_true",
        help="只跑一轮（A 在前）；默认会再跑一轮 B 在前并合并，用于消除位置偏差",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="跳过 LLM 缓存（若此前命中截断坏缓存可用此强制重拉）",
    )
    parser.add_argument("--out", type=Path, default=None, help="结果 JSON 输出路径")
    args = parser.parse_args(argv)

    text_a = args.outline_a.read_text(encoding="utf-8")
    text_b = args.outline_b.read_text(encoding="utf-8")
    episodes_a = parse_outline(text_a)
    episodes_b = parse_outline(text_b)
    rule_ids = [x.strip() for x in args.rubrics.split(",") if x.strip()]

    result = evaluate_arc_pair(
        episodes_a,
        episodes_b,
        script_genre=args.script_genre,
        start=args.start,
        end=args.end,
        rule_ids=rule_ids,
        model=args.model,
        label_a=args.label_a,
        label_b=args.label_b,
        swap_order=not args.no_swap_order,
        use_cache=not args.no_cache,
    )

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


# python -m pinggu.double.evaluate_outline --from 11 --to 20 --genre 纯爱
