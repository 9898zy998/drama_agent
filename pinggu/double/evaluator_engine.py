from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent.parent


def _ensure_project_root_on_path() -> None:
    root = str(_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _call_llm(*args: Any, **kwargs: Any) -> tuple[str | None, str]:
    _ensure_project_root_on_path()
    from utils import code_lab

    return code_lab(*args, **kwargs)


def _looks_truncated_json(text: str) -> bool:
    """粗判模型输出是否在 JSON 中途被截断。"""
    if not isinstance(text, str) or not text.strip():
        return True
    stripped = text.strip()
    if "```" in stripped:
        fenced = re.findall(
            r"```(?:json)?\s*(.*?)```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fenced:
            stripped = fenced[0].strip()
        elif stripped.lstrip().startswith("```"):
            # 开了 fence 但没闭合，多半截断
            return True
    if not stripped.lstrip().startswith("{"):
        return False
    body = stripped[stripped.find("{") :]
    if not body.rstrip().endswith("}"):
        return True
    depth = 0
    in_str = False
    escape = False
    for ch in body:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0 or in_str


def _extract_json(text: str) -> dict[str, Any]:
    """优先本地解析严格 JSON；失败再回退到项目 utils。"""
    if not isinstance(text, str) or not text.strip():
        return {}

    stripped = text.strip()
    candidates = [stripped]
    if "```" in stripped:
        candidates.extend(
            match.group(1).strip()
            for match in re.finditer(
                r"```(?:json)?\s*(.*?)```",
                stripped,
                flags=re.IGNORECASE | re.DOTALL,
            )
        )

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    # 明显截断时不要走 json_repair：既慢又容易修出缺字段的残对象
    if _looks_truncated_json(text):
        logger.warning("Dual Evaluator 原始输出疑似截断，跳过 json_repair")
        return {}

    try:
        _ensure_project_root_on_path()
        from utils import extract_json_from_advice_file

        return extract_json_from_advice_file(text)
    except Exception:
        logger.exception("回退解析 Dual Evaluator JSON 失败")
        return {}


def _invalidate_llm_cache(
    prompt: str,
    *,
    model: str,
    temperature: float,
    think_tokens: int,
) -> None:
    """删除对应 prompt 的坏缓存，避免反复命中截断/残缺结果。"""
    try:
        _ensure_project_root_on_path()
        from utils import _cache_key, _get_cache

        key = _cache_key(prompt, model, float(temperature), think_tokens, False)
        deleted = _get_cache().delete(key)
        logger.warning(
            "已清除 Dual Evaluator 坏缓存 key=%s deleted=%s", key[:12], bool(deleted)
        )
    except Exception:
        logger.exception("清除 Dual Evaluator 坏缓存失败")


DEFAULT_FAIL_SCORE = 2
DEFAULT_THINK_TOKENS = 128

DUAL_ARC_EVALUATOR_PROMPT_TEMPLATE = """你是一名严格的短剧故事弧**双稿对比**评审官。请把两份多集大纲视为**同一连续叙事单元的两个候选版本**，按相同 Rubric 做成对比较，不要按单集孤立打分，也不要引入 Rubric 之外的审美偏好。

## 评估单元
{unit_label}

## 剧本类型
{script_genre}
- 所有与类型相关的 Rubric 必须以该类型的核心期待为准。
- **禁止**根据大纲表面戏份自行改判为其他类型。
- 若钩子情绪焦点与给定剧本类型错位，即使场面刺激也必须按该 Rubric 的 `1_fail` 低分处理。

## 大纲 A（标签={label_a}）
{script_a}

## 大纲 B（标签={label_b}）
{script_b}

## 待评估 Rubric Schema（共 {rubric_count} 条）
{rubrics_json}

## 双稿对比原则
1. **同一标尺**：A、B 必须用同一套 anchors 独立打分（整数 1–5），再决定该条 Rubric 的胜负。
2. **禁止单集苛责**：某一集只呈现一方动作、下一集才出现对方回应/反制，这是合法的跨集动作链。
3. **必须跨集举证**：每条评分都要看相邻集甚至整段弧的承接；证据须点名集号，格式如「E2→E3：…」。
4. **分数与 verdict**：
   - 明显符合 `1_fail` → 1–2 分，verdict=`FAIL`
   - 明显符合 `5_pass` → 4–5 分，verdict=`PASS`
   - 介于两者 → 3 分，verdict=`PARTIAL`
5. **胜负判定 `winner`**（针对该条 Rubric）：
   - `A`：A 明显更好（建议 score 差 ≥ 1，或同分但跨集链条更完整/证据更硬）
   - `B`：B 明显更好
   - `TIE`：实质同分且质量接近，不要硬分胜负
6. `comparison_rationale`：必须写清「为什么胜出/为什么平手」，对照 anchors，并点名 A/B 各自的关键证据差异。
7. 当某侧 score <= {fail_score} 或 verdict=`FAIL` 时：
   - 该侧 `diagnosis` / `actionable_fix` 必填；
   - `actionable_fix` 须沿用该 Rubric 的修改方向，并写明改哪几集。
8. 当某侧 verdict=`PASS` 时，该侧 `diagnosis` 与 `actionable_fix` 必须为空字符串。
9. 不要因为文风华丽、集数更多、场面更大就偏袒某一方；只按 Rubric。
10. 剧本类型以上方给定值为准，不得另起标准。

## 输出要求
- 只输出一个严格 JSON 对象，不要 markdown 围栏，不要额外说明。
- 必须符合以下 schema：

{{
  "unit_label": "如 E1-E10",
  "label_a": "{label_a}",
  "label_b": "{label_b}",
  "evaluations": [
    {{
      "rule_id": "与输入一致的 rule_id",
      "rule_name": "与输入一致的 rule_name",
      "score_a": 1,
      "score_b": 1,
      "verdict_a": "FAIL 或 PARTIAL 或 PASS",
      "verdict_b": "FAIL 或 PARTIAL 或 PASS",
      "winner": "A 或 B 或 TIE",
      "comparison_rationale": "对照 anchors，说明为何 A/B/TIE",
      "evidence_a": ["E1→E2：具体证据"],
      "evidence_b": ["E1→E2：具体证据"],
      "cross_episode_links_a": ["E2钩子由E3正文兑现"],
      "cross_episode_links_b": ["E2钩子由E3正文兑现"],
      "diagnosis_a": "A 侧 FAIL/低分时必填；PASS 时为空字符串",
      "diagnosis_b": "B 侧 FAIL/低分时必填；PASS 时为空字符串",
      "actionable_fix_a": "A 侧 FAIL/低分时必填；PASS 时为空字符串",
      "actionable_fix_b": "B 侧 FAIL/低分时必填；PASS 时为空字符串"
    }}
  ],
  "summary": {{
    "a_wins": 0,
    "b_wins": 0,
    "ties": 0,
    "average_score_a": 0.0,
    "average_score_b": 0.0,
    "overall_winner": "A 或 B 或 TIE",
    "pass_count_a": 0,
    "partial_count_a": 0,
    "fail_count_a": 0,
    "pass_count_b": 0,
    "partial_count_b": 0,
    "fail_count_b": 0,
    "top_gaps": ["最关键的 A/B 差距摘要，可为空数组"],
    "strongest_for_a": ["A 明显更强的跨集链条，可为空数组"],
    "strongest_for_b": ["B 明显更强的跨集链条，可为空数组"]
  }}
}}
"""


class DualEvaluatorEngine:
    """对两份多集大纲做成对对比评估（默认 AB/BA 换序各评一次再合并）。"""

    def __init__(
        self,
        *,
        model: str = "deepseek-r1",
        fail_score: int = DEFAULT_FAIL_SCORE,
        temperature: float = 0.1,
        swap_order: bool = True,
        use_cache: bool = True,
    ) -> None:
        if not 1 <= int(fail_score) <= 4:
            raise ValueError("fail_score 必须在 1~4 之间")
        self.model = model
        self.fail_score = int(fail_score)
        self.temperature = float(temperature)
        self.swap_order = bool(swap_order)
        self.use_cache = bool(use_cache)

    def evaluate(
        self,
        script_a: str,
        script_b: str,
        rubrics: Sequence[dict[str, Any]],
        *,
        script_genre: str,
        unit_label: str = "",
        label_a: str = "A",
        label_b: str = "B",
        swap_order: bool | None = None,
    ) -> dict[str, Any]:
        text_a = (script_a or "").strip()
        text_b = (script_b or "").strip()
        if not text_a:
            raise ValueError("script_a 不能为空")
        if not text_b:
            raise ValueError("script_b 不能为空")
        genre = (script_genre or "").strip()
        if not genre:
            raise ValueError("script_genre（剧本类型）不能为空")

        prepared = self._prepare_rubrics(rubrics)
        if not prepared:
            raise ValueError("rubrics 不能为空")

        label = (unit_label or "").strip() or "未命名故事弧"
        la = (label_a or "").strip() or "A"
        lb = (label_b or "").strip() or "B"
        do_swap = self.swap_order if swap_order is None else bool(swap_order)

        logger.info(
            "DualEvaluatorEngine 对比评估 unit=%s genre=%s A=%s B=%s "
            "swap_order=%s rubrics=%s model=%s",
            label,
            genre,
            la,
            lb,
            do_swap,
            [item["rule_id"] for item in prepared],
            self.model,
        )

        # 第 1 轮：A 在前、B 在后
        pass_ab = self._evaluate_once(
            text_a, text_b, prepared, label, genre, la, lb, order="AB"
        )
        if not do_swap:
            pass_ab["script_genre"] = genre
            return pass_ab

        # 第 2 轮：B 在前、A 在后（prompt 槽位对调），再映射回逻辑 A/B
        pass_ba_raw = self._evaluate_once(
            text_b, text_a, prepared, label, genre, lb, la, order="BA"
        )
        pass_ba = self._swap_ab_identity(pass_ba_raw, label_a=la, label_b=lb)
        merged = self._merge_order_passes(
            pass_ab, pass_ba, prepared, label=label, label_a=la, label_b=lb
        )
        merged["script_genre"] = genre
        return merged

    def evaluate_to_json(
        self,
        script_a: str,
        script_b: str,
        rubrics: Sequence[dict[str, Any]],
        *,
        script_genre: str,
        unit_label: str = "",
        label_a: str = "A",
        label_b: str = "B",
        swap_order: bool | None = None,
        indent: int = 2,
    ) -> str:
        result = self.evaluate(
            script_a,
            script_b,
            rubrics,
            script_genre=script_genre,
            unit_label=unit_label,
            label_a=label_a,
            label_b=label_b,
            swap_order=swap_order,
        )
        return json.dumps(result, ensure_ascii=False, indent=indent)

    def _evaluate_once(
        self,
        script_first: str,
        script_second: str,
        prepared: list[dict[str, Any]],
        unit_label: str,
        script_genre: str,
        label_first: str,
        label_second: str,
        *,
        order: str,
    ) -> dict[str, Any]:
        prompt = self._build_prompt(
            script_first,
            script_second,
            prepared,
            unit_label,
            script_genre,
            label_first,
            label_second,
        )
        logger.info("DualEvaluatorEngine 单轮 order=%s first=%s second=%s", order, label_first, label_second)
        result = self._call_and_normalize(
            prompt, prepared, unit_label, label_first, label_second
        )
        result["prompt_order"] = order
        return result

    def _call_and_normalize(
        self,
        prompt: str,
        prepared: list[dict[str, Any]],
        label: str,
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        raw = ""
        last_exc: Exception | None = None
        # 先读缓存；若解析失败则清缓存并强制重拉一次，避免反复命中截断坏结果
        cache_attempts = (False,) if not self.use_cache else (True, False)
        for attempt, use_cache in enumerate(cache_attempts, start=1):
            _, raw = _call_llm(
                prompt,
                model=self.model,
                temperature=self.temperature,
                think_tokens=DEFAULT_THINK_TOKENS,
                use_cache=use_cache,
            )
            try:
                if _looks_truncated_json(raw):
                    raise RuntimeError(
                        "Dual Evaluator JSON 输出被截断（未闭合），无法解析完整 evaluations"
                    )
                parsed = _extract_json(raw)
                if not parsed:
                    raise RuntimeError("Dual Evaluator 未返回可解析的 JSON 对象")
                evaluations = parsed.get("evaluations")
                if not isinstance(evaluations, list) or not evaluations:
                    raise ValueError("Dual Evaluator JSON 缺少 evaluations 数组")
                return self._normalize_result(
                    parsed, prepared, label, label_a, label_b
                )
            except (RuntimeError, ValueError) as exc:
                last_exc = exc
                if use_cache and attempt < len(cache_attempts):
                    logger.warning(
                        "Dual Evaluator 第 %s 次结果无效 (%s)；清缓存后重试",
                        attempt,
                        exc,
                    )
                    _invalidate_llm_cache(
                        prompt,
                        model=self.model,
                        temperature=self.temperature,
                        think_tokens=DEFAULT_THINK_TOKENS,
                    )
                    continue
                break
        raise RuntimeError(
            f"Dual Evaluator 结果无效: {last_exc}; raw_head={(raw or '')[:500]}"
        ) from last_exc

    def _build_prompt(
        self,
        script_a: str,
        script_b: str,
        rubrics: list[dict[str, Any]],
        unit_label: str,
        script_genre: str,
        label_a: str,
        label_b: str,
    ) -> str:
        return DUAL_ARC_EVALUATOR_PROMPT_TEMPLATE.format(
            unit_label=unit_label,
            script_genre=script_genre,
            label_a=label_a,
            label_b=label_b,
            script_a=script_a,
            script_b=script_b,
            rubric_count=len(rubrics),
            rubrics_json=json.dumps(rubrics, ensure_ascii=False, indent=2),
            fail_score=self.fail_score,
        )

    @staticmethod
    def _prepare_rubrics(rubrics: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(rubrics):
            if not isinstance(item, dict):
                raise ValueError(f"第 {index} 条 Rubric 必须是对象")
            rule_id = str(item.get("rule_id", "")).strip()
            if not rule_id:
                raise ValueError(f"第 {index} 条 Rubric 缺少 rule_id")
            if rule_id in seen:
                raise ValueError(f"重复的 rule_id: {rule_id}")
            seen.add(rule_id)

            anchors = item.get("anchors")
            if not isinstance(anchors, dict) or not anchors:
                raise ValueError(f"Rubric `{rule_id}` 缺少 anchors")

            prepared.append(
                {
                    "rule_id": rule_id,
                    "category": str(item.get("category", "")).strip(),
                    "scope": str(item.get("scope", "")).strip(),
                    "rule_name": str(item.get("rule_name", "")).strip(),
                    "definition": str(item.get("definition", "")).strip(),
                    "anchors": {str(k): str(v).strip() for k, v in anchors.items()},
                    "positive_example": str(item.get("positive_example", "")).strip(),
                    "negative_example": str(item.get("negative_example", "")).strip(),
                    "actionable_fix": str(item.get("actionable_fix", "")).strip(),
                }
            )
        return prepared

    @staticmethod
    def _as_str_list(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if not isinstance(value, list):
            return []
        return [str(x).strip() for x in value if str(x).strip()]

    def _normalize_side_score(self, raw_score: Any) -> int:
        try:
            score = int(raw_score)
        except (TypeError, ValueError):
            score = 0
        return max(1, min(5, score)) if score else 1

    def _normalize_verdict(self, raw_verdict: Any, score: int) -> str:
        verdict = str(raw_verdict or "").strip().upper()
        if verdict not in {"FAIL", "PARTIAL", "PASS"}:
            if score <= self.fail_score:
                verdict = "FAIL"
            elif score >= 4:
                verdict = "PASS"
            else:
                verdict = "PARTIAL"
        if score <= self.fail_score:
            verdict = "FAIL"
        return verdict

    def _normalize_winner(
        self,
        raw_winner: Any,
        score_a: int,
        score_b: int,
    ) -> str:
        winner = str(raw_winner or "").strip().upper()
        if winner in {"A", "B", "TIE"}:
            # 若分数差明显，纠正明显矛盾的胜负
            if winner == "B" and score_a - score_b >= 2:
                return "A"
            if winner == "A" and score_b - score_a >= 2:
                return "B"
            return winner
        if score_a > score_b:
            return "A"
        if score_b > score_a:
            return "B"
        return "TIE"

    def _side_fields(
        self,
        item: dict[str, Any],
        rubric: dict[str, Any],
        *,
        score: int,
        verdict: str,
        side: str,
    ) -> tuple[list[str], list[str], str, str]:
        evidence = self._as_str_list(item.get(f"evidence_{side}"))
        links = self._as_str_list(item.get(f"cross_episode_links_{side}"))
        diagnosis = str(item.get(f"diagnosis_{side}", "") or "").strip()
        actionable_fix = str(item.get(f"actionable_fix_{side}", "") or "").strip()
        if verdict == "FAIL":
            if not diagnosis:
                diagnosis = (
                    f"未达到 anchors 通过标准（当前 {score} 分）。"
                    f"请对照 `{rubric['rule_name']}` 检查跨集承接是否断裂。"
                )
            if not actionable_fix:
                actionable_fix = rubric["actionable_fix"]
        else:
            diagnosis = ""
            actionable_fix = ""
        return evidence, links, diagnosis, actionable_fix

    def _normalize_result(
        self,
        raw: dict[str, Any],
        rubrics: list[dict[str, Any]],
        unit_label: str,
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        evaluations_raw = raw.get("evaluations")
        if not isinstance(evaluations_raw, list) or not evaluations_raw:
            raise ValueError("Dual Evaluator JSON 缺少 evaluations 数组")

        by_id = {item["rule_id"]: item for item in rubrics}
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()

        for item in evaluations_raw:
            if not isinstance(item, dict):
                continue
            rule_id = str(item.get("rule_id", "")).strip()
            if rule_id not in by_id or rule_id in seen:
                continue
            seen.add(rule_id)
            rubric = by_id[rule_id]

            score_a = self._normalize_side_score(item.get("score_a"))
            score_b = self._normalize_side_score(item.get("score_b"))
            verdict_a = self._normalize_verdict(item.get("verdict_a"), score_a)
            verdict_b = self._normalize_verdict(item.get("verdict_b"), score_b)
            winner = self._normalize_winner(item.get("winner"), score_a, score_b)

            evidence_a, links_a, diagnosis_a, fix_a = self._side_fields(
                item, rubric, score=score_a, verdict=verdict_a, side="a"
            )
            evidence_b, links_b, diagnosis_b, fix_b = self._side_fields(
                item, rubric, score=score_b, verdict=verdict_b, side="b"
            )

            normalized.append(
                {
                    "rule_id": rule_id,
                    "rule_name": rubric["rule_name"]
                    or str(item.get("rule_name", "")).strip(),
                    "score_a": score_a,
                    "score_b": score_b,
                    "verdict_a": verdict_a,
                    "verdict_b": verdict_b,
                    "winner": winner,
                    "comparison_rationale": str(
                        item.get("comparison_rationale", "") or ""
                    ).strip(),
                    "evidence_a": evidence_a,
                    "evidence_b": evidence_b,
                    "cross_episode_links_a": links_a,
                    "cross_episode_links_b": links_b,
                    "diagnosis_a": diagnosis_a,
                    "diagnosis_b": diagnosis_b,
                    "actionable_fix_a": fix_a,
                    "actionable_fix_b": fix_b,
                }
            )

        missing = [item["rule_id"] for item in rubrics if item["rule_id"] not in seen]
        if missing:
            raise ValueError(
                f"Dual Evaluator JSON 缺少以下 rule_id 的评估结果: {missing}"
            )

        top_gaps = [
            (
                f"[{x['rule_name']}] {x['winner']} 胜 "
                f"(A={x['score_a']}/B={x['score_b']})：{x['comparison_rationale']}"
            )
            for x in normalized
            if x["winner"] != "TIE" and x["comparison_rationale"]
        ]

        summary_raw = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        strongest_a = self._as_str_list(summary_raw.get("strongest_for_a"))
        strongest_b = self._as_str_list(summary_raw.get("strongest_for_b"))
        model_gaps = self._as_str_list(summary_raw.get("top_gaps"))
        if model_gaps and not top_gaps:
            top_gaps = model_gaps

        return {
            "unit_label": str(raw.get("unit_label") or unit_label).strip(),
            "label_a": str(raw.get("label_a") or label_a).strip(),
            "label_b": str(raw.get("label_b") or label_b).strip(),
            "evaluations": normalized,
            "summary": self._build_summary(
                normalized,
                strongest_for_a=strongest_a,
                strongest_for_b=strongest_b,
                top_gaps=top_gaps,
            ),
        }

    def _build_summary(
        self,
        normalized: list[dict[str, Any]],
        *,
        strongest_for_a: list[str] | None = None,
        strongest_for_b: list[str] | None = None,
        top_gaps: list[str] | None = None,
    ) -> dict[str, Any]:
        a_wins = sum(1 for x in normalized if x["winner"] == "A")
        b_wins = sum(1 for x in normalized if x["winner"] == "B")
        ties = sum(1 for x in normalized if x["winner"] == "TIE")
        average_score_a = round(
            sum(float(x["score_a"]) for x in normalized) / len(normalized),
            2,
        )
        average_score_b = round(
            sum(float(x["score_b"]) for x in normalized) / len(normalized),
            2,
        )

        if a_wins > b_wins:
            overall = "A"
        elif b_wins > a_wins:
            overall = "B"
        elif average_score_a > average_score_b:
            overall = "A"
        elif average_score_b > average_score_a:
            overall = "B"
        else:
            overall = "TIE"

        if top_gaps is None:
            top_gaps = [
                (
                    f"[{x['rule_name']}] {x['winner']} 胜 "
                    f"(A={x['score_a']}/B={x['score_b']})："
                    f"{x.get('comparison_rationale', '')}"
                )
                for x in normalized
                if x["winner"] != "TIE" and x.get("comparison_rationale")
            ]

        return {
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "average_score_a": average_score_a,
            "average_score_b": average_score_b,
            "overall_winner": overall,
            "pass_count_a": sum(1 for x in normalized if x["verdict_a"] == "PASS"),
            "partial_count_a": sum(
                1 for x in normalized if x["verdict_a"] == "PARTIAL"
            ),
            "fail_count_a": sum(1 for x in normalized if x["verdict_a"] == "FAIL"),
            "pass_count_b": sum(1 for x in normalized if x["verdict_b"] == "PASS"),
            "partial_count_b": sum(
                1 for x in normalized if x["verdict_b"] == "PARTIAL"
            ),
            "fail_count_b": sum(1 for x in normalized if x["verdict_b"] == "FAIL"),
            "top_gaps": top_gaps,
            "strongest_for_a": list(strongest_for_a or []),
            "strongest_for_b": list(strongest_for_b or []),
        }

    @staticmethod
    def _flip_winner(winner: str) -> str:
        if winner == "A":
            return "B"
        if winner == "B":
            return "A"
        return "TIE"

    def _swap_ab_identity(
        self,
        result: dict[str, Any],
        *,
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        """把「B 在前 / A 在后」那一轮的输出映射回逻辑 A/B 身份。"""
        swapped_evals: list[dict[str, Any]] = []
        for item in result.get("evaluations") or []:
            if not isinstance(item, dict):
                continue
            swapped_evals.append(
                {
                    "rule_id": item.get("rule_id"),
                    "rule_name": item.get("rule_name"),
                    "score_a": item.get("score_b"),
                    "score_b": item.get("score_a"),
                    "verdict_a": item.get("verdict_b"),
                    "verdict_b": item.get("verdict_a"),
                    "winner": self._flip_winner(str(item.get("winner", "TIE"))),
                    "comparison_rationale": item.get("comparison_rationale", ""),
                    "evidence_a": list(item.get("evidence_b") or []),
                    "evidence_b": list(item.get("evidence_a") or []),
                    "cross_episode_links_a": list(
                        item.get("cross_episode_links_b") or []
                    ),
                    "cross_episode_links_b": list(
                        item.get("cross_episode_links_a") or []
                    ),
                    "diagnosis_a": item.get("diagnosis_b", ""),
                    "diagnosis_b": item.get("diagnosis_a", ""),
                    "actionable_fix_a": item.get("actionable_fix_b", ""),
                    "actionable_fix_b": item.get("actionable_fix_a", ""),
                }
            )

        summary_raw = result.get("summary") if isinstance(result.get("summary"), dict) else {}
        return {
            "unit_label": result.get("unit_label", ""),
            "label_a": label_a,
            "label_b": label_b,
            "prompt_order": result.get("prompt_order", "BA"),
            "evaluations": swapped_evals,
            "summary": self._build_summary(
                swapped_evals,
                strongest_for_a=self._as_str_list(summary_raw.get("strongest_for_b")),
                strongest_for_b=self._as_str_list(summary_raw.get("strongest_for_a")),
            ),
        }

    def _merge_order_passes(
        self,
        pass_ab: dict[str, Any],
        pass_ba: dict[str, Any],
        prepared: list[dict[str, Any]],
        *,
        label: str,
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        by_ab = {
            str(x["rule_id"]): x
            for x in (pass_ab.get("evaluations") or [])
            if isinstance(x, dict) and x.get("rule_id")
        }
        by_ba = {
            str(x["rule_id"]): x
            for x in (pass_ba.get("evaluations") or [])
            if isinstance(x, dict) and x.get("rule_id")
        }

        merged: list[dict[str, Any]] = []
        agree_count = 0
        for rubric in prepared:
            rule_id = rubric["rule_id"]
            left = by_ab.get(rule_id)
            right = by_ba.get(rule_id)
            if left is None or right is None:
                raise ValueError(f"换序合并缺少 rule_id={rule_id} 的双边结果")

            score_a = round((int(left["score_a"]) + int(right["score_a"])) / 2)
            score_b = round((int(left["score_b"]) + int(right["score_b"])) / 2)
            score_a = max(1, min(5, score_a))
            score_b = max(1, min(5, score_b))
            verdict_a = self._normalize_verdict("", score_a)
            verdict_b = self._normalize_verdict("", score_b)

            w1 = str(left.get("winner", "TIE")).upper()
            w2 = str(right.get("winner", "TIE")).upper()
            if w1 == w2:
                winner = w1
                position_agree = True
            else:
                # 两轮胜负不一致 → 记为平手，避免位置偏差主导结论
                winner = "TIE"
                position_agree = False
            if position_agree:
                agree_count += 1

            rationale_parts = []
            r1 = str(left.get("comparison_rationale", "") or "").strip()
            r2 = str(right.get("comparison_rationale", "") or "").strip()
            if r1:
                rationale_parts.append(f"[AB序] {r1}")
            if r2:
                rationale_parts.append(f"[BA序] {r2}")
            if not position_agree:
                rationale_parts.append(
                    f"换序后胜负不一致（AB={w1}, BA={w2}），合并为 TIE。"
                )

            # FAIL 侧诊断：优先保留对应侧仍为 FAIL 的原文；两边都有则拼接
            def _pick_side(field: str, side_verdict: str) -> str:
                v1 = str(left.get(field, "") or "").strip()
                v2 = str(right.get(field, "") or "").strip()
                if side_verdict != "FAIL":
                    return ""
                if v1 and v2 and v1 != v2:
                    return f"[AB序] {v1} | [BA序] {v2}"
                return v1 or v2

            merged.append(
                {
                    "rule_id": rule_id,
                    "rule_name": rubric["rule_name"]
                    or str(left.get("rule_name", "")).strip(),
                    "score_a": score_a,
                    "score_b": score_b,
                    "score_a_ab": left["score_a"],
                    "score_b_ab": left["score_b"],
                    "score_a_ba": right["score_a"],
                    "score_b_ba": right["score_b"],
                    "verdict_a": verdict_a,
                    "verdict_b": verdict_b,
                    "winner": winner,
                    "winner_ab": w1,
                    "winner_ba": w2,
                    "position_agree": position_agree,
                    "comparison_rationale": " ".join(rationale_parts).strip(),
                    "evidence_a": list(left.get("evidence_a") or [])
                    or list(right.get("evidence_a") or []),
                    "evidence_b": list(left.get("evidence_b") or [])
                    or list(right.get("evidence_b") or []),
                    "cross_episode_links_a": list(
                        left.get("cross_episode_links_a") or []
                    )
                    or list(right.get("cross_episode_links_a") or []),
                    "cross_episode_links_b": list(
                        left.get("cross_episode_links_b") or []
                    )
                    or list(right.get("cross_episode_links_b") or []),
                    "diagnosis_a": _pick_side("diagnosis_a", verdict_a),
                    "diagnosis_b": _pick_side("diagnosis_b", verdict_b),
                    "actionable_fix_a": _pick_side("actionable_fix_a", verdict_a),
                    "actionable_fix_b": _pick_side("actionable_fix_b", verdict_b),
                }
            )

        summary_ab = pass_ab.get("summary") if isinstance(pass_ab.get("summary"), dict) else {}
        summary_ba = pass_ba.get("summary") if isinstance(pass_ba.get("summary"), dict) else {}
        strongest_a = list(
            dict.fromkeys(
                self._as_str_list(summary_ab.get("strongest_for_a"))
                + self._as_str_list(summary_ba.get("strongest_for_a"))
            )
        )
        strongest_b = list(
            dict.fromkeys(
                self._as_str_list(summary_ab.get("strongest_for_b"))
                + self._as_str_list(summary_ba.get("strongest_for_b"))
            )
        )
        summary = self._build_summary(
            merged,
            strongest_for_a=strongest_a,
            strongest_for_b=strongest_b,
        )
        summary["position_agree_count"] = agree_count
        summary["position_disagree_count"] = len(merged) - agree_count

        return {
            "unit_label": label,
            "label_a": label_a,
            "label_b": label_b,
            "position_bias_control": True,
            "evaluations": merged,
            "summary": summary,
            "pass_order_ab": pass_ab,
            "pass_order_ba": pass_ba,
        }
