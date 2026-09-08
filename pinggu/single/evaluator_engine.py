from __future__ import annotations
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent


def _ensure_project_root_on_path() -> None:
    root = str(_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _call_llm(*args: Any, **kwargs: Any) -> tuple[str | None, str]:
    _ensure_project_root_on_path()
    from utils import code_lab

    return code_lab(*args, **kwargs)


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

    try:
        _ensure_project_root_on_path()
        from utils import extract_json_from_advice_file

        return extract_json_from_advice_file(text)
    except Exception:
        logger.exception("回退解析 Evaluator JSON 失败")
        return {}


DEFAULT_FAIL_SCORE = 2
DEFAULT_THINK_TOKENS = 128

ARC_EVALUATOR_PROMPT_TEMPLATE = """你是一名严格的短剧故事弧评审官。请把以下多集大纲视为**一个连续叙事单元**来评估，不要按单集孤立打分。

## 评估单元
{unit_label}

## 剧本类型
{script_genre}
- 所有与类型相关的 Rubric 必须以该类型的核心期待为准。
- **禁止**根据大纲表面戏份自行改判为其他类型。
- 若钩子情绪焦点与给定剧本类型错位，即使场面刺激也必须按该 Rubric 的 `1_fail` 低分处理。

## 多集大纲
{script_slice}

## 待评估 Rubric Schema（共 {rubric_count} 条）
{rubrics_json}

## 跨集评审原则
1. **禁止单集苛责**：某一集只呈现一方动作、下一集才出现对方回应/反制，这是合法的跨集动作链，不得因单集“不完整”判 FAIL。
2. **必须跨集举证**：每条评分都要看相邻集甚至整段弧的承接，例如：
   - E_n 钩子是否在 E_{{n+1}} 正文兑现，并再生成新问题；
   - A 角色本集埋下的动作，是否在后续集由 B 角色接住并改变局势；
   - 秘密/动机是否分层跨集释放，而非单集一次性说完。
3. **以 anchors 为唯一权威标准**，分数为整数 1–5：
   - 明显符合 `1_fail` → 1–2 分，verdict=`FAIL`
   - 明显符合 `5_pass` → 4–5 分，verdict=`PASS`
   - 介于两者 → 3 分，verdict=`PARTIAL`
4. 证据必须点名集号，格式如「E2→E3：…」「E6 钩子 / E7 正文：…」；涉及类型一致性时，证据须写明「类型={script_genre} + 钩子内容」。
5. 当 score <= {fail_score} 或 verdict=`FAIL` 时：
   - `diagnosis`：写清是哪段跨集链条断裂（缺承接 / 单向灌输 / 信息一次倒完 / 钩子与类型错位等）；
   - `actionable_fix`：严格沿用该 Rubric 的 `actionable_fix` 方向，改写成针对**具体集号**的修改建议（改哪几集、加什么衔接、删什么抢跑信息）。
6. 当 verdict=`PASS` 时，`diagnosis` 与 `actionable_fix` 必须为空字符串。
7. 不要引入 Rubric 之外的额外审美标准；剧本类型以上方给定值为准，不得另起标准。

## 输出要求
- 只输出一个严格 JSON 对象，不要 markdown 围栏，不要额外说明。
- 必须符合以下 schema：

{{
  "unit_label": "如 E1-E10",
  "evaluations": [
    {{
      "rule_id": "与输入一致的 rule_id",
      "rule_name": "与输入一致的 rule_name",
      "score": 1,
      "verdict": "FAIL 或 PARTIAL 或 PASS",
      "rationale": "对照 anchors，并说明跨集如何成立或不成立",
      "evidence": ["E1→E2：具体证据", "E6→E7：具体证据"],
      "cross_episode_links": ["E2钩子由E3正文兑现", "E9反转在E10继续加压"],
      "diagnosis": "FAIL/低分时必填；PASS 时为空字符串",
      "actionable_fix": "FAIL/低分时必填，写明改哪几集；PASS 时为空字符串"
    }}
  ],
  "summary": {{
    "pass_count": 0,
    "partial_count": 0,
    "fail_count": 0,
    "average_score": 0.0,
    "overall_verdict": "FAIL 或 MIXED 或 PASS",
    "top_issues": ["最关键的跨集问题摘要，无问题则为空数组"],
    "strongest_chains": ["表现最好的跨集动作链，可为空数组"]
  }}
}}
"""


class EvaluatorEngine:
    """默认按多集故事弧评估；输入整段大纲 + 任意条相关 Rubric。"""

    def __init__(
        self,
        *,
        model: str = "deepseek-r1",
        fail_score: int = DEFAULT_FAIL_SCORE,
        temperature: float = 0.1,
    ) -> None:
        if not 1 <= int(fail_score) <= 4:
            raise ValueError("fail_score 必须在 1~4 之间")
        self.model = model
        self.fail_score = int(fail_score)
        self.temperature = float(temperature)

    def evaluate(
        self,
        script_slice: str,
        rubrics: Sequence[dict[str, Any]],
        *,
        script_genre: str,
        unit_label: str = "",
        episode_label: str = "",
    ) -> dict[str, Any]:
        """评估一个叙事单元（推荐传入 E1–E10 整段大纲）。

        script_genre: 剧本类型权威前提（如「甜宠」「甜宠+悬疑」），用于钩子等类型相关规则。
        """
        script = (script_slice or "").strip()
        if not script:
            raise ValueError("script_slice 不能为空")
        genre = (script_genre or "").strip()
        if not genre:
            raise ValueError("script_genre（剧本类型）不能为空")

        prepared = self._prepare_rubrics(rubrics)# 把rubrics转换成json格式
        if not prepared:
            raise ValueError("rubrics 不能为空")

        label = (unit_label or episode_label or "").strip() or "未命名故事弧"
        prompt = self._build_prompt(script, prepared, label, genre) # 构建prompt
        logger.info(
            "EvaluatorEngine 弧评估 unit=%s genre=%s rubrics=%s model=%s",
            label,
            genre,
            [item["rule_id"] for item in prepared],
            self.model,
        )
        result = self._call_and_normalize(prompt, prepared, label)# 输出
        result["script_genre"] = genre
        return result

    def _call_and_normalize(
        self,
        prompt: str,
        prepared: list[dict[str, Any]],
        label: str,
    ) -> dict[str, Any]:
        _, raw = _call_llm(
            prompt,
            model=self.model,
            temperature=self.temperature,
            think_tokens=DEFAULT_THINK_TOKENS,
        )
        try:
            return self._parse_and_normalize(raw, prepared, label)
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"Evaluator 结果无效: {exc}; raw_head={(raw or '')[:500]}"
            ) from exc

    def _parse_and_normalize(
        self,
        raw: str,
        prepared: list[dict[str, Any]],
        label: str,
    ) -> dict[str, Any]:
        parsed = _extract_json(raw)
        if not parsed:
            raise RuntimeError("Evaluator 未返回可解析的 JSON 对象")
        evaluations = parsed.get("evaluations")
        if not isinstance(evaluations, list) or not evaluations:
            raise ValueError("Evaluator JSON 缺少 evaluations 数组")
        return self._normalize_result(parsed, prepared, label)

    def evaluate_to_json(
        self,
        script_slice: str,
        rubrics: Sequence[dict[str, Any]],
        *,
        script_genre: str,
        unit_label: str = "",
        episode_label: str = "",
        indent: int = 2,
    ) -> str:
        result = self.evaluate(
            script_slice,
            rubrics,
            script_genre=script_genre,
            unit_label=unit_label or episode_label,
        )
        return json.dumps(result, ensure_ascii=False, indent=indent)

    def _build_prompt(
        self,
        script_slice: str,
        rubrics: list[dict[str, Any]],
        unit_label: str,
        script_genre: str,
    ) -> str:
        return ARC_EVALUATOR_PROMPT_TEMPLATE.format(
            unit_label=unit_label,
            script_genre=script_genre,
            script_slice=script_slice,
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

    def _normalize_result(
        self,
        raw: dict[str, Any],
        rubrics: list[dict[str, Any]],
        unit_label: str,
    ) -> dict[str, Any]:
        evaluations_raw = raw.get("evaluations")
        if not isinstance(evaluations_raw, list) or not evaluations_raw:
            raise ValueError("Evaluator JSON 缺少 evaluations 数组")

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

            try:
                score = int(item.get("score", 0))
            except (TypeError, ValueError):
                score = 0
            score = max(1, min(5, score)) if score else 1

            verdict = str(item.get("verdict", "")).strip().upper()
            if verdict not in {"FAIL", "PARTIAL", "PASS"}:
                if score <= self.fail_score:
                    verdict = "FAIL"
                elif score >= 4:
                    verdict = "PASS"
                else:
                    verdict = "PARTIAL"

            if score <= self.fail_score:
                verdict = "FAIL"

            evidence = item.get("evidence") or []
            if isinstance(evidence, str):
                evidence = [evidence] if evidence.strip() else []
            if not isinstance(evidence, list):
                evidence = []
            evidence = [str(x).strip() for x in evidence if str(x).strip()]

            links = item.get("cross_episode_links") or []
            if isinstance(links, str):
                links = [links] if links.strip() else []
            if not isinstance(links, list):
                links = []
            links = [str(x).strip() for x in links if str(x).strip()]

            diagnosis = str(item.get("diagnosis", "") or "").strip()
            actionable_fix = str(item.get("actionable_fix", "") or "").strip()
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

            normalized.append(
                {
                    "rule_id": rule_id,
                    "rule_name": rubric["rule_name"]
                    or str(item.get("rule_name", "")).strip(),
                    "score": score,
                    "verdict": verdict,
                    "rationale": str(item.get("rationale", "") or "").strip(),
                    "evidence": evidence,
                    "cross_episode_links": links,
                    "diagnosis": diagnosis,
                    "actionable_fix": actionable_fix,
                }
            )

        missing = [item["rule_id"] for item in rubrics if item["rule_id"] not in seen]
        if missing:
            raise ValueError(f"Evaluator JSON 缺少以下 rule_id 的评估结果: {missing}")

        pass_count = sum(1 for x in normalized if x["verdict"] == "PASS")
        partial_count = sum(1 for x in normalized if x["verdict"] == "PARTIAL")
        fail_count = sum(1 for x in normalized if x["verdict"] == "FAIL")
        average_score = round(
            sum(x["score"] for x in normalized) / len(normalized),
            2,
        )

        if fail_count == 0 and partial_count == 0:
            overall = "PASS"
        elif pass_count == 0 and partial_count == 0:
            overall = "FAIL"
        else:
            overall = "MIXED"

        top_issues = [
            f"[{x['rule_name']}] {x['diagnosis']}"
            for x in normalized
            if x["verdict"] == "FAIL" and x["diagnosis"]
        ]

        summary_raw = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        model_top_issues = summary_raw.get("top_issues")
        if isinstance(model_top_issues, list) and model_top_issues and not top_issues:
            top_issues = [str(x).strip() for x in model_top_issues if str(x).strip()]

        strongest = summary_raw.get("strongest_chains") or []
        if isinstance(strongest, str):
            strongest = [strongest] if strongest.strip() else []
        if not isinstance(strongest, list):
            strongest = []
        strongest = [str(x).strip() for x in strongest if str(x).strip()]

        return {
            "unit_label": str(raw.get("unit_label") or unit_label).strip(),
            "evaluations": normalized,
            "summary": {
                "pass_count": pass_count,
                "partial_count": partial_count,
                "fail_count": fail_count,
                "average_score": average_score,
                "overall_verdict": overall,
                "top_issues": top_issues,
                "strongest_chains": strongest,
            },
        }



# python -m pinggu.evaluate_outline --from 1 --to 10 --genre 甜宠
# # 或
# python -m pinggu.evaluate_outline --from 1 --to 10 --genre 甜宠+悬疑