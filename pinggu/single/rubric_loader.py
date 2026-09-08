"""从 rubric_pool.json 加载 Rubric Schema。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_POOL_PATH = "/data/flux/zhangruizhi/agentx_v3_publish/pinggu/rubric_pool.json"

REQUIRED_FIELDS = (
    "rule_id",
    "category",
    "scope",
    "rule_name",
    "definition",
    "anchors",
    "actionable_fix",
)


class RubricLoader:
    """读取并索引 Rubric 规则池。"""

    def __init__(self, pool_path: str | Path | None = None) -> None:
        self.pool_path = Path(pool_path or DEFAULT_POOL_PATH)
        self._rubrics: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        if not self.pool_path.is_file():
            raise FileNotFoundError(f"Rubric 规则池不存在: {self.pool_path}")
        with self.pool_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("rubric_pool.json 顶层必须是 JSON 数组")

        rubrics: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(data):
            rubric = self._normalize(item, index)
            rule_id = rubric["rule_id"]
            if rule_id in by_id:
                raise ValueError(f"重复的 rule_id: {rule_id}")
            rubrics.append(rubric)
            by_id[rule_id] = rubric

        self._rubrics = rubrics
        self._by_id = by_id

    @staticmethod
    def _normalize(item: Any, index: int) -> dict[str, Any]:
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 条 Rubric 必须是对象")
        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(f"第 {index} 条 Rubric 缺少字段: {', '.join(missing)}")

        rule_id = str(item["rule_id"]).strip()
        if not rule_id:
            raise ValueError(f"第 {index} 条 Rubric 的 rule_id 为空")

        anchors = item["anchors"]
        if not isinstance(anchors, dict) or not anchors:
            raise ValueError(f"Rubric `{rule_id}` 的 anchors 必须是非空对象")

        return {
            "rule_id": rule_id,
            "category": str(item.get("category", "")).strip(),
            "scope": str(item.get("scope", "")).strip(),
            "rule_name": str(item.get("rule_name", "")).strip(),
            "definition": str(item.get("definition", "")).strip(),
            "anchors": {
                str(k): str(v).strip() for k, v in anchors.items()
            },
            "positive_example": str(item.get("positive_example", "")).strip(),
            "negative_example": str(item.get("negative_example", "")).strip(),
            "actionable_fix": str(item.get("actionable_fix", "")).strip(),
        }

    def all(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._rubrics]

    def get(self, rule_id: str) -> dict[str, Any]:
        key = str(rule_id).strip()
        if key not in self._by_id:
            raise KeyError(f"未找到 Rubric: {key}")
        return dict(self._by_id[key])

    def get_many(self, rule_ids: Sequence[str]) -> list[dict[str, Any]]:
        return [self.get(rule_id) for rule_id in rule_ids]

    def filter(
        self,
        *,
        category: str | None = None,
        scope: str | None = None,
        rule_ids: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        selected = self._rubrics
        if rule_ids is not None:
            id_set = {str(x).strip() for x in rule_ids}
            selected = [item for item in selected if item["rule_id"] in id_set]
        if category:
            selected = [item for item in selected if item["category"] == category]
        if scope:
            selected = [item for item in selected if item["scope"] == scope]
        return [dict(item) for item in selected]

    def __len__(self) -> int:
        return len(self._rubrics)

    def __contains__(self, rule_id: object) -> bool:
        return isinstance(rule_id, str) and rule_id in self._by_id
