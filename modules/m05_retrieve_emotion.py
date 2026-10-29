"""模块 5：基于 character_bible 双方感情阶段，从感情库抽取互动素材。"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CHARACTER_BIBLE_FILENAME = "character_bible.md"
RETRIEVAL_EMOTION_FILENAME = "retrieval_emotion.md"

DEFAULT_EMOTION_RULES_PATH = (
    "/data/flux/zhangruizhi/SKILL/reference_关系提取/关系规则库_聚类.json"
)

STAGE_NAMES = ("敌对", "排斥", "无感", "注意", "在意", "动心", "确认", "深情", "疏离")
# 感情推进顺序，用于在本阶段素材不足时取"更进一步"的阶段对；疏离不参与推进
STAGE_PROGRESSION = ("敌对", "排斥", "无感", "注意", "在意", "动心", "确认", "深情")
# 相对当前阶段对 (A, B) 的偏移，按优先级排列：一方前进一步 → 双方都前进 → 一方前进、另一方后退一步
ADVANCE_OFFSETS = ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 1))
DEFAULT_SAMPLES_PER_CATEGORY = 3
DEFAULT_MIN_TOTAL_SAMPLES = 20
DEFAULT_RETRIEVAL_SEED = 203


@dataclass(frozen=True)
class DirectedStageArc:
    """A 对 B 的感情阶段弧。"""

    a_name: str
    b_name: str
    start: str
    end: str


_ARROW_RE = re.compile(r"\$?\s*\\(?:rightarrow|to|longrightarrow)\s*\$?|->|➜|⇒|⟶|➡️?")
_STAGE_RE = re.compile("|".join(STAGE_NAMES))

# - **温凝 → 谢之屿**：**注意**（说明）
# - 温凝 对 谢之屿：注意 → 在意
_INLINE_ARC_RE = re.compile(
    r"^[ \t]*(?:[-*+]|\d+[.、])?[ \t]*\**[ \t]*"
    r"([^\n：:*→]+?)[ \t]*(?:→|对)[ \t]*([^\n：:*→]+?)"
    r"[ \t]*\**[ \t]*[：:][ \t]*(.+)$",
    re.M,
)


def _normalize_arrows(text: str) -> str:
    return _ARROW_RE.sub("→", text or "")


def _clean_name(name: str) -> str:
    name = (name or "").strip().strip("*").strip()
    return re.split(r"[（(]", name, maxsplit=1)[0].strip()


def _first_stage_in(text: str) -> str | None:
    """从一行里取第一个合法阶段名（忽略括号说明）。"""
    head = re.split(r"[（(]", text or "", maxsplit=1)[0]
    found = _STAGE_RE.findall(head)
    return found[0] if found else None


def _emotion_section(text: str) -> str:
    """只取「人物情感」相关章节，避免人设字段里的"对"被误匹配。"""
    m = re.search(r"^#{1,4}[^\n]*情感[^\n]*$", text, re.M)
    return text[m.start():] if m else text


def _parse_inline_arcs(text: str) -> list[DirectedStageArc]:
    arcs: list[DirectedStageArc] = []
    for m in _INLINE_ARC_RE.finditer(_emotion_section(text)):
        a_name, b_name = _clean_name(m.group(1)), _clean_name(m.group(2))
        if not a_name or not b_name or a_name == b_name:
            continue
        head = re.split(r"[（(]", m.group(3), maxsplit=1)[0]
        stages = _STAGE_RE.findall(head)
        if not stages:
            continue
        arcs.append(DirectedStageArc(a_name=a_name, b_name=b_name, start=stages[0], end=stages[-1]))
    return arcs


def parse_directed_stage_arcs(character_bible: str) -> list[DirectedStageArc]:
    """
    解析 character_bible 中双方感情阶段。

    优先解析单行写法（阶段为区间结束时的状态，起止相同；写成"注意 → 在意"则取首尾）：
      ### 1. 温凝 与 谢之屿
      - **温凝 $\\rightarrow$ 谢之屿**：**注意**
      - **谢之屿 → 温凝**：**在意**
    兼容旧的标题 + 起始/结束阶段写法：
      ### 温凝 对 谢之屿
      - **起始阶段**：**注意**
      - **结束阶段**：**在意**
    以及标题 + 单行阶段写法：
      ### 温凝 → 谢之屿
      - **阶段**：注意
    """
    text = _normalize_arrows(character_bible)
    arcs = _parse_inline_arcs(text)
    if arcs:
        return arcs

    heading_re = re.compile(
        r"^#{2,4}\s*\d*\.?\s*(.+?)\s*(?:对|→)\s*(.+?)\s*$",
        re.M,
    )
    matches = list(heading_re.finditer(text))
    for i, m in enumerate(matches):
        a_name = _clean_name(m.group(1))
        b_name = _clean_name(m.group(2))
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[m.end() : block_end]

        start = None
        end = None
        for sm in re.finditer(
            r"起始阶段[*\s]*[：:][*\s]*([^\n]+)",
            block,
        ):
            start = _first_stage_in(sm.group(1))
            break
        for em in re.finditer(
            r"结束阶段[*\s]*[：:][*\s]*([^\n]+)",
            block,
        ):
            end = _first_stage_in(em.group(1))
            break
        if not start and not end:
            # 第三种写法：标题「### A → B」下只有一行「- **阶段**：注意」
            sm = re.search(r"^[ \t]*[-*+]?[ \t]*\**阶段\**[ \t]*[：:][ \t]*([^\n]+)", block, re.M)
            if sm:
                start = end = _first_stage_in(sm.group(1))
        if not start and not end:
            continue
        start = start or end
        end = end or start
        assert start is not None and end is not None
        arcs.append(DirectedStageArc(a_name=a_name, b_name=b_name, start=start, end=end))
    return arcs


def stage_pairs_from_arcs(arcs: list[DirectedStageArc]) -> list[tuple[str, str]]:
    """
    由双向弧生成检索用「A对B|B对A」阶段对。

    取前两条互指弧（甲对乙、乙对甲）的起始对与结束对；若只有一条则用对称对。
    """
    pairs: list[tuple[str, str]] = []

    def _add(pair: tuple[str, str]) -> None:
        if pair not in pairs:
            pairs.append(pair)

    if not arcs:
        return pairs

    if len(arcs) == 1:
        arc = arcs[0]
        _add((arc.start, arc.start))
        if arc.end != arc.start:
            _add((arc.end, arc.end))
        return pairs

    # 优先：第一条与其反向（B对A）配对
    forward = arcs[0]
    reverse = None
    for arc in arcs[1:]:
        if arc.a_name == forward.b_name and arc.b_name == forward.a_name:
            reverse = arc
            break
    if reverse is None:
        reverse = arcs[1]

    _add((forward.start, reverse.start))
    _add((forward.end, reverse.end))
    if forward.start != forward.end or reverse.start != reverse.end:
        _add((forward.start, reverse.end))
        _add((forward.end, reverse.start))
    return pairs


class EmotionRetriever:
    """按「A对B阶段|B对A阶段」从感情规则库抽样。"""

    def __init__(
        self,
        rules_path: str = DEFAULT_EMOTION_RULES_PATH,
        samples_per_category: int = DEFAULT_SAMPLES_PER_CATEGORY,
        min_total_samples: int = DEFAULT_MIN_TOTAL_SAMPLES,
    ):
        self.rules_path = str(Path(rules_path).expanduser().resolve())
        self.samples_per_category = max(1, int(samples_per_category))
        self.min_total_samples = max(0, int(min_total_samples))
        self._pairs: dict[str, list[dict[str, Any]]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = Path(self.rules_path)
        if not path.is_file():
            logger.warning("感情规则库不存在: %s", self.rules_path)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("感情规则库读取失败: %s", type(exc).__name__)
            return
        rules = data.get("规则") if isinstance(data, dict) else None
        if not isinstance(rules, dict):
            logger.warning("感情规则库缺少「规则」字段: %s", self.rules_path)
            return
        for pair_key, item in rules.items():
            if not isinstance(item, dict):
                continue
            clusters: list[dict[str, Any]] = []
            for cluster in item.get("行为规则聚类") or []:
                if not isinstance(cluster, dict):
                    continue
                texts = [
                    re.sub(r"\s+", " ", str(t).strip())
                    for t in (cluster.get("行为规则") or [])
                    if str(t).strip()
                ]
                if not texts:
                    continue
                clusters.append(
                    {
                        "category": str(cluster.get("类别", "")).strip() or "未命名",
                        "rules": texts,
                    }
                )
            if clusters:
                self._pairs[str(pair_key)] = clusters

    def _candidate_keys(
        self, stage_pairs: list[tuple[str, str]]
    ) -> tuple[list[str], list[str], list[str]]:
        """返回（精确命中的阶段对, 更进一步的阶段对, 单侧阶段命中的阶段对）。"""
        exact: list[str] = []
        for a, b in stage_pairs:
            for key in (f"{a}|{b}", f"{b}|{a}"):
                if key in self._pairs and key not in exact:
                    exact.append(key)

        advanced: list[str] = []
        for da, db in ADVANCE_OFFSETS:
            for a, b in stage_pairs:
                for x, y in ((a, b), (b, a)):
                    if x not in STAGE_PROGRESSION or y not in STAGE_PROGRESSION:
                        continue
                    ia = STAGE_PROGRESSION.index(x) + da
                    ib = STAGE_PROGRESSION.index(y) + db
                    if not (0 <= ia < len(STAGE_PROGRESSION) and 0 <= ib < len(STAGE_PROGRESSION)):
                        continue
                    key = f"{STAGE_PROGRESSION[ia]}|{STAGE_PROGRESSION[ib]}"
                    if key in self._pairs and key not in exact and key not in advanced:
                        advanced.append(key)

        stage_set = {s for pair in stage_pairs for s in pair}
        fallback = [
            key
            for key in self._pairs
            if key not in exact
            and key not in advanced
            and any(s in stage_set for s in key.split("|", 1))
        ]
        return exact, advanced, fallback

    def _sample(
        self,
        *,
        keys: list[str],
        advanced_keys: list[str] | None = None,
        fallback_keys: list[str] | None = None,
        seed: int,
    ) -> list[dict[str, Any]]:
        """
        精确命中的阶段对下：每个类别(cluster)不放回抽 samples_per_category 条；同名类别全局去重，
        超过 min_total_samples 不截断。不足 min_total_samples 时依次：
        从更进一步的阶段对按新类别补抽 → 在已选类别中轮流补抽剩余规则 → 从单侧命中的阶段对补抽。
        """
        rng = random.Random(seed)
        selected: list[dict[str, Any]] = []
        seen_rules: set[str] = set()
        used_categories: set[str] = set()
        remaining: list[tuple[str, str, str, list[str]]] = []

        def _round_robin(pair_keys: list[str]) -> list[tuple[str, dict[str, Any]]]:
            """各阶段对的类别轮流排列，避免补抽时全部落在同一个阶段对。"""
            per_key = []
            for key in pair_keys:
                clusters = list(self._pairs.get(key, []))
                rng.shuffle(clusters)
                per_key.append((key, clusters))
            ordered: list[tuple[str, dict[str, Any]]] = []
            for i in range(max((len(c) for _, c in per_key), default=0)):
                ordered.extend((key, clusters[i]) for key, clusters in per_key if i < len(clusters))
            return ordered

        def _take_clusters(pair_keys: list[str], *, until_full: bool, level: str) -> None:
            for key, cluster in _round_robin(pair_keys):
                if until_full and len(selected) >= self.min_total_samples:
                    return
                category = str(cluster.get("category", "")).strip() or "未命名"
                if category in used_categories:
                    continue
                rules = [r for r in dict.fromkeys(cluster.get("rules") or []) if r not in seen_rules]
                if not rules:
                    continue
                used_categories.add(category)
                rng.shuffle(rules)
                k = min(self.samples_per_category, len(rules))
                if until_full:
                    k = min(k, self.min_total_samples - len(selected))
                for rule in rules[:k]:
                    seen_rules.add(rule)
                    selected.append(
                        {"pair": key, "category": category, "rule": rule, "level": level}
                    )
                if len(rules) > k:
                    remaining.append((key, category, level, rules[k:]))

        def _fill_from_remaining() -> None:
            while len(selected) < self.min_total_samples and remaining:
                for item in list(remaining):
                    if len(selected) >= self.min_total_samples:
                        return
                    key, category, level, rules = item
                    rule = rules.pop(0)
                    seen_rules.add(rule)
                    selected.append(
                        {"pair": key, "category": category, "rule": rule, "level": level}
                    )
                    if not rules:
                        remaining.remove(item)

        _take_clusters(keys, until_full=False, level="本阶段")
        if len(selected) < self.min_total_samples and advanced_keys:
            _take_clusters(list(advanced_keys), until_full=True, level="进一步")
        _fill_from_remaining()
        if len(selected) < self.min_total_samples and fallback_keys:
            fallback = list(fallback_keys)
            rng.shuffle(fallback)
            remaining.clear()
            _take_clusters(fallback, until_full=True, level="相关")
            _fill_from_remaining()
        return selected

    def format_pack(
        self,
        *,
        arcs: list[DirectedStageArc],
        stage_pairs: list[tuple[str, str]],
        samples: list[dict[str, Any]],
    ) -> str:
        lines = [
            "# 感情阶段互动素材（retrieve_emotion）",
            "",
            "## 阶段来源（character_bible 双方感情）",
        ]
        if arcs:
            for arc in arcs:
                change = (
                    f"{arc.start} → {arc.end}"
                    if arc.end != arc.start
                    else f"{arc.start}（未跃迁）"
                )
                lines.append(f"- {arc.a_name} 对 {arc.b_name}：{change}")
        else:
            lines.append("- （未能从 character_bible 解析到双方感情阶段）")

        pair_label = "、".join(f"{a}|{b}" for a, b in stage_pairs) or "无"
        lines.extend(
            [
                "",
                f"- 检索阶段对（A对B|B对A）：{pair_label}",
                "- 规则中的 A/B 为抽象角色，落地时替换为本项目人物并符合人设。",
                "- 仅作互动素材参考，不得改写既定开头/结局走向。",
                "- 标「进一步」的素材来自比当前更进一步的感情阶段，放在故事弧后段，用来体现感情推进。",
                "",
                "## 抽取样本",
                "",
            ]
        )
        if not samples:
            lines.append("（未检索到可用样本）")
            return "\n".join(lines)

        for i, item in enumerate(samples, 1):
            pair = str(item.get("pair", "")).strip() or "未知"
            category = str(item.get("category", "")).strip() or "未命名"
            rule = str(item.get("rule", "")).strip()
            level = str(item.get("level", "")).strip()
            tag = f"{pair}·{level}" if level and level != "本阶段" else pair
            lines.append(f"{i}. [{tag}] 类别：{category}｜{rule}")
        return "\n".join(lines)

    def retrieve_from_character_bible(
        self,
        character_bible: str,
        *,
        seed: int = DEFAULT_RETRIEVAL_SEED,
    ) -> tuple[str, list[DirectedStageArc], list[tuple[str, str]]]:
        self._ensure_loaded()
        arcs = parse_directed_stage_arcs(character_bible)
        stage_pairs = stage_pairs_from_arcs(arcs)
        if not self._pairs:
            pack = (
                "# 感情阶段互动素材（retrieve_emotion）\n\n"
                "感情规则库不可用，跳过抽取。"
            )
            return pack, arcs, stage_pairs
        if not stage_pairs:
            pack = (
                "# 感情阶段互动素材（retrieve_emotion）\n\n"
                "未能从 character_bible 解析双方感情阶段，跳过抽取。"
            )
            return pack, arcs, stage_pairs

        keys, advanced_keys, fallback_keys = self._candidate_keys(stage_pairs)
        samples = self._sample(
            keys=keys,
            advanced_keys=advanced_keys,
            fallback_keys=fallback_keys,
            seed=seed,
        )
        pack = self.format_pack(arcs=arcs, stage_pairs=stage_pairs, samples=samples)
        return pack, arcs, stage_pairs


def run_retrieve_emotion(
    workspace_dir: str | Path,
    *,
    seed: int = DEFAULT_RETRIEVAL_SEED,
    rules_path: str = DEFAULT_EMOTION_RULES_PATH,
    samples_per_category: int = DEFAULT_SAMPLES_PER_CATEGORY,
    min_total_samples: int = DEFAULT_MIN_TOTAL_SAMPLES,
) -> Path:
    """读 character_bible → 解析双方阶段 → 抽感情库 → 落盘 retrieval_emotion.md。"""
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    bible_path = workspace / CHARACTER_BIBLE_FILENAME
    out_path = workspace / RETRIEVAL_EMOTION_FILENAME

    if not bible_path.is_file():
        raise FileNotFoundError(f"缺少 character_bible：{bible_path}")

    character_bible = bible_path.read_text(encoding="utf-8")
    retriever = EmotionRetriever(
        rules_path=rules_path,
        samples_per_category=samples_per_category,
        min_total_samples=min_total_samples,
    )
    pack, arcs, stage_pairs = retriever.retrieve_from_character_bible(
        character_bible,
        seed=seed,
    )
    out_path.write_text(pack, encoding="utf-8")

    meta = {
        "arcs": [
            {
                "a_name": a.a_name,
                "b_name": a.b_name,
                "start": a.start,
                "end": a.end,
            }
            for a in arcs
        ],
        "stage_pairs": [f"{a}|{b}" for a, b in stage_pairs],
        "sample_count": len(
            [line for line in pack.splitlines() if re.match(r"^\d+\.\s+\[", line)]
        ),
        "seed": seed,
        "rules_path": str(Path(rules_path).expanduser().resolve()),
        "output": str(out_path),
    }
    meta_path = workspace / "retrieval_emotion_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
