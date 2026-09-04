from __future__ import annotations
import argparse
import inspect
import json
import logging
import os
import random
import re
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Protocol
from semantic_flow_sdk import OpenAIProxy
from utils import code_lab, extract_json_from_advice_file
from prompt_loader import load_prompt, render_prompt

FRAMEWORK2_ROOT = os.path.dirname(os.path.abspath(__file__))
PLAN_STORE_DIR = os.path.join(FRAMEWORK2_ROOT, "plan_store")
AGENT_WORKSPACE_DIR = os.path.join(FRAMEWORK2_ROOT, "agent_workspace")
DEFAULT_WORLDVIEW_FILE = "世界观.txt"
DEFAULT_HOOK_SKILL_FILE = "hook_SKILL.md"
DEFAULT_REVERSAL_SKILL_FILE = "reversal_SKILL.md"
DEFAULT_SKILL_DIR = os.environ.get(
    "AGENT_SKILL_DIR",
    r"/data/flux/zhangruizhi/MiroThinker/skill",
)
SKILL_FILE_SUFFIX = "best_skill.md"
RELATIONSHIP_RULES_FILE = os.environ.get(
    "AGENT_RELATIONSHIP_RULES_FILE",
    r"/data/flux/zhangruizhi/SKILL/reference_关系提取/关系规则库_聚类.json",
)
DEFAULT_EPISODE_COUNT = 60
WORLD_ENRICHMENT_TEMPERATURE = 0.1
DEFAULT_WORKER_TEMPERATURE = 0.1
EPISODES_PER_BATCH = 10
OUTLINE_WORDS_MIN = 2000
EPISODE_BODY_SENTENCES_MIN = 4
EPISODE_BODY_SENTENCES_MAX = 7
EPISODE_ATOMIC_BEATS_MIN = 3
EPISODE_STATE_CHANGES_MIN = 2
# 批次大纲的素材供给量：段落数与事件节拍数按集数标定，供 division 每集切 2 段。
OUTLINE_PARA_MIN = EPISODES_PER_BATCH * 2
OUTLINE_BEATS_MIN = EPISODES_PER_BATCH * EPISODE_ATOMIC_BEATS_MIN
# 单段超过此长度基本等于把一个事件铺陈拉长，而不是写出新事件。
OUTLINE_PARA_CHARS_MAX = 200
DEFAULT_OUTLINE_MODEL = "gemini-3.7-flash"
DEFAULT_DIVISION_MODEL = "claude-sonnet-5-lw"
DEFAULT_EPISODE_MODEL = "claude-4.6-opus-qiniu"
DEFAULT_STORY_PLAN_MODEL = "gemini-3.7-flash"#"gemini-3-flash-preview"#
DEFAULT_KNOWLEDGE_RETRIEVER_MODEL = "gemini-3.7-flash"#"gemini-3-flash-preview"#
JUDGE_PASS_SCORE_THRESHOLD = 85  # Judge 高分仍不能覆盖程序化硬性检查
STORY_PLAN_ARC_RETRY_MAX = 3  # 每个十集弧独立重试上限
logger = logging.getLogger(__name__)
_llm_client: Any | None = None

class LLMCall(Protocol):
    """Minimal injectable interface used by planner/judge/orchestrator calls."""

    def __call__(
        self,
        prompt: str,
        model: str,
        **kwargs: Any,
    ) -> tuple[str | None, str]: ...

def _get_llm_client() -> Any:
    """Create the chat client lazily so importing this module has no network side effects."""
    global _llm_client
    if _llm_client is None:
        _llm_client = OpenAIProxy()
    return _llm_client

# 仅当源世界观出现这些关键词时，才注入拜师/学艺/工序准入类规则，避免无关题材被硬套。
APPRENTICESHIP_TRIGGER_KEYWORDS = ("拜师",)

def _plan_has_apprenticeship(plan: "Plan") -> bool:
    text = (plan.input_content or "") + "\n" + "\n".join(
        str(v) for v in (plan.source_files or {}).values()
    )
    return any(keyword in text for keyword in APPRENTICESHIP_TRIGGER_KEYWORDS)

FIDELITY_RULES = load_prompt("common/fidelity_rules.md")

STORYLINE_PHASE_RULES_BASE = load_prompt("common/storyline_phase_rules.md")

STORYLINE_PHASE_RULES_APPRENTICESHIP = load_prompt("common/storyline_phase_rules_apprenticeship.md")

def _storyline_phase_rules(has_apprenticeship: bool) -> str:
    if not has_apprenticeship:
        return STORYLINE_PHASE_RULES_BASE
    # 把学艺规则插在“写完一条再写一条”之后，保持原阅读顺序。
    lines = STORYLINE_PHASE_RULES_BASE.splitlines()
    insert_at = 3  # 标题 + 硬边界 + 写完一条再写一条
    return "\n".join(lines[:insert_at] + STORYLINE_PHASE_RULES_APPRENTICESHIP.splitlines() + lines[insert_at:])

SHORT_DRAMA_SOCIAL_RULES = load_prompt("common/short_drama_social_rules.md")

MASK_IDENTITY_BOUNDARY_RULES = load_prompt("common/mask_identity_boundary_rules.md")

SWEET_ROMANCE_HOOK_RULES = load_prompt("common/sweet_romance_hook_rules.md")

SCENE_VARIETY_RULES = load_prompt("common/scene_variety_rules.md")

DRAMA_QUALITY_RULES = load_prompt("common/drama_quality_rules.md")

# REVERSAL_HOOK_DIGEST = load_prompt("common/reversal_hook_digest.md")

WORLD_BIBLE_RULES_BASE = load_prompt("stages/01_world_bible.md")

WORLD_BIBLE_RULES_APPRENTICESHIP = load_prompt("stages/01_world_bible_apprenticeship.md")

def _world_bible_rules(has_apprenticeship: bool) -> str:
    if not has_apprenticeship:
        return WORLD_BIBLE_RULES_BASE
    lines = WORLD_BIBLE_RULES_BASE.splitlines()
    # 插在“输入范围”之后
    return "\n".join(lines[:3] + [WORLD_BIBLE_RULES_APPRENTICESHIP.rstrip()] + lines[3:]) + "\n"

WORLD_BIBLE_RULES = WORLD_BIBLE_RULES_BASE

STORY_EXPANSION_RULES_BASE = load_prompt("stages/03_story_expansion.md")

STORY_EXPANSION_RULES_APPRENTICESHIP = load_prompt("stages/03_story_expansion_apprenticeship.md")

def _story_expansion_event_budget(episode_count: int = DEFAULT_EPISODE_COUNT) -> tuple[int, int, int]:
    """故事扩展事件池数量：与 stages/03_story_expansion.md 对齐，固定 10 条主事件。"""
    _ = episode_count
    return 5, 10, 10

def _story_expansion_rules(
    has_apprenticeship: bool,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> str:
    arc_count, min_events, max_events = _story_expansion_event_budget(episode_count)
    base = STORY_EXPANSION_RULES_BASE.format(
        episode_count=episode_count,
        arc_count=arc_count,
        min_events=min_events,
        max_events=max_events,
    )
    if not has_apprenticeship:
        return base
    lines = base.splitlines()
    # 插在“覆盖要求”之后、“创新只能来自…”之前
    insert_at = next(
        (i + 1 for i, line in enumerate(lines) if "覆盖要求" in line),
        7,
    )
    return "\n".join(
        lines[:insert_at]
        + STORY_EXPANSION_RULES_APPRENTICESHIP.splitlines()
        + lines[insert_at:]
    )

STORY_EXPANSION_RULES = STORY_EXPANSION_RULES_BASE

CHARACTER_BIBLE_RULES_BASE = load_prompt("stages/02_character_bible.md")

CHARACTER_BIBLE_RULES_APPRENTICESHIP = load_prompt("stages/02_character_bible_apprenticeship.md")

def _character_bible_rules(has_apprenticeship: bool) -> str:
    if not has_apprenticeship:
        return CHARACTER_BIBLE_RULES_BASE
    lines = CHARACTER_BIBLE_RULES_BASE.splitlines()
    return "\n".join(lines[:2] + [CHARACTER_BIBLE_RULES_APPRENTICESHIP.rstrip()] + lines[2:])

CHARACTER_BIBLE_RULES = CHARACTER_BIBLE_RULES_BASE

STORY_PLAN_RULES_BASE = load_prompt("stages/04_story_plan.md")

STORY_PLAN_RULES_APPRENTICESHIP = load_prompt("stages/04_story_plan_apprenticeship.md")

def _story_plan_rules(has_apprenticeship: bool) -> str:
    if not has_apprenticeship:
        return STORY_PLAN_RULES_BASE
    lines = STORY_PLAN_RULES_BASE.splitlines()
    # 插在钩子承接规则之后、禁专业知识之前
    insert_at = next(
        (i + 1 for i, line in enumerate(lines) if "上一批留下的钩子" in line),
        10,
    )
    return "\n".join(lines[:insert_at] + STORY_PLAN_RULES_APPRENTICESHIP.splitlines() + lines[insert_at:])

STORY_PLAN_RULES = STORY_PLAN_RULES_BASE

EPISODE_WRITE_RULES = load_prompt("stages/08_episode_writing.md")

BATCH_OUTLINE_RULES_BASE = render_prompt(
    "stages/05_batch_outline.md",
    OUTLINE_WORDS_MIN=OUTLINE_WORDS_MIN,
    OUTLINE_PARA_MIN=OUTLINE_PARA_MIN,
    OUTLINE_BEATS_MIN=OUTLINE_BEATS_MIN,
)

BATCH_OUTLINE_RULES_APPRENTICESHIP = load_prompt("stages/05_batch_outline_apprenticeship.md")

def _batch_outline_rules(has_apprenticeship: bool) -> str:
    if not has_apprenticeship:
        return BATCH_OUTLINE_RULES_BASE
    lines = BATCH_OUTLINE_RULES_BASE.splitlines()
    # 插在多视角规则之后、结果表现之前
    insert_at = next(
        (i for i, line in enumerate(lines) if line.startswith("* 结果表现：")),
        len(lines),
    )
    return "\n".join(
        lines[:insert_at] + BATCH_OUTLINE_RULES_APPRENTICESHIP.splitlines() + lines[insert_at:]
    )

BATCH_OUTLINE_RULES = BATCH_OUTLINE_RULES_BASE

CONTINUITY_MEMORY_RULES = load_prompt("stages/06_continuity_memory.md")

EPISODE_DIVISION_RULES = render_prompt(
    "stages/07_episode_division.md",
    EPISODE_ATOMIC_BEATS_MIN=EPISODE_ATOMIC_BEATS_MIN,
    EPISODE_STATE_CHANGES_MIN=EPISODE_STATE_CHANGES_MIN,
)

# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StorySkill:
    """A trusted, local genre/type instruction selected for the current story."""

    story_type: str
    file_name: str
    source_path: str
    content: str

class StorySkillRegistry:
    """Discover and route local ``*best_skill.md`` story skills."""

    def __init__(self, skill_dir: str = DEFAULT_SKILL_DIR):
        self.skill_dir = os.path.realpath(skill_dir)

    def discover(self) -> dict[str, str]:
        if not os.path.isdir(self.skill_dir):
            return {}
        found: dict[str, str] = {}
        for name in sorted(os.listdir(self.skill_dir)):
            if not name.endswith(SKILL_FILE_SUFFIX):
                continue
            story_type = name[: -len(SKILL_FILE_SUFFIX)].strip()
            if not story_type:
                continue
            path = os.path.realpath(os.path.join(self.skill_dir, name))
            if path.startswith(self.skill_dir + os.sep) and os.path.isfile(path):
                found[story_type] = path
        return found

    def select_many(
        self,
        explicit_types: Any = None,
    ) -> list[StorySkill]:
        """Load skills only for explicitly requested story types."""
        available = self.discover()
        selected_types = _parse_story_types(explicit_types)
        if not selected_types:
            return []
        missing = [story_type for story_type in selected_types if story_type not in available]
        if missing:
            options = "、".join(sorted(available)) or "（skill 目录为空或不存在）"
            raise ValueError(
                f"未找到故事类型 skill：{'、'.join(missing)}。可用类型：{options}"
            )

        skills: list[StorySkill] = []
        for selected_type in selected_types:
            path = available[selected_type]
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            if not content.strip():
                raise ValueError(f"故事类型 skill 为空：{path}")
            skills.append(
                StorySkill(
                    story_type=selected_type,
                    file_name=os.path.basename(path),
                    source_path=path,
                    content=content,
                )
            )
        return skills

class KnowledgeRetriever:
    """用 LLM API 对世界观主题做 QA，产出可用于剧本扩写的背景知识包。"""

    def __init__(self, model: str = DEFAULT_KNOWLEDGE_RETRIEVER_MODEL):
        self.model = model.strip() or DEFAULT_KNOWLEDGE_RETRIEVER_MODEL

    def retrieve(self, worldview: str) -> str:
        """通过 API QA 整理背景知识包。"""
        worldview_excerpt = worldview if worldview else "（无世界观正文）"
        prompt = render_prompt(
    "stages/00_knowledge_retrieval.md",
    WORLDVIEW_EXCERPT=worldview_excerpt,
)
        try:
            _, text = code_lab(prompt, model=self.model)
            pack = (text or "").strip()
            if pack:
                if not pack.lstrip().startswith("#"):
                    pack = f"# 世界观知识检索包\n\n{pack}"
                return pack
        except Exception as exc:
            logger.warning("KnowledgeRetriever QA failed: %s", type(exc).__name__)
        return "# 世界观知识检索包\n\n知识 QA 补全失败。"


class RelationshipEventRetriever:
    """按「A对B阶段|B对A阶段」检索甜宠互动行为规则库。"""

    STAGE_NAMES = ("敌对", "排斥", "无感", "注意", "在意", "动心", "确认", "深情", "疏离")
    LATE_STAGES = frozenset({"确认", "深情"})
    CARETAKING_MARKERS = ("包扎", "送热", "热食", "热牛奶", "披外套", "挡刀", "擦药")
    TENSION_MARKERS = ("误会", "误以为", "假扮", "装成", "命令", "警告", "交易", "演戏", "误判")
    LATE_INTIMACY_MARKERS = (
        "床上", "床榻", "上床", "情欲", "欢好", "缠绵", "宽衣", "肚兜", "春宵", "情趣",
    )
    # 无阶段上下文时的兜底关系对：早期弧不灌确认/深情，避免规划一上来就被带到恋人模式。
    DEFAULT_PAIRS_EARLY = (
        ("排斥", "排斥"), ("排斥", "注意"), ("注意", "注意"),
        ("注意", "在意"), ("在意", "在意"), ("在意", "动心"), ("动心", "动心"),
    )
    DEFAULT_PAIRS_FULL = DEFAULT_PAIRS_EARLY + (("动心", "确认"), ("确认", "确认"))

    def __init__(
        self,
        skill_dir: str = DEFAULT_SKILL_DIR,
        rules_path: str = RELATIONSHIP_RULES_FILE,
    ):
        self.skill_dir = os.path.realpath(skill_dir)
        self.rules_path = os.path.realpath(rules_path)
        # 关系对 key -> 该 key 下的行为聚类，每个聚类含类别名与若干条行为规则。
        self._pairs: dict[str, list[dict[str, Any]]] = {}
        self._loaded = False

    @classmethod
    def _is_late_intimacy(cls, rule: str) -> bool:
        return any(marker in rule for marker in cls.LATE_INTIMACY_MARKERS)

    @classmethod
    def _is_caretaking(cls, rule: str) -> bool:
        return any(marker in rule for marker in cls.CARETAKING_MARKERS)

    @classmethod
    def _has_tension(cls, rule: str) -> bool:
        return any(marker in rule for marker in cls.TENSION_MARKERS)

    @classmethod
    def _pop_priority(cls, rule: str) -> int:
        # Higher is popped first. Prefer tension intimacy; bury caretaking pipelines.
        if cls._has_tension(rule):
            return 2
        if cls._is_caretaking(rule):
            return 0
        return 1

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not os.path.isfile(self.rules_path):
            logger.warning("Relationship rules file missing: %s", self.rules_path)
            return
        try:
            with open(self.rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("RelationshipEventRetriever load failed: %s", type(exc).__name__)
            return
        rules = data.get("规则") if isinstance(data, dict) else None
        if not isinstance(rules, dict):
            logger.warning("Relationship rules file has no 「规则」 mapping: %s", self.rules_path)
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
                    for t in cluster.get("行为规则") or []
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

    @classmethod
    def _stages_in_order(cls, text: str) -> list[str]:
        return re.findall("|".join(cls.STAGE_NAMES), text or "")

    @classmethod
    def _extract_stages(cls, text: str) -> list[str]:
        """从 character_bible 弧表或 story_plan 标注提取出现过的感情阶段（去重、按阶段序）。"""
        if not text:
            return []
        found: list[str] = []

        def _add(stage: str) -> None:
            if stage and stage not in found:
                found.append(stage)

        # 优先结构化字段，避免「谁为何需要/排斥他」等正文误命中阶段名。
        # 开始/结束阶段只取括号说明前的主阶段，避免「动心（…短暂疏离…）」误收疏离。
        for pattern in (
            r"(?:开始|结束)阶段[*\s]*[：:]\s*([^\n]+)",
            r"本段(?:开始|结束)时的感情阶段[*\s]*[：:]\s*([^\n]+)",
        ):
            for m in re.finditer(pattern, text):
                raw = m.group(1)
                head = re.split(r"[（(]", raw, maxsplit=1)[0]
                got_any = False
                for segment in re.split(r"[；;]", head):
                    seg_stages = cls._stages_in_order(segment)
                    if seg_stages:
                        _add(seg_stages[0])
                        got_any = True
                if not got_any:
                    fallback = cls._stages_in_order(raw)
                    if fallback:
                        _add(fallback[0])

        if not found:
            for line in text.splitlines():
                if "感情阶段" not in line:
                    continue
                for stage in cls._stages_in_order(line):
                    _add(stage)

        order = {name: i for i, name in enumerate(cls.STAGE_NAMES)}
        return sorted(found, key=lambda s: order.get(s, 99))

    @classmethod
    def _extract_stage_pairs(cls, text: str) -> list[tuple[str, str]]:
        """从弧标注解析「A对B|B对A」阶段对，兼容 `**本段开始时的感情阶段**：` 的加粗写法。"""
        if not text:
            return []
        pairs: list[tuple[str, str]] = []
        for m in re.finditer(r"本段(开始|结束)时的感情阶段[*\s]*[：:]\s*([^\n]+)", text):
            boundary, line = m.group(1), m.group(2)
            sides: list[str] = []
            for segment in re.split(r"[；;]", line):
                stages = cls._stages_in_order(segment)
                if stages:
                    # 「无感 → 注意」这类段内迁移：开始取首态，结束取末态。
                    sides.append(stages[0] if boundary == "开始" else stages[-1])
            if not sides:
                continue
            pairs.append((sides[0], sides[1]) if len(sides) >= 2 else (sides[0], sides[0]))

        if not pairs:
            # 无弧标注时退到人物设定里的感情阶段表，按同阶段对取样。
            for stage in cls._extract_stages(text):
                pairs.append((stage, stage))

        deduped: list[tuple[str, str]] = []
        for pair in pairs:
            if pair not in deduped:
                deduped.append(pair)
        return deduped

    def _keys_for_stage(self, stage: str, stage_set: set[str]) -> list[str]:
        """单阶段候选关系对：同阶段精确对优先，再双侧均在 bible 阶段集内，最后单侧命中。"""
        exact = f"{stage}|{stage}"
        exact_keys = [exact] if exact in self._pairs else []
        both = [
            key
            for key in self._pairs
            if key not in exact_keys
            and stage in key.split("|")
            and all(s in stage_set for s in key.split("|"))
        ]
        either = [
            key
            for key in self._pairs
            if key not in exact_keys
            and key not in both
            and stage in key.split("|")
        ]
        return exact_keys + both + either

    def _planning_pair_keys(self, stages: list[str]) -> list[str]:
        """story_planning 取样 key：精确同阶段 + STAGE_NAMES 上下相邻阶段对（双向）。"""
        order = {name: i for i, name in enumerate(self.STAGE_NAMES)}
        keys: list[str] = []

        def _add(key: str) -> None:
            if key in self._pairs and key not in keys:
                keys.append(key)

        staged = [s for s in stages if s in order]
        for stage in staged:
            _add(f"{stage}|{stage}")
        for i, a in enumerate(staged):
            for b in staged[i + 1 :]:
                if abs(order[a] - order[b]) != 1:
                    continue
                _add(f"{a}|{b}")
                _add(f"{b}|{a}")
        return keys

    def _candidate_tiers(self, stage_pairs: list[tuple[str, str]]) -> list[list[str]]:
        """按命中精度分层：精确阶段对 > 双侧阶段命中 > 单侧阶段命中。"""
        stage_set = {s for pair in stage_pairs for s in pair}
        exact: list[str] = []
        for a, b in stage_pairs:
            for key in (f"{a}|{b}", f"{b}|{a}"):
                if key in self._pairs and key not in exact:
                    exact.append(key)
        both = [
            key
            for key in self._pairs
            if key not in exact and all(s in stage_set for s in key.split("|"))
        ]
        either = [
            key
            for key in self._pairs
            if key not in exact
            and key not in both
            and any(s in stage_set for s in key.split("|"))
        ]
        tiers = [tier for tier in (exact, both, either) if tier]
        return tiers or [list(self._pairs)]

    @staticmethod
    def _extract_keywords(text: str, limit: int = 12) -> list[str]:
        stop = {"本段", "阶段", "事件", "角色", "关系", "目标", "行动", "状态", "发展", "危机", "主线"}
        tokens = re.findall(r"[\u4e00-\u9fff]{2,6}", text or "")
        freq: dict[str, int] = {}
        for token in tokens:
            if token in stop:
                continue
            freq[token] = freq.get(token, 0) + 1
        ranked = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
        return [token for token, _ in ranked[:limit]]

    def _format_pack(
        self,
        *,
        stage_pairs: list[tuple[str, str]],
        samples: list[dict[str, Any]],
        max_items: int,
        usage_hint: str = "",
        stages: list[str] | None = None,
        per_stage_quota: int | None = None,
    ) -> str:
        if not samples:
            return "# 甜宠关系事件候选库（RAG）\n\n未检索到可用样本，按甜宠 Skill 正常生成。"
        shown = samples[:max_items]
        pair_label = "、".join(f"{a}|{b}" for a, b in stage_pairs)
        hit_keys: list[str] = []
        for item in shown:
            key = str(item.get("pair", ""))
            if key and key not in hit_keys:
                hit_keys.append(key)
        lines = [
            "# 甜宠关系事件候选库（RAG）",
            "",
            f"- 检索阶段对（A对B|B对A）：{pair_label or '未指定（按甜宠主阶段混采）'}",
            f"- 命中关系对：{'、'.join(hit_keys)}",
            "- 规则中的 A/B 是抽象角色指代，必须替换成本项目角色并按人设改写。",
            "- 仅作素材参考：可改写，不得照抄；不得新增世界观未有人物/机制，不得改写既定主线结果。",
        ]
        if stages and per_stage_quota:
            lines.append(
                f"- 按精确同阶段 + 上下相邻阶段对分桶；"
                f"每个 key 最多 {per_stage_quota} 条"
                f"（优先不同类别各 1 条，不足再补同 key 其他内容），共 {len(shown)} 条。"
            )
        if usage_hint:
            lines.append(f"- 使用提示：{usage_hint}")
        lines.append("")

        if stages and any(item.get("stage") for item in shown):
            # story_planning：按关系对 key 分节（精确同阶段 + 相邻阶段）。
            by_key: dict[str, list[dict[str, Any]]] = {}
            key_order: list[str] = []
            for item in shown:
                key = str(item.get("stage") or item.get("pair") or "").strip()
                if not key:
                    continue
                if key not in by_key:
                    by_key[key] = []
                    key_order.append(key)
                by_key[key].append(item)
            n = 0
            for key in key_order:
                bucket = by_key.get(key) or []
                if not bucket:
                    continue
                lines.append(f"## 关系对：{key}（{len(bucket)} 条）")
                for item in bucket:
                    n += 1
                    pair = str(item.get("pair", "")).strip() or "未知"
                    category = str(item.get("category", "")).strip() or "未命名"
                    rule = str(item.get("rule", "")).strip()
                    lines.append(f"{n}. [{pair}] 类别：{category}｜{rule}")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        for i, item in enumerate(shown, 1):
            pair = str(item.get("pair", "")).strip() or "未知"
            category = str(item.get("category", "")).strip() or "未命名"
            rule = str(item.get("rule", "")).strip()
            lines.append(f"{i}. [{pair}] 类别：{category}｜{rule}")
        return "\n".join(lines)

    def _quota_and_hint_for_step(self, step: "PlanStep") -> tuple[int, str]:
        if step.step_type == "story_enrichment":
            return (
                12,
                "优先用于「关系验证」类事件种子：覆盖排斥/注意→在意→动心→确认的多样互动；"
                "早期阶段优先改写成误判、假扮、命令式接触或意外吻，禁止五阶段都写成挡险包扎/送热食；"
                "**必须按 character_bible 人设改写**后再写入事件池，"
                "只借行为类别与情感节拍，不得照搬规则里的 A/B 动作细节。",
            )
        if step.step_type == "story_planning":
            # 每个关系对 key 配额：精确同阶段 + 上下相邻阶段对，各 8 条。
            return (
                8,
                "按 character_bible 出现的感情阶段，取精确同阶段关系对（如 深情|深情），"
                "以及上下相邻阶段对（如 动心|确认、确认|深情、深情|疏离 及反向）；"
                "每个 key 优先抽 8 个不同类别各 1 条，类别不足再用同 key 其他内容补满 8 条；"
                "只借行为类别，不要照搬照顾/包扎/深情接吻场面；"
                "各弧允许的亲密行为必须换手段，早期弧优先误判换装、假扮、命令式触碰；"
                "**必须按人设改写**样本后再落地。",
            )
        if step.step_type == "outline_batch":
            return (
                5,
                "优先丰富本批互动描写，**必须按人设改写**；不得把样本改回挡险包扎流水线，"
                "不得改变 story_plan 既定走向与结果。",
            )
        return 5, ""

    PER_STAGE_QUOTA_STEPS = frozenset({"story_planning"})

    def _build_queues(
        self,
        *,
        keys: list[str],
        allow_late: bool,
        keywords: list[str],
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        """每个关系对一个取样队列，队列内在各行为聚类之间轮转。"""
        queues: list[dict[str, Any]] = []
        for key in keys:
            clusters: list[dict[str, Any]] = []
            for cluster in self._pairs.get(key, []):
                rules = cluster["rules"]
                if not allow_late:
                    kept = [r for r in rules if not self._is_late_intimacy(r)]
                    rules = kept or rules
                rules = list(rules)
                rng.shuffle(rules)
                # 末位先出：优先带张力的规则，其次命中上下文关键词的规则。
                rules.sort(
                    key=lambda r: (
                        self._pop_priority(r),
                        1 if keywords and any(k in r for k in keywords) else 0,
                    )
                )
                clusters.append({"category": cluster["category"], "rules": rules})
            if not clusters:
                continue
            rng.shuffle(clusters)
            queues.append({"pair": key, "clusters": clusters, "cursor": 0})
        return queues

    @staticmethod
    def _pop_next(queue: dict[str, Any]) -> dict[str, Any] | None:
        """从关系对队列里取下一条规则，聚类之间轮转以免同类扎堆。"""
        clusters = queue["clusters"]
        for _ in range(len(clusters)):
            cluster = clusters[queue["cursor"] % len(clusters)]
            queue["cursor"] += 1
            if cluster["rules"]:
                return {
                    "pair": queue["pair"],
                    "category": cluster["category"],
                    "rule": cluster["rules"].pop(),
                }
        return None

    def _select_from_keys(
        self,
        *,
        keys: list[str],
        allow_late: bool,
        keywords: list[str],
        rng: random.Random,
        quota: int,
        used_rules: set[str] | None = None,
        stage_tag: str = "",
    ) -> list[dict[str, Any]]:
        """在给定关系对 key 集合内轮转取样，优先类别不重复。"""
        if quota <= 0 or not keys:
            return []
        used_categories: set[str] = set()
        selected: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        seen_rules = used_rules if used_rules is not None else set()

        queues = self._build_queues(
            keys=keys, allow_late=allow_late, keywords=keywords, rng=rng
        )
        while len(selected) < quota and queues:
            progressed = False
            for queue in list(queues):
                item = self._pop_next(queue)
                if item is None:
                    queues.remove(queue)
                    continue
                progressed = True
                rule = str(item.get("rule") or "")
                if rule in seen_rules:
                    continue
                if item["category"] in used_categories:
                    deferred.append(item)
                    continue
                used_categories.add(item["category"])
                seen_rules.add(rule)
                if stage_tag:
                    item = {**item, "stage": stage_tag}
                selected.append(item)
                if len(selected) >= quota:
                    break
            if not progressed:
                break

        if len(selected) < quota and deferred:
            rng.shuffle(deferred)
            for item in deferred:
                rule = str(item.get("rule") or "")
                if rule in seen_rules:
                    continue
                seen_rules.add(rule)
                if stage_tag:
                    item = {**item, "stage": stage_tag}
                selected.append(item)
                if len(selected) >= quota:
                    break
        return selected

    def retrieve_for_step(
        self,
        *,
        step: "PlanStep",
        plan_id: str,
        context_text: str = "",
    ) -> str:
        self._ensure_loaded()
        if not self._pairs:
            return "# 甜宠关系事件候选库（RAG）\n\n关系规则库不可用，按甜宠 Skill 正常生成。"

        rng = random.Random(f"{plan_id}:{step.id}:{step.step_type}")
        per_bucket_quota, usage_hint = self._quota_and_hint_for_step(step)
        keywords = (
            self._extract_keywords(context_text)
            if step.step_type == "outline_batch"
            else []
        )

        # story_planning：精确同阶段 + 上下相邻阶段对，每个 key 抽 N 条。
        if step.step_type in self.PER_STAGE_QUOTA_STEPS:
            stages = self._extract_stages(context_text)
            if not stages:
                stages = []
                for a, b in self.DEFAULT_PAIRS_EARLY:
                    for stage in (a, b):
                        if stage not in stages:
                            stages.append(stage)
            pair_keys = self._planning_pair_keys(stages)
            stage_pairs: list[tuple[str, str]] = []
            for key in pair_keys:
                parts = key.split("|", 1)
                if len(parts) == 2:
                    stage_pairs.append((parts[0], parts[1]))
            selected: list[dict[str, Any]] = []
            for key in pair_keys:
                sides = key.split("|", 1)
                allow_late = any(s in self.LATE_STAGES for s in sides)
                # 每个 key 独立配额：优先不同类别各 1 条，不足再同 key 补满。
                bucket = self._select_from_keys(
                    keys=[key],
                    allow_late=allow_late,
                    keywords=keywords,
                    rng=rng,
                    quota=per_bucket_quota,
                    used_rules=set(),
                    stage_tag=key,
                )
                selected.extend(bucket)
            return self._format_pack(
                stage_pairs=stage_pairs,
                samples=selected,
                max_items=len(selected),
                usage_hint=usage_hint,
                stages=stages,
                per_stage_quota=per_bucket_quota,
            )

        stage_pairs = self._extract_stage_pairs(context_text)
        if not stage_pairs:
            # 无阶段上下文时不要一上来灌确认/深情的床榻规则，避免早期规划被带跑。
            stage_pairs = list(self.DEFAULT_PAIRS_FULL)

        allow_late = any(s in self.LATE_STAGES for pair in stage_pairs for s in pair)
        tiers = self._candidate_tiers(stage_pairs)
        quota = per_bucket_quota

        used_rules: set[str] = set()
        selected: list[dict[str, Any]] = []
        # 逐层取样：先吃透精确阶段对，再退到相邻阶段。层内按关系对轮转，
        # 否则规则条数悬殊（动心|动心 有 649 条）会把小阶段对整个挤掉。
        for tier_index, tier in enumerate(tiers):
            if len(selected) >= quota:
                break
            keys = list(tier)
            if tier_index > 0:
                rng.shuffle(keys)
            need = quota - len(selected)
            selected.extend(
                self._select_from_keys(
                    keys=keys,
                    allow_late=allow_late,
                    keywords=keywords,
                    rng=rng,
                    quota=need,
                    used_rules=used_rules,
                )
            )

        return self._format_pack(
            stage_pairs=stage_pairs,
            samples=selected,
            max_items=quota,
            usage_hint=usage_hint,
        )

class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

class PlanStatus(str, Enum):
    PLANNING = "planning"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class PlanStep:
    id: int
    name: str
    description: str
    success_criteria: str
    agent_count: int = 1
    model: str = ""
    step_type: str = ""
    subtasks: list[str] = field(default_factory=list)
    status: str = StepStatus.PENDING.value
    result: str = ""
    judge_feedback: str = ""
    retry_count: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanStep:
        required = ("id", "name", "description", "success_criteria")
        missing = [key for key in required if key not in d]
        if missing:
            raise ValueError(f"计划步骤缺少字段: {', '.join(missing)}")
        try:
            step_id = int(d["id"])
            agent_count = int(d.get("agent_count", 1))
            retry_count = int(d.get("retry_count", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("id、agent_count、retry_count 必须是整数") from exc
        if step_id < 1:
            raise ValueError("步骤 id 必须大于 0")
        if not 1 <= agent_count <= 3:
            raise ValueError("agent_count 必须在 1~3 之间")
        if retry_count < 0:
            raise ValueError("retry_count 不能为负数")
        status = str(d.get("status", StepStatus.PENDING.value))
        if status not in {item.value for item in StepStatus}:
            raise ValueError(f"未知步骤状态: {status}")
        subtasks = d.get("subtasks", [])
        if not isinstance(subtasks, list) or not all(isinstance(x, str) for x in subtasks):
            raise ValueError("subtasks 必须是字符串列表")
        return cls(
            id=step_id,
            name=str(d["name"]),
            description=str(d["description"]),
            success_criteria=str(d["success_criteria"]),
            agent_count=agent_count,
            model=str(d.get("model", "")),
            step_type=str(d.get("step_type", "")),
            subtasks=subtasks,
            status=status,
            result=str(d.get("result", "")),
            judge_feedback=str(d.get("judge_feedback", "")),
            retry_count=retry_count,
        )

@dataclass
class Plan:
    plan_id: str
    input_content: str
    steps: list[PlanStep] = field(default_factory=list)
    current_step_index: int = 0
    status: str = PlanStatus.PLANNING.value
    methodology_brief: str = ""
    source_files: dict[str, str] = field(default_factory=dict)
    story_types: list[str] = field(default_factory=list)
    skill_files: list[str] = field(default_factory=list)
    skill_source_paths: list[str] = field(default_factory=list)
    skill_contents: list[str] = field(default_factory=list)
    hook_skill_content: str = ""
    reversal_skill_content: str = ""
    knowledge_context: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "input_content": self.input_content,
            "steps": [asdict(s) for s in self.steps],
            "current_step_index": self.current_step_index,
            "status": self.status,
            "methodology_brief": self.methodology_brief,
            "source_files": self.source_files,
            "story_types": self.story_types,
            "skill_files": self.skill_files,
            "skill_source_paths": self.skill_source_paths,
            "skill_contents": self.skill_contents,
            "hook_skill_content": self.hook_skill_content,
            "reversal_skill_content": self.reversal_skill_content,
            "knowledge_context": self.knowledge_context,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Plan:
        required = ("plan_id", "input_content")
        missing = [key for key in required if key not in d]
        if missing:
            raise ValueError(f"计划缺少字段: {', '.join(missing)}")
        status = str(d.get("status", PlanStatus.PLANNING.value))
        if status not in {item.value for item in PlanStatus}:
            raise ValueError(f"未知计划状态: {status}")
        current_step_index = int(d.get("current_step_index", 0))
        raw_steps = d.get("steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError("steps 必须是列表")
        if not 0 <= current_step_index <= len(raw_steps):
            raise ValueError("current_step_index 超出步骤范围")
        return cls(
            plan_id=str(d["plan_id"]),
            input_content=str(d["input_content"]),
            steps=[PlanStep.from_dict(s) for s in raw_steps],
            current_step_index=current_step_index,
            status=status,
            methodology_brief=str(d.get("methodology_brief", "")),
            source_files={str(k): str(v) for k, v in d.get("source_files", {}).items()},
            story_types=_parse_story_types(d.get("story_types", [])),
            skill_files=[str(x) for x in d.get("skill_files", [])],
            skill_source_paths=[str(x) for x in d.get("skill_source_paths", [])],
            skill_contents=[str(x) for x in d.get("skill_contents", [])],
            hook_skill_content=str(d.get("hook_skill_content", "")),
            reversal_skill_content=str(d.get("reversal_skill_content", "")),
            knowledge_context=str(d.get("knowledge_context", "")),
            created_at=d.get("created_at", time.time()),
            updated_at=d.get("updated_at", time.time()),
        )

    @property
    def current_step(self) -> PlanStep | None:
        if 0 <= self.current_step_index < len(self.steps):
            return self.steps[self.current_step_index]
        return None

# ---------------------------------------------------------------------------
# 本地计划表存储
# ---------------------------------------------------------------------------

class PlanStore:
    PLAN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

    def __init__(self, workspace_dir: str):
        self.workspace_dir = os.path.realpath(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)

    @classmethod
    def _validate_plan_id(cls, plan_id: str) -> str:
        if not cls.PLAN_ID_RE.fullmatch(plan_id):
            raise ValueError("plan_id 仅允许 1~64 位字母、数字、下划线或连字符")
        return plan_id

    @staticmethod
    def _atomic_write(path: str, content: str) -> None:
        """Write state atomically so a crash cannot leave a half-written plan."""
        tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def plan_path(self, plan_id: str) -> str:
        return os.path.join(self.workspace_dir, f"plan_{self._validate_plan_id(plan_id)}.json")

    def step_output_path(self, plan_id: str, step_id: int, agent_id: str = "") -> str:
        self._validate_plan_id(plan_id)
        if int(step_id) < 1:
            raise ValueError("step_id 必须大于 0")
        if agent_id and not self.PLAN_ID_RE.fullmatch(agent_id):
            raise ValueError("agent_id 含非法字符")
        suffix = f"_{agent_id}" if agent_id else ""
        return os.path.join(self.workspace_dir, f"step_{step_id}{suffix}_{plan_id}.txt")

    def save(self, plan: Plan) -> str:
        plan.updated_at = time.time()
        path = self.plan_path(plan.plan_id)
        content = json.dumps(plan.to_dict(), ensure_ascii=False, indent=2)
        self._atomic_write(path, content)
        return path

    def load(self, plan_id: str) -> Plan:
        path = self.plan_path(plan_id)
        with open(path, "r", encoding="utf-8") as f:
            return Plan.from_dict(json.load(f))

    def save_step_output(self, plan_id: str, step_id: int, content: str, agent_id: str = "") -> str:
        path = self.step_output_path(plan_id, step_id, agent_id)
        self._atomic_write(path, content)
        return path

# ---------------------------------------------------------------------------
# 子 Agent 文件工具（仅限 framework2 目录）
# ---------------------------------------------------------------------------

_NESTED_TOOL_MARKUP_RE = re.compile(
    r"<use_mcp_tool\b|</use_mcp_tool>|<tool_name>\s*write_file\s*</tool_name>",
    re.I,
)


def _strip_nested_tool_markup(content: str) -> str:
    """正文若混入第二次 write_file / 工具 XML，截到该标记之前，避免把工具调用写进 md。"""
    if not content:
        return content
    match = _NESTED_TOOL_MARKUP_RE.search(content)
    if not match:
        return content
    if match.start() == 0:
        return content
    return content[: match.start()].rstrip()


class WorkerToolkit:
    """子 Agent 可用的本地文件工具：可读 tool_root，仅可写 write_root，禁止访问 blocked_paths。"""

    def __init__(
        self,
        tool_root: str = FRAMEWORK2_ROOT,
        write_root: str | None = None,
        blocked_paths: list[str] | None = None,
        allowed_read_files: list[str] | None = None,
    ):
        self.tool_root = os.path.realpath(tool_root)
        self.write_root = os.path.realpath(write_root or tool_root)
        self.blocked_paths = [os.path.realpath(p) for p in (blocked_paths or [])]
        self.allowed_read_files = allowed_read_files
        if self.write_root != self.tool_root and not self.write_root.startswith(self.tool_root + os.sep):
            raise ValueError("write_root 必须位于 tool_root 内")

    def _check_read_allowed(self, rel_path: str) -> None:
        # None means unrestricted. An empty list deliberately means no file is readable.
        if self.allowed_read_files is None:
            return
        allowed = {p.replace("\\", "/") for p in self.allowed_read_files}
        norm = rel_path.replace("\\", "/")
        if norm not in allowed:
            raise ValueError(
                f"本工作者仅允许读取: {', '.join(sorted(allowed))}，不能读取: {rel_path}"
            )

    def _is_blocked(self, candidate: str) -> bool:
        for blocked in self.blocked_paths:
            if candidate == blocked or candidate.startswith(blocked + os.sep):
                return True
        return False

    def _resolve_path(self, path: str, *, for_write: bool = False) -> str:
        root = self.tool_root
        if not path or path in (".", "./"):
            candidate = root
        elif os.path.isabs(path):
            candidate = os.path.realpath(path)
        else:
            candidate = os.path.realpath(os.path.join(root, path))
        if candidate != root and not candidate.startswith(root + os.sep):
            raise ValueError(f"路径超出允许范围（仅限 {root}）: {path}")
        if self._is_blocked(candidate):
            raise ValueError(f"路径禁止访问（主 Agent 计划区）: {path}")
        if for_write and candidate != self.write_root and not candidate.startswith(self.write_root + os.sep):
            write_rel = os.path.relpath(self.write_root, self.tool_root)
            raise ValueError(
                f"写入路径必须在子 Agent 工作区 {write_rel}/ 下，不能写入: {path}"
            )
        return candidate

    def list_directory(self, sub_path: str = "", max_entries: int = 200) -> str:
        """列出 framework2 目录（或子目录）下的文件与文件夹。"""
        try:
            max_entries = max(1, min(int(max_entries), 1000))
            target = self._resolve_path(sub_path)
            if not os.path.isdir(target):
                return json.dumps({"success": False, "error": f"不是目录: {target}"}, ensure_ascii=False)

            entries = []
            for name in sorted(os.listdir(target))[:max_entries]:
                full = os.path.join(target, name)
                if self._is_blocked(os.path.realpath(full)):
                    continue
                rel = os.path.relpath(full, self.tool_root)
                kind = "dir" if os.path.isdir(full) else "file"
                size = os.path.getsize(full) if kind == "file" else None
                entries.append({"name": name, "path": rel, "type": kind, "size": size})

            return json.dumps({
                "success": True,
                "root": self.tool_root,
                "listing_path": os.path.relpath(target, self.tool_root) or ".",
                "count": len(entries),
                "entries": entries,
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    def read_file(self, file_path: str, max_chars: int = 80000) -> str:
        """读取 framework2 目录下的文本文件。"""
        try:
            max_chars = max(1, min(int(max_chars), 200_000))
            target = self._resolve_path(file_path, for_write=False)
            rel = os.path.relpath(target, self.tool_root)
            self._check_read_allowed(rel)
            if not os.path.isfile(target):
                return json.dumps({"success": False, "error": f"文件不存在: {file_path}"}, ensure_ascii=False)

            with open(target, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            total_len = len(content)
            truncated = total_len > max_chars
            if truncated:
                content = content[:max_chars] + f"\n\n...[已截断，原文共 {total_len} 字符]"

            return json.dumps({
                "success": True,
                "file_path": os.path.relpath(target, self.tool_root),
                "content": content,
                "truncated": truncated,
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e), "file_path": file_path}, ensure_ascii=False)

    def write_file(self, file_path: str, content: str, mode: str = "w") -> str:
        """写入 framework2 目录下的文件。mode: w 覆盖, a 追加。"""
        try:
            if mode not in ("w", "a"):
                return json.dumps({"success": False, "error": "mode 只能是 w 或 a"}, ensure_ascii=False)

            content = _strip_nested_tool_markup(content)
            if _NESTED_TOOL_MARKUP_RE.search(content or ""):
                return json.dumps({
                    "success": False,
                    "error": "content 混入了工具调用标记，已拒绝写入；请只写 Markdown 正文，不要把 <use_mcp_tool> 放进文件。",
                    "file_path": file_path,
                }, ensure_ascii=False)

            target = self._resolve_path(file_path, for_write=True)
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)

            with open(target, mode, encoding="utf-8") as f:
                f.write(content)

            return json.dumps({
                "success": True,
                "file_path": os.path.relpath(target, self.tool_root),
                "bytes_written": len(content.encode("utf-8")),
                "mode": mode,
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e), "file_path": file_path}, ensure_ascii=False)

WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "查看 framework2 工作目录下有哪些文件和子目录",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "sub_path": {"type": "string", "description": "相对 framework2 的子路径，空字符串表示根目录"},
                    "max_entries": {"type": "integer", "description": "最多返回条目数，默认 200"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取 framework2 目录下的文本文件内容",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "file_path": {"type": "string", "description": "相对或绝对路径，须在 framework2 内"},
                    "max_chars": {"type": "integer", "description": "最大读取字符数，默认 80000"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "将内容写入 framework2 目录下的文件。长文档应分批：首次 mode=w，后续 mode=a；同文件重复写入时框架会自动改为追加",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "file_path": {"type": "string", "description": "目标文件路径"},
                    "content": {"type": "string", "description": "要写入的文本内容"},
                    "mode": {
                        "type": "string",
                        "enum": ["w", "a"],
                        "description": "w 覆盖（仅首批），a 追加；同 file_path 第二次起即使用 w 也会自动改为 a",
                    },
                },
                "required": ["file_path", "content"],
            },
        },
    },
]

def _build_tool_registry(toolkit: WorkerToolkit) -> dict[str, Callable[..., str]]:
    return {
        "list_directory": toolkit.list_directory,
        "read_file": toolkit.read_file,
        "write_file": toolkit.write_file,
    }

def _parse_story_types(value: Any) -> list[str]:
    """Normalize CLI/programmatic story types while preserving their order."""
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple, set)) else [value]
    result: list[str] = []
    for item in values:
        for story_type in re.split(r"[\s,，、+;；]+", str(item).strip()):
            if story_type and story_type not in result:
                result.append(story_type)
    return result

def _plan_story_skill_entries(plan: Plan) -> list[tuple[str, str, str, str]]:
    """Return type/file/path/content entries from the plan."""
    count = min(
        len(plan.story_types),
        len(plan.skill_files),
        len(plan.skill_contents),
    )
    return [
        (
            plan.story_types[i],
            plan.skill_files[i],
            plan.skill_source_paths[i] if i < len(plan.skill_source_paths) else "",
            plan.skill_contents[i],
        )
        for i in range(count)
    ]

def _plan_combined_skill_content(plan: Plan) -> str:
    return "\n\n".join(
        f"# 类型 Skill：{story_type}\n\n{content}"
        for story_type, _, _, content in _plan_story_skill_entries(plan)
    )
    
def _extract_json_string_value(raw: str, key: str) -> str:
    """从 JSON 文本中提取 key 对应的字符串值，允许 JSON 不完整或被截断。"""
    m = re.search(rf'"{re.escape(key)}"\s*:\s*"', raw)
    if not m:
        return ""
    i = m.end()
    chars: list[str] = []
    while i < len(raw):
        c = raw[i]
        if c == "\\":
            if i + 1 >= len(raw):
                break
            esc = raw[i + 1]
            if esc == "n":
                chars.append("\n")
            elif esc == "t":
                chars.append("\t")
            elif esc == '"':
                chars.append('"')
            elif esc == "\\":
                chars.append("\\")
            elif esc == "/":
                chars.append("/")
            elif esc == "u" and i + 5 < len(raw):
                try:
                    chars.append(chr(int(raw[i + 2 : i + 6], 16)))
                    i += 4
                except ValueError:
                    chars.append(esc)
            else:
                chars.append(esc)
            i += 2
            continue
        if c == '"':
            break
        chars.append(c)
        i += 1
    return "".join(chars)

def _salvage_write_file_args(tool_block: str) -> dict[str, Any]:
    """从 write_file 工具块中恢复参数（JSON 解析失败或输出被截断时的兜底）。

    允许只有 content、缺少 file_path（由 SubAgent.required_write_path 补全）。
    """
    path_m = re.search(r"<file_path>\s*(.*?)\s*</file_path>", tool_block, re.DOTALL)
    content_m = re.search(r"<content>\s*(.*?)\s*</content>", tool_block, re.DOTALL)
    if path_m and content_m:
        return {
            "file_path": path_m.group(1).strip(),
            "content": _strip_nested_tool_markup(content_m.group(1).strip()),
        }

    path_open = re.search(r"<file_path>\s*(.*?)\s*(?:</file_path>)?", tool_block, re.DOTALL)
    content_open = re.search(r"<content>\s*(.*)", tool_block, re.DOTALL)
    if content_open:
        content = content_open.group(1).strip()
        content = re.sub(r"</content>\s*(?:</use_mcp_tool>)?\s*$", "", content)
        content = _strip_nested_tool_markup(content)
        file_path = path_open.group(1).strip() if path_open else ""
        if content:
            result_tag: dict[str, Any] = {"content": content}
            if file_path:
                result_tag["file_path"] = file_path
            return result_tag

    args_m = re.search(r"<arguments>\s*(.*?)(?:\s*</arguments>|$)", tool_block, re.DOTALL)
    if not args_m:
        return {}
    raw = args_m.group(1).strip()
    if not raw:
        return {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and data.get("content"):
        out = {"content": _strip_nested_tool_markup(str(data["content"]))}
        if data.get("file_path"):
            out["file_path"] = data["file_path"]
        if data.get("mode") in ("w", "a"):
            out["mode"] = data["mode"]
        return out

    file_path = _extract_json_string_value(raw, "file_path")
    content = _extract_json_string_value(raw, "content")
    if content:
        result: dict[str, Any] = {"content": _strip_nested_tool_markup(content)}
        if file_path:
            result["file_path"] = file_path
        mode = _extract_json_string_value(raw, "mode")
        if mode in ("w", "a"):
            result["mode"] = mode
        return result
    return {}

def _parse_tool_call(response_text: str) -> dict[str, Any] | None:
    """解析工具调用；write_file 允许未闭合的截断块（常见于长正文被截断）。"""
    match = re.search(r"<use_mcp_tool>(.*?)</use_mcp_tool>", response_text, re.DOTALL)
    truncated = False
    if not match:
        # 模型输出被截断：只有开标签、没有 </use_mcp_tool>
        match = re.search(r"<use_mcp_tool>(.*)\Z", response_text, re.DOTALL)
        if not match:
            return None
        truncated = True
    content = match.group(1)
    tool_match = re.search(r"<tool_name>(.*?)</tool_name>", content, re.DOTALL)
    args_match = re.search(r"<arguments>(.*?)</arguments>", content, re.DOTALL)
    if not args_match and truncated:
        args_match = re.search(r"<arguments>(.*)\Z", content, re.DOTALL)
    tool_name = tool_match.group(1).strip() if tool_match else None
    if not tool_name:
        return None
    # 截断块只救 write_file；其它工具缺闭合标签时宁可不执行
    if truncated and tool_name != "write_file":
        return None

    arguments: dict[str, Any] = {}
    parse_error = ""
    if tool_name == "write_file":
        arguments = _salvage_write_file_args(content)
    if not arguments and args_match:
        raw = args_match.group(1).strip()
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError as e:
            parse_error = str(e)
            if tool_name == "write_file":
                arguments = _salvage_write_file_args(content)
            else:
                arguments = {}
    elif not arguments and tool_name != "write_file":
        arguments = {}

    result: dict[str, Any] = {"tool_name": tool_name, "arguments": arguments}
    if truncated:
        result["truncated_tool_call"] = True
    if parse_error and not arguments:
        result["parse_error"] = parse_error
    return result

#region generate_worker_tool_prompt
def _generate_worker_tool_prompt(
    tools: list[dict[str, Any]],
    registry: dict[str, Callable[..., str]],
    tool_root: str,
    agent_workspace_rel: str,
    allowed_read_files: list[str] | None = None,
) -> str:
    sections = []
    for tool in tools:
        func = tool["function"]
        name = func["name"]
        doc = inspect.getdoc(registry[name]) or func.get("description", "")
        sections.append(
            f"### Tool: {name}\n{doc}\nInput schema: {json.dumps(func['parameters'], ensure_ascii=False)}\n"
        )

    read_scope = ""
    if allowed_read_files:
        read_scope = (
            f"\n- 本任务**仅允许**通过 read_file 读取以下文件：{', '.join(allowed_read_files)}。"
            "其他文件禁止读取；若已在上下文中预加载，请直接使用，无需重复读取。"
        )

    return render_prompt(
    "system/worker_tools.md",
    TOOL_ROOT=tool_root,
    JOIN_SECTIONS=''.join(sections),
    READ_SCOPE=read_scope,
    AGENT_WORKSPACE_REL=agent_workspace_rel,
)
# endregion 

# ---------------------------------------------------------------------------
# Agent 角色
# ---------------------------------------------------------------------------

def _episode_batches(
    episode_count: int,
    batch_size: int = EPISODES_PER_BATCH,
) -> list[tuple[int, int]]:
    """将总集数按 batch_size 切分为 [(start, end), ...]（1-based，含首尾）。"""
    batches: list[tuple[int, int]] = []
    for start in range(1, episode_count + 1, batch_size):
        end = min(start + batch_size - 1, episode_count)
        batches.append((start, end))
    return batches


def _expected_story_plan_arcs(
    episode_count: int,
    batch_size: int = EPISODES_PER_BATCH,
) -> list[tuple[int, int]]:
    """全剧 Story Plan 必须出现的十集弧列表，与 episode_count 对齐。"""
    return _episode_batches(episode_count, batch_size)


_REVEAL_LEDGER_HEADING = "底牌分层台账"


def _story_plan_ledger_block(text: str) -> str:
    """提取 `### 底牌分层台账` 区块，止于下一个大节标题或首个故事弧标题。"""
    body = text or ""
    head = re.search(
        rf"^\s{{0,3}}(?:#{{1,4}}\s*)?\*{{0,2}}\s*{_REVEAL_LEDGER_HEADING}", body, re.M
    )
    if not head:
        return ""
    rest = body[head.end():]
    cut = re.search(
        r"^#{1,3}(?!#)\s+\S|^#{1,4}\s*[^\n]*?E\d+\s*[-–—]\s*E?\d+[^\n]*故事弧",
        rest,
        re.M | re.I,
    )
    return (body[head.start():head.end() + cut.start()] if cut else body[head.start():]).strip()


def _story_plan_ledger_issues(text: str, episode_count: int) -> list[str]:
    """底牌分层台账缺失或未覆盖全部十集弧时返回失败项。

    逐弧复核无法发现「各弧各自抢底牌」——每弧单看都只揭了一层，合起来却把
    后段悬念提前花光。台账把分配方案显式写进骨架，才能逐弧对账。
    """
    if not _story_plan_arc_ranges_loose(text):
        return []
    ledger = _story_plan_ledger_block(text)
    if not ledger:
        return [
            f"【{_REVEAL_LEDGER_HEADING}缺失】边界表之后必须紧跟 `### {_REVEAL_LEDGER_HEADING}`，"
            "每个十集弧各一行：`E1-E10：揭开＝<本弧唯一新揭的一层>｜保留＝<本弧结束仍不能回答的模糊点>`。"
            "动笔前先把全剧底牌按弧分配完，一弧只许揭一层；前 20% 集数覆盖的弧只能填半张结果。"
            "请补写台账，并让各弧因果链的实际揭露量与台账一致。"
        ]
    missing = [
        f"E{start}-E{end}"
        for start, end in _expected_story_plan_arcs(episode_count)
        if not re.search(rf"E{start}\s*[-–—]\s*E?{end}\b", ledger, re.I)
    ]
    if missing:
        return [
            f"【{_REVEAL_LEDGER_HEADING}不完整】台账缺少这些弧的分层声明：{'、'.join(missing)}。"
            "每个十集弧都要各有一行「揭开＝…｜保留＝…」，否则无法判断底牌是否被提前消耗。"
        ]
    return []


def _story_plan_arc_contract(text: str, start: int, end: int) -> str:
    """本弧的边界表行 + 台账行，作为逐弧复核的分层合同。"""
    pattern = rf"E{start}\s*[-–—]\s*E?{end}\b"
    rows = [
        line.strip()
        for line in (text or "").splitlines()
        if line.lstrip().startswith("|") and re.search(pattern, line, re.I)
    ]
    ledger_rows = [
        line.strip()
        for line in _story_plan_ledger_block(text).splitlines()
        if re.search(pattern, line, re.I)
    ]
    parts: list[str] = []
    if rows:
        parts.append("边界表：\n" + "\n".join(rows))
    if ledger_rows:
        parts.append(f"{_REVEAL_LEDGER_HEADING}：\n" + "\n".join(ledger_rows))
    return "\n".join(parts)


def _story_plan_coverage_issues(
    text: str,
    episode_count: int,
) -> list[str]:
    """Story Plan 未覆盖到 episode_count 时返回硬失败项。"""
    if episode_count < 1:
        return ["episode_count 无效，无法校验 Story Plan 覆盖"]
    expected = _expected_story_plan_arcs(episode_count)
    present = _story_plan_arc_ranges(text)
    missing = [pair for pair in expected if pair not in present]
    if not missing:
        return []
    missing_label = "、".join(f"E{s}-E{e}" for s, e in missing)
    have_label = (
        "、".join(f"E{s}-E{e}" for s, e in sorted(present))
        if present
        else "无"
    )
    return [
        f"Story Plan 必须覆盖 E1-E{episode_count} 全部 {len(expected)} 个十集弧，"
        f"当前仅有：{have_label}；缺少：{missing_label}。"
        f"禁止以残缺计划进入 Outline；请一次性补写全部缺失弧段。"
    ]


def _ep_range_label(start: int, end: int) -> str:
    return f"E{start}" if start == end else f"E{start}-E{end}"

def _find_batch_artifact_file(
    workspace_dir: str, prefix: str, ep_range: tuple[int, int], # 一般是outline  division 
) -> str | None:
    """查找 outline_*/division_* 落盘文件；支持子批次步骤读取全剧批次文件。"""
    if not os.path.isdir(workspace_dir):
        return None
    start, end = ep_range
    exact = os.path.join(workspace_dir, f"{prefix}_{_ep_range_label(start, end)}.md")
    if os.path.isfile(exact):
        return exact
    best: str | None = None
    best_span = -1
    for fname in os.listdir(workspace_dir):
        if not fname.startswith(f"{prefix}_") or not fname.endswith(".md"):
            continue
        m = re.match(rf"{prefix}_E(\d+)-E(\d+)\.md", fname)
        if not m:
            continue
        batch_start, batch_end = int(m.group(1)), int(m.group(2))
        if batch_start <= start and batch_end >= end:
            span = batch_end - batch_start
            if span > best_span:
                best_span = span
                best = os.path.join(workspace_dir, fname)
    return best


# 生成计划
def build_drama_plan(
    plan_id: str,
    input_content: str,
    episode_count: int = DEFAULT_EPISODE_COUNT,
    outline_model: str = DEFAULT_OUTLINE_MODEL,
    division_model: str = DEFAULT_DIVISION_MODEL,
    episode_model: str = DEFAULT_EPISODE_MODEL,
    story_plan_model: str = DEFAULT_STORY_PLAN_MODEL,
) -> Plan:
    """先扩展世界、人物与故事，再完成全剧骨架和批次大纲，最后生成逐集内容。"""
    _, _se_min, _se_max = _story_expansion_event_budget(episode_count)
    steps: list[PlanStep] = [PlanStep(
        id=1,
        name="世界观设定扩展",
        description=(
            "读取世界观.txt 与知识扩展包，扩展各世界的社会结构、组织派系、能力资源、"
            "限制与公共危机；区分源事实、合理推导与创作提案，让世界规则能够持续制造人物选择。"
        ),
        success_criteria=(
            "产出 agent_workspace/world_bible.md，包含分世界设定、组织派系、能力、资源限制、"
            "冲突发生器和待确认创作提案。"
        ),
        agent_count=1,
        model=story_plan_model,
        step_type="world_enrichment",
    ), PlanStep(
        id=2,
        name="人物设定扩展",
        description=(
            "读取世界观.txt 与 world_bible.md，为已有主要角色建立人物设定；"
            "把身世、阶层、职业和组织关系转成个人目标、主动选择与个人线。"
        ),
        success_criteria=(
            "产出 agent_workspace/character_bible.md；每个主要角色与关键配角均有可执行人物卡，"
            "且每人必须含独立「角色设定」字段（出生与成长背景、阶层位置、职业来源、"
            "谁需要/排斥他、公共危机如何压到个人身上），不得只用身份标签或目标表代替；"
            "长线核心对手须同时具备完整人物卡与反派卡；关键配角须有不依附主角命令的个人线与行为边界。"
            "不得因出场错峰表或感情阶段表齐全而放过人物卡字段缺失。"
        ),
        agent_count=1,
        model=story_plan_model,
        step_type="character_enrichment",
    ), PlanStep(
        id=3,
        name="故事大纲扩展",
        description=(
            "读取世界观.txt、world_bible.md 与 character_bible.md，把简短故事方向扩展为"
            f"可支撑全剧的剧情事件池（至少 {_se_min} 个可扩写事件种子）；"
            "补足不同事件、因果后果和长线问题。"
        ),
        success_criteria=(
            "产出 agent_workspace/story_expansion.md，包含源事实、可扩写事件池、"
            f"事件起因去重与禁止擅自确定事项；可扩写事件不少于 {_se_min} 条"
            f"（目标 {_se_min}–{_se_max} 条）。"
        ),
        agent_count=1,
        model=story_plan_model,
        step_type="story_enrichment",
    ), PlanStep(
        id=4,
        name=f"全剧 Story Planner（E1-E{episode_count}）",
        description=(
            f"结合世界观、story_expansion、character_bible、类型叙事 Skill 与知识检索包，"
            f"生成 E1-E{episode_count} 全剧骨架；只规划每十集故事弧、阶段边界、"
            "人物个人线、事件起因分布和伏笔回收；"
            "每个节点写 1–3 句因果短句（动作→回应→局面变化），可标第N集；"
            "禁止拆写正文/反转/钩子三行，反转与集尾切断留给后续 Outline/Division/Episode。"
        ),
        success_criteria=(
            f"产出 agent_workspace/story_plan.md，以十集故事弧覆盖 E1-E{episode_count}；"
            "每个节点为 1–3 句因果短句，明确每个十集边界事件与弧末未决后果；"
            "禁止出现正文/反转/钩子三行字段；"
            "每个十集弧有且仅有一条唯一主线，核心事件须一事结束再写下一件，禁止同弧内多主线并行或未完结即切换；"
            "节点不得换皮复用同一破局手段；每弧至少 2 个节点把关键对抗压缩到公开高压场景；"
            "前 20% 集数不得查清结案、拿到铁证、彻底击垮核心反派或逼出幕后主使，"
            "每弧最多消耗一层底牌，收掉旧危机时须同时暴露一层新未知。"
        ),
        agent_count=1,
        model=story_plan_model,
        step_type="story_planning",
    )]
    step_id = 5
    batches = _episode_batches(episode_count)

    # 第一阶段：每批大纲完成后立即抽取连续性记忆，再进入下一批。
    for start, end in batches:
        label = _ep_range_label(start, end)
        steps.append(PlanStep(
            id=step_id,
            name=f"{label} 批次剧情大纲",
            description=(
                f"阅读本批 story_plan 弧段与最新一版 continuity_*.md"
                f"（不读世界观.txt、world_bible/character_bible/story_expansion，也不读前批 outline），"
                f"为第 {start}-{end} 集撰写连续剧情大纲；"
                + (
                    "正文第一段写主角的身份与处境，其他重要角色在后续段落分场景依次露面展示人设；"
                    if start == 1
                    else ""
                )
                + "优先提高事件密度（每句须含新行动/信息/资源/阻碍/结果/目标）；"
                "不拆逐集条目；以人物互动（含信息差/认知差：误判坏局面→翻出好结果）与下一步打算推进，"
                f"禁空句与环境/细节描写注水；正文至少 {OUTLINE_WORDS_MIN} 字，无字数上限；"
                f"须写满至少 {OUTLINE_PARA_MIN} 个自然段、至少 {OUTLINE_BEATS_MIN} 个独立事件节拍，"
                "一段一件事（每段 120-200 字，含起因、当场动作或对话、落地结果）；"
                "篇幅只靠增加互不相同的事件达标，禁止用动作分解、心理铺垫、背景交代、"
                "他人表情反应把单个事件写长，也不得提前抢下一批剧情凑数。"
            ),
            success_criteria=(
                f"产出 agent_workspace/outline_{label}.md，"
                f"连续叙事覆盖 E{start}-E{end}，无逐集标题，事件密度高、无空句注水；"
                + (
                    "第一段写主角身份与处境，其他重要角色分场景依次露面展示人设；"
                    if start == 1
                    else ""
                )
                + f"正文至少 {OUTLINE_WORDS_MIN} 字（不足不合格），无字数上限；"
                + f"自然段不少于 {OUTLINE_PARA_MIN} 段、独立事件节拍不少于 {OUTLINE_BEATS_MIN} 个，"
                "一段一件事且单段不超过 200 字，无单个事件被拉长充数；"
                "至少三分之一段落属于同场承载多线的复合场次，至少 2 场关键对抗落在公开高压场景；"
                "无查账/走访连续成段、无「甲地→乙地→丙地」式频繁转场流水账；"
                "切断点卡在结果兑现前一秒，无流程性事务预告；"
                "主角有可见的主动试探/交易/反制，女主不被写成被动等待救援者。"
            ),
            agent_count=1,
            model=outline_model,
            step_type="outline_batch",
        ))
        step_id += 1
        steps.append(PlanStep(
            id=step_id,
            name=f"{label} 连续性记忆",
            description=(
                f"读取 outline_{label}.md 及唯一一份最新连续性记忆，以旧版为底稿更新到 E{end}；"
                f"合并 E{start}-E{end} 已经发生的人物行动、状态变化、各角色尚不知道的信息、"
                "未决事项和下一批承接；输出截至当前批结束的完整最新版，不改写剧情。"
            ),
            success_criteria=(
                f"产出累计覆盖 E1-E{end} 的 agent_workspace/continuity_{label}.md；保留旧版仍有效事实并合并本批变化，"
                "逐人记录行动、状态变化与尚不知道的信息，并含「各角色不知情信息」专节，以及后续不得重演为首次的事件、未决事项和下批承接。"
            ),
            agent_count=1,
            model=outline_model,
            step_type="continuity_memory",
        ))
        step_id += 1

    # 第二阶段：六个十集大纲全部完成后，再逐批划分和撰写分集。
    for start, end in batches:
        label = _ep_range_label(start, end)
        n_eps = end - start + 1
        steps.append(PlanStep(
            id=step_id,
            name=f"{label} 逐集内容划分",
            description=(
                f"阅读 outline_{label}.md，按高密度节拍将大纲素材划分为 E{start}-E{end}；"
                "仅切分/调序 outline 已有句子，禁止加戏或写入下一批剧情；"
                f"每集至少 {EPISODE_ATOMIC_BEATS_MIN} 个原子节拍、至少 {EPISODE_STATE_CHANGES_MIN} 次有效状态变化；"
                "禁止采购/等待/赶路/调查/准备独占一集；准备—执行—结果原则上同集完成；"
                "每集多微转折+一个主反转，既兑现上集又启动下集；"
                "允许半句/整句拆分组合与调序；集中段可插入已出场人物互动，走向不得变；"
                "每集输出【信息差】；集尾默认锁 outline 原文；可选吓一吓玩笑钩子（有鬼须观众已知）。"
            ),
            success_criteria=(
                f"产出 agent_workspace/division_{label}.md，恰好划分 E{start}-E{end} 共 {n_eps} 集；"
                f"每集≥{EPISODE_ATOMIC_BEATS_MIN}节拍且≥{EPISODE_STATE_CHANGES_MIN}次状态变化，无准备独占集；"
                "每集为 `## En` + 连续叙事 + 【信息差】；集尾默认 outline 原文，走向与大纲一致；"
                "集尾卡在结果兑现前一秒，无流程性事务预告，"
                "同类外部危险不超过 2 集且不连排；同场多线的素材聚进同一集。"
            ),
            agent_count=1,
            model=division_model,
            step_type="episode_division",
        ))
        step_id += 1
        steps.append(PlanStep(
            id=step_id,
            name=f"{label} 逐集详细大纲撰写",
            description=(
                f"根据 story_plan.md、outline_{label}.md、division_{label}.md 与连续性，"
                f"按顺序撰写 E{start}-E{end} 高密度分集剧情（非正式剧本）；"
                f"每集【正文】无字数上限、约{EPISODE_BODY_SENTENCES_MIN}-{EPISODE_BODY_SENTENCES_MAX}句，"
                f"含2-4个微转折与1个主反转；覆盖 division/outline 关键情节且不得加戏；"
                "【正文】须覆盖对应集 division/outline 的全部关键情节，不得跳过开头场景；"
                "不得新增大纲/划分未写的事件；"
                "【反转】【钩子】仅做短定位。"
            ),
            success_criteria=(
                f"episodes 文件已写入，E{start}-E{end} 每集含【正文】【反转】【钩子】；"
                "正文无字数上限且对齐 division/outline；"
                "标注不复述正文，钩子已启动且下一集只能先承接；"
                "主反转须颠覆认知并改变一组人物关系，无停电/空降专家/未铺垫证据等机械开挂；"
                "集尾卡在结果兑现前一秒，无流程性事务预告，同类外部危险不超过 2 集；"
                "主角有主动动作、对手智商在线，无万能保镖与被动等待救援的降智写法。"
            ),
            agent_count=1,
            model=episode_model,
            step_type="episode_writing",
        ))
        step_id += 1

    return Plan(
        plan_id=plan_id,
        input_content=input_content,
        steps=steps,
        status=PlanStatus.RUNNING.value,
    )


def _first_content_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""

def _first_markdown_h1(text: str) -> str:
    """取正文中第一个一级标题（忽略前置分隔线/元数据）。"""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            return stripped
    return ""

def _markdown_structure_complete(text: str) -> bool:
    """五章结构文档是否已写到「五、」——再追加通常是整篇重写而非续写。"""
    return bool(re.search(r"^## 一、", text, re.M)) and bool(re.search(r"^## 五、", text, re.M))

def _episode_section_numbers(text: str) -> list[int]:
    """提取正文中的 `## En` 集标题编号（按出现顺序，去重保留首次）。"""
    seen: set[int] = set()
    ordered: list[int] = []
    for m in re.finditer(r"^##\s*E(\d+)\b", text, re.M):
        n = int(m.group(1))
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered

def _parse_episode_range_from_path(file_path: str) -> tuple[int, int] | None:
    """从 division_/episodes_ 路径解析集数范围，如 division_E21-E30.md、episodes_E1_E10.md。"""
    base = os.path.basename(str(file_path or ""))
    m = re.search(
        r"(?:division|episodes?)_E(\d+)[-_]E?(\d+)\.md$",
        base,
        re.I,
    )
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    if start <= end:
        return start, end
    return None

def _outline_narrative_paragraph_count(text: str) -> int:
    """统计十集 Outline 中独立的连续叙事段，忽略标题、列表和注释。"""
    count = 0
    for block in re.split(r"\n\s*\n", text or ""):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        visible = [
            line for line in lines
            if not line.startswith(("#", "<!--", "-->", "- ", "* "))
            and not re.match(r"^\d+[.、]\s*[^，。！？]{0,30}$", line)
        ]
        body = "".join(visible).strip()
        # 叙事段应有足够正文，避免把标题、标签或一句自查说明算成一段。
        if len(body) >= 80 and re.search(r"[，。！？]", body):
            count += 1
    return count


def _story_plan_arc_ranges(text: str) -> set[tuple[int, int]]:
    """提取 Story Plan 的十集弧区间（兼容 `## E1-E10` 与 `### ## E1-E10`）。"""
    return set(_story_plan_arc_ranges_loose(text))


def _story_plan_arc_ranges_loose(text: str) -> list[tuple[int, int]]:
    """宽松提取 Story Plan 的十集弧区间（支持 `### ## E1-E10` 等写法）。"""
    ranges: list[tuple[int, int]] = []
    for m in re.finditer(
        r"^#{1,4}\s*[^\n]*?E(\d+)\s*[-—–]\s*E?(\d+)\b[^\n]*故事弧",
        text or "",
        re.M | re.I,
    ):
        start, end = int(m.group(1)), int(m.group(2))
        if start <= end:
            ranges.append((start, end))
    seen: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []
    for item in ranges:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _story_plan_first_arc_heading(text: str) -> tuple[int, int] | None:
    """按文档出现顺序返回第一个十集故事弧标题的 (start, end)。"""
    m = re.search(
        r"^#{1,4}\s*[^\n]*?E(\d+)\s*[-–—]\s*E?(\d+)\b[^\n]*故事弧",
        text or "",
        re.M | re.I,
    )
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return (a, b) if a <= b else None


def _story_plan_wrong_start_reason(
    text: str,
    expected_start: int = 1,
) -> str:
    """Story Plan 若未从文档头/首弧起笔，返回拒绝原因；合格则返回空串。

    典型事故：首包只写 ``### E51-E60``，mode=w 落盘后再 a 追加 E1，导致弧序颠倒。
    """
    body = _strip_workspace_artifact_wrappers(text or "").lstrip()
    if not body.strip():
        return "Story Plan 正文为空"

    expected_end = expected_start + EPISODES_PER_BATCH - 1
    first = _story_plan_first_arc_heading(body)
    if first is None:
        # 允许先只写边界表（尚无故事弧标题）
        if re.search(r"分阶段故事线边界表|^#{1,3}\s*一、", body[:800], re.M):
            return ""
        return (
            "Story Plan 缺少十集故事弧标题，且未从「一、分阶段故事线边界表」起笔；"
            f"请从边界表或 `## E{expected_start}-E{expected_end} 故事弧` 开始写"
        )

    first_start, _ = first
    if first_start == expected_start:
        return ""

    if first_start > expected_start:
        return (
            f"Story Plan 从 E{first_start} 弧起笔，跳过了 E{expected_start} 首弧。"
            f"禁止先写中间/末尾弧再回补前面。"
            f"请从「一、分阶段故事线边界表」或 `## E{expected_start}-E{expected_end} 故事弧` 开始完整重写"
        )
    return ""


def _story_plan_arc_order_reason(text: str) -> str:
    """故事弧标题若未按集数升序出现，返回原因。"""
    ordered = _story_plan_arc_ranges_loose(text or "")
    if len(ordered) < 2:
        return ""
    starts = [a for a, _ in ordered]
    if starts != sorted(starts):
        shown = " → ".join(f"E{a}-E{b}" for a, b in ordered)
        return (
            f"故事弧标题出现顺序颠倒（{shown}）。"
            "必须按 E1-E10 → E11-E20 → … 升序排列，禁止末弧在前、首弧追加在后"
        )
    return ""


def _document_structure_complete(
    text: str,
    file_path: str = "",
    artifact_kind: str = "",
    expected_episode_range: tuple[int, int] | None = None,
) -> bool:
    """按产物类型判断目标文档是否已具备可交付的完整结构。"""
    if not text or not text.strip():
        return False
    if _is_corrupted_artifact_content(text):
        return False
    if artifact_kind == "story_planning":
        if not expected_episode_range:
            return False
        start, end = expected_episode_range
        if _story_plan_wrong_start_reason(text, start):
            return False
        if _story_plan_arc_order_reason(text):
            return False
        expected_arcs = {
            (arc_start, min(arc_start + EPISODES_PER_BATCH - 1, end))
            for arc_start in range(start, end + 1, EPISODES_PER_BATCH)
        }
        return expected_arcs.issubset(_story_plan_arc_ranges(text))
    if artifact_kind == "outline_batch":
        expected = expected_episode_range or _parse_episode_range_from_path(file_path)
        target_paragraphs = 8
        if expected:
            target_paragraphs = min(8, expected[1] - expected[0] + 1)
        return _outline_narrative_paragraph_count(text) >= target_paragraphs
    if _markdown_structure_complete(text):
        return True
    eps = _episode_section_numbers(text)
    if not eps:
        return False
    expected = _parse_episode_range_from_path(file_path)
    if expected:
        start, end = expected
        have = set(eps)
        return all(e in have for e in range(start, end + 1))
    # 无路径线索时：连续批次至少 8 集且标题齐全
    lo, hi = min(eps), max(eps)
    return hi - lo + 1 >= 8 and len(set(eps)) >= hi - lo + 1

def _strip_workspace_artifact_wrappers(text: str) -> str:
    """去掉 Judge 读盘时注入的「### 已写入的文件: …」外壳，避免回写时层层嵌套。"""
    body = (text or "").lstrip()
    while True:
        m = re.match(
            r"^###\s*已写入的文件\s*:\s*[^\n]+\n+",
            body,
        )
        if not m:
            break
        body = body[m.end():].lstrip()
    return body


def _looks_like_story_plan_document(text: str) -> bool:
    """是否像 Story Plan 全文（边界表 + 至少一个十集故事弧）。"""
    if not text:
        return False
    has_boundary = bool(
        re.search(r"分阶段故事线边界表|^\|?\s*\*?\*?E\d+\s*[-–—]\s*E\d+", text, re.M)
    )
    has_arc = bool(
        re.search(
            r"^#{1,4}\s*[^\n]*?E\d+\s*[-–—]\s*E?\d+[^\n]*故事弧",
            text,
            re.M | re.I,
        )
    )
    return has_boundary and has_arc


def _keep_first_story_plan_document(text: str) -> str:
    """若叠了多份 Story Plan / 弧段重写嵌套全文，只保留最完整的一份。"""
    body = _strip_workspace_artifact_wrappers(text)
    if not body.strip():
        return body

    candidates: list[str] = [body]

    # 弧段重写常见事故：边界表 / 「二、十集故事弧规划」被拼进上一弧半句（无换行）
    # 例：`下一集温## 二、十集故事弧规划` 后接第二份 E1-E10
    for splice in re.finditer(
        r"([^\n])((?:#+\s*)?[一二]、\s*(?:分阶段故事线边界表|十集故事弧规划))",
        body,
    ):
        before = body[: splice.start(2)].rstrip()
        after = body[splice.start(2) :].lstrip()
        if "\n" in before:
            before = before.rsplit("\n", 1)[0].rstrip()
        candidates.extend(c for c in (before, after) if c.strip())

    # 多个 E1-E10 故事弧标题 → 按标题切开成多份候选
    e1_heads = list(
        re.finditer(
            r"^#{1,4}\s*[^\n]*?E1\s*[-–—]\s*E10[^\n]*故事弧",
            body,
            re.M | re.I,
        )
    )
    if len(e1_heads) > 1:
        for i, m in enumerate(e1_heads):
            end = e1_heads[i + 1].start() if i + 1 < len(e1_heads) else len(body)
            chunk = body[m.start() : end].strip()
            # 尽量带上紧邻的「一、边界表 / 二、规划」前言（仅限本份开头，勿跨叠稿）
            lookback = body[max(0, m.start() - 4000) : m.start()]
            # 若 lookback 已含另一份 E1，说明前言跨了叠稿，不要拼
            if not re.search(
                r"^#{1,4}\s*[^\n]*?E1\s*[-–—]\s*E10[^\n]*故事弧",
                lookback,
                re.M | re.I,
            ):
                pref = re.search(
                    r"((?:^|\n)(?:#+\s*)?[一二]、[^\n]*\n[\s\S]*)$",
                    lookback,
                )
                if pref:
                    chunk = pref.group(1).lstrip() + chunk
            candidates.append(chunk)

    # H1 重开的多份全文
    h1s = list(re.finditer(r"^#\s+.+$", body, re.M))
    if len(h1s) > 1:
        first_start = h1s[0].start()
        for m in h1s[1:]:
            if _looks_like_story_plan_document(body[m.start() :]):
                candidates.append(body[first_start : m.start()].rstrip())
                candidates.append(body[m.start() :].rstrip())
                break
    seconds = list(re.finditer(r"^#{1,3}\s*[一二]、\s*分阶段故事线边界表", body, re.M))
    if len(seconds) > 1:
        candidates.append(body[: seconds[1].start()].rstrip())
        candidates.append(body[seconds[1].start() :].rstrip())

    _arc_heading_re = re.compile(
        r"^#{1,4}\s*[^\n]*?E\d+\s*[-–—]\s*E?\d+\b[^\n]*故事弧",
        re.M | re.I,
    )

    def _score(chunk: str) -> tuple[int, int, int, int]:
        arcs = _story_plan_arc_ranges(chunk)
        heading_n = len(_arc_heading_re.findall(chunk))
        # 同一弧标题出现两次 → 叠稿；去重后弧数相同会让全文误赢，必须重罚
        dup_pen = max(0, heading_n - len(arcs))
        has_tail = 1 if any(a[0] >= 51 for a in arcs) else 0
        trunc_pen = 0
        if re.search(r"[：:]\s*【[^】]*$", chunk.rstrip()):
            trunc_pen = 1
        # 半句后直接接「## 二、」也算截断叠稿
        if re.search(r"[^\n]#{1,3}\s*[一二]、", chunk):
            trunc_pen = 1
        return (has_tail, len(arcs), -dup_pen, len(chunk) - trunc_pen * 10_000)

    # 去重空候选后选最优
    uniq: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        c = c.strip()
        if len(c) < 80:
            continue
        key = c[:200]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    if not uniq:
        return body
    best = max(uniq, key=_score)
    # 规范化偶发的 `### ## E1-E10` 标题
    best = re.sub(
        r"^(#{1,4})\s+#{1,4}\s+(E\d+\s*[-–—]\s*E?\d+[^\n]*故事弧)",
        r"\1 \2",
        best,
        flags=re.M | re.I,
    )
    return best.rstrip() + "\n"


def _arc_rewrite_block_is_safe(new_block: str, start: int, end: int) -> str:
    """弧段重写结果若夹带其他弧/边界表全文，返回拒绝原因；安全则返回空串。"""
    if not new_block or not new_block.strip():
        return "空内容"
    # 禁止夹带边界表或「一、/二、」大节（整篇回灌）
    if re.search(r"分阶段故事线边界表", new_block):
        return "夹带分阶段故事线边界表"
    if re.search(rf"^\s{{0,3}}(?:#{{1,4}}\s*)?\*{{0,2}}\s*{_REVEAL_LEDGER_HEADING}", new_block, re.M):
        return f"夹带{_REVEAL_LEDGER_HEADING}"
    if re.search(r"^#{1,3}\s*[一二]、", new_block, re.M):
        return "夹带一/二大节标题"
    foreign = []
    for m in re.finditer(
        r"^#{1,4}\s*[^\n]*?E(\d+)\s*[-–—]\s*E?(\d+)\b[^\n]*故事弧",
        new_block,
        re.M | re.I,
    ):
        a, b = int(m.group(1)), int(m.group(2))
        if (a, b) != (start, end):
            foreign.append(f"E{a}-E{b}")
    if foreign:
        return f"夹带其他故事弧: {', '.join(foreign)}"
    # 禁止明显半截结尾
    tail = new_block.rstrip()[-20:]
    if re.search(r"[：:]\s*【[^】]*$", new_block.rstrip()) or tail.endswith(("【", "：", ":")):
        return "疑似截断结尾"
    if _looks_truncated_markdown(new_block):
        return "疑似截断结尾（末句未写完）"
    # 弧段重写必须带回本弧的因果链节点，只回灌头部标注等于把整弧内容删掉
    if not re.search(r"^\s*[*\-+]?\s*\**\s*(?:第\s*\d+\s*集|节点\s*\d+)", new_block, re.M):
        return "缺少本弧因果链节点（疑似只回灌了头部标注）"
    return ""


def _new_content_starts_at_document_head(new_content: str) -> bool:
    head = _strip_workspace_artifact_wrappers(new_content or "").lstrip()[:1500]
    if not head.strip():
        return False
    if re.match(r"#{1,3}\s*一、", head):
        return True
    # 「二、十集故事弧规划」也是文档大节头；是否算「整篇重开」由 restart 结合现稿判断
    if re.match(r"#{1,3}\s*二、", head):
        return True
    if "分阶段故事线边界表" in head[:500]:
        return True
    if re.search(r"^#{1,3}\s+.+\bStory Plan\b", head, re.M | re.I):
        return True
    if re.search(r"^#{1,3}\s+全剧\b", head, re.M):
        return True
    if re.search(
        r"^#{1,4}\s*[^\n]*?E1\s*[-–—]\s*E10[^\n]*故事弧",
        head,
        re.M | re.I,
    ):
        return True
    if re.search(r"^##\s*E1\b", head, re.M):
        return True
    return False


def _story_plan_overlapping_arcs(
    existing: str,
    new_content: str,
) -> list[tuple[int, int]]:
    """追加片段中与现稿重复的十集弧区间（按标题）。"""
    old = set(_story_plan_arc_ranges_loose(existing or ""))
    if not old:
        return []
    return [pair for pair in _story_plan_arc_ranges_loose(new_content or "") if pair in old]


def _looks_like_full_document_restart(existing: str, new_content: str) -> bool:
    """追加内容若从文档标题或第一章/首集重新开始，视为整篇重写而非续写。

    事故：截断稿停在半句，模型却从「## 二、」+ E1-E10 整篇重来；若把「二、」一律
    当成合法续写，会 mode=a 接到「下一集温」后面叠出第二份。
    """
    existing = _strip_workspace_artifact_wrappers(existing)
    new_content = _strip_workspace_artifact_wrappers(new_content)
    if not existing.strip() or not new_content.strip():
        return False

    # 追加片段重复了现稿已有故事弧（如再次出现 E1-E10）→ 整篇重开，禁止叠弧
    if _story_plan_overlapping_arcs(existing, new_content):
        return True

    new_from_head = _new_content_starts_at_document_head(new_content)
    if new_from_head:
        new_head = new_content.lstrip()
        # 「二、」仅在旧稿还没有任何故事弧时才算合法续写（一、边界表 → 二、弧规划）
        if re.match(r"#{1,3}\s*二、", new_head):
            if not _story_plan_first_arc_heading(existing):
                return False
            # 旧稿已有弧，新稿又从「二、」重来 → 整篇重开
            return True
        # 新稿从 E1-E10 弧起笔：仅当旧稿已经有过该弧，才是重开（否则是边界表后续写）
        if re.search(
            r"^#{1,4}\s*[^\n]*?E1\s*[-–—]\s*E10[^\n]*故事弧",
            new_head[:800],
            re.M | re.I,
        ) or re.search(r"^##\s*E1\b", new_head[:400], re.M):
            already_has_e1 = bool(
                re.search(
                    r"^#{1,4}\s*[^\n]*?E1\s*[-–—]\s*E10[^\n]*故事弧",
                    existing,
                    re.M | re.I,
                )
                or re.search(r"^##\s*E1\b", existing, re.M)
            )
            if not already_has_e1:
                return False
        return True

    old_h1 = _first_markdown_h1(existing)
    new_h1 = _first_markdown_h1(new_content)
    if old_h1 and new_h1 and old_h1 == new_h1:
        return True
    head = new_content.lstrip()[:1200]
    # 已有「## 一、…」时，新批次又从「## 一、」或同名 H1 开写 → 整篇重来
    if re.search(r"^## 一、", existing, re.M) and (
        re.search(r"^## 一、", new_content, re.M)
        or (new_h1 and old_h1 and new_h1 == old_h1)
    ):
        if re.search(r"^# ", head, re.M) or re.search(r"^## 一、", head, re.M):
            return True
    # Story Plan：新旧都是完整骨架（边界表+故事弧），即使 H1 文案不同也视为整篇重开
    if (
        _looks_like_story_plan_document(existing)
        and _looks_like_story_plan_document(new_content)
        and (
            re.search(r"^# ", head, re.M)
            or re.search(r"^## 一、", head, re.M)
            or re.search(
                r"^#{1,4}\s*[^\n]*?E\d+\s*[-–—]\s*E?\d+[^\n]*故事弧",
                head,
                re.M | re.I,
            )
        )
    ):
        return True
    # division / episodes：已有 ## En，新内容又从同批首集或总标题重开
    old_eps = _episode_section_numbers(existing)
    new_eps = _episode_section_numbers(new_content)
    if old_eps and new_eps and min(new_eps) == min(old_eps):
        first = min(old_eps)
        if re.search(r"^# ", head, re.M) or re.search(rf"^##\s*E{first}\b", head, re.M):
            return True
    # 无标题大纲：开头同一大段再写一遍，视为整篇重来
    old_head = re.sub(r"\s+", "", (existing or "")[:160])
    new_head = re.sub(r"\s+", "", (new_content or "")[:160])
    if len(old_head) >= 50 and old_head == new_head:
        return True
    return False


def _repeat_write_reject_message(file_path: str) -> str:
    return (
        f"【write_file 已拒绝】目标文件 `{file_path}` 已在本轮完整写入，"
        "本次又从标题/首章/首集重开，属于重复全文，框架未写入任何内容。"
        "**禁止再次调用任何工具**；请直接输出最终回复"
        "（可简述已写入路径，不要把全文再写一遍）。"
    )

# region SubAgent
@dataclass
class SubAgent:
    """子 Agent 实例，完成后由主 Agent 回收。"""

    agent_id: str
    role_hint: str
    model: str
    tool_root: str = FRAMEWORK2_ROOT
    write_root: str = AGENT_WORKSPACE_DIR
    blocked_paths: list[str] = field(default_factory=lambda: [PLAN_STORE_DIR])
    max_tool_calls: int = 20
    allowed_read_files: list[str] | None = None
    point_patch_mode: bool = False
    require_write_file: bool = False
    required_write_path: str = ""
    artifact_kind: str = ""
    expected_episode_range: tuple[int, int] | None = None
    temperature: float = DEFAULT_WORKER_TEMPERATURE
    system_instructions: str = ""
    _history: list[str] = field(default_factory=list)
    _file_cache: dict[str, str] = field(default_factory=dict)
    _written_file_paths: set[str] = field(default_factory=set)
    _task_brief: str = ""
    _write_nudge_used: bool = False
    _empty_reply_retries: int = 0
    _repeat_write_rejects: int = 0
    _force_finish_after_write: bool = False
    _completion_nudges: int = 0

    def _document_complete(self, text: str, file_path: str = "") -> bool:
        return _document_structure_complete(
            text,
            file_path,
            artifact_kind=self.artifact_kind,
            expected_episode_range=self.expected_episode_range,
        )

    def _written_deliverable_ready(self) -> bool:
        """本轮已写入文件是否已是可收工的完整正文（非截断、非工具 XML）。"""
        if not self._written_file_paths:
            return False
        for path in self._written_file_paths:
            text = self._file_cache.get(path, "")
            if not text:
                return False
            if self._enforces_typed_completion():
                if not self._document_complete(text, path):
                    return False
            elif _is_corrupted_artifact_content(text) or _looks_truncated_markdown(text):
                return False
        return True

    def _enforces_typed_completion(self) -> bool:
        return self.artifact_kind in {"story_planning", "outline_batch"}

    def _completion_retry_message(self) -> str:
        if self.artifact_kind == "story_planning":
            expected = self.expected_episode_range or (1, 60)
            start, end = expected
            first_end = min(start + EPISODES_PER_BATCH - 1, end)
            return (
                "【产物未完整】story_plan 尚未覆盖全部十集故事弧，或起笔/弧序错误。"
                f"必须从 E{start} 写到 E{end}，且第一个故事弧必须是 "
                f"`## E{start}-E{first_end} 故事弧`（或先写「一、分阶段故事线边界表」）。"
                "禁止先写 E51-E60 等中间/末尾弧再回补前面。"
                "请读取当前文件：若现稿从中间弧起笔或弧序颠倒，必须 mode=w "
                f"从边界表或 E{start}-E{first_end} 完整重写；否则只补写缺失故事弧。"
            )
        if self.artifact_kind == "outline_batch":
            expected = self.expected_episode_range
            label = f"E{expected[0]}-E{expected[1]}" if expected else "本批次"
            return (
                f"【产物未完整】{label} Outline 疑似被截断，正文连续叙事段过少。"
                f"请从断点续写，补齐到至少 {OUTLINE_PARA_MIN} 个自然段；"
                "每段都要有动作、回应、状态变化和段尾未决钩子。"
                "不要用标题、列表或自查说明凑段落。"
            )
        path_hint = self.required_write_path or "验收标准指定路径"
        return (
            "【产物疑似未完整】刚写入的正文末尾像是被截断了（最后一句没写完）。"
            "被截断的产物在验收时会直接判 0 分，所以请先核对文件末尾："
            f"若确实还有没写完的内容，立刻再调用一次 write_file（**mode=a**）向 `{path_hint}` "
            "从断点之后续写，不要从头重写全文，也不要重复已写入的段落；"
            "若核对后确认全部内容已经写完（末尾只是列表项或表格行，没有断句），"
            "直接回复确认即可，**不要**再追加任何内容。"
        )

    def _build_file_context_block(self) -> str:
        if not self._file_cache:
            return ""
        skip_names = set()
        target = (self.required_write_path or "").replace("\\", "/").lstrip("./")
        if target:
            skip_names.add(target)
            skip_names.add(os.path.basename(target))
        parts = []
        for path, content in self._file_cache.items():
            norm = path.replace("\\", "/").lstrip("./")
            if norm in skip_names or os.path.basename(norm) in skip_names:
                continue
            parts.append(f"### 文件: {path}\n{content}")
        return "\n\n".join(parts)

    def _cache_read_result(self, raw_result: str) -> None:
        try:
            data = json.loads(raw_result)
        except json.JSONDecodeError:
            return
        if data.get("success") and data.get("content") and data.get("file_path"):
            self._file_cache[data["file_path"]] = data["content"]

    def _existing_file_text(self, file_path: str) -> str:
        """读取目标文件当前内容；读不到时退回会话缓存。"""
        root = os.path.realpath(self.tool_root)
        candidate = os.path.realpath(os.path.join(root, file_path))
        if not candidate.startswith(root + os.sep):
            return self._file_cache.get(file_path, "")
        try:
            with open(candidate, encoding="utf-8") as f:
                return f.read()
        except OSError:
            return self._file_cache.get(file_path, "")

    def _prepare_write_file_arguments(
        self,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str]:
        """同一会话内对同一 file_path 的第二次及以后写入自动改为 mode=a，避免覆盖分批内容。

        例外：
        - 追加内容从标题/第一章/首集重开 → 改 mode=w 覆盖，禁止叠多份；
        - 五章或 division/episodes 结构已写完又整篇重开 → 拒绝写入，强制模型收工。
        """
        args = dict(arguments)
        file_path = str(args.get("file_path") or "").strip()
        note = ""
        content = _strip_nested_tool_markup(str(args.get("content") or ""))
        args["content"] = content
        # 模型常省略 file_path（或截断导致丢失）→ 用本步必写路径补全
        if not file_path and self.required_write_path.strip():
            file_path = self.required_write_path.strip()
            args["file_path"] = file_path
            note = f"已自动补全 file_path=`{file_path}`。"
        if not file_path:
            return args, note
        mode = str(args.get("mode") or "w").strip().lower()
        content = str(args.get("content") or "")
        existing = self._existing_file_text(file_path) if file_path else ""
        is_restart = bool(
            existing and content and _looks_like_full_document_restart(existing, content)
        )
        existing_complete = bool(existing and self._document_complete(existing, file_path))

        # Story Plan：禁止首包从中间/末尾弧起笔，也禁止在颠倒现稿上继续追加
        if self.artifact_kind == "story_planning" and content:
            expected_start = (self.expected_episode_range or (1, 60))[0]
            effective_probe = str(args.get("mode") or mode).strip().lower()
            # 预判：本轮已写过且非整篇重开 → 会改成 a
            will_append = (
                file_path in self._written_file_paths
                and effective_probe == "w"
                and not is_restart
            ) or effective_probe == "a"
            if not existing.strip() or (effective_probe == "w" and not will_append):
                bad = _story_plan_wrong_start_reason(content, expected_start)
                if bad:
                    return None, f"【write_file 已拒绝】{bad}"
            if will_append and existing:
                bad_existing = _story_plan_wrong_start_reason(existing, expected_start)
                if bad_existing:
                    return None, (
                        "【write_file 已拒绝】现稿未从首弧/边界表起笔，继续追加会弧序颠倒。"
                        "请改用 mode=w，从「一、分阶段故事线边界表」或首弧完整重写整份 story_plan。"
                    )
                # 追加片段自身若又是整篇从头（已由 is_restart 处理）；若片段第一个弧标题
                # 小于现稿已有最小弧，说明在回补前面，也应拒绝
                new_first = _story_plan_first_arc_heading(content)
                old_ranges = _story_plan_arc_ranges_loose(existing)
                if new_first and old_ranges and new_first[0] < old_ranges[0][0]:
                    return None, (
                        f"【write_file 已拒绝】追加片段的首个故事弧是 E{new_first[0]}，"
                        f"早于现稿已有的 E{old_ranges[0][0]}，属于回补前弧。"
                        "请 mode=w 按升序完整重写，禁止把 E1 接到 E51 后面。"
                    )

        # 本轮已成功写过且结构完整，又整篇重开 / 再交完整稿 → 拒绝（含 mode=w 覆盖）
        if file_path in self._written_file_paths and existing_complete:
            if is_restart or (
                mode == "w" and content and self._document_complete(content, file_path)
            ):
                return None, _repeat_write_reject_message(file_path)

        if file_path in self._written_file_paths and mode == "w":
            # 显式整篇重写（内容从标题重开）保留为 w；否则改为 a 续写
            if is_restart:
                args["mode"] = "w"
            else:
                args["mode"] = "a"
                append_note = (
                    "本次已自动按 mode=a 追加到文件末尾。"
                    "下一批只能写尚未出现的新小节/新段落，禁止重复标题或已写章节。"
                    "若五章（## 一、…## 五、）或本批全部 ## En 已写完，"
                    "**立即停止调用工具，输出最终回复**。"
                )
                note = f"{note} {append_note}".strip()
        elif mode not in ("w", "a"):
            args["mode"] = "w"

        effective_mode = str(args.get("mode") or mode)
        if effective_mode == "a" and existing and content:
            if _looks_like_full_document_restart(existing, content):
                if _document_structure_complete(existing, file_path):
                    return None, _repeat_write_reject_message(file_path)
                args["mode"] = "w"
                restart_note = (
                    "本次内容从文档标题/首章/首集重新开始，已按整篇重写处理（mode=w 覆盖），"
                    "不会在旧稿末尾叠加。"
                    "结构写完整后**立即停止调用 write_file，输出最终回复**；"
                    "严禁再追加第二份全文。"
                )
                note = f"{note} {restart_note}".strip()
        return args, note

    def _cache_write_result(self, file_path: str, content: str, mode: str) -> None:
        if not file_path or not content:
            return
        if mode == "a" and file_path in self._file_cache:
            self._file_cache[file_path] = self._file_cache[file_path] + content
        else:
            self._file_cache[file_path] = content

    def _format_tool_result_for_model(self, tool_name: str, raw_result: str) -> str:
        """将工具返回转为模型易读格式；读文件正文仅通过持久上下文块注入，历史里不重复展开。"""
        if tool_name == "read_file":
            try:
                data = json.loads(raw_result)
            except json.JSONDecodeError:
                return f"工具 read_file 返回:\n{raw_result}"
            if data.get("success"):
                path = data.get("file_path", "?")
                trunc_note = "（内容已截断）" if data.get("truncated") else ""
                return (
                    f"【read_file 成功】文件: {path}{trunc_note}\n"
                    f"正文已追加到本对话**最后一条 user 消息**末尾（与「当前任务」同条）。\n"
                    f"请直接产出最终结果，不要再重复读取同一文件。"
                )
            return f"【read_file 失败】{data.get('error', raw_result)}"

        if tool_name == "list_directory":
            try:
                data = json.loads(raw_result)
            except json.JSONDecodeError:
                return f"工具 list_directory 返回:\n{raw_result}"
            if data.get("success"):
                lines = [f"- [{e['type']}] {e['path']}" + (f" ({e['size']} bytes)" if e.get("size") else "")
                         for e in data.get("entries", [])]
                listing = "\n".join(lines) if lines else "（空目录）"
                return f"【list_directory 成功】路径: {data.get('listing_path', '.')}\n{listing}"
            return f"【list_directory 失败】{data.get('error', raw_result)}"

        if tool_name == "write_file":
            try:
                data = json.loads(raw_result)
            except json.JSONDecodeError:
                return f"工具 write_file 返回:\n{raw_result}"
            if data.get("success"):
                mode_note = f"，mode={data.get('mode', 'w')}" if data.get("mode") else ""
                path = str(data.get("file_path") or "")
                finish = ""
                structure_done = self._force_finish_after_write or (
                    path and self._document_complete(self._file_cache.get(path, ""), path)
                )
                # 章节结构齐了但末句没写完，仍要续写：否则截断稿会被强制收工带走，验收直接 0 分
                if structure_done and not self._written_deliverable_ready():
                    structure_done = False
                if structure_done:
                    finish = (
                        "\n【强制收工】目标文件结构已完整写入。"
                        "**禁止再次调用任何工具**（包括 write_file / read_file）；"
                        "请立即用一两句话确认已写入路径后结束。"
                    )
                return (
                    f"【write_file 成功】已写入: {data.get('file_path')}"
                    f"（{data.get('bytes_written')} bytes{mode_note}）\n"
                    "若文档还有未写的后续批次，只追加新内容；"
                    "若全部内容已写完，**立即停止调用工具，输出最终回复**，不要重写已写入的内容。"
                    f"{finish}"
                )
            return f"【write_file 失败】{data.get('error', raw_result)}"

        return f"工具 {tool_name} 返回:\n{raw_result}"

    def _compose_messages(self, system_prompt: str, dialog: list[dict[str, str]]) -> list[dict[str, str]]:
        """每轮调用在对话末尾追加「任务+源文件」，避免文件与任务分属不同消息导致模型漏看。"""
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        dialog_out = list(dialog)
        ctx = self._build_file_context_block()
        if ctx or self._task_brief:
            task_block = ""
            if self._task_brief:
                task_block = (
                    "## 当前任务\n"
                    f"{self._task_brief}\n\n"
                )
            file_block = ""
            if ctx:
                file_block = (
                    "## 工作区已加载的文件\n"
                    "以下为源文件完整正文。请结合上方「当前任务」直接产出，"
                    "禁止声称未看到任务或文件。\n\n"
                    f"{ctx}"
                )
            suffix = f"\n\n{task_block}{file_block}".rstrip()
            if dialog_out and dialog_out[-1]["role"] == "user":
                last = dialog_out[-1]
                dialog_out[-1] = {"role": "user", "content": last["content"] + suffix}
            else:
                dialog_out.append({"role": "user", "content": (task_block + file_block).strip()})
        messages.extend(dialog_out)
        return messages

    # region run

    def run(self, task_prompt: str, prior_output: str = "", feedback: str = "") -> str:
        self._task_brief = task_prompt
        context_parts = []
        if prior_output or feedback:
            context_parts.append(
                f"## 修订轮次\n这是本 Agent 的第 {len(self._history) + 1} 次产出。"
                "上轮产物未通过，必须根据反馈一次性输出完整终稿，不能原样复述，也不能只给修改说明。"
                "只按反馈指出的问题修改；其余已合格内容保持原意，但必须整篇重交终稿。"
            )
        # 文件正文与「当前任务」仅由 _compose_messages 注入到末尾，此处不重复展开 task_prompt
        if (
            prior_output
            and not _looks_like_revision_scratch(prior_output)
            and not _is_corrupted_artifact_content(prior_output)
            and not self.required_write_path.strip()
        ):
            context_parts.append(f"## 已有产出\n{prior_output}")
        elif self._history and not self.required_write_path.strip():
            context_parts.append(f"## 本 Agent 历史尝试\n" + "\n---\n".join(self._history[-2:]))
        if feedback:
            context_parts.append(
                "## 上轮判断反馈（请针对性改进）\n"
                "【修订原则】严格按下列建议修改对应段落；未点名的情节、人物互动与结构一律保留原意。"
                "改完后一次性输出完整终稿，框架会覆盖写入目标文件。"
                "禁止输出修改说明、对照稿、精简过程或续写片段。\n\n"
                f"{feedback}"
            )

        context = ("\n".join(context_parts) + "\n\n") if context_parts else ""
        if self.point_patch_mode:
            user_query = (
                f"你是一名执行型子 Agent（{self.role_hint}）。\n"
                f"{context}"
                "请完成末尾「当前任务」。参考文件已预加载，直接输出要修订的章节正文，不要调用工具。"
            )
        elif self.required_write_path.strip():
            user_query = (
                f"你是一名执行型子 Agent（{self.role_hint}）。\n"
                f"{context}"
                "请完成末尾「当前任务」。参考文件已预加载，一次性输出完整 Markdown 正文，不要调用工具。"
            )
        else:
            root_name = os.path.basename(os.path.realpath(self.tool_root)) or self.tool_root
            user_query = (
                f"你是一名执行型子 Agent（{self.role_hint}）。\n"
                f"{context}"
                f"请完成末尾「当前任务」。需要时可使用工具查看/读写工作区（`{root_name}`）下的文件。"
            )

        ret = self._run_with_tools(user_query)
        self._history.append(ret)
        return ret
 # endregion

    def _synthetic_write_done_reply(self) -> str:
        paths = ", ".join(sorted(self._written_file_paths)) or (
            self.required_write_path or "目标文件"
        )
        return f"文件已成功写入，无需重复写入。\n已写入: {paths}"

    def _invoke_chat(self, system_prompt: str, dialog: list[dict[str, str]]) -> str:
        messages = self._compose_messages(system_prompt, dialog)
        logger.debug(
            "SubAgent %s 调用模型 %s，messages=%s，字符数=%s",
            self.agent_id,
            self.model,
            len(messages),
            sum(len(m.get("content", "")) for m in messages),
        )
        client = _get_llm_client()
        last_error: Exception | None = None
        for api_attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    extra_query={"proxy_r_db": True},
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                if api_attempt < 2:
                    time.sleep(min(2 ** api_attempt, 4))
        raise RuntimeError(
            f"SubAgent {self.agent_id} 模型调用连续失败 3 次"
        ) from last_error

    def _extract_output_body(self, content: str) -> str:
        """从模型回复提取待落盘正文；若误发 write_file 工具块，只取 content。"""
        tool_call = _parse_tool_call(content)
        if tool_call and tool_call.get("tool_name") == "write_file":
            salvaged = str((tool_call.get("arguments") or {}).get("content") or "").strip()
            if salvaged:
                content = salvaged
        body = _extract_markdown_deliverable(content)
        if not body:
            stripped = _strip_nested_tool_markup((content or "").strip())
            stripped = re.sub(r"<use_mcp_tool>[\s\S]*", "", stripped).strip()
            stripped = _strip_revision_preamble(stripped)
            if (
                len(stripped) >= 80
                and not _looks_like_meta_summary(stripped)
                and not _looks_like_revision_scratch(stripped)
            ):
                body = stripped
        else:
            body = _strip_revision_preamble(body)
        if not body or _looks_like_revision_scratch(body):
            return ""
        return _strip_nested_tool_markup(body)

    def _persist_model_text(self, body: str, *, mode: str = "w") -> tuple[str, str]:
        """把模型正文写入 required_write_path；默认覆盖，续写用 mode=a。"""
        path = (self.required_write_path or "").strip()
        body = _strip_nested_tool_markup((body or "").strip())
        body = _strip_revision_preamble(body)
        if not path or not body:
            return "", "无正文可写"
        if _looks_like_revision_scratch(body):
            return "", "正文混入修改说明，已拒绝写入"
        if _NESTED_TOOL_MARKUP_RE.search(body) and _is_corrupted_artifact_content(body):
            return "", "正文混入工具标记，已拒绝写入"

        existing = self._existing_file_text(path)
        write_mode = (mode or "w").strip().lower()
        if write_mode not in ("w", "a"):
            write_mode = "w"

        # Story Plan：首写必须从文档头/首弧起笔；颠倒现稿禁止再 a
        if self.artifact_kind == "story_planning":
            expected_start = (self.expected_episode_range or (1, 60))[0]
            if write_mode == "w":
                bad = _story_plan_wrong_start_reason(body, expected_start)
                if bad:
                    return "", f"【落盘已拒绝】{bad}"
            elif write_mode == "a" and existing:
                bad_existing = _story_plan_wrong_start_reason(existing, expected_start)
                if bad_existing:
                    return (
                        "",
                        "【落盘已拒绝】现稿未从首弧/边界表起笔，继续追加会弧序颠倒。"
                        "请 mode=w 从边界表或首弧完整重写整份 story_plan",
                    )
                new_first = _story_plan_first_arc_heading(body)
                old_ranges = _story_plan_arc_ranges_loose(existing)
                if new_first and old_ranges and new_first[0] < old_ranges[0][0]:
                    return (
                        "",
                        f"【落盘已拒绝】追加片段首弧 E{new_first[0]} 早于现稿 E{old_ranges[0][0]}，"
                        "禁止把前弧接到后弧后面；请 mode=w 按升序完整重写",
                    )

        # 截断稿不得覆盖更完整的现稿（Story Plan 弧段修补必须在全文内原处替换，而不是用半截全文覆盖）。
        if write_mode == "w" and existing and _looks_truncated_markdown(body):
            existing_better = (
                len(existing) > len(body) * 1.15
                or (
                    not _looks_truncated_markdown(existing)
                    and (
                        not self._enforces_typed_completion()
                        or self._document_complete(existing, path)
                    )
                )
            )
            if existing_better:
                # 把现稿当作本轮已写入底稿，后续续写走 mode=a，避免半截全文把文件截掉一半。
                self._file_cache[path] = existing
                self._written_file_paths.add(path)
                return (
                    "",
                    "新正文疑似截断，且工作区已有更完整稿件；已拒绝覆盖。"
                    "请只从当前文末断点后续写缺失故事弧，不要重头输出半截全文",
                )

        toolkit = WorkerToolkit(
            self.tool_root,
            write_root=self.write_root,
            blocked_paths=self.blocked_paths,
        )
        raw = toolkit.write_file(path, body, mode=write_mode)
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {}
        if not result.get("success"):
            return "", str(result.get("error") or "写入失败")
        written_path = str(result.get("file_path") or path)
        self._cache_write_result(written_path, body, write_mode)
        self._written_file_paths.add(written_path)
        logger.info(
            "SubAgent %s 落盘 %s mode=%s chars=%s",
            self.agent_id,
            written_path,
            write_mode,
            len(body),
        )
        return write_mode, f"已{'追加' if write_mode == 'a' else '覆盖'}写入 {written_path}"

    def _direct_output_system_prompt(self) -> str:
        prompt = render_prompt(
            "system/worker_direct_output.md",
            TARGET_PATH=self.required_write_path or "agent_workspace/产出.md",
        )
        if self._enforces_typed_completion():
            prompt += (
                "\n\n【结构完整性优先】目标文档必须写到结构齐全（Story Plan：全部十集故事弧；"
                "Outline：足够连续叙事段）。若输出在中途被截断，框架会保留已写内容并要求你"
                "只从断点续写（追加），禁止再用半截全文覆盖已有稿件。"
                "弧段修订时由框架在全文内原处替换单弧，不要输出整篇 story_plan。"
                "\n【Story Plan 起笔硬约束】第一次落盘必须从「一、分阶段故事线边界表」或"
                "`## E1-E10 故事弧` 起笔；严禁先写 E51-E60 等中间/末尾弧再回补前面。"
            )
        if self.system_instructions.strip():
            prompt += "\n\n" + self.system_instructions.strip()
        return prompt

    def _continue_nudge(self) -> str:
        path = self.required_write_path
        existing = self._existing_file_text(path) if path else ""
        if self.artifact_kind == "story_planning" and existing:
            expected_start = (self.expected_episode_range or (1, 60))[0]
            bad = _story_plan_wrong_start_reason(existing, expected_start) or _story_plan_arc_order_reason(
                existing
            )
            if bad:
                return (
                    self._completion_retry_message()
                    + f"\n现稿问题：{bad}\n"
                    "不要追加。请直接输出从边界表或首弧开始的完整 Story Plan 正文"
                    "（框架会 mode=w 覆盖）。不要调用工具。"
                )
        tail = existing[-240:].strip() if existing else ""
        extra = f"\n当前文末是：\n…{tail}\n请只写这之后的新内容。" if tail else ""
        if self._enforces_typed_completion():
            return self._completion_retry_message() + extra + "\n不要调用工具，直接输出续写正文。"
        return (
            "正文尚未写完。请只输出断点之后的新内容，不要重复已写部分，不要调用工具。"
            + extra
        )

    def _run_plain_text_loop(self, user_query: str) -> str:
        """点对点修订：不要工具、不要落盘，只回收正文。"""
        system_prompt = (
            "参考文件已在对话最下方。禁止调用任何工具，直接输出要修订的章节正文。\n\n"
            + (self.system_instructions.strip() or "")
        ).strip()
        dialog: list[dict[str, str]] = [{"role": "user", "content": user_query}]
        last = ""
        for _ in range(self.max_tool_calls):
            content = self._invoke_chat(system_prompt, dialog)
            dialog.append({"role": "assistant", "content": content})
            if not content.strip():
                self._empty_reply_retries += 1
                if self._empty_reply_retries <= 2:
                    dialog.append({
                        "role": "user",
                        "content": "上一轮回复为空。请直接输出要修订的章节正文，不要调用工具。",
                    })
                    continue
                return last
            if _parse_tool_call(content):
                dialog.append({
                    "role": "user",
                    "content": "不要调用工具。请直接输出要修订的章节正文。",
                })
                continue
            last = content
            return content
        return last

    def _run_direct_output(self, user_query: str) -> str:
        """模型输出正文并由框架落盘；Story Plan/Outline 未写完时自动续写，禁止截断稿覆盖完整稿。"""
        system_prompt = self._direct_output_system_prompt()
        dialog: list[dict[str, str]] = [{"role": "user", "content": user_query}]
        ignored_tools = 0
        full_retry = (
            "请一次性输出将写入目标文件的完整 Markdown 正文。"
            "不要调用工具，不要输出修改说明。"
        )
        for _ in range(self.max_tool_calls):
            content = self._invoke_chat(system_prompt, dialog)
            dialog.append({"role": "assistant", "content": content})

            if not content.strip():
                self._empty_reply_retries += 1
                logger.warning(
                    "SubAgent %s 收到空回复，empty_retry=%s written=%s",
                    self.agent_id,
                    self._empty_reply_retries,
                    list(self._written_file_paths),
                )
                if self._empty_reply_retries <= 1:
                    dialog.append({"role": "user", "content": "上一轮回复为空。" + full_retry})
                    continue
                return content

            tool_call = _parse_tool_call(content)
            body = self._extract_output_body(content)
            if tool_call and not body:
                ignored_tools += 1
                logger.info(
                    "SubAgent %s 忽略工具调用 %s，要求直接输出正文",
                    self.agent_id,
                    tool_call.get("tool_name"),
                )
                if ignored_tools <= 3:
                    dialog.append({
                        "role": "user",
                        "content": "不要调用工具，也不要去工作区里找文件。" + full_retry,
                    })
                    continue
                return "未产出正文：请不要调用工具，直接输出 Markdown。"

            if not body:
                self._empty_reply_retries += 1
                if self._empty_reply_retries <= 1:
                    dialog.append({
                        "role": "user",
                        "content": "没有提取到可落盘终稿。" + full_retry,
                    })
                    continue
                return content

            # 已有草稿且本轮是续写：追加；首轮完整重开：覆盖。
            path = (self.required_write_path or "").strip()
            existing = self._existing_file_text(path) if path else ""
            write_mode = "w"
            if self._enforces_typed_completion() and existing:
                already_writing = path in self._written_file_paths
                restart = _looks_like_full_document_restart(existing, body)
                if already_writing and not restart:
                    write_mode = "a"
                elif (
                    not restart
                    and (
                        _looks_truncated_markdown(existing)
                        or not self._document_complete(existing, path)
                    )
                    and not _new_content_starts_at_document_head(body)
                ):
                    # 模型只吐了断点后片段：追加到现稿，而不是覆盖成半截文件。
                    # 若新稿从「# 一、」/边界表/E1-E10 重开，必须走覆盖，禁止接到半截句后。
                    write_mode = "a"
                    self._file_cache[path] = existing
                    self._written_file_paths.add(path)

            mode, note = self._persist_model_text(body, mode=write_mode)
            if not mode:
                self._empty_reply_retries += 1
                if self._empty_reply_retries <= 2:
                    dialog.append({
                        "role": "user",
                        "content": f"{note}。{self._continue_nudge()}",
                    })
                    continue
                return content

            # Story Plan / Outline：结构未齐或文末截断时继续续写，不要带着半截文件收工。
            if self._enforces_typed_completion() and not self._written_deliverable_ready():
                self._completion_nudges += 1
                if self._completion_nudges <= 6:
                    dialog.append({
                        "role": "user",
                        "content": self._continue_nudge(),
                    })
                    continue

            path = next(iter(self._written_file_paths), self.required_write_path)
            return self._file_cache.get(path, body) if path else body

        if self._written_file_paths:
            path = next(iter(self._written_file_paths))
            return self._file_cache.get(path, "") or self._synthetic_write_done_reply()
        raise RuntimeError(
            f"SubAgent {self.agent_id} 达到轮次上限 {self.max_tool_calls}，任务未形成最终答复"
        )

    def _run_with_tools(self, user_query: str) -> str:
        self._written_file_paths.clear()
        self._write_nudge_used = False
        self._empty_reply_retries = 0
        self._repeat_write_rejects = 0
        self._force_finish_after_write = False
        self._completion_nudges = 0
        if self.point_patch_mode:
            return self._run_plain_text_loop(user_query)
        if self.required_write_path.strip():
            return self._run_direct_output(user_query)
        toolkit = WorkerToolkit(
            self.tool_root,
            write_root=self.write_root,
            blocked_paths=self.blocked_paths,
            allowed_read_files=self.allowed_read_files,
        )
        registry = _build_tool_registry(toolkit)
        agent_workspace_rel = os.path.relpath(self.write_root, self.tool_root)
        system_prompt = _generate_worker_tool_prompt(
            WORKER_TOOLS, registry, self.tool_root, agent_workspace_rel,
            allowed_read_files=self.allowed_read_files,
        )
        if self.system_instructions.strip():
            system_prompt += "\n\n" + self.system_instructions.strip()

        dialog: list[dict[str, str]] = [{"role": "user", "content": user_query}]
        tool_call_count = 0

        while tool_call_count < self.max_tool_calls:
            messages = self._compose_messages(system_prompt, dialog)
            logger.debug(
                "SubAgent %s 调用模型 %s，messages=%s，字符数=%s",
                self.agent_id,
                self.model,
                len(messages),
                sum(len(m.get("content", "")) for m in messages),
            )
            client = _get_llm_client()
            last_error: Exception | None = None
            for api_attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=self.temperature,
                        extra_query={"proxy_r_db": True},
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    if api_attempt < 2:
                        time.sleep(min(2 ** api_attempt, 4))
            else:
                raise RuntimeError(
                    f"SubAgent {self.agent_id} 模型调用连续失败 3 次"
                ) from last_error
            content = response.choices[0].message.content or ""
            dialog.append({"role": "assistant", "content": content})

            # 空回复：常见于代理闪断；不要当最终答复，催写/重试
            if not content.strip():
                self._empty_reply_retries += 1
                logger.warning(
                    "SubAgent %s 收到空回复，empty_retry=%s written=%s",
                    self.agent_id,
                    self._empty_reply_retries,
                    list(self._written_file_paths),
                )
                if self._written_file_paths:
                    if (
                        not self._written_deliverable_ready()
                        and self._empty_reply_retries <= 3
                        and tool_call_count < self.max_tool_calls - 1
                    ):
                        path_hint = next(iter(self._written_file_paths), None) or (
                            self.required_write_path or "验收标准指定路径"
                        )
                        dialog.append({
                            "role": "user",
                            "content": (
                                "上一轮回复为空，且目标文件尚未写完（正文被截断，或混入了工具 XML）。"
                                f"请立刻用 write_file（mode=a）从 `{path_hint}` 当前文末断点之后继续写完；"
                                "不要从头重写，不要把 <use_mcp_tool> 写进正文。"
                            ),
                        })
                        continue
                    if self._written_deliverable_ready():
                        return self._synthetic_write_done_reply()
                    return (
                        "文件写入未完成：正文被截断或混入工具调用标记，请从断点续写完整正文。"
                    )
                if (
                    self._empty_reply_retries <= 2
                    and tool_call_count < self.max_tool_calls - 1
                ):
                    path_hint = self.required_write_path or "验收标准指定路径"
                    dialog.append({
                        "role": "user",
                        "content": (
                            "上一轮回复为空。请立即用工具 write_file（mode=w）"
                            f"把**完整正文**写入 `{path_hint}`；"
                            "arguments 必须同时包含 file_path 与 content。"
                        ),
                    })
                    continue
                return content

            tool_call = _parse_tool_call(content)
            if not tool_call:
                if (
                    self.require_write_file
                    and not self.point_patch_mode
                    and not self._written_file_paths
                    and not self._write_nudge_used
                    and tool_call_count < self.max_tool_calls - 1
                ):
                    self._write_nudge_used = True
                    path_hint = self.required_write_path or "验收标准指定路径"
                    dialog.append({
                        "role": "user",
                        "content": (
                            f"你还没有成功调用 write_file。请立即用工具 write_file "
                            f"（mode=w）把**完整正文**写入 `{path_hint}`；"
                            "禁止只在对话中声称已修改。只改上轮反馈指出的问题，其余保持不变。"
                        ),
                    })
                    continue
                if (
                    self.require_write_file
                    and not self.point_patch_mode
                    and self._written_file_paths
                    and not self._written_deliverable_ready()
                    and self._completion_nudges < 3
                    and tool_call_count < self.max_tool_calls - 1
                ):
                    self._completion_nudges += 1
                    dialog.append({
                        "role": "user",
                        "content": self._completion_retry_message(),
                    })
                    continue
                return content

            # 完整稿已落盘后仍继续调工具 → 再给一次硬提示；仍不听则强制收工
            if self._force_finish_after_write and self._written_file_paths:
                self._repeat_write_rejects += 1
                logger.info(
                    "SubAgent %s 完整写入后仍调用工具，收工警告 #%s tool=%s",
                    self.agent_id,
                    self._repeat_write_rejects,
                    tool_call.get("tool_name"),
                )
                if self._repeat_write_rejects >= 2:
                    logger.info(
                        "SubAgent %s 完整写入后仍持续调工具，强制收工 rejects=%s",
                        self.agent_id,
                        self._repeat_write_rejects,
                    )
                    return self._synthetic_write_done_reply()
                dialog.append({
                    "role": "user",
                    "content": (
                        "【强制收工】目标文件已完整写入，禁止再调用工具。"
                        "请不要输出 tool call；直接用一两句话确认已写入路径后结束。"
                    ),
                })
                continue

            tool_call_count += 1
            tool_name = tool_call["tool_name"]
            arguments = tool_call["arguments"]
            write_note = ""
            if tool_name == "write_file":
                arguments, write_note = self._prepare_write_file_arguments(arguments)
                if arguments is None:
                    self._repeat_write_rejects += 1
                    logger.info(
                        "SubAgent %s 工具 #%s: write_file 已拒绝（重复全文） "
                        "rejects=%s cached_files=%s",
                        self.agent_id,
                        tool_call_count,
                        self._repeat_write_rejects,
                        list(self._file_cache.keys()),
                    )
                    dialog.append({"role": "user", "content": write_note})
                    if self._repeat_write_rejects >= 2 and self._written_file_paths:
                        logger.info(
                            "SubAgent %s 重复写入达上限，强制收工",
                            self.agent_id,
                        )
                        return self._synthetic_write_done_reply()
                    continue
            safe_args = {
                key: (f"<内容 {len(value)} 字符>" if key == "content" and isinstance(value, str) else value)
                for key, value in arguments.items()
            }
            logger.info(
                "SubAgent %s 工具 #%s: %s args=%s cached_files=%s",
                self.agent_id,
                tool_call_count,
                tool_name,
                safe_args,
                list(self._file_cache.keys()),
            )

            if tool_name not in registry:
                raw_result = json.dumps({"success": False, "error": f"未知工具: {tool_name}"}, ensure_ascii=False)
            elif tool_name == "write_file" and self.point_patch_mode:
                raw_result = json.dumps({
                    "success": False,
                    "error": (
                        "点对点修订模式下禁止调用 write_file。"
                        "请把需要修订的各集完整章节（从 ## E{n} 标题开始）直接写在回复正文中，"
                        "主 Agent 会自动把它们合并进已有文件。"
                    ),
                }, ensure_ascii=False)
            elif tool_name == "write_file" and (
                not arguments.get("file_path") or not arguments.get("content")
            ):
                hint = (
                    "write_file 参数解析失败（常见原因：content 过长或含未转义引号/换行导致 JSON 无效）。"
                    "请改用 <file_path> 与 <content> 分标签格式（见 system 说明）；"
                    "超长文档请分批写入同一 file_path（首次 w，后续 a；若仍用 w，框架也会自动改为 a 追加）。"
                )
                if tool_call.get("parse_error"):
                    hint += f" 解析错误: {tool_call['parse_error'][:200]}"
                raw_result = json.dumps({
                    "success": False,
                    "error": hint,
                }, ensure_ascii=False)
            else:
                try:
                    raw_result = registry[tool_name](**arguments)
                except Exception as e:
                    raw_result = json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

            if tool_name == "write_file":
                try:
                    wf = json.loads(raw_result)
                except json.JSONDecodeError:
                    wf = {}
                if wf.get("success") and wf.get("file_path"):
                    written = arguments.get("content", "")
                    write_mode = str(wf.get("mode") or arguments.get("mode") or "w")
                    if written:
                        self._cache_write_result(wf["file_path"], written, write_mode)
                    self._written_file_paths.add(wf["file_path"])
                    cached = self._file_cache.get(wf["file_path"], "")
                    if (
                        self._document_complete(cached, wf["file_path"])
                        and self._written_deliverable_ready()
                    ):
                        self._force_finish_after_write = True
                        self._repeat_write_rejects = 0
                    else:
                        self._force_finish_after_write = False
                        if (
                            tool_call.get("truncated_tool_call")
                            or _looks_truncated_markdown(cached)
                            or _is_corrupted_artifact_content(cached)
                            or self._enforces_typed_completion()
                        ):
                            write_note = (
                                f"{write_note} 【截断续写】本次写入的正文不完整"
                                "（输出被截断，或工具 XML 已被剥除）。"
                                "请立刻再调用 write_file（mode=a）从断点之后继续写完，"
                                "不要从头重写全文，不要把 <use_mcp_tool> 写进 content。"
                            ).strip()

            if tool_name == "read_file":
                self._cache_read_result(raw_result)

            model_result = self._format_tool_result_for_model(tool_name, raw_result)
            if tool_name == "write_file" and write_note:
                model_result += f"\n{write_note}"
            dialog.append({"role": "user", "content": model_result})

        raise RuntimeError(
            f"SubAgent {self.agent_id} 达到工具调用上限 {self.max_tool_calls}，任务未形成最终答复"
        )

# endregion

# region JudgeAgent
class JudgeAgent:
    """判断当前步骤是否完成。"""

    def __init__(self, model: str = "gpt-4o", llm_call: LLMCall = code_lab):
        self.model = model
        self.llm_call = llm_call

    def evaluate(
        self,
        step: PlanStep,
        output: str,
        prior_context: str = "",
        source_context: str = "",
        fidelity_rules: str | None = None,
    ) -> dict[str, Any]:
        rules = fidelity_rules if fidelity_rules is not None else _fidelity_rules_for_judge(step)
        source_block = ""
        if source_context:
            source_block = f"""
## 源文件原文（用于忠实度校验，产出必须与之一致）
{source_context}

## 忠实度验收规则
{rules}
"""

        prompt = render_prompt(
    "judges/general_judge.md",
    STEP_NAME=step.name,
    STEP_DESCRIPTION=step.description,
    STEP_SUCCESS_CRITERIA=step.success_criteria,
    PRIOR_CONTEXT_IF_PRIOR_CONTEXT_ELSE=prior_context if prior_context else '（无）',
    SOURCE_BLOCK=source_block,
    OUTPUT=output,
)
        logger.debug("Judge 调用模型 %s，提示词字符数=%s", self.model, len(prompt))
        _, ret = self.llm_call(prompt, model=self.model)
        data = extract_json_from_advice_file(ret)
        if not data or "done" not in data:
            return {"done": False, "score": 0, "feedback": "判断 Agent 返回格式异常，请继续完善产出。", "summary": ""}
        if data.get("fidelity_ok") is False:
            issues = data.get("fidelity_issues") or []
            issue_text = "；".join(issues) if issues else "产出与源文件不一致"
            data["done"] = False
            data["feedback"] = f"忠实度未通过：{issue_text}。{data.get('feedback', '')}"

        episode_fixes = data.get("episode_fixes")
        if isinstance(episode_fixes, dict) and episode_fixes:
            lines = [
                f"E{k}：{v}" for k, v in sorted(
                    episode_fixes.items(),
                    key=lambda x: int(x[0]) if str(x[0]).isdigit() else 0,
                )
            ]
            guide = "【分集修订指引】\n" + "\n".join(lines)
            data["feedback"] = f"{guide}\n\n{data.get('feedback', '')}"
        return data

# endregion

@dataclass(frozen=True)
class CreativeReviewSpec:
    """Independent semantic review dimension for non-episode creative artifacts."""

    key: str
    title: str
    criteria: str
    step_types: tuple[str, ...]
    prompt_file: str = "judges/creative_dimension_judge.md"

CREATIVE_REVIEW_SPECS: tuple[CreativeReviewSpec, ...] = (
    CreativeReviewSpec(
        key="event_variety",
        title="事件创新与去重复 Judge",
        step_types=("world_enrichment", "story_enrichment"),
        criteria=(
            "差异化优先看「货」与「事」，不苛求换变现渠道："
            "反复走同一套变现流程（如拿异界货→找同一鉴定人/渠道→到账）可以接受，不得仅因流程同构判失败；"
            "真正要避免的是物资与冲突功能重复：跨界采购/交换的具体物资品类应随阶段需求多样化，勿长期只堆方便面、精盐、军大衣等同质清单；应按异界缺口扩展食品、御寒、医疗、照明、防护、容器等不同品类，"
            "以及冲突/交易结果带来的新信息、代价、资格、关系或风险变化。"
            "若反复出现救援、旁人震惊或反派被财富震慑等场次，差异化可来自人物关系、地位人情、资源品类、立场差异、旁人反应，"
            "或从生存需求到成长需求的需求层次变化；不能把换一天、换衣服或换一组动作当成差异化。"
            "互动差异化优先信息差/认知差：A 误判 B 的动作或前半句为坏局面，B 随后动作或后半句翻出更好结果；"
            "勿把换皮同构冲突当成差异化。"
            "买卖因果：较大量采购/备货须先有具体需求再购买；鼓励用更多样、更贴需求的物资清单体现备货，"
            "不得仅因「手头余额较大但采购总价看起来偏少」或「未把余额花光」判失败。"
            "进账出处：大额进账须能追到付款方家底，金额与身份处境相称；支付能力不足者当场巨款必须判失败。"
            "进账也可经信息差互动兑现（误以为来闹事/求助，实则报恩送钱送货等），须写明缘由与钱的出处，不得因此判失败。"
            "自我牺牲/卖惨红线：禁止用淋雨、绝食、自残等方式换取他人认可、准入、收留或感动（如雷雨夜浑身湿透站门外求收留）；"
            "但同伴/重要关系人陷入真实危险或困难时，主角冒雨、涉水、连夜赶去救援或帮忙，属于正当护短与主动选择，不得仅因出现淋雨、浑身湿透、天气恶劣就判失败——须区分「卖惨换认可」与「为救人而行动」。"
            "反派/对手手段去重复：同一反派连续使用同质物理/环境手段（如多次切断电源、反复破坏电闸、重复围堵同一地点）须判失败，并指出升级或差异化方向（改目的、改代价、改破局方式）；"
            "不同反派或不同场景复用类似手段时，须带来新信息、新风险或新关系变化，不能把换皮同构手段当成创新。"
            "禁止精密仪器与专业方案话术，须日常可拍；但可拍不得退化成一眼定性的符号化魔术秀"
            "（清水变色、植物枯萎、青筋暴起、红笔大字写结论等）——此类出现必须判失败，"
            "并要求改成暧昧可误读的半张线索，由行家对比/考问与人际反应坐实。"
        ),
    ),
    CreativeReviewSpec(
        key="scene_variety",
        title="场次套路去重 Judge",
        step_types=(
            "world_enrichment", "story_enrichment", "story_planning", "outline_batch",
        ),
        criteria=(
            "本维度只查「同一套路是否换皮复用」，判定必须逐段阅读语义，"
            "严禁用关键词命中、词频统计或正则匹配来认定某段是什么戏。"
            "**不得按功能类型做配额统计**：不统计同类连排几段、不计算某类占比、不要求高低强度交替、"
            "不要求逐段标注叙事功能类型或手段指纹。同类戏份连着写、整批集中在同一种冲突形式上，"
            "只要每次的破局手段与局面结果不同，均不构成失败。\n"
            "1. 换皮不算差异化：同一套路只换地点、换对手、换货物、换一组动作，仍记为复用；"
            "真正的差异化必须改变**达成手段或局面结果**"
            "（从动手改为谈条件、从谈条件改为借人情、从借人情改为当众验货）。"
            "凡两段/两个节点的破局手段与结果实质相同，判失败并点名应换成哪种手段。\n"
            "2. 下列套路化桥段全剧各最多一次，再出现必须判失败："
            "武力挡险后包扎/送热食/披外套；对视后质问身份再用职业身份圆场；"
            "同一类会议用同一类文件打脸；同一对手重复围堵/别车/断电。\n"
            "3. 若为 story_planning：每个节点若仍拆成正文/反转/钩子三行字段，必须判失败并要求改回单行因果；"
            "若只换地点/对手/货物而破局手段与局面结果同构，亦判失败。\n"
            "4. 替代方案约束（硬线）：feedback 给出的替代破局手段必须同时满足其它硬规则——"
            "不得建议精密仪器、科学原理讲解或管理学方案包装；不得建议法律流程、报警、执法介入作为翻盘武器；"
            "不得建议凭空出现的道具、证据或情报（须能写出可拍的取得动作）；"
            "不得建议悬浮信任标签（送糖果、送早餐、按套路包扎、雨中送伞）。"
            "凡建议本身会撞上另一条硬规则，即属无效建议，必须换一个可执行方向。\n"
            "5. 人际机制的差异化标准：「权威/专家/长辈当众站队」是人情社会维度要求的合法机制，"
            "**不得要求彻底摒弃**；只能要求换成另一种人际机制（利益交换、阵营内讧、软肋施压、"
            "圈层名声压力、关键人物反水、当场考问真本事等），或换掉达成路径"
            "（谁请动的、付出什么代价、对手如何反制、局面结果有何不同）。"
            "同一机制若换了发起人、代价与局面结果，不记为换皮。\n"
            "失败时 feedback 必须逐条列出「第几段 — 与哪一段复用了同一套路 — 作为依据的那句实际动作」，"
            "并点名应换哪一种破局手段；不得只笼统说「too repetitive」。"
        ),
    ),
    CreativeReviewSpec(
        key="perspective",
        title="多视角 Judge",
        step_types=(),
        criteria=(
            "检查本批是否有至少独立两段由非主角的视角围绕主角展开的剧情。通过配角或者反派的交流、动作等侧面描写主角在其他人眼中的形象。不必再给每个配角各开一条独立故事。只有在配角视角交流、动作等侧面描写主角在其他人眼中的形象（神态描写不算），才通过。配角是有名字的，配角视角不是路人视角。"
        ),
    ),
    CreativeReviewSpec(
        key="social_texture",
        title="人情社会 Judge",
        step_types=(
            "world_enrichment", "story_enrichment", "character_enrichment", "story_planning",
            "outline_batch",
        ),
        criteria=(
            "判断产出是否符合一般短剧的人情社会质感。除非源世界观明确是法律、刑侦、庭审、"
            "商战合规或合同纠纷题材，否则合同、协议、声明、律师、监控、录音、流水、报告和"
            "证据链只能是必要背景，不能被反复用作主要冲突解决器、打脸武器或高潮陈列。\n"
            "1. 审查范围：本维度只判**冲突高潮靠什么完成**——靠人与人的选择、地位、"
            "信任、圈层态度和公开反应，还是靠一叠文书/录音/报警把对手压住。"
            "不判文笔、格式、场次是否同质、道具来源、人物逻辑，这些由其它 Judge 负责。\n"
            "2. 人情机制不止一种：合格的人际破局手段至少包括——利益交换与让渡、"
            "挑拨对手阵营内讧、拿捏软肋或人情债、圈层态度与名声压力、关键人物当众改口或反水、"
            "熟人引荐、当场考问真本事、公开场合的地位落差与不能当场翻脸的规矩、行家现场观察与担保。"
            "若某弧改用了上列其它人际机制、且高潮仍由人际博弈完成，必须判通过；"
            "严禁因为「没有请出专家或元老」而判失败，也不得在 feedback 中指定必须请某位权威到场。\n"
            "3. 与去重的协同：若「权威当众站队」在前文弧段已用过，本维度**不得**要求再次使用，"
            "只能要求换成第 2 条中的另一种人际机制。凡 feedback 会导致同一破局手段在多个弧段"
            "重复出现，即属越权，必须改写建议。\n"
            "4. 若产出用一叠合同/证据让对手哑口无言，或把普通生活矛盾扩写成法律流程，判失败并指出"
            "应换成第 2 条中的哪种人际机制、哪种现场动作与哪种人际后果。真实交易的一句合同背景不单独判错。"
            "揭露性证据（鉴定书、录像、账目）可作为引爆点出现，只要最终定局由人际博弈完成，不判失败。\n"
            "5. 按马甲题材正式揭穿隐藏身份时，反派出示录像、通话录音、现场指认等属于揭露必要证据，不得因此判失败；"
            "冲突高潮仍须靠人际博弈完成，不能把报警/等警察当作主要翻盘武器；"
            "但在事件已落定、反派大势已去后，警察/警方到场带走作收尾收束，不视为违规依赖官方司法。\n"
            "6. 建议须可执行且不违反其它硬规则：不得建议改用精密仪器、科学原理讲解、法律流程或"
            "执法介入作为翻盘武器，也不得建议凭空出现的证据、道具或情报；"
            "不得建议用清水变色、植物枯萎、青筋暴起、红笔结论词等一眼定性魔术秀替代鉴证。"
        ),
    ),
    CreativeReviewSpec(
        key="plan_coherence",
        title="Story Plan 逻辑 Judge",
        step_types=("story_planning",),
        prompt_file="judges/story_plan_logic_judge.md",
        criteria=(
            "只检查人物目标与行动是否合乎逻辑，不检查文笔、格式、题材口味、表文自洽。"
            "须先检查每十集弧是否有且仅有一条唯一主线，且核心事件串行推进（上一节点冲突落定后下一节点才启动）；"
            "同弧内多主线并行、双危机同时高潮或前事未结即切换目标，必须判失败。"
            "必须按十集弧提取内容，再对每弧中实际行动的有名人物做「目标→行动→逻辑」三步："
            "1. 对照 character_bible 的外部目标/内在需要/行为底线，结合本弧处境，先写清该人物本弧想得到或阻止什么；"
            "禁止用行动倒推一个漂亮目标。"
            "2. 再从因果链节点摘出该人物实际做了什么；禁止写“参与了本弧主线”。"
            "反工具人只适用于有持续目标、跨节点做选择的主推配角："
            "此类角色有名有戏却只送资源、解释设定或替主角跑腿、没有按自己目标做选择，必须判失败。"
            "仅出场一次、职责就是提供专业结论/鉴定/物证的功能证人（如一次性鉴定专家），不适用反工具人条款；"
            "不得因其只宣读结论、未经历威逼利诱而判失败，也不得要求为其硬加个人冲突戏。"
            "3. 判断怎么做是否成立：行动是否推进其本弧目标；所依赖信息当时是否可能知道；"
            "是否超出能力/权限/家底/武力；从目标到结果是否缺请求、付出或对手回应；是否违背行为底线。"
            "3b. 道具与情报链（按物件查，硬线）：逐弧列出关键物件与情报（钥匙、印章、文件、证据、账目、密码、行踪），"
            "每件核对三端——来源：前文是否有某人取得它的可拍动作，"
            "用「早已转移」「顺手牵羊拿走」「此前已发现线索」事后追认的判失败；"
            "去向：取得后两个节点内是否被真正用上并影响结果，拿到却再没用过（后续改用别的办法解决）判失败；"
            "知情：使用者凭什么知道它在哪、是哪一件、里面装着什么，无交代判失败。"
            "同一段先宣布方案 A 又无代价改用方案 B，亦判失败。"
            "4. 主角自主性与强强对抗（硬线）：主角本弧必须有能转化为具体试探、交易、结盟、反制、"
            "设局或索取的主动欲望；只被事件推着走、只对别人的动作做反应，判失败。"
            "主要对手必须智商在线，能识破试探、能反将一军、能开出对方难以拒绝的条件；"
            "靠对手突然变蠢、忘记自己已知的情报或放弃明显优势来让主角过关，判失败。"
            "男主写成万能解题保镖（凡事由他出面摆平、动手救场、掏钱兜底），"
            "或女主降智为被动等待救援的受害者，均判失败，"
            "并指出该弧女主应有的主动判断、交易或反击。"
            "5. 每集同框（硬线，仅故事类型含甜宠时适用）：「本段允许出现的亲密行为」那一栏"
            "写的是本弧最高强度的一场，**不是**亲密戏总量上限。"
            "甜宠题材要求**每个节点（每集）都有男女主同框互动**，且该节点的局面变化里除主线推进外"
            "**每十集弧最多允许 1 个例外节点**（留给反派或配角视角的推进）；其余节点缺同框关系变化即判失败，"
            "并逐一点名哪些节点应改写成两人同场博弈。\n"
            "互动强度须对齐当前感情阶段：排斥/注意期写成误判、假扮、命令式触碰、惩罚性亲密、"
            "路人、仅传闻/伏笔、尚未登场者不必建卡。漏审任一十集弧必须判失败。"
            "失败时 feedback 必须点名「哪一弧、哪个人物、目标是什么、实际做了什么、逻辑断在哪」，"
            "并给出修订方向：改该人物的行动/因果，不要改 character_bible 硬目标。"
        ),
    ),
    CreativeReviewSpec(
        key="information_economy",
        title="信息释放与长线结构 Judge",
        step_types=("story_planning", "outline_batch"),
        criteria=(
            "只检查重型事件与核心线索的消耗节奏，不检查文笔、格式、场次同质与人物逻辑。"
            "先从标题的集数区间判断本弧/本批处于全剧哪个阶段："
            "全剧前 20% 集数视为前期（60 集剧即 E1–E12，其它总集数按比例换算）。\n"
            "1. 前期任务达标：前期必须完成三件事——建立一句话能复述的高概念核心危机；"
            "完成一次阶段性的初步夺权（拿回一个位置、一笔资源或一次话语权），"
            "让观众看到主角有反击能力；把焦点顺势推向更深层的身份疑云或组织暗线，答案保持模糊。"
            "缺任一项须扣分并写清补法。\n"
            "1b. 底牌分层台账是合同（硬线）：story_plan 边界表后应有 `### 底牌分层台账`，逐弧声明"
            "「揭开＝本弧唯一新揭的一层｜保留＝本弧结束仍不能回答的模糊点」。"
            "有台账时以台账该行为准：本弧实际揭露量超出「揭开」列即判失败，"
            "并点名多揭的是哪一层、应挪到台账哪一行；「保留」列的模糊点若在本弧被回答，同样判失败。"
            "**不得**因为本弧没有揭开台账分配给其它弧的底牌而判失败——那是别的弧的份额。"
            "若产出根本没有台账，判失败并要求补写台账，同时说明各弧应如何分层。\n"
            "2. 前期禁止结算（硬线）：**只对落在前期集数内的节点适用**——"
            "跨前期边界的弧（如 60 集剧的 E11–E20）只审 E11–E12 段的节点，"
            "不得把该弧后半段（已属中期）的结算当作前期结算判失败。前期出现下列任何一项必须判失败——"
            "把烂账/旧案查清结案；拿到能一击定胜负的铁证；"
            "彻底击垮核心反派（入狱、破产、身死、公开身败名裂）；"
            "逼供出幕后主使的真实身份或最终目的；"
            "让长线伪装型黑手在尚未被主角起疑前，以身体特征或私人物证自曝身份"
            "前期只允许组织/案件级半张线索，不得把铁证落到某个尚未被怀疑的伪装者身上。"
            "修订方向一律改成「只拿到半张」：查到一半发现更大盘口、证据不完整或当场被销毁、"
            "击垮的是替身/马前卒、供出的是上一级而非最终主使；"
            "伪装者自曝类改为案件级线索或删掉该破绽。\n"
            "3. 底牌分层与去重：核心秘密（谁是谁、谁在骗谁、终极目的）须分层释放，"
            "每个十集弧最多消耗一层；同一层秘密在两个弧段各揭一次判失败。"
            "本弧若一次抛出两层以上底牌，判失败并指出应推迟到哪个弧。\n"
            "4. 压迫感守恒：解决一个旧危机的同时必须暴露一层新的未知，使整体未知量不下降。"
            "若本弧结束后观众已无重大疑问，判失败并指出应保留哪个模糊点。\n"
            "5. 反后期强行升级：若本弧靠「更大的阴谋」「更强的敌人」「更离谱的身世」凭空加码"
            "来维持压迫感，说明前期消耗过度；判失败并指出应回改的前期结算点，而不是继续往后加码。\n"
            "6. 根因在边界表时要点名边界表：若本弧的结算是边界表该行的「主线/阶段终点」或底牌分层台账"
            "直接规定的，说明问题出在上游分配方案而不是本弧节点。此时 feedback 必须写明"
            "「边界表/台账中 EX-EY 这一行需改成哪种半张结果」，并给出本弧在不与该行冲突的前提下"
            "可以先做的降级写法；不得只要求本弧节点自行违背边界表。\n"
            "失败时 feedback 必须点名「哪一弧/哪一批、被提前消耗的是哪个事件或哪条底牌、"
            "应改成哪种半张结果、新暴露的未知应该是什么」，不得只笼统说「信息释放过快」。"
        ),
    ),
)

def _creative_review_specs_for_step(step: PlanStep) -> list[CreativeReviewSpec]:
    return [
        spec for spec in CREATIVE_REVIEW_SPECS
        if step.step_type in spec.step_types
    ]


def _extract_named_markdown_section(text: str, heading: str) -> str:
    """提取 `### heading` 区块，直到下一个同级标题。"""
    pattern = rf"(?ms)^###\s+{re.escape(heading)}\s*\n(.*?)(?=^###\s+|\Z)"
    match = re.search(pattern, text or "")
    if not match:
        return ""
    body = match.group(1).strip()
    return f"### {heading}\n{body}" if body else ""


def _creative_judge_source_block(spec: CreativeReviewSpec, source_context: str) -> str:
    """Story Plan 逻辑 Judge 优先保留人物设定，避免 18k 截断切掉目标账本。"""
    raw = (source_context or "").strip()
    if spec.key != "plan_coherence":
        return raw[:18000]
    parts: list[str] = []
    for heading in ("character_bible.md", "world_bible.md"):
        block = _extract_named_markdown_section(raw, heading)
        if block:
            parts.append(block)
    if parts:
        return "\n\n".join(parts)
    return raw[:24000]


def _flatten_arc_audits(arc_audits: Any) -> list[str]:
    """把逐弧人物卡压成 findings 行，便于日志与重写指令。"""
    if not isinstance(arc_audits, list):
        return []
    lines: list[str] = []
    for audit in arc_audits:
        if not isinstance(audit, dict):
            continue
        arc = str(audit.get("arc") or "?").strip()
        characters = audit.get("characters")
        if not isinstance(characters, list):
            continue
        for item in characters:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "?").strip()
            goal = str(item.get("goal") or "").strip()
            actions = str(item.get("actions") or "").strip()
            logic_ok = bool(item.get("logic_ok"))
            issue = str(item.get("issue") or "").strip()
            verdict = "通过" if logic_ok else f"失败：{issue or '未说明断点'}"
            lines.append(
                f"[{arc}] {name} | 目标：{goal or '（未写）'} | "
                f"行动：{actions or '（未写）'} | 逻辑：{verdict}"
            )
    return lines


class CreativeDimensionJudgeAgent:
    """A code_lab semantic critic for perspective and short-drama social texture."""

    def __init__(
        self,
        spec: CreativeReviewSpec,
        model: str = "gemini-3.1-pro-preview",
        llm_call: LLMCall = code_lab,
    ):
        self.spec = spec
        self.model = model
        self.llm_call = llm_call

    def evaluate(
        self,
        step: PlanStep,
        output: str,
        *,
        source_context: str = "",
    ) -> dict[str, Any]:
        source_block = _creative_judge_source_block(self.spec, source_context)
        prompt = render_prompt(
            self.spec.prompt_file,
            SELF_SPEC_TITLE=self.spec.title,
            STEP_NAME=step.name,
            SELF_SPEC_CRITERIA=self.spec.criteria,
            SOURCE_BLOCK_IF_SOURCE_BLOCK_ELSE=source_block if source_block else "（无额外源上下文）",
            OUTPUT=output,
            JUDGE_PASS_SCORE_THRESHOLD=JUDGE_PASS_SCORE_THRESHOLD,
        )
        _, ret = self.llm_call(prompt, model=self.model)
        data = extract_json_from_advice_file(ret)
        if not isinstance(data, dict) or "done" not in data:
            return {
                "done": False,
                "score": 0,
                "feedback": f"{self.spec.title} 返回格式异常，无法确认本维度合格。",
                "findings": [],
                "arc_audits": [],
            }
        try:
            score = max(0, min(100, int(data.get("score", 0))))
        except (TypeError, ValueError):
            score = 0
        done = bool(data.get("done")) and score > JUDGE_PASS_SCORE_THRESHOLD
        findings = data.get("findings")
        if not isinstance(findings, list):
            findings = []
        arc_audits = data.get("arc_audits")
        audit_lines = _flatten_arc_audits(arc_audits)
        if audit_lines and not findings:
            findings = audit_lines
        failed_lines = [line for line in audit_lines if " | 逻辑：失败" in line]
        if failed_lines:
            done = False
        feedback = str(data.get("feedback", "")).strip()
        if failed_lines:
            extra = [line for line in failed_lines if line not in feedback]
            if extra:
                feedback = f"{feedback}\n" + "\n".join(extra) if feedback else "\n".join(extra)
        return {
            "done": done,
            "score": score,
            "feedback": feedback,
            "findings": findings,
            "arc_audits": arc_audits if isinstance(arc_audits, list) else [],
        }

def _merge_creative_judge_verdicts(
    base_verdict: dict[str, Any],
    dimension_verdicts: list[tuple[CreativeReviewSpec, dict[str, Any]]],
) -> dict[str, Any]:
    """Require code_lab semantic agreement for every selected creative dimension."""

    merged = dict(base_verdict)
    try:
        scores = [int(base_verdict.get("score", 0))]
    except (TypeError, ValueError):
        scores = [0]
    all_done = bool(base_verdict.get("done"))
    failed_feedback: list[str] = []
    breakdown: dict[str, dict[str, Any]] = {}

    for spec, verdict in dimension_verdicts:
        try:
            score = int(verdict.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        dimension_done = bool(verdict.get("done")) and score > JUDGE_PASS_SCORE_THRESHOLD
        scores.append(score)
        all_done = all_done and dimension_done
        feedback = str(verdict.get("feedback", "")).strip()
        breakdown[spec.key] = {
            "title": spec.title,
            "done": dimension_done,
            "score": score,
            "feedback": feedback,
            "findings": verdict.get("findings", []),
            "arc_audits": verdict.get("arc_audits", []),
        }
        if not dimension_done:
            failed_feedback.append(
                f"【{spec.title}】{feedback or '本维度未通过，请按本维度标准重写。'}"
            )

    base_feedback = str(base_verdict.get("feedback", "")).strip()
    feedback_parts: list[str] = []
    if not bool(base_verdict.get("done")) and base_feedback:
        feedback_parts.append(f"【总体/忠实度 Judge】{base_feedback}")
    feedback_parts.extend(failed_feedback)
    if feedback_parts:
        merged["feedback"] = "\n\n".join(feedback_parts)
    elif base_feedback:
        merged["feedback"] = base_feedback
    merged["done"] = all_done
    merged["score"] = min(scores) if scores else 0
    merged["creative_judge_breakdown"] = breakdown
    return merged

@dataclass(frozen=True)
class EpisodeJudgeSpec:
    """One independent semantic review dimension for episode batches."""

    key: str
    title: str
    criteria: str
    skill_kind: str = ""

EPISODE_JUDGE_SPECS: tuple[EpisodeJudgeSpec, ...] = (
    EpisodeJudgeSpec(
        key="reversal",
        title="反转 Judge",
        skill_kind="reversal",
        criteria=(
            "严格按照 reversal_SKILL.md 逐集执行以下审查，不得只看【反转】标签：\n"
            "1. 从正文前段指出让人物和观众有理由相信 A 的具体行动、证据或选择；"
            "如果 A 只写在标注里、只是角色嘴硬，或同类失败在前集已证明，判为“未成立”。\n"
            "2. 翻转事实举证：指出证明不是 A 而是 B 的新动作、物证、外部结果或不可撤回选择。\n"
            "3. 即时后果举证：指出 B 当场改变了哪项资格、关系、目标、风险、资源、控制权或下一步选择。"
            "执行 Skill 的删除测试：删掉该反转后人物若仍能按原计划继续，必须判失败。"
            "**认知颠覆测试（硬线）**：合格反转必须改变观众对人物立场、动机或关系的理解，"
            "而不只是改变谁赢了。逐集回答：反转之后，观众是否需要重新解释此前已经看过的某些行为？"
            "若不需要，则只是一次胜负结算，判为低质，并要求改造成"
            "「即时信息差（场上各方掌握的信息不同，谁先动用这个差谁赢）／"
            "现场设局（翻盘手段是本场之前已布置好的，回看能找到那个布置动作）／"
            "逻辑重构（一个新事实让先前所有反常行为同时得到解释）」三类之一。"
            "**关系位移**：翻盘之后至少一组人物关系的信任度、依赖度或敌意须发生可见改变；"
            "只改胜负不改关系的反转判为低质。\n"
            "4. 类型贴合：在 Skill 的14类中确定最接近的一类，并逐项核对该类“怎么写”的专属机制；"
            "输出所标类型与实际机制不符时必须指出正确类型。身份揭露要有证据和权力关系变化；"
            "能力/资源收获要先有缺口、展示规则并马上解决眼前问题；真相揭露要让伪装先发挥作用、"
            "证据来源合理且立即改变审判/合作/战局；规则资格逆转必须提前说明规则并执行结果；"
            "阵营倒戈必须有不能兼得的选择和行动站队；救援翻盘必须先把危机推到临界点再改变控制权；"
            "隐藏实力打脸属**受限套路**，本批十集内最多 2 集使用，且必须同时满足："
            "轻蔑有具体利益动机（不是纯粹嘴贱）、以可见动作反压并给出对手/旁观者反应、"
            "反压后关系与格局发生可见改变（不只是对手闭嘴）、"
            "并让观众重新理解主角此前的隐忍；只写「看似很弱→被轻视→轻松反杀」判失败。"
            "关系推进可以成立，但必须用告白、拒绝、称呼转换、公开站队、交付或身体动作等证明关系"
            "和可选行动已改变；仅“态度松动、开始理解、关系缓和一层”不成立。\n"
            "5. 去重与字段：相邻集不得只替换道具重复同一反转公式；若产出含【反转】字段，"
            "该字段只能定位上述正文事实，不得补写正文没有的因果或复述整场戏；"
            "若为本步划分表（无标注字段），则整段叙事即证据，不得因缺少【反转】标签判失败；"
            "划分表还须检查各集翻转事件本身有区分度，同构复述判失败。\n"
            "6. 反机械开挂（硬线）：下列解围方式一律判失败，并要求改写成由人物意志与前期布置驱动的翻盘——"
            "（1）突然停电、断网、地震、有人恰好闯入等与人物意志无关的巧合解围；"
            "（2）权威专家/大佬/上级空降站台：凡出面定调的权威，必须是前文已铺垫过关系或立场的角色，"
            "且到场理由来自其自身动机；首次露面即一锤定音判失败；"
            "（3）凭空掏出未铺垫的证据、录音、遗嘱、验伤报告——任何决定性物证，"
            "前文必须出现过它的来源动作（谁在何时拿到、录下或保存），指不出来源动作即判失败；"
            "（4）「不慎遗落带名字的物件」被人捡到型巧合。\n"
            "修订意见必须明确标注问题属于“旧判断未成立 / 翻转事实不可验证 / 无即时后果 / "
            "类型机制错配 / 与前集重复 / 只翻胜负未颠覆认知 / 机械开挂解围 / 决定性证据未铺垫 / "
            "公式化打脸”中的哪一项，并给出符合对应 Skill 类型的重构方向。"
            "重构方向必须保持大纲剧情走向不变；划分阶段允许建议在集中段补已出场人物互动，"
            "集尾默认锁回 outline 原文；若建议「吓一吓玩笑钩子」须同时规划下集开头揭穿→放松→回主线，"
            "且「有鬼」须为观众已知内容；"
            "不得建议改变事件结果或阶段目标；"
            "各集内容雷同必须打低分并要求拉开区分度；"
            "feedback / episode_fixes 只谈反转落点，不要按正文/反转/钩子三项重写。"
        ),
    ),
    EpisodeJudgeSpec(
        key="hook",
        title="钩子 Judge",
        skill_kind="hook",
        criteria=(
            "严格按照 hook_SKILL.md 逐集执行以下审查，不得只看【钩子】标签：\n"
            "1. 最低结构三问：正文结尾是否已有证据出现、命令下达、攻击启动、人物现身、关系动作落地等内容；是否有具体人物/资源正在受影响且事件卡在明确一步；下一集是否只能先执行质问、"
            "拆封、追赶、阻止、验明、救人、应战等具体动作。任一缺失即不属于强钩子。\n"
            "2. 切断质量：优先检查是否形成“不可撤回的新事实＋迫近后果”。钩子必须包含动作，以及台词"
            "或可见结果；纯环境、作者总结、“悬念拉满”、泛泛疑问和只写情绪名称均不合格。"
            "**临界定格（硬线）**：切断点必须停在视觉冲击、强烈情绪爆发、关系越界或秘密暴露"
            "**发生的前一秒**——触发动作已不可撤回地启动，但结果尚未兑现："
            "刀已举起未落下、话已出口未听完、门已推开未看清、指认的手已抬起未落到人身上。"
            "若本集结果已经兑现完毕、集尾只剩交代与收拾，判失败并要求把切断点前移到兑现前那一拍。"
            "**流程性事务预告一律判失败（硬线）**：集尾若是「决定去调查／准备调查／明天再查」"
            "「打车回家／上车出发／赶往某地」「下达指令让人去办」「安排会议／约见面／定计划」"
            "「收拾东西／整理资料／拨号说要办事」，即便写成了动作句也不合格。"
            "判定方法：把该钩子概括成「他去做一件事」，若仍然成立，即为流程预告。"
            "【切断点】必须是正文已经演出的最后动作/台词/可见结果，【悬而未决】必须说明对象与卡点，"
            "【下一集必须承接】必须是可执行首动作，三项不得互相复制；"
            "若为本步划分表（无标注字段），则从叙事末尾直接抽取上述三项，不得因缺少【钩子】标签判失败。\n"
            "3. 类型贴合：在 Skill 的9类中确定最接近的一类，并核对该类“怎么写”的专属机制："
            "震惊与真相要先出现证据、再有动作/台词反应、停在真相造成的新问题；危机与对抗要写清"
            "危险源、受害对象和升级动作；决策与新篇属**受限类型**，每十集最多 1 次，"
            "且必须切在该决定当场引发的对抗性后果上（对方翻脸、第三方听见、命令执行到一半被撞破），"
            "只写「明确决定＋立即执行」（拨号、看地图、拿武器、出发、下令、打车）一律判失败，"
            "明日安排/准备/想调查更不成立；关系变化必须用站位、触碰、交付、下跪、"
            "离开或直白台词证明下一步选择改变；系统能力奖励要先有界面/身体/物品的可见变化，再确认"
            "完成的可见结果，若开启新任务应改判决策与新篇；喜剧或情感余味必须落到可表演动作与直白"
            "台词，不能只写抽象心情；故事走向反转必须由角色实际行为或语言违背已建立预期。"
            "钩子内容可以参考钩子模板的例子。\n"
            "4. 钩子与反转分工：反转负责推翻本集旧判断，钩子负责把翻转后的未决后果推给下一集；"
            "可以同场，但不能是同一句摘要。若反转已闭合、钩子只是重复宣布该结果，判失败。\n"
            "5. 强度与承接：十集末的钩子必须在上述结构合格的基础上，升级阶段目标、核心关系、重大资源"
            "或生存/名誉风险。下一集开头必须先处理这个钩子留下的未决事件；如果下一集可以无视它另起任务，"
            "本集钩子就不合格。\n"
            "6. 题材对齐 / 甜宠填充：钩子类型必须对齐当前故事类型。"
            "若对应 Skill 含甜宠，本批十集须以**关系填充型钩子**为主："
            "至少 7 集切断点落在男女主（或核心 CP）同框互动临界，悬而未决是关系筹码未决，"
            "下一集首动作须先回应对方；优先第4类关系变化，其次第9类走向反转、带关系后果的第1类震惊。"
            "纯外部危机与对抗（第2类、切断点无 CP 关系筹码）十集最多 2 集且不得连续；"
            "纯调查/纯反派独角戏/纯物证悬疑/纯董事会打脸而无关系未决，必须判失败。"
            "禁止十集全是对视质问身份、递物被拒或包扎圆场。"
            "纯气氛、心跳、无动作切断仍判失败。\n"
            "7. 危险源去同质：统计本批十集集尾切断所依赖的压迫来源。"
            "同一类外部危险（车辆冲撞、脚步声逼近、刀刺过来、火灾、坠落、枪口）在本批超过 2 集使用，"
            "或连续两集重复同一类，必须判失败，并要求改用关系越界、秘密暴露、公开羞辱、"
            "资源剥夺、身份错认等其它切断方式。\n"
            "8. 底牌不得预支：钩子只能消耗本集新产生的未决后果。"
            "若某集为了造钩子而提前抛出核心身份底牌（卧底、真实身份、幕后关系、终极目的），"
            "或把后期才该揭的答案当场甩出，必须判失败，并要求换成同场可用的次级悬念。\n"
            "修订意见必须明确标注问题属于“触发未发生 / 未决事件不具体 / 下一集可绕开 / 类型机制错配 / "
            "切断点不可拍 / 与反转重复 / 甜宠未用关系填充钩子 / 甜宠危机钩子超额或同构 / "
            "流程性事务预告 / 结果已兑现未卡临界 / "
            "危险源单一化 / 提前甩底牌”中的哪一项，并给出符合对应 Skill 类型的切断动作。"
            "划分阶段的修订可重切/调序，并可建议在集中段补已出场人物互动；"
            "剧情走向不得变；集尾默认必须是 outline 原文；"
            "若使用「吓一吓玩笑钩子」（配角/反派善意玩笑或虚张声势吓内心有鬼的主角），"
            "「有鬼」内容必须是观众已知事实，禁止用观众尚不知的新秘密当由头；"
            "允许集尾为新写玩笑切断，但必须判定下一集开头能否先揭穿玩笑、主角放松后再回主线，"
            "且玩笑不得兑现成真威胁或引入新事件结果；未使用该例外时仍不得用新写句子替换集尾；"
            "各集内容雷同必须打低分并要求拉开区分度；"
            "feedback / episode_fixes 只谈钩子切断，不要按正文/反转/钩子三项重写。"
        ),
    ),
    EpisodeJudgeSpec(
        key="separation",
        title="正文分工 Judge",
        criteria=(
            "逐集只审【正文】【反转】【钩子】的职责分离。反转和钩子事件必须已经在正文演出，"
            "标注只能做短因果/切点定位，不能换一种说法复述整段正文，也不能在标注中新增正文没有的场景。"
            "反转负责推翻判断并落下后果，钩子负责把翻转后的未决后果推给下一集；二者可以同场但不能是"
            "同一句摘要。发现正文—标注复述、钩子只存在于标注、或标注承担新剧情时必须判失败。"
        ),
    ),
    EpisodeJudgeSpec(
        key="pacing",
        title="冲突与情绪密度 Judge",
        criteria=(
            "逐集只审人工短剧式冲突与情绪密度，不审文笔。\n"
            "1. 【正文】无字数上限，不得因写得更长而判失败。\n"
            "2. 正文须含2–4个微转折 + 恰好1个主反转；禁止只有1次状态变化却写很长。\n"
            "3. 微转折定义：可见地改写人物下一步反应即可，**不必推进主线**。"
            "「先后退再回来」的虚惊/认知回摆（例：以为有钱→以为没钱→其实还有钱；"
            "方便面无毒→咳嗽像中毒→其实噎住）属**受限手法**：本批十集内最多 1 集使用。"
            "在限额内不得因它只是误判回摆、未推进阶段主线而判失败；"
            "但超过 1 集使用，或同一集内出现两次以上回摆，必须判失败——"
            "这类节拍净变化为零，堆多了就是原地踏步。"
            "其余微转折必须留下不可回退的实质改变。\n"
            "4. 一句话应带来一个新动作/新信息/新结果；同事件反复描写、纯描写句超过1句，判失败。\n"
            "5. 有效状态变化只承认：资源增减、认知被推翻（含短暂误判后再纠正）、"
            "控制权/敌友/风险改变（含虚惊后回落）、目标改变、获得可立即执行新方案；"
            "震惊/愤怒/沉思/气氛紧张/更加坚定不算。\n"
            "6. 划分阶段：若本集只有采购/等待/赶路/准备，或把准备—执行—结果拆碎，必须判失败并要求合并；"
            "合并时不得越过本批十集边界去抢下一批剧情。\n"
            "7. 十集批次末集不可越界：末集只能停在本批阶段终点/边界钩子，"
            "不得提前兑现下一批主线、阶段目标或关键事件结果。\n"
            "8. 场景复合功能（密度的真正来源）：密度＝一个场景同时推进多少条线，"
            "不是一集出多少件事。本批至少半数集须有一场同时承载两条以上推进线的复合场次"
            "（事业/资源争夺＋身份怀疑、权力压制＋情感拉扯、公开打脸＋暗线试探等）。"
            "整批若通篇「一场戏只办一件事」，判失败并点名应把哪两条线并进哪一场。\n"
            "9. 空间聚合与公开高压场景：能在同一空间爆破的冲突不得拆成多次转场。"
            "关键对抗优先压缩到颁奖礼、高规格晚宴、董事会、发布会、公审、婚礼、直播现场、"
            "家族聚会等公开高压场景，让打脸与反制自带旁观者、身份落差与不能当场翻脸的规矩。"
            "本批关键对抗若全部发生在无旁观者的私密两人场，须扣分并给出可聚合的公开场景建议。\n"
            "10. 反流水账（硬线）：下列一律判为低密度并要求改写——"
            "查账、审计、对账、翻档案、逐条核对、走访取证连续成段；"
            "「先去甲地→又去乙地→再回丙地」式频繁转场；"
            "没有胜负意义的来回打斗、追车、纠缠；同一件事换个说法再演一遍。"
            "**单线循环判定**：连续三段/三个节拍的推进方式都是「又查到一条线索」即为原地踏步，"
            "必须把其中至少一段改成复合场景——把线索放到有对手在场、有关系压力的公开场合去揭。"
            "**不得把「事件更多」当成密度更高**：把一件事拆成更多流程步骤反而扣分。\n"
            "11. 阶段适配：划分阶段（无【正文】字段的划分表）只审「能否靠合并与调序把可并的线聚进同一场」，"
            "第 8、9 条只扣分并给出合并建议，不得要求新增 outline 没有的事件或场景。\n"
            "feedback / episode_fixes 只谈篇幅与节拍密度、场景复合与空间聚合、批次边界。"
        ),
    ),
    EpisodeJudgeSpec(
        key="character_agency",
        title="人物动机与关系对抗 Judge",
        criteria=(
            "逐集只审人物自主性、能力对等与关系博弈，不审文笔、格式与节拍数量。\n"
            "1. 主角主动欲望：主角必须有明确且能转化为动作的欲望，并落成具体的试探、交易、结盟、"
            "反制、设局或索取。逐集指出主角这一集主动做了什么、为此付出或冒了什么险。"
            "若主角整批只是被事件推着走、只对别人的动作做反应，判失败。"
            "「想查清真相」「想保护她」这类口号不算欲望，必须指得出对应的具体动作。\n"
            "2. 强强对抗（反降智）：主要对手必须智商在线——能识破试探、能反将一军、"
            "能开出对方难以拒绝的条件。主角要赢在信息、时机、人脉或规则运用上；"
            "凡靠对手突然变蠢、忘记自己已知的情报、放弃明显优势才让主角过关的，"
            "判失败并写出对手此刻的合理应对。\n"
            "3. 反工具人：男主不得写成万能解题保镖——凡事由他出面摆平、动手救场、"
            "掏钱兜底，女主只负责被救；女主不得降智为等待救援的受害者——遇险只会尖叫、被动、等人来。"
            "危机场里女主必须做出自己的判断、交易或反击，哪怕失败也要留下代价与后手。"
            "逐条列出违规集号与该集应改成的女主主动动作。"
            "有持续目标的配角只送资源、只解释设定、只替主角跑腿同样判失败；"
            "仅出场一次、只提供专业结论的功能证人不适用本条。\n"
            "4. 亲密即权力谈判：若本批含男女主亲密戏（触碰、拥抱、亲吻、独处），"
            "须检查它是否承担争夺主动权的功能——靠近逼供、亲密封口、当众揽腰宣示所有权、"
            "用一个吻打断对方的追问等；并检查感情推进是否与身份猜疑同步（越亲近越危险，越试探越动心）。"
            "与主线脱钩的纯糖水片段判低分并指出应改挂哪条博弈线。\n"
            "5. 每集同框：**每一集都必须有男女主同框互动**，"
            "且该集结束时两人对彼此的判断或筹码有变化——试探、越界、吃醋、算账、假扮配合、"
            "护短、宣示所有权、信任裂口、结盟条件、当众站队。"
            "男主只是护送、挡险、开车、执行命令，没有关系筹码变化，不算同框互动。"
            "本批十集最多允许 1 集例外（留给反派或配角视角）；超出即判失败，"
            "并逐一列出缺同框的集号与该集主线现场可以插入的两人博弈动作。"
            "互动必须挂在该集主线事件的同一场景里，**不得**建议另加独立的约会、闲聊或糖水片段；"
            "强度须对齐当前感情阶段，排斥/注意期只能写误判、假扮、命令式触碰、惩罚性亲密并用"
            "交易或警告收住，不得因为要求每集都有互动就提前写成恋人式宠溺。\n"
            "6. 阶段适配：划分阶段（无【正文】字段的划分表）以叙事正文为证据；"
            "修订建议只能在集中段补已出场人物之间的主动试探与博弈互动，"
            "不得改变 outline 既定走向与事件结果。\n"
            "feedback / episode_fixes 只谈人物动机与关系博弈，不要按正文/反转/钩子三项重写。"
        ),
    ),
)

class EpisodeDimensionJudgeAgent:
    """A narrowly scoped LLM judge; it never performs keyword-based quality checks."""

    def __init__(
        self,
        spec: EpisodeJudgeSpec,
        model: str = "gemini-3.1-pro-preview",
        llm_call: LLMCall = code_lab,
    ):
        self.spec = spec
        self.model = model
        self.llm_call = llm_call

    def evaluate(
        self,
        step: PlanStep,
        output: str,
        *,
        skill_content: str = "",
    ) -> dict[str, Any]:
        if _is_episode_division_step(step):
            stage_note = (
                "这是逐集划分表，不是最终 episodes。"
                "每集应为 `## En` + 连续叙事 + 【信息差】（含信息差互动与钩子信息差）；"
                "criteria 中凡提及【反转】/【钩子】字段处，一律改为审查该集叙事正文本身；"
                "不得因缺少【反转】/【钩子】标签、ID、类型名判失败，但缺少【信息差】或两项写不全须扣分并要求补全。"
                "骨架可以是原文半句或整句，也允许组合片段、调换句子或分句顺序；"
                "对话中途、话说到一半、问句未答完、半句未完成均可作为合法切断点，"
                "不得因「话没说完/句没写完」而判失败或要求推迟切断；"
                "集中段允许插入已出场人物互动，但剧情走向不得变化。"
                "重点检查：叙事内是否形成先抑后扬（A→B）的可切落点；"
                "【信息差】是否写清集中误判→揭示，以及钩子所依赖的知情差类型；"
                "集尾默认须逐字等于 outline 原文且停在已启动、下一集必须先接的具体后果上"
                "（可为半句或对话中途）；"
                "若为「吓一吓玩笑钩子」（配角/反派善意玩笑或虚张声势吓内心有鬼的主角），"
                "「有鬼」须为观众已知内容，不得用观众尚不知的新秘密；"
                "允许集尾为新写玩笑切断，但须能在下一集开头揭穿玩笑、主角放松后再回主线；"
                "各集事件、互动焦点与局面变化须明显互异——同构复述或高度雷同一律打低分。"
                "密度要求：每集应能看出≥4个原子节拍与≥2次有效状态变化；"
                "微转折允许「先后退再回来」的认知虚惊/误判回摆，但属受限手法，本批十集内最多 1 集使用："
                "限额内不得因未推进主线而打低分，超额必须打低分并要求改成有实质改变的节拍；"
                "准备/等待/采购独占一集必须打低分并要求向后合并；"
                "向后合并与本批末集均不得越界抢写下一批主线。"
                "你的任务是给划分结果打分，并给出可执行的划分建议（谈反转落点、钩子切断与信息差设计）；"
                "可建议在集中段补已出场人物互动或信息差互动以拉开区分度，但禁止改变走向；"
                "可建议把切断点前移到对话中途或半句处；"
                "未使用吓一吓例外时禁止用新写句子替换集尾 outline 原文。"
            )
            reading_method = (
                "必须逐集通读该集叙事正文与【信息差】字段"
            )
        else:
            stage_note = (
                "这是最终 episodes 产出。必须以【正文】实际演出的事件为准，不能把标注中的声明"
                "当成已经发生。"
            )
            reading_method = (
                "必须逐集阅读【正文】后再看标注，不能因为存在类型名、ID、“S级”或"
                "“下一集必须承接”字样就判合格。"
            )
        if self.spec.key == "reversal":
            if _is_episode_division_step(step):
                audit_instruction = (
                    "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
                    "setup_A（叙事中的旧判断依据）、fact_B（可验证翻转事实）、"
                    "consequence_C（即时局面改变）、deletion_test（删掉后能否按原计划继续）、"
                    "verdict（pass/fail）。证据一律定位到叙事正文，不要要求【反转】字段。"
                )
            else:
                audit_instruction = (
                    "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
                    "setup_A（正文中的旧判断依据）、fact_B（可验证翻转事实）、"
                    "consequence_C（即时局面改变）、deletion_test（删掉后能否按原计划继续）、"
                    "verdict（pass/fail）。"
                )
            audit_example = (
                '"episode_audits": {"1": {"skill_type": "真相与阴谋揭露", '
                '"setup_A": "正文事实定位", "fact_B": "正文事实定位", '
                '"consequence_C": "正文事实定位", "deletion_test": "不能继续原计划", '
                '"verdict": "pass"}},'
            )
        elif self.spec.key == "hook":
            if _is_episode_division_step(step):
                audit_instruction = (
                    "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
                    "trigger（叙事末尾已发生的动作/台词/可见结果）、unresolved（对象与具体卡点）、"
                    "compulsory_action（下一集首个强制动作）、cutoff（本集切断位置）、"
                    "verdict（pass/fail）。证据一律定位到叙事正文，不要要求【钩子】字段。"
                )
            else:
                audit_instruction = (
                    "episode_audits 必须逐集填写：skill_type（最贴合的 Skill 类型）、"
                    "trigger（正文已发生的动作/台词/可见结果）、unresolved（对象与具体卡点）、"
                    "compulsory_action（下一集首个强制动作）、cutoff（正文切断位置）、"
                    "verdict（pass/fail）。"
                )
            audit_example = (
                '"episode_audits": {"1": {"skill_type": "危机与对抗", '
                '"trigger": "正文事实定位", "unresolved": "对象与卡点", '
                '"compulsory_action": "下一集首动作", "cutoff": "末尾动作/台词", '
                '"verdict": "pass"}},'
            )
        elif self.spec.key == "pacing":
            if _is_episode_division_step(step):
                audit_instruction = (
                    "episode_audits 必须逐集填写：atomic_beats（原子节拍数估计）、"
                    "state_changes（有效状态变化及类型）、prep_only（是否准备独占集 true/false）、"
                    "merged_enough（素材是否够密 true/false）、verdict（pass/fail）。"
                )
                audit_example = (
                    '"episode_audits": {"1": {"atomic_beats": 5, '
                    '"state_changes": "资源+认知", "prep_only": false, '
                    '"merged_enough": true, "verdict": "pass"}},'
                )
            else:
                audit_instruction = (
                    "episode_audits 必须逐集填写：body_chars（正文汉字约数）、"
                    "sentences（句数）、micro_turns（微转折数）、"
                    "main_reversal（是否仅1个主反转）、state_changes（有效状态变化）、"
                    "verdict（pass/fail）。"
                )
                audit_example = (
                    '"episode_audits": {"1": {"body_chars": 185, "sentences": 5, '
                    '"micro_turns": 3, "main_reversal": true, '
                    '"state_changes": "资源+目标", "verdict": "pass"}},'
                )
        else:
            audit_instruction = (
                "episode_audits 必须逐集填写本维度的正文证据、标注证据和 pass/fail，"
                "不能只给批次级印象。"
            )
            audit_example = (
                '"episode_audits": {"1": {"body_evidence": "正文定位", '
                '"label_evidence": "标注定位", "verdict": "pass"}},'
            )
        skill_block = ""
        if skill_content.strip():
            skill_block = f"""
## 对应写作 Skill（本 Judge 的权威判据）
{skill_content}
"""
        if _is_episode_division_step(step):
            revision_rules = (
                "本阶段是划分表打分与划分建议：给出 0-100 分，只谈本维度的「反转」或「钩子」切分问题（落点、切断、承接、区分度），"
                "修订建议须保持大纲剧情走向不变；可建议在集中段补已出场人物互动以拉开区分度；"
                "禁止建议改变事件结果/阶段目标，禁止引入大纲没有的新关键道具或新人物；"
                "集尾默认锁回 outline 原文；"
                "允许建议「吓一吓玩笑钩子」（配角/反派善意玩笑或虚张声势吓内心有鬼的主角，"
                "且「有鬼」须为观众已知；切在紧张反应上，下集开头揭穿后放松再回主线），"
                "但属受限手法，十集内最多 1 次，且玩笑不得成真；"
                "优先建议：调整切分边界（含前移到对话中途/半句处）、调换句子/分句顺序、"
                "在中间加人设互动拉开各集区分度、"
                "把翻转落点切干净并把集尾停在 outline 原文钩子句（可半句）或合法吓一吓切断点上。"
                "各集内容雷同或同构复述必须显著扣分。"
            )
        else:
            revision_rules = (
                "任何一集不成立，都在 episode_fixes 中写出该集为何不成立，以及如何在现有人物与事件边界内重构。"
                "不得建议凭空增加大人物、超能力、事故或新设定；优先调整可信预期、动作顺序、证据出现、可见结果和即时后果。"
            )
        prompt = render_prompt(
    "judges/episode_dimension_judge.md",
    SELF_SPEC_TITLE=self.spec.title,
    STEP_NAME=step.name,
    STAGE_NOTE=stage_note,
    SELF_SPEC_CRITERIA=self.spec.criteria,
    READING_METHOD=reading_method,
    AUDIT_INSTRUCTION=audit_instruction,
    REVISION_RULES=revision_rules,
    SKILL_BLOCK=skill_block,
    OUTPUT=output,
    AUDIT_EXAMPLE=audit_example,
)
        logger.debug(
            "%s 调用模型 %s，提示词字符数=%s",
            self.spec.title,
            self.model,
            len(prompt),
        )
        _, ret = self.llm_call(prompt, model=self.model)
        data = extract_json_from_advice_file(ret)
        if not isinstance(data, dict) or "done" not in data:
            return {
                "done": False,
                "score": 0,
                "feedback": f"{self.spec.title} 返回格式异常，无法确认本维度合格。",
                "episode_audits": {},
                "episode_fixes": {},
            }

        raw_fixes = data.get("episode_fixes")
        fixes = {
            str(key): str(value).strip()
            for key, value in raw_fixes.items()
            if str(key).isdigit() and str(value).strip()
        } if isinstance(raw_fixes, dict) else {}
        try:
            score = max(0, min(100, int(data.get("score", 0))))
        except (TypeError, ValueError):
            score = 0
        done = bool(data.get("done"))
        if fixes:
            done = False
            score = min(score, JUDGE_PASS_SCORE_THRESHOLD)
        return {
            "done": done,
            "score": score,
            "feedback": str(data.get("feedback", "")).strip(),
            "episode_audits": (
                data.get("episode_audits")
                if isinstance(data.get("episode_audits"), dict)
                else {}
            ),
            "episode_fixes": fixes,
        }

def _merge_episode_judge_verdicts(
    base_verdict: dict[str, Any],
    dimension_verdicts: list[tuple[EpisodeJudgeSpec, dict[str, Any]]],
) -> dict[str, Any]:
    """Require independent semantic agreement and merge fixes by episode."""

    merged = dict(base_verdict)
    base_fixes = _judge_episode_fixes(base_verdict)
    combined_fixes: dict[int, list[str]] = {
        ep: [text] for ep, text in base_fixes.items()
    }
    scores: list[int] = []
    try:
        scores.append(int(base_verdict.get("score", 0)))
    except (TypeError, ValueError):
        scores.append(0)
    all_done = bool(base_verdict.get("done"))
    failed_feedback: list[str] = []
    breakdown: dict[str, dict[str, Any]] = {}

    for spec, verdict in dimension_verdicts:
        try:
            score = int(verdict.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        scores.append(score)
        fixes = _judge_episode_fixes(verdict)
        dimension_done = (
            bool(verdict.get("done"))
            and score > JUDGE_PASS_SCORE_THRESHOLD
            and not fixes
        )
        all_done = all_done and dimension_done
        breakdown[spec.key] = {
            "title": spec.title,
            "done": dimension_done,
            "score": score,
            "feedback": str(verdict.get("feedback", "")).strip(),
        }
        for ep, text_value in fixes.items():
            combined_fixes.setdefault(ep, []).append(f"【{spec.title}】{text_value}")
        if not dimension_done:
            detail = str(verdict.get("feedback", "")).strip() or "本维度未通过"
            failed_feedback.append(f"【{spec.title}】{detail}")

    merged["done"] = all_done
    merged["score"] = min(scores) if scores else 0
    merged["episode_fixes"] = {
        str(ep): " ".join(parts)
        for ep, parts in sorted(combined_fixes.items())
    }
    base_feedback = str(base_verdict.get("feedback", "")).strip()
    feedback_parts = []
    if not bool(base_verdict.get("done")) and base_feedback:
        feedback_parts.append(f"【总体/忠实度 Judge】{base_feedback}")
    feedback_parts.extend(failed_feedback)
    if feedback_parts:
        merged["feedback"] = "\n\n".join(feedback_parts)
    elif base_feedback:
        merged["feedback"] = base_feedback
    merged["judge_breakdown"] = breakdown
    return merged

# ---------------------------------------------------------------------------
# 子任务拆分辅助
# ---------------------------------------------------------------------------

def _step_text(step: PlanStep) -> str:
    return f"{step.name} {step.description} {step.success_criteria}"

def _is_world_enrichment_step(step: PlanStep) -> bool:
    return step.step_type == "world_enrichment" or step.name == "世界观设定扩展"

def _is_story_enrichment_step(step: PlanStep) -> bool:
    return step.step_type == "story_enrichment" or step.name == "故事大纲扩展"

def _is_character_enrichment_step(step: PlanStep) -> bool:
    return step.step_type == "character_enrichment" or step.name == "人物设定扩展"

def _is_story_planning_step(step: PlanStep) -> bool:
    return step.step_type == "story_planning" or "Story Planner" in step.name

def _is_outline_batch_step(step: PlanStep) -> bool:
    return step.step_type == "outline_batch" or (
        "批次" in step.name and "大纲" in step.name and "逐集" not in step.name
    )

def _step_requires_write_file(step: PlanStep) -> bool:
    """需要落盘产物的步骤：子 Agent 未调用 write_file 时由主 Agent 强制回写。"""
    return any(
        [
            _is_world_enrichment_step(step),
            _is_story_enrichment_step(step),
            _is_character_enrichment_step(step),
            _is_story_planning_step(step),
            _is_outline_batch_step(step),
            _is_continuity_memory_step(step),
            _is_episode_division_step(step),
            _is_episode_step(step),
        ]
    )

def _is_continuity_memory_step(step: PlanStep) -> bool:
    return step.step_type == "continuity_memory" or "连续性记忆" in step.name

def _worker_uses_disk_artifacts_only(step: PlanStep) -> bool:
    """上游产物已通过磁盘预加载注入时，worker prompt 不再塞 plan.result 全文。

    避免手改 agent_workspace/*.md 后，仍被 plan JSON 里过期的步骤 result 覆盖意图。
    """
    return (
        _is_world_enrichment_step(step)
        or _is_character_enrichment_step(step)
        or _is_story_enrichment_step(step)
        or _is_story_planning_step(step)
        or _is_outline_batch_step(step)
        or _is_continuity_memory_step(step)
        or _is_episode_division_step(step)
        or _is_episode_step(step)
    )

def _judge_needs_prior_results(step: PlanStep) -> bool:
    """批次大纲/逐集划分/逐集撰写等步骤验收不依赖前置步骤产出全文。"""
    return not (
        _is_world_enrichment_step(step)
        or _is_story_enrichment_step(step)
        or _is_character_enrichment_step(step)
        or _is_story_planning_step(step)
        or _is_outline_batch_step(step)
        or _is_continuity_memory_step(step)
        or _is_episode_division_step(step)
        or _is_episode_step(step)
    )

MASK_PREENTRY_JUDGE_RULE = load_prompt("judges/mask_preentry_rule.md")

def _fidelity_rules_for_judge(
    step: PlanStep,
    story_types: list[str] | None = None,
    has_apprenticeship: bool = False,
    episode_count: int = DEFAULT_EPISODE_COUNT,
) -> str:
    """按步骤类型返回精简的忠实度验收规则，避免无关规则撑大 prompt。"""
    mask_rule = (
        MASK_PREENTRY_JUDGE_RULE if "马甲" in (story_types or []) else ""
    )
    if _is_world_enrichment_step(step):
        rules = (
            "1. 每个世界须有社会结构、组织派系、能力/资源规则、限制、价值差与公共危机。\n"
            "2. 每条关键规则须说明会迫使哪个角色作出什么选择，不能只是百科设定。\n"
            "3. 异界角色须能落到具体阶层、职业和组织关系；组织须有利益、内部矛盾与外部压力。\n"
            "4. 必须区分源事实、合理推导与创作提案，不得把新增世界名、身世或规则冒充原文。"
            "\n5. 现代普通人物不要求超能力、组织或派系；应以家庭、职业、经济、人脉和社会处境构成压力，"
            "禁止为了填字段强行新增秘密组织或超自然能力。"
            "\n6. 物资须为日常民生品（盐糖、食品、药品、衣被、玻璃/陶瓷容器等），"
            "不得出现工业设备、精密仪器、实验室器材或专业消防/测量工具；"
            "异界稀缺应来自该世界缺基础材料/工艺（如无玻璃、无精制盐），而非现代工业黑科技。"
            "\n6b. 可拍细节禁止一眼定性（硬线）：限制规则与「待确认创作提案」不得写成魔术演示配方"
            "（药液遇水瞬间变诡异颜色、植物瞬间枯萎、试药人通红双眼/青筋暴起、记录单红笔写结论词、"
            "瓶身/门牌直接标出毒药或阴谋名）。细节须暧昧可误读，需人物对照后才能坐实；"
            "「禁精密仪器」不等于改用符号化毒性特效堆证据。"
        )
        if has_apprenticeship:
            rules += (
                "\n7. 源世界观含拜师时，须写出拜师/入场准入规则；"
                "无源依据时不得新增与题材无关的拜师学艺设定。"
            )
        else:
            rules += (
                "\n7. 源世界观未出现「拜师」时，禁止新增拜师学艺、收徒工序推进或工坊准入主线。"
            )
        return rules
    if _is_story_enrichment_step(step):
        _, min_events, max_events = _story_expansion_event_budget(episode_count)
        rules = (
            "1. 须先保留源大纲事实，再明确区分合理推导和创作提案，不得把扩写冒充原文。\n"
            "2. 事件池必须包含不同推进机制；不得主要由换货、鉴定、到账、采购的金额递增循环构成。\n"
            f"3. 「可扩写事件」须至少 {min_events} 条（目标 {min_events}–{max_events}）；"
            f"达到 {min_events} 条即为合格，不得再按集数或十集弧数另行折算更高的数量要求。"
            "事件池按叙事阶段组织，一个阶段不对应一个十集弧，不得要求「每弧至少几个种子」。\n"
            "4. 每个事件种子须有发起角色、个人目标、主动选择、阻碍、变化和后果。\n"
            "5. 不得凭空增加抢占主线的新常驻角色、世界、能力或万能道具。\n"
            "6. 若主角为 CEO/老板/富商等有权势或有钱、可调度下属者：查资料、盯对手、摸底、"
            "搜集证据/黑料、对接公关等对外/对内办事，"
            "必须写成下令助理/手下/团队去办并回报，"
            "不得让主角亲自跑腿搜集；马甲期间手下行动须在暗中/场外，不得拆穿身份。马甲暴露后可以公开也可以私下让助理行动。\n"
        )
        if has_apprenticeship:
            rules += (
                "7. 无源依据时，禁止用淋雨、装晕、绝食、自伤等苦情行为换取拜师/入场资格；"
                "资格可以来自与目标相关的试工、杂活、守规矩或材料判断。"
                "师傅当场刁难的任务、作坊实际问题，也须写成下令助理办理。\n"
            )
        else:
            rules += (
                "7. 源世界观未出现「拜师」时，禁止扩写拜师/入场/工序学艺事件种子。\n"
            )
        return rules + mask_rule
    if _is_character_enrichment_step(step):
        gate_note = (
            "门槛决策（收徒/拒收/允许下一道）即可。"
            if has_apprenticeship
            else "门槛决策（同意/拒绝合作或关键请求）即可。"
        )
        return (
            "1. 人物卡优先：主要角色与关键配角每人必须有独立「角色设定」字段，"
            "写清出生与成长背景、阶层位置、职业来源、谁需要/排斥他、公共危机如何压到个人；"
            "仅有身份标签、目标表或反派功能表而无线索可拍的人生背景，`fidelity_ok` 必须为 false。"
            "不得因出场错峰表或感情阶段表写得完整而放过人物卡缺失。\n"
            "2. 每个主要角色与关键配角还须有目标、需要、能力、限制、底线、声音、知识边界、"
            "可主动发起的行动、出场集数与「不可以写成的样子」。"
            "关键配角须有不依附主角命令的个人线与行为边界；不必每人一条完整个人故事弧，"
            f"{gate_note}\n"
            "3. 长线核心对手若贯穿多弧，须在关键配角人物卡中另有完整人物卡（含角色设定），"
            "不得只写反派卡。\n"
            "4. 重要配角尽量按十集弧错峰出场（每弧优先新推一名）；多名反派尽量每十集弧只新推/升级一名主对手；"
            "开局刚需角色可同弧并存但须标注。"
            "本步不因「某配角出场偏早/偏晚」或「某弧感情事件偏密」单独判失败，"
            "那些节奏问题留给 Story Plan 处理。\n"
            "5. 关系变化必须落到行为选择，不得只用无感、在意、动心等阶段标签代替。\n"
            "6. 不得新增源设定没有依据的常驻主角或改变既有身份关系。"
            + (
                ""
                if has_apprenticeship
                else "\n7. 源世界观未出现「拜师」时，禁止给角色强加拜师/收徒关系线。"
            )
        ) + mask_rule
    if _is_story_planning_step(step):
        rules = (
            "\n1. 若为符合禁精密仪器而将源中精密测量工具改为日常可见工具（如游标卡尺→普通直尺）\n"
            "2. 每个十集弧须写明主线、连续因果、阶段终点、边界事件和下一集内容；"
            "每弧有且仅有一条唯一主线，全弧因果链须服务同一核心任务/危机，禁止同弧内另开第二条抢戏独立主线。Story Plan 必须以十集弧标题完整覆盖 E1 到本剧总集数；缺任一十集弧（例如只写了 E1-E10）必须判失败，禁止以残缺计划进入 Outline。\n"
            "3. 同弧内核心事件须串行推进：上一节点冲突已有明确结果、状态落定后，下一节点才能启动；"
            "禁止 A 事未了结就并行推进 B 事、双危机同时高潮、或中途切换主线目标而前事悬空。\n"
            "4. 若源文件指定分阶段集数边界，须逐段建立单一主线；后续阶段只能伏笔，不得提前形成独立场次或与当前线交叉推进。\n"
            "5. 世界观人物、关系、核心机制须保持一致；Story Plan 应把世界观中的模糊表述（金额、流程、阶段节点等）合理细化，"
            "不得因源文件未写具体数字就在忠实边界中禁止后续写金额。\n"
            "6. 若加载暴富等类型 skill，财富节点应规划具体金额或奖励且逐级递增；"
            "每个财富节点须写明付款方是谁、钱从其哪份家底出，金额与该角色的身份处境相称；"
            "把巨款安排给正在破产、欠债、抵债或跑路的角色当场支付，必须判失败。"
            "钱也可以来自受过主角恩惠的人上门报答（看似找茬实则道谢送钱），此类安排不得判失败。"
            "\n7. 继承 character_bible 的角色目标与出场集数；重要配角/多名反派按十集弧错峰，"
            "配角以门槛决策服务主线，不必每十集都给配角另开完整个人支线。"
            "同一十集弧不得扎堆新推多名重要配角或多名反派抢戏。"
            "\n8. 源世界观中触发主角入局、目标变化或阶段危机的关键事件及其原因、参与者、结果，"
            "须进入对应故事弧的因果链；只写“某事之后/失败后”而省略明确场次，必须判为信息遗漏。"
            "\n8b. Story Plan 对 story_expansion 的改编自由度：story_expansion 提供的是事件池和大致走向，"
            "Story Plan 在保留每个事件的核心起因、关键参与者和最终结果（谁赢谁输、谁倒台、谁和解）的前提下，"
            "可以自由调整具体执行细节（地点、手段、中间步骤、对质方式、信息获取路径等）。"
            "不得仅因改动了 story_expansion 中的具体地点或具体手段就判忠实度失败；"
            "只有改动导致事件核心结果、关键参与者或因果逻辑发生实质性变化时，才判忠实度失败。"
            "\n9. 连续场次不得重复同一套路而不改变局面；合作等许可必须由"
            "决定者明确说出口，不能用冷哼、沉默或事后默许代替答复。"
            "\n9b. 暗中行动暴露链（硬性）：凡节点写主角暗中调查/潜入/匿名行动/马甲活动，且后续节点写对手或第三方「察觉/发现/锁定」，必须在前序节点或同一节点内，先规划可拍见的暴露路径。"
            "暴露路径优先用人际动机完成：恩怨诬告、内奸/线人告密、利益冲突者主动构陷、被盯梢者反咬一口。"
            "禁止用「不慎遗落刻名袖扣/证件/带名字文件/定制饰品」等巧合掉证，把调查行为硬接到具名身份；出现此类写法必须判失败并要求改写。"
            "\n9c. 节点写法：每个宏观节点须为 1–3 句因果短句（动作→回应→局面变化）；"
            "武力挡险后包扎/送热食、对视质问身份再用职业圆场、同一类会议同一类文件打脸，复用必须判失败。"
            "\n10. 禁止出现力学、几何、受力夹角、科学方法、SOP、精密仪器等原理讲解；"
            "也禁止「凭借xxx眼光/商业观察力，建立xxx方案/标准化流程」等管理学包装；"
            "纠错须日常化、通俗化，只写可拍的日常动作与可见道具。"
            "\n11. 若主角为 CEO/老板/富商等有权势或有钱者：搜集物资或情报，"
            "须规划为由助理/手下执行并回报，"
            "不得规划成主角亲自跑腿；马甲期间手下行动须暗中/场外。马甲暴露后可以公开也可以私下让助理行动。"
            "不得判为忠实度失败。"
            "\n12. 文档自洽（硬性）：边界表「禁止提前描写」与同弧正文、主推角色、首次登场名单不得互相打架；"
            "禁止列点名的人物不得在同弧正式登场或执行核心事件；若正文需要其登场，必须同步改掉边界表禁令或整段移戏到允许弧。"
            "边界表主线/阶段终点与同弧阶段终点、边界事件、因果链结果必须一致。出现表文矛盾时 fidelity_ok=false。"
            "\n12b. 底牌分层台账自洽（硬性）：边界表后须有 `### 底牌分层台账`，每个十集弧各一行"
            "「揭开＝本弧唯一新揭的一层｜保留＝本弧结束仍不能回答的模糊点」。"
            "台账缺失、缺弧，或同弧正文实际揭露量超出该行「揭开」列、把「保留」列的模糊点当场回答掉，"
            "均记为表文矛盾，fidelity_ok=false；修订时改台账的分配方案或把多揭的那一层挪到它被分配到的弧。"
        )
        if has_apprenticeship:
            rules += (
                "\n13. 学艺阶段每个十集故事弧必须安排两道相邻工序（每道约3—5集）；"
                "四道核心工艺默认落在前20集（E1–E10 两道、E11–E20 两道）。"
                "拜师准入原则禁止卖惨与默默劳动；入场/收徒许可须明确说出口。"
                "师傅刁难任务、作坊实际问题须由助理/手下执行。"
            )
        else:
            rules += (
                "\n14. 源世界观未出现「拜师」时，禁止把主线规划成拜师学艺或工序推进弧。"
            )
        return rules + mask_rule
    if _is_continuity_memory_step(step):
        return (
            "1. 只从当前批次大纲和唯一一份最新记忆抽取已发生事实，不扩写、改写或提前登记后续剧情。\n"
            "2. 产物必须是截至当前批结束的完整累计最新版：旧版仍有效事实不得丢失；"
            "本批已解决事项须从未决移入已完成，已获知事实须从不知情清单删除，重复记录须合并。\n"
            "3. 必须逐人记录行动和状态变化，并列出已完成事件、未决事项与下批承接。\n"
            "4. 必须含「各角色不知情信息」专节，并在人物小节写清该角色尚不知道的关键事实；"
            "只记会影响行动的信息差，不得把未发生的未来剧情写成不知情；"
            "若角色本批已当面获知某事，不得再列为其不知情。"
        )
    if _is_outline_batch_step(step):
        rules = (
            "1. story_plan 是本批走向参考：大纲须在其因果链、阶段终点与禁止提前描写之上丰富细化；"
            "须逐项比对 plan 分配给本批的关键事件、动机、人物选择与结果，漏掉任一关键项即判失败。"
            "不得另起炉灶改走向，不得交叉穿插，也不得提前写掉后续故事线的剧情。\n"
            "2. 主要角色人设、关系、冲突须与已加载的上游设定和全剧计划一致；若已写入的文件与回复内容不一致，以文件内容为准。\n"
            f"3. 正文至少 {OUTLINE_WORDS_MIN} 字：中文字符不足 {OUTLINE_WORDS_MIN} 必须判失败，并要求补写有效事件而非注水。"
            "无字数上限，不得因写得更长而判失败。"
            "优先检查事件密度与叙事逻辑：出现「思考计划/关系升温/做准备/更加信任/气氛紧张」等无具体行动结果的空句必须判失败；"
            "靠环境描写、细节描写、比喻、气味光影、心理独白注水而无推进，也必须判失败。\n"
            f"3a. 素材供给量（硬指标）：正文自然段少于 {OUTLINE_PARA_MIN} 段，"
            f"或独立事件节拍少于 {OUTLINE_BEATS_MIN} 个，必须判失败。"
            "须逐段核对「一段一件事」：若某段通篇只在铺陈同一个事件的过程（连续分解动作、动作前后的心理铺垫与决心、"
            "背景来历往事交代、他人表情与气氛渲染、同一件事换个说法再讲一遍），而没有推进出新的事件，"
            "该段必须点名判失败，并要求改写成新的事件，而不是仅仅删字。单段明显超过 200 字却只承载一个事件，同样判失败。"
            "反过来，把一步到位的桥段拆成多个各自带结果的来回（试探被拒→换条件→亮筹码→当场敲定），"
            "或先推进一步再发现是误会退回纠正，都算多个有效节拍，不得判失败。"
            "为凑量提前写掉本批之后才该发生的主线、阶段目标或关键人物首登，必须判失败。\n"
            "4. 出现“没有/并未/不去做A，而是/改做B”这类对照式叙述（先写不做的行动再写实际行动），也必须判失败，应直接写实际发生的行动B。"
            "反馈须点名违规句子或段落。\n"
            "5. 不要因是否出现 `## E数字`、分隔线或分集小标题等版式结构判失败；结构格式不是验收标准。\n"
            "6. 必须以 story_plan 和最新一版连续性记忆为准：人物已经完成的行动、选择、学习、调查或关系变化，"
            "不得在本批再次写成首次发生；如需出现，只能承接结果、面对后果、应用能力、回收信息或在新目标下升级。\n"
            "7. 关键推进须有人物互动（问答/拒绝/对峙/示范）；禁止以默默劳动蒙太奇作为段落主体。\n"
            "8. 必须检查时间顺序、因果、知情边界、行动权限与人物回应。相邻场次重复同一功能且没有"
            "新增信息或状态变化，必须判失败；请求合作后没有明确口头答复，角色却直接行动，"
            "再以冷哼、沉默或“默许”补许可，也必须判失败。\n"
            "9. 知情边界必须可追溯：角色不得无来源地知道私密纹设计/身份秘密；"
            "反派/对手知道主角秘密、锁定主角调查身份、具名围堵/警告主角，或女主叫出反派名字、当众揭穿马甲等，正文须写出可见获取路径。须承接 story_plan 已规划的暴露路径，若 plan 未写路径则判失败并要求回改 plan。"
            "暴露路径优先恩怨诬告、内奸告密、利益构陷等人际动机；"
            "禁止用「不慎遗落刻名袖扣/证件/带名字文件」等巧合掉证完成身份锁定，出现则必须判失败。\n"
            "10. 若主角为 CEO/老板/富商等有权势或有钱、可调度助理下属者：查资料、盯对手等搜集情报或物资，"
            "必须写成下令助理/手下/团队去办并回报结果；"
            "主角亲自上网搜、亲自查档、亲自盯梢跑腿搜集信息，必须判失败。"
            "马甲期间助理行动须暗中/场外，不得当面拆穿伪装。马甲暴露后可以公开也可以私下让助理行动。\n"
            "11. 禁止「凭借xxx眼光/商业观察力，建立xxx方案/标准化流程」等管理学、科学方法、SOP式表述；"
            "须改为可拍的日常动作与口头指令，出现此类方案话术必须判失败。\n"
            "12. 若为符合禁精密仪器而将源中精密测量工具改为日常可见工具（如游标卡尺→普通直尺），"
            "只要仍表达「用量化硬套天然材料→失败→改用手感/日常办法」的因果，不得判为忠实度失败；"
            "也不得要求改回精密仪器名称。\n"
            "13. 若本批有较大量采购、备货、跨界换货或囤货变现：必须先写出对方/市场的具体需求，再写主角购买/调货；无需求先囤货、或一次采购多种互不相关物资，必须判失败。需求须含数量口径（要多少、给多少人用、顶多久），"
            "采购数量须与该口径和主角手上资金相称；对方没说数量却写出吨级、万件级囤货量，必须判失败。\n"
            "14. 进账出处与支付能力：每笔大额进账都须能追到付款方的具体家底，金额与其身份处境相称。正在破产、欠债、抵债、跑路或准备跳楼的角色当场转出巨款，必须判失败，"
            "并要求改为小额定金、以货抵款、抵押物件或引荐真正掏得出钱的人。"
            "大额进账不来自当场买卖也可以成立（例如有人上门像来找茬，实则是来道谢报恩送钱送货），"
            "只要正文写明其身份、受过的恩惠与钱的出处，不得因此判失败。\n"
            "15. 知情边界与库存连续：角色不得未被告知就知道对方需求；买家不可以未被告知就知道物品在仓库或者物品的功效。"
            "违反则 fidelity_ok=false。\n"
            "16. 必须遵守已加载 continuity 中的「各角色不知情信息」/「尚不知道」清单："
            "角色不得使用其尚不知道的事实，除非正文先写出获知路径；违反则 fidelity_ok=false。"
        )
        if has_apprenticeship:
            rules += (
                "\n17. 无源依据时，淋雨站一夜、装晕、饿晕、自伤换取拜师/准入必须判失败；"
                "请求入场/试工后须有明确口头答复；师傅刁难任务、作坊问题须由助理办理。"
                "女主本批已有行动时，不得再给师傅另开进城卖伞等完整个人支线。"
            )
        else:
            rules += (
                "\n16. 源世界观未出现「拜师」时，本批不得新写拜师学艺或工序教学主线。"
            )
        if mask_rule:
            rules += (
                "\n17. 若本批边界事件含身份怀疑/当面质问：只能写到怀疑与追问，不得正式揭露身份；"
                "质问必须由可拍见的物证触发（工程源文件、带水印成片、内部文件权限、网络资料等）。"
                "\n18. 下一批若需圆谎，必须从质问同一场景直接承接，并用有既有事实支撑的具体谎言暂时骗过怀疑者。"
            )
            rules += mask_rule
        ep_range = _parse_episode_range_from_text(_step_text(step))
        if ep_range and ep_range[0] == 1:
            rules += (
                "\n开局人物露面（仅E1-E10）：正文第一段写清主角的身份、日常状态和当前处境，"
                "让观众快速认识主角是谁、在做什么。"
                "其他重要角色须通过各自独立的场景自然登场并展示核心人设特质。"
            )
        elif ep_range:
            rules += (
                "\n后续批次第一段禁止点名点将式让全员重要人物重新露面；"
                "只应承接上批结尾钩子、写当场在场并立刻行动的人。"
                "第一段把已出场全员（主角、配角、上弧对手、本弧新对手）逐一点名亮相，必须判失败。"
            )
        return rules
    if _is_episode_division_step(step):
        return (
            "1. 划分表须与批次大纲的核心事件链与剧情走向一致，不得改写事件结果或阶段目标；"
            "每集骨架须来自大纲已有素材，不是另写摘要；允许截取半句或整句、组合原文片段，"
            "并为反转/钩子节拍调换句子或分句顺序；对话中途、话说到一半、问句未答完亦可切断。\n"
            "1a. 禁止加戏（硬性）：不得写入 outline 没有的新事件、新人物行动、新交易、新道具或下一批剧情；"
            "划分后叙事总字数不得显著超出 outline（通常 ≤120%）；"
            "程序化检查发现 orphan 句或字数超标，必须判失败并要求删改。\n"
            "1b. 密度硬规则：每集须能看出至少4个原子节拍与至少2次有效状态变化；"
            "单纯采购/等待/赶路/调查/准备独占一集必须判失败；"
            "把准备—执行—结果拆成多集空壳、或一集只切一个空动作，必须判失败并要求向后合并；"
            "微转折允许「先后退再回来」的认知虚惊（有钱/没钱回摆、疑似有毒实为噎住等），"
            "但属受限手法，本批十集内最多 1 集使用：限额内不得因未推进主线而判失败，"
            "超额必须判失败并要求改成有实质改变的节拍；向后合并不得越过本批十集边界。\n"
            "1c. 十集批次不可越界：本批末集必须停在本批阶段终点/边界钩子，"
            "不得提前兑现下一批主线、阶段目标、关键人物首登或核心事件结果。\n"
            "2. 集中段允许插入大纲已出场人物之间的互动（对话/试探/冲突氛围/情绪反应），"
            "但不得引入新事件结果、新关键道具、新人物，也不得改变剧情走向。\n"
            "3. 集尾默认必须逐字来自该批 outline 原文（可为半句、未完成句或对话说到一半）；"
            "未使用例外时，集尾被改写、概括或替换为新写句子，判失败。"
            "例外：允许「吓一吓玩笑钩子」——配角/反派善意玩笑或虚张声势看似揭底，切在内心有鬼的主角紧张反应上；"
            "「有鬼」所涉秘密须为观众已知内容，禁止用观众尚不知的新秘密当由头；"
            "此时集尾可为新写玩笑切断，但下一集开头必须先揭穿玩笑、主角放松后再回主线，"
            "且玩笑不得兑现成真威胁、不得引入新事件结果；该例外属受限手法，十集内最多 1 次，超额判失败。\n"
            "4. 每集须输出 `## En` + 连续叙事 + 【信息差】；禁止按正文/反转/钩子三项分条，"
            "也不得因缺少【反转】/【钩子】标签判失败。"
            "【信息差】必须含「信息差互动」与「钩子信息差」两项：前者写清谁因何误判、随后如何揭示，无自然机会可写「无」；"
            "后者须标明钩子的知情差类型（观众知/角色不知、角色知/观众不知、一方知另一方不知、全不知结果、或无信息差仅为已启动攻击/期限/代价）。"
            "缺【信息差】、两项写不全、或借信息差新增大纲没有的事件结果，必须判失败。\n"
            "5. 各集划入的事件、互动焦点与局面变化必须明显互异；同构复述、只换皮重复或相邻集高度雷同，必须打低分。\n"
            "6. 集数范围须完整覆盖本步指定区间，且大纲关键情节不得整段跳过。\n"
            "7. 本 Judge 只负责完整度、格式（含【信息差】）、集尾锚定（原文或合法吓一吓例外）与源文件走向忠实度；切分落点是否形成可写反转/可承接钩子"
            "由两个独立语义 Judge（反转/钩子）分别打分并给出划分建议，不得代替它们放宽标准；"
            "它们的 feedback 谈反转/钩子落点与信息差设计，不要求按正文/反转/钩子三项重写。\n"
            "8. 若已写入的文件与回复声明不一致，以文件内容为准验收。\n"
            "9. 切分不合格时，允许重切、调序，或在集中段补已出场人物互动/信息差互动以拉开区分度；"
            "集尾默认锁回 outline 原文；若改为吓一吓玩笑切断，须同时规划下集开头揭穿→放松→回主线，"
            "且「有鬼」须为观众已知；走向不得变；"
            "不得因划分边界落在半句处、对话中途、或句序与原文不同而判失败。"
        ) + mask_rule
    if _is_episode_step(step):
        return (
            "1. 每集须含【正文】【反转】【钩子】三个字段，集数范围完整。\n"
            "2. 【正文】须覆盖对应集 division 与批次 outline 的全部关键情节（谁/做什么/结果），"
            "不得遗漏转账、交货、鉴定、态度反转、集尾已启动后果等关键节点；"
            "允许压缩改写，禁止整场跳过。\n"
            "2b. 篇幅与密度：【正文】无字数上限，约4–7句；"
            "须含2–4个微转折与1个主反转；一句话带来一个新动作/信息/结果；"
            "微转折允许「先后退再回来」的认知虚惊（有钱/没钱回摆、疑似有毒实为噎住等），"
            "但属受限手法，本批十集内最多 1 集使用：限额内不得因未推进主线判失败，"
            "超额或同集出现两次以上回摆必须判失败；不得因字数超出区间判失败；"
            "同事件反复描写、或纯描写句过多必须判失败。\n"
            "3. 【正文】不得新增大纲/划分未出现的事件结果、新交易、新打脸、新关键道具或新人物线"
            "4. 第 N 集须对齐 division 的 `## EN` 骨架，不得把 EN 情节挪到其它集。\n"
            "5. 相邻集因果连续，上一集已经造成的结果不得被重置，下一批不得重演前批已完成事件。\n"
            "6. 若加载了故事类型 skill，人物能力、题材机制与因果链须符合该 skill；"
            "skill 自带任务/输出壳不参与验收。\n"
            "7. 本 Judge 只负责总体完成度与源文件忠实度；真实反转、强钩子、正文与标注分工"
            "由三个独立语义 Judge 分别验收，不得代替它们放宽标准；"
            "但若正文已明显漏写或加戏，忠实度必须判失败，不得因反转/钩子好看而放行。\n"
            "8. 若已写入的文件与回复声明不一致，以文件内容为准验收。\n"
            "9. 若主角为 CEO/老板/富商等有权势或有钱、可调度助理下属者进行情报搜集、物资搜集"
            "或任何对外工作，不得写成主角亲自跑腿搜集；"
            "须写成下令助理/团队去办并回报；马甲期间须暗中/场外完成。马甲暴露后可以公开也可以私下让助理行动。\n"
            "10. 若为符合禁精密仪器而将精密测量工具改为日常可见工具，不得判为忠实度失败。"
        ) + mask_rule
    return (
        "1. 剧情对齐验收：允许概括表达；不因未出现源文件原句或个别名词而判失败。\n"
        "2. 世界观/人物/故事扩展与 Story Planner：角色人设、关系、冲突须与源文件含义一致。\n"
        "3. episode 撰写须符合 reversal_SKILL.md 与 hook_SKILL.md。\n"
        "4. 若子 Agent 写入文件的内容与回复声明不一致，以文件内容为准验收；只声称已写入文件却拿不出文件内容，视为未完成。\n"
        "5. 如果源文件中有不符合逻辑的地方，不予通过。"
    )

def _build_judge_prior_context(plan: Plan, step: PlanStep) -> str:
    """为 Judge 组装前置上下文：仅包含本步验收真正需要的摘要。"""
    parts: list[str] = []
    if _judge_needs_prior_results(step):
        prior = "\n".join(
            s.result for s in plan.steps[: plan.current_step_index] if s.result
        )
        if prior:
            parts.append(prior)
    return "\n\n".join(parts)

def _is_episode_division_step(step: PlanStep) -> bool:
    return step.step_type == "episode_division" or "逐集内容划分" in step.name

def _is_episode_step(step: PlanStep) -> bool:
    if step.step_type == "episode_writing":
        return True
    if step.step_type in (
        "world_enrichment", "story_enrichment", "character_enrichment", "story_planning",
        "outline_batch", "continuity_memory", "episode_division",
    ):
        return False
    text = _step_text(step)
    if "批次" in step.name and "撰写" not in step.name:
        return False
    return any(k in text for k in ("逐集", "分集", "每集", "剧本", "长剧", "撰写"))

def _parse_episode_range_from_text(text: str) -> tuple[int, int] | None:
    """从步骤文本解析集数范围，如 E1-E3、第1-3集。"""
    for pattern in (
        r"[Ee](\d+)\s*[-~至到]\s*[Ee]?(\d+)",
        r"第\s*(\d+)\s*[-~至到]\s*(\d+)\s*集",
    ):
        m = re.search(pattern, text)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if start <= end:
                return start, end
    return None

def _episode_ranges(total: int, count: int) -> list[tuple[int, int]]:
    """将 total 集均分给 count 个工作者，返回 [(start, end), ...]（含首尾，1-based）。"""
    count = max(1, count)
    base, rem = divmod(total, count)
    ranges: list[tuple[int, int]] = []
    start = 1
    for i in range(count):
        n = base + (1 if i < rem else 0)
        if n <= 0:
            break
        ranges.append((start, start + n - 1))
        start += n
    return ranges

def _allowed_files_for_worker(step: PlanStep, agent_index: int, total: int) -> list[str] | None:
    if _is_outline_batch_step(step) or _is_continuity_memory_step(step):
        return []
    if (
        _is_world_enrichment_step(step)
        or _is_story_enrichment_step(step)
        or _is_character_enrichment_step(step)
        or _is_story_planning_step(step)
    ):
        return [DEFAULT_WORLDVIEW_FILE]
    return None

def _uses_story_skill(step: PlanStep) -> bool:
    """Genre skills constrain story planning and downstream creative steps."""
    return (
        _is_story_enrichment_step(step)
        or _is_character_enrichment_step(step)
        or _is_story_planning_step(step)
        or _is_outline_batch_step(step)
        or _is_episode_division_step(step)
        or _is_episode_step(step)
    )

def _worker_temperature_for_step(step: PlanStep) -> float:
    if _is_world_enrichment_step(step):
        return WORLD_ENRICHMENT_TEMPERATURE
    return DEFAULT_WORKER_TEMPERATURE

def _preinject_story_skill(plan: Plan, step: PlanStep) -> dict[str, str]:
    if not _uses_story_skill(step):# 这个是指连续性记忆不需要skill的prompt
        return {}
    injected: dict[str, str] = {}
    for story_type, skill_file, _, skill_content in _plan_story_skill_entries(plan):
        if ( _is_story_enrichment_step(step) or _is_character_enrichment_step(step) or _is_story_planning_step(step) ):
            skill_boundary = "只执行下文的题材机制、因果链、能力边界和保真规则。忽略下文自带的任务描述、<events>/JSON 等输出格式；不得凭 Skill 新增世界观未出现的人物、核心机制或关键道具。Story Plan 阶段须按 Skill 把世界观中的模糊表述具体化（如暴富的金额节点、奖励类型与递进）；写入 story_plan.md 后即成为全剧计划事实。"
            skill_priority = "【类型 Skill 结束】世界观锚点与人物关系不可改；本步骤可在其基础上按 Skill 细化数值、流程与阶段节点。"
        else:
            skill_boundary = "只执行下文的题材机制、因果链、能力边界和保真规则。忽略下文自带的任务描述、<events>/JSON 等输出格式；不得凭 Skill 新增输入大纲中不存在的人物、能力、道具或事实。"
            skill_priority = "【类型 Skill 结束】仍以当前步骤、输入事实、集数边界和当前输出格式为最高优先级。"
        scoped_content = f"【类型 Skill：{story_type} 使用边界】\n{skill_boundary}\n\n{skill_content}\n\n{skill_priority}"
        injected[f"skills/{skill_file}"] = scoped_content
    return injected

def _build_creative_system_instructions(plan: Plan, step: PlanStep) -> str:
    """Compile trusted creative rules into the actual model system prompt."""
    has_apprenticeship = _plan_has_apprenticeship(plan)
    if _is_world_enrichment_step(step):# 如果是世界观扩充，加上世界观扩充prompt+人情社会prompt
        return "\n\n".join(
            [
                "# 世界观扩展系统规则",
                "本步骤只扩展世界观设定集；类型 Skill 与分集机制由后续步骤负责。",
                _world_bible_rules(has_apprenticeship),
                SHORT_DRAMA_SOCIAL_RULES,
            ]
        )
    if not _uses_story_skill(step):#主要作用是拦住连续性记忆
        return ""

    if (
        _is_story_enrichment_step(step)
        or _is_character_enrichment_step(step)
        or _is_story_planning_step(step)
    ):# 如果是前三个内容，那么世界观只是提供方向
        creative_rules = "# 创作系统规则\n世界观提供方向，Story Plan 负责把模糊表述细化。Skill 提供题材机制（如暴富的金额节点），可在不新增人物与核心机制的前提下具体化。"
    else:
        creative_rules = "# 创作系统规则\n世界观与全剧计划中的事实优先于所有 Skill 示例。"

    parts = [creative_rules] # 除了世界观扩展和连续性记忆之外步骤的起点
    if plan.skill_contents: # 填充不同类型的skill
        parts.append(
            f"# 类型叙事 Skill：{'、'.join(plan.story_types)}\n忽略 Skill 自带的任务壳和输出格式，仅执行题材机制、因果链、能力边界与叙事规律。\n"
            + _plan_combined_skill_content(plan)
        )
    # 反转/钩子 Skill 全文只给真正要写【反转】【钩子】字段的分集撰写步骤。
    # Story Plan 不预写反转/钩子，不注入摘要；切分步骤只需判定落点，给摘要即可。
    # outline_batch 与各 enrichment 步骤不写这两个字段，完全不注入。
    # 全文约一万字符，无差别注入会稀释注意力。
    if _is_episode_step(step):
        if plan.reversal_skill_content:
            parts.append("# 反转 Skill\n" + plan.reversal_skill_content)
        if plan.hook_skill_content:
            parts.append("# 钩子 Skill\n" + plan.hook_skill_content)
    # elif _is_episode_division_step(step):
    #     parts.append(REVERSAL_HOOK_DIGEST)
    if _is_episode_division_step(step):
        parts.append(
            f"# 划分步骤要点（细则见任务 prompt，此处只作提要）\n"
            f"反转与钩子只决定切分落点（哪里下刀、集尾停在哪），不作为输出字段。"
            f"每集至少 {EPISODE_ATOMIC_BEATS_MIN} 个原子节拍、至少 {EPISODE_STATE_CHANGES_MIN} 次有效状态变化。"
            f"剧情走向以 outline 为准，不得改变因果结果与阶段目标；集尾默认逐字取自 outline 原文。\n"
            f"# 划分连续性规则\n"
            f"相邻集须因果连续：上一集末尾留下的已启动后果，下一集开头应能直接承接。"
            f"上集若切在对话中途或半句，下集从该对话的另一半或回应处直接接上。各集内容必须互异，雷同打低分。"
        )
    elif _is_episode_step(step):
        parts.append(
            f"# 分集字段硬要求（节拍与篇幅细则见任务 prompt）\n"
            f"【反转】字段必须写清：反转类型、反转ID、反转前判断、翻转事实、立即后果、铺垫位置、爆发位置。"
            f"判断必须是观众根据正文证据也有理由相信的可信预期；不得把角色嘴硬、重复犯错、普通进展、"
            f"情绪变化、主题感悟、信息补充写成反转。\n"
            f"【钩子】字段必须写清：钩子类型、钩子ID、切断点、悬而未决、下一集必须承接。\n"
            f"每集【正文】必须含至少一个可见爽点：能力兑现、打脸反杀、资格/资源/认可到账、守住边界、"
            f"关系偏爱、反派付出代价或困局被漂亮破解。只有理解、成长、态度松动、完成普通工作而无外部得失，不算爽点。\n"
            f"# 连续性硬规则\n"
            f"反转和钩子必须先发生在正文中，标注字段不得复述正文，只压缩为因果和切点定位，"
            f"不得新增正文未演出的动作。不得重复连续性中已用的反转ID、钩子ID或高度相似的事件设计。"
            f"每十集末集必须是爆点，下一批第一集必须接住。"
        )
    if "马甲" in plan.story_types:
        parts.append(MASK_IDENTITY_BOUNDARY_RULES)
    if "甜宠" in plan.story_types and (
        _is_outline_batch_step(step)
        or _is_episode_division_step(step)
        or _is_episode_step(step)
    ):
        # Story Plan 不预写钩子，不注入甜宠钩子规则；
        # outline / division / episode 注入关系填充钩子优先规则。
        parts.append(SWEET_ROMANCE_HOOK_RULES)
    if "甜宠" in plan.story_types and (
        _is_story_enrichment_step(step)
        or _is_story_planning_step(step)
        or _is_outline_batch_step(step)
    ):
        if _is_story_enrichment_step(step):
            parts.append(
                "# 甜宠多样性补充（Story Expansion）\n"
                "若已注入 `retrieval/relationship_events.md`，优先用其改写「关系验证」类事件种子："
                "覆盖排斥/注意→在意→动心→确认的多样互动；"
                "早期阶段优先误判、假扮、命令式接触，禁止五阶段都写成挡险包扎/送热食；"
                "**必须依照 `character_bible.md` 人设改写候选库内容**——只借互动类型与情感节拍，"
                "人物、口吻、动机、能力与关系史一律换成当前角色；"
                "不得照抄样本原句或保留样本中的主角1/异能/妻主/系统等原设定，"
                "不得新增世界观未有人物/机制。"
            )
        else:
            parts.append(
                "# 甜宠多样性补充\n若已注入 `retrieval/relationship_events.md`，请把其中样本当作可改写素材池："
                "优先选与当前感情阶段匹配、且本弧/本批未重复的互动类型；"
                "早期弧优先误判换装、假扮、命令式触碰，禁止把样本改回挡险包扎/送热食/对视质问；"
                "**必须依照 `character_bible.md` 人设改写**，只保留互动类型与情感节拍，"
                "换成当前角色的口吻、动机与关系边界；"
                "不得照抄原句，不得改变既定主线结果。"
            )
    parts.append(SHORT_DRAMA_SOCIAL_RULES)# 除了连续性记忆，每个prompt都要有人际社会的prompt
    if (
        _is_character_enrichment_step(step)
        or _is_story_enrichment_step(step)
        or _is_outline_batch_step(step)
        or _is_episode_division_step(step)
        or _is_episode_step(step)
    ):# 五维品质标准：钩子张力/冲突密度/人物动机/反转质量/信息释放
        parts.append(DRAMA_QUALITY_RULES)
    if _is_story_planning_step(step):
        # Story Plan 只吃密度/人物/信息释放与因果地基；钩子、反转两节留给后段，避免骨架被三行制同质化。
        parts.append(
            "# 短剧品质硬标准（Story Plan 适用范围）\n"
            "本步骤**禁止**拆写正文/反转/钩子字段。下列五维中，第一节「钩子」与第四节「反转」"
            "仅作后续阶段意识，骨架节点只写因果与局面变化。\n\n"
            + DRAMA_QUALITY_RULES
        )
        parts.append(_storyline_phase_rules(has_apprenticeship))
        parts.append("# 场次去同质\n" + SCENE_VARIETY_RULES)
    elif _is_outline_batch_step(step):
        parts.append("# 场次去同质\n" + SCENE_VARIETY_RULES)
    return "\n\n".join(parts)

def _preinject_story_context(plan: Plan, step: PlanStep, workspace_dir: str) -> dict[str, str]:# 返回前文的内容
    if _is_continuity_memory_step(step):
        return {}
    injected: dict[str, str] = {}
    if plan.knowledge_context and ( 
        _is_world_enrichment_step(step) or _is_story_enrichment_step(step) or _is_story_planning_step(step) or _is_episode_step(step) ):
        injected["retrieval/knowledge_pack.md"] = plan.knowledge_context# 这个字典的部分 这些阶段要注入知识模块

    world_bible_path = os.path.join(workspace_dir, "world_bible.md") # 要加载扩展世界观的部分
    if (
        ( _is_character_enrichment_step(step) or _is_story_enrichment_step(step) or _is_story_planning_step(step) or _is_episode_division_step(step) or _is_episode_step(step) )
        and os.path.isfile(world_bible_path)
    ):
        try:
            with open(world_bible_path, encoding="utf-8") as f:
                injected["agent_workspace/world_bible.md"] = f.read()
        except OSError:
            pass

    character_bible_path = os.path.join(workspace_dir, "character_bible.md")# 要加载人设的部分
    if (
        not _is_world_enrichment_step(step)
        and not _is_character_enrichment_step(step)
        and not _is_outline_batch_step(step)
        and os.path.isfile(character_bible_path)
    ):
        try:
            with open(character_bible_path, encoding="utf-8") as f:
                injected["agent_workspace/character_bible.md"] = f.read()
        except OSError:
            pass

    story_expansion_path = os.path.join(workspace_dir, "story_expansion.md") # 要加载扩展事件的部分
    if (
        not _is_world_enrichment_step(step)
        and not _is_character_enrichment_step(step)
        and not _is_story_enrichment_step(step)
        and not _is_outline_batch_step(step)
        and os.path.isfile(story_expansion_path)
    ):
        try:
            with open(story_expansion_path, encoding="utf-8") as f:
                injected["agent_workspace/story_expansion.md"] = f.read()
        except OSError:
            pass


    story_path = os.path.join(workspace_dir, "story_plan.md") #加载故事计划的部分
    if (
        not _is_world_enrichment_step(step)
        and not _is_character_enrichment_step(step)
        and not _is_story_enrichment_step(step)
        and not _is_story_planning_step(step)
        and os.path.isfile(story_path)
    ):
        try:
            with open(story_path, encoding="utf-8") as f:
                story_plan = f.read()
            if _is_outline_batch_step(step):
                ep_range = _parse_episode_range_from_text(_step_text(step))
                sliced = (
                    _story_plan_slice_for_range(story_plan, ep_range[0], ep_range[1])
                    if ep_range
                    else ""
                )
                injected["agent_workspace/story_plan.md"] = sliced or story_plan
            else:
                injected["agent_workspace/story_plan.md"] = story_plan
        except OSError:
            pass
    return injected

def _prior_continuity_files_for_step(
    workspace_dir: str,
    step: PlanStep,
) -> list[tuple[str, str]]:
    """Return only the newest memory snapshot before the current range.

    Each continuity artifact is cumulative, so injecting older snapshots as well
    wastes context and can reintroduce stale unresolved items.
    """
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range or not os.path.isdir(workspace_dir):
        return []
    current_start = ep_range[0]
    prior: list[tuple[int, int, str, str]] = []
    for fname in os.listdir(workspace_dir):
        match = re.fullmatch(r"continuity_E(\d+)-E(\d+)\.md", fname, re.I)
        if not match or int(match.group(2)) >= current_start:
            continue
        try:
            with open(os.path.join(workspace_dir, fname), encoding="utf-8") as f:
                content = f.read().strip()
        except OSError:
            continue
        if content:
            prior.append((int(match.group(2)), int(match.group(1)), fname, content))
    if not prior:
        return []
    _, _, fname, content = max(prior, key=lambda item: (item[0], item[1], item[2]))
    return [(fname, content)]

def _preinject_prior_continuity_for_outline(
    step: PlanStep,
    workspace_dir: str,
) -> dict[str, str]:
    """Inject the single newest cumulative continuity snapshot."""
    return {
        f"agent_workspace/{fname}": content
        for fname, content in _prior_continuity_files_for_step(workspace_dir, step)
    }

def _preinject_outline_for_division(
    step: PlanStep,
    workspace_dir: str,
) -> dict[str, str]:
    """逐集划分步骤预加载对应批次大纲。"""
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range:
        return {}
    path = _find_batch_artifact_file(workspace_dir, "outline", ep_range)
    if not path:
        return {}
    rel = f"agent_workspace/{os.path.basename(path)}"
    try:
        with open(path, encoding="utf-8") as f:
            return {rel: f.read()}
    except OSError:
        return {}

def _preinject_division_for_episode_writing(
    step: PlanStep,
    workspace_dir: str,
) -> dict[str, str]:
    """逐集撰写步骤预加载对应批次划分表。"""
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range:
        return {}
    path = _find_batch_artifact_file(workspace_dir, "division", ep_range)
    if not path:
        return {}
    rel = f"agent_workspace/{os.path.basename(path)}"
    try:
        with open(path, encoding="utf-8") as f:
            return {rel: f.read()}
    except OSError:
        return {}

def _read_episode_judge_reference_files(
    workspace_dir: str,
    step: PlanStep,
    skill_files: list[str] | None = None,
    skill_contents: list[str] | None = None,
    hook_skill_content: str = "",
    reversal_skill_content: str = "",
) -> list[str]:
    """逐集撰写 Judge 参考：结构产物与三类 Skill。"""
    parts: list[str] = []
    story_path = os.path.join(workspace_dir, "story_plan.md")
    if os.path.isfile(story_path):
        try:
            with open(story_path, encoding="utf-8") as f:
                parts.append(f"### 全剧计划 story_plan.md\n{f.read()}")
        except OSError:
            pass
    for fname, content in _prior_continuity_files_for_step(workspace_dir, step):
        parts.append(f"### 最新连续性记忆 {fname}（累计快照）\n{content}")
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if ep_range:
        label = _ep_range_label(ep_range[0], ep_range[1])
        outline_path = os.path.join(workspace_dir, f"outline_{label}.md")
        if os.path.isfile(outline_path):
            try:
                with open(outline_path, encoding="utf-8") as f:
                    parts.append(f"### 批次大纲 outline_{label}.md\n{f.read()}")
            except OSError:
                pass
        division_path = os.path.join(workspace_dir, f"division_{label}.md")
        if os.path.isfile(division_path):
            try:
                with open(division_path, encoding="utf-8") as f:
                    parts.append(f"### 逐集划分 division_{label}.md\n{f.read()}")
            except OSError:
                pass
    for skill_file, skill_content in zip(skill_files or [], skill_contents or []):
        if not skill_content:
            continue
        parts.append(
            f"### 故事类型 skill {skill_file}\n"
            "仅验收其中的题材机制、因果链和保真规则；忽略 skill 自带的任务及输出格式。\n"
            f"{skill_content}"
        )
    if reversal_skill_content:
        parts.append(f"### {DEFAULT_REVERSAL_SKILL_FILE}\n{reversal_skill_content}")
    if hook_skill_content:
        parts.append(f"### {DEFAULT_HOOK_SKILL_FILE}\n{hook_skill_content}")
    return parts

def _preinject_outline_for_episode_writing(
    step: PlanStep,
    workspace_dir: str,
) -> dict[str, str]:
    # 得到对应范围的文件
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range:
        return {}
    path = _find_batch_artifact_file(workspace_dir, "outline", ep_range)
    if not path:
        return {}
    rel = f"agent_workspace/{os.path.basename(path)}"
    try:
        with open(path, encoding="utf-8") as f:
            return {rel: f.read()}
    except OSError:
        return {}

def _preinject_files_for_worker(
    step: PlanStep,
    agent_index: int,
    total: int,
    source_files: dict[str, str],
) -> dict[str, str]:
    """要不要加载世界观"""
    allowed = _allowed_files_for_worker(step, agent_index, total)
    if not allowed:
        return {}
    return {p: source_files[p] for p in allowed if p in source_files}

_PLOT_STOPWORDS = frozenset({
    "一个", "一种", "他们", "她们", "我们", "你们", "自己", "已经", "开始",
    "进行", "可以", "没有", "不是", "而是", "因为", "所以", "但是", "如果",
    "这个", "那个", "什么", "怎么", "为何", "之后", "之前", "继续", "突然",
})

def _count_cjk_chars(text: str) -> int:
    """Count CJK unified ideographs (used by outline minimum-length checks)."""
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))

def _count_sentence_ends(text: str) -> int:
    return len(re.findall(r"[。！？!?]", text or ""))

def _episode_body_pacing_issues(block: str, ep: int) -> list[str]:
    """Hard checks for dense short-drama episode bodies (no character-count gate)."""
    body = _extract_labeled_section(block, "正文")
    if not body:
        return []
    # Ignore optional "承接上集：" prefix for sentence accounting
    body_for_len = re.sub(r"^承接上集[：:][^。！？!?]*[。！？!?]?", "", body.strip(), count=1)
    sentences = _count_sentence_ends(body_for_len) or _count_sentence_ends(body)
    issues: list[str] = []
    if sentences and (
        sentences < EPISODE_BODY_SENTENCES_MIN or sentences > EPISODE_BODY_SENTENCES_MAX + 2
    ):
        issues.append(
            f"E{ep} 【正文】句数约{sentences}，目标{EPISODE_BODY_SENTENCES_MIN}-"
            f"{EPISODE_BODY_SENTENCES_MAX}句（允许少量浮动）"
        )
    if re.search(r"反转\s*[123一二三]", block) or re.search(r"【反转[123一二三]】", block):
        issues.append(f"E{ep} 禁止输出多个主反转字段（反转1/2/3）；每集仅1个【反转】")
    return issues

def _extract_labeled_section(block: str, label: str) -> str:
    """提取【钩子】/钩子预设/### 钩子预设 等区块。"""
    patterns = [
        rf"【{label}】\s*([\s\S]*?)(?=【|$)",
        rf"###\s*{label}[^\n]*\n([\s\S]*?)(?=###|$)",
        rf"{label}预设\s*\n([\s\S]*?)(?=###|##|$)",
    ]
    for pat in patterns:
        m = re.search(pat, block, re.I)
        if m:
            return m.group(1).strip()
    return ""

def _episode_numbers_in_step(step: PlanStep) -> list[int]:
    text = _step_text(step)
    ep_range = _parse_episode_range_from_text(text)
    if ep_range:
        start, end = ep_range
        return list(range(start, end + 1))
    m = re.search(r"E(\d+)", text, re.I)
    return [int(m.group(1))] if m else []

def _find_episode_section_starts(output: str) -> list[tuple[int, int]]:
    """定位各集章节标题在正文中的起始位置（避免误匹配正文里的 E1/E2 提及）。"""
    starts: list[tuple[int, int]] = []
    header_re = re.compile(
        r"(?im)^(?:#{1,3}\s+)?\*?\*?"
        r"(?:E(\d+)|第\s*(\d+)\s*集)"
        r"(?:\s*[：:|｜]\s*|\s+|\s*$)[^\n]*$"
    )
    for m in header_re.finditer(output):
        starts.append((int(m.group(1) or m.group(2)), m.start()))
    return starts

def _extract_episode_block(output: str, ep: int) -> str:
    """提取产出中某一集的章节块（兼容 ## E2 标题、E2：、E2｜ 等常见格式）。"""
    starts = _find_episode_section_starts(output)
    if starts:
        for i, (num, pos) in enumerate(starts):
            if num != ep:
                continue
            end = len(output)
            for j in range(i + 1, len(starts)):
                if starts[j][0] != ep:
                    end = starts[j][1]
                    break
            return output[pos:end].strip()

    # 兼容旧格式：E1：标题（无 Markdown 标题）
    legacy_patterns = [
        rf"(?im)^E{ep}\s*[：:][^\n]*\n[\s\S]*?(?=^E\d+\s*[：:]|$)",
        rf"E{ep}\s*[：:][\s\S]*?(?=E\d+\s*[：:]|$)",
    ]
    for pat in legacy_patterns:
        m = re.search(pat, output, re.I)
        if m:
            return m.group(0).strip()
    return ""

def _all_step_episodes(step: PlanStep) -> list[int]:
    eps = _episode_numbers_in_step(step)
    if eps:
        return eps
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if ep_range:
        return list(range(ep_range[0], ep_range[1] + 1))
    return []

def _supports_multi_ep_point_patch(step: PlanStep) -> bool:
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range or ep_range[1] <= ep_range[0]:
        return False
    return _is_episode_step(step)

def _worker_episode_numbers(step: PlanStep, agent_index: int, total: int) -> list[int]:
    """返回某工作者负责的集数列表。

    子任务 subtasks 已按工作者拆分范围时，直接采用该范围全文；
    勿再用 agent_index 对子任务范围二次均分（否则 E5-E7 工作者会被错配为仅 E6）。
    """
    sub = (
        step.subtasks[agent_index]
        if 0 <= agent_index < len(step.subtasks)
        else step.description
    )
    ep_range = _parse_episode_range_from_text(sub)
    if ep_range:
        return list(range(ep_range[0], ep_range[1] + 1))
    m = re.search(r"第\s*(\d+)\s*集", sub)
    if m:
        return [int(m.group(1))]
    step_range = _parse_episode_range_from_text(_step_text(step))
    if step_range and total > 1:
        local = step_range[1] - step_range[0] + 1
        sub_ranges = _episode_ranges(local, total)
        if agent_index < len(sub_ranges):
            s, e = sub_ranges[agent_index]
            return list(range(step_range[0] + s - 1, step_range[0] + e))
    return _all_step_episodes(step)

def _worker_artifact_rel_path(step: PlanStep, agent_index: int, total: int) -> str:
    sub = (
        step.subtasks[agent_index]
        if 0 <= agent_index < len(step.subtasks)
        else step.description
    )
    for m in re.finditer(r"agent_workspace/[^\s`\"']+\.md", sub):
        return m.group(0)
    eps = _worker_episode_numbers(step, agent_index, total)
    if _is_episode_step(step) and len(eps) == 1:
        return f"agent_workspace/episodes_E{eps[0]}.md"
    return _default_output_path_for_step(step)

def _episodes_in_feedback(feedback: str, valid: set[int] | None = None) -> list[int]:
    """从 Judge / 忠实度反馈中解析需修订的集数。"""
    eps: set[int] = set()
    guide = feedback
    m = re.search(r"【分集修订指引】([\s\S]*?)(?:\n\n【|\n\n##|\Z)", feedback)
    if m:
        guide = m.group(1)
    for ep_s in re.findall(r"(?:^|[；;。\s])E(\d+)(?:\b|[^0-9])", guide, re.I):
        eps.add(int(ep_s))
    for ep_s in re.findall(r"第\s*(\d+)\s*集", guide):
        eps.add(int(ep_s))
    for ep_s in re.findall(r"[Ee](\d+)\s*[：:]", guide):
        eps.add(int(ep_s))
    if valid:
        eps = {e for e in eps if e in valid}
    return sorted(eps)

def _strip_revision_guide(feedback: str) -> str:
    """去掉反馈中已有的【分集修订指引】块，避免重试时重复堆叠。"""
    return re.sub(r"【分集修订指引】\s*\n[\s\S]*?(?=\n\n|$)", "", feedback).strip()

def _programmatic_issues_by_episode(issues: list[str]) -> dict[int, list[str]]:
    by_ep: dict[int, list[str]] = {}
    for issue in issues:
        m = re.search(r"E(\d+)", issue)
        key = int(m.group(1)) if m else 0
        by_ep.setdefault(key, []).append(issue)
    return by_ep

def _judge_episode_fixes(verdict: dict) -> dict[int, str]:
    raw = verdict.get("episode_fixes")
    if not isinstance(raw, dict):
        return {}
    out: dict[int, str] = {}
    for k, v in raw.items():
        if str(k).isdigit() and v:
            out[int(k)] = str(v).strip()
    return out

def _episodes_marked_ok_in_feedback(feedback: str, step_eps: list[int]) -> set[int]:
    """从 Judge 正文解析明确标记为合格的集。"""
    ok: set[int] = set()
    for ep in step_eps:
        patterns = [
            rf"E{ep}\s*[：:][^\n]*(?:合格|基本合格|已覆盖|均可保留|无需修改|不必修改)",
            rf"E{ep}[^\n]*(?:与源文件高度一致|整体.{0,4}合格)",
        ]
        if any(re.search(pat, feedback, re.I) for pat in patterns):
            ok.add(ep)
    return ok

def _judge_score_passes(score: Any) -> bool:
    """Judge score 超过 JUDGE_PASS_SCORE_THRESHOLD 即视为通过。"""
    try:
        return int(score) > JUDGE_PASS_SCORE_THRESHOLD
    except (TypeError, ValueError):
        return False

def _safe_judge_score(score: Any) -> int:
    try:
        return max(0, min(100, int(score)))
    except (TypeError, ValueError):
        return 0

def _division_artifact_body(tool_root: str, step: PlanStep, output: str) -> str:
    """读取 division 落盘正文；文件缺失时回退到产出中的 markdown。"""
    rel = _default_output_path_for_step(step)
    if rel:
        body = _read_artifact_content(tool_root, rel)
        if body and body.strip():
            return body.strip()
    extracted = _extract_markdown_deliverable(output)
    return (extracted or "").strip()

def _candidate_is_better(
    score: int,
    fidelity_count: int,
    *,
    best_score: int,
    best_fidelity_count: int,
) -> bool:
    """更高分优先；同分时忠实度问题更少者优先。"""
    if score > best_score:
        return True
    if score < best_score:
        return False
    return fidelity_count < best_fidelity_count

def _verdict_can_pass(verdict: dict[str, Any], *, hard_failure: bool) -> bool:
    """Require judge agreement, a passing score, and zero hard-check failures."""
    return (
        bool(verdict.get("done"))
        and _judge_score_passes(verdict.get("score"))
        and not hard_failure
    )

def _merge_verdict_with_fidelity(
    verdict: dict,
    step: PlanStep,
    fidelity_issues: list[str],
) -> tuple[str, list[int], bool]:
    """合并 Judge 与程序化检查：已合格集不纳入修订；未合格集附带程序化报错。

    返回 (retry_feedback, episodes_to_fix, should_fail_step)。
    """
    step_eps = _all_step_episodes(step)
    multi_ep = len(step_eps) > 1 and _supports_multi_ep_point_patch(step)

    judge_fixes = _judge_episode_fixes(verdict)
    body = _strip_revision_guide(verdict.get("feedback", ""))
    prog_by_ep = _programmatic_issues_by_episode(fidelity_issues)

    approved: set[int] = set()
    if multi_ep and judge_fixes:
        approved = set(step_eps) - set(judge_fixes.keys())
    approved |= _episodes_marked_ok_in_feedback(body, step_eps)

    needs_fix: set[int] = set(judge_fixes.keys())
    for ep, ep_issues in prog_by_ep.items():
        if ep == 0 or ep in approved:
            continue
        needs_fix.add(ep)

    if not needs_fix and not verdict.get("done"):
        mentioned = set(_episodes_in_feedback(body, set(step_eps) if step_eps else None))
        needs_fix = mentioned - approved

    global_issues = prog_by_ep.get(0, [])

    lines: list[str] = []
    for ep in sorted(needs_fix):
        parts: list[str] = []
        if ep in judge_fixes:
            parts.append(judge_fixes[ep])
        if ep in prog_by_ep:
            parts.append("【程序化检查】" + "；".join(prog_by_ep[ep]))
        if parts:
            lines.append(f"E{ep}：" + " ".join(parts))

    sections: list[str] = []
    if global_issues:
        sections.append("【全局检查】\n" + "；".join(global_issues))
    if lines:
        sections.append("【分集修订指引】\n" + "\n".join(lines))
    if body:
        sections.append(body)
    retry_feedback = "\n\n".join(sections)

    retry_eps = sorted(needs_fix) if multi_ep else []
    prog_blocks = any(ep in needs_fix for ep in prog_by_ep if ep != 0) or bool(global_issues)
    should_fail = (not verdict.get("done")) or prog_blocks

    verdict["retry_episodes"] = retry_eps
    verdict["approved_episodes"] = sorted(approved)
    return retry_feedback, retry_eps, should_fail

def _infer_retry_target_episodes(
    feedback: str,
    step: PlanStep,
    agent_index: int,
    total: int,
    explicit_eps: list[int] | None = None,
) -> list[int]:
    step_eps = set(_all_step_episodes(step))# 先拿到所有的集数
    if explicit_eps is not None:# 如果explicit_eps有值
        mentioned = [e for e in explicit_eps if not step_eps or e in step_eps]
    else:
        mentioned = _episodes_in_feedback(feedback, step_eps if step_eps else None)
    worker_eps = _worker_episode_numbers(step, agent_index, total)
    if total > 1 and worker_eps:
        if mentioned:
            return [e for e in mentioned if e in worker_eps]
        return worker_eps
    if mentioned:
        return mentioned
    return []

def _agent_needs_retry(
    feedback: str,
    step: PlanStep,
    agent_index: int,
    total: int,
    explicit_eps: list[int] | None = None,
) -> bool:
    if not feedback.strip():#如果没有反馈 那么需要重试
        return True
    if explicit_eps is not None: # 如果explicit_eps有值 那么需要重试
        return True
    targets = _infer_retry_target_episodes(# 本次推断出的目标重试集数
        feedback, step, agent_index, total, explicit_eps=explicit_eps,
    )
    if not targets: # 如果没推断出目标集数
        return explicit_eps is None
    worker_eps = set(_worker_episode_numbers(step, agent_index, total))
    return bool(worker_eps & set(targets))

def _merge_episode_patches(base: str, patch: str, episodes: list[int]) -> str | None:
    """将 patch 中指定集的章节替换进 base，保留其余集与文件头尾。"""
    if not base or not episodes:
        return None
    result = base
    merged_any = False
    for ep in episodes:
        new_block = _extract_episode_block(patch, ep)
        if not new_block:
            continue
        old_block = _extract_episode_block(result, ep)
        if old_block:
            result = result.replace(old_block, new_block, 1)
            merged_any = True
        else:
            trailer = re.search(r"(?m)^##\s+(?:合规|结构自检)", result)
            chunk = new_block + "\n\n---\n\n"
            if trailer:
                result = result[:trailer.start()] + chunk + result[trailer.start():]
            else:
                result = result.rstrip() + "\n\n---\n\n" + new_block + "\n"
            merged_any = True
    return result if merged_any else None

def _filter_feedback_for_episodes(feedback: str, episodes: list[int]) -> str:
    """点对点修订时只保留目标集相关的【分集修订指引】条目。"""
    if not feedback.strip() or not episodes:
        return feedback
    ep_set = set(episodes)
    m = re.search(r"【分集修订指引】\s*\n([\s\S]*?)(?=\n\n【|\n\n##|\Z)", feedback)
    if not m:
        return feedback
    kept = [
        line for line in m.group(1).splitlines()
        if not (em := re.match(r"E(\d+)[：:]", line.strip()))
        or int(em.group(1)) in ep_set
    ]
    new_guide = "【分集修订指引】\n" + "\n".join(kept) if kept else ""
    tail = feedback[m.end():].strip()
    parts = [p for p in (new_guide, tail) if p]
    return "\n\n".join(parts) if parts else feedback

def _build_point_patch_retry_brief(
    rel_path: str,
    file_content: str,
    eps_to_fix: list[int],
    feedback: str,
) -> str:
    step_eps = sorted({
        ep for ep, _ in _find_episode_section_starts(file_content)
    })
    keep_eps = [e for e in step_eps if e not in eps_to_fix]
    keep_blocks: list[str] = []
    for ep in keep_eps:
        block = _extract_episode_block(file_content, ep)
        if block:
            keep_blocks.append(f"#### 必须原样保留的 E{ep}\n{block}")

    fix_list = "、".join(f"E{e}" for e in eps_to_fix)
    keep_list = "、".join(f"E{e}" for e in keep_eps) if keep_eps else "（无其他集）"
    scoped_feedback = _filter_feedback_for_episodes(feedback, eps_to_fix)
    return render_prompt(
    "system/point_patch_retry.md",
    REL_PATH=rel_path,
    FIX_LIST=fix_list,
    KEEP_LIST=keep_list,
    REL_PATH_2=rel_path,
    SCOPED_FEEDBACK=scoped_feedback,
    CHR_10_JOIN_KEEP_BLOCKS_IF_KEEP_BLOCKS_ELSE=chr(10).join(keep_blocks) if keep_blocks else '（单集文件或无其他集）',
)

def _apply_point_patch_to_artifact(
    workspace_dir: str,
    tool_root: str,
    rel_path: str,
    agent_output: str,
    episodes: list[int],
) -> tuple[str | None, bool]:
    """把子 Agent 的单集修订合并进已有落盘文件。"""
    base = _read_artifact_content(tool_root, rel_path)
    if not base:
        return None, False

    patch_body = _extract_markdown_deliverable(agent_output) or agent_output
    if _looks_like_meta_summary(patch_body):
        return None, False
    merged = _merge_episode_patches(base, patch_body, episodes)

    if not merged and len(episodes) == 1:
        ep = episodes[0]
        if not _extract_episode_block(base, ep) and len(patch_body.strip()) > 80:
            merged = patch_body.strip()

    if not merged or merged == base:
        return None, False

    # A point patch may never turn a canonical episode artifact into revision notes
    # or drop/duplicate unrelated episodes.
    base_eps = [ep for ep, _ in _find_episode_section_starts(base)]
    merged_eps = [ep for ep, _ in _find_episode_section_starts(merged)]
    if base_eps and merged_eps != base_eps:
        return None, False
    if any(marker in merged for marker in ("修订点", "无修改", "整体重写", "自检说明")):
        return None, False

    toolkit = WorkerToolkit(tool_root, write_root=workspace_dir)
    try:
        raw = toolkit.write_file(rel_path, merged)
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, False
    if data.get("success"):
        return merged, True
    return None, False

def _default_output_path_for_step(step: PlanStep) -> str:
    fixed = {
        "world_enrichment": "agent_workspace/world_bible.md",
        "story_enrichment": "agent_workspace/story_expansion.md",
        "character_enrichment": "agent_workspace/character_bible.md",
        "story_planning": "agent_workspace/story_plan.md",
    }
    if step.step_type in fixed:
        return fixed[step.step_type]

    ep_range = _parse_episode_range_from_text(_step_text(step))
    if ep_range:
        s, e = ep_range
        label = _ep_range_label(s, e)
        ranged = {
            "continuity_memory": f"agent_workspace/continuity_{label}.md",
            "outline_batch": f"agent_workspace/outline_{label}.md",
            "episode_division": f"agent_workspace/division_{label}.md",
            "episode_writing": (
                f"agent_workspace/episodes_E{s}_E{e}.md"
                if s != e
                else f"agent_workspace/episodes_E{s}.md"
            ),
        }
        if step.step_type in ranged:
            return ranged[step.step_type]

    if step.step_type == "episode_writing":
        return "agent_workspace/episodes.md"

    safe = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", step.name).strip("_")
    return f"agent_workspace/{safe}.md" if safe else ""

def _artifact_paths_for_step(step: PlanStep, output: str, workspace_dir: str) -> list[str]:
    """本步声明或默认的落盘路径（不含工作区全量扫描，避免回写误覆盖）。"""
    paths: list[str] = []
    for m in re.finditer(r"agent_workspace/[^\s`\"'<>|]+\.md", output):
        paths.append(m.group(0))
    default = _default_output_path_for_step(step)
    if default:
        paths.append(default)
    for sub in step.subtasks:
        if isinstance(sub, str):
            for m in re.finditer(r"agent_workspace/[^\s`\"\']+\.md", sub):
                paths.append(m.group(0))
    seen: set[str] = set()
    ordered: list[str] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered

def _workspace_artifact_paths(workspace_dir: str, step: PlanStep, output: str = "") -> list[str]:
    """本步声明或默认的落盘路径（仅验收当前步骤产出，不扫描工作区全量 .md）。"""
    return _artifact_paths_for_step(step, output, workspace_dir)

def _extract_content_from_write_file_blocks(output: str) -> str:
    """从 write_file 工具调用块中提取 Markdown 正文（含未闭合/截断块）。"""
    blocks = list(re.finditer(r"<use_mcp_tool>(.*?)(?:</use_mcp_tool>|$)", output, re.DOTALL))
    best = ""
    for m in blocks:
        block = m.group(1)
        if "write_file" not in block:
            continue
        args = _salvage_write_file_args(block)
        content = args.get("content", "")
        if isinstance(content, str) and len(content) > len(best):
            best = content
    return best.strip()

def _is_corrupted_artifact_content(content: str) -> bool:
    """落盘文件是否误写入了工具调用包装而非 Markdown。"""
    text = content.lstrip()
    if not text:
        return False
    if _NESTED_TOOL_MARKUP_RE.search(text):
        return True
    if text.startswith('{"file_path"') and '"content"' in text[:200]:
        return True
    return False


def _looks_like_revision_scratch(content: str) -> bool:
    """是否把改稿说明/精简对照当成了正文。"""
    text = (content or "").lstrip()
    if not text:
        return False
    head = text[:300]
    if re.search(
        r"^(等等[，,]|这里需要精简|需要精简[：:]|修改说明|修订说明|"
        r"对照如下|精简[：:]|\*\s*\*?段落\s*\d)",
        head,
    ):
        return True
    window = text[:1500]
    if "-> 缩减为" in window or "→ 缩减为" in window:
        return True
    if window.count("保持不变") >= 2 and "段落" in window[:400]:
        return True
    return False


def _strip_revision_preamble(text: str) -> str:
    """去掉文首的改稿说明，只保留可能的终稿。"""
    s = (text or "").strip()
    if not s:
        return s
    meta = re.compile(
        r"(等等[，,].{0,20}(精简|修改|修订)|这里需要精简|修改说明|修订说明|"
        r"对照如下|缩减为|如下是(完整)?正文|完整正文如下|"
        r"I am currently|Developing Episode)",
        re.I,
    )
    lines = s.splitlines()
    n = 0
    for i, line in enumerate(lines[:12]):
        if meta.search(line) or "-> 缩减" in line or "→ 缩减" in line:
            n = i + 1
            continue
        if n and not line.strip():
            n = i + 1
            continue
        break
    rest = "\n".join(lines[n:]).strip()
    return rest or s

def _looks_like_meta_summary(content: str) -> bool:
    """是否为「已写入/修订回顾」类元说明，不可当作正式稿落盘。"""
    text = content.strip()
    if not text:
        return True
    ep_headers = len(re.findall(r"(?m)^#{1,3}\s*E\d+", text))
    has_episode_fields = ("【正文】" in text) or ("【反转】" in text) or ("【钩子】" in text)
    meta_hits = len(re.findall(
        r"(?:文件已成功写入|全部内容已在上一轮|修订要点回顾|所有反馈问题已修正|"
        r"已成功将完整|本轮针对反馈|反馈问题已修正完毕|已在上一轮完整展示)",
        text,
    ))
    if meta_hits and ep_headers < 2 and not has_episode_fields:
        return True
    if meta_hits and len(text) < 1800 and ep_headers < 3:
        return True
    # 纯修订清单：有编号回顾但没有分集标题
    if re.search(r"(?m)^\*\*修订要点", text) and ep_headers < 2 and not has_episode_fields:
        return True
    return False

def _looks_like_formal_draft(content: str) -> bool:
    """磁盘上的内容是否像可用正式稿（划分表或分集正文）。"""
    text = content.strip()
    if len(text) < 300 or _is_corrupted_artifact_content(text) or _looks_like_meta_summary(text) or _looks_like_revision_scratch(text):
        return False
    ep_headers = len(re.findall(r"(?m)^#{1,3}\s*E\d+", text))
    if ep_headers >= 2:
        return True
    if ("【正文】" in text) and (("【反转】" in text) or ("【钩子】" in text)):
        return True
    if re.search(r"(?m)^#{1,3}\s+.+", text) and len(text) >= 800:
        return True
    return False

def _artifact_substance_score(content: str) -> int:
    """粗略衡量正式稿充实度；越高越不宜被短摘要覆盖。"""
    text = content.strip()
    if not text or _looks_like_meta_summary(text):
        return 0
    score = len(text)
    score += 400 * len(re.findall(r"(?m)^#{1,3}\s*E\d+", text))
    score += 300 * text.count("【正文】")
    score += 150 * text.count("【反转】")
    score += 150 * text.count("【钩子】")
    return score

def _looks_truncated_markdown(content: str) -> bool:
    """正文是否在生成/落盘过程中被截断（启发式）。"""
    text = content.strip()
    if not text or len(text) < 200:
        return False
    if _is_corrupted_artifact_content(text):
        return True
    if _looks_like_meta_summary(text):
        return False
    if text.count("```") % 2 == 1:
        return True
    last_line = text.rsplit("\n", 1)[-1].strip()
    if not last_line or last_line.startswith("#"):
        return False
    # 行尾的 `|` 是完整表格行，不是截断
    if re.search(r"[。！？.!?…\-—*>`\"'”’」』）)】|]$", last_line):
        return False
    if len(last_line) >= 4 and not re.search(r"[。！？.!?…]$", last_line):
        return True
    return False

def _extract_markdown_deliverable(output: str) -> str:
    """从子 Agent 回复中提取可落盘的正文（去掉元说明）。"""
    from_tool = _extract_content_from_write_file_blocks(output)
    if (
        from_tool
        and len(from_tool) >= 150
        and not _is_corrupted_artifact_content(from_tool)
        and not _looks_like_meta_summary(from_tool)
    ):
        body = from_tool
    else:
        # 优先：标准标题（E集 / 《书名》 / 世界观 / 第N集大纲 等）
        markers = list(re.finditer(
            r"(?m)^(?:#{1,3}\s*(?:《|E\d+|第\s*\d+|世界观|story_plan|continuity|Knowledge)|"
            r"(?:###\s*)+\*?\*?E\d+)",
            output,
        ))
        # 回退：任意 Markdown 一级/二级标题（覆盖「# 第41-50集大纲」等变体）
        if not markers:
            markers = list(re.finditer(r"(?m)^#{1,3}\s+\S", output))
        # 再回退：去掉工作者头后仍有大段正文
        if not markers:
            stripped = re.sub(r"^【工作者\s*\d+】\s*", "", output.strip())
            stripped = re.sub(
                r"(?m)^(已成功写入|文件已成功写入|已完成并写入|我已成功完成).{0,80}\n+",
                "",
                stripped,
                count=1,
            ).strip()
            if (
                len(stripped) >= 150
                and not _is_corrupted_artifact_content(stripped)
                and not _looks_like_meta_summary(stripped)
            ):
                body = stripped
            else:
                return ""
        else:
            start = markers[0].start()
            body = output[start:].strip()
    if _is_corrupted_artifact_content(body) or _looks_like_meta_summary(body):
        return ""
    body = _strip_revision_preamble(body)
    if _looks_like_revision_scratch(body):
        return ""
    body = re.sub(r"(?m)^📁.*落盘.*$", "", body)
    body = re.sub(r"(?m)^（若你需要.*$", "", body)
    # 去掉围栏代码块外壳（部分模型会把整份 md 包在 ```markdown 里）
    fence = re.match(r"^```(?:markdown|md)?\s*\n([\s\S]*?)\n```\s*$", body)
    if fence:
        body = fence.group(1).strip()
    if _looks_like_meta_summary(body):
        return ""
    return body.strip()

_WORKER_OUTPUT_FAILURE_MARKERS = (
    "消息流出现异常",
    "已达工具调用上限",
)

def _is_worker_output_failed(text: str) -> bool:
    """工作者产出是否属于代理/工具失败占位，不可用于回写落盘。"""
    stripped = text.strip()
    if not stripped:
        return True
    if any(m in stripped for m in _WORKER_OUTPUT_FAILURE_MARKERS):
        return not bool(_extract_markdown_deliverable(stripped))
    return False

def _split_worker_outputs(output: str) -> list[tuple[int, str]]:
    """按「【工作者 N】」切分合并产出，返回 [(0-based index, segment)]。"""
    matches = list(re.finditer(r"【工作者\s*(\d+)】", output))
    if not matches:
        return []
    segments: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        idx = int(m.group(1)) - 1
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        segments.append((idx, output[start:end].strip()))
    return segments

def _artifact_file_ready(tool_root: str, rel: str, min_bytes: int = 150) -> bool:
    return _artifact_on_disk_ok(tool_root, rel, min_bytes)

def _read_artifact_content(tool_root: str, rel: str) -> str:
    if not rel:
        return ""
    abs_path = os.path.join(tool_root, rel)
    if not os.path.isfile(abs_path):
        return ""
    try:
        with open(abs_path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""

def _artifact_on_disk_ok(tool_root: str, rel: str, min_bytes: int = 150) -> bool:
    content = _read_artifact_content(tool_root, rel)
    if len(content.encode("utf-8")) <= min_bytes:
        return False
    if _is_corrupted_artifact_content(content):
        return False
    if _looks_like_revision_scratch(content):
        return False
    if _looks_truncated_markdown(content):
        return False
    return True

def _should_preserve_existing_artifact(existing: str, body: str) -> bool:
    """已有正式稿时，禁止用摘要/更弱正文覆盖。"""
    if _looks_like_revision_scratch(existing) or _is_corrupted_artifact_content(existing):
        return False
    if not existing or not existing.strip():
        return False
    if _looks_like_meta_summary(body):
        return True
    if _looks_like_formal_draft(existing):
        # 正式稿即便被启发式判为截断，也不应用短摘要覆盖
        if _artifact_substance_score(existing) >= max(800, _artifact_substance_score(body)):
            return True
    return False

def _write_artifact_if_missing(
    toolkit: WorkerToolkit,
    tool_root: str,
    rel: str,
    body: str,
    min_bytes: int = 150,
) -> bool:
    if not rel or not body or len(body) < min_bytes:
        return False
    if _is_corrupted_artifact_content(body) or _looks_like_meta_summary(body) or _looks_like_revision_scratch(body):
        return False
    existing = _read_artifact_content(tool_root, rel)
    if _should_preserve_existing_artifact(existing, body):
        return False
    if _artifact_on_disk_ok(tool_root, rel, min_bytes):
        return False
    # 无现稿时允许截断正文先落盘
    if _looks_truncated_markdown(body) and existing:
        return False
    if _looks_truncated_markdown(body) and not existing and len(body) < 400:
        return False
    try:
        raw = toolkit.write_file(rel, body)
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False
    return bool(data.get("success"))

def _force_write_artifact(
    toolkit: WorkerToolkit,
    rel: str,
    body: str,
    min_bytes: int = 150,
    *,
    tool_root: str | None = None,
    bypass_preserve: bool = False,
    allow_truncated: bool = False,
) -> bool:
    """覆盖写入落盘产物（用于子 Agent 未调用 write_file 时的强制回写）。"""
    if not rel or not body or len(body) < min_bytes:
        return False
    if _is_corrupted_artifact_content(body) or _looks_like_meta_summary(body) or _looks_like_revision_scratch(body):
        return False
    root = tool_root or getattr(toolkit, "tool_root", None) or getattr(toolkit, "write_root", "")
    existing = ""
    if root:
        existing = _read_artifact_content(root, rel)
        if not existing:
            existing = _read_artifact_content(getattr(toolkit, "write_root", root), rel)
    # 无现稿时：残缺正文仍优于空文件（允许截断落盘，后续重试续写）
    truncated = _looks_truncated_markdown(body)
    if truncated and not allow_truncated and existing and _looks_like_formal_draft(existing):
        return False
    if truncated and not allow_truncated and not existing and len(body) < 400:
        return False
    if root and not bypass_preserve:
        if _should_preserve_existing_artifact(existing, body):
            return False
    try:
        raw = toolkit.write_file(rel, body, mode="w")
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False
    return bool(data.get("success"))

def _worker_wrote_target(agent: "SubAgent", rel: str) -> bool:
    if not rel:
        return bool(agent._written_file_paths)
    rel_norm = rel.replace("\\", "/").lstrip("./")
    for written in agent._written_file_paths:
        w = str(written).replace("\\", "/").lstrip("./")
        if w == rel_norm or w.endswith("/" + rel_norm) or rel_norm.endswith("/" + w):
            return True
        if os.path.basename(w) == os.path.basename(rel_norm):
            return True
    return False

def _ensure_step_artifacts(
    workspace_dir: str, tool_root: str, step: PlanStep, output: str,
) -> list[str]:
    """子 Agent 未落盘时，从产出正文回写到声明/默认路径。

    多工作者步骤：仅将各工作者段落回写到其专属路径，禁止用整步合并产出的
    第一段 markdown 批量覆盖其他工作者的落盘文件。
    """
    toolkit = WorkerToolkit(tool_root, write_root=workspace_dir)
    saved: list[str] = []
    worker_segments = _split_worker_outputs(output)

    if not worker_segments:
        body = _extract_markdown_deliverable(output)
        if not body or _is_worker_output_failed(output):
            return []
        for rel in _artifact_paths_for_step(step, output, workspace_dir):
            if _write_artifact_if_missing(toolkit, tool_root, rel, body):
                saved.append(rel)
        return saved

    worker_count = max(idx for idx, _ in worker_segments) + 1
    per_worker_bodies: dict[int, str] = {}
    for idx, segment in worker_segments:
        if _is_worker_output_failed(segment):
            continue
        body = _extract_markdown_deliverable(segment)
        if body and len(body) >= 150:
            per_worker_bodies[idx] = body

    for idx, body in sorted(per_worker_bodies.items()):
        rel = _worker_artifact_rel_path(step, idx, worker_count)
        if _write_artifact_if_missing(toolkit, tool_root, rel, body):
            saved.append(rel)

    default = _default_output_path_for_step(step)
    worker_paths = [
        _worker_artifact_rel_path(step, i, worker_count) for i in range(worker_count)
    ]
    if default and worker_count > 1 and not _artifact_file_ready(tool_root, default):
        merged_parts: list[str] = []
        all_workers_ready = True
        for i in range(worker_count):
            rel = worker_paths[i]
            if _artifact_file_ready(tool_root, rel):
                part = _read_artifact_content(tool_root, rel)
            elif i in per_worker_bodies:
                part = per_worker_bodies[i]
            else:
                all_workers_ready = False
                break
            if part:
                merged_parts.append(part.strip())
        if all_workers_ready and merged_parts:
            merged = "\n\n".join(merged_parts)
            if _write_artifact_if_missing(toolkit, tool_root, default, merged):
                saved.append(default)

    return saved

def _read_workspace_artifacts(workspace_dir: str, step: PlanStep, output: str = "") -> str:
    """读取本步相关落盘文件，供 Judge 验收。"""
    rel_paths = _workspace_artifact_paths(workspace_dir, step, output)
    parts: list[str] = []
    for rel in rel_paths:
        fname = os.path.basename(rel)
        path = os.path.join(workspace_dir, fname)
        if not os.path.isfile(path):
            path = os.path.join(os.path.dirname(workspace_dir), rel.split("/", 1)[-1])
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read().strip()
        except OSError:
            continue
        if content:
            parts.append(f"### 已写入的文件: {fname}\n{content}")
    return "\n\n".join(parts)

def _build_judge_output(worker_output: str, workspace_dir: str, step: PlanStep) -> str:
    """落盘文件是唯一验收对象，避免回复回显造成章节重复。"""
    artifacts = _read_workspace_artifacts(workspace_dir, step, worker_output)
    if artifacts:
        return artifacts
    if re.search(r"落盘|write_file|已写入", worker_output) and not artifacts:
        return (
            f"{worker_output}\n\n"
            "## 文件写入状态\n"
            "⚠️ 产出声称已写入文件，但工作区里找不到对应的 .md 文件，视为未完成写入。"
        )
    return worker_output

def _artifact_integrity_checks(
    workspace_dir: str, step: PlanStep, output: str = "",
) -> list[str]:
    """检查已落盘文件是否损坏、截断或缺少本步骤要求的完整结构。"""
    issues: list[str] = []
    tool_root = workspace_dir
    for rel in _artifact_paths_for_step(step, output, workspace_dir):
        content = _read_artifact_content(tool_root, rel)
        if not content:
            continue
        if _is_corrupted_artifact_content(content):
            issues.append(f"{rel} 写入的内容里混入了工具调用标记，不是有效的 Markdown")
        elif _looks_like_revision_scratch(content):
            issues.append(f"{rel} 混入了修改说明/精简对照，不是最终正文；请一次性输出完整终稿")
        elif _looks_truncated_markdown(content):
            issues.append(f"{rel} 写入的内容疑似被截断，请一次性输出完整正文，框架会覆盖写入")
        if _is_story_planning_step(step):
            clean = _strip_workspace_artifact_wrappers(content)
            if clean != content.strip():
                issues.append(
                    f"{rel} 混入了「已写入的文件」外壳或重复嵌套前缀，请只保留一份 Story Plan 正文"
                )
            raw_arcs = re.findall(
                r"^#{1,4}\s*[^\n]*?E(\d+)\s*[-–—]\s*E?(\d+)\b[^\n]*故事弧",
                clean,
                re.M | re.I,
            )
            if len(raw_arcs) > len(set((int(a), int(b)) for a, b in raw_arcs)):
                issues.append(
                    f"{rel} 同一十集故事弧出现多份（疑似 mode=a 叠稿），请整篇覆盖为唯一一版"
                )
            if clean.count("# WA") > 1 or len(re.findall(r"^#\s+.+\n", clean, re.M)) > 1:
                # 多个一级标题通常意味着多份全文被追加
                h1s = re.findall(r"^#\s+.+$", clean, re.M)
                if len(h1s) > 1:
                    issues.append(
                        f"{rel} 出现多个一级标题（{len(h1s)} 个），疑似多份 Story Plan 追加，请只保留一份"
                    )
        if _is_outline_batch_step(step):
            expected = _parse_episode_range_from_text(_step_text(step))
            target = min(8, expected[1] - expected[0] + 1) if expected else 8
            actual = _outline_narrative_paragraph_count(content)
            if actual < target:
                issues.append(
                    f"{rel} 只有 {actual} 个有效连续叙事段，疑似截断（完整性下限 {target} 段，"
                    f"质量要求见批次大纲的 {OUTLINE_PARA_MIN} 段指标）；"
                    "每段须包含动作、回应、状态变化和段尾未决钩子"
                )
        elif _is_story_planning_step(step):
            expected = _parse_episode_range_from_text(_step_text(step))
            expected_start = expected[0] if expected else 1
            bad_start = _story_plan_wrong_start_reason(content, expected_start)
            if bad_start:
                issues.append(f"{rel} {bad_start}")
            bad_order = _story_plan_arc_order_reason(content)
            if bad_order:
                issues.append(f"{rel} {bad_order}")
            episode_end = expected[1] if expected else 0
            for cov in _story_plan_coverage_issues(content, episode_end):
                issues.append(f"{rel} {cov}")
    return issues

def _artifact_save_checks(
    output: str, workspace_dir: str, step: PlanStep,
) -> list[str]:
    """检查是否声称落盘但工作区无文件。"""
    issues: list[str] = []
    claims_save = bool(re.search(r"落盘|write_file|已写入|已保存", output))
    tool_ok = "write_file 成功" in output or "【write_file 成功】" in output
    artifacts = _read_workspace_artifacts(workspace_dir, step, output)
    default = _default_output_path_for_step(step)
    needs_file = bool(default) or claims_save
    if needs_file and not artifacts and (claims_save or not tool_ok):
        if claims_save and not tool_ok:
            issues.append("回复声称已写入文件，但没有成功调用 write_file，工作区里也没有对应文件")
        elif default and not artifacts:
            issues.append(f"本步须把产出写入 {default}，但工作区里没有找到对应文件")
    issues.extend(_artifact_integrity_checks(workspace_dir, step, output))
    return issues

def _extract_story_phase_contracts(text: str) -> list[tuple[int, int, str]]:
    """Read explicit episode-range contracts from user prose or a marked constraint block."""
    marker = re.search(r"分阶段叙事硬约束\s*\n", text)
    tail = text[marker.end():] if marker else text
    tail = re.split(r"\n(?:人物小传|角色小传|世界观设定)\s*\n", tail, maxsplit=1)[0]
    contracts: list[tuple[int, int, str]] = []
    pattern = (
        r"(?:^|[\n；;。])\s*(?:[-*]\s*)?E?(\d+)\s*[-–—]\s*E?(\d+)\s*集?"
        r"\s*[：:]?\s*([\s\S]*?)"
        r"(?=(?:[\n；;。])\s*(?:[-*]\s*)?E?\d+\s*[-–—]\s*E?\d+\s*集?|$)"
    )
    for m in re.finditer(pattern, tail, re.M):
        start, end = int(m.group(1)), int(m.group(2))
        if start <= end:
            contracts.append((start, end, m.group(3).strip()))
    return contracts

def _phase_contract_for_range(
    text: str, ep_range: tuple[int, int],
) -> str:
    """Return the user contract governing a generated ten-episode batch.

    Users often write boundary-style phases such as ``20-30`` and ``30-50``;
    generated batches remain ``21-30``, ``31-40`` and ``41-50``.  Prefer an
    exact match, then accept the contract that fully covers the batch.
    """
    contracts = _extract_story_phase_contracts(text)
    for start, end, contract in contracts:
        if (start, end) == ep_range:
            return contract
    batch_start, batch_end = ep_range
    for start, end, contract in contracts:
        if start <= batch_start and end >= batch_end:
            return contract
    return ""

def _extract_story_arc_block(output: str, start: int, end: int) -> str:
    """Extract one arc headed like ``## E1-E10 故事弧`` / ``### ## E1-E10 故事弧``.

    在下一个十集弧标题（任意 # 级）或 ``## `` 大节标题处截断；
    不把普通 ``### 主线`` 等小节误当成下一块。
    """
    heading = re.search(
        rf"^#{{1,4}}\s*[^\n]*?E{start}\s*[-–—]\s*E{end}[^\n]*$",
        output,
        re.M | re.I,
    )
    if not heading:
        return ""
    rest = output[heading.end():]
    next_arc = re.search(
        r"^#{1,4}\s*[^\n]*?E\d+\s*[-–—]\s*E\d+[^\n]*$",
        rest,
        re.M | re.I,
    )
    next_h2 = re.search(r"^##(?!#)\s+\S+", rest, re.M)
    cut_candidates = [m.start() for m in (next_arc, next_h2) if m]
    block_end = heading.end() + min(cut_candidates) if cut_candidates else len(output)
    return output[heading.start():block_end].strip()

def _story_plan_slice_for_range(story_plan: str, start: int, end: int) -> str:
    """大纲步骤只注入当前十集弧相关片段，不喂全本 story_plan。"""
    parts: list[str] = []
    # 边界表中含本批区间的表格行（以 | 开头，避免误收故事弧标题）
    table_lines = [
        line for line in story_plan.splitlines()
        if line.lstrip().startswith("|")
        and re.search(rf"E{start}\s*[-–—]\s*E{end}", line, re.I)
    ]
    if table_lines:
        parts.append("## 本批阶段边界（摘自边界表）\n" + "\n".join(table_lines))
    arc = _extract_story_arc_block(story_plan, start, end)
    if arc:
        parts.append(arc)
    # 工序规划里起止区间与本批有交集的条目（止于下一条工序或 ## 大节，避免吞掉后续故事弧）
    process_chunks: list[str] = []
    for match in re.finditer(
        r"(?ms)^\s*\d+\.\s*\*\*[^\n]+\*\*.*?(?=^\s*\d+\.\s*\*\*|^##(?!#)\s+|\Z)",
        story_plan,
    ):
        chunk = match.group(0).strip()
        range_hit = re.search(
            r"起止区间[^\d\n]{0,12}E?\s*(\d+)\s*[-–—]\s*E?\s*(\d+)",
            chunk,
        )
        if not range_hit:
            continue
        proc_start, proc_end = int(range_hit.group(1)), int(range_hit.group(2))
        if proc_end < start or proc_start > end:
            continue
        process_chunks.append(chunk)
    if process_chunks:
        parts.append("## 本批相关工序规划\n\n" + "\n\n".join(process_chunks))
    return "\n\n".join(parts).strip()

def _outline_body_paragraphs(text: str) -> list[str]:
    """提取批次大纲的正文叙事段，跳过标题、感情阶段标注等列表行与字段行。"""
    paras: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "*", "-", "【", ">", "|", "```")):
            continue
        if _count_cjk_chars(stripped) < 20:
            continue
        paras.append(stripped)
    return paras


def _outline_batch_fidelity_checks(
    output: str,
    step: PlanStep,
    user_constraints: str = "",
) -> list[str]:
    """批次大纲内容边界检查；马甲边界交给 Judge 语义验收，不做易误判的正则硬卡。"""
    ep_range = _parse_episode_range_from_text(_step_text(step))
    if not ep_range:
        return ["批次大纲步骤缺少集数范围"]
    start, end = ep_range
    issues: list[str] = []
    chars = _count_cjk_chars(output)
    if chars < OUTLINE_WORDS_MIN:
        issues.append(
            f"批次大纲 E{start}-E{end} 仅 {chars} 字，须至少 {OUTLINE_WORDS_MIN} 字；"
            "请补写有效事件（行动/信息/资源/阻碍/结果），禁止注水凑字"
        )
    paras = _outline_body_paragraphs(output)
    if len(paras) < OUTLINE_PARA_MIN:
        issues.append(
            f"批次大纲 E{start}-E{end} 仅 {len(paras)} 个正文自然段，须至少 {OUTLINE_PARA_MIN} 段；"
            "请按「一段一件事」补写互不相同的事件，不要把已有事件写得更长"
        )
    long_paras = [
        idx for idx, para in enumerate(paras, 1)
        if _count_cjk_chars(para) > OUTLINE_PARA_CHARS_MAX
    ]
    if long_paras:
        shown = "、".join(str(i) for i in long_paras[:8])
        issues.append(
            f"批次大纲 E{start}-E{end} 第 {shown} 段超过 {OUTLINE_PARA_CHARS_MAX} 字，"
            "属于把单个事件铺陈拉长；请删去动作分解、心理铺垫、背景交代与表情气氛，"
            "或拆成各自带结果的不同事件"
        )
    contract = _phase_contract_for_range(user_constraints, ep_range)
    if contract and not _texts_share_story_terms(contract, output):
        issues.append(f"批次大纲 E{start}-E{end} 偏离用户指定阶段内容")
    return issues

def _char_ngrams(text: str, n: int = 4) -> set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}

def _texts_share_story_terms(left: str, right: str) -> bool:
    tokens = set(re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z0-9_]{3,}", left))
    tokens -= _PLOT_STOPWORDS
    if not tokens:
        return False
    hits = sum(1 for token in tokens if token in right)
    return hits >= min(2, max(1, len(tokens) // 3))

def _programmatic_fidelity_check(
    output: str,
    step: PlanStep,
    source_files: dict[str, str],
    worldview_file: str = DEFAULT_WORLDVIEW_FILE,
    workspace_dir: str = "",
    user_constraints: str = "",
) -> list[str]:
    """客观项快速检查（占位、落盘等）；语义对齐交给 Judge。"""
    issues: list[str] = []
    if workspace_dir:
        issues.extend(_artifact_save_checks(output, workspace_dir, step))

    if _is_outline_batch_step(step):
        issues.extend(
            _outline_batch_fidelity_checks(
                output,
                step,
                user_constraints=user_constraints,
            )
        )

    # 反转/钩子质量仍交由 Judge；正文句数与反转字段格式做程序化硬卡，不卡字数。
    if _is_episode_step(step):
        ep_range = _parse_episode_range_from_text(_step_text(step))
        if ep_range:
            for ep in range(ep_range[0], ep_range[1] + 1):
                block = _extract_episode_block(output, ep)
                if block:
                    issues.extend(_episode_body_pacing_issues(block, ep))

    return issues

# region MainOrches
class MainOrchestrator:
    """主 Agent：读计划表、派生子 Agent、调用判断 Agent、推进步骤。"""

    def __init__(
        self,
        worker_model: str = "gemini-3.1-pro-preview",
        outline_model: str = DEFAULT_OUTLINE_MODEL,
        division_model: str = DEFAULT_DIVISION_MODEL,
        episode_model: str = DEFAULT_EPISODE_MODEL,
        story_plan_model: str = DEFAULT_STORY_PLAN_MODEL,
        judge_model: str = "gemini-3.1-pro-preview",
        max_retries_per_step: int = 5,
        max_tool_calls_per_agent: int = 20,
        episode_count: int = DEFAULT_EPISODE_COUNT,
        skill_dir: str = DEFAULT_SKILL_DIR,
        story_type: Any = None,
        knowledge_model: str = DEFAULT_KNOWLEDGE_RETRIEVER_MODEL,
        llm_call: LLMCall = code_lab,
    ):
        if episode_count < 1:
            raise ValueError("episode_count 必须大于 0")
        if max_retries_per_step < 1:
            raise ValueError("max_retries_per_step 必须大于 0")
        if max_tool_calls_per_agent < 1:
            raise ValueError("max_tool_calls_per_agent 必须大于 0")
        self.plan_store_dir = os.path.realpath(PLAN_STORE_DIR)
        self.agent_workspace_dir = os.path.realpath(AGENT_WORKSPACE_DIR)
        self.tool_root = os.path.realpath(FRAMEWORK2_ROOT)
        os.makedirs(self.plan_store_dir, exist_ok=True)
        os.makedirs(self.agent_workspace_dir, exist_ok=True)
        self.store = PlanStore(self.plan_store_dir)
        self.llm_call = llm_call
        self.judge = JudgeAgent(model=judge_model, llm_call=llm_call)
        self.creative_dimension_judges = {
            spec.key: CreativeDimensionJudgeAgent(
                spec, model=judge_model, llm_call=llm_call
            )
            for spec in CREATIVE_REVIEW_SPECS
        }
        self.episode_dimension_judges = [
            EpisodeDimensionJudgeAgent(spec, model=judge_model, llm_call=llm_call)
            for spec in EPISODE_JUDGE_SPECS
        ]
        self.worker_model = worker_model
        self.outline_model = outline_model
        self.division_model = division_model
        self.episode_model = episode_model
        self.story_plan_model = story_plan_model
        self.skill_registry = StorySkillRegistry(skill_dir)
        self.requested_story_types = _parse_story_types(story_type)
        self.max_tool_calls = max_tool_calls_per_agent
        self.max_retries = max_retries_per_step
        self.worldview_file = DEFAULT_WORLDVIEW_FILE
        self.episode_count = episode_count
        self.knowledge_retriever = KnowledgeRetriever(model=knowledge_model)
        self.relationship_event_retriever = RelationshipEventRetriever(skill_dir=skill_dir)

    def _log(self, msg: str) -> None:
        logger.info("[MainAgent] %s", msg)

    def _read_local_file(self, rel_path: str, max_chars: int = 80000) -> str:
        path = os.path.realpath(os.path.join(self.tool_root, rel_path))
        if path != self.tool_root and not path.startswith(self.tool_root + os.sep):
            raise ValueError(f"源文件路径超出 tool_root: {rel_path}")
        if not os.path.isfile(path):
            self._log(f"警告：源文件不存在 {rel_path}")
            return ""
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n\n...[已截断，原文共 {len(content)} 字符]"
        return content

    def _attach_fixed_skills_and_knowledge(self, plan: Plan) -> None:
        """Load current fixed writing skills; template edits must also affect resumed plans."""
        for attr, name in (
            ("reversal_skill_content", DEFAULT_REVERSAL_SKILL_FILE),
            ("hook_skill_content", DEFAULT_HOOK_SKILL_FILE),
        ):
            content = self._read_local_file(name)
            if not content.strip():
                raise FileNotFoundError(f"缺少必需写作 Skill：{os.path.join(self.tool_root, name)}")
            previous = getattr(plan, attr)
            setattr(plan, attr, content)
            if previous and previous != content:
                self._log(f"检测到写作 Skill 模板更新，已刷新计划快照：{name}")
        if "甜宠" in plan.story_types and plan.hook_skill_content:
            overlay = SWEET_ROMANCE_HOOK_RULES.strip()
            if overlay and overlay not in plan.hook_skill_content:
                plan.hook_skill_content = (
                    plan.hook_skill_content.rstrip() + "\n\n" + overlay + "\n"
                )
                self._log("已为甜宠题材叠加关系填充钩子规则")
        if not plan.knowledge_context:
            worldview = plan.source_files.get(self.worldview_file, "")
            context = self.knowledge_retriever.retrieve(worldview)
            plan.knowledge_context = context# 装上了知识库内容
            print(f"context: {context}")
            self._log(f"Knowledge QA 完成：知识包 {len(context)} 字")

    def _preinject_relationship_events(self, plan: Plan, step: PlanStep) -> dict[str, str]:
        """Inject sweet-romance event RAG for Expansion / Story Plan / Outline."""
        if "甜宠" not in plan.story_types:
            return {}
        if not (
            _is_story_enrichment_step(step)
            or _is_story_planning_step(step)
            or _is_outline_batch_step(step)
        ):
            return {}

        context_text = ""
        if _is_story_enrichment_step(step) or _is_story_planning_step(step):
            # Expansion / Story Plan：用 bible 解析感情阶段；planning 按阶段分桶各抽 N 条。
            # character_bible 读全文，避免感情阶段推进表被 12k 截断漏掉确认/深情。
            parts: list[str] = []
            char_path = os.path.join(self.agent_workspace_dir, "character_bible.md")
            if os.path.isfile(char_path):
                try:
                    with open(char_path, encoding="utf-8") as f:
                        parts.append(f.read())
                except OSError:
                    pass
            world_path = os.path.join(self.agent_workspace_dir, "world_bible.md")
            if os.path.isfile(world_path) and _is_story_enrichment_step(step):
                try:
                    with open(world_path, encoding="utf-8") as f:
                        parts.append(f.read()[:12000])
                except OSError:
                    pass
            context_text = "\n".join(parts)
        elif _is_outline_batch_step(step):
            ep_range = _parse_episode_range_from_text(_step_text(step))
            story_path = os.path.join(self.agent_workspace_dir, "story_plan.md")
            if ep_range and os.path.isfile(story_path):
                try:
                    with open(story_path, encoding="utf-8") as f:
                        story_plan = f.read()
                    context_text = _story_plan_slice_for_range(
                        story_plan, ep_range[0], ep_range[1]
                    )
                except OSError:
                    context_text = ""

        rag_pack = self.relationship_event_retriever.retrieve_for_step(
            step=step,
            plan_id=plan.plan_id,
            context_text=context_text,
        )
        # 落盘便于对照：当前步骤注入了什么 RAG 素材。
        ep_range = _parse_episode_range_from_text(_step_text(step))
        range_label = (
            f"E{ep_range[0]}-E{ep_range[1]}" if ep_range else "全剧"
        )
        disk_body = (
            f"<!-- step={step.step_type} id={step.id} range={range_label} "
            f"plan={plan.plan_id} -->\n"
            f"{rag_pack.strip()}\n"
        )
        disk_path = os.path.join(
            self.agent_workspace_dir, "retrieval_relationship_events.md"
        )
        try:
            os.makedirs(self.agent_workspace_dir, exist_ok=True)
            with open(disk_path, "w", encoding="utf-8") as f:
                f.write(disk_body)
            self._log(
                f"甜宠关系事件 RAG 已注入 {step.step_type}："
                f"{len(rag_pack)} 字，已写入 agent_workspace/retrieval_relationship_events.md"
            )
        except OSError as exc:
            self._log(
                f"甜宠关系事件 RAG 已注入 {step.step_type}："
                f"{len(rag_pack)} 字，但落盘失败：{type(exc).__name__}"
            )
        return {
            "retrieval/relationship_events.md": rag_pack,
            "agent_workspace/retrieval_relationship_events.md": disk_body,
        }

    def _refresh_step_templates(self, plan: Plan) -> None:
        """步骤描述/验收标准跟代码走，避免 resume 仍用旧模板（如「不生成逐集」）。"""
        fresh = build_drama_plan(
            plan_id="__template__",
            input_content=plan.input_content or "",
            episode_count=self.episode_count,
            outline_model=self.outline_model,
            division_model=self.division_model,
            episode_model=self.episode_model,
            story_plan_model=self.story_plan_model,
        )
        fresh_by_key: dict[tuple[str, tuple[int, int] | None], PlanStep] = {}
        for step in fresh.steps:
            ep = _parse_episode_range_from_text(_step_text(step))
            fresh_by_key[(step.step_type, ep)] = step
        for step in plan.steps:
            match = fresh_by_key.get(
                (step.step_type, _parse_episode_range_from_text(_step_text(step)))
            )
            if match is None:
                continue
            if (
                step.description == match.description
                and step.success_criteria == match.success_criteria
            ):
                continue
            self._log(f"检测到步骤模板更新，已刷新：{step.name}")
            step.description = match.description
            step.success_criteria = match.success_criteria
            step.subtasks = []

    def _attach_story_skill(self, plan: Plan) -> None:
        """Select once and persist all story skills so resume runs are deterministic."""
        if plan.skill_contents:
            if (
                self.requested_story_types
                and self.requested_story_types != plan.story_types
            ):
                raise ValueError(
                    f"恢复计划已固定 story_type={'、'.join(plan.story_types)}，"
                    f"不能改为 {'、'.join(self.requested_story_types)}"
                )
            self._log(f"沿用计划中的故事类型 skill：{'、'.join(plan.story_types)}")
            refreshed: list[str] = []
            paths = plan.skill_source_paths or []
            for i, previous in enumerate(plan.skill_contents):
                path = paths[i] if i < len(paths) else ""
                content = ""
                if path and os.path.isfile(path):
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            content = f.read()
                    except OSError:
                        content = ""
                if content.strip():
                    if previous != content:
                        self._log(
                            f"检测到故事类型 skill 更新，已刷新：{os.path.basename(path)}"
                        )
                    refreshed.append(content)
                else:
                    refreshed.append(previous)
            plan.skill_contents = refreshed
            return
        if not self.requested_story_types:
            self._log("未指定 --story-type，跳过故事类型 skill")
            return

        skills = self.skill_registry.select_many(self.requested_story_types)
        if not skills:
            self._log("未加载到故事类型 skill；继续使用通用规则")
            return
        plan.story_types = [skill.story_type for skill in skills]
        plan.skill_files = [skill.file_name for skill in skills]
        plan.skill_source_paths = [skill.source_path for skill in skills]
        plan.skill_contents = [skill.content for skill in skills]
        self._log(
            "已选择故事类型 skill："
            + "、".join(
                f"{skill.story_type}（{skill.source_path}）" for skill in skills
            )
        )

    def _resolve_step_model(self, step: PlanStep) -> str:
        """按 step_type 回退到当前进程配置的默认模型。"""
        by_type = {
            "world_enrichment": self.story_plan_model,
            "character_enrichment": self.story_plan_model,
            "story_enrichment": self.story_plan_model,
            "story_planning": self.story_plan_model,
            "outline_batch": self.outline_model,
            "continuity_memory": self.outline_model,
            "episode_division": self.division_model,
            "episode_writing": self.episode_model,
        }
        return by_type.get(step.step_type, self.worker_model)

    def _enrich_plan_subtasks(self, plan: Plan) -> None:
        """为每步补全 model；subtasks 为空时补上。"""
        for step in plan.steps:
            step.model = self._resolve_step_model(step)
            if not step.subtasks:
                path = _default_output_path_for_step(step)
                text = step.description
                if path:
                    text += f" 直接输出正文，框架会写入 `{path}`。"
                step.subtasks = [text]

    def _resolve_worker_subtask(self, step: PlanStep, agent_index: int) -> str:
        if 0 <= agent_index < len(step.subtasks):
            return step.subtasks[agent_index]
        return step.description

    def _spawn_sub_agents(
        self,
        step: PlanStep,
        plan: Plan,
    ) -> list[SubAgent]:
        count = max(1, min(step.agent_count, 3))
        agents = []
        for i in range(count):
            role = f"步骤「{step.name}」工作者 {i + 1}/{count}"
            step_model = self._resolve_step_model(step) # 当前阶段的模型是什么
            allowed = _allowed_files_for_worker(step, i, count)# 要预先加载世界观吗
            agent = SubAgent(
                agent_id=f"{step.id}_{i}_{uuid.uuid4().hex[:6]}",
                role_hint=role,
                model=step_model,
                tool_root=self.tool_root,
                write_root=self.agent_workspace_dir,
                blocked_paths=[self.plan_store_dir],
                max_tool_calls=self.max_tool_calls,
                allowed_read_files=allowed,
                require_write_file=_step_requires_write_file(step),# 写的文件
                required_write_path=_worker_artifact_rel_path(step, i, count) or "",#写的路径
                artifact_kind=step.step_type,
                expected_episode_range=(
                    (1, self.episode_count)
                    if _is_story_planning_step(step)
                    else _parse_episode_range_from_text(_step_text(step))
                ),
                temperature=_worker_temperature_for_step(step),#温度
                system_instructions=_build_creative_system_instructions(plan, step), # 按照不同的阶段来输入system prompt
            )

            preinject = _preinject_files_for_worker(step, i, count, plan.source_files)# 判断要不要世界段
            preinject.update(_preinject_story_skill(plan, step))# 包装一下skill模板
            preinject.update(_preinject_story_context(plan, step, self.agent_workspace_dir))# 总之就是加载之前阶段的内容
            preinject.update(self._preinject_relationship_events(plan, step))

            if _is_outline_batch_step(step):# 如果是outline阶段
                # 只注入最新累计 continuity + story_plan 
                preinject.update(_preinject_prior_continuity_for_outline(step, self.agent_workspace_dir))
                # 获得集数最大的连续性记忆

            if _is_continuity_memory_step(step):
                preinject.update(_preinject_outline_for_division(step, self.agent_workspace_dir))# 对应的outline的集数
                preinject.update(_preinject_prior_continuity_for_outline(step, self.agent_workspace_dir))
                # 获得集数最大的连续性记忆

            if _is_episode_division_step(step):
                preinject.update(_preinject_outline_for_division(step, self.agent_workspace_dir))# 对应的outline的集数
                preinject.update(_preinject_prior_continuity_for_outline(step, self.agent_workspace_dir))# 获得集数最大的连续性记忆

            if _is_episode_step(step):
                preinject.update(_preinject_outline_for_episode_writing(step, self.agent_workspace_dir))# 对应的outline的集数
                preinject.update(_preinject_division_for_episode_writing(step, self.agent_workspace_dir))# 对应的division的集数
                preinject.update(_preinject_prior_continuity_for_outline(step, self.agent_workspace_dir))# 获得集数最大的连续性记忆

            for path, content in preinject.items():
                agent._file_cache[path] = content
            if preinject:
                self._log(f"  工作者 {i + 1} 预加载文件: {', '.join(preinject.keys())}")
            agents.append(agent)
        models_used = {self._resolve_step_model(step)}
        self._log(
            f"步骤 {step.id} 创建 {count} 个子 Agent，模型: {', '.join(sorted(models_used))}"
        )
        return agents


# region _build_worker_prompt
    def _build_worker_prompt(
        self,
        plan: Plan,
        step: PlanStep,
        agent_index: int,
        total: int,
        is_retry: bool = False,
    ) -> str:
        subtask = self._resolve_worker_subtask(step, agent_index)
        skill_block = ""
        if plan.skill_contents and _uses_story_skill(step):
            skill_paths = "、".join(f"`skills/{name}`" for name in plan.skill_files)
            story_types_label = "、".join(plan.story_types)
            header = f"\n## 故事类型 Skill：{story_types_label}\n- {skill_paths} 的**题材机制、因果链、能力边界、保真规则**必须执行。\n"
            if _is_story_enrichment_step(step) or _is_character_enrichment_step(step) or _is_story_planning_step(step):
                skill_block = header + "- 世界观只提供大方向的锚点，本步骤负责在自己的职责范围内细化；世界扩展负责规则与组织压力，人物扩展负责个人线，故事扩展负责事件候选，Story Plan 负责安排全剧的剧情线。\n- 不得因世界观未写具体数字，就在忠实边界中声明「后续禁止写具体数额」。\n- 仍不得新增世界观未出现的人物、核心机制或关键道具；不得照搬 skill 中的 `<events>`、JSON 或“只生成一条故事线”等输出要求。\n"
            else:
                skill_block = header + "- 优先级：当前步骤的目标、输入事实、集数边界和输出格式 > 类型 skill 中自带的任务/输出壳。\n- 不得照搬 skill 中的 `<events>`、JSON 或“只生成一条故事线”等输出要求；它们仅属于 skill 原任务模板。\n- skill 不能成为新增设定的依据；只有世界观/输入大纲已经出现的角色、能力、道具和事实才可写入。\n"

        episode_block = ""
        has_apprenticeship = _plan_has_apprenticeship(plan)
        default_path = _default_output_path_for_step(step)
        path_line = f"\n- **路径**：`{default_path}`" if default_path else ""
        if _is_world_enrichment_step(step):
            episode_block = f"\n{_world_bible_rules(has_apprenticeship)}\n"
        elif _is_story_enrichment_step(step):
            episode_block = f"\n{_story_expansion_rules(has_apprenticeship, self.episode_count)}\n"
        elif _is_character_enrichment_step(step):
            episode_block = f"\n{_character_bible_rules(has_apprenticeship)}\n"
        elif _is_story_planning_step(step):
            episode_block = f"\n{_story_plan_rules(has_apprenticeship)}\n"
        elif _is_continuity_memory_step(step):
            episode_block = f"\n{CONTINUITY_MEMORY_RULES}\n"
        elif _is_outline_batch_step(step):
            outline_rules = _batch_outline_rules(has_apprenticeship)
            episode_block = f"\n{outline_rules}{path_line}\n"
        elif _is_episode_division_step(step):
            episode_block = f"\n{EPISODE_DIVISION_RULES}{path_line}\n"
        elif _is_episode_step(step):
            episode_rules = EPISODE_WRITE_RULES.format(sent_min=EPISODE_BODY_SENTENCES_MIN, sent_max=EPISODE_BODY_SENTENCES_MAX, beats_min=EPISODE_ATOMIC_BEATS_MIN, state_min=EPISODE_STATE_CHANGES_MIN)
            episode_block = f"\n{episode_rules}{path_line}\n"

        step_header = f"## 当前步骤{'（重试，请根据反馈改进上轮产出）' if is_retry else ''}\n- 名称：{step.name}\n- 描述：{step.description}\n- 验收标准：{step.success_criteria}\n- **你的子任务**：{subtask}"

        if is_retry:
            path_hint = f"`{default_path}`" if default_path else "验收标准指定路径"
            retry_note = f"\n## 重试模式：按反馈修订\n- 上轮未通过验收。\n- **本轮一次性输出修订后的完整终稿**，框架会整篇覆盖写入 {path_hint}。\n- 不要调用 write_file / read_file / list_directory；参考文件已预加载。\n- 不要分批、不要续写、不要输出修改说明或对照稿。\n- 只改反馈指出的问题，其余保持原意，但必须整篇重交。\n"
            return render_prompt(
    "system/worker_retry_wrapper.md",
    STEP_HEADER=step_header,
    RETRY_NOTE=retry_note,
    FIDELITY_RULES=FIDELITY_RULES,
    SKILL_BLOCK=skill_block,
    EPISODE_BLOCK=episode_block,
)

        if _worker_uses_disk_artifacts_only(step):
            prior_section = ""
        else:
            prior_results = [f"### 步骤{s.id}「{s.name}」产出\n{s.result}" for s in plan.steps[: plan.current_step_index] if s.result]
            prior_block = "\n\n".join(prior_results) if prior_results else "（这是第一步，无前置产出）"
            prior_section = f"\n\n## 前置步骤产出\n{prior_block}\n"
        worker_note = f"\n你是 {total} 个隔离工作者之一（编号 {agent_index + 1}），只完成下方「你的子任务」**，不要承担其他工作者的职责。" if total > 1 else ""
        return render_prompt(
    "system/worker_initial_wrapper.md",
    PLAN_INPUT_CONTENT=plan.input_content,
    PRIOR_SECTION=prior_section,
    SKILL_BLOCK=skill_block,
    STEP_HEADER=step_header,
    WORKER_NOTE=worker_note,
    FIDELITY_RULES=FIDELITY_RULES,
    EPISODE_BLOCK=episode_block,
)

# endregion


    def _run_workers(
        self, plan: Plan, step: PlanStep, feedback: str = "", agents: list[SubAgent] | None = None, is_retry: bool = False, retry_episodes: list[int] | None = None,
    ) -> str:
        if agents is None:# 如果还没有创建，就去创建
            agents = self._spawn_sub_agents(step, plan)

        outputs: list[str] = []
        use_point_patch = is_retry and bool(feedback.strip())# 如果是重试的并且反馈里面有东西

        for i, agent in enumerate(agents): # 遍历每个agent
            agent.point_patch_mode = False
            if use_point_patch and not _agent_needs_retry( 
                feedback, step, i, len(agents), explicit_eps=retry_episodes,
            ):
                rel = _worker_artifact_rel_path(step, i, len(agents)) #找到对应的文件路径
                kept = _read_artifact_content(self.tool_root, rel) # 读文件
                if kept:
                    self._log(f"  工作者 {i + 1} 本轮无需修订（保留 {rel}）")
                    outputs.append(f"【工作者 {i + 1}】（保留上轮已写入的文件内容，未改动）\n{kept}")
                    continue

            prior = ""
            patch_eps: list[int] = []
            will_point_patch = False
            saved_max_calls = agent.max_tool_calls
            if use_point_patch and _supports_multi_ep_point_patch(step): # 这个是用来点对点修改的
                patch_eps = _infer_retry_target_episodes( # 推断出目标集数
                    feedback, step, i, len(agents), explicit_eps=retry_episodes,
                )
                rel = _worker_artifact_rel_path(step, i, len(agents)) # 找到对应的文件路径
                existing = _read_artifact_content(self.tool_root, rel) # 读文件

                if existing and patch_eps: # 如果文件存在 并且有目标集数
                    will_point_patch = True
                    prior = _build_point_patch_retry_brief(rel, existing, patch_eps, feedback) # 构建点对点修订的摘要
                    agent.point_patch_mode = True
                    agent.max_tool_calls = min(saved_max_calls, 10) # 限制工具调用次数
                    self._log(
                        f"  工作者 {i + 1} 点对点修订: {rel} → "
                        f"E{','.join(str(e) for e in patch_eps)}"
                    )

            if is_retry and not will_point_patch and not prior:
                # 一次性重写：残稿/改稿说明不回灌；有落盘路径时也不把旧全文当对照
                sample = step.result or ""
                rel = _worker_artifact_rel_path(step, i, len(agents))
                latest = _read_artifact_content(self.tool_root, rel) if rel else ""
                sample = latest or sample
                if (
                    agent.required_write_path.strip()
                    or _looks_like_revision_scratch(sample)
                    or _is_corrupted_artifact_content(sample)
                ):
                    prior = ""
                else:
                    prior = step.result

            task = self._build_worker_prompt(
                plan, step, i, len(agents),
                is_retry=is_retry and not will_point_patch,
            )
            out = agent.run(
                task,
                prior_output=prior,
                feedback="" if will_point_patch else feedback,
            )
            agent.point_patch_mode = False
            agent.max_tool_calls = saved_max_calls
            if agent._file_cache:
                cache_note = "已加载文件: " + ", ".join(agent._file_cache.keys())
                self._log(f"  工作者 {i + 1} {cache_note}")

            if will_point_patch and patch_eps:
                rel = _worker_artifact_rel_path(step, i, len(agents))
                merged, ok = _apply_point_patch_to_artifact(
                    self.agent_workspace_dir, self.tool_root, rel, out, patch_eps,
                )
                if ok and merged:
                    self._log(f"  工作者 {i + 1} 已点对点合并落盘: {rel}")
                    out = merged
                else:
                    existing = _read_artifact_content(self.tool_root, rel)
                    if existing:
                        out = existing
                    self._log(
                        f"  工作者 {i + 1} 点对点修订未形成有效文件变更；"
                        "若 Judge 仍不通过，下轮改为整篇重写"
                    )
            elif agent.require_write_file:
                rel = agent.required_write_path or _worker_artifact_rel_path(
                    step, i, len(agents),
                )
                if rel and not _worker_wrote_target(agent, rel):
                    body = _extract_markdown_deliverable(out)
                    if body:
                        toolkit = WorkerToolkit(
                            self.tool_root, write_root=self.agent_workspace_dir,
                        )
                        if _force_write_artifact(
                            toolkit, rel, body, tool_root=self.tool_root,
                            allow_truncated=True,
                            # 重试本就该整篇覆盖；不再先删文件，这里必须绕过「保留更长旧稿」
                            bypass_preserve=is_retry,
                        ):
                            self._log(
                                f"  工作者 {i + 1} 未调用 write_file，"
                                f"主 Agent 已强制覆盖落盘: {rel}"
                            )
                            agent._file_cache[rel] = body
                        else:
                            self._log(
                                f"  工作者 {i + 1} 未调用 write_file，"
                                f"且无法从回复提取可落盘正文（目标 {rel}）"
                            )
                    else:
                        self._log(
                            f"  工作者 {i + 1} 未调用 write_file，"
                            f"回复中也无提取到正文（目标 {rel}）"
                        )

            self.store.save_step_output(plan.plan_id, step.id, out, agent.agent_id)
            outputs.append(f"【工作者 {i + 1}】\n{out}")

        if len(outputs) == 1:
            return outputs[0]
        return "\n\n".join(outputs)

    def _build_judge_source_context(self, plan: Plan, step: PlanStep) -> str:
        """为 Judge 组装需校验的源文件片段。"""
        parts: list[str] = []
        worldview = plan.source_files.get(self.worldview_file, "")
        if _is_world_enrichment_step(step):
            if worldview:
                parts.append(f"### {self.worldview_file}\n{worldview}")
            if plan.knowledge_context:
                parts.append(f"### Knowledge Retriever 产出\n{plan.knowledge_context}")
        elif _is_story_enrichment_step(step):
            if worldview:
                parts.append(f"### {self.worldview_file}\n{worldview}")
            for filename in ("world_bible.md", "character_bible.md"):
                path = os.path.join(self.agent_workspace_dir, filename)
                if os.path.isfile(path):
                    try:
                        with open(path, encoding="utf-8") as f:
                            parts.append(f"### {filename}\n{f.read()}")
                    except OSError:
                        pass
            if plan.knowledge_context:
                parts.append(f"### Knowledge Retriever 产出\n{plan.knowledge_context}")
        elif _is_character_enrichment_step(step):
            if worldview:
                parts.append(f"### {self.worldview_file}\n{worldview}")
            world_path = os.path.join(self.agent_workspace_dir, "world_bible.md")
            if os.path.isfile(world_path):
                try:
                    with open(world_path, encoding="utf-8") as f:
                        parts.append(f"### world_bible.md\n{f.read()}")
                except OSError:
                    pass
        elif _is_story_planning_step(step):
            if worldview:
                parts.append(f"### {self.worldview_file}\n{worldview}")
            for filename in ("world_bible.md", "story_expansion.md", "character_bible.md"):
                path = os.path.join(self.agent_workspace_dir, filename)
                if os.path.isfile(path):
                    try:
                        with open(path, encoding="utf-8") as f:
                            parts.append(f"### {filename}\n{f.read()}")
                    except OSError:
                        pass
            if plan.knowledge_context:
                parts.append(f"### Knowledge Retriever 产出\n{plan.knowledge_context}")
        elif _is_continuity_memory_step(step):
            ep_range = _parse_episode_range_from_text(_step_text(step))
            if ep_range:
                label = _ep_range_label(ep_range[0], ep_range[1])
                outline_path = os.path.join(self.agent_workspace_dir, f"outline_{label}.md")
                if os.path.isfile(outline_path):
                    try:
                        with open(outline_path, encoding="utf-8") as f:
                            parts.append(f"### 当前批次大纲 outline_{label}.md\n{f.read()}")
                    except OSError:
                        pass
            for fname, content in _prior_continuity_files_for_step(
                self.agent_workspace_dir, step
            ):
                parts.append(f"### 上一版连续性记忆 {fname}（累计快照）\n{content}")
        elif _is_outline_batch_step(step):
            story_path = os.path.join(self.agent_workspace_dir, "story_plan.md")
            if os.path.isfile(story_path):
                try:
                    with open(story_path, encoding="utf-8") as f:
                        story_plan = f.read()
                    ep_range = _parse_episode_range_from_text(_step_text(step))
                    sliced = (
                        _story_plan_slice_for_range(story_plan, ep_range[0], ep_range[1])
                        if ep_range
                        else ""
                    )
                    parts.append(
                        "### story_plan.md（本批弧段切片；以人物弧与阶段边界为准）\n"
                        + (sliced or story_plan)
                    )
                except OSError:
                    pass
            for fname, content in _prior_continuity_files_for_step(
                self.agent_workspace_dir, step
            ):
                parts.append(
                    f"### 最新连续性记忆 {fname}（累计快照；已完成事件不得重演为首次）\n{content}"
                )
        elif _is_episode_division_step(step):
            ep_range = _parse_episode_range_from_text(_step_text(step))
            if ep_range:
                label = _ep_range_label(ep_range[0], ep_range[1])
                outline_path = os.path.join(self.agent_workspace_dir, f"outline_{label}.md")
                if os.path.isfile(outline_path):
                    try:
                        with open(outline_path, encoding="utf-8") as f:
                            parts.append(f"### 批次大纲 outline_{label}.md\n{f.read()}")
                    except OSError:
                        pass
        elif _is_episode_step(step):
            parts.extend(
                _read_episode_judge_reference_files(
                    self.agent_workspace_dir,
                    step,
                    skill_files=plan.skill_files,
                    skill_contents=plan.skill_contents,
                    hook_skill_content=plan.hook_skill_content,
                    reversal_skill_content=plan.reversal_skill_content,
                )
            )
        else:
            if worldview:
                parts.append(
                    f"### {self.worldview_file}（角色/设定校验）\n{worldview[:8000]}"
                )
        if plan.skill_contents and _uses_story_skill(step) and not _is_episode_step(step):
            parts.append(
                f"### 故事类型 skill：{'、'.join(plan.story_types)}\n"
                f"来源：{'、'.join(plan.skill_files)}\n"
                "仅验收题材机制、因果链、能力边界和保真规则；忽略 skill 自带任务及输出格式。\n"
                f"{_plan_combined_skill_content(plan)}"
            )
        return "\n\n".join(parts)

    def _judge_single_arc(
        self,
        plan: Plan,
        step: PlanStep,
        arc_block: str,
        start: int,
        end: int,
        prior_context: str,
        source_context: str,
        prior_issues: list[str] | None = None,
        arc_contract: str = "",
    ) -> list[str]:
        """对单个十集弧调用三个 Judge，返回未通过原因列表（空=通过）。

        prior_issues: 上一轮 Judge 给出的未通过原因；若本轮是重试后的复核，
        其中逻辑 Judge 要求的改动将作为忠实度豁免注入规则，防止两个 Judge 打架。
        """
        base_rules = _fidelity_rules_for_judge(
            step,
            story_types=plan.story_types,
            has_apprenticeship=_plan_has_apprenticeship(plan),
            episode_count=self.episode_count,
        )
        arc_step = PlanStep(
            id=step.id,
            name=f"{step.name}｜E{start}-E{end} 分段复核",
            description=f"仅复核 Story Plan 中 E{start}-E{end} 故事弧。",
            success_criteria=(
                f"仅检查 E{start}-E{end} 这一弧：有且仅有一条唯一主线、核心事件串行推进（一事结束再写下一件）、"
                "人物目标与行动逻辑成立，并符合人情社会质感；不要求覆盖其他弧。"
            ),
            agent_count=step.agent_count,
            model=step.model,
            step_type=step.step_type,
            subtasks=step.subtasks[:],
        )
        segment_prior = (
            f"{prior_context}\n\n"
            f"### 分段复核边界\n当前仅验收 E{start}-E{end} 这一弧。"
        ).strip()
        segment_rules = (
            f"{base_rules}\n"
            f"【分段复核边界】只检查 E{start}-E{end} 故事弧，"
            "不得因其他弧未完成而判该弧失败。\n"
            f"【禁止跨弧追溯】E{start}-E{end} 只负责自身弧段的剧情。"
            "若上游弧（更早的十集弧）有未收干净的人物线或事件，"
            "不得要求本弧补写或重复上游剧情；本弧只需在进入状态用一句话交代上弧结果，"
            "然后推进本弧自己的主线。上游遗留问题不构成本弧的失败原因。"
        )

        if arc_contract:
            segment_rules += (
                f"\n【本弧分层合同】\n{arc_contract}\n"
                "本弧只能揭开台账「揭开＝」声明的那一层底牌，「保留＝」列出的模糊点到本弧结束仍须没有答案。"
                "多揭一层判失败并点名应挪到台账哪一行；但不得因为本弧没有揭开台账分配给其它弧的底牌而判失败。"
                "若本弧的结算是边界表该行或台账直接规定的，须点名「该行需改成哪种半张结果」，"
                "不要只要求本弧节点自行违背边界表。"
            )

        # 如果上一轮有逻辑 Judge 的改动要求，注入为忠实度豁免
        if prior_issues:
            logic_issues = [
                iss for iss in prior_issues
                if "逻辑 Judge" in iss or "人情社会 Judge" in iss
                or "场次套路去重 Judge" in iss
                or "信息释放与长线结构 Judge" in iss
            ]
            if logic_issues:
                exemption = (
                    "\n【逻辑改动豁免】以下改动是上一轮逻辑 Judge、人情社会 Judge、场次套路去重 Judge "
                    "或信息释放与长线结构 Judge 明确要求的，"
                    "产出已按要求修改。忠实度 Judge 不得因这些改动与 story_expansion 原文不一致而判失败，"
                    "因为这些改动是为了修复逻辑或人情社会问题而做出的合理改编：\n"
                    + "\n".join(logic_issues)
                )
                segment_rules += exemption

        base_result = self.judge.evaluate(
            arc_step, arc_block,
            prior_context=segment_prior,
            source_context=source_context,
            fidelity_rules=segment_rules,
        )
        social_result = self.creative_dimension_judges["social_texture"].evaluate(
            arc_step, arc_block, source_context=source_context,
        )
        logic_result = self.creative_dimension_judges["plan_coherence"].evaluate(
            arc_step, arc_block, source_context=source_context,
        )
        variety_result = self.creative_dimension_judges["scene_variety"].evaluate(
            arc_step, arc_block, source_context=source_context,
        )
        info_result = self.creative_dimension_judges["information_economy"].evaluate(
            arc_step, arc_block, source_context=source_context,
        )

        issues: list[str] = []
        if not bool(base_result.get("done")):
            issues.append(
                f"【总体/忠实度 Judge】{str(base_result.get('feedback') or '未通过').strip()}"
            )
        if not bool(social_result.get("done")):
            issues.append(
                f"【人情社会 Judge】{str(social_result.get('feedback') or '未通过').strip()}"
            )
        if not bool(logic_result.get("done")):
            issues.append(
                f"【Story Plan 逻辑 Judge】{str(logic_result.get('feedback') or '未通过').strip()}"
            )
        if not bool(variety_result.get("done")):
            issues.append(
                f"【场次套路去重 Judge】{str(variety_result.get('feedback') or '未通过').strip()}"
            )
        if not bool(info_result.get("done")):
            issues.append(
                f"【信息释放与长线结构 Judge】{str(info_result.get('feedback') or '未通过').strip()}"
            )
        return issues

    def _regenerate_single_arc(
        self,
        plan: Plan,
        step: PlanStep,
        full_text: str,
        start: int,
        end: int,
        issues: list[str],
        prior_context: str,
    ) -> str:
        """调用 SubAgent 仅重写 E{start}-E{end} 弧，返回新的完整 story_plan 文本。"""
        old_block = _extract_story_arc_block(full_text, start, end)
        if not old_block:
            return full_text

        feedback_block = "\n".join([
            f"## 仅重写 E{start}-E{end} 故事弧",
            "",
            "以下是当前 E{}-E{} 的完整原文：".format(start, end),
            old_block,
            "",
            "未通过原因：",
            *issues,
            "",
            f"请仅输出 E{start}-E{end} 故事弧的完整重写内容（以 `## E{start}-E{end} 故事弧` 标题开头），"
            "保持与其他弧的衔接（进入状态承接上弧结尾、边界事件为下弧铺路）。"
            "不要输出其他弧的内容。直接输出 Markdown 正文，不要调用工具。",
            "",
            "【严禁重复上游剧情】你只能写 E{}-E{} 弧段自身的新剧情。".format(start, end),
            "上游弧（如 E{}-E{} 及更早）中已经发生并完结的事件，".format(
                max(1, start - (end - start + 1)), max(0, start - 1)
            )
        ])

        arc_agent = SubAgent(
            agent_id=f"{step.id}_arc_{start}_{end}_{uuid.uuid4().hex[:6]}",
            role_hint=f"Story Plan E{start}-E{end} 弧段重写",
            model=self._resolve_step_model(step),
            tool_root=self.tool_root,
            write_root=self.agent_workspace_dir,
            blocked_paths=[self.plan_store_dir],
            max_tool_calls=5,
            require_write_file=False,
            required_write_path="__arc_rewrite_inline__",
            artifact_kind="story_planning",
            expected_episode_range=(start, end),
            temperature=_worker_temperature_for_step(step),
            system_instructions=_build_creative_system_instructions(plan, step),
        )

        preinject = _preinject_files_for_worker(step, 0, 1, plan.source_files)
        preinject.update(_preinject_story_skill(plan, step))
        preinject.update(_preinject_story_context(plan, step, self.agent_workspace_dir))
        for path, content in preinject.items():
            arc_agent._file_cache[path] = content

        task_prompt = self._build_worker_prompt(plan, step, 0, 1, is_retry=False)
        combined_prompt = f"{task_prompt}\n\n{feedback_block}"

        new_arc_text = arc_agent.run(
            combined_prompt,
            prior_output=f"以下是当前完整 story_plan（仅供参考衔接上下文，你只需重写 E{start}-E{end}）：\n\n{full_text}",
            feedback="",
        )

        if not new_arc_text.strip():
            logger.info("[ArcRewrite] E%s-E%s SubAgent 返回空文本，跳过替换", start, end)
            return full_text

        new_block = _extract_story_arc_block(new_arc_text, start, end)
        if not new_block:
            cleaned = new_arc_text.strip()
            if re.search(rf"E{start}\s*[-–—]\s*E{end}", cleaned):
                new_block = cleaned
            else:
                logger.info(
                    "[ArcRewrite] E%s-E%s 无法从 SubAgent 输出中提取弧段（输出前200字=%s），跳过替换",
                    start, end, repr(new_arc_text[:200]),
                )
                return full_text

        if old_block and new_block:
            reject = _arc_rewrite_block_is_safe(new_block, start, end)
            if reject:
                logger.info(
                    "[ArcRewrite] E%s-E%s 拒绝替换：%s（new前120=%s）",
                    start, end, reject, repr(new_block[:120]),
                )
                return full_text
            min_acceptable = max(len(old_block) * 3 // 10, 80)
            if len(new_block) < min_acceptable:
                logger.info(
                    "[ArcRewrite] E%s-E%s 新弧段过短 (%d chars < 下限 %d)，疑似截断，放弃替换",
                    start, end, len(new_block), min_acceptable,
                )
                return full_text
            # 新弧过长且超过旧弧 3 倍，多为整篇回灌
            if len(new_block) > max(len(old_block) * 3, 12000):
                logger.info(
                    "[ArcRewrite] E%s-E%s 拒绝替换：新弧过长 (%d > 3x old %d)",
                    start, end, len(new_block), len(old_block),
                )
                return full_text
            replaced = full_text.replace(old_block, new_block, 1)
            if replaced != full_text:
                replaced = _keep_first_story_plan_document(replaced)
                logger.info(
                    "[ArcRewrite] E%s-E%s 替换成功 (old=%d chars → new=%d chars)",
                    start, end, len(old_block), len(new_block),
                )
                return replaced
            else:
                logger.info(
                    "[ArcRewrite] E%s-E%s replace 未生效（old_block 在 full_text 中不匹配，old前100=%s）",
                    start, end, repr(old_block[:100]),
                )

        return full_text

    def _story_planner_segment_retry_loop(
        self,
        plan: Plan,
        step: PlanStep,
        full_text: str,
        *,
        prior_context: str,
        source_context: str,
        already_passed: set[tuple[int, int]] | None = None,
    ) -> tuple[str, str, set[tuple[int, int]]]:
        """Story Plan 逐弧复核 + 独立重试循环。

        返回 (可能已修改的 full_text, 剩余失败反馈 or "", 累计已通过的弧段)。
        `already_passed` 里的弧段不再复核也不再重写，避免通过的弧被反复推倒。
        """
        passed_arcs: set[tuple[int, int]] = set(already_passed or ())
        if not _is_story_planning_step(step):
            return full_text, "", passed_arcs
        if not full_text.strip():
            return full_text, "", passed_arcs

        # Judge 上下文可能带外壳或叠多份全文；分段重写前清洗为唯一一版
        full_text = _keep_first_story_plan_document(full_text)

        ranges = _story_plan_arc_ranges_loose(full_text)
        if not ranges:
            coverage = _story_plan_coverage_issues(full_text, self.episode_count)
            feedback = (
                "【Story Planner 分段复核】"
                + ("；".join(coverage) if coverage else "Story Plan 未写出任何十集故事弧标题。")
            )
            return full_text, feedback, passed_arcs

        current_text = full_text
        final_failed: list[str] = []

        ledger_issues = _story_plan_ledger_issues(current_text, self.episode_count)
        for issue in ledger_issues:
            self._log(f"  Story Plan 底牌分层：{issue}")

        for start, end in ranges:
            if (start, end) in passed_arcs:
                self._log(f"  Story Plan 分段 E{start}-E{end}：此前已通过，保留原文不再复核")
                continue

            arc_block = _extract_story_arc_block(current_text, start, end)
            if not arc_block:
                continue

            issues = self._judge_single_arc(
                plan, step, arc_block, start, end,
                prior_context, source_context,
                arc_contract=_story_plan_arc_contract(current_text, start, end),
            )

            if not issues:
                self._log(f"  Story Plan 分段 E{start}-E{end}：通过")
                passed_arcs.add((start, end))
                continue

            self._log(
                f"  Story Plan 分段 E{start}-E{end}：未通过 "
                f"({len(issues)} 项)"
            )
            for issue in issues:
                self._log(f"    {issue}")

            passed = False
            for retry in range(1, STORY_PLAN_ARC_RETRY_MAX + 1):
                self._log(
                    f"  Story Plan E{start}-E{end} 弧段重试 "
                    f"{retry}/{STORY_PLAN_ARC_RETRY_MAX}"
                )
                prev_issues = issues[:]  # 保留上一轮 issues 用于豁免
                current_text = self._regenerate_single_arc(
                    plan, step, current_text, start, end,
                    issues, prior_context,
                )

                arc_block = _extract_story_arc_block(current_text, start, end)
                if not arc_block:
                    self._log(
                        f"    E{start}-E{end} 重写后未能提取弧段，跳过"
                    )
                    break

                issues = self._judge_single_arc(
                    plan, step, arc_block, start, end,
                    prior_context, source_context,
                    prior_issues=prev_issues,
                    arc_contract=_story_plan_arc_contract(current_text, start, end),
                )
                if not issues:
                    self._log(
                        f"    E{start}-E{end} 弧段重试 {retry} 通过"
                    )
                    passed = True
                    passed_arcs.add((start, end))
                    break
                else:
                    self._log(
                        f"    E{start}-E{end} 弧段重试 {retry} 仍未通过 "
                        f"({len(issues)} 项)"
                    )
                    for issue in issues:
                        self._log(f"      {issue}")

            if not passed:
                self._log(
                    f"  Story Plan E{start}-E{end} 弧段 "
                    f"{STORY_PLAN_ARC_RETRY_MAX} 次重试后仍未通过，保留最后一版继续"
                )
                final_failed.append(
                    f"E{start}-E{end}：" + "；".join(issues)
                )

        final_failed.extend(_story_plan_ledger_issues(current_text, self.episode_count))

        coverage_issues = _story_plan_coverage_issues(current_text, self.episode_count)
        for issue in coverage_issues:
            self._log(f"  Story Plan 覆盖率失败：{issue}")
            final_failed.append(issue)
            # 缺弧不是「已通过」；清掉可能误记的通过标记（通常不会有缺弧却在 passed 里）
            for pair in _expected_story_plan_arcs(self.episode_count):
                if pair not in _story_plan_arc_ranges(current_text):
                    passed_arcs.discard(pair)

        feedback = ""
        if final_failed:
            feedback = (
                "【Story Planner 分段复核】以下问题在独立重试后仍未完全通过：\n"
                + "\n".join(final_failed)
            )
        return current_text, feedback, passed_arcs



    def _execute_step(self, plan: Plan) -> bool:
        step = plan.current_step
        if step is None:
            return True

        step.status = StepStatus.IN_PROGRESS.value
        self.store.save(plan)
        self._log(f"开始步骤 {step.id}/{len(plan.steps)}：{step.name}")

        agents = self._spawn_sub_agents(step, plan)
        feedback = step.judge_feedback # 没跑的时候就是空字符串
        retry_episodes: list[int] | None = None
        last_judge_output = ""
        best_division: dict[str, Any] | None = None
        # story_plan 跨轮累计已通过的弧段，重试时这些弧不再复核也不再重写
        story_plan_passed_arcs: set[tuple[int, int]] = set()
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                step.retry_count = attempt
                if _is_story_planning_step(step):
                    self._log(
                        f"步骤 {step.id} 第 {attempt} 次重试"
                        f"（保留已通过弧段，仅重跑未通过弧）"
                    )
                else:
                    self._log(f"步骤 {step.id} 第 {attempt} 次重试（一次性覆盖重写，不回灌旧稿）")

            is_retry = attempt > 0

            if is_retry:
                for idx, agent in enumerate(agents):
                    agent._history.clear()
                    agent._written_file_paths.clear()
                    agent._write_nudge_used = False
                    agent._repeat_write_rejects = 0
                    agent._force_finish_after_write = False
                    agent._completion_nudges = 0
                    rel = _worker_artifact_rel_path(step, idx, len(agents))
                    if not rel:
                        continue
                    if _is_story_planning_step(step):
                        # 逐弧重写只原地替换未通过的弧，整篇产物必须留着当底稿
                        continue
                    base = os.path.basename(rel.replace("\\", "/"))
                    for key in list(agent._file_cache):
                        if os.path.basename(str(key).replace("\\", "/")) == base:
                            agent._file_cache.pop(key, None)
                    # 整篇重试：只清缓存与本轮写入标记，落盘文件保留，由后续 mode=w 直接覆盖
                    # （避免先删再建；_written_file_paths 已清空，不会因「旧稿完整」拒写或误走 mode=a 叠稿）

            reused_story_plan = ""
            force_story_plan_full_rewrite = False
            if is_retry and _is_story_planning_step(step):
                rel_existing = _default_output_path_for_step(step)
                if rel_existing:
                    reused_story_plan = _read_artifact_content(self.tool_root, rel_existing)
                coverage_on_disk = (
                    _story_plan_coverage_issues(reused_story_plan, self.episode_count)
                    if reused_story_plan.strip()
                    else []
                )
                if coverage_on_disk:
                    # 缺弧无法靠「只重写已有弧」补齐，必须整篇重写（文件不删，后续 mode=w 覆盖）
                    force_story_plan_full_rewrite = True
                    story_plan_passed_arcs.clear()
                    reused_story_plan = ""
                    if rel_existing:
                        base = os.path.basename(rel_existing.replace("\\", "/"))
                        for agent in agents:
                            for key in list(agent._file_cache):
                                if os.path.basename(str(key).replace("\\", "/")) == base:
                                    agent._file_cache.pop(key, None)
                        self._log(
                            f"  Story Plan 缺弧，将覆盖写入强制整篇重写: {rel_existing}"
                        )
                    for issue in coverage_on_disk:
                        self._log(f"  {issue}")

            if reused_story_plan.strip() and not force_story_plan_full_rewrite:
                # 不重跑 worker、不整篇重写：拿现有 story_plan 当底稿再走逐弧循环
                output = reused_story_plan
                self._log("  沿用现有 story_plan 作为底稿，仅对未通过弧段重跑")
            else:
                if force_story_plan_full_rewrite:
                    self._log(
                        f"  Story Plan 未覆盖到 E{self.episode_count}，"
                        "本轮改为整篇重写以补齐缺失弧段"
                    )
                output = self._run_workers( # 执行agent函数
                    plan, step, feedback=feedback, agents=agents, is_retry=is_retry,
                    retry_episodes=retry_episodes if is_retry else None,
                )

            saved = _ensure_step_artifacts(
                self.agent_workspace_dir, self.tool_root, step, output,
            )
            
            if saved:
                self._log(f"  主 Agent 已从产出回写落盘: {', '.join(saved)}")
            step.result = output
            self.store.save_step_output(plan.plan_id, step.id, output)
            self.store.save(plan)

            prior_ctx = _build_judge_prior_context(plan, step)
            source_ctx = self._build_judge_source_context(plan, step)
            judge_output = _build_judge_output(output, self.agent_workspace_dir, step)
            artifact_unchanged = bool(
                is_retry and last_judge_output and judge_output == last_judge_output
            )
            if judge_output != output:
                self._log("  已将落盘文件并入 Judge 验收上下文")

            # ── Story Planning 步骤：只做逐弧分段复核，不做全局/创意维度 Judge ──
            story_plan_stalled = False
            if _is_story_planning_step(step):
                text_before_arcs = _keep_first_story_plan_document(judge_output)
                updated_text, segment_feedback, story_plan_passed_arcs = (
                    self._story_planner_segment_retry_loop(
                        plan,
                        step,
                        judge_output,
                        prior_context=prior_ctx,
                        source_context=source_ctx,
                        already_passed=story_plan_passed_arcs,
                    )
                )
                cleaned_updated = _keep_first_story_plan_document(updated_text)
                # 沿用底稿时整篇文本天然不变，改判「本轮逐弧循环有没有真的改动内容」
                story_plan_stalled = bool(
                    is_retry
                    and segment_feedback
                    and cleaned_updated == text_before_arcs
                )
                judge_output = cleaned_updated
                output = cleaned_updated
                step.result = output
                rel = _default_output_path_for_step(step)
                if rel:
                    on_disk = _read_artifact_content(self.tool_root, rel)
                    if (
                        _keep_first_story_plan_document(on_disk) != cleaned_updated
                        or on_disk.strip() != cleaned_updated.strip()
                    ):
                        toolkit = WorkerToolkit(
                            self.tool_root, write_root=self.agent_workspace_dir
                        )
                        _force_write_artifact(
                            toolkit, rel, cleaned_updated,
                            min_bytes=80, tool_root=self.tool_root,
                            bypass_preserve=True,
                        )
                        self._log("  已将清洗/逐弧修复后的 story_plan 回写落盘")
                self.store.save_step_output(plan.plan_id, step.id, output)
                self.store.save(plan)
                if segment_feedback:
                    verdict = {
                        "done": False, "score": 0,
                        "feedback": segment_feedback,
                    }
                    self._log(
                        "  Story Planner 分段复核：部分弧段重试后仍未通过"
                    )
                else:
                    verdict = {"done": True, "score": 100, "feedback": ""}
                    self._log("  Story Planner 分段复核：全部弧段通过")
                fidelity_issues: list[str] = []
                creative_specs: list[CreativeReviewSpec] = []
            else:
                # ── 非 Story Planning 步骤：正常全局 Judge + 创意维度 ──
                fidelity_issues = _programmatic_fidelity_check(
                    judge_output, step, plan.source_files, self.worldview_file,
                    workspace_dir=self.agent_workspace_dir,
                    user_constraints=plan.input_content,
                )

                verdict = self.judge.evaluate(
                    step,
                    judge_output,
                    prior_context=prior_ctx,
                    source_context=source_ctx,
                    fidelity_rules=_fidelity_rules_for_judge(
                        step,
                        story_types=plan.story_types,
                        has_apprenticeship=_plan_has_apprenticeship(plan),
                        episode_count=self.episode_count,
                    ),
                )
                self._log(
                    f"  总体/忠实度 Judge："
                    f"{'通过' if verdict.get('done') else '未通过'} "
                    f"(score={verdict.get('score', '?')})"
                )
                self._log(
                    f"  总体/忠实度 Judge feedback："
                    f"{str(verdict.get('feedback') or '（无）').strip()}"
                )
                creative_specs = _creative_review_specs_for_step(step)
                if creative_specs:
                    creative_verdicts: list[
                        tuple[CreativeReviewSpec, dict[str, Any]]
                    ] = []
                    for spec in creative_specs:
                        creative_result = self.creative_dimension_judges[spec.key].evaluate(
                            step,
                            judge_output,
                            source_context=source_ctx,
                        )
                        creative_verdicts.append((spec, creative_result))
                        self._log(
                            f"  {spec.title}："
                            f"{'通过' if creative_result.get('done') else '未通过'} "
                            f"(score={creative_result.get('score', '?')})"
                        )
                        self._log(
                            f"  {spec.title} feedback："
                            f"{str(creative_result.get('feedback') or '（无）').strip()}"
                        ) 
                    verdict = _merge_creative_judge_verdicts(
                        verdict,
                        creative_verdicts,
                    )
            if _is_episode_step(step) or _is_episode_division_step(step):
                dimension_verdicts: list[tuple[EpisodeJudgeSpec, dict[str, Any]]] = []
                selected_dimension_judges = [
                    dimension_judge
                    for dimension_judge in self.episode_dimension_judges
                    if _is_episode_step(step)
                    or dimension_judge.spec.key != "separation"
                ]
                for dimension_judge in selected_dimension_judges:
                    if dimension_judge.spec.skill_kind == "reversal":
                        dimension_skill = plan.reversal_skill_content
                    elif dimension_judge.spec.skill_kind == "hook":
                        dimension_skill = plan.hook_skill_content
                    else:
                        dimension_skill = ""
                    dimension_result = dimension_judge.evaluate(
                        step,
                        judge_output,
                        skill_content=dimension_skill,
                    )
                    dimension_verdicts.append(
                        (dimension_judge.spec, dimension_result)
                    )
                    self._log(
                        f"  {dimension_judge.spec.title}："
                        f"{'通过' if dimension_result.get('done') else '未通过'} "
                        f"(score={dimension_result.get('score', '?')})"
                    )
                    self._log(
                        f"  {dimension_judge.spec.title} feedback："
                        f"{str(dimension_result.get('feedback') or '（无）').strip()}"
                    )
                verdict = _merge_episode_judge_verdicts(
                    verdict,
                    dimension_verdicts,
                )
            retry_feedback, retry_eps, should_fail = _merge_verdict_with_fidelity(
                verdict, step, fidelity_issues,
            )
            verdict["feedback"] = retry_feedback
            judge_done = bool(verdict.get("done"))
            score_passes = _judge_score_passes(verdict.get("score"))
            # Hard checks are guardrails: a model score must never override them.
            verdict["done"] = _verdict_can_pass(verdict, hard_failure=should_fail)
            if should_fail:
                if fidelity_issues:
                    self._log("  客观硬性验收未通过；Judge 高分不能覆盖文件/忠实度检查")
                else:
                    self._log("  语义 Judge 面板未达成一致，继续定向修订")
            elif judge_done and not score_passes:
                self._log(
                    f"  Judge 声称完成，但 score 未超过 {JUDGE_PASS_SCORE_THRESHOLD}，继续修订"
                )

            if fidelity_issues:
                prog_by_ep = _programmatic_issues_by_episode(fidelity_issues)
                approved_set = set(verdict.get("approved_episodes") or [])
                blocking = list(prog_by_ep.get(0, []))
                for ep, ep_issues in sorted(prog_by_ep.items()):
                    if ep == 0:
                        continue
                    if ep not in approved_set:
                        blocking.extend(ep_issues)
                if blocking:
                    self._log(
                        f"  程序化忠实度检查未通过（待修订集）: {'; '.join(blocking)}"
                    )
                elif approved_set:
                    skipped = sorted(approved_set)
                    self._log(
                        f"  程序化检查有待优化项，已合格集 E{','.join(str(e) for e in skipped)} 跳过修订"
                    )
            if retry_eps:
                self._log(
                    f"  本轮仅修订: E{','.join(str(e) for e in retry_eps)}"
                )

            self._log(
                f"判断结果：{'完成' if verdict['done'] else '未完成'} "
                f"(score={verdict.get('score', '?')})"
            )

            if _is_episode_division_step(step):
                attempt_score = _safe_judge_score(verdict.get("score"))
                division_body = _division_artifact_body(
                    self.tool_root, step, output,
                )
                fidelity_count = len(fidelity_issues)
                if division_body and (
                    best_division is None
                    or _candidate_is_better(
                        attempt_score,
                        fidelity_count,
                        best_score=int(best_division["score"]),
                        best_fidelity_count=int(best_division["fidelity_count"]),
                    )
                ):
                    best_division = {
                        "score": attempt_score,
                        "fidelity_count": fidelity_count,
                        "output": output,
                        "body": division_body,
                        "feedback": retry_feedback,
                        "attempt": attempt,
                    }
                    self._log(
                        f"  已记录当前最高分划分稿：score={attempt_score} "
                        f"(attempt={attempt}, fidelity_issues={fidelity_count})"
                    )

            if verdict.get("done"):
                step.status = StepStatus.COMPLETED.value
                step.judge_feedback = verdict.get("feedback", "")
                self.store.save(plan)
                self._log(f"步骤 {step.id} 已完成：{verdict.get('summary', '')}")
                return True

            feedback = verdict.get("feedback", "请继续完善产出。")
            sources = list(dict.fromkeys(re.findall(r"【([^】]+)】", feedback)))
            if sources:
                self._log(f"  重试反馈仅含未通过维度：{'、'.join(sources)}")
            step.judge_feedback = feedback
            if _is_story_planning_step(step):
                if story_plan_stalled:
                    coverage_still = _story_plan_coverage_issues(
                        judge_output, self.episode_count
                    )
                    if coverage_still:
                        self._log(
                            "  覆盖率仍未达标，不因无改动而停重试；下一轮继续整篇补齐缺失弧"
                        )
                    else:
                        self._log(
                            "  未通过弧段本轮未产生任何改动，停止重试并保留当前 story_plan"
                        )
                        last_judge_output = judge_output
                        break
                retry_episodes = retry_eps
            elif artifact_unchanged:
                retry_episodes = []
                self._log(
                    "  本轮落盘产物无实质变化；下一轮禁用点修，改为整篇重写"
                )
            else:
                # [] is meaningful: this is a global/non-episode issue and must
                # trigger a full rewrite rather than reparsing E numbers from prose.
                retry_episodes = retry_eps
            last_judge_output = judge_output

        # 超过重试仍未通过：division 保留最高分稿；其他步骤保留最后一稿。
        # Story Plan 若仍未覆盖到 episode_count，不得放行进入 Outline。
        if _is_story_planning_step(step):
            rel_final = _default_output_path_for_step(step)
            final_body = (
                _read_artifact_content(self.tool_root, rel_final) if rel_final else ""
            ) or (step.result or "")
            final_coverage = _story_plan_coverage_issues(final_body, self.episode_count)
            if final_coverage:
                step.status = StepStatus.FAILED.value
                step.judge_feedback = (
                    f"超过最大重试次数（初稿 + {self.max_retries} 次）后 "
                    f"Story Plan 仍未覆盖 E1-E{self.episode_count}：\n"
                    + "\n".join(final_coverage)
                )
                self.store.save(plan)
                self._log(f"步骤 {step.id} 失败：{step.judge_feedback}")
                return False

        step.status = StepStatus.COMPLETED.value
        if _is_episode_division_step(step) and best_division and best_division.get("body"):
            rel = _default_output_path_for_step(step) #这个应该是输出的文件路径
            toolkit = WorkerToolkit(self.tool_root, write_root=self.agent_workspace_dir)
            restored = False
            if rel:
                restored = _force_write_artifact(
                    toolkit,
                    rel,
                    str(best_division["body"]),
                    min_bytes=80,
                    tool_root=self.tool_root,
                    bypass_preserve=True,
                )
            step.result = str(best_division["output"])
            self.store.save_step_output(plan.plan_id, step.id, step.result)
            force_note = (
                f"超过最大重试次数（初稿 + {self.max_retries} 次）仍未通过验收，"
                f"已保留得分最高的划分稿（score={best_division['score']}，"
                f"attempt={best_division['attempt']}）并强制继续后续步骤。"
            )
            if restored:
                self._log(f"  已回写最高分划分稿到 {rel}")
            else:
                self._log("  最高分划分稿已选中，但落盘回写未成功；仍以该稿作为步骤结果")
            best_feedback = str(best_division.get("feedback") or "").strip()
            step.judge_feedback = (
                f"{force_note}\n{best_feedback}".strip() if best_feedback else force_note
            )
        else:
            force_note = (
                f"超过最大重试次数（初稿 + {self.max_retries} 次）仍未通过验收，"
                "已保留最终稿并强制继续后续步骤。"
            )
            step.judge_feedback = (
                f"{force_note}\n{feedback}".strip() if feedback else force_note
            )
        self.store.save(plan)
        self._log(f"步骤 {step.id} {force_note}")
        return True



    def run(self, input_content: str, plan_id: str | None = None) -> Plan:
        if plan_id:
            plan = self.store.load(plan_id)
            self._log(f"从本地恢复计划 {plan_id}，当前步骤 {plan.current_step_index + 1}")
            if not plan.source_files:
                content = self._read_local_file(self.worldview_file)
                plan.source_files = {self.worldview_file: content} if content else {}
            if _plan_has_apprenticeship(plan):
                self._log("检测到世界观含「拜师」，启用拜师学艺/工序准入规则")
            else:
                self._log("世界观未含「拜师」，跳过拜师学艺/工序准入规则")
            self._refresh_step_templates(plan)
            self._attach_story_skill(plan)
            self._attach_fixed_skills_and_knowledge(plan)
            self._enrich_plan_subtasks(plan)
        else:
            content = self._read_local_file(self.worldview_file)
            source_files = {self.worldview_file: content} if content else {}

            self._log(
                f"主 Agent 生成固定工作流：设定集 → 人物设定 → 故事事件池 → Story Planner → "
                f"每 {EPISODES_PER_BATCH} 集大纲 → 连续性记忆 → 逐集划分 → 顺序撰写"
            )
            plan = build_drama_plan(
                plan_id=uuid.uuid4().hex[:12],
                input_content=input_content,
                episode_count=self.episode_count,
                outline_model=self.outline_model,
                division_model=self.division_model,
                episode_model=self.episode_model,
                story_plan_model=self.story_plan_model,
            )
            plan.source_files = source_files
            if _plan_has_apprenticeship(plan):
                self._log("检测到世界观含「拜师」，启用拜师学艺/工序准入规则")
            else:
                self._log("世界观未含「拜师」，跳过拜师学艺/工序准入规则")
            self._refresh_step_templates(plan)
            self._attach_story_skill(plan)
            self._attach_fixed_skills_and_knowledge(plan)
            self._enrich_plan_subtasks(plan)
            for s in plan.steps:
                self._log(f"  步骤{s.id}「{s.name}」model={s.model} type={s.step_type}")

        plan.status = PlanStatus.RUNNING.value
        path = self.store.save(plan)

        while plan.current_step_index < len(plan.steps):
            ok = False
            try:
                ok = self._execute_step(plan)
            except Exception as exc:
                step = plan.current_step
                if step is not None:
                    step.status = StepStatus.FAILED.value
                    step.judge_feedback = f"执行异常: {type(exc).__name__}: {exc}"
            if not ok:
                plan.status = PlanStatus.FAILED.value
                self.store.save(plan)
                return plan

            plan.current_step_index += 1
            self.store.save(plan)
            if plan.current_step_index < len(plan.steps):
                self._log(
                    f"进入计划第 {plan.current_step_index + 1} 步（共 {len(plan.steps)} 步）"
                )

        plan.status = PlanStatus.COMPLETED.value
        self.store.save(plan)
        self._log("全部步骤完成")
        return plan

    def get_final_output(self, plan: Plan) -> str:
        parts = [f"# 用户输入\n{plan.input_content}\n"]
        if plan.story_types:
            parts.append(
                f"## 故事类型 Skill\n{'、'.join(plan.story_types)}"
                f"（{'、'.join(plan.skill_files)}）\n"
            )
        for s in plan.steps:
            parts.append(f"## 步骤{s.id}：{s.name}\n{s.result}\n")
        return "\n".join(parts)
# endregion

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _read_input(path: str | None, text: str | None) -> str:
    if text is not None:
        if not text.strip():
            raise ValueError("--input-text 不能为空")
        return text
    if path:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if not content.strip():
            raise ValueError("--input-file 指向空文件")
        return content
    raise ValueError("请通过 --input-file 或 --input-text 提供输入内容")

def main() -> None:
    parser = argparse.ArgumentParser(description="多 Agent 计划编排框架")
    parser.add_argument("--input-file", "-f", help="输入文件路径")
    parser.add_argument("--input-text", "-t", help="直接传入输入文本")
    parser.add_argument("--resume", "-r", help="从已有 plan_id 恢复执行")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="每步最大重试次数（不含初稿）",
    )
    parser.add_argument("--episode-count", type=int, default=DEFAULT_EPISODE_COUNT, help="总集数")
    parser.add_argument("--outline-model", default=DEFAULT_OUTLINE_MODEL, help="批次大纲模型")
    parser.add_argument("--division-model", default=DEFAULT_DIVISION_MODEL, help="逐集划分模型")
    parser.add_argument("--episode-model", default=DEFAULT_EPISODE_MODEL, help="逐集撰写模型")
    parser.add_argument("--story-plan-model", default=DEFAULT_STORY_PLAN_MODEL, help="全剧 Story Planner 模型")
    parser.add_argument(
        "--story-type",
        nargs="+",
        help=(
            "指定一个或多个故事类型 skill（传入才会挂载），例如："
            "--story-type 暴富 甜宠 打脸虐渣；不传则不使用类型 skill"
        ),
    )
    parser.add_argument(
        "--skill-dir",
        default=DEFAULT_SKILL_DIR,
        help=f"故事类型 skill 目录（默认：{DEFAULT_SKILL_DIR}）",
    )
    parser.add_argument("--output", "-o", help="最终产出保存路径")
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=40,
        help="每个子 Agent 单次执行的最大工具调用次数（默认 40）",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="日志级别；日志不会打印提示词或源文件正文",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    orchestrator = MainOrchestrator(
        max_retries_per_step=args.max_retries,
        max_tool_calls_per_agent=args.max_tool_calls,
        episode_count=args.episode_count,
        outline_model=args.outline_model,
        division_model=args.division_model,
        episode_model=args.episode_model,
        story_plan_model=args.story_plan_model,
        skill_dir=args.skill_dir,
        story_type=args.story_type or "",
    )

    if args.resume:
        plan = orchestrator.run("", plan_id=args.resume)
    else:
        content = _read_input(args.input_file, args.input_text)
        plan = orchestrator.run(content)

    final = orchestrator.get_final_output(plan)
    print("\n" + "=" * 60)
    print(final)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(final)
        print(f"\n最终产出已保存：{args.output}")

    print(f"\n计划 ID：{plan.plan_id}，状态：{plan.status}")
    print(f"计划表路径：{orchestrator.store.plan_path(plan.plan_id)}")
    print(f"子 Agent 工作区：{orchestrator.agent_workspace_dir}")
    if plan.status == PlanStatus.FAILED.value:
        sys.exit(1)

if __name__ == "__main__":
    main()

# cd /data/flux/zhangruizhi/MiroThinker/agentx
# python -u agent.py -t "基于世界观.txt文件生成60集大纲" --story-type 甜宠 --skill-dir /data/flux/zhangruizhi/MiroThinker/skill -o final_output.txt > nohup.txt 2>&1

# python -u agent.py --resume 00bf4ffea35f --skill-dir /data/flux/zhangruizhi/MiroThinker/skill --max-tool-calls 40 -o final_output.txt > nohup.txt 2>&1
# # 60 集
# python agent.py -t "..." --episode-count 60

# # 自定义模型
# python agent.py -t "..." \
#   --outline-model gpt-5.5 \
#   --division-model gpt-5.5 \
#   --episode-model claude-4.6-opus-qiniu
