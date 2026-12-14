"""模块 1：生成短剧流水线计划表（一批 E1–En，集数由世界观首行决定）。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


DEFAULT_EPISODE_COUNT = 10
DEFAULT_WORLD_MODEL = "gemini-3.7-flash"
DEFAULT_CHARACTER_MODEL = "gemini-3.7-flash"
DEFAULT_STORY_PLAN_MODEL = "gemini-3.7-flash"
DEFAULT_STORY_PLAN_JUDGE_MODEL = "gemini-3.8-flash"
DEFAULT_OUTLINE_MODEL = "gemini-3.8-flash"
DEFAULT_DIVISION_MODEL = "gemini-3.8-flash"
DEFAULT_EPISODE_MODEL = "gemini-3.8-flash"
DEFAULT_EPISODE_JUDGE_MODEL = "gemini-3.1-pro-preview"


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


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
    agent_count: int = 1
    model: str = ""
    step_type: str = ""
    needs_judge: bool = False
    subtasks: list[str] = field(default_factory=list)
    status: str = StepStatus.PENDING.value
    result: str = ""
    judge_feedback: str = ""
    retry_count: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanStep:
        required = ("id", "name", "description")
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
            agent_count=agent_count,
            model=str(d.get("model", "")),
            step_type=str(d.get("step_type", "")),
            needs_judge=bool(d.get("needs_judge", False)),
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
    episode_count: int = DEFAULT_EPISODE_COUNT
    source_files: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "input_content": self.input_content,
            "steps": [asdict(s) for s in self.steps],
            "current_step_index": self.current_step_index,
            "status": self.status,
            "episode_count": self.episode_count,
            "source_files": self.source_files,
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
            episode_count=int(d.get("episode_count", DEFAULT_EPISODE_COUNT)),
            source_files={str(k): str(v) for k, v in d.get("source_files", {}).items()},
            created_at=float(d.get("created_at", time.time())),
            updated_at=float(d.get("updated_at", time.time())),
        )

    @property
    def current_step(self) -> PlanStep | None:
        if 0 <= self.current_step_index < len(self.steps):
            return self.steps[self.current_step_index]
        return None


def build_drama_plan(
    plan_id: str,
    input_content: str,
    *,
    episode_count: int = DEFAULT_EPISODE_COUNT,
    world_model: str = DEFAULT_WORLD_MODEL,
    character_model: str = DEFAULT_CHARACTER_MODEL,
    story_plan_model: str = DEFAULT_STORY_PLAN_MODEL,
    outline_model: str = DEFAULT_OUTLINE_MODEL,
    division_model: str = DEFAULT_DIVISION_MODEL,
    episode_model: str = DEFAULT_EPISODE_MODEL,
    source_files: dict[str, str] | None = None,
) -> Plan:
    """生成一批 episode_count 集的流水线计划表（对应 readme 模块 2–8），集号在批内从 E1 起。"""
    if episode_count < 1:
        raise ValueError(f"episode_count 必须 ≥ 1，收到 {episode_count}")

    label = f"E1-E{episode_count}"
    steps: list[PlanStep] = [
        PlanStep(
            id=1,
            name="调性卡（tone_card）",
            description=(
                "从剧名和简短梗概判断类型主次、观众追看点、戏份分配、冲突上限、常用写法、台词口吻和不要写的方向；"
                "产出 agent_workspace/tone_card.md，后续每一步的 worker 与 judge 都带上这张卡。"
            ),
            agent_count=1,
            model=world_model,
            step_type="tone_card",
            needs_judge=False,
        ),
        PlanStep(
            id=2,
            name="世界观 QA 扩写（world_bible）",
            description=(
                "读取世界观原文，做一次知识 QA 检索式扩写："
                "保持开头与结局走向不变，扩展中间可能发生的事件与故事梗概；"
                "产出 agent_workspace/world_bible.md；"
                "本步需逻辑 Judge 迭代。"
            ),
            agent_count=1,
            model=world_model,
            step_type="world_enrichment",
            needs_judge=True,
        ),
        PlanStep(
            id=3,
            name="概述补反转（world_bible_enriched）",
            description=(
                "读 world_bible，问这个概述有什么可以增加的；"
                "按背景相似度从反转 DPO 检索相近题材、身份和关系的反转；"
                "把其中 5 个事件各用一句话融进概述；"
                "产出 agent_workspace/world_bible_enriched.md。"
            ),
            agent_count=1,
            model=world_model,
            step_type="world_reversal",
            needs_judge=False,
        ),
        PlanStep(
            id=4,
            name="人物设定（character_bible）",
            description=(
                "基于补入五个反转事件后的概述明确人设："
                "性格、会做什么、不会做什么、男女主对对方感情所处阶段；"
                "产出 agent_workspace/character_bible.md；"
                "本步需逻辑 Judge 迭代。"
            ),
            agent_count=1,
            model=character_model,
            step_type="character_enrichment",
            needs_judge=True,
        ),
        PlanStep(
            id=5,
            name=f"全剧 Story Plan（{label}）",
            description=(
                f"基于 world_bible 与 character_bible 生成 {label} 故事主线计划表；"
                "规划阶段边界、因果节点与感情推进；"
                "产出 agent_workspace/story_plan.md；"
                "本步需逻辑 Judge 迭代。"
            ),
            agent_count=1,
            model=story_plan_model,
            step_type="story_planning",
            needs_judge=True,
        ),
        PlanStep(
            id=6,
            name="感情库抽取（retrieve_emotion）",
            description=(
                "先把当前梗概拆成场景并确定每场副标签，"
                "再按场景检索符合这些标签的素材，以及同一阶段里随机抽取的素材，供逐场改写；"
                "产出 agent_workspace/retrieval_emotion.md。"
            ),
            agent_count=1,
            model="",
            step_type="retrieve_emotion",
            needs_judge=False,
        ),
        PlanStep(
            id=7,
            name=f"{label} 剧情大纲（outline）",
            description=(
                f"参考 world_bible、story_plan、retrieval_emotion 与 retrieval_reversal，为 {label} 生成连续剧情大纲"
                "（约 1800–2000 字）；将感情库互动与反转落差落地进连续因果链并扩展；"
                "产出 agent_workspace/outline_E1-E10.md；"
                "本步需逻辑 Judge 迭代。"
            ),
            agent_count=1,
            model=outline_model,
            step_type="outline_batch",
            needs_judge=True,
        ),
        PlanStep(
            id=8,
            name=f"{label} 边界裁剪（boundary）",
            description=(
                "按 story_plan 的剧情落点与禁止提前描写内容检查 outline；"
                "落点之后的内容整段删掉，提前写了禁止项的删整句或删分句，只删不改写；"
                "删前经 Judge 复核；裁剪前的大纲另存为 outline_E1-E10_pre_boundary.md。"
            ),
            agent_count=1,
            model=outline_model,
            step_type="outline_boundary",
            needs_judge=True,
        ),
        PlanStep(
            id=9,
            name=f"{label} 前情闪回补充（backstory）",
            description=(
                "逐个检查 outline 里的事件是否依赖观众没看过的前情（旧识、旧怨、信物来历）；"
                "需要的从设定里取前情，在锚点句前后插入【闪回】，不得剧透后面才揭晓的内容；"
                "插入前的大纲另存为 outline_E1-E10_pre_backstory.md；"
                "本步需 Judge 核对。"
            ),
            agent_count=1,
            model=outline_model,
            step_type="outline_backstory",
            needs_judge=True,
        ),
        PlanStep(
            id=10,
            name=f"{label} 逐集内容划分（division）",
            description=(
                f"阅读 outline，按高密度节拍将大纲素材划分为 {label}；"
                "仅切分/调序 outline 已有句子，禁止加戏或写入下一批剧情；"
                "每集至少 3 个原子节拍、至少 2 次有效状态变化，每集输出【信息差】；"
                "反转/钩子只决定切分落点，由反转、钩子等维度 Judge 验收；"
                "产出 agent_workspace/division_E1-E10.md；"
                "本步需 Judge 面板迭代。"
            ),
            agent_count=1,
            model=division_model,
            step_type="episode_division",
            needs_judge=True,
        ),
        PlanStep(
            id=11,
            name=f"{label} 逐集详细大纲撰写（episode）",
            description=(
                f"{label} 每集【正文】直接取 division 原文，模型只补【反转】【钩子】【重点】；"
                "代码核对反转、钩子指向的句子，钩子切在正文最后一句；"
                "产出 agent_workspace/episodes_E1-E10.md。"
            ),
            agent_count=1,
            model=episode_model,
            step_type="episode_writing",
            needs_judge=True,
        ),
        PlanStep(
            id=12,
            name=f"{label} 逐集语言顺稿（episode_polish）",
            description=(
                f"读 episodes 和人物设定，把 {label} 每一集的正文改顺；"
                "事件结果不动，动作和台词改到符合人物此刻的目的和知情范围；"
                "最后一句仍是能拍的钩子；"
                "按改后的正文重写反转、钩子、重点；"
                "产出 agent_workspace/episodes_fluent_E1-E10.md。"
            ),
            agent_count=1,
            model=episode_model,
            step_type="episode_polish",
            needs_judge=True,
        ),
    ]

    return Plan(
        plan_id=plan_id,
        input_content=input_content,
        steps=steps,
        status=PlanStatus.RUNNING.value,
        episode_count=episode_count,
        source_files=dict(source_files or {}),
    )
