#!/usr/bin/env python3
"""对 episodes_*.md 做后处理：反转/钩子各压成一句，不保留字段标签；
钩子必须接到下一集开头，接不上则改写本集钩子。
正文仅补公开背景与身份：第一集开场织入世界/圈子处境，以及本集出场人物是谁、做什么的；
之后每人首次被点名时用短定语点明身份。人设与世界观默认读 workspace 下
character_bible.md / world_bible.md，也可用参数另行指定。
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from utils import code_lab, extract_json_from_advice_file

logger = logging.getLogger(__name__)

DEFAULT_WORKSPACE = Path(__file__).resolve().parent / "agent_workspace"
DEFAULT_MODEL = "gemini-3.7-flash"
DEFAULT_TEMPERATURE = 0.2

EPISODE_HEADER_RE = re.compile(
    r"^##\s+(E\d+)\s*[：:]\s*(.+?)\s*$",
    re.MULTILINE,
)
SECTION_RE = re.compile(
    r"【(正文|反转|钩子|建议)】\s*(.*?)(?=\n【(?:正文|反转|钩子|建议)】|\n---|\n##\s+E\d+|\Z)",
    re.DOTALL,
)

POSTPROCESS_PROMPT = """你是短剧大纲精修编辑。请对下列各集做后处理：概括【反转】【钩子】；并在正文中补上公开背景与人物身份。

## 改写规则
1. 【正文·背景与身份交代】（正文**只允许**为此改写）
   - 目的：让读者立刻知道「这是什么圈子/处境、这个人是谁、做什么的」。不要写成人物小传或世界观说明书。
   - **第一集**：开场用**一两句话**织入「世界公开设定」里的时代/圈子/日常秩序，并交代本集出场人物的公开身份与职责（谁、职业/阶层/位置、为何在此）。必须织进原开场，不要单独列人物表或世界设定段。未在本集露面的人不要提前介绍。本集人物第一次被点名时，再用半句点明身份（短定语即可）。
   - **非第一集**：只处理「本集首次出场人物」。在其第一次被点名处，用**短定语**点明公开身份/职责。已出场人物禁止再介绍一遍；不要再复述世界背景。
   - 本集若无新人物首次出场、且不是第一集：正文**原样输出**。
   - 身份与背景只能用「世界公开设定」「人物身份速查」里的公开信息，**禁止**写入秘密、内在恐惧、未发生的事、后文剧情、核心机制或创作提案。
   - 除背景/身份交代外，原集情节、动作、对白、因果关系、结果必须保持原意；不得新增事件、人物或结局；不得改写成环境铺陈或心理长描。
   - 保持短剧密度：一句一事，句号断开。
2. 【反转】
   - 用**一句话**概括本集反转（谁原先以为什么 → 实际发生了什么 → 局面如何变）。
   - **不要**保留 ID、类型、铺垫位置、爆发位置等字段，也不要用「反转前判断：」「翻转事实：」这类标签。
3. 【钩子】
   - 用**一句话**写本集切断点与悬念（谁做了什么、留下什么未决），不要环境铺陈。
   - **不要**保留 ID、类型、切断点、悬而未决、下一集必须承接等字段。
   - **衔接检查（必须做）**：对照「下一集开头」，判断本集【钩子原文】留下的悬念/切断点，下一集开头是否立刻承接。
     - 接得上：下一集第一拍就是在回应这个钩子（同一件事、同一个人、同一个未决）→ 只需压成一句，不要另起炉灶。
     - **接不上**：下一集开头先做了另一件事，或钩子指向的行动/人物/危机在下一集开头没有出现 → **必须改写本集钩子**，把切断点拧到下一集开头正在发生/即将发生的那件事上，让下一集只能先接这句钩子。
     - 只改本集钩子，不改下一集；不得编造本集正文没有的已发生事实，但可以用本集已有人物、物件、危机，把悬念方向对准下一集第一拍。
   - 末集无下一集时写收束句即可。
4. 不得新增原集没有的人物、事件或结果；不得改标题集号。
5. 只输出 JSON，不要 markdown 代码围栏，不要解释。

## 输出 JSON 格式
{{
  "episodes": [
    {{
      "id": "E1",
      "title": "原标题",
      "body": "补过背景/身份交代的正文（无新人物且非第一集则原样）",
      "reversal": "一句话反转",
      "hook": "一句话钩子"
    }}
  ]
}}

## 世界公开设定（只用于第一集开场织入，禁止泄密）
{world_block}

## 人物身份速查（只用于身份交代，禁止泄密）
{roster_block}

## 待处理各集
{episodes_block}
"""


@dataclass
class Episode:
    eid: str
    title: str
    body: str
    reversal: str
    hook: str
    raw: str = ""


@dataclass
class Character:
    names: list[str]
    role: str
    identity: str

    @property
    def primary(self) -> str:
        return self.names[0]

    def prompt_line(self) -> str:
        alias = f"（{'/'.join(self.names[1:])}）" if len(self.names) > 1 else ""
        identity = self.identity or self.role or "（身份见正文）"
        return f"- {self.primary}{alias}：{identity}"


@dataclass
class WorldSetting:
    name: str = ""
    lifestyle: str = ""
    order: str = ""
    orgs: list[str] = field(default_factory=list)

    def prompt_block(self) -> str:
        lines: list[str] = []
        if self.name:
            lines.append(f"- 世界/圈子：{self.name}")
        if self.lifestyle:
            lines.append(f"- 生活形态：{self.lifestyle}")
        if self.order:
            lines.append(f"- 权力与日常秩序：{self.order}")
        if self.orgs:
            lines.append(f"- 组织/圈层：{'；'.join(self.orgs)}")
        return "\n".join(lines) if lines else ""


# 人物卡常见标题：### 1. 某某（角色定位） 或 #### ① 某某
CARD_HEADING_RE = re.compile(
    r"^#{3,4}\s+(?:(?:\d+|[①-⑳])[\.、．)]?\s+)?(.+?)\s*$",
    re.MULTILINE,
)
IDENTITY_FIELD_ALIASES = (
    ("职业来源", ("职业来源", "职业")),
    ("身份与处境", ("身份与处境", "身份")),
    ("阶层位置", ("阶层位置",)),
    ("角色定位", ("角色定位",)),
    ("掌握的资源/信息", ("掌握的资源/信息", "掌握的资源与信息", "掌握的资源")),
)
GENERIC_IDENTITY_RE = re.compile(
    r"^(?:关系型|资源型|权力型|信息型|能力型|道德型|/)*\s*(?:对手|反派|角色)$"
)
GENERIC_ROLE_RE = re.compile(
    r"^(?:女主|男主|女主角|男主角|关键配角|重要配角|配角|"
    r"长线核心对手|阶段对手[一二三四五0-9]*|核心对手|对手|反派|角色|"
    r"利益冲突非纯恶角色|非纯恶角色)$"
)
KINSHIP_RE = re.compile(
    r"^(?:姐姐|妹妹|哥哥|弟弟|丈夫|妻子|父亲|母亲|祖母|祖父|嫂子|姐夫)$"
)
SKIP_CARD_HEADING_RE = re.compile(
    r"人物卡|角色卡|出场错峰|感情阶段|（\d+名）|共\d+名"
)
SECTION_CUT_RE = re.compile(
    r"^##\s+[^\n]*(?:出场错峰|感情阶段)",
    re.MULTILINE,
)
WORLD_CUT_RE = re.compile(
    r"^##\s+[^\n]*(?:核心机制|冲突发生器|待确认)",
    re.MULTILINE,
)
WORLD_SECTION_HEADING_RE = re.compile(
    r"^###\s+(?:\d+[\.、．]\s*)?(.+?)\s*$",
    re.MULTILINE,
)
STRUCTURAL_LABEL_RE = re.compile(r"秩序|形态|圈层|日常|主宅|生活|权力|话语|社交|阶层")


def _normalize_ws(text: str) -> str:
    return re.sub(r"[ \t]+\n", "\n", text.strip())


def parse_episodes(text: str) -> list[Episode]:
    """从 episodes md 中解析各集。"""
    matches = list(EPISODE_HEADER_RE.finditer(text))
    if not matches:
        return []

    episodes: list[Episode] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end]
        eid = m.group(1)
        title = m.group(2).strip()
        sections = {k: _normalize_ws(v) for k, v in SECTION_RE.findall(chunk)}
        episodes.append(
            Episode(
                eid=eid,
                title=title,
                body=sections.get("正文", ""),
                reversal=sections.get("反转", ""),
                hook=sections.get("钩子", ""),
                raw=chunk.strip(),
            )
        )
    return episodes


def episode_sort_key(ep: Episode) -> int:
    m = re.search(r"(\d+)", ep.eid)
    return int(m.group(1)) if m else 0


def find_episode_files(workspace: Path) -> list[Path]:
    files = sorted(
        workspace.glob("episodes_*.md"),
        key=lambda p: (
            int(re.search(r"E(\d+)", p.name).group(1))
            if re.search(r"E(\d+)", p.name)
            else 0
        ),
    )
    # 排除已后处理产出，避免二次加工
    return [p for p in files if not p.name.startswith("episodes_post_")]


def next_opening(body: str, max_chars: int = 120) -> str:
    body = _normalize_ws(body)
    if not body:
        return ""
    if len(body) <= max_chars:
        return body
    cut = body[:max_chars]
    # 尽量在句号处切断
    for sep in ("。", "！", "？", "；"):
        idx = cut.rfind(sep)
        if idx >= max_chars // 2:
            return cut[: idx + 1]
    return cut.rstrip("，、； ") + "…"


def _first_clause(text: str, max_len: int = 40) -> str:
    paren = re.search(r"[（(]([^）)]{6,})[）)]", text)
    stripped = re.sub(r"[（(][^）)]*[）)]", "", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    stripped = re.split(r"[。；\n]", stripped, maxsplit=1)[0].strip()
    stripped = re.sub(r"^[\*\-\s]+", "", stripped)
    if paren and (not stripped or GENERIC_IDENTITY_RE.match(stripped) or len(stripped) < 8):
        stripped = re.sub(r"\s+", " ", paren.group(1)).strip()
        stripped = re.split(r"[。；\n]", stripped, maxsplit=1)[0].strip()
    if GENERIC_IDENTITY_RE.match(stripped):
        return ""
    if re.search(r"[，、]", stripped):
        head = re.split(r"[，、]", stripped, maxsplit=1)[0].strip()
        if len(head) >= 6:
            stripped = head
    if len(stripped) > max_len:
        return stripped[:max_len].rstrip("，、； ")
    return stripped


def _heading_names(heading: str) -> tuple[list[str], str]:
    heading = heading.strip()
    role = ""
    m = re.search(r"[（(]([^（）()]+)[）)]\s*$", heading)
    if m:
        role = m.group(1).strip()
        heading = heading[: m.start()].strip()
    heading = re.sub(r"^[^：:]*[：:]\s*", "", heading).strip()
    names = [p.strip() for p in re.split(r"\s*/\s*", heading) if p.strip()]
    return names, role


def _public_role(role: str) -> str:
    if not role:
        return ""
    parts: list[str] = []
    for raw in re.split(r"[·/、]", role):
        token = raw.strip()
        token = re.sub(r"^第\s*\d+\s*[-–—至到]\s*\d+\s*集$", "", token).strip()
        if not token or GENERIC_ROLE_RE.match(token) or GENERIC_IDENTITY_RE.match(token):
            continue
        if token not in parts:
            parts.append(token)
    return "、".join(parts[:2])


def _extract_fields(chunk: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for canon, aliases in IDENTITY_FIELD_ALIASES:
        for key in aliases:
            m = re.search(rf"-\s*\*\*{re.escape(key)}\*\*\s*[：:]\s*(.+)", chunk)
            if m:
                fields[canon] = m.group(1).strip()
                break
    return fields


def _compact_identity(role: str, fields: dict[str, str]) -> str:
    parts: list[str] = []
    public = _public_role(role)
    kinship = public if public and KINSHIP_RE.match(public) else ""
    if public and not kinship:
        parts.append(public)
    for canon, _ in IDENTITY_FIELD_ALIASES:
        raw = fields.get(canon, "")
        if not raw:
            continue
        clause = _first_clause(raw)
        if not clause:
            continue
        if any(clause in p or p in clause for p in parts):
            continue
        parts.append(clause)
        if len(parts) >= 2:
            break
    if kinship:
        if parts and kinship not in parts[0]:
            parts[0] = f"{kinship}，{parts[0]}"
        elif not parts:
            parts.append(kinship)
    return "；".join(parts) if parts else (role or "")


def _is_person_heading(heading: str, names: list[str]) -> bool:
    if SKIP_CARD_HEADING_RE.search(heading):
        return False
    if not names:
        return False
    return any(
        2 <= len(n) <= 8 and not re.search(r"网络|圈层|人物卡|设定集$", n)
        for n in names
    )


def _split_name_groups(names: list[str]) -> list[list[str]]:
    """同姓并列视为别名；不同姓并列视为两人共用一张卡。"""
    if len(names) >= 2 and names[0][:1] != names[1][:1]:
        return [[n] for n in names]
    return [names]


def parse_character_roster(text: str) -> list[Character]:
    """从 character_bible.md 抽出人名、公开身份/职业。"""
    text = SECTION_CUT_RE.split(text, maxsplit=1)[0]
    matches = list(CARD_HEADING_RE.finditer(text))
    roster: list[Character] = []
    seen: set[str] = set()
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = re.split(r"\n##\s+", text[m.end() : end], maxsplit=1)[0]
        heading = m.group(1).strip()
        names, role = _heading_names(heading)
        if not _is_person_heading(heading, names):
            continue
        identity = _compact_identity(role, _extract_fields(chunk))
        for group in _split_name_groups(names):
            primary = group[0]
            if primary in seen:
                continue
            seen.add(primary)
            roster.append(Character(names=list(group), role=_public_role(role), identity=identity))
    return roster


def _md_field_value(text: str, key: str) -> str:
    m = re.search(
        rf"-\s*\*\*{re.escape(key)}\*\*\s*[：:]\s*(.*?)(?=\n-\s*\*\*|\n### |\n## |\Z)",
        text,
        re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def _nested_labeled_clauses(
    block: str,
    limit: int = 2,
    max_len: int = 48,
    *,
    structural_only: bool = False,
) -> list[str]:
    items = re.findall(r"-\s*\*\*([^*]+)\*\*\s*[：:]\s*(.+)", block)
    if structural_only:
        preferred = [(lab, raw) for lab, raw in items if STRUCTURAL_LABEL_RE.search(lab)]
        items = preferred or items[:1]
    clauses: list[str] = []
    for _label, raw in items:
        clause = _first_clause(raw, max_len=max_len)
        if clause and clause not in clauses:
            clauses.append(clause)
        if len(clauses) >= limit:
            break
    return clauses


def _heading_section(text: str, keywords: tuple[str, ...]) -> str:
    matches = list(WORLD_SECTION_HEADING_RE.finditer(text))
    for i, m in enumerate(matches):
        if not any(k in m.group(1) for k in keywords):
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = re.split(r"\n##\s+", text[m.end() : end], maxsplit=1)[0]
        return chunk
    return ""


def parse_world_setting(text: str) -> WorldSetting:
    """从 world_bible.md 抽出可公开写入开场的世界/圈子/秩序。"""
    text = WORLD_CUT_RE.split(text, maxsplit=1)[0]
    name = _first_clause(_md_field_value(text, "世界名称"), max_len=48)
    life_chunk = _heading_section(text, ("世界名称", "生活形态")) or text
    lifestyle_raw = _md_field_value(life_chunk, "生活形态") or life_chunk
    lifestyle_parts = _nested_labeled_clauses(
        lifestyle_raw, limit=1, structural_only=True
    )
    if not lifestyle_parts:
        clause = _first_clause(lifestyle_raw, max_len=48)
        if clause:
            lifestyle_parts = [clause]
    order_chunk = _heading_section(text, ("权力结构", "日常秩序"))
    order_raw = (
        order_chunk
        or _md_field_value(text, "权力结构与日常秩序")
        or _md_field_value(text, "权力结构")
        or _md_field_value(text, "日常秩序")
    )
    order_parts = _nested_labeled_clauses(order_raw, limit=2, structural_only=True)
    if not order_parts:
        clause = _first_clause(order_raw, max_len=48)
        if clause:
            order_parts = [clause]
    orgs: list[str] = []
    org_section = re.search(
        r"^##\s+[^\n]*(?:组织|派系|社会关系)[^\n]*\n(.*?)(?=^##\s+|\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if org_section:
        for heading in CARD_HEADING_RE.findall(org_section.group(1)):
            org_names, _role = _heading_names(heading)
            if not org_names:
                continue
            label = org_names[0]
            if re.search(r"人物卡|出场错峰", label):
                continue
            if label not in orgs:
                orgs.append(label)
            if len(orgs) >= 4:
                break
    return WorldSetting(
        name=name,
        lifestyle="；".join(lifestyle_parts),
        order="；".join(order_parts),
        orgs=orgs,
    )


def _resolve_bible_path(explicit: Path | None, workspace: Path, filename: str) -> Path | None:
    path = explicit or (workspace / filename)
    path = path.expanduser()
    if not path.is_file():
        return None
    return path.resolve()


def load_character_roster(workspace: Path, path: Path | None = None) -> list[Character]:
    found = _resolve_bible_path(path, workspace, "character_bible.md")
    if not found:
        logger.warning("未找到 character_bible.md，跳过人物身份交代")
        return []
    roster = parse_character_roster(found.read_text(encoding="utf-8"))
    if not roster:
        logger.warning("character_bible.md 未能解析出人物卡：%s", found)
    else:
        logger.info("已加载人物身份 %s 人 ← %s", len(roster), found)
    return roster


def load_world_setting(workspace: Path, path: Path | None = None) -> WorldSetting:
    if path is None:
        enriched = workspace / "world_bible_enriched.md"
        if enriched.is_file():
            path = enriched
    found = _resolve_bible_path(path, workspace, "world_bible.md")
    if not found:
        logger.warning("未找到 world_bible.md，跳过世界背景交代")
        return WorldSetting()
    setting = parse_world_setting(found.read_text(encoding="utf-8"))
    if not setting.prompt_block():
        logger.warning("world_bible.md 未能解析出公开设定：%s", found)
    else:
        logger.info("已加载世界公开设定 ← %s", found)
    return setting


def _name_index(body: str, names: list[str]) -> int:
    hits = [body.find(n) for n in names]
    hits = [i for i in hits if i >= 0]
    return min(hits) if hits else -1


def compute_first_appearances(
    all_eps: list[Episode],
    roster: list[Character],
) -> dict[str, list[Character]]:
    """按正文首次点名，统计每集新出场人物。"""
    debuts: dict[str, list[Character]] = {ep.eid: [] for ep in all_eps}
    remaining = list(roster)
    for ep in all_eps:
        found: list[tuple[int, Character]] = []
        still: list[Character] = []
        for char in remaining:
            idx = _name_index(ep.body, char.names)
            if idx >= 0:
                found.append((idx, char))
            else:
                still.append(char)
        found.sort(key=lambda x: x[0])
        debuts[ep.eid] = [c for _, c in found]
        remaining = still
    return debuts


def format_roster_block(roster: list[Character]) -> str:
    if not roster:
        return "（无人设文件，不要编造身份；非第一集正文原样输出）"
    return "\n".join(c.prompt_line() for c in roster)


def format_world_block(world: WorldSetting | None) -> str:
    if world is None:
        world = WorldSetting()
    block = world.prompt_block()
    return block or "（无世界观文件，不要编造世界背景）"


def build_episodes_block(
    batch: list[Episode],
    all_eps: list[Episode],
    debuts: dict[str, list[Character]] | None = None,
    world: WorldSetting | None = None,
) -> str:
    by_id = {ep.eid: ep for ep in all_eps}
    first_eid = all_eps[0].eid if all_eps else ""
    debuts = debuts or {}
    has_world = bool(world and world.prompt_block())
    parts: list[str] = []
    for ep in batch:
        n = episode_sort_key(ep)
        nxt = by_id.get(f"E{n + 1}")
        nxt_open = next_opening(nxt.body) if nxt else "（无下一集，本集为收束）"
        new_chars = debuts.get(ep.eid, [])
        if ep.eid == first_eid:
            world_hint = "开场织入世界/圈子/日常秩序，" if has_world else ""
            if new_chars:
                names = "、".join(c.primary for c in new_chars)
                intro_task = (
                    f"第一集：{world_hint}并用一两句话交代处境与职责，"
                    f"在首次点名时点明身份。本集需交代：{names}。"
                )
            else:
                intro_task = f"第一集：{world_hint}交代已出场人物的身份与职责。"
        elif new_chars:
            lines = "；".join(f"{c.primary}（{c.identity or c.role}）" for c in new_chars)
            intro_task = f"非第一集，仅在首次点名处用半句点明：{lines}。其余人物不要再介绍。"
        else:
            intro_task = "本集无新人物首次出场，正文原样输出，不要加背景介绍。"
        parts.append(
            f"### {ep.eid}：{ep.title}\n"
            f"【身份交代任务】{intro_task}\n\n"
            f"【正文原文】\n{ep.body}\n\n"
            f"【反转原文】\n{ep.reversal}\n\n"
            f"【钩子原文】\n{ep.hook}\n\n"
            f"【下一集开头（对照检查钩子是否接得上；接不上必须改写本集钩子，勿写入正文）】\n{nxt_open}\n"
        )
    return "\n".join(parts)


def render_markdown(title: str, episodes: list[dict]) -> str:
    lines = [f"# {title}", ""]
    for i, ep in enumerate(episodes):
        eid = str(ep.get("id", "")).strip()
        etitle = str(ep.get("title", "")).strip()
        body = _normalize_ws(str(ep.get("body", "")))
        reversal = _normalize_ws(str(ep.get("reversal", "")))
        hook = _normalize_ws(str(ep.get("hook", "")))
        lines.append(f"## {eid}：{etitle}")
        lines.append("")
        lines.append("【正文】")
        lines.append(body)
        lines.append("")
        lines.append("【反转】")
        lines.append(reversal)
        lines.append("")
        lines.append("【钩子】")
        lines.append(hook)
        if i < len(episodes) - 1:
            lines.append("")
            lines.append("---")
            lines.append("")
    lines.append("")
    return "\n".join(lines)


def _strip_field_labels(text: str) -> str:
    """兜底去掉残留字段标签，压成更干净的一句话。"""
    text = text.strip()
    # 去掉「反转ID：R01 / 反转类型：xxx」这类前缀链
    text = re.sub(
        r"(?:反转ID|钩子ID|反转类型|钩子类型|反转前判断|翻转事实|立即后果|"
        r"铺垫位置|爆发位置|切断点|悬而未决|下一集必须承接)\s*[：:]\s*",
        "",
        text,
    )
    text = re.sub(r"\s*/\s*", "；", text)
    text = re.sub(r"[；]{2,}", "；", text)
    return text.strip(" ；/")


def validate_result(
    batch: list[Episode],
    data: dict,
    *,
    intro_enabled: bool = True,
) -> list[dict]:
    items = data.get("episodes")
    if not isinstance(items, list) or len(items) != len(batch):
        raise ValueError(
            f"模型返回集数不符：期望 {len(batch)}，得到 "
            f"{len(items) if isinstance(items, list) else type(items)}"
        )
    out: list[dict] = []
    for src, item in zip(batch, items):
        if not isinstance(item, dict):
            raise ValueError(f"{src.eid} 返回项不是对象")
        eid = str(item.get("id") or src.eid).strip()
        title = str(item.get("title") or src.title).strip()
        reversal = _strip_field_labels(str(item.get("reversal") or ""))
        hook = _strip_field_labels(str(item.get("hook") or ""))
        if not reversal or not hook:
            raise ValueError(f"{eid} 缺反转/钩子")
        # 若模型仍输出斜杠多字段，再压成一句可读文本
        if reversal.count("；") >= 4 and len(reversal) > 80:
            # 取中间翻转事实附近：前判断；翻转；后果
            parts = [p for p in reversal.split("；") if p.strip()]
            if len(parts) >= 3:
                reversal = f"{parts[1]}，{parts[2]}"
        body = _normalize_ws(str(item.get("body") or ""))
        if not intro_enabled:
            body = src.body
        elif not body:
            logger.warning("%s 未返回正文，回退原文", eid)
            body = src.body
        elif src.body and len(body) < max(30, int(len(src.body) * 0.55)):
            logger.warning("%s 正文改写过短，回退原文", eid)
            body = src.body
        out.append(
            {
                "id": eid,
                "title": title,
                "body": body,
                "reversal": reversal,
                "hook": hook,
            }
        )
    return out


def postprocess_batch(
    batch: list[Episode],
    all_eps: list[Episode],
    *,
    model: str,
    temperature: float,
    use_cache: bool = True,
    roster: list[Character] | None = None,
    debuts: dict[str, list[Character]] | None = None,
    world: WorldSetting | None = None,
) -> list[dict]:
    roster = roster or []
    world = world or WorldSetting()
    prompt = POSTPROCESS_PROMPT.format(
        world_block=format_world_block(world),
        roster_block=format_roster_block(roster),
        episodes_block=build_episodes_block(
            batch, all_eps, debuts=debuts, world=world
        ),
    )
    _, text = code_lab(
        prompt,
        model=model,
        temperature=temperature,
        use_cache=use_cache,
    )
    data = extract_json_from_advice_file(text)
    if not data:
        raise RuntimeError("无法从模型响应中解析 JSON")
    intro_enabled = bool(roster) or bool(world.prompt_block())
    return validate_result(batch, data, intro_enabled=intro_enabled)


def file_title(path: Path, episodes: list[Episode]) -> str:
    if episodes:
        a, b = episode_sort_key(episodes[0]), episode_sort_key(episodes[-1])
        return f"E{a}-E{b} 逐集详细大纲（后处理）"
    return path.stem


def output_path(src: Path, output_dir: Path, inplace: bool) -> Path:
    if inplace:
        return src
    # episodes_E1_E10.md -> episodes_post_E1_E10.md
    name = src.name
    if name.startswith("episodes_"):
        name = "episodes_post_" + name[len("episodes_") :]
    else:
        name = f"post_{name}"
    return output_dir / name


def load_all_episodes(files: list[Path]) -> tuple[dict[Path, list[Episode]], list[Episode]]:
    by_file: dict[Path, list[Episode]] = {}
    all_eps: list[Episode] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        eps = parse_episodes(text)
        if not eps:
            logger.warning("跳过无法解析的文件：%s", path)
            continue
        by_file[path] = eps
        all_eps.extend(eps)
    all_eps.sort(key=episode_sort_key)
    return by_file, all_eps


def run(
    workspace: Path,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    output_dir: Path | None = None,
    inplace: bool = False,
    only: list[str] | None = None,
    use_cache: bool = True,
    character_bible: Path | None = None,
    world_bible: Path | None = None,
) -> list[Path]:
    workspace = workspace.resolve()
    if not workspace.is_dir():
        raise FileNotFoundError(f"工作区不存在：{workspace}")

    out_dir = (output_dir or workspace).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_episode_files(workspace)
    if only:
        wanted = set(only)
        files = [p for p in files if p.name in wanted or p.stem in wanted]
    if not files:
        raise FileNotFoundError(f"未找到 episodes_*.md：{workspace}")

    # 钩子衔接需要跨文件的下一集开头，因此始终加载工作区内全部 episodes
    all_files = find_episode_files(workspace)
    _, all_eps = load_all_episodes(all_files)
    by_file, _ = load_all_episodes(files)
    roster = load_character_roster(workspace, character_bible)
    world = load_world_setting(workspace, world_bible)
    debuts = compute_first_appearances(all_eps, roster)
    for ep in all_eps:
        names = [c.primary for c in debuts.get(ep.eid, [])]
        if names:
            logger.info("%s 首次出场：%s", ep.eid, "、".join(names))
    logger.info("共处理 %s 个文件、全库 %s 集可供钩子衔接", len(by_file), len(all_eps))

    written: list[Path] = []
    for path, batch in by_file.items():
        logger.info("处理 %s（%s 集）…", path.name, len(batch))
        result = postprocess_batch(
            batch,
            all_eps,
            model=model,
            temperature=temperature,
            use_cache=use_cache,
            roster=roster,
            debuts=debuts,
            world=world,
        )
        md = render_markdown(file_title(path, batch), result)
        dest = output_path(path, out_dir, inplace=inplace)
        if inplace:
            backup = path.with_suffix(path.suffix + ".bak")
            if not backup.exists():
                backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
                logger.info("已备份原文 → %s", backup.name)
        dest.write_text(md, encoding="utf-8")
        logger.info("已写入 %s", dest)
        written.append(dest)
    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "后处理 episodes_*.md：概括反转/钩子为一句话；钩子接不上下一集则改写本集钩子；"
            "正文按 character_bible / world_bible 补公开背景与人物身份"
        )
    )
    p.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help=f"含 episodes_*.md 的工作区（默认：{DEFAULT_WORKSPACE}）",
    )
    p.add_argument(
        "--character-bible",
        type=Path,
        default=None,
        help="人物设定集路径（默认：<workspace>/character_bible.md）",
    )
    p.add_argument(
        "--world-bible",
        type=Path,
        default=None,
        help="世界观设定集路径（默认：<workspace>/world_bible.md）",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认写回 workspace，文件名 episodes_post_*）",
    )
    p.add_argument(
        "--inplace",
        action="store_true",
        help="原地覆盖 episodes_*.md（首次会写 .bak 备份）",
    )
    p.add_argument("--model", default=DEFAULT_MODEL, help="LLM 模型名")
    p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="采样温度",
    )
    p.add_argument(
        "--only",
        nargs="+",
        help="只处理指定文件名，如 episodes_E1_E10.md",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用 LLM 本地缓存，强制重新生成",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    try:
        paths = run(
            args.workspace,
            model=args.model,
            temperature=args.temperature,
            output_dir=args.output_dir,
            inplace=args.inplace,
            only=args.only,
            use_cache=not args.no_cache,
            character_bible=args.character_bible,
            world_bible=args.world_bible,
        )
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    print("完成，产出：")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())



# python3 /data/flux/zhangruizhi/agentx_v4_publish/后处理.py \
#   --workspace /data/flux/zhangruizhi/agentx_v4_publish/agent_workspace备用2 \
#   --character-bible /data/flux/zhangruizhi/agentx_v4_publish/agent_workspace1/character_bible.md \
#   --world-bible /data/flux/zhangruizhi/agentx_v4_publish/agent_workspace1/world_bible.md \
#   --only episodes_E11_E20.md