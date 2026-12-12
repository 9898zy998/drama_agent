"""模块 9b：误会题材成稿的局部信息差改写（独立后处理，不污染上游）。"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from modules.episode_judges import call_llm
from modules.m01_plan import DEFAULT_EPISODE_MODEL
from modules.m02b_world_reversal import LIBRARY_PATH, _is_gap_row, load_reversal_rows
from prompt_loader import render_prompt
from utils import extract_json_from_advice_file

logger = logging.getLogger(__name__)

EXTRACT_PROMPT_PATH = "stages/09b_gap_extract.md"
REWRITE_PROMPT_PATH = "stages/09b_gap_rewrite.md"

_NARRATION_RE = re.compile(r"误以为|以为|只当|误当|认定|误认为|脑补|看成|听成|错把|当成")
_VIOLENCE_RE = re.compile(r"反拧|拧住|揪.{0,3}衣领|壁咚|扔进暴雨|强力消毒喷雾|强力去污喷雾|狂喷|猛滋")
_QUOTE_RE = re.compile(r"「[^」]*」|“[^”]*”|\"[^\"]*\"")
_OS_RE = re.compile(r"[^\n。！？]*（OS）[^\n。！？]*[。！？]?")
_META_RE = re.compile(r"【重点】\s*[^\n]*(?:改掉|去掉|删掉|替换掉)")


def extract_gap_spec(synopsis: str, *, model: str = DEFAULT_EPISODE_MODEL) -> dict[str, Any]:
    prompt = render_prompt(EXTRACT_PROMPT_PATH, SYNOPSIS=synopsis.strip())
    raw = call_llm(prompt, model=model, temperature=0.1, tag="gap_extract")
    data = extract_json_from_advice_file(raw)
    if not isinstance(data, dict) or not data.get("has_gap"):
        return {"has_gap": False}
    return data


def pick_gap_examples(spec: dict[str, Any], k: int = 4) -> str:
    """从 event_response_tagged.json 里挑带「台词误会：明确案例」的条目作参考。"""
    rows = [r for r in load_reversal_rows(LIBRARY_PATH) if _is_gap_row(r)]
    explicit = [r for r in rows if "台词误会：明确案例" in r.get("标签", [])]
    pool = explicit if len(explicit) >= k else rows
    # 优先选「双方理解」跟本剧身份/雇佣/工作语境相近的
    query_chars = set(json.dumps(spec, ensure_ascii=False))
    def score(row: dict[str, Any]) -> int:
        text = row.get("事件", "") + row.get("备注", "")
        bonus = 10 if any(w in text for w in ("雇", "老板", "总裁", "保姆", "司机", "工作", "服务", "约")) else 0
        return bonus + len(query_chars & set(text))
    chosen = sorted(pool, key=score, reverse=True)[:k]
    blocks = []
    for i, r in enumerate(chosen, 1):
        lines = [ln.strip() for ln in r["备注"].splitlines() if ln.strip().startswith(("原台词", "误会", "双方理解"))]
        blocks.append(f"例{i}：\n- 处境：{r['事件'].replace(chr(10), ' ')}\n- " + "\n- ".join(lines))
    return "\n\n".join(blocks)


def check_rewritten_episodes(text: str, spec: dict[str, Any]) -> list[str]:
    """硬检查：1) 10集齐全；2) 引号外无旁白解释误会词；3) 当面台词（非OS）无禁说破词；4) 无越界动手词。"""
    issues: list[str] = []
    ep_headers = re.findall(r"^## E(\d+)：", text, re.M)
    if len(ep_headers) < 10:
        issues.append(f"集数不完整：只找到 {len(ep_headers)} 集（需要 10 集）")

    # 引号外检查旁白词（允许台词和 OS 引号内部出现）
    outside_quotes = _QUOTE_RE.sub("", text)
    nar_hits = _NARRATION_RE.findall(outside_quotes)
    if nar_hits:
        issues.append(f"引号外仍有解释误会的旁白词（{len(nar_hits)} 处）：{'、'.join(sorted(set(nar_hits)))}。请全部改成台词、动作或（OS），【反转】也不要用「以为」。")

    # 检查当面台词（去掉 OS 句后）是否包含禁说破词
    non_os_text = _OS_RE.sub("", text)
    spoken = " ".join(_QUOTE_RE.findall(non_os_text))
    forbidden = list(spec.get("forbidden_spoken_a") or []) + list(spec.get("forbidden_spoken_b") or [])
    broken = [w for w in forbidden if w and w in spoken]
    if broken:
        issues.append(f"当面台词里说破了身份词：{'、'.join(sorted(set(broken)))}。这些词只能放进（OS）心里话，当面说话必须换成双向共用词。")

    # 检查当面正文（非OS）是否出现把说破物件亮到眼前的词（如家政证书、工会价目表）
    vio_hits = _VIOLENCE_RE.findall(text)
    if vio_hits:
        issues.append(f"仍出现越界动手或强力喷雾描写：{'、'.join(sorted(set(vio_hits)))}。请改成语言交锋或普通喷雾虚张声势。")

    if _META_RE.search(text):
        issues.append("【重点】里出现了「改掉/去掉/删掉」等修改说明，请改成纯粹的拍摄重点。")

    return issues


def rewrite_misunderstanding_episodes(
    episodes_text: str,
    synopsis: str,
    *,
    model: str = DEFAULT_EPISODE_MODEL,
    max_rounds: int = 3,
) -> tuple[str, dict[str, Any], list[str]]:
    """对成稿做局部信息差改写。返回 (新文本, gap_spec, 最终遗留问题)。"""
    spec = extract_gap_spec(synopsis, model=model)
    if not spec.get("has_gap"):
        return episodes_text, spec, []

    examples = pick_gap_examples(spec, k=4)
    feedback = "无"
    current = episodes_text
    issues: list[str] = []

    for round_idx in range(1, max_rounds + 1):
        prompt = render_prompt(
            REWRITE_PROMPT_PATH,
            GAP_SPEC=json.dumps(spec, ensure_ascii=False, indent=2),
            EXAMPLES=examples,
            FEEDBACK=feedback,
            EPISODES=current if round_idx > 1 else episodes_text,
        )
        candidate = call_llm(prompt, model=model, temperature=0.4, tag=f"gap_rewrite_r{round_idx}").strip()
        # Strip accidental markdown fences
        candidate = re.sub(r"^```(?:markdown|md)?\s*\n|\n```\s*$", "", candidate)
        issues = check_rewritten_episodes(candidate, spec)
        logger.info("[模块9b] 第 %d 轮检查问题数：%d", round_idx, len(issues))
        current = candidate
        if not issues:
            break
        feedback = "\n".join(f"- {item}" for item in issues)

    return current, spec, issues
