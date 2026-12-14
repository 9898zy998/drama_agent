"""分集切点：在平均节拍窗口里选钩子，并且不让后面几集没得分。"""

from pathlib import Path

from modules.m07_division import (
    _hook_quality,
    _local_hook_feedback,
    balanced_cuts,
)

ROOT = Path(__file__).resolve().parents[1]


def _pack(notes: list[str], *, lasts: set[int] | None = None):
    lasts = lasts or set()
    events = [{"text": note, "last": i in lasts} for i, note in enumerate(notes)]
    beats = [{"节拍": 1, "类型": "交锋", "说明": note, "权重": 1} for note in notes]
    return events, beats


def _plan(notes: list[str], episodes: int, **kwargs) -> str:
    events, beats = _pack(notes, **kwargs)
    _, plan = balanced_cuts("# 大纲\n", episodes, events, beats)
    return plan


def test_hook_rank_matches_the_example():
    samples = {
        "男主突然表白": 3,
        "女主没有回答": 2,
        "女主提出意外条件": 3,
        "男主点头答应": 1,
        "闺蜜突然撞见两人": 3,
        "闺蜜质问两人关系": 2,
        "两人解释清楚": 1,
        "下车进门": 0,
    }
    for note, quality in samples.items():
        beat = {"节拍": 0 if quality == 0 else 1, "类型": "", "说明": note, "权重": 0 if quality == 0 else 1}
        assert _hook_quality({"text": note, "last": True}, beat) == quality


def test_priority_hook_beats_the_paragraph_end():
    notes = [
        "开场见面",
        "两人坐下",
        "男主突然表白",
        "女主没有回答",
        "女主提出意外条件",
        "男主点头答应",
        "闺蜜质问两人关系",
        "两人解释清楚",
        "事情还在往下",
        "又一件事",
        "再一件事",
        "结尾停住",
    ]
    plan = _plan(notes, 2, lasts={5})
    assert "到「女主提出意外条件」，集尾优先钩子" in plan
    assert "（5 个节拍" in plan
    assert "到「男主突然表白」" not in plan


def test_either_priority_hook_inside_the_window_is_acceptable():
    notes = [
        "开场见面",
        "两人坐下",
        "男主突然表白",
        "女主没有回答",
        "女主提出意外条件",
        "男主点头答应",
        "闺蜜突然撞见两人",
        "闺蜜质问两人关系",
        "两人解释清楚",
        "事情还在往下",
        "再一件事",
        "结尾停住",
    ]
    plan = _plan(notes, 2)
    assert (
        "到「女主提出意外条件」，集尾优先钩子" in plan
        or "到「闺蜜突然撞见两人」，集尾优先钩子" in plan
    )
    assert "（3 个节拍" not in plan
    assert "（9 个节拍" not in plan


def test_a_late_hook_cannot_starve_the_last_episode():
    notes = [f"往下演{i}" for i in range(18)]
    notes[14] = "闺蜜突然撞见"
    plan = _plan(notes, 3)
    assert "到「闺蜜突然撞见」" not in plan
    assert plan.count("（6 个节拍") == 3


def test_hook_repair_only_names_the_adjacent_pair():
    feedback = _local_hook_feedback(
        {
            "feedback": "E4 钩子不合格",
            "episode_fixes": {
                "4": "【钩子 Judge】集尾已经兑现",
                "6": "【冲突与情绪密度 Judge】节拍偏少",
            },
        },
        10,
    )
    assert "E4 最后几拍和 E5 最初几拍" in feedback
    assert "E6" not in feedback.split("【钩子局部修复】", 1)[1].split("。", 1)[0]
    assert _local_hook_feedback({"feedback": "结构不行", "episode_fixes": {}}, 10) == "结构不行"


def test_prompts_allow_a_bridge_and_joint_review():
    division = (ROOT / "prompt/stages/07_division_pacing.md").read_text(encoding="utf-8")
    hook = (ROOT / "prompt/judges/episode_dimensions/hook.md").read_text(encoding="utf-8")
    revision = (ROOT / "prompt/judges/episode_dimensions/revision_division_pacing.md").read_text(encoding="utf-8")
    assert "跨集小剧情" in division
    assert "不要继续向后寻找切点" in division
    assert "车载音响" in division
    assert "钩子联合评审" in hook
    assert "只改本集最后几拍与下一集最初几拍" in hook
    assert "相邻两集当作修复单位" in revision
