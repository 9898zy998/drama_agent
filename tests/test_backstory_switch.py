"""闪回开关：关掉时分集和正文提示词不再要求写【闪回】。"""

from modules.m07_division import protect_interludes
from prompt_loader import configure_backstory, render_prompt

_FILL = {
    "WORLD_BIBLE": "x",
    "CHARACTER_BIBLE": "x",
    "RETRIEVAL_EMOTION": "x",
    "PREVIOUS_OUTPUT": "x",
    "FEEDBACK": "x",
    "EPISODE_RANGE": "1-10",
    "SHORT_DRAMA_SOCIAL_RULES": "x",
    "DRAMA_QUALITY_RULES": "x",
    "FIDELITY_RULES": "x",
    "WORLDVIEW": "x",
    "EPISODE_TARGET": "",
    "STORY_PLAN": "x",
    "OUTLINE": "x",
    "PREVIOUS": "x",
    "BACKGROUND": "x",
    "LINES": "x",
}


def _division(enabled: bool) -> str:
    configure_backstory(enabled)
    return render_prompt("stages/07_division_pacing.md", **_FILL)


def _plan(enabled: bool) -> str:
    configure_backstory(enabled)
    return render_prompt("stages/04_story_plan.md", **_FILL)


def test_off_removes_flashback_instructions() -> None:
    try:
        division = _division(False)
        plan = _plan(False)
        assert "<!--optional:" not in division
        assert "正文里只用【闪回】" not in division
        assert "不要写【闪回】" in division
        assert "再闪回进入另一种" not in plan
        assert "不要写闪回" in plan
        assert "用"（闪回）"场补前因" not in plan
        _, blocks = protect_interludes("【闪回】旧事。【闪回结束】后来。")
        assert blocks == {}
    finally:
        configure_backstory(False)


def test_on_keeps_flashback_instructions() -> None:
    try:
        division = _division(True)
        plan = _plan(True)
        assert "<!--optional:" not in division
        assert "正文里只用【闪回】" in division
        assert "不要写【闪回】" not in division
        assert "再闪回进入另一种" in plan
        assert "不要写闪回" not in plan
        assert "用"（闪回）"场补前因" in plan
        _, blocks = protect_interludes("【闪回】旧事。【闪回结束】后来。")
        assert list(blocks.values()) == ["【闪回】旧事。【闪回结束】"]
    finally:
        configure_backstory(False)


if __name__ == "__main__":
    test_off_removes_flashback_instructions()
    test_on_keeps_flashback_instructions()
    print("ok")
