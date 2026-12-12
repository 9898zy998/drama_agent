"""调性卡主类型决定主线是否取消每集强制同场。"""

import unittest

from modules.m04_story_plan import (
    _parse_judge_verdict,
    build_story_plan_judge_prompt,
    build_story_plan_worker_prompt,
    story_genre,
)


def _worker(genre: str) -> str:
    return build_story_plan_worker_prompt(
        world_bible="梗概", character_bible="人物", genre=genre,
    )


def _judge(genre: str) -> str:
    return build_story_plan_judge_prompt(source="资料", output="原稿", genre=genre)


class StoryGenreTest(unittest.TestCase):
    def test_primary_type_only(self):
        self.assertEqual(story_genre("- 类型：女性觉醒复仇（主）+ 豪门家庭打脸（次）"), "复仇逆袭")
        self.assertEqual(story_genre("- 类型：都市轻喜（主）+ 欢喜冤家情感拉扯（次）"), "")
        self.assertEqual(story_genre("- 类型：甜宠恋爱（主）+ 豪门权斗（次）"), "")
        self.assertEqual(story_genre("- 类型：豪门权斗（主）"), "悬疑权谋")
        self.assertEqual(story_genre("- 类型：马甲逆袭（主）"), "身份隐藏")
        self.assertEqual(story_genre("- 类型：悬疑调查（主）"), "悬疑权谋")
        self.assertEqual(story_genre(""), "")

    def test_prompts_drop_forced_copresence(self):
        sweet = _worker("")
        self.assertIn("每一集都要有男女主感情戏", sweet)
        self.assertNotIn("博弈局势", sweet)
        for genre in ("复仇逆袭", "身份隐藏", "悬疑权谋"):
            worker = _worker(genre)
            judge = _judge(genre)
            self.assertNotIn("每一集都要有男女主感情戏", worker)
            self.assertIn("博弈局势", worker)
            self.assertNotIn("必须在同一场", judge)
            self.assertIn("局势变化", judge)
            self.assertIn("不能据此阻断", judge)

    def test_judge_requires_situation_change(self):
        passed = {
            "score": 90,
            "done": True,
            "checks": [
                {"claim": "场景跨集", "blocking": False},
                {"claim": "亲密越级", "blocking": False},
                {"claim": "集尾", "blocking": False},
                {"claim": "动作重复", "blocking": False},
                {"claim": "结局边界", "blocking": False},
                {"claim": "局势变化", "blocking": False},
            ],
        }
        import json
        raw = json.dumps(passed, ensure_ascii=False)
        self.assertTrue(_parse_judge_verdict(raw, separate=True)["done"])
        self.assertEqual(_parse_judge_verdict(raw, separate=True)["missing_checks"], [])
        dropped = dict(passed)
        dropped["checks"] = [item for item in passed["checks"] if item["claim"] != "局势变化"]
        missing = _parse_judge_verdict(json.dumps(dropped, ensure_ascii=False), separate=True)
        self.assertFalse(missing["done"])
        self.assertEqual(missing["missing_checks"], ["局势变化"])
        sweet = _parse_judge_verdict(json.dumps(dropped, ensure_ascii=False), separate=False)
        self.assertNotIn("missing_checks", sweet)
        self.assertTrue(sweet["done"])


if __name__ == "__main__":
    unittest.main()
