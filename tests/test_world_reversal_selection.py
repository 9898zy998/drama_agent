import json
import unittest
from unittest.mock import patch

from modules import m02b_world_reversal as reversal


class WorldReversalSelectionTests(unittest.TestCase):
    def test_scoring_resolves_anchors_before_verification_and_selection(self):
        overview = "钟敏抵达车站。周远已经上车。"
        hits = [
            {"候选": n, "源机制有效": True, "拒绝原因": [], "铺垫句": -1}
            for n in range(1, 5)
        ]
        scores = [
            {
                "id": n,
                "插入位置": position,
                "衔接": "售票员指了指检票口",
                "回应展开": "乘客亮出车票",
                "逻辑性": 95,
                "合理性": 95,
                "接后文": True,
            }
            for n, position in enumerate((1, 99, 2, 1), 1)
        ]
        scores[-1]["回应展开"] = "钟敏昏迷"
        verdict = {
            "源机制一致": True,
            "人物行动成立": True,
            "接后文": True,
            "漏洞": [],
            "逻辑性": 95,
        }

        def fake_judge(prompt, *, expected, **kwargs):
            if prompt == reversal.SCORE_PROMPT_PATH:
                return json.dumps({"候选": scores}, ensure_ascii=False), {}
            self.assertEqual(prompt, reversal.CHECK_PROMPT_PATH)
            self.assertEqual(expected, {1})
            self.assertEqual(hits[0]["铺垫句"], 0)
            return "", {1: verdict}

        with (
            patch.object(reversal, "extract_source_mechanisms"),
            patch.object(reversal, "_story_names", return_value=["钟敏", "周远"]),
            patch.object(reversal, "render_prompt", side_effect=lambda path, **_: path),
            patch.object(reversal, "_call_strict", side_effect=fake_judge),
        ):
            reversal.score_hits(overview, hits, model="test", intents="")

        self.assertIn("插入位置不在当前概述内", hits[1]["拒绝原因"])
        self.assertIn("接在结尾那句后面，会改掉原稿停住的地方", hits[2]["拒绝原因"])
        self.assertTrue(hits[3]["拒绝原因"])
        selected = reversal.select_hits(hits)
        self.assertEqual([hit["候选"] for hit in selected], [1])
        self.assertEqual(
            reversal.assemble_summary(overview, selected),
            "钟敏抵达车站。售票员指了指检票口。乘客亮出车票。周远已经上车。",
        )
