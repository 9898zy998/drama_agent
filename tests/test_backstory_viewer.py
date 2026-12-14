import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import m06b_backstory as story
from modules import m07_division as division
from modules.m09_episode_polish import extract_language
from prompt_loader import configure_backstory


FLASH = "【闪回】夏青柠翻书念道：“七十年代，夏青柠跟陆惊蛰领过证，却素未谋面。”【闪回结束】"
SETTINGS = dict(WORLD_BIBLE="隐藏的世界观", CHARACTER_BIBLE="隐藏的人物卡", STORY_PLAN="隐藏的计划")


def review(text, opening=True):
    return story.review_first_view(text, SETTINGS, opening=opening, model="w", judge_model="j", temperature=0)


class ViewerTest(unittest.TestCase):
    @patch.object(story, "call_llm", return_value='{"疑问":[],"理解":[],"矛盾":[]}')
    def test_blind_read_has_prefix_but_not_future_or_notes(self, llm):
        text = "# 剧名会泄底\n她推开门。\n屋里有人。"
        self.assertEqual(review(text)[0], text)
        first, second = [c.args[0] for c in llm.call_args_list if c.kwargs["tag"] == "backstory_viewer"]
        self.assertIn("她推开门", first)
        self.assertNotIn("屋里有人", first)
        self.assertIn("她推开门", second)
        self.assertIn("屋里有人", second)
        self.assertNotIn("剧名会泄底", second)
        for setting in SETTINGS.values():
            self.assertNotIn(setting, second)
        review("新邻居来了。", opening=False)
        self.assertIn("这是续集", llm.call_args.args[0])

    def test_opening_range_and_single_paragraph(self):
        self.assertFalse(story.is_opening("# 第11-20集", "### 第1集"))
        self.assertFalse(story.is_opening("", "### 第11集"))
        self.assertTrue(story.is_opening("# 第1-10集", ""))
        events = story.split_events("她醒了。" * story.WINDOW + FLASH)
        self.assertNotIn(events[-1], story.opening_events(events))

    def test_reading_alone_passes_in_both_directions(self):
        events = story.split_events("她醒来。")
        data = {"替换": [{"id": 1, "正文": FLASH + "她醒来。", "解决": [1]}]}
        self.assertEqual(story._viewer_edits(data, events, [{"id": 1}])[0][1], FLASH + "她醒来。")
        row = {"类型": "闪回", "视角人物": "夏青柠", "补充": FLASH}
        items, issues = story.build_supplements([(1, "背景", row)], events=events, sources="夏青柠")
        self.assertFalse(issues)
        self.assertEqual(len(items), 1)
        self.assertEqual([e["text"] for e in story.split_events("她翻页，" + FLASH + "她醒来。")],
                         ["她翻页，", FLASH, "她醒来。"])

    def test_invalid_changes(self):
        events = story.split_events("她醒来。")
        for eid, text in [(2, "她醒来。"), (1, "【闪回】断了。"), (1, "【闪回】 【闪回结束】"),
                          (1, "旁白：她是主角。"), (1, "【闪回】" + FLASH + "【闪回结束】"),
                          (1, FLASH + FLASH + "她醒来。")]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                story._viewer_edits({"替换": [{"id": eid, "正文": text, "解决": [1]}]}, events, [{"id": 1}])

    @staticmethod
    def answer(prompt, model, temperature, *, tag):
        return json.dumps({
            "backstory_viewer": {"疑问": [{"id": 1, "问题": "她是谁？"}], "理解": []},
            "backstory_viewer_alignment": {"矛盾": []},
            "backstory_viewer_repair": {"替换": [{"id": 1, "正文": FLASH + "她醒来。", "解决": [1]}]},
            "backstory_viewer_judge": {"通过": model != "j", "问题": "依据不足"},
            "backstory_setup": {"铺垫": []},
        }[tag], ensure_ascii=False)

    def test_rejected_repair_keeps_original_and_records_reason(self):
        with patch.object(story, "call_llm", side_effect=self.answer):
            text, report = review("她醒来。")
        self.assertEqual(text, "她醒来。")
        self.assertEqual(report["edits"], [])
        self.assertIn("依据不足", report["rejected"])
        self.assertTrue(report["remaining"])

    def test_confident_wrong_reading_requires_an_early_edit(self):
        original = "廖主任拉着她叫小媳妇。她甩开他的手。"
        fixed = "廖主任拉住她，她喝道：“我是陆惊蛰的媳妇，放开我！”"
        mismatch = {"id": 1, "观众理解": "她是廖主任的妻子", "编剧本意": "她是陆惊蛰的妻子",
                    "误导依据": "小媳妇", "修改建议": "先交代称谓归属"}
        replies = iter([
            {"保留": [{"id": 1, "原因": "后面再说"}]},
            {"替换": [{"id": 2, "解决": [1], "正文": "她亮出结婚证。"}]},
            {"替换": [{"id": 1, "解决": [1], "正文": fixed}]},
        ])

        def respond(prompt, model, temperature, *, tag):
            if tag == "backstory_viewer":
                self.assertNotIn("陆惊蛰", prompt)
                return '{"疑问":[],"理解":[{"id":1,"理解":"她是廖主任的妻子","依据":"小媳妇"}]}'
            if tag == "backstory_viewer_alignment":
                self.assertEqual(model, "j")
                self.assertIn("她是廖主任的妻子", prompt)
                self.assertIn(SETTINGS["STORY_PLAN"], prompt)
                return json.dumps({"矛盾": [mismatch]})
            if tag == "backstory_viewer_repair":
                self.assertIn(mismatch["编剧本意"], prompt)
                return json.dumps(next(replies))
            self.assertEqual(tag, "backstory_viewer_judge")
            self.assertIn("[1]" + fixed, prompt)
            self.assertIn(mismatch["观众理解"], prompt)
            return '{"通过":true}'

        with patch.object(story, "call_llm", side_effect=respond):
            text, report = review(original)
        self.assertEqual(text, fixed + "她甩开他的手。")
        self.assertFalse(report["questions"])
        self.assertEqual(report["mismatches"], [mismatch])
        self.assertEqual(len(report["rejected"]), 2)
        self.assertFalse(report["remaining"])

    def test_planned_misdirection_stays_when_judge_accepts_it(self):
        text = "她故意叫了声丈夫。"
        with patch.object(story, "call_llm", side_effect=[
            '{"疑问":[],"理解":[{"id":1,"理解":"他们是夫妻","依据":"叫了声丈夫"}]}',
            '{"矛盾":[]}',
        ]) as llm:
            result, report = review(text)
        self.assertEqual(result, text)
        self.assertEqual(llm.call_count, 2)
        self.assertFalse(report["mismatches"])
        self.assertFalse(report["remaining"])

    def test_backward_pass_sees_repaired_outline_and_rerun_uses_original(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(story, "call_llm", side_effect=self.answer), \
                patch.object(story, "load_world_bible", return_value="设定"), \
                patch.object(story, "check_events", return_value=({}, [])) as check:
            workspace = Path(folder)
            (workspace / story.OUTLINE_FILENAME).write_text("她醒来。")
            (workspace / story.STORY_PLAN_FILENAME).write_text("### 第1集")
            for _ in range(2):
                out = story.run_backstory(workspace, worldview="# 第1-10集", model="w", judge_model="judge")
                self.assertEqual(out.read_text(), FLASH + "她醒来。")
                self.assertEqual(check.call_args.args[0], out.read_text())
                self.assertEqual(check.call_args.args[2], [2])
                self.assertEqual(story._load_raw_outline(workspace), "她醒来。")
                report = json.loads((workspace / story.META_FILENAME).read_text())
                self.assertEqual(len(report["viewer"]["edits"]), 1)

    def test_division_checks_narrative_order_and_opening(self):
        configure_backstory(True)
        try:
            _, blocks = division.protect_interludes(FLASH + "后来。" + "【闪回】旧事。【闪回结束】")
            a, b = blocks
            ok = f"## E1\n{a}\n【信息差】\n## E2\n{b}"
            self.assertFalse(division.interlude_issues(ok, blocks, {a}))
            for bad in [f"## E1\n【信息差】{a}\n## E2\n{b}", f"## E1\n正文\n## E2\n{a}{b}",
                        f"## E1\n{b}{a}", f"## E1\n{a}{a}{b}"]:
                self.assertTrue(division.interlude_issues(bad, blocks, {a}))
        finally:
            configure_backstory(False)

    def test_polish_leaves_book_text_alone(self):
        configure_backstory(True)
        try:
            words = extract_language(FLASH + "她问：“廖主任，凭什么扣我的粮？”")
            self.assertEqual([w["原文"] for w in words], ["廖主任，凭什么扣我的粮？"])
        finally:
            configure_backstory(False)

    def test_private_recognition_is_not_repeated_evidence(self):
        text = "他低头看证件。她又递过一份复印件。婚姻关系公开。"
        rows = [{"id": n, "节拍": 1, "类型": "证据", "说明": note, "可删": True}
                for n, note in enumerate(["核对姓名认出妻子", "重复出示", "公开"], 1)]
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(division, "call_llm", return_value=json.dumps({"句子": rows})):
            beats = division.count_beats(text, story.split_events(text), workspace=Path(folder), model="w")
        self.assertEqual([b["可删"] for b in beats], [False, True, False])

    def test_division_never_publishes_a_draft_missing_flashback(self):
        configure_backstory(True)
        try:
            with tempfile.TemporaryDirectory() as folder, \
                    patch.object(division, "load_skill", return_value=""), \
                    patch.object(division, "load_world_bible", return_value=""), \
                    patch.object(division, "call_llm", return_value="## E1\n她醒来。\n【信息差】信息差互动，钩子信息差"):
                p = Path(folder)
                (p / division.STORY_PLAN_FILENAME).write_text("### 第1集")
                (p / division.CHARACTER_BIBLE_FILENAME).write_text("夏青柠")
                (p / division.OUTLINE_FILENAME).write_text(FLASH + "她醒来。")
                with self.assertRaisesRegex(ValueError, "未能保留大纲插叙"):
                    division.run_division(p, episode_count=1, max_retries=1)
                self.assertFalse((p / division.DIVISION_FILENAME).exists())
        finally:
            configure_backstory(False)

    def test_setup_must_be_an_interaction_before_the_payoff(self):
        outline = "苏景年走进餐厅。傅时钦举起酒杯。两人领了证。"
        events = story.split_events(outline)
        bible = "苏景年\n傅时钦"
        solo = {
            "服务": 3, "人物": ["苏景年", "傅时钦"], "类型": "交代",
            "视角人物": "苏景年", "插在": 3, "补充": "苏景年决定彻底斩断过去。",
        }
        items, issues = story.build_setup_items([solo], events=events, sources=bible, character_bible=bible)
        self.assertEqual(items, [])
        self.assertTrue(issues)
        pair = {
            **solo,
            "补充": "苏景年勾住傅时钦的领带问他为什么不表白，傅时钦耳根一红，把酒杯往她面前推了推。",
        }
        items, issues = story.build_setup_items([pair], events=events, sources=bible, character_bible=bible)
        self.assertFalse(issues)
        self.assertEqual(len(items), 1)
        self.assertLessEqual(items[0]["插在id"], items[0]["事件id"])
        late = {**pair, "插在": 1, "服务": 1}
        late["插在"] = 3
        late["服务"] = 1
        items, issues = story.build_setup_items([late], events=events, sources=bible, character_bible=bible)
        self.assertEqual(items, [])
        self.assertTrue(any("晚于" in line for line in issues))
        prompt = (Path(__file__).resolve().parents[1] / "prompt/stages/06b_backstory_check.md").read_text()
        self.assertIn("反派布局也可以用", prompt)
        self.assertNotIn("不用反派布局", prompt)

    def test_settled_relationship_needs_two_reason_flashbacks(self):
        plan = "情感阶段：\n  - 女主 → 男主：在意（开场）\n  - 男主 → 女主：深情（开场）"
        outline = "次日他求婚，她答应后去领证。"
        self.assertIn("类型填闪回", story.liking_gap(outline, plan, []))
        late = "当年办婚礼，婆婆要剪裙子，她钳住对方的手腕。"
        after = {"类型": "闪回", "补充": late}
        self.assertIn("类型填闪回", story.liking_gap(outline + late, plan, [after]))
        earlier = "当年他把位置让给她，她没有接。"
        other = "她替他把话说完，他愣住了。"
        full = earlier + other + outline
        two = [{"类型": "闪回", "补充": earlier}, {"类型": "闪回", "补充": other}]
        self.assertEqual(story.liking_gap(full, plan, two), "")
        self.assertIn("类型填闪回", story.liking_gap("她还在犹豫。", "情感阶段：从动心到确认。", []))
        self.assertEqual(story.liking_gap("她推开他。", plan, []), "")
