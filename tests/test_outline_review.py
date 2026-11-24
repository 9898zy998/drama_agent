import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import agent
from modules.m01_plan import Plan
from modules.m06_outline import OutlineNeedsReview, run_outline
from modules.outline_review import review_outline


DRAFT = "# outline\n\n何芝把骨灰盒放在桌边。\n\n温凝拿回了盒子。\n\n何芝无法再以盒子要挟温凝。"
LONG_DRAFT = f"{DRAFT}\n\n{'甲' * 1800}"
BEFORE = "温凝拿回了盒子。"
AFTER = "何芝转身去拦旁人时，温凝从桌边拿回了盒子。"
PASS = '{"done":true,"score":91,"feedback":"通过"}'
FINISH = '{"action":"finish"}'


def action(name, **fields):
    return json.dumps({"action": name, **fields}, ensure_ascii=False)


class OutlineReviewTests(unittest.TestCase):
    def test_review_sees_length_and_duplicate_updates_after_its_own_actions(self):
        repeated = "温凝仔细核对何芝留下的所有凭证，并请证人当面说明那份记录的来历。她把核对结果交给了参与表决的董事。"
        draft = f"# outline\n\n{BEFORE}\n\n{repeated}\n\n{repeated}\n\n何芝失去筹码。"
        initial_count = len(BEFORE) + 2 * len(repeated) + len("何芝失去筹码。")
        minimum = initial_count + 10
        states = []

        def choose_action(prompt):
            state = json.loads(prompt.rsplit("\n\n", 1)[1])
            states.append(state)
            if len(states) == 1:
                self.assertEqual(state["body_chars_shortfall"], 10)
                self.assertEqual(state["repeated_paragraphs"], [[2, 3]])
                return action("delete_duplicate", paragraph=3)
            if len(states) == 2:
                self.assertEqual(state["body_char_count"], initial_count - len(repeated))
                self.assertEqual(state["body_chars_shortfall"], 10 + len(repeated))
                self.assertEqual(state["repeated_paragraphs"], [])
                self.assertNotIn("3", state["paragraphs"])
                self.assertIn("4", state["paragraphs"])
                return action("delete_duplicate", paragraph=2)
            if len(states) == 3:
                self.assertIn("只可删除 repeated_paragraphs", state["observations"][-1]["error"])
                return action("patch_segment", paragraph=1, issue="补足交接", evidence=BEFORE, before=BEFORE, after=AFTER)
            self.assertEqual(state["body_chars_shortfall"], 10 + len(repeated) - (len(AFTER) - len(BEFORE)))
            return action("close_issue", resolution="fixed") if len(states) == 4 else FINISH

        review = review_outline(
            draft, sources={}, call_model=choose_action, require_reversal=True, min_body_chars=minimum
        )
        self.assertEqual(review.body, f"# outline\n\n{AFTER}\n\n{repeated}\n\n何芝失去筹码。")
        self.assertEqual(review.body_char_count, initial_count - len(repeated) + len(AFTER) - len(BEFORE))
        self.assertEqual([entry["action"] for entry in review.actions], [
            "delete_duplicate", "rejected", "patch_segment", "close_issue", "finish",
        ])

    def test_out_of_scope_actions_cannot_modify_the_draft(self):
        responses = iter([
            action("read_context", paragraph=2, issue="盒子如何转手", evidence=BEFORE, source="outline", radius=3),
            action("patch_segment", paragraph=2, issue="盒子如何转手", evidence=BEFORE, before=BEFORE, after="新段\n\n次段"),
            action("patch_segment", paragraph=2, issue="盒子如何转手", evidence=BEFORE, before="何芝把骨灰盒放在桌边。", after=AFTER),
            FINISH,
        ])
        review = review_outline(
            DRAFT, sources={}, call_model=lambda _: next(responses), require_reversal=True
        )
        self.assertEqual(review.body, DRAFT)
        self.assertEqual([entry["action"] for entry in review.actions], ["rejected"] * 3 + ["finish"])

    def test_budget_preserves_open_issue(self):
        responses = iter([
            action("read_context", paragraph=2, issue="盒子如何转手", evidence=BEFORE, source="outline"),
            action("patch_segment", paragraph=1, before="何芝", after="旁人"),
        ])
        review = review_outline(
            DRAFT, sources={}, call_model=lambda _: next(responses), require_reversal=True, max_steps=2
        )
        self.assertEqual(review.body, DRAFT)
        self.assertEqual(review.stop_reason, "budget_exhausted")
        self.assertEqual(review.unresolved, [{"paragraph": 2, "issue": "盒子如何转手", "evidence": BEFORE}])

    def test_model_can_patch_directly_and_per_paragraph_limit_is_enforced(self):
        second = "温凝趁何芝转身，从桌边拿回了盒子。"
        responses = iter([
            action("patch_segment", paragraph=2, issue="盒子如何转手", evidence=BEFORE, before=BEFORE, after=AFTER),
            action("patch_segment", paragraph=2, before=AFTER, after=second),
            action("patch_segment", paragraph=2, before=second, after="改写第三次。"),
            action("close_issue", resolution="fixed"),
            FINISH,
        ])
        review = review_outline(
            DRAFT, sources={}, call_model=lambda _: next(responses), require_reversal=True
        )
        self.assertEqual(review.body, DRAFT.replace(BEFORE, second))
        self.assertEqual(review.actions[2]["action"], "rejected")

    def test_evidence_and_distinct_read_budget_are_enforced(self):
        lookup = action("read_context", paragraph=2, source="story_plan", query="盒子")
        responses = iter([
            action("read_context", paragraph=2, issue="电话", evidence="打电话", source="outline"),
            action("read_context", paragraph=2, issue="盒子如何转手", evidence=BEFORE, source="story_plan", query="盒子"),
            lookup,
            action("read_context", paragraph=2, source="outline"),
            action("read_context", paragraph=2, source="outline", radius=2),
            action("close_issue", resolution="unresolved"),
            FINISH,
        ])
        review = review_outline(
            DRAFT, sources={"story_plan": DRAFT}, call_model=lambda _: next(responses), require_reversal=True
        )
        self.assertEqual(
            [entry["action"] for entry in review.actions],
            ["rejected", "read_context", "rejected", "read_context", "rejected", "close_issue", "finish"],
        )

    def test_identical_consecutive_rejected_actions_stop_early(self):
        invalid = action("read_context", paragraph="2", issue="盒子如何转手", evidence=BEFORE, source="outline")
        review = review_outline(
            DRAFT, sources={}, call_model=lambda _: invalid, require_reversal=True
        )
        self.assertEqual(review.stop_reason, "repeated_invalid_action")
        self.assertEqual(len(review.actions), 2)
        self.assertEqual(review.body, DRAFT)


class OutlineIntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Path(folder.name)
        (self.workspace / "world_bible.md").write_text("温凝和何芝争夺骨灰盒。", encoding="utf-8")
        (self.workspace / "story_plan.md").write_text(
            "何芝已把骨灰盒放在桌边。温凝夺回盒子后，何芝失去筹码。", encoding="utf-8"
        )

    def test_model_observes_evidence_then_patches_before_the_only_judge(self):
        calls = []

        def fake_llm(prompt, model, temperature, *, request_attempts=3, response_schema=None):
            if prompt.startswith("# 大纲作者自检"):
                state = json.loads(prompt.rsplit("\n\n", 1)[1])
                self.assertEqual(request_attempts, 1)
                self.assertIsNotNone(response_schema)
                self.assertFalse(state["require_reversal"])
                self.assertNotIn("retrieval_reversal", state["sources"])
                self.assertEqual(state["min_body_chars"], 1800)
                calls.append("react")
                if state["remaining_calls"] == 10:
                    self.assertIn(BEFORE, state["paragraphs"]["2"])
                    return action(
                        "read_context", paragraph=2, issue="盒子如何转手", evidence=BEFORE,
                        source="story_plan", query="骨灰盒",
                    )
                if state["remaining_calls"] == 9:
                    self.assertIn("放在桌边", state["observations"][0]["excerpts"][0])
                    return action("patch_segment", paragraph=2, before=BEFORE, after=AFTER)
                if state["remaining_calls"] == 8:
                    self.assertEqual(state["paragraphs"]["2"], AFTER)
                    return action("close_issue", resolution="fixed")
                return FINISH
            if prompt.startswith("# outline 逻辑 Judge"):
                calls.append("judge")
                self.assertEqual(request_attempts, 1)
                self.assertIn(AFTER, prompt)
                self.assertNotIn(BEFORE, prompt)
                self.assertIn("结束状态", prompt)
                return PASS
            calls.append("draft")
            return LONG_DRAFT

        with patch("modules.m06_outline._call_llm", side_effect=fake_llm):
            result = run_outline(self.workspace, use_emotion=False, use_reversal=False)

        self.assertEqual(calls, ["draft", "react", "react", "react", "react", "judge"])
        self.assertEqual(result.read_text(encoding="utf-8"), LONG_DRAFT.replace(BEFORE, AFTER))
        meta = json.loads((self.workspace / "outline_judge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "approved")
        self.assertEqual(meta["self_review"]["stop_reason"], "finished")

    def test_invalid_final_verdict_saves_candidate_and_blocks_division(self):
        worldview = self.workspace / "worldview.txt"
        worldview.write_text("温凝找回骨灰盒。", encoding="utf-8")
        approved = self.workspace / "outline_E1-E10.md"
        approved.write_text("上一次已通过的大纲", encoding="utf-8")
        plan_store = self.workspace / "plans"
        cli_args = [
            "agent.py", "--input-file", str(worldview), "--workspace", str(self.workspace),
            "--plan-store", str(plan_store), "--plan-id", "test",
            "--no-emotion", "--no-reversal",
        ]
        with (
            patch("sys.argv", cli_args),
            patch("agent.run_module2_world_bible"),
            patch("agent.run_module3_character_bible"),
            patch("agent.run_module4_story_plan"),
            patch("agent.run_module7_division") as divide,
            patch("modules.m06_outline._call_llm", side_effect=[
                LONG_DRAFT, FINISH, '{"done":"false","score":99}',
            ]) as llm,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(OutlineNeedsReview) as result:
                agent.main()

        self.assertEqual(llm.call_count, 3)
        divide.assert_not_called()
        candidate = self.workspace / "outline_E1-E10.candidate.md"
        self.assertEqual(result.exception.candidate_path, candidate)
        self.assertEqual(candidate.read_text(encoding="utf-8"), LONG_DRAFT)
        self.assertEqual(approved.read_text(encoding="utf-8"), "上一次已通过的大纲")
        meta = json.loads((self.workspace / "outline_judge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "needs_review")
        self.assertEqual(meta["output"], str(candidate))
        plan = Plan.from_dict(json.loads((plan_store / "plan_test.json").read_text(encoding="utf-8")))
        self.assertEqual(plan.status, "needs_review")
        outline_step = next(step for step in plan.steps if step.step_type == "outline_batch")
        self.assertEqual(outline_step.status, "needs_review")
        self.assertEqual(outline_step.result, str(candidate))

    def test_exact_repeated_paragraphs_are_held_even_if_judge_accepts(self):
        paragraph = "何芝转身去拦旁人时，温凝从桌边拿回了盒子。温凝接着用刚收来的证据逼何芝承认买凶。何芝终于让路。"
        repeated_draft = f"{LONG_DRAFT}\n\n{paragraph}\n\n{paragraph}"
        with patch(
            "modules.m06_outline._call_llm", side_effect=[repeated_draft, FINISH, PASS]
        ) as llm:
            with self.assertRaises(OutlineNeedsReview):
                run_outline(self.workspace, use_emotion=False, use_reversal=False)

        self.assertEqual(llm.call_count, 3)
        self.assertFalse((self.workspace / "outline_E1-E10.md").exists())
        meta = json.loads((self.workspace / "outline_judge.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["repeated_paragraphs"], [[5, 6]])
        self.assertTrue(meta["judge_done"])
        self.assertFalse(meta["done"])

    def test_no_valid_self_review_is_held_even_if_judge_accepts(self):
        with patch("modules.m06_outline._call_llm", side_effect=[LONG_DRAFT, "", PASS]) as llm:
            with self.assertRaisesRegex(OutlineNeedsReview, "未执行有效的自检动作"):
                run_outline(self.workspace, use_emotion=False, use_reversal=False)
        self.assertEqual(llm.call_count, 3)
        self.assertFalse((self.workspace / "outline_E1-E10.md").exists())

    def test_body_length_threshold_applies_after_exactly_one_judge(self):
        for count in (0, 1799, 1800):
            with self.subTest(body_char_count=count):
                draft = "# 大纲标题\n\n## 小节标题"
                if count:
                    draft += "\n\n" + "甲 " * (count - 1) + "。"
                responses = [draft, FINISH, PASS] if count else [draft, PASS]
                with patch("modules.m06_outline._call_llm", side_effect=responses) as llm:
                    if count < 1800:
                        with self.assertRaisesRegex(OutlineNeedsReview, "正文篇幅不足") as pending:
                            run_outline(self.workspace, use_emotion=False, use_reversal=False)
                        self.assertTrue(pending.exception.candidate_path.is_file())
                        self.assertFalse((self.workspace / "outline_E1-E10.md").exists())
                    else:
                        result = run_outline(self.workspace, use_emotion=False, use_reversal=False)
                        self.assertTrue(result.is_file())

                meta = json.loads((self.workspace / "outline_judge.json").read_text(encoding="utf-8"))
                self.assertEqual(llm.call_count, len(responses))
                self.assertEqual(llm.call_args.kwargs["request_attempts"], 1)
                self.assertEqual(meta["body_char_count"], count)
                self.assertEqual(meta["min_body_chars"], 1800)
                self.assertEqual(meta["body_length_ok"], count == 1800)
                self.assertEqual(meta["status"], "approved" if count == 1800 else "needs_review")
                self.assertTrue(meta["judge_done"])

    def test_legacy_mode_keeps_whole_draft_retry(self):
        with (
            patch("modules.m06_outline._call_llm", side_effect=[DRAFT, DRAFT.replace(BEFORE, AFTER)]) as writer,
            patch("modules.m06_outline.review_outline") as react,
            patch("modules.m06_outline.judge_outline", side_effect=[
                {"done": False, "score": 60, "feedback": "补全交接"},
                {"done": True, "score": 90, "feedback": "通过"},
            ]) as judge,
        ):
            result = run_outline(
                self.workspace, use_emotion=False, use_reversal=False, outline_mode="legacy"
            )
        react.assert_not_called()
        self.assertEqual(judge.call_count, 2)
        self.assertIn("补全交接", writer.call_args.args[0])
        self.assertEqual(result.read_text(encoding="utf-8"), DRAFT.replace(BEFORE, AFTER))
