"""原子主张对齐：同一场戏不拆开，写了但接不上仍要补。"""

import unittest

from pathlib import Path

from modules.m04_story_plan import (
    FLASHBACK_TIME_UNSTATED,
    attach_claim_coverage,
    claim_is_covered,
    normalize_state_break,
    normalize_state_record,
    supplement_fact_records,
    supplement_time_records,
)
from modules.m06_outline import extract_plan_claims


PLAN = """
## 进入状态
- **外部环境**：医院催缴三十万医药费，顾阑珊缺钱。
- **人物目标**：
- 顾阑珊：凑齐弟弟的手术费，不把关系写成买卖。

## 主线
顾阑珊向盛世借三十万，盛世撕掉欠条。这段不要抽成主张。

## 逐集计划

### 第14集：借款
- **起因**：手机亮起催款，顾阑珊决定开口。
- **行动**：顾阑珊放低姿态，请求盛世借款三十万给弟弟垫付手术费。
- **回应**：盛世看着她，没有立刻答应。
- **结果**：盛世答应打款，让她先回去准备家宴。

### 第15集：撕条
- **行动**：顾阑珊递上欠条，盛世当面撕碎。
- **结果**：欠条进了她的掌心，两人没有把这笔钱再谈一遍。
"""


class ClaimCoverageTest(unittest.TestCase):
    def test_missing_claims_do_not_fail_the_judge(self):
        verdict = {"done": True, "feedback": "逻辑通过", "score": 90}
        out = attach_claim_coverage(verdict, {"missing": [{"id": 1}], "hits": []})
        self.assertTrue(out["done"])
        self.assertEqual(out["feedback"], "逻辑通过")
        self.assertEqual(out["claim_hits"], 0)
        self.assertEqual(len(out["missing_claims"]), 1)

    def test_contradiction_still_needs_repair(self):
        self.assertTrue(claim_is_covered(True, True, False))
        self.assertFalse(claim_is_covered(True, True, True))
        self.assertFalse(claim_is_covered(False, True, False))
        self.assertFalse(claim_is_covered(True, False, False))

    def test_outline_claims_keep_one_sentence(self):
        claims = extract_plan_claims(PLAN)
        texts = [item["文本"] for item in claims]
        sources = [item["来源"] for item in claims]
        self.assertIn("顾阑珊放低姿态，请求盛世借款三十万给弟弟垫付手术费", texts)
        self.assertNotIn("顾阑珊放低姿态", texts)
        self.assertNotIn("盛世看着她，没有立刻答应", texts)
        self.assertFalse(any("回应" in source for source in sources))
        self.assertTrue(all("主线" not in source and "起因" not in source for source in sources))
        self.assertTrue(any(source.startswith("进入状态") for source in sources))


BOWL = "沈乐欢伸手去抓碗沿，碗里还剩着汤。"
EMPTY = "沈乐欢把干干净净的空碗举到他眼前。"
FLASH = "三年前她站在老宅门口，手里还拿着那碗汤。"
TEXT = (
    "第13集。" + BOWL + "\n"
    + "【闪回】" + FLASH + "【闪回结束】\n"
    + "第14集。" + EMPTY
)


class StateLedgerTest(unittest.TestCase):
    def test_flashback_place_uses_its_own_time(self):
        record = normalize_state_record(
            {
                "道具或地点": "老宅门口",
                "种类": "地点",
                "时间点": "第14集",
                "位置": "第14集",
                "状态": "她站在老宅门口",
                "依据": FLASH,
            },
            TEXT,
        )
        self.assertIsNotNone(record)
        self.assertTrue(record["闪回"])
        self.assertEqual(record["时间点"], FLASHBACK_TIME_UNSTATED)

    def test_flashback_keeps_a_stated_past_time(self):
        record = normalize_state_record(
            {
                "道具或地点": "汤碗",
                "种类": "道具",
                "时间点": "三年前",
                "位置": "第14集闪回",
                "状态": "汤碗在她手里",
                "依据": FLASH,
            },
            TEXT,
        )
        self.assertEqual(record["时间点"], "三年前")
        self.assertTrue(record["闪回"])

    def test_present_quote_is_not_a_flashback(self):
        record = normalize_state_record(
            {
                "道具或地点": "汤碗",
                "种类": "道具",
                "时间点": "第13集",
                "位置": "第13集",
                "状态": "碗里还剩着汤",
                "依据": BOWL,
            },
            TEXT,
        )
        self.assertFalse(record["闪回"])
        self.assertEqual(record["时间点"], "第13集")

    def test_narrative_fact_kinds_are_kept(self):
        text = "订婚宴次日，顾母将定亲玉镯套在温清栀手腕上。"
        record = normalize_state_record(
            {
                "道具或地点": "定亲玉镯",
                "种类": "已做",
                "时间点": "订婚宴次日",
                "位置": "第21集",
                "状态": "顾母把玉镯戴在温清栀腕上",
                "依据": "顾母将定亲玉镯套在温清栀手腕上",
            },
            text,
        )
        self.assertIsNotNone(record)
        self.assertEqual(record["种类"], "已做")
        known = normalize_state_record(
            {
                "对象": "两人是否见过面",
                "种类": "已知",
                "时间点": "半年前",
                "位置": "第5集闪回",
                "状态": "陆惊蛰当面接过手帕",
                "依据": "原身夏青柠怯生生递来一块洗得发白的粗布手帕",
            },
            "【闪回】原身夏青柠怯生生递来一块洗得发白的粗布手帕。【闪回结束】",
        )
        self.assertEqual(known["种类"], "已知")
        self.assertTrue(known["闪回"])
        self.assertIsNone(
            normalize_state_record(
                {
                    "道具或地点": "心情",
                    "种类": "情绪",
                    "时间点": "第21集",
                    "位置": "第21集",
                    "状态": "她很紧张",
                    "依据": "顾母将定亲玉镯套在温清栀手腕上",
                },
                text,
            )
        )

    def test_quote_outside_the_text_is_dropped(self):
        self.assertIsNone(
            normalize_state_record(
                {
                    "道具或地点": "汤碗",
                    "种类": "道具",
                    "时间点": "第13集",
                    "位置": "第13集",
                    "状态": "碗是空的",
                    "依据": "这里没有这句原文",
                },
                TEXT,
            )
        )

    def test_time_marker_is_recorded_even_if_buried_in_an_object(self):
        text = "屏幕亮起微信群聊弹框，备注显示今晚老同学聚会。数日后宋家客厅内，宋喻清彻底脱离拐杖。"
        buried = normalize_state_record(
            {
                "道具或地点": "手机",
                "种类": "物件",
                "时间点": "这一段",
                "位置": "第54集",
                "状态": "屏幕亮起今晚老同学聚会",
                "依据": "屏幕亮起微信群聊弹框，备注显示今晚老同学聚会",
            },
            text,
        )
        records = supplement_time_records(text, [buried])
        times = [item["道具或地点"] for item in records if item["种类"] == "时间"]
        self.assertIn("今晚", times)
        self.assertIn("数日后", times)

    def test_missed_daylight_meeting_and_slap_are_supplemented(self):
        text = (
            "赵大妈扯着嗓门嚷嚷大白天孤男寡女换衣裳。"
            "陆惊蛰探问自己刚回乡甚至未及谋面的新婚妻子。"
            "陈之炜恼羞成怒猛地扬起巴掌朝周习微扇了过去。"
            "周习微只记挂着唐礼方才替她挡下拳头。"
            "隔壁院墙夜色彻底褪去，晨光初现。"
        )
        records = supplement_fact_records(text, [])
        names = {(item["种类"], item["道具或地点"]) for item in records}
        self.assertIn(("时间", "大白天"), names)
        self.assertTrue(("时间", "晨光初现") in names or ("时间", "晨光") in names)
        self.assertIn(("已知", "未及谋面"), names)
        self.assertIn(("伤处", "巴掌"), names)
        self.assertIn(("伤处", "拳头"), names)

    def test_place_object_injury_done_and_known_are_supplemented(self):
        text = (
            "车子在酒店门前刹停，散席后顾阑珊走向宅门。"
            "随茉准备去二楼茶水间接水，却侧身下楼。"
            "黎千桦反锁铁门，阻断了唯一的逃生通道，两人后来撞开侧门逃走。"
            "徐母拍下亮着偷拍照片的平板电脑，徐溺夺过偷拍照片撕碎。"
            "傅归渡一身黑色骑装，徐溺却攥住西装衣襟。"
            "带血的铁棍砸落在地，随后又写成仍紧握铁棍。"
            "定亲玉镯由顾母套上，后面却写成顾致礼亲手戴上。"
            "手机反扣在床头柜上，白苏苏却看见屏幕。"
            "谢之屿反锁大门，门外的人直接拧开。"
            "白苏苏刮破手臂，后面又写成刮伤的手腕。"
            "宋喻清夺过车钥匙走向车库，随后又抓起车钥匙。"
            "谢迟宣布后续推广全部叫停，后面又说就可以停。"
            "保镖将打手全员按倒在地。"
            "江肆野单膝跪地，闪回里已经单膝跪地。"
            "展馆通知画作均已就位。"
            "陆惊蛰当面登记，接过手帕，按上手印。"
            "江肆野说随茉是正经女朋友，后面又说暂不公开，先收着点。"
        )
        records = supplement_fact_records(text, [])
        names = {(item["种类"], item["道具或地点"]) for item in records}
        self.assertIn(("地点", "酒店门前"), names)
        self.assertTrue(("地点", "走向宅门") in names or ("地点", "宅门") in names)
        self.assertIn(("地点", "二楼茶水间"), names)
        self.assertIn(("地点", "下楼"), names)
        self.assertIn(("地点", "唯一的逃生通道"), names)
        self.assertIn(("地点", "侧门"), names)
        self.assertIn(("物件", "平板电脑"), names)
        self.assertIn(("物件", "偷拍照片"), names)
        self.assertIn(("物件", "骑装"), names)
        self.assertIn(("物件", "西装衣襟"), names)
        self.assertIn(("物件", "铁棍"), names)
        self.assertIn(("物件", "定亲玉镯"), names)
        self.assertTrue(("物件", "反扣在床头柜") in names or ("物件", "反扣") in names)
        self.assertIn(("物件", "反锁"), names)
        self.assertIn(("物件", "拧开"), names)
        self.assertTrue(("伤处", "刮破手臂") in names or ("伤处", "手臂") in names)
        self.assertTrue(("伤处", "刮伤的手腕") in names or ("伤处", "手腕") in names)
        self.assertIn(("已做", "夺过车钥匙"), names)
        self.assertIn(("已做", "抓起车钥匙"), names)
        self.assertIn(("已做", "全部叫停"), names)
        self.assertIn(("已做", "就可以停"), names)
        self.assertIn(("已做", "按倒在地"), names)
        self.assertIn(("已做", "单膝跪地"), names)
        self.assertIn(("已做", "画作均已就位"), names)
        self.assertIn(("已做", "当面登记"), names)
        self.assertIn(("已知", "正经女朋友"), names)
        self.assertIn(("已知", "暂不公开"), names)
        self.assertIn(("已知", "先收着点"), names)

    def test_continuity_rules_keep_the_two_exemptions(self):
        root = Path(__file__).resolve().parents[1]
        judge = (root / "prompt/judges/04_state_continuity.md").read_text(encoding="utf-8")
        ledger = (root / "prompt/stages/04_state_ledger.md").read_text(encoding="utf-8")
        self.assertIn("数日前已办完", judge)
        self.assertIn("下一集开头复现上一集结尾", judge)
        self.assertIn("必须单独记一条时间", ledger)
        self.assertIn("必须单独记一条地点", ledger)
        self.assertIn("必须单独记一条已做", ledger)
        self.assertIn("必须单独记一条已知", ledger)

    def test_break_must_point_at_a_real_sentence(self):
        row = normalize_state_break(
            {
                "道具或地点": "汤碗",
                "上一条": BOWL,
                "下一条": EMPTY,
                "改哪里": "第14集",
                "依据": EMPTY,
                "改法": "改成碗里还剩着汤，她举给宋喻清看",
            },
            TEXT,
        )
        self.assertEqual(row["改哪里"], "第14集")
        self.assertIsNone(
            normalize_state_break(
                {
                    "道具或地点": "汤碗",
                    "上一条": BOWL,
                    "下一条": EMPTY,
                    "改哪里": "第14集",
                    "依据": "凭空写的一句",
                    "改法": "改掉",
                },
                TEXT,
            )
        )


if __name__ == "__main__":
    unittest.main()
