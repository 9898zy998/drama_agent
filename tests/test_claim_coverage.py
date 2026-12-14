"""原子主张对齐：同一场戏不拆开，写了但接不上仍要补。"""

import unittest

from modules.m04_story_plan import attach_claim_coverage, claim_is_covered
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


if __name__ == "__main__":
    unittest.main()
