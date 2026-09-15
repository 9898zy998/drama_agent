"""双大纲对比评分（Pairwise / A vs B）。"""

from .evaluator_engine import DualEvaluatorEngine

__all__ = ["DualEvaluatorEngine"]


# cd /data/flux/zhangruizhi/agentx_v3_publish

# python -m pinggu.double.evaluate_outline \
#   --outline-a /data/flux/zhangruizhi/agentx_v3_publish/pinggu/sample_outline_agent.txt \
#   --outline-b /data/flux/zhangruizhi/agentx_v3_publish/pinggu/gpt_gen/sample_outline_10_纯爱_gpt.txt\
#   --label-a gpt --label-b gemini \
#   --from 1 --to 10 --genre 纯爱 \
#   --out pinggu/dual_eval.json
# --no-cache