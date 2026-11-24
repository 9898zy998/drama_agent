方法：
用框架（每个模块包含judge agent）：
- 故事梗概（skillopt优化）
- 人物设计
- 通过感情关系库来丰富人物之间的互动
- 故事计划表
- 大纲生成
- 分集内容

## 大纲自检与验收

`python agent.py --input-file 世界观.txt` 默认启用大纲 ReAct 自检。模型先看初稿，再逐步选择查前情、替换段内文字或结束自检。自检最多 10 次模型调用，每段最多接受 2 次局部修改。

自检后，Judge 对整篇大纲验收一次。通过后交给分集模块。待复核稿保存为 `outline_E1-E10.candidate.md`，验收结果和自检动作记录在 `outline_judge.json`。

需要复现原有整稿迭代时，使用 `--outline-mode legacy`。同题对照可为两种模式分别指定 `--workspace`。
