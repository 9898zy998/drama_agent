帮我参考/data/flux/zhangruizhi/agentx_v4_publish/agent.py，首先照搬生成计划表的模块1。
utils.py文件不变，其中code_lab是大语言模型调用的接口。
主agent的读取世界观文件,然后对着世界观文件做QA来扩展可能发生的事件（模块2），保持开头和结局走向不变，将世界观中的故事扩充，得到world_bible。
基于扩充的故事梗概，明确人设（包含性格，会做什么，不会做什么，男女主对于对方的感情处于什么阶段）character_bible（模块3）judge agent需要做逻辑性迭代
基于得到故事主线计划生成表story_plan（模块4）judge agent需要做逻辑性迭代
基于这个故事主线，参考感情库，抽取出对应的感情阶段的内容retreive_emotion（模块5）
参考抽取出的感情阶段的互动，生成大纲，输出outline（模块6）,judge agent需要做逻辑性迭代
之后参考钩子库和反转库修改划分每集应该有哪些内容内容division（模块7）judge agent需要做逻辑性迭代
最后每集内容完善出正文 反转 钩子 重点字段，输出episode（模块8）。judge agent需要做逻辑性迭代

所有模块的prompt都放在/data/flux/zhangruizhi/agent_new/prompt里面。
