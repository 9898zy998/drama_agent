方法：
用框架（每个模块包含judge agent）：
- 故事梗概（skillopt优化）
- 人物设计
- 通过感情关系库来丰富人物之间的互动
- 故事计划表
- 大纲生成
- 分集内容

## 大纲自检与验收

`python agent.py --input-file 世界观.txt` 默认启用大纲 ReAct 自检。模型每步都能看到当前字数、篇幅缺口和重复段落编号，并自行选择查证、就地补写、删减或结束。删整段时从程序确认的重复组选择一份，程序保留同组其余段落。自检最多 10 次模型调用，每个疑点最多查证 2 次，每段最多接受 2 次局部修改。

自检后，Judge 对整篇大纲验收一次。正文至少需要 1800 个字符，统计包含标点，排除 Markdown 标题和空白字符。通过验收、达到篇幅要求且正文无整段重复时交给分集模块。待复核稿保存为 `outline_E1-E10.candidate.md`，验收结果、实测字数和自检动作记录在 `outline_judge.json`。

需要复现原有整稿迭代时，使用 `--outline-mode legacy`。同题对照可为两种模式分别指定 `--workspace`。

### 用本地模型测试大纲

启动兼容 `/v1/chat/completions` 并支持 JSON Schema 响应的服务，例如 llama.cpp。安装 Python 依赖 `diskcache` 和 `json-repair`。将已有的大纲输入放在独立工作区，把下例的模型名替换为服务返回的模型 ID。

```powershell
$env:DRAMA_LLM_BASE_URL = 'http://127.0.0.1:18080/v1'
python -c "from modules.m06_outline import run_outline; print(run_outline('agent_workspace_local', model='qwen3-4b'))"
```
