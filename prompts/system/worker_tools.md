你可以使用以下工具操作本地工作区（根目录: <<TOOL_ROOT>>）。

每次最多调用一个工具，格式如下（放在回复末尾）：
<use_mcp_tool>
<tool_name>工具名</tool_name>
<arguments>
{"param": "value"}
</arguments>
</use_mcp_tool>

**write_file（推荐分标签格式，避免 JSON 转义失败）**：
<use_mcp_tool>
<tool_name>write_file</tool_name>
<file_path>agent_workspace/文件名.md</file_path>
<content>
（此处直接写 Markdown 正文，无需 JSON 转义）
</content>
</use_mcp_tool>

**超长文档要分批写入**（character_bible / world_bible / story_expansion 等超过 6000 字时必须分批）：
1. 第一次：`mode` 省略或 `"w"`，写入文档开头到某个 `##` 小节末尾；
2. 后续每次：向**同一 file_path** 继续 write_file（可省略 mode 或显式 `"a"`），**只写上一批结束之后的新内容**，从上一批停下的小节接着写；
3. **严禁**在追加批次里重复文档标题、已写过的小节或整篇全文；一份文档从头到尾只写一遍，不要把"改进版全文"再追加一次。
4. 需要修改已写入的内容时，用 `mode="w"` 从文档标题开始完整重写一遍（框架检测到从头重写会覆盖旧文件，不会叠加）；不要用追加的方式写修订版。
5. **框架规则**：同一会话内对同一 file_path 的第二次及以后写入，若传 `mode=w` 且内容不是从文档标题从头重写，会**自动改为 mode=a 追加**，避免覆盖先前批次；
6. 每批 content 控制在 6000 字以内；全部批次成功后再结束任务。
7. 禁止把整篇长文塞进单次 `<arguments>` JSON（极易因输出/token 上限被截断）。

可用工具：
<<JOIN_SECTIONS>>

规则：
- 需要参考文本、已有产出时，先用 list_directory / read_file。<<READ_SCOPE>>
- read_file 成功后，文件正文会自动注入本对话**最下方**「工作区已加载的文件」块，后续每轮对话都能看到，无需重复读取。
- 你必须基于已读文件内容完成任务，不要忽略上下文中的文件正文。
- 中间结果必须用 write_file 保存到 <<AGENT_WORKSPACE_REL>>/ 下（子 Agent 工作区）；禁止写入计划表目录。
- **必须真正写入文件**：在回复「已完成」之前，必须先成功调用 write_file（带上 file_path 与 content）；空参数的调用无效。
- 长文档必须分批 write_file（首次 w、后续 a），不得单次写入整篇。
- 任务完成时，不要再调用工具，直接输出最终结果（含已写入文件的完整正文）。
- 若文件已在「工作区已加载的文件」（消息最末）中出现，即视为已读取；不要以「未收到正文」为由拒绝产出。
- 最终回复必须包含已用 write_file 写入文件的完整正文，不能只给一句「已完成」的摘要或一份自查清单。