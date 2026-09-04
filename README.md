# 分阶段 Prompt 版短剧 Agent

这份版本保留原始 `agent.py` 的业务逻辑，只把 prompt/rules 外置到 `prompts/`。修改某阶段时，直接编辑对应 `.md` 文件即可。

## 使用

目录结构不要拆散：`agent.py`、`prompt_loader.py`、`prompts/` 必须保持同级。运行命令与原脚本相同。

模板变量使用 `<<变量名>>`。请保留这些占位符；普通 JSON 大括号可自由修改。

`load_prompt()` 有进程内缓存。如果脚本正在长时间运行，修改 prompt 后需要重启进程才会生效。

## 阶段顺序

1. `00_knowledge_retrieval`：世界观知识检索
2. `01_world_bible`：世界观扩展
3. `02_character_bible`：人物设定扩展
4. `03_story_expansion`：故事事件池
5. `04_story_plan`：全剧 Story Plan
6. `05_batch_outline`：每十集批次大纲
7. `06_continuity_memory`：连续性记忆
8. `07_episode_division`：逐集划分
9. `08_episode_writing`：分集详细大纲
10. `judges/`：各类验收 prompt
11. `system/`：工具说明、首轮/重试包装、点对点修订 prompt

## Prompt 清单

| 文件 | 原代码位置/用途 | 必须保留的模板变量 |
|---|---|---|
| `common/drama_quality_rules.md` | DRAMA_QUALITY_RULES（品质五维硬标准） | 无 |
| `common/fidelity_rules.md` | FIDELITY_RULES | 无 |
| `common/mask_identity_boundary_rules.md` | MASK_IDENTITY_BOUNDARY_RULES | 无 |
| `common/scene_variety_rules.md` | SCENE_VARIETY_RULES | 无 |
| `common/short_drama_social_rules.md` | SHORT_DRAMA_SOCIAL_RULES | 无 |
| `common/sweet_romance_hook_rules.md` | SWEET_ROMANCE_HOOK_RULES | 无 |
| `common/storyline_phase_rules.md` | STORYLINE_PHASE_RULES_BASE | 无 |
| `common/storyline_phase_rules_apprenticeship.md` | STORYLINE_PHASE_RULES_APPRENTICESHIP | 无 |
| `judges/creative_dimension_judge.md` | inline prompt @ line 1940 | `<<SELF_SPEC_TITLE>>`、`<<STEP_NAME>>`、`<<SELF_SPEC_CRITERIA>>`、`<<SOURCE_BLOCK_IF_SOURCE_BLOCK_ELSE>>`、`<<OUTPUT>>`、`<<JUDGE_PASS_SCORE_THRESHOLD>>` |
| `judges/story_plan_logic_judge.md` | Story Plan 逻辑 Judge（plan_coherence） | 同上 |
| `judges/episode_dimension_judge.md` | inline prompt @ line 2311 | `<<SELF_SPEC_TITLE>>`、`<<STEP_NAME>>`、`<<STAGE_NOTE>>`、`<<SELF_SPEC_CRITERIA>>`、`<<READING_METHOD>>`、`<<AUDIT_INSTRUCTION>>`、`<<REVISION_RULES>>`、`<<SKILL_BLOCK>>`、`<<OUTPUT>>`、`<<AUDIT_EXAMPLE>>` |
| `judges/general_judge.md` | inline prompt @ line 1803 | `<<STEP_NAME>>`、`<<STEP_DESCRIPTION>>`、`<<STEP_SUCCESS_CRITERIA>>`、`<<PRIOR_CONTEXT_IF_PRIOR_CONTEXT_ELSE>>`、`<<SOURCE_BLOCK>>`、`<<OUTPUT>>` |
| `judges/mask_preentry_rule.md` | MASK_PREENTRY_JUDGE_RULE | 无 |
| `stages/00_knowledge_retrieval.md` | inline prompt @ line 541 | `<<WORLDVIEW_EXCERPT>>` |
| `stages/01_world_bible.md` | WORLD_BIBLE_RULES_BASE | 无 |
| `stages/01_world_bible_apprenticeship.md` | WORLD_BIBLE_RULES_APPRENTICESHIP | 无 |
| `stages/02_character_bible.md` | CHARACTER_BIBLE_RULES_BASE | 无 |
| `stages/02_character_bible_apprenticeship.md` | CHARACTER_BIBLE_RULES_APPRENTICESHIP | 无 |
| `stages/03_story_expansion.md` | STORY_EXPANSION_RULES_BASE | 无 |
| `stages/03_story_expansion_apprenticeship.md` | STORY_EXPANSION_RULES_APPRENTICESHIP | 无 |
| `stages/04_story_plan.md` | STORY_PLAN_RULES_BASE | 无 |
| `stages/04_story_plan_apprenticeship.md` | STORY_PLAN_RULES_APPRENTICESHIP | 无 |
| `stages/05_batch_outline.md` | BATCH_OUTLINE_RULES_BASE | 无 |
| `stages/05_batch_outline_apprenticeship.md` | BATCH_OUTLINE_RULES_APPRENTICESHIP | 无 |
| `stages/06_continuity_memory.md` | CONTINUITY_MEMORY_RULES | 无 |
| `stages/07_episode_division.md` | EPISODE_DIVISION_RULES | `<<EPISODE_ATOMIC_BEATS_MIN>>`、`<<EPISODE_STATE_CHANGES_MIN>>` |
| `stages/08_episode_writing.md` | EPISODE_WRITE_RULES | 无 |
| `system/point_patch_retry.md` | return prompt @ line 3570 | `<<REL_PATH>>`、`<<FIX_LIST>>`、`<<KEEP_LIST>>`、`<<REL_PATH_2>>`、`<<SCOPED_FEEDBACK>>`、`<<CHR_10_JOIN_KEEP_BLOCKS_IF_KEEP_BLOCKS_ELSE>>` |
| `system/worker_initial_wrapper.md` | return prompt @ line 4542 | `<<PLAN_INPUT_CONTENT>>`、`<<PRIOR_SECTION>>`、`<<SKILL_BLOCK>>`、`<<STEP_HEADER>>`、`<<WORKER_NOTE>>`、`<<FIDELITY_RULES>>`、`<<EPISODE_BLOCK>>` |
| `system/worker_retry_wrapper.md` | return prompt @ line 4533 | `<<STEP_HEADER>>`、`<<RETRY_NOTE>>`、`<<FIDELITY_RULES>>`、`<<SKILL_BLOCK>>`、`<<EPISODE_BLOCK>>` |
| `system/worker_direct_output.md` | 工作者直接输出正文（框架落盘） | `<<TARGET_PATH>>` |
| `system/worker_tools.md` | 仅无落盘路径时的工具说明（默认不再使用） | `<<TOOL_ROOT>>`、`<<JOIN_SECTIONS>>`、`<<READ_SCOPE>>`、`<<AGENT_WORKSPACE_REL>>` |

## 品质五维硬标准

`prompts/common/drama_quality_rules.md` 是「什么算好短剧」的统一标尺，五个维度分别是钩子与即时张力、冲突与情绪密度、人物动机与关系对抗、反转质量、信息释放与长线结构。它由 `_build_creative_system_instructions()` 注入到人物设定、故事扩展、Story Plan、批次大纲、逐集划分与分集撰写这六类步骤的 system prompt（世界观扩展与连续性记忆不注入）。

每个维度都有对应的 Judge 把关，改动写作规则时记得同步改 Judge，否则两侧标准会打架：

| 维度 | 写作侧 | 验收侧 |
|---|---|---|
| 钩子与即时张力 | `hook_SKILL.md`、各阶段 prompt 的「切断点卡在临界」 | `EPISODE_JUDGE_SPECS['hook']` |
| 冲突与情绪密度 | 各阶段 prompt 的「场景复合与空间聚合」 | `EPISODE_JUDGE_SPECS['pacing']` |
| 反套路复用 | `common/scene_variety_rules.md` | `CREATIVE_REVIEW_SPECS['scene_variety']` |

**已移除的机械配额**：框架早期按「高强度/低强度交替」「同类功能最多连排 2 段」「任一功能类型不超过三分之一」「手段指纹相邻改两项」来控节奏。这些规则与五维标准冲突——刻意降压违背密度维度，功能轮换与空间聚合互斥，指纹记账还会泄漏进正式产出。现已全部删除，反重复只按语义判定：同类冲突可以连排，但每次的达成手段与局面结果必须不同。

**提示词预算（改动时请遵守）**：五维标准以 `common/drama_quality_rules.md` 为**唯一来源**，注入到各创作步骤；阶段 prompt 只写本阶段特有的机制，不要再复述五维内容——早期版本在注入文件、阶段规则、末尾核对清单里各写了一遍，导致 story_planning 动笔前需读约 24,000 字符。反转/钩子 SKILL 全文（约 6,600 字符）只注入 `episode_writing`；`story_planning` 与 `episode_division` 只需判定落点是否成立，给 `common/reversal_hook_digest.md`；enrichment 与 outline_batch 不注入。

**受限手法（每十集各限 1 次）**：「先后退再回来」的虚惊/认知回摆（净变化为零，堆多了即原地踏步）与「吓一吓玩笑钩子」（把高压瞬间兑现成笑话，属主动泄压）。限额内不因「未推进主线」判失败，超额判失败。
| 人物动机与关系对抗 | `common/sweet_romance_hook_rules.md`、各阶段 prompt | `EPISODE_JUDGE_SPECS['character_agency']`、`CREATIVE_REVIEW_SPECS['plan_coherence']` |
| 反转质量 | `reversal_SKILL.md`、各阶段 prompt | `EPISODE_JUDGE_SPECS['reversal']` |
| 信息释放与长线结构 | `stages/04_story_plan.md` 的「信息释放与底牌预算」 | `CREATIVE_REVIEW_SPECS['information_economy']` |

`information_economy` 除了走常规 creative judge 通道，还接在 `_judge_single_arc()` 里逐十集弧复核 Story Plan。

## 修改建议

- 只改文案：编辑 `prompts/` 下对应文件。
- 改阶段流程、模型或输入文件：编辑 `agent.py` 的 `build_drama_plan()` 与 `_build_worker_prompt()`。
- 拜师题材的补充规则单独放在 `*_apprenticeship.md`，不会污染通用 prompt。


python -u agent.py \
  --input-file "/data/flux/zhangruizhi/MiroThinker/agentx_v3/世界观.txt" \
  --story-type 甜宠 \
  --skill-dir "/data/flux/zhangruizhi/MiroThinker/skill" \
  --episode-count 60 \
  --output "final_output.txt"\
  > nohup.out 2>&1 

python -u agent.py \
  --skill-dir "/data/flux/zhangruizhi/MiroThinker/skill" \
  --output "final_output.txt" \
  --resume 0f12cb955f18 \
  > nohup.out 2>&1
