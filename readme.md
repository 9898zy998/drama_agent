# 短剧分集生成

在 `agent_new` 目录下运行。输入一份故事梗概，输出这一批的逐集正文。

输入文件和最终稿路径都由参数指定，可以放在任意目录。

```bash
cd /data/flux/zhangruizhi/agent_new
python agent.py \
  --input-file 梗概.md \
  --output 最终稿.md \
  --workspace 中间产物目录 \
  --no-reversal
```

进程环境里需要有 `OPENAI_PROXY_BASEURL`，模型调用从这里读代理地址。

## 输入

`--input-file` 指向一个 UTF-8 的 Markdown 文件。前 5 行里要有集数范围，正文是这一批的故事梗概。

```markdown
# 炽爱危局 第1-10集

温父病危，温凝在M国遭何芝追杀，谢之屿为查挚友之死与毒品“深渊”的线索出手救下她。谢之屿护送温凝突破重围回国，温凝在董事会揭露何芝烂账夺下代理董事长之位。温凝循线找到谢之屿住处，推门目睹了以自己为核心的线索墙。
```

- 集数写成 `第1-10集`，中间可以用 `-`、`－`、`~`、`至`、`到`。程序用结束集减开始集再加 1 得到本批集数。
- 前 5 行里没有这种写法时，按 10 集处理，输出集号从 E1 起。

## 输出

`--output` 是最终稿的文件路径，父目录不存在会自动创建。最终稿是顺过语言的 `episodes_fluent_E1-E10.md`。不写这个参数时，两份正文都只留在 `--workspace` 里。

`--workspace` 是这一份的中间产物目录。不写时，默认流程写到 `agent_workspace`，加了 `--no-reversal` 则写到 `agent_workspace_norev`。

最终稿在工作目录里的文件名固定为 `episodes_E1-E10.md`。文件名里的 E1-E10 是内部批号；正文标题用梗概里的真实集号。输入是「第31-40集」时，标题是 `## E31` 到 `## E40`。

每一集四段：

```markdown
## E1：四到六个字的标题
【正文】
这一集发生的事。

【反转】
谁原本以为什么，哪个当场可见的动作或台词推翻了它。

【钩子】
从正文最后一句抽出的一个能拍的动作、刚出现的人，或刚说出口的台词。

【重点】
这一集要拍清楚的关系或局面变化。
```

同目录里还有中间产物，供核对，不是最终交付：

| 文件 | 内容 |
|---|---|
| `world_bible.md` | 按梗概整理后的概述 |
| `world_bible_enriched.md` | 补入若干事件后的概述，后续步骤读这一份 |
| `character_bible.md` | 人物设定 |
| `retrieval_emotion.md` | 按人物感情阶段抽到的互动素材 |
| `story_plan.md` | 逐集故事主线 |
| `outline_E1-E10.md` | 连续大纲 |
| `division_E1-E10.md` | 分到各集的叙事 |
| `episodes_E1-E10.md` | 顺稿前的逐集正文 |
| `episodes_fluent_E1-E10.md` | 顺稿后的逐集正文，作为最终稿 |
| `*_judge.json` | 对应步骤的检查结果 |

计划表写在 `--plan-store`，默认是 `plan_store/plan_<id>.json`。

## 命令

单份梗概。下面三个路径都换成自己的：

```bash
python agent.py \
  --input-file /你的目录/炽爱危局_第1-10集.md \
  --output /你的目录/炽爱危局_第1-10集.md \
  --workspace /你的目录/workspace/炽爱危局_第1-10集 \
  --no-reversal
```

一个目录里的多份梗概。输入目录、最终稿目录、中间产物目录分开指定：

```bash
src=/你的目录/梗概
dst=/你的目录/最终稿
work=/你的目录/workspace
mkdir -p "$dst"
for f in "$src"/*.md; do
  name=$(basename "$f" .md)
  python agent.py \
    --input-file "$f" \
    --output "$dst/$name.md" \
    --workspace "$work/$name" \
    --no-reversal
done
```

参数：

| 参数 | 作用 |
|---|---|
| `--input-file` | 梗概文件，正式跑必填 |
| `--output` | 最终稿文件路径，可选 |
| `--workspace` | 这一份的中间产物目录 |
| `--plan-store` | 计划表目录，默认 `plan_store` |
| `--plan-id` | 指定计划编号，默认随机 |
| `--no-reversal` | 不读 `反转库.json`，大纲不使用逐集反转检索 |
| `--no-emotion` | 不读感情规则库，故事主线和大纲改用不含感情素材的提示词 |

`--no-reversal` 只跳过逐集反转检索。概述补事件仍会进行。

## 目录外还要用到的文件

默认全流程会读这些路径：

- `/data/flux/zhangruizhi/SKILL/reference_关系提取/关系规则库_聚类.json`：感情互动素材。`--no-emotion` 时不读。
- `/data/flux/zhangruizhi/Agent数据集/反转dpo/dpo_reversal_chosen_aligned_v4_gemini.json`：概述补事件用的反转库。
- `/data/flux/model/bge-m3`：检索用的向量模型。两个库旁边的 `.npz` 是索引缓存，缺失时会重新计算。

