# 短剧分集生成

在 `agent_new` 目录下运行。输入一份故事梗概，输出这一批的逐集正文。

输入文件和最终稿路径都由参数指定，可以放在任意目录。

```bash
cd /data/flux/zhangruizhi/agent_new
python agent.py \
  --input-file 梗概.md \
  --output 最终稿.md \
  --workspace 中间产物目录
```

进程环境里需要有 `OPENAI_PROXY_BASEURL`，模型调用从这里读代理地址。

## 分题材同场

主线生成和评审读取调性卡的主类型，不需要额外参数。

- 甜宠、恋爱，以及轻喜、虐恋等其余类型：保留每集男女主同场互动。
- 复仇、逆袭：允许双方连续几集不同场，各自推进冲突。
- 马甲、身份隐藏：优先维护身份信息差。
- 悬疑、权谋：优先维护人物认知和调查进度。

后三类把「每集必须同场互动」改为「每集必须改变双方的博弈局势」。主类型写在调性卡「类型」里加号之前、标为「主」的那一段；次类型不改变这条规则。

## 出场与闪回

模块 6b 先按播放顺序分段看大纲。初看时不给梗概、人物卡和后文；发现疑问后再对照设定修正出场戏，经评审后从结尾倒查前情和动机。穿书首集要让观众看懂穿前身份、书中年代和原身关系。独自读出小说设定可以算戏内交代，已领证也不代表认得长相。关系闪回优先用双方确实发生过的互动。

初看同时记录疑问和已经形成的判断。即使没有疑问，Judge 也会对照编剧本意，检查称谓归属、行为性质与因果是否容易被看错。无意误读必须在首次误导处或之前改写并复审；计划内的错认不提前拆穿。

`outline_E1-E10_pre_backstory.md` 保留原大纲。`backstory_judge.json` 的 `viewer` 记录初看疑问 `questions`、观众理解 `readings`、误读与本意 `mismatches`、获准修改 `edits`、未解决项 `remaining` 和退回原因 `rejected`。`--backstory-only` 在已有工作目录上只重跑这一步；`--no-backstory` 跳过顺查和倒查。分集会保留闪回在正文中的顺序，顺稿不改闪回里的原话。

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

`--workspace` 是这一份的中间产物目录。不写时，默认写到 `agent_workspace`。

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
| `tone_card.md` | 调性卡：类型主次、观众追看点、戏份分配、冲突上限、常用写法、台词口吻、不要写的方向。后续每一步的生成和检查都带着它 |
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
  --workspace /你的目录/workspace/炽爱危局_第1-10集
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
    --workspace "$work/$name"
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
| `--world-reversal` | 开启模块2b：从反转库检索事件融入 `world_bible_enriched`（默认关闭） |
| `--reversal` | 开启模块5b：读 `反转库.json`，大纲使用逐集反转检索（默认关闭） |
| `--no-emotion` | 不读感情规则库，故事主线和大纲改用不含感情素材的提示词 |

默认跳过模块2b（加 `--world-reversal` 开启）和逐集反转检索（加 `--reversal` 开启）。

## 目录外还要用到的文件

默认全流程会读这些路径：

- `/data/flux/zhangruizhi/SKILL/reference_关系提取/关系规则库_聚类.json`：感情互动素材。`--no-emotion` 时不读。
- `/data/flux/zhangruizhi/Agent数据集/反转dpo/dpo_reversal_chosen_aligned_v4_gemini.json`：概述补事件用的反转库。
- `/data/flux/model/bge-m3`：检索用的向量模型。两个库旁边的 `.npz` 是索引缓存，缺失时会重新计算。

