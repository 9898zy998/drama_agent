#!/usr/bin/env python3
"""从训练集剧本抽取反转库 / 钩子库（分两部分，先做反转）。

运行：
    python 钩子反转提取.py reversal            # 抽取全部剧本的反转，并合并为 反转库/反转库.json
    python 钩子反转提取.py reversal --only 37365-半熟老公（71集）王凯沐＆徐轸轸_全71集剧本.md
    python 钩子反转提取.py reversal --limit 3  # 只跑前 3 部，用于核对 schema
    python 钩子反转提取.py hook                # 钩子部分，待实现

依赖：复用 SKILL/reference_关系提取/抽取1.py 的 ModelRunner / split_chunks / atomic_json，
男女主感情阶段直接取自 reference_关系提取/pre2（与人物情感关系库同一来源、同一阶段词表、同一十集粒度）。

反转条目字段（刻意精简）：
    题材标签（每部一份）、事件摘要、男女主关系、场景类型、反转前、反转后结果、强度
强度三档：主反转（当场改变局面）、微转折（态度翻转/虚惊/预期落空，局面未变）、铺垫（暗示与当前事实矛盾，本集未兑现）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RELATION_DIR = Path(os.getenv("RELATION_BASE_DIR", "/data/flux/zhangruizhi/SKILL/reference_关系提取"))
sys.path.insert(0, str(RELATION_DIR))
from 抽取1 import STAGES, ModelRunner, atomic_json, split_chunks  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = Path(os.getenv("DRAMA_SCRIPT_DIR", BASE_DIR / "训练集正文"))
PRE2_DIR = RELATION_DIR / "pre2"
OUT_DIR = BASE_DIR / "反转库"
PRE_DIR = OUT_DIR / "pre_reversal"
MERGED_PATH = OUT_DIR / "反转库.json"
LEADS_OVERRIDE_PATH = OUT_DIR / "男女主对照.json"  # 可选：{"文件名.md": {"男主": "...", "女主": "..."}}
CACHE_DIR = BASE_DIR / "cache_reversal"
MODEL = os.getenv("REVERSAL_MODEL", "gemini-3.8-flash")
CHUNK_SIZE = 10  # 与 pre2 的十集分段对齐
VERSION = "reversal-extraction-v4"

GENRE_VOCAB = (
    "替身、重生、穿书、重返、契约婚姻、隐婚、闪婚、先婚后爱、追妻、豪门、总裁、复仇、宫斗、宅斗、"
    "权谋、古装、民国、现代都市、职场、校园、娱乐圈、保镖、医生、军旅、女强、甜宠、虐恋、悬疑、"
    "身份错位、女扮男装、马甲、团宠、萌宝、年代、玄幻、灵异"
)
SCENE_VOCAB = (
    "宴会/酒会、选拔/面试、婚礼/订婚、病房/医院、卧室/浴室、车内、办公室/会议室、街头/巷道、码头/仓库、"
    "法庭/警局、家宅客厅、餐厅/包厢、学校、片场/舞台、牢房/密室、酒吧/夜总会、荒野/野外、宫殿/朝堂、"
    "后院/闺房、军营/战场、电话/线上"
)


# ---------------------------------------------------------------- 工具 ----------
def load_pre2(script_name: str) -> dict:
    path = PRE2_DIR / (Path(script_name).stem + ".json")
    if not path.is_file():
        raise FileNotFoundError(f"缺少 pre2 感情阶段文件：{path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate_pairs(pre2: dict) -> list[dict]:
    """从 pre2 汇总所有人物对及其逐段阶段轨迹，供识别男女主。"""
    pairs: dict[frozenset, dict] = {}
    for seg in pre2.get("分段关系", []):
        for r in seg.get("关系列表", []):
            key = frozenset((r["人物A"], r["人物B"]))
            item = pairs.setdefault(key, {"人物A": r["人物A"], "人物B": r["人物B"], "轨迹": [], "最后依据": ""})
            a, b = r["人物A"], r["人物B"]
            # 统一到首次出现时的 A/B 方向
            if (item["人物A"], item["人物B"]) == (a, b):
                s_ab, s_ba = r["A对B阶段"], r["B对A阶段"]
            else:
                s_ab, s_ba = r["B对A阶段"], r["A对B阶段"]
            item["轨迹"].append(f"{seg['集数范围']}：{item['人物A']}对{item['人物B']}={s_ab}，{item['人物B']}对{item['人物A']}={s_ba}")
            item["最后依据"] = (r.get("依据") or "")[:300]
    rows = list(pairs.values())
    rows.sort(key=lambda x: -len(x["轨迹"]))
    return rows


def lead_stages(pre2: dict, ep_range: str, lead_m: str, lead_f: str) -> dict:
    """取该十集分段中男女主双方阶段；本段缺失则沿用最近一段；都没有则标未出现。"""
    latest = {"男主对女主阶段": "未出现", "女主对男主阶段": "未出现", "阶段来源": "无"}
    for seg in pre2.get("分段关系", []):
        for r in seg.get("关系列表", []):
            names = (r["人物A"], r["人物B"])
            if set(names) != {lead_m, lead_f}:
                continue
            if names == (lead_m, lead_f):
                m2f, f2m = r["A对B阶段"], r["B对A阶段"]
            else:
                m2f, f2m = r["B对A阶段"], r["A对B阶段"]
            latest = {"男主对女主阶段": m2f, "女主对男主阶段": f2m, "阶段来源": seg["集数范围"]}
        if seg["集数范围"] == ep_range:
            break
    return latest


def parse_object(raw: str) -> dict:
    from json_repair import repair_json

    data = json.loads(repair_json(raw))
    if not isinstance(data, dict):
        raise ValueError("输出必须是 JSON 对象")
    return data


def replace_lead_names(text: str, lead_m: str, lead_f: str) -> str:
    """兜底：模型漏换的男女主真名替换为 男主/女主；长名先换。"""
    for name, tag in sorted(((lead_m, "男主"), (lead_f, "女主")), key=lambda x: -len(x[0])):
        if name:
            text = text.replace(name, tag)
    return text


# ---------------------------------------------------------- 第 0 步：男女主与题材 ----------
def build_leads_prompt(script_name: str, pairs: list[dict], head_text: str) -> str:
    pair_text = "\n".join(
        f"- {p['人物A']} / {p['人物B']}：出现{len(p['轨迹'])}段；" + "；".join(p["轨迹"]) + f"；最后依据：{p['最后依据']}"
        for p in pairs
    )
    return f"""你是短剧资料员。下面给出剧本《{script_name}》中由感情分析得到的候选人物对（含每十集的双向感情阶段轨迹），以及前三集原文。
请完成两件事：
1. 判断全剧的男主与女主是哪两位（官配，即全剧主线感情最终走向相互确认/深情的一对；若有多对，取戏份贯穿全剧者）。男主、女主必须是候选人物对里出现过的姓名，且二人须在同一人物对中。
2. 给全剧打 3-6 个题材标签。优先从下列词表选，词表没有的可自拟 2-4 字：{GENRE_VOCAB}

只输出 JSON 对象：
{{"男主": "姓名", "女主": "姓名", "题材标签": ["标签1", "标签2"], "判断依据": "一句话"}}

【候选人物对与阶段轨迹】
{pair_text}

【前三集原文】
{head_text}
"""


def validate_leads(raw: str, pairs: list[dict]) -> dict:
    data = parse_object(raw)
    m, f = data.get("男主"), data.get("女主")
    if not isinstance(m, str) or not isinstance(f, str) or not m.strip() or not f.strip() or m == f:
        raise ValueError("男主/女主缺失或相同")
    if not any({p["人物A"], p["人物B"]} == {m, f} for p in pairs):
        raise ValueError(f"男女主必须是候选人物对之一：{m}/{f}")
    tags = data.get("题材标签")
    if not isinstance(tags, list) or not tags or any(not isinstance(t, str) or not t.strip() for t in tags):
        raise ValueError("题材标签必须是非空字符串数组")
    return {"男主": m.strip(), "女主": f.strip(), "题材标签": [t.strip() for t in tags], "判断依据": str(data.get("判断依据", ""))}


def identify_leads(runner: ModelRunner, script_name: str, pre2: dict, episodes: list[dict]) -> dict:
    overrides = {}
    if LEADS_OVERRIDE_PATH.is_file():
        overrides = json.loads(LEADS_OVERRIDE_PATH.read_text(encoding="utf-8"))
    pairs = candidate_pairs(pre2)
    if not pairs:
        raise ValueError("pre2 中没有任何人物对")
    head_text = "\n\n".join(e["text"] for e in episodes[:3])
    result = runner.request(build_leads_prompt(script_name, pairs, head_text), lambda raw: validate_leads(raw, pairs))
    if script_name in overrides:
        ov = overrides[script_name]
        result.update({k: ov[k] for k in ("男主", "女主", "题材标签") if k in ov})
        result["判断依据"] = "人工对照表覆盖"
    return result


# ---------------------------------------------------------- 第 1 步：逐段抽反转 ----------
def build_reversal_prompt(chunk: dict, prev_text: str, leads: dict, stages: dict) -> str:
    numbers = "、".join(str(n) for n in chunk["numbers"])
    return f"""你是短剧反转抽取员。阅读第{chunk['start']}-{chunk['end']}集原文，逐集找出其中的「反转」。

【反转的定义】一个反转 = 一个已经成立的旧判断，被新的事实、动作或暗示推向另一个方向。按力度分三档，用"强度"字段标注：
1. 主反转：新的动作、物证、结果或选择当场证明旧判断不成立，并且立刻改变了人物的资格、关系、目标、风险、资源、控制权或下一步选择。例：反派当众断言"除了我没人要你"、众人噤声，被轻视的人摘下面具说"我愿意"，当场成为竞争者。
2. 微转折：态度翻转、虚惊一场、或预期落空，但局面没有实质改变——谁的资格、资源和下一步都还是原来的。例：长辈厉声命主角跪下，见主角真跪了反而心疼扶起；众人以为食物有毒，剧烈咳嗽后发现只是噎住。
3. 铺垫：正文用声音、信物、闪回、旁人一句闲话或反常举动暗示"事情不是现在看起来那样"，但本集没有人证实，矛盾留给后面揭晓。例：众人确信某人不在场、远在别处，出现的声音和一段闪回暗示他就是那个人，本集到此为止没有验证。
只是抒情、感悟、赶路或把剧情往前推，三档都不是，不抽。

【数量】每集至少 1 条，主反转优先，没有主反转就用微转折或铺垫。铺垫不与另外两档互斥：同一集里只要另有声音、信物、闪回或内心独白暗示"事情不是现在看起来那样"、且本集没有人证实，就必须在已有条目之外另列一条铺垫，不能因为已经抽出主反转就省略。一集最多 3 条。三档都不存在时才给空数组。

【人物指代】
- 本剧男主是「{leads['男主']}」，女主是「{leads['女主']}」。所有文字中一律写「男主」「女主」，不得出现二人的姓名、昵称或带姓称谓；台词引用里出现的也替换。若其以化名、易容、伪装出现，仍写男主/女主并在首次出现处括号标注，如「女主（易容伪装）」，括号内不写化名。
- 其他人物照常写姓名，并在该条中首次出现处用括号标注其与男主或女主的关系，如「何芝（女主的继母）」「秦肆意（男主的好友）」；与二人都无关系时标注身份，如「王妈（丫鬟）」。

【每条反转的字段】
- 集号：整数。
- 场景类型：反转发生的场景，优先从下列词表选，没有的自拟 2-4 字：{SCENE_VOCAB}
- 事件摘要：两到三句，单独读这条就能回答"他们为什么会处于这个状态"。先写起因（谁做了什么、对方凭什么相信），再写本集的动作与回应。起因在上一集也必须补进摘要。禁止用"清醒后""醒来后""事后""这时"起句而不交代之前发生了什么。
  差：女主清醒后发现自己爬上龙榻握着男主的手，尴尬掩饰，男主表示欢喜。
  好：男主装晕，买通太医谎称必须由女主亲自在龙床旁陪护才好得了；女主信以为真，握着他的手趴在床边睡去。次日女主惊醒，尴尬说自己平常很有定力，男主却说只要是女主爬床自己十分欢喜。
- 反转前：旧判断是什么、观众或剧中人凭什么相信它（引用原文里的动作或台词短句）。
- 反转后结果：主反转写翻转事实以及它当场改变了什么；微转折写态度或预期怎么翻了、局面为什么没变；铺垫写暗示指向哪一个与当前事实矛盾的可能，以及本集没有兑现、留给后面揭晓。
- 强度：只能是"主反转""微转折""铺垫"三者之一。

【本段男女主感情阶段（来自人物情感关系库，仅供理解人物动机，不要抄进字段）】
男主对女主：{stages['男主对女主阶段']}；女主对男主：{stages['女主对男主阶段']}

【输出】只输出 JSON 对象，"分集"必须包含第{numbers}集每一集各一个元素，顺序与集号一致：
{{"分集": [{{"集号": {chunk['start']}, "反转": [{{"强度": "主反转", "场景类型": "…", "事件摘要": "…", "反转前": "…", "反转后结果": "…"}}]}}]}}

【上一集原文】上一集里的事实要作为本集事件的前提写进事件摘要；不要把上一集已经发生的反转再单独抽成一条。
{prev_text or '（无：本段从第 1 集开始）'}

【第{chunk['start']}-{chunk['end']}集原文】
{chunk['text']}
"""


FIELDS = ("场景类型", "事件摘要", "反转前", "反转后结果")
STRENGTHS = ("主反转", "微转折", "铺垫")


def validate_reversals(raw: str, chunk: dict, leads: dict) -> list[dict]:
    data = parse_object(raw)
    rows = data.get("分集")
    if not isinstance(rows, list):
        raise ValueError("缺少数组字段 分集")
    by_ep: dict[int, list] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("集号"), int):
            raise ValueError("分集元素必须含整数 集号")
        n = row["集号"]
        if n in by_ep:
            raise ValueError(f"集号重复：{n}")
        items = row.get("反转")
        if not isinstance(items, list):
            raise ValueError(f"第{n}集 反转 必须是数组（可为空）")
        if len(items) > 3:
            raise ValueError(f"第{n}集 反转超过 3 个")
        cleaned = []
        for it in items:
            if not isinstance(it, dict):
                raise ValueError(f"第{n}集 反转元素必须是对象")
            for k in FIELDS:
                v = it.get(k)
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(f"第{n}集 反转缺少字段 {k}")
            if it.get("强度") not in STRENGTHS:
                raise ValueError(f"第{n}集 强度不在允许值内：{it.get('强度')}")
            cleaned.append({"强度": it["强度"], **{k: replace_lead_names(it[k].strip(), leads["男主"], leads["女主"]) for k in FIELDS}})
        by_ep[n] = cleaned
    if sorted(by_ep) != list(chunk["numbers"]):
        raise ValueError(f"集号必须恰好为 {chunk['numbers']}，实际 {sorted(by_ep)}")
    return [{"集号": n, "反转": by_ep[n]} for n in chunk["numbers"]]


def has_complete_output(path: Path, script_name: str, chunks: list[dict]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("文件名") != script_name or data.get("版本") != VERSION:
            return False
        segs = data.get("分段")
        return isinstance(segs, list) and [s.get("集数范围") for s in segs] == [f"第{c['start']}-{c['end']}集" for c in chunks]
    except (ValueError, OSError, AttributeError):
        return False


def extract_reversals(runner: ModelRunner, path: Path) -> Path:
    script_name = path.name
    text = path.read_text(encoding="utf-8-sig")
    episodes, chunks = split_chunks(text, CHUNK_SIZE)
    out_path = PRE_DIR / (path.stem + ".json")
    if has_complete_output(out_path, script_name, chunks):
        print(f"跳过（已有完整结果）：{script_name}")
        return out_path

    pre2 = load_pre2(script_name)
    leads = identify_leads(runner, script_name, pre2, episodes)
    print(f"{script_name}：男主={leads['男主']} 女主={leads['女主']} 题材={leads['题材标签']}")

    ep_text = {e["number"]: e["text"] for e in episodes}
    segments = []
    for chunk in chunks:
        ep_range = f"第{chunk['start']}-{chunk['end']}集"
        stages = lead_stages(pre2, ep_range, leads["男主"], leads["女主"])
        prev_text = ep_text.get(chunk["start"] - 1, "")
        rows = runner.request(
            build_reversal_prompt(chunk, prev_text, leads, stages),
            lambda raw, ch=chunk: validate_reversals(raw, ch, leads),
        )
        segments.append({"集数范围": ep_range, "集号列表": chunk["numbers"], "男女主关系": stages, "分集": rows})
        print(f"  {ep_range}：{sum(len(r['反转']) for r in rows)} 个反转")

    atomic_json(out_path, {
        "文件名": script_name, "总集数": len(episodes), "版本": VERSION,
        "男主": leads["男主"], "女主": leads["女主"], "题材标签": leads["题材标签"],
        "男女主判断依据": leads["判断依据"], "分段": segments,
    })
    return out_path


def merge_reversals() -> Path:
    """把 pre_reversal/*.json 摊平成一条反转一行的库。"""
    rows = []
    for p in sorted(PRE_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for seg in d["分段"]:
            for ep in seg["分集"]:
                for it in ep["反转"]:
                    rows.append({
                        "剧": Path(d["文件名"]).stem, "集号": ep["集号"], "总集数": d["总集数"],
                        "题材标签": d["题材标签"],
                        "事件摘要": it["事件摘要"],
                        "男女主关系": {k: seg["男女主关系"][k] for k in ("男主对女主阶段", "女主对男主阶段")},
                        "场景类型": it["场景类型"],
                        "强度": it["强度"],
                        "反转前": it["反转前"],
                        "反转后结果": it["反转后结果"],
                    })
    atomic_json(MERGED_PATH, {"说明": "反转库：每条一个反转；男女主关系阶段取自人物情感关系库 pre2（十集粒度）",
                              "阶段词表": sorted(STAGES), "版本": VERSION, "条数": len(rows), "反转": rows})
    return MERGED_PATH


def run_reversal(only: str | None, limit: int | None) -> None:
    files = [p for p in sorted(SCRIPT_DIR.glob("*.md")) if not only or p.name == only]
    if limit:
        files = files[:limit]
    if not files:
        raise ValueError(f"在 {SCRIPT_DIR} 未找到待处理的 md 文件")
    PRE_DIR.mkdir(parents=True, exist_ok=True)
    runner = ModelRunner(CACHE_DIR, model=MODEL)
    failures = []
    try:
        for path in files:
            try:
                extract_reversals(runner, path)
            except Exception as exc:  # 单部失败不影响其他剧
                failures.append({"文件名": path.name, "错误": str(exc)})
                print(f"失败：{path.name}: {exc}")
    finally:
        runner.close()
    atomic_json(OUT_DIR / "_run_errors.json", failures)
    merged = merge_reversals()
    print(f"已合并：{merged}")
    if failures:
        raise SystemExit(f"{len(failures)} 部失败，详见 {OUT_DIR / '_run_errors.json'}")


def run_hook() -> None:
    raise NotImplementedError("钩子部分待实现：按集尾抽取切断点/悬而未决/下集承接")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="part", required=True)
    p_rev = sub.add_parser("reversal", help="抽取反转库")
    p_rev.add_argument("--only", help="只处理该文件名（含 .md）")
    p_rev.add_argument("--limit", type=int, help="只处理前 N 部")
    sub.add_parser("hook", help="抽取钩子库（待实现）")
    args = parser.parse_args()
    if args.part == "reversal":
        run_reversal(args.only, args.limit)
    else:
        run_hook()


if __name__ == "__main__":
    main()
