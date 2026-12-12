#!/usr/bin/env python3
"""以同名人工剧本为标准，把 ours 和每个 baseline 做盲评对比。

对齐：测试集正文_10集切分、梗概、ours、baseline 使用同一个文件名。
流程：
  1. 每个批次先从人工剧本整理参考清单：第一部分是梗概能推断、稿件应当做到的对照项，
     第二部分是人工剧本独有、稿件不可能知道的细节。清单只生成一次，所有评审共用。
  2. ours 与一个 baseline 随机标成稿件A/B，只按清单第一部分判胜负；方法名不进入提示。
  3. 默认正反序各判一次，两次一致才计胜负，否则计平。
输出：Agent_pinggu/评估/pair_<评审模型><tag>/pairs.json、pairs.csv、summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import evaluate_methods as em
from expand_episodes import atomic_write, install_wait_limit

PAIR_PROMPT_PATH = em.BASE_DIR / "eval_pair_prompt.md"
REFERENCE_PROMPT_PATH = em.BASE_DIR / "eval_reference_prompt.md"
DIMENSIONS = ("逻辑", "忠实度", "调性", "节奏密度", "爽感", "钩子", "情感互动")
KEYS = (*DIMENSIONS, "总判")
VERDICTS = ("A", "B", "平")
_write_lock = threading.Lock()


def parse_pair(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("没有 JSON")
    data, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层不是对象")
    result = {}
    for key in KEYS:
        item = data.get(key)
        if not isinstance(item, dict):
            raise ValueError(f"缺少：{key}")
        winner = str(item.get("胜者", "")).strip()
        if winner not in VERDICTS:
            raise ValueError(f"{key} 胜者非法：{winner}")
        result[key] = {"胜者": winner, "理由": str(item.get("理由", "")).strip()}
    return result


def matched_files(baselines: list[str], count: int, seed: int, only: list[str]) -> list[str]:
    """人工剧本、梗概、ours 都在，且至少一个 baseline 有同名产出。"""

    def usable(name: str) -> bool:
        if not (em.HUMAN_DIR / name).is_file() or not (em.SYNOPSIS_DIR / name).is_file():
            return False
        if not em.method_text(em.OURS, name):
            return False
        return any(em.method_text(method, name) for method in baselines)

    if only:
        missing = [name for name in only if not usable(name)]
        if missing:
            raise FileNotFoundError(f"这些文件对不齐人工剧本或 ours：{missing}")
        return only

    files = [path.name for path in sorted(em.HUMAN_DIR.glob("*.md")) if usable(path.name)]
    if count <= 0 or count >= len(files):
        return files
    return sorted(random.Random(seed).sample(files, count))


def synopsis(filename: str) -> str:
    return em.strip_title((em.SYNOPSIS_DIR / filename).read_text(encoding="utf-8"))


REFERENCE_VERSION = "v3"
REFERENCE_ATTEMPTS = 3
_CITE_RE = re.compile(r"〔梗概[:：]\s*(.*?)〕")
_SCENE_RE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s+(.+?)\s*$")
_TIME_RE = re.compile(r"\s+(日|夜|晨|早|晚|傍晚|黄昏|清晨|凌晨|中午|下午|上午|午后|深夜)(\s|$).*$")


def _location(raw: str) -> str:
    text = re.sub(r"[（(][^）)]*[）)]", "", raw).replace("\u200b", "").strip()
    text = _TIME_RE.sub("", text).strip()
    return re.split(r"\s+", text)[0] if text else ""


def scene_stats(filename: str) -> str:
    """按人工剧本的场次号（如 3-2）统计场景分布；没有场次号的集沿用上一场的地点。场次号太少时返回空。"""
    found = re.search(r"第(\d+)-(\d+)集", filename)
    if not found:
        return ""
    first, last = map(int, found.groups())
    by_ep: dict[int, list[str]] = {}
    for line in (em.HUMAN_DIR / filename).read_text(encoding="utf-8").splitlines():
        m = _SCENE_RE.match(line)
        if m and first <= int(m.group(1)) <= last:
            by_ep.setdefault(int(m.group(1)), []).append(_location(m.group(3)))
    episodes = list(range(first, last + 1))
    if len(by_ep) < len(episodes) // 2:
        return ""
    present, previous = {}, ""
    for ep in episodes:
        locs = by_ep.get(ep) or ([previous] if previous else [])
        present[ep] = set(locs)
        previous = locs[-1] if locs else previous
    best, best_loc, best_span = 0, "", (first, first)
    for loc in sorted({x for s in present.values() for x in s}):
        run = 0
        for ep in episodes:
            run = run + 1 if loc in present[ep] else 0
            if run > best:
                best, best_loc, best_span = run, loc, (ep - run + 1, ep)
    per_ep = "、".join(f"第{ep}集{len(by_ep.get(ep, []))}场" for ep in episodes)
    return (
        f"- 场景总数 {sum(len(v) for v in by_ep.values())}，不同地点 {len({x for v in by_ep.values() for x in v})} 个\n"
        f"- 同一地点最长连续占 {best} 集：{best_loc}（第{best_span[0]}-{best_span[1]}集）\n"
        f"- 每集场景数：{per_ep}（0 场表示沿用上一集的场景）"
    )


def _plain(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "")


def citation_issues(reference: str, synopsis_text: str) -> list[str]:
    """第一部分里每处〔梗概：…〕都要出自梗概原文；按逗号等切开逐段核对，模型抄原文常改标点。"""
    part_one = reference.split("第二部分", 1)[0]
    source = _plain(synopsis_text)
    issues = []
    for quote in _CITE_RE.findall(part_one):
        pieces = [x for x in (_plain(s) for s in re.split(r"[，,。；;、…\s]+", quote)) if len(x) >= 2]
        if not pieces or any(x not in source for x in pieces):
            issues.append(f"〔梗概：{quote}〕不是梗概原文；找不到原文的事实挪到第二部分")
    return issues


def build_reference(judge: em.Judge, filename: str, ref_dir: Path) -> str:
    """第一部分只留梗概能支撑的事实：具体事实要带〔梗概：原文〕，代码核对，对不上就重写。"""
    path = ref_dir / filename
    if path.is_file():
        return path.read_text(encoding="utf-8")
    text, feedback = "", ""
    for _ in range(REFERENCE_ATTEMPTS):
        prompt = em.render(
            REFERENCE_PROMPT_PATH,
            TITLE=Path(filename).stem,
            SYNOPSIS=synopsis(filename),
            HUMAN_SCRIPT=(em.HUMAN_DIR / filename).read_text(encoding="utf-8").strip(),
            SCENE_STATS=scene_stats(filename) or "（人工剧本缺场次号，按原文自行估计）",
            FEEDBACK=feedback or "（无）",
        )
        text = judge.ask(prompt)
        issues = citation_issues(text, synopsis(filename))
        if not issues:
            break
        feedback = "\n".join(f"- {x}" for x in issues)
    atomic_write(path, text.strip() + "\n")
    return text


def unblind(winner: str, order: tuple[str, str]) -> str:
    if winner == "平":
        return "平"
    return order[0] if winner == "A" else order[1]


def ask_order(judge: em.Judge, filename: str, reference: str, order: tuple[str, str], texts: dict[str, str]) -> dict:
    prompt = em.render(
        PAIR_PROMPT_PATH,
        TITLE=Path(filename).stem,
        SYNOPSIS=synopsis(filename),
        REFERENCE=reference.strip(),
        CANDIDATE_A=texts[order[0]],
        CANDIDATE_B=texts[order[1]],
    )
    parsed = judge.ask(prompt, parse=parse_pair)
    return {key: {"胜者": unblind(item["胜者"], order), "理由": item["理由"]} for key, item in parsed.items()}


def judge_one(judge: em.Judge, filename: str, baseline: str, reference: str, seed: int, swap: bool) -> dict:
    ours_text = em.strip_title(em.method_text(em.OURS, filename) or "")
    base_text = em.strip_title(em.method_text(baseline, filename) or "")
    if not ours_text or not base_text:
        raise FileNotFoundError(f"缺少产出：{filename} / {baseline}")
    rng = random.Random(f"{seed}:{filename}:{baseline}")
    order = (em.OURS, baseline) if rng.random() < 0.5 else (baseline, em.OURS)
    texts = {em.OURS: ours_text, baseline: base_text}
    first = ask_order(judge, filename, reference, order, texts)
    row = {"文件": filename, "对手": baseline, "稿件A": order[0], "稿件B": order[1]}
    if not swap:
        for key in KEYS:
            row[key] = first[key]["胜者"]
            row[f"{key}理由"] = first[key]["理由"]
        return row
    second = ask_order(judge, filename, reference, (order[1], order[0]), texts)
    for key in KEYS:
        row[key] = first[key]["胜者"] if first[key]["胜者"] == second[key]["胜者"] else "平"
        row[f"{key}_正序"] = first[key]["胜者"]
        row[f"{key}_反序"] = second[key]["胜者"]
        row[f"{key}理由"] = first[key]["理由"]
        row[f"{key}理由_反序"] = second[key]["理由"]
    return row


def rate(rows: list[dict], key: str) -> str:
    if not rows:
        return "-"
    score = sum(1 if r[key] == em.OURS else 0.5 if r[key] == "平" else 0 for r in rows)
    return f"{score / len(rows):.0%}"


def diagnostics(rows: list[dict]) -> list[str]:
    swapped = [r for r in rows if "总判_反序" in r]
    if not swapped:
        return []
    agree = sum(r["总判_正序"] == r["总判_反序"] for r in swapped)
    position = Counter()
    for r in swapped:
        first_a, first_b = r["稿件A"], r["稿件B"]
        position["A" if r["总判_正序"] == first_a else "B" if r["总判_正序"] == first_b else "平"] += 1
        position["A" if r["总判_反序"] == first_b else "B" if r["总判_反序"] == first_a else "平"] += 1
    halo = sum(all(r[f"{d}_正序"] == r["总判_正序"] for d in DIMENSIONS) for r in swapped)
    return [
        "## 评审稳定性",
        "",
        f"- 总判正反序一致：{agree}/{len(swapped)}",
        f"- 位置胜出：A 位 {position['A']} 次，B 位 {position['B']} 次，平 {position['平']} 次",
        f"- 七个维度全部等于总判（正序）：{halo}/{len(swapped)}",
        "",
    ]


def summary_table(rows: list[dict], baselines: list[str]) -> list[str]:
    lines = [
        "| 对手 | 场次 | ours胜 | 平 | ours负 | 总判胜率 | " + " | ".join(DIMENSIONS) + " |",
        "|---" * (6 + len(DIMENSIONS)) + "|",
    ]
    for baseline in baselines:
        mine = [r for r in rows if r["对手"] == baseline]
        wins = sum(r["总判"] == em.OURS for r in mine)
        ties = sum(r["总判"] == "平" for r in mine)
        losses = len(mine) - wins - ties
        dims = " | ".join(rate(mine, dim) for dim in DIMENSIONS)
        lines.append(f"| {baseline} | {len(mine)} | {wins} | {ties} | {losses} | {rate(mine, '总判')} | {dims} |")
    return lines


def write_reports(rows: list[dict], baselines: list[str], files: list[str], out_dir: Path, judge_model: str) -> None:
    rows.sort(key=lambda r: (files.index(r["文件"]), baselines.index(r["对手"])))
    atomic_write(out_dir / "pairs.json", json.dumps(rows, ensure_ascii=False, indent=2) + "\n")

    with (out_dir / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["文件", "对手", "稿件A", "稿件B", "总判", *DIMENSIONS, "总判理由"])
        for row in rows:
            writer.writerow(
                [row["文件"], row["对手"], row["稿件A"], row["稿件B"], row["总判"], *(row[d] for d in DIMENSIONS), row["总判理由"]]
            )

    lines = [
        "# 对照人工剧本的两两对比",
        "",
        f"评审模型：{judge_model}；标准：从同名人工剧本整理的参考清单；比较：ours vs 每个 baseline。",
        "稿件顺序已随机，胜负已还原成方法名。胜率 =（ours 胜 + 0.5 × 平）/ 场次。",
        "",
        f"样本 {len(files)} 个：" + "、".join(Path(name).stem for name in files),
        "",
        *diagnostics(rows),
        "## ours 对每个 baseline",
        "",
        *summary_table(rows, baselines),
    ]
    atomic_write(out_dir / "summary.md", "\n".join(lines) + "\n")


def combine(dirs: list[str], tag: str) -> Path:
    """多个评审的 pairs.json 合成一张表：每场的胜负按场次汇总，各评审的总判胜率并列。"""
    per_judge = {name: json.loads((em.EVAL_DIR / name / "pairs.json").read_text(encoding="utf-8")) for name in dirs}
    rows = [r for judged in per_judge.values() for r in judged]
    baselines = list(dict.fromkeys(r["对手"] for r in rows))
    lines = [
        "# 多评审合并",
        "",
        f"评审结果：{'、'.join(dirs)}。所有评审的场次合在一起算胜率。",
        "",
        *summary_table(rows, baselines),
        "",
        "## 各评审的总判胜率",
        "",
        "| 对手 | " + " | ".join(dirs) + " |",
        "|---" * (1 + len(dirs)) + "|",
    ]
    for baseline in baselines:
        cells = [rate([r for r in per_judge[name] if r["对手"] == baseline], "总判") for name in dirs]
        lines.append(f"| {baseline} | " + " | ".join(cells) + " |")
    agree, total = 0, 0
    keyed = [{(r["文件"], r["对手"]): r["总判"] for r in judged} for judged in per_judge.values()]
    for key in set.intersection(*(set(k) for k in keyed)) if keyed else ():
        total += 1
        agree += len({k[key] for k in keyed}) == 1
    lines += ["", f"各评审对同一场总判一致：{agree}/{total}"]
    out = em.EVAL_DIR / f"pair_combined{tag}.md"
    atomic_write(out, "\n".join(lines) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="以人工剧本为标准，两两对比 ours 与 baseline")
    parser.add_argument("--judge-model", default=em.DEFAULT_JUDGE)
    parser.add_argument("--ref-model", default=em.DEFAULT_JUDGE, help="整理参考清单的模型，所有评审共用一份清单")
    parser.add_argument("--count", type=int, default=0, help="抽样批次数；0 表示全部能对齐的批次")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="指定文件名，逗号分隔")
    parser.add_argument("--baselines", default="", help="只对比这些 baseline，逗号分隔；默认全部")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ours-dir", default=str(em.OURS_DIR))
    parser.add_argument("--tag", default="", help="结果目录后缀，例如 _v2")
    parser.add_argument("--no-swap", action="store_true", help="每场只判一次，不做正反序")
    parser.add_argument("--base-url", default="", help="OpenAI 兼容中转地址，空则走内网代理")
    parser.add_argument("--api-key", default="", help="中转 API Key，空则读环境变量 JUDGE_API_KEY")
    parser.add_argument("--combine", default="", help="只合并这些结果目录（评估/ 下的目录名），逗号分隔")
    args = parser.parse_args()
    if args.tag and not em.SAFE_NAME.match(args.tag):
        raise ValueError(f"非法 tag：{args.tag}")
    if args.combine:
        dirs = [d.strip() for d in args.combine.split(",") if d.strip()]
        if not all(em.SAFE_NAME.match(d) for d in dirs):
            raise ValueError("非法目录名")
        print(f"输出：{combine(dirs, args.tag)}", flush=True)
        return
    for model in (args.judge_model, args.ref_model):
        if not em.SAFE_NAME.match(model):
            raise ValueError(f"非法模型名：{model}")
    em.OURS_DIR = Path(args.ours_dir)

    known = em.baseline_models()
    if args.baselines:
        baselines = [item.strip() for item in args.baselines.split(",") if item.strip()]
        unknown = [name for name in baselines if name not in known]
        if unknown:
            raise ValueError(f"未知 baseline：{unknown}")
    else:
        baselines = known
    only = [item.strip() for item in args.only.split(",") if item.strip()]
    files = matched_files(baselines, args.count, args.seed, only)
    jobs = [(name, method) for name in files for method in baselines if em.method_text(method, name)]
    out_dir = em.EVAL_DIR / f"pair_{args.judge_model}{args.tag}"
    ref_dir = em.EVAL_DIR / f"reference_{args.ref_model}_{REFERENCE_VERSION}"
    swap = not args.no_swap
    print(f"评审 {args.judge_model}；清单 {args.ref_model}；批次 {len(files)}；对比 {len(jobs)} 场；正反序 {swap}", flush=True)
    print("批次：" + "、".join(files), flush=True)

    install_wait_limit()
    import os

    base_url = args.base_url or os.environ.get("JUDGE_BASE_URL", "")
    api_key = args.api_key or os.environ.get("JUDGE_API_KEY", "")
    judge = em.Judge(args.judge_model, base_url=base_url, api_key=api_key)
    ref_judge = judge if (args.ref_model == args.judge_model and not base_url) else em.Judge(args.ref_model)
    rows: list[dict] = []
    failures: list[dict] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            references = dict(zip(files, pool.map(lambda f: build_reference(ref_judge, f, ref_dir), files)))
            print(f"参考清单完成：{ref_dir}", flush=True)
            futures = {
                pool.submit(judge_one, judge, name, method, references[name], args.seed, swap): (name, method)
                for name, method in jobs
            }
            for future in as_completed(futures):
                filename, method = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    failures.append({"文件": filename, "对手": method, "错误": str(exc)})
                    print(f"[失败] {method} {filename}：{exc}", flush=True)
                    continue
                with _write_lock:
                    rows.append(row)
                    atomic_write(out_dir / "pairs.json", json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
                dims = " ".join(f"{dim}{row[dim]}" for dim in DIMENSIONS)
                print(f"[完成] vs {method} {filename} 总判{row['总判']} {dims}", flush=True)
    finally:
        judge.close()
        if ref_judge is not judge:
            ref_judge.close()

    write_reports(rows, baselines, files, out_dir, args.judge_model)
    if failures:
        atomic_write(out_dir / "failures.json", json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
    print(f"输出：{out_dir}/pairs.json、pairs.csv、summary.md；失败 {len(failures)} 个", flush=True)


if __name__ == "__main__":
    main()
