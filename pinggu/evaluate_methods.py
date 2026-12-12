#!/usr/bin/env python3
"""对比评估：我们的方法 vs 各 baseline 模型，参照人工剧本在五个维度上打分。

挑选：从 Agent数据集/测试集正文_10集切分 里挑 5 个批次（每部剧最多一个、必须是完整 10 集、所有方法都有产出）。
流程：每个批次先让评审模型总结人工剧本的写法，再把梗概 + 人工剧本 + 写法总结 + 待评稿交给评审模型逐份打分。
输出：Agent_pinggu/评估/<评审模型>/scores.json、scores.csv、summary.md、human_analysis/*.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from expand_episodes import atomic_write, install_wait_limit

BASE_DIR = Path(__file__).resolve().parent
HUMAN_DIR = Path("/data/flux/zhangruizhi/Agent数据集/测试集正文_10集切分")
SYNOPSIS_DIR = Path("/data/flux/zhangruizhi/Agent数据集/测试集10集简短故事梗概")
OURS_DIR = Path("/data/flux/zhangruizhi/agent_new/batch_output")
BASELINE_DIR = BASE_DIR / "输出"
EVAL_DIR = BASE_DIR / "评估"
CACHE_DIR = BASE_DIR / "cache_eval"
HUMAN_PROMPT_PATH = BASE_DIR / "eval_human_prompt.md"
SCORE_PROMPT_PATH = BASE_DIR / "eval_score_prompt.md"

OURS = "ours"
DIMENSIONS = ("逻辑", "忠实度", "爽感", "钩子", "情感互动")
DEFAULT_JUDGE = "gemini-3.1-pro-preview"
SAMPLE_COUNT = 5
MAX_ATTEMPTS = 5
CACHE_VERSION = "eval-v3"
FILE_RE = re.compile(r"^(?P<name>.+)_第(?P<start>\d+)-(?P<end>\d+)集$")
SAFE_NAME = re.compile(r"^[\w.\-]+$")

_thread_local = threading.local()


def baseline_models() -> list[str]:
    return sorted(p.name for p in BASELINE_DIR.iterdir() if p.is_dir() and not p.name.startswith("_"))


def method_path(method: str, filename: str) -> Path:
    if method == OURS:
        return OURS_DIR / filename
    if not SAFE_NAME.match(method):
        raise ValueError(f"非法模型名：{method}")
    return BASELINE_DIR / method / filename


_SECTION_RE = re.compile(r"^=+\s*\n(第\d+-\d+集)\s*\n=+\s*$", re.M)


def _whole_series_section(method: str, filename: str) -> str | None:
    """整部剧一个文件（如 T02_剧名_第1-79集.txt）的 baseline，按「第11-20集」分节截出对应批次。"""
    match = FILE_RE.match(Path(filename).stem)
    if not match:
        return None
    label = f"第{int(match.group('start'))}-{int(match.group('end'))}集"
    for path in sorted((BASELINE_DIR / method).glob(f"*_{match.group('name')}_第*集.txt")):
        text = path.read_text(encoding="utf-8-sig")
        sections = list(_SECTION_RE.finditer(text))
        for idx, section in enumerate(sections):
            if section.group(1) == label:
                end = sections[idx + 1].start() if idx + 1 < len(sections) else len(text)
                body = text[section.end() : end].strip()
                return body or None
    return None


def method_text(method: str, filename: str) -> str | None:
    path = method_path(method, filename)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    if method == OURS:
        return None
    return _whole_series_section(method, filename)


def pick_files(methods: list[str], count: int, seed: int, only: list[str]) -> list[str]:
    """每部剧最多挑一个完整 10 集批次，且人工剧本、梗概和所有方法都有对应文件。"""
    def complete(name: str) -> bool:
        if not (HUMAN_DIR / name).is_file() or not (SYNOPSIS_DIR / name).is_file():
            return False
        return all(method_text(m, name) for m in methods)

    if only:
        missing = [name for name in only if not complete(name)]
        if missing:
            raise FileNotFoundError(f"这些文件不是每个方法都有：{missing}")
        return only
    by_series: dict[str, list[str]] = {}
    for path in sorted(HUMAN_DIR.glob("*.md")):
        match = FILE_RE.match(path.stem)
        if not match or int(match.group("end")) - int(match.group("start")) + 1 != 10:
            continue
        if complete(path.name):
            by_series.setdefault(match.group("name"), []).append(path.name)
    rng = random.Random(seed)
    series = sorted(by_series)
    rng.shuffle(series)
    return sorted(rng.choice(by_series[name]) for name in series[:count])


def render(path: Path, **values: str) -> str:
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace(f"<<{key}>>", value.replace("<<", "〈").replace(">>", "〉"))
    return text


def strip_title(text: str) -> str:
    """去掉首行标题，避免标题暴露是哪个方法生成的。"""
    lines = text.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def parse_scores(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("没有 JSON")
    data = json.loads(text[start : end + 1])
    result = {"总评": str(data.get("总评", "")).strip()}
    for dim in DIMENSIONS:
        item = data.get(dim)
        if not isinstance(item, dict):
            raise ValueError(f"缺少维度：{dim}")
        score = int(item.get("分"))
        if not 1 <= score <= 10:
            raise ValueError(f"{dim} 分数越界：{score}")
        result[dim] = {"分": score, "理由": str(item.get("理由", "")).strip()}
    return result


class Judge:
    def __init__(self, model: str, base_url: str = "", api_key: str = ""):
        from diskcache import Cache

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.cache = Cache(str(CACHE_DIR))
        self.lock = threading.Lock()

    def _client(self):
        client = getattr(_thread_local, "client", None)
        if client is None:
            from semantic_flow_sdk import OpenAIProxy

            client = OpenAIProxy()
            _thread_local.client = client
        return client

    def _call(self, prompt: str) -> str:
        if self.base_url:
            import urllib.request

            payload = json.dumps(
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"]["content"] or "").strip()
        answer = self._client().completions.create(
            model=self.model,
            prompt=prompt,
            temperature=0.0,
            extra_query={"proxy_r_db": True},
        )
        return (answer.choices[0].text or "").strip()

    def ask(self, prompt: str, parse=None):
        key = hashlib.sha256(
            json.dumps({"v": CACHE_VERSION, "m": self.model, "p": prompt}, ensure_ascii=False).encode()
        ).hexdigest()
        with self.lock:
            cached = self.cache.get(key)
        if isinstance(cached, str):
            try:
                return parse(cached) if parse else cached
            except (ValueError, TypeError, KeyError):
                pass
        current, last_error = prompt, None
        for attempt in range(MAX_ATTEMPTS):
            if attempt and not isinstance(last_error, (ValueError, TypeError, KeyError)):
                time.sleep(10 * attempt)
            try:
                raw = self._call(current)
                result = parse(raw) if parse else raw
                if not raw:
                    raise ValueError("返回为空")
            except (ValueError, TypeError, KeyError) as exc:
                last_error = exc
                current = prompt + f"\n\n上次输出无法解析：{exc}。请严格只输出要求的 JSON。"
                continue
            except Exception as exc:
                last_error = exc
                continue
            with self.lock:
                self.cache[key] = raw
            return result
        raise RuntimeError(f"{MAX_ATTEMPTS} 次都失败：{last_error}")

    def close(self) -> None:
        self.cache.close()


def analyze_human(judge: Judge, filename: str, out_dir: Path) -> str:
    path = out_dir / "human_analysis" / filename
    if path.is_file():
        return path.read_text(encoding="utf-8")
    prompt = render(
        HUMAN_PROMPT_PATH,
        TITLE=Path(filename).stem,
        HUMAN_SCRIPT=(HUMAN_DIR / filename).read_text(encoding="utf-8").strip(),
    )
    text = judge.ask(prompt)
    atomic_write(path, text + "\n")
    return text


def score_one(judge: Judge, filename: str, method: str, analysis: str) -> dict:
    prompt = render(
        SCORE_PROMPT_PATH,
        TITLE=Path(filename).stem,
        SYNOPSIS=strip_title((SYNOPSIS_DIR / filename).read_text(encoding="utf-8")),
        HUMAN_ANALYSIS=analysis.strip(),
        HUMAN_SCRIPT=(HUMAN_DIR / filename).read_text(encoding="utf-8").strip(),
        CANDIDATE=strip_title(method_text(method, filename) or ""),
    )
    result = judge.ask(prompt, parse=parse_scores)
    total = sum(result[dim]["分"] for dim in DIMENSIONS)
    return {"文件": filename, "方法": method, **result, "总分": total}


def write_reports(rows: list[dict], methods: list[str], files: list[str], out_dir: Path, judge_model: str) -> None:
    rows.sort(key=lambda r: (files.index(r["文件"]), methods.index(r["方法"])))
    atomic_write(out_dir / "scores.json", json.dumps(rows, ensure_ascii=False, indent=2) + "\n")

    with (out_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["文件", "方法", *DIMENSIONS, "总分", "总评"])
        for r in rows:
            writer.writerow([r["文件"], r["方法"], *(r[d]["分"] for d in DIMENSIONS), r["总分"], r["总评"]])

    def mean(values: list[float]) -> str:
        return f"{sum(values) / len(values):.2f}" if values else "-"

    lines = [
        "# 评估汇总",
        "",
        f"评审模型：{judge_model}；样本：{len(files)} 个批次；每个维度 1–10 分，总分 50。",
        "",
        "样本：" + "、".join(Path(f).stem for f in files),
        "",
        "## 各方法平均分",
        "",
        "| 方法 | " + " | ".join(DIMENSIONS) + " | 总分 |",
        "|---" * (len(DIMENSIONS) + 2) + "|",
    ]
    for method in methods:
        mine = [r for r in rows if r["方法"] == method]
        cells = [mean([r[d]["分"] for r in mine]) for d in DIMENSIONS]
        lines.append(f"| {method} | " + " | ".join(cells) + f" | {mean([r['总分'] for r in mine])} |")
    lines += ["", "## 各批次总分", "", "| 文件 | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for filename in files:
        cells = []
        for method in methods:
            hit = [r for r in rows if r["文件"] == filename and r["方法"] == method]
            cells.append(str(hit[0]["总分"]) if hit else "-")
        lines.append(f"| {Path(filename).stem} | " + " | ".join(cells) + " |")
    atomic_write(out_dir / "summary.md", "\n".join(lines) + "\n")


def combine_reports(judges: list[str], tag: str = "") -> Path:
    """把多个评审模型的 scores.json 合到一张表：每个评审各自的平均总分，以及各维度的跨评审平均。"""
    per_judge = {j: json.loads((EVAL_DIR / j / "scores.json").read_text(encoding="utf-8")) for j in judges}
    methods = list(dict.fromkeys(r["方法"] for rows in per_judge.values() for r in rows))

    def mean(values: list[float]) -> str:
        return f"{sum(values) / len(values):.2f}" if values else "-"

    lines = [
        "# 多评审汇总",
        "",
        f"评审模型：{'、'.join(judges)}；每个维度 1–10 分，总分 50。",
        "",
        "## 各维度跨评审平均",
        "",
        "| 方法 | " + " | ".join(DIMENSIONS) + " | 总分 | " + " | ".join(f"{j} 总分" for j in judges) + " |",
        "|---" * (len(DIMENSIONS) + 2 + len(judges)) + "|",
    ]
    for method in methods:
        rows = [r for j in judges for r in per_judge[j] if r["方法"] == method]
        cells = [mean([r[d]["分"] for r in rows]) for d in DIMENSIONS]
        judge_cells = [mean([r["总分"] for r in per_judge[j] if r["方法"] == method]) for j in judges]
        lines.append(
            f"| {method} | " + " | ".join(cells) + f" | {mean([r['总分'] for r in rows])} | "
            + " | ".join(judge_cells) + " |"
        )
    out = EVAL_DIR / f"summary_combined{tag}.md"
    atomic_write(out, "\n".join(lines) + "\n")
    return out


def main() -> None:
    global OURS_DIR
    parser = argparse.ArgumentParser(description="参照人工剧本，对比评估我们的方法与 baseline")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--count", type=int, default=SAMPLE_COUNT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="指定文件名，逗号分隔；不指定则自动挑选")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--combine", default="", help="只合并这些评审结果目录，逗号分隔")
    parser.add_argument("--ours-dir", default=str(OURS_DIR), help="我们方法的产出目录")
    parser.add_argument("--tag", default="", help="结果目录后缀，例如 _v2，避免覆盖旧结果")
    args = parser.parse_args()
    if args.tag and not SAFE_NAME.match(args.tag):
        raise ValueError(f"非法 tag：{args.tag}")
    if args.combine:
        judges = [j.strip() for j in args.combine.split(",") if j.strip()]
        if not all(SAFE_NAME.match(j) for j in judges):
            raise ValueError("非法评审模型名")
        print(f"输出：{combine_reports(judges, args.tag)}", flush=True)
        return
    OURS_DIR = Path(args.ours_dir)
    if not SAFE_NAME.match(args.judge_model):
        raise ValueError(f"非法评审模型名：{args.judge_model}")

    methods = [OURS, *baseline_models()]
    only = [item.strip() for item in args.only.split(",") if item.strip()]
    files = pick_files(methods, args.count, args.seed, only)
    out_dir = EVAL_DIR / f"{args.judge_model}{args.tag}"
    print(f"评审模型 {args.judge_model}；方法 {methods}", flush=True)
    print("挑选的批次：" + "、".join(files), flush=True)

    install_wait_limit()
    judge = Judge(args.judge_model)
    rows: list[dict] = []
    failures: list[dict] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            analyses = dict(zip(files, pool.map(lambda f: analyze_human(judge, f, out_dir), files)))
            print("人工剧本写法总结完成", flush=True)
            futures = {
                pool.submit(score_one, judge, f, m, analyses[f]): (f, m) for f in files for m in methods
            }
            for future in as_completed(futures):
                filename, method = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    failures.append({"文件": filename, "方法": method, "错误": str(exc)})
                    print(f"[失败] {method} {filename}：{exc}", flush=True)
                    continue
                rows.append(row)
                scores = " ".join(f"{d}{row[d]['分']}" for d in DIMENSIONS)
                print(f"[完成] {method} {filename} {scores} 总分{row['总分']}", flush=True)
    finally:
        judge.close()

    write_reports(rows, methods, files, out_dir, args.judge_model)
    if failures:
        atomic_write(out_dir / "failures.json", json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
    print(f"输出：{out_dir}/scores.json、scores.csv、summary.md；失败 {len(failures)} 个", flush=True)


if __name__ == "__main__":
    main()
