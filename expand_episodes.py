#!/usr/bin/env python3
"""把测试集简短故事梗概扩写为分集剧情概述。

输入：Agent数据集/测试集10集简短故事梗概/*.md
提示：Agent_pinggu/prompt.txt（指令段复用，作品名、集数区间和梗概按文件填入）
输出：Agent_pinggu/输出/<模型>/<剧本名>_第<起>-<止>集.md

调用方式对齐关系抽取里的 ModelRunner：diskcache、completions.create、
格式失败时把校验错误拼回提示再请求一次。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = Path("/data/flux/zhangruizhi/Agent数据集/测试集10集简短故事梗概")
PROMPT_PATH = BASE_DIR / "prompt.txt"
OUTPUT_DIR = BASE_DIR / "输出"
CACHE_DIR = BASE_DIR / "cache_expand"
MODELS = (
    # "gemini-3.7-flash",
    # "gpt-5.5",
    #"deepseek-v4-pro",
    "claude-4.5-opus",
)
TEMPERATURE = float(os.getenv("PINGGU_TEMPERATURE", "0.7"))
THINK_TOKENS = os.getenv("PINGGU_THINK_TOKENS")
CACHE_VERSION = "outline-expand-v1"
MAX_ATTEMPTS = 3
# 代理对未完成请求会一直返回 202。单次等待超过该秒数就放弃，避免一个请求卡住整批任务。
MAX_WAIT_SECONDS = int(os.getenv("PINGGU_MAX_WAIT", "240"))

FILE_RE = re.compile(r"^(?P<name>.+)_第(?P<start>\d+)-(?P<end>\d+)集$")
RANGE_SENTENCE = re.compile(
    r"必须恰好覆盖输入指定的全部集数：从第\d+集到第\d+集，共\d+集；不能多写或少写集数。"
)
EP_HEADER = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*\s*)?第\s*(\d+)\s*集(?:\s*\*\*)?\s*$",
    re.M,
)
FIELDS = ("正文", "剧情重点", "反转", "集尾钩子", "事件进展")
PROGRESS = ("新提出", "推进中", "阶段性完成", "主线闭环")

_thread_local = threading.local()
_failures_lock = threading.Lock()
_wait_limit_installed = False


def install_wait_limit() -> None:
    """给代理的 202 轮询加上限时。SDK 默认会一直等到返回为止。"""
    global _wait_limit_installed
    if _wait_limit_installed:
        return
    import time
    from semantic_flow_sdk.llms import open_ai as proxy_mod

    client_cls = proxy_mod.LlmProxyHttpxClient

    def send(self, request, *, stream=False, auth=proxy_mod.USE_CLIENT_DEFAULT,
             follow_redirects=proxy_mod.USE_CLIENT_DEFAULT):
        response = super(client_cls, self).send(
            request, stream=stream, auth=auth, follow_redirects=follow_redirects
        )
        started = time.monotonic()
        while response.status_code == 202:
            if time.monotonic() - started > MAX_WAIT_SECONDS:
                raise TimeoutError(f"代理等待超过{MAX_WAIT_SECONDS}秒仍未返回结果")
            time.sleep(1)
            request.url = request.url.copy_set_param("proxy_wait_id", response.headers.get("Wait_ID"))
            response = super(client_cls, self).send(
                request, stream=stream, auth=auth, follow_redirects=follow_redirects
            )
        return response

    client_cls.send = send
    _wait_limit_installed = True


def load_instruction() -> str:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    marker = "\n作品名称："
    index = text.find(marker)
    if index < 0:
        raise ValueError("prompt.txt 缺少“作品名称：”段落，无法按文件填入梗概")
    instruction = text[:index].rstrip() + "\n"
    if not RANGE_SENTENCE.search(instruction):
        raise ValueError("prompt.txt 缺少可替换的集数覆盖要求")
    return instruction


def build_prompt(instruction: str, name: str, start: int, end: int, synopsis: str) -> str:
    count = end - start + 1
    head = RANGE_SENTENCE.sub(
        f"必须恰好覆盖输入指定的全部集数：从第{start}集到第{end}集，共{count}集；不能多写或少写集数。",
        instruction,
        count=1,
    )
    return (
        f"{head}\n"
        f"作品名称：{name}\n"
        f"需要展开的集数：第{start}—{end}集\n"
        f"简短故事梗概：\n{synopsis.strip()}\n"
    )


def parse_source(path: Path) -> tuple[str, int, int, str]:
    match = FILE_RE.match(path.stem)
    if not match:
        raise ValueError(f"文件名无法解析剧名和集数：{path.name}")
    name = match.group("name").strip()
    start, end = int(match.group("start")), int(match.group("end"))
    if not name or "/" in name or "\\" in name or name in {".", ".."} or start > end:
        raise ValueError(f"非法剧名或集数区间：{path.name}")
    raw = path.read_text(encoding="utf-8-sig").strip()
    lines = raw.splitlines()
    if lines and lines[0].lstrip().startswith("#"):
        synopsis = "\n".join(lines[1:]).strip()
    else:
        synopsis = raw
    if not synopsis:
        raise ValueError(f"梗概为空：{path.name}")
    return name, start, end, synopsis


def validate_outline(raw: str, start: int, end: int) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回空文本")
    text = raw.strip()
    text = re.sub(r"^```(?:markdown|md|text)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    headers = list(EP_HEADER.finditer(text))
    numbers = [int(item.group(1)) for item in headers]
    expected = list(range(start, end + 1))
    if numbers != expected:
        raise ValueError(f"集号应为第{start}集到第{end}集，实际为{numbers}")
    for index, header in enumerate(headers):
        block_end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block = text[header.end():block_end]
        episode = numbers[index]
        for field in FIELDS:
            if not re.search(rf"^\s*{field}\s*[:：]\s*\S", block, re.M):
                raise ValueError(f"第{episode}集缺少或空的字段：{field}")
        progress = re.search(r"^\s*事件进展\s*[:：]\s*(.+)$", block, re.M)
        if not progress or not any(label in progress.group(1) for label in PROGRESS):
            raise ValueError(f"第{episode}集事件进展不在允许枚举内")
    return text + "\n"


class ModelRunner:
    def __init__(self, cache_dir: Path):
        from diskcache import Cache

        self.cache = Cache(str(cache_dir))
        self._cache_lock = threading.Lock()

    def _client(self):
        client = getattr(_thread_local, "client", None)
        if client is None:
            from semantic_flow_sdk import OpenAIProxy

            client = OpenAIProxy()
            _thread_local.client = client
        return client

    def request(self, model: str, prompt: str, start: int, end: int) -> str:
        extra_body = {}
        if THINK_TOKENS:
            extra_body = {"extra_body": {"think_tokens": int(THINK_TOKENS)}}
        identity = {
            "version": CACHE_VERSION,
            "model": model,
            "temperature": TEMPERATURE,
            "extra_body": extra_body,
            "prompt": prompt,
        }
        key = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        with self._cache_lock:
            cached = self.cache.get(key) if key in self.cache else None
        if isinstance(cached, str):
            try:
                return validate_outline(cached, start, end)
            except (ValueError, TypeError, KeyError):
                with self._cache_lock:
                    if key in self.cache:
                        del self.cache[key]
        current_prompt = prompt
        last_error = None
        for _attempt in range(MAX_ATTEMPTS):
            kwargs = {
                "model": model,
                "prompt": current_prompt,
                "temperature": TEMPERATURE,
                "extra_query": {"proxy_r_db": True, "return_reason": True},
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            try:
                answer = self._client().completions.create(**kwargs)
                raw = answer.choices[0].text
                parsed = validate_outline(raw, start, end)
            except (ValueError, TypeError, KeyError) as exc:
                last_error = exc
                current_prompt = (
                    prompt
                    + "\n\n上次输出未通过格式校验："
                    + str(exc)
                    + f"\n请重新输出第{start}集到第{end}集的完整分集概述，"
                    + "严格按模板逐集重复，不能少集、多集或留空字段。"
                )
                continue
            except Exception as exc:
                last_error = exc
                continue
            with self._cache_lock:
                self.cache[key] = raw
            return parsed
        raise ValueError(f"{MAX_ATTEMPTS}次输出均未通过校验：{last_error}")

    def close(self) -> None:
        self.cache.close()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def output_path(model: str, name: str, start: int, end: int) -> Path:
    if "/" in model or "\\" in model or model.startswith("."):
        raise ValueError(f"非法模型名：{model}")
    return OUTPUT_DIR / model / f"{name}_第{start}-{end}集.md"


def collect_jobs(models: list[str], only: str | None, overwrite: bool) -> tuple[list[dict], list[dict]]:
    files = sorted(p for p in INPUT_DIR.glob("*.md") if p.is_file())
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
        files = [p for p in files if p.name in wanted or p.stem in wanted]
    if not files:
        raise ValueError("未找到待处理的梗概文件")
    jobs = []
    skipped = []
    for path in files:
        name, start, end, synopsis = parse_source(path)
        for model in models:
            dest = output_path(model, name, start, end)
            if dest.is_file() and not overwrite:
                try:
                    validate_outline(dest.read_text(encoding="utf-8"), start, end)
                    skipped.append({"模型": model, "文件": dest.name})
                    continue
                except (ValueError, OSError, TypeError):
                    pass
            jobs.append({
                "source": path.name,
                "model": model,
                "name": name,
                "start": start,
                "end": end,
                "synopsis": synopsis,
                "dest": dest,
            })
    return jobs, skipped


def run_job(runner: ModelRunner, instruction: str, job: dict) -> dict:
    prompt = build_prompt(instruction, job["name"], job["start"], job["end"], job["synopsis"])
    text = runner.request(job["model"], prompt, job["start"], job["end"])
    atomic_write(job["dest"], text)
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description="用多个模型把简短梗概扩写成分集概述")
    parser.add_argument("--models", default=",".join(MODELS), help="逗号分隔的模型名")
    parser.add_argument("--only", default=os.getenv("PINGGU_ONLY_FILE"), help="只处理指定输入文件名，逗号分隔")
    parser.add_argument("--workers", type=int, default=int(os.getenv("PINGGU_WORKERS", "4")))
    parser.add_argument("--overwrite", action="store_true", help="覆盖已通过校验的输出")
    parser.add_argument("--dry-run", action="store_true", help="只打印任务，不调用模型")
    args = parser.parse_args()
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    if not models:
        raise ValueError("至少指定一个模型")
    if args.workers < 1:
        raise ValueError("workers 必须大于 0")
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(INPUT_DIR)

    install_wait_limit()
    instruction = load_instruction()
    jobs, skipped = collect_jobs(models, args.only, args.overwrite)
    print(f"跳过已完成 {len(skipped)} 个，待生成 {len(jobs)} 个", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"[待生成] {job['model']} {job['dest'].name}", flush=True)
        return

    runner = ModelRunner(CACHE_DIR)
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_job, runner, instruction, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                label = f"{job['model']} {job['dest'].name}"
                try:
                    future.result()
                except Exception as exc:
                    item = {"模型": job["model"], "文件": job["source"], "错误": str(exc)}
                    with _failures_lock:
                        failures.append(item)
                    print(f"[失败] {label}：{exc}", flush=True)
                    continue
                print(f"[写入] {label}", flush=True)
    finally:
        runner.close()
    atomic_write(
        OUTPUT_DIR / "_run_errors.json",
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n",
    )
    if failures:
        raise SystemExit(f"{len(failures)} 个任务失败，详见 输出/_run_errors.json")


if __name__ == "__main__":
    main()
