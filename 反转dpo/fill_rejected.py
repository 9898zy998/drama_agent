#!/usr/bin/env python3
"""用 gemini-3.7-flash 为 DPO 样本生成两条 rejected。

输入：LlamaFactory/data/dpo_73_synopsis_v2_sharegpt.json 中 conversations 的 value。
gemini1 使用 prompt1.txt（平淡、缺少戏剧性反转）。
gemini2 使用 prompt2.txt（有反转，但有一处关键逻辑缺陷）。
成功时把模型 JSON 里的剧情概述写入 rejected.value，from 改为 gemini1 或 gemini2。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SOURCE_PATH = Path(
    "/data/flux/zhangruizhi/LlamaFactory/data/dpo_73_synopsis_v2_sharegpt.json"
)
SNAPSHOT_PATH = BASE_DIR / "dpo_73_synopsis_v2_sharegpt.source.json"
OUTPUT_PATH = BASE_DIR / "dpo_73_synopsis_v2_gemini.json"
PROGRESS_PATH = BASE_DIR / "dpo_73_synopsis_v2_gemini.progress.json"
SKIP_PATH = BASE_DIR / "skip_reasons.json"
CACHE_DIR = BASE_DIR / "cache_rejected"
MODEL = "gemini-3.7-flash"
TEMPERATURE = float(os.getenv("DPO_TEMPERATURE", "0.7"))
THINK_TOKENS = os.getenv("DPO_THINK_TOKENS")
CACHE_VERSION = "rejected-gemini-v2-len"
MAX_ATTEMPTS = 4
LENGTH_RATIO = 0.15
MAX_WAIT_SECONDS = int(os.getenv("DPO_MAX_WAIT", "240"))

VARIANTS = (
    {"name": "gemini1", "prompt": BASE_DIR / "prompt1.txt", "negative_type": "flat"},
    {"name": "gemini2", "prompt": BASE_DIR / "prompt2.txt", "negative_type": "unsupported"},
)

_thread_local = threading.local()
_write_lock = threading.Lock()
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


def conversation_text(item: dict) -> str:
    parts = []
    for message in item.get("conversations") or []:
        if isinstance(message, dict) and isinstance(message.get("value"), str):
            text = message["value"].strip()
            if text:
                parts.append(text)
    if not parts:
        raise ValueError("conversations 的 value 为空")
    return "\n".join(parts)


def extract_sections(text: str) -> tuple[str, str, str]:
    background_at = text.rfind("【已有背景】")
    prior_at = text.rfind("【前置事件】")
    ending_at = text.rfind("【结束边界】")
    if not (0 <= background_at < prior_at < ending_at):
        raise ValueError("缺少已有背景、前置事件或结束边界")
    background = text[background_at + len("【已有背景】"):prior_at].strip()
    prior = text[prior_at + len("【前置事件】"):ending_at].strip()
    ending = text[ending_at + len("【结束边界】"):].strip()
    if not prior or not ending:
        raise ValueError("前置事件或结束边界为空")
    if not background:
        background = "（无）"
    return background, prior, ending


def length_bounds(chosen: str) -> tuple[int, int, int]:
    target = len(chosen.strip())
    if target <= 0:
        raise ValueError("chosen 为空")
    low = max(1, round(target * (1 - LENGTH_RATIO)))
    high = max(low, round(target * (1 + LENGTH_RATIO)))
    return target, low, high


def build_prompt(template: str, background: str, prior: str, ending: str, target: int, low: int, high: int) -> str:
    prompt = (
        template.replace("{{已有背景}}", background)
        .replace("{{前置事件}}", prior)
        .replace("{{结束边界}}", ending)
        .replace("{{目标字数}}", str(target))
        .replace("{{字数下限}}", str(low))
        .replace("{{字数上限}}", str(high))
    )
    if "{{" in prompt:
        raise ValueError("提示模板仍有未替换的占位符")
    return prompt


def parse_output(raw: str, negative_type: str, low: int, high: int) -> tuple[str, str, str]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回空文本")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未找到 JSON 对象")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON 不是对象")
    status = data.get("status")
    if status not in {"ok", "skip"}:
        raise ValueError(f"status 非法：{status}")
    if data.get("negative_type") != negative_type:
        raise ValueError(f"negative_type 应为 {negative_type}")
    rejected = data.get("rejected", "")
    if not isinstance(rejected, str):
        raise ValueError("rejected 不是字符串")
    if status == "ok":
        rejected = rejected.strip()
        if not rejected:
            raise ValueError("成功时 rejected 为空")
        size = len(rejected)
        if not low <= size <= high:
            raise ValueError(f"正文字数为{size}，需要在{low}到{high}字之间")
        return rejected, "ok", ""
    reason = data.get("reason", "")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("skip 缺少 reason")
    return "", "skip", reason.strip()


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

    def request(self, prompt: str, negative_type: str, low: int, high: int) -> tuple[str, str, str]:
        extra_body = {}
        if THINK_TOKENS:
            extra_body = {"extra_body": {"think_tokens": int(THINK_TOKENS)}}
        identity = {
            "version": CACHE_VERSION,
            "model": MODEL,
            "temperature": TEMPERATURE,
            "negative_type": negative_type,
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
                return parse_output(cached, negative_type, low, high)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                with self._cache_lock:
                    if key in self.cache:
                        del self.cache[key]
        current_prompt = prompt
        last_error = None
        for _attempt in range(MAX_ATTEMPTS):
            kwargs = {
                "model": MODEL,
                "prompt": current_prompt,
                "temperature": TEMPERATURE,
                "extra_query": {"proxy_r_db": True, "return_reason": True},
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            try:
                answer = self._client().completions.create(**kwargs)
                raw = answer.choices[0].text
                parsed = parse_output(raw, negative_type, low, high)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                current_prompt = (
                    prompt
                    + "\n\n上次输出未通过校验："
                    + str(exc)
                    + f"\n请只重新输出一个合法 JSON 对象，不要使用 Markdown 代码块。"
                    + f"成功时 rejected 必须在{low}到{high}字之间。"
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


def load_source(use_snapshot: bool) -> list[dict]:
    path = SOURCE_PATH
    if use_snapshot:
        if not SNAPSHOT_PATH.is_file():
            raw = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or not raw:
                raise ValueError("源数据不是非空列表")
            atomic_write(SNAPSHOT_PATH, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        path = SNAPSHOT_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("源数据不是非空列表")
    return raw


def load_templates() -> dict[str, str]:
    templates = {}
    for variant in VARIANTS:
        text = variant["prompt"].read_text(encoding="utf-8")
        required = ("{{已有背景}}", "{{前置事件}}", "{{结束边界}}", "{{目标字数}}", "{{字数下限}}", "{{字数上限}}")
        if any(token not in text for token in required):
            raise ValueError(f"{variant['prompt'].name} 缺少占位符")
        templates[variant["name"]] = text
    return templates


def collect_jobs(items: list[dict], limit: int | None) -> list[dict]:
    selected = items if limit is None else items[:limit]
    jobs = []
    for index, item in enumerate(selected):
        background, prior, ending = extract_sections(conversation_text(item))
        chosen = item.get("chosen", {}).get("value", "")
        if not isinstance(chosen, str):
            raise ValueError(f"第{index}条 chosen 不是字符串")
        target, low, high = length_bounds(chosen)
        jobs.append({
            "index": index,
            "background": background,
            "prior": prior,
            "ending": ending,
            "target": target,
            "low": low,
            "high": high,
        })
    return jobs


def assemble(items: list[dict], results: dict[tuple[int, str], dict], limit: int | None) -> tuple[list[dict], list[dict]]:
    selected = items if limit is None else items[:limit]
    output = []
    skips = []
    for index, item in enumerate(selected):
        for variant in VARIANTS:
            found = results.get((index, variant["name"]))
            record = copy.deepcopy(item)
            if found is None:
                record["rejected"] = {"from": "gpt", "value": "", "generator": variant["name"]}
            else:
                record["rejected"] = {
                    "from": "gpt",
                    "value": found["value"],
                    "generator": variant["name"],
                }
                if found["status"] == "skip":
                    skips.append({
                        "index": index,
                        "from": variant["name"],
                        "reason": found["reason"],
                    })
            output.append(record)
    return output, skips


def save_outputs(
    items: list[dict],
    results: dict[tuple[int, str], dict],
    limit: int | None,
    write_final: bool,
) -> None:
    output, skips = assemble(items, results, limit)
    text = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    atomic_write(PROGRESS_PATH, text)
    atomic_write(SKIP_PATH, json.dumps(skips, ensure_ascii=False, indent=2) + "\n")
    if write_final:
        atomic_write(OUTPUT_PATH, text)


def main() -> None:
    parser = argparse.ArgumentParser(description="调用 gemini-3.7-flash 填写 DPO rejected")
    parser.add_argument("--workers", type=int, default=int(os.getenv("DPO_WORKERS", "4")))
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条，便于试跑")
    parser.add_argument("--dry-run", action="store_true", help="只检查输入和提示，不调用模型")
    parser.add_argument("--source", type=Path, default=None, help="改用这份 JSON，不读旧快照")
    parser.add_argument("--output", type=Path, default=None, help="结果写入该文件，不覆盖旧 gemini 训练集")
    args = parser.parse_args()
    global SOURCE_PATH, OUTPUT_PATH, PROGRESS_PATH, SKIP_PATH, CACHE_DIR
    if args.source is not None:
        SOURCE_PATH = args.source
    if args.output is not None:
        OUTPUT_PATH = args.output
        PROGRESS_PATH = args.output.with_name(args.output.stem + ".progress.json")
        SKIP_PATH = args.output.with_name(args.output.stem + ".skip.json")
        CACHE_DIR = BASE_DIR / f"cache_rejected_{args.output.stem}"
    if args.workers < 1:
        raise ValueError("workers 必须大于 0")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit 必须大于 0")

    install_wait_limit()
    items = load_source(use_snapshot=args.source is None)
    templates = load_templates()
    jobs = collect_jobs(items, args.limit)
    tasks = [(job, variant) for job in jobs for variant in VARIANTS]
    print(f"样本 {len(jobs)} 条，待生成 {len(tasks)} 个 rejected", flush=True)
    if args.dry_run:
        sample = tasks[0]
        prompt = build_prompt(
            templates[sample[1]["name"]],
            sample[0]["background"],
            sample[0]["prior"],
            sample[0]["ending"],
            sample[0]["target"],
            sample[0]["low"],
            sample[0]["high"],
        )
        print(prompt[:400], flush=True)
        return

    runner = ModelRunner(CACHE_DIR)
    results: dict[tuple[int, str], dict] = {}
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for job, variant in tasks:
                prompt = build_prompt(
                    templates[variant["name"]],
                    job["background"],
                    job["prior"],
                    job["ending"],
                    job["target"],
                    job["low"],
                    job["high"],
                )
                future = pool.submit(
                    runner.request, prompt, variant["negative_type"], job["low"], job["high"]
                )
                futures[future] = (job["index"], variant["name"])
            done = 0
            for future in as_completed(futures):
                index, name = futures[future]
                done += 1
                try:
                    value, status, reason = future.result()
                except Exception as exc:
                    failures.append({"index": index, "from": name, "错误": str(exc)})
                    print(f"[失败] {done}/{len(tasks)} #{index} {name}：{exc}", flush=True)
                    continue
                results[(index, name)] = {"value": value, "status": status, "reason": reason}
                label = "skip" if status == "skip" else f"{len(value)}字"
                print(f"[完成] {done}/{len(tasks)} #{index} {name} {label}", flush=True)
                if done % 4 == 0 or done == len(tasks):
                    with _write_lock:
                        save_outputs(items, results, args.limit, write_final=False)
    finally:
        with _write_lock:
            save_outputs(
                items,
                results,
                args.limit,
                write_final=args.output is not None or (not failures and args.limit is None),
            )
        runner.close()
    if failures:
        error_path = BASE_DIR / "run_errors.json"
        if args.output is not None:
            error_path = args.output.with_name(args.output.stem + ".errors.json")
        atomic_write(error_path, json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(f"{len(failures)} 个任务失败，详见 run_errors.json")
    print(f"已写入 {OUTPUT_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
