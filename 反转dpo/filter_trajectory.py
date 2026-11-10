#!/usr/bin/env python3
"""删掉剧情走向相同的 chosen/rejected，保留关键事实不同的样本。

结束边界相同不算走向相同。只比较中间的决定性动作和事实状态。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dpo_73_synopsis_v2_gemini.json"
BACKUP_PATH = BASE_DIR / "dpo_73_synopsis_v2_gemini.before_filter.json"
JUDGMENT_PATH = BASE_DIR / "trajectory_judgments.json"
DROPPED_PATH = BASE_DIR / "dropped_similar_trajectory.json"
CACHE_DIR = BASE_DIR / "cache_trajectory"
MODEL = "gemini-3.7-flash"
TEMPERATURE = 0.0
CACHE_VERSION = "trajectory-filter-v1"
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = int(os.getenv("DPO_MAX_WAIT", "240"))

PROMPT = """你比较同一段短剧任务下的正例和负例，判断中间过程的剧情走向是否相同。
两段都必须到达同一个结束边界。结束边界相同，不能当作走向相同。

相似走向：关键人物做了同一串决定性动作，关键事实状态一致。措辞、详略、情绪强弱不同，仍然算相似。
不同走向：至少有一项关键事实或决定性动作不同。例如某人已死或仍在抢救，选中的人不同，脱险方式不同，谁做了决定性行动不同，某件关键事发生或没有发生。

只输出合法 JSON，不要使用 Markdown。
走向相同时 conflicts 为空数组。走向不同时，conflicts 至少写出一条“人物或事件：正例事实 vs 负例事实”。

{
  "trajectory": "same 或 different",
  "conflicts": [],
  "reason": "一句话说明依据"
}

正例：
{{chosen}}

负例：
{{rejected}}
"""

_thread_local = threading.local()
_wait_limit_installed = False


def install_wait_limit() -> None:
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


def parse_judgment(raw: str) -> dict:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回空文本")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未找到 JSON")
    data = json.loads(text[start:end + 1])
    trajectory = data.get("trajectory")
    if trajectory not in {"same", "different"}:
        raise ValueError(f"trajectory 非法：{trajectory}")
    conflicts = data.get("conflicts", [])
    if not isinstance(conflicts, list) or any(not isinstance(item, str) or not item.strip() for item in conflicts):
        raise ValueError("conflicts 必须是非空字符串列表")
    reason = data.get("reason", "")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason 为空")
    conflicts = [item.strip() for item in conflicts]
    if trajectory == "different" and not conflicts:
        raise ValueError("判定不同走向时没有写出事实差异")
    if trajectory == "same" and conflicts:
        raise ValueError("判定走向相同时不应填写事实差异")
    return {"trajectory": trajectory, "conflicts": conflicts, "reason": reason.strip()}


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

    def request(self, chosen: str, rejected: str) -> dict:
        prompt = (
            PROMPT.replace("{{chosen}}", chosen.strip())
            .replace("{{rejected}}", rejected.strip())
        )
        key = hashlib.sha256(
            json.dumps(
                {"version": CACHE_VERSION, "model": MODEL, "temperature": TEMPERATURE, "prompt": prompt},
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()
        with self._cache_lock:
            cached = self.cache.get(key) if key in self.cache else None
        if isinstance(cached, str):
            try:
                return parse_judgment(cached)
            except (ValueError, TypeError, json.JSONDecodeError):
                with self._cache_lock:
                    if key in self.cache:
                        del self.cache[key]
        current = prompt
        last_error = None
        for _attempt in range(MAX_ATTEMPTS):
            try:
                answer = self._client().completions.create(
                    model=MODEL,
                    prompt=current,
                    temperature=TEMPERATURE,
                    extra_query={"proxy_r_db": True, "return_reason": True},
                )
                raw = answer.choices[0].text
                parsed = parse_judgment(raw)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                current = prompt + f"\n\n上次输出未通过校验：{exc}\n请只重新输出一个合法 JSON。"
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


def main() -> None:
    parser = argparse.ArgumentParser(description="删除剧情走向相同的 DPO 样本")
    parser.add_argument("--workers", type=int, default=int(os.getenv("DPO_WORKERS", "6")))
    parser.add_argument("--limit", type=int, default=None, help="只判断前 N 条，不改数据集")
    parser.add_argument("--indexes", default="", help="只判断这些下标，逗号分隔，不改数据集")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers 必须大于 0")

    install_wait_limit()
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("数据集不是非空列表")
    selected = list(range(len(records)))
    if args.indexes.strip():
        selected = [int(item) for item in args.indexes.split(",") if item.strip()]
    elif args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit 必须大于 0")
        selected = selected[:args.limit]
    apply_filter = args.limit is None and not args.indexes.strip()

    runner = ModelRunner(CACHE_DIR)
    judgments = {}
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for index in selected:
                record = records[index]
                future = pool.submit(
                    runner.request,
                    record["chosen"]["value"],
                    record["rejected"]["value"],
                )
                futures[future] = index
            done = 0
            for future in as_completed(futures):
                index = futures[future]
                done += 1
                generator = records[index]["rejected"].get("generator", "")
                try:
                    judgment = future.result()
                except Exception as exc:
                    failures.append({"index": index, "generator": generator, "错误": str(exc)})
                    print(f"[失败] {done}/{len(selected)} #{index} {generator}：{exc}", flush=True)
                    continue
                judgments[index] = judgment
                print(
                    f"[{judgment['trajectory']}] {done}/{len(selected)} #{index} {generator} {judgment['reason']}",
                    flush=True,
                )
    finally:
        runner.close()

    items = []
    for index in sorted(judgments):
        items.append({
            "index": index,
            "generator": records[index]["rejected"].get("generator", ""),
            **judgments[index],
        })
    atomic_write(JUDGMENT_PATH, json.dumps(items, ensure_ascii=False, indent=2) + "\n")
    if failures:
        atomic_write(BASE_DIR / "trajectory_errors.json", json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(f"{len(failures)} 条判断失败，未修改数据集")
    if not apply_filter:
        print(f"试判 {len(items)} 条，未修改数据集", flush=True)
        return

    if not BACKUP_PATH.is_file():
        shutil.copyfile(DATA_PATH, BACKUP_PATH)
    kept = []
    dropped = []
    for index, record in enumerate(records):
        judgment = judgments[index]
        payload = {
            "index": index,
            "generator": record["rejected"].get("generator", ""),
            "trajectory": judgment["trajectory"],
            "conflicts": judgment["conflicts"],
            "reason": judgment["reason"],
            "record": record,
        }
        if judgment["trajectory"] == "same":
            dropped.append(payload)
        else:
            kept.append(record)
    atomic_write(DATA_PATH, json.dumps(kept, ensure_ascii=False, indent=2) + "\n")
    atomic_write(DROPPED_PATH, json.dumps(dropped, ensure_ascii=False, indent=2) + "\n")
    print(f"保留 {len(kept)} 条，删除相似走向 {len(dropped)} 条", flush=True)


if __name__ == "__main__":
    main()
