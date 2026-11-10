#!/usr/bin/env python3
"""逐条修订 chosen：保留反转和结束时的状态，不照抄结束边界原句。

新增句不能重演已发生事件、改变人物已经做出的决定，或制造时间矛盾。
输入是上一版对齐结果，输出写到新文件。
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
SOURCE_PATH = BASE_DIR / "dpo_reversal_chosen_aligned.json"
OUTPUT_PATH = BASE_DIR / "dpo_reversal_chosen_aligned_v4.json"
PROGRESS_PATH = BASE_DIR / "dpo_reversal_chosen_aligned_v4.progress.json"
CACHE_DIR = BASE_DIR / "cache_align_boundary_v4"
MODEL = "gemini-3.7-flash"
TEMPERATURE = float(os.getenv("DPO_TEMPERATURE", "0.3"))
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = int(os.getenv("DPO_MAX_WAIT", "240"))
CACHE_VERSION = "align-boundary-v4"
FUNCTION_CHARS = set("的了是在和与及把被就也都而或这那其又将要让给对从向")
SECTION_RE = {
    "background": re.compile(r"【已有背景】(.*?)【前置事件】", re.S),
    "prior": re.compile(r"【前置事件】(.*?)【结束边界】", re.S),
    "ending": re.compile(r"【结束边界】(.*)\s*$", re.S),
}

REVISE_PROMPT = """你在修订一条短剧训练样本的 chosen。只根据下面文字，不要编造新人物或新反转。

【已有背景】
{background}

【前置事件】
{prior}

【现有 chosen】
{chosen}

【结束边界】
{ending}

修订要求：
- 保留现有 chosen 里的反转。不要删掉反转动作，也不要换成另一件事。
- 不要用原句像不像来决定改不改。检查结尾是否自然，后一句有没有提供前一句还没有的必要信息。
- 如果结尾两句是同一个瞬间，后一句只是把前一句的反应又说了一遍，必须合并成一句。这一句既留下具体反应，也落到结束边界的状态。
- 错误：两人猛然转头，撞上唐眠冰冷的目光。两人满脸震惊地愣在原地，唐眠面无表情地看着他们。
- 合并：两人猛然转头，撞上唐眠冰冷的目光，满脸震惊地愣在原地。
- 后一句只有在补充了新的必要事实时才保留，例如前一句只写被铐住，后一句才出现打电话、有人端咖啡推门。不要把“被铐住”再写一遍。
- 新增或合并出来的句子不能重演更早已经发生的事，不能改变人物已经做出的决定，不能把时间倒回去。
- 短信引号里只留真正发出的正文。发送前数的“一、二、三”写在引号外。
- 不要写“发生反转”。全文 80 到 400 字。

先判断现有结尾两句是不是同一瞬间，是就先合并，再输出 JSON，不要使用 Markdown：
{{
  "chosen": "修订后的一段概述",
  "same_moment": false,
  "ending_natural": true,
  "missing_info": false,
  "replay": false,
  "decision_changed": false,
  "time_conflict": false
}}
same_moment、replay、decision_changed、time_conflict、missing_info 必须都是 false，ending_natural 必须是 true。否则先改 chosen 再输出。
"""

_thread_local = threading.local()
_write_lock = threading.Lock()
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


def content_grams(text: str, size: int = 2) -> set[str]:
    chars = [char for char in text if "\u4e00" <= char <= "\u9fff" and char not in FUNCTION_CHARS]
    compact = "".join(chars)
    if len(compact) < size:
        return set()
    return {compact[index:index + size] for index in range(len(compact) - size + 1)}


def cover(source: str, target: str) -> float:
    grams = content_grams(source)
    if not grams:
        return 1.0
    return len(grams & content_grams(target)) / len(grams)


def split_prompt(prompt: str) -> tuple[str, str, str]:
    background_match = SECTION_RE["background"].search(prompt)
    prior_match = SECTION_RE["prior"].search(prompt)
    ending_match = SECTION_RE["ending"].search(prompt)
    if not prior_match or not ending_match:
        raise ValueError("提示缺少前置事件或结束边界")
    background = background_match.group(1).strip() if background_match else ""
    return background, prior_match.group(1).strip(), ending_match.group(1).strip()


def plain(text: str) -> str:
    return re.sub(r"[\s，。！？、；：…“”\"'‘’（）()]", "", text)


def has_span(needle: str, haystack: str, size: int) -> bool:
    left, right = plain(needle), plain(haystack)
    if len(left) < size:
        return False
    return any(left[index:index + size] in right for index in range(0, len(left) - size + 1))


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[。！？]", text) if part.strip()]


def count_inside_quote(text: str) -> bool:
    return re.search(r"[「“\"‘'][^」”\"’'\n]{1,40}一二三[」”\"’']", text) is not None


def same_closing_beat(previous: str, last: str, ending: str) -> bool:
    reaction = ("转头", "目光", "看着", "愣", "震惊", "撞上")
    previous_reacts = any(word in previous for word in reaction)
    last_reacts = any(word in last for word in reaction)
    last_is_boundary = cover(ending, last) >= 0.45 or has_span(ending, last, 8)
    shared_names = len(content_grams(previous, 3) & content_grams(last, 3)) >= 2
    return previous_reacts and last_reacts and last_is_boundary and shared_names


def parse_revision(raw: str, old_chosen: str, ending: str, earlier: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回空文本")
    text = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未找到 JSON 对象")
    data = json.loads(text[start:end + 1])
    chosen = data.get("chosen", "") if isinstance(data, dict) else ""
    if not isinstance(chosen, str) or not chosen.strip():
        raise ValueError("chosen 为空")
    chosen = chosen.strip()
    size = len(chosen)
    if not 80 <= size <= 400:
        raise ValueError(f"chosen 为{size}字，需要在80到400字")
    if "发生反转" in chosen:
        raise ValueError("不要用“发生反转”代替动作")
    if count_inside_quote(chosen):
        raise ValueError("数数一二三被写进了短信引号")
    parts = sentences(chosen)
    if len(parts) >= 2 and same_closing_beat(parts[-2], parts[-1], ending):
        raise ValueError("结尾两句是同一个瞬间，合并成一句，既保留反应，也落到边界状态")
    for index, part in enumerate(parts):
        if any(has_span(part, prev, 12) for prev in parts[:index]):
            raise ValueError("chosen 里有字面重复的句子")
    if data.get("same_moment") is not False or data.get("ending_natural") is not True or data.get("missing_info") is not False:
        raise ValueError("结尾不自然，或后一句没有必要信息，或仍是同一瞬间")
    reversal_body = "。".join(sentences(old_chosen)[:-1]) or old_chosen
    reversal_score = cover(reversal_body, chosen)
    if reversal_score < 0.35:
        raise ValueError(f"原有反转动作丢失过多，保留比例只有{reversal_score:.2f}")
    for flag in ("replay", "decision_changed", "time_conflict"):
        if data.get(flag) is not False:
            raise ValueError(f"{flag} 必须为 false，不能重演、改决定或制造时间矛盾")
    fresh = [part for part in parts if not has_span(part, old_chosen, 8)]
    for part in fresh:
        if has_span(part, earlier, 10):
            raise ValueError(f"新增句重演了已发生事件：{part[:40]}")
    return chosen


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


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

    def request(self, prompt: str, old_chosen: str, ending: str, earlier: str) -> str:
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
                return parse_revision(cached, old_chosen, ending, earlier)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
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
                revised = parse_revision(raw, old_chosen, ending, earlier)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                current = prompt + f"\n\n上次输出未通过校验：{exc}\n请只重新输出一个合法 JSON 对象。"
                continue
            except Exception as exc:
                last_error = exc
                continue
            with self._cache_lock:
                self.cache[key] = raw
            return revised
        raise ValueError(f"{MAX_ATTEMPTS}次输出均未通过校验：{last_error}")

    def close(self) -> None:
        self.cache.close()


def revise_one(runner: ModelRunner, index: int, sample: dict) -> dict:
    prompt = sample["conversations"][0]["value"]
    old_chosen = sample["chosen"]["value"].strip()
    background, prior, ending = split_prompt(prompt)
    revised = runner.request(
        REVISE_PROMPT.format(background=background or "（无）", prior=prior, chosen=old_chosen, ending=ending),
        old_chosen,
        ending,
        background + prior,
    )
    updated = json.loads(json.dumps(sample, ensure_ascii=False))
    updated["chosen"]["value"] = revised
    return {"index": index, "status": "ok", "sample": updated}


def main() -> None:
    parser = argparse.ArgumentParser(description="保留终点状态，去掉照抄的结束边界原句")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    install_wait_limit()

    samples = load_json(args.source, [])
    done = {item["index"] for item in load_json(PROGRESS_PATH, [])}
    output = load_json(args.output, [None] * len(samples))
    if len(output) != len(samples):
        output = [None] * len(samples)
    pending = [index for index in range(len(samples)) if index not in done]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"样本 {len(samples)}，待修订 {len(pending)}", flush=True)

    progress = load_json(PROGRESS_PATH, [])
    runner = ModelRunner(CACHE_DIR)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(revise_one, runner, index, samples[index]): index
            for index in pending
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                result = future.result()
                status = "ok"
                output[index] = result["sample"]
            except Exception as exc:
                status = "error"
                output[index] = samples[index]
                result = {"index": index, "status": "error", "reason": str(exc)}
            with _write_lock:
                progress.append({"index": index, "status": status, "reason": result.get("reason", "")})
                atomic_write(PROGRESS_PATH, progress)
                atomic_write(args.output, output)
            print(f"第{index}条 {status}", flush=True)
    runner.close()
    kept = sum(item is not None for item in output)
    print(f"已写入 {kept} 条，文件 {args.output}", flush=True)


if __name__ == "__main__":
    main()
