from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from diskcache import Cache
from json_repair import repair_json

logger = logging.getLogger(__name__)

_client: Any | None = None
_cache: Cache | None = None
CACHE_SCHEMA_VERSION = 2


def _get_client() -> Any:
    """Create the SDK client lazily so importing utils has no network side effects."""
    global _client
    if _client is None:
        from semantic_flow_sdk import OpenAIProxy

        _client = OpenAIProxy()
    return _client


def _get_cache() -> Cache:
    """Create a portable local cache lazily."""
    global _cache
    if _cache is None:
        default_dir = Path(__file__).resolve().parent / ".cache" / "llm"
        cache_dir = Path(os.environ.get("CACHE_DIR", str(default_dir))).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        _cache = Cache(str(cache_dir))
    return _cache


def _close_cache() -> None:
    if _cache is not None:
        _cache.close()


atexit.register(_close_cache)


# region cache
def _cache_key(
    prompt: str,
    model: str,
    temperature: float,
    think_tokens: int,
    include_reasoning: bool,
    base_url: str = "",
    response_schema: dict[str, Any] | None = None,
) -> str:
    data = {
        "schema": CACHE_SCHEMA_VERSION,
        "prompt": prompt,
        "model": model,
        "temperature": temperature,
        "think_tokens": think_tokens,
        "include_reasoning": include_reasoning,
    }
    if base_url:
        data["base_url"] = base_url
    if response_schema is not None:
        data["response_schema"] = response_schema
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
# endregion 


def _request_chat_completion(
    base_url: str, prompt: str, model: str, temperature: float,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "model_response", "strict": True, "schema": response_schema},
        }
    request = Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        message = json.load(response)["choices"][0]["message"]
    if not isinstance(message, dict):
        raise RuntimeError("本地聊天端点返回的 message 无效")
    return message


def code_lab(
    prompt: str,
    model: str = "deepseek-r1",
    use_cache: bool = True,
    temperature: float = 0.2,
    *,
    think_tokens: int = 128,
    include_reasoning: bool = False,
    max_retries: int = 3,
    response_schema: dict[str, Any] | None = None,
    client: Any | None = None,
    cache: Cache | None = None,
) -> tuple[str | None, str]:
    """Call the SDK proxy or a configured chat endpoint with caching and retries.

    Reasoning is disabled by default and therefore is neither requested nor cached.
    The cache key includes every parameter that can change the response.
    """
    logger.info(
        "LLM request model=%s prompt_chars=%s prompt=%s",
        model,
        len(prompt),
        prompt[:500],
    )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt 必须是非空字符串")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model 必须是非空字符串")
    if not 0 <= float(temperature) <= 2:
        raise ValueError("temperature 必须在 0~2 之间")
    if think_tokens < 0:
        raise ValueError("think_tokens 不能为负数")
    if max_retries < 1:
        raise ValueError("max_retries 必须大于 0")

    base_url = os.environ.get("DRAMA_LLM_BASE_URL", "").strip().rstrip("/") if client is None else ""
    local_schema = response_schema if base_url else None
    cache_key = _cache_key(
        prompt, model, float(temperature), think_tokens, include_reasoning, base_url, local_schema
    )
    cache_backend = (
        (cache if cache is not None else _get_cache())
        if use_cache
        else None
    )
    if cache_backend is not None:
        cached = cache_backend.get(cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("text"), str):
            logger.info("LLM cache hit model=%s prompt=%s", model, cache_key[:12])
            reasoning = cached.get("reasoning") if include_reasoning else None
            return reasoning, cached["text"]


    sdk_client = None if base_url else client or _get_client()
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            if base_url:
                message = _request_chat_completion(base_url, prompt, model, float(temperature), local_schema)
                text = message.get("content")
                reasoning = message.get("reasoning_content") if include_reasoning else None
            else:
                answer = sdk_client.completions.create(
                    model=model,
                    prompt=prompt,
                    temperature=float(temperature),
                    extra_query={
                        "proxy_r_db": True,
                        "return_reason": include_reasoning,
                    },
                    extra_body={"extra_body": {"think_tokens": think_tokens}},
                )
                choices = getattr(answer, "choices", None)
                if not choices:
                    raise RuntimeError("模型响应不含 choices")
                choice = choices[0]
                text = getattr(choice, "text", None)
                reasoning = getattr(choice, "reasoning_content", None) if include_reasoning else None
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("模型响应 text 为空")
            if cache_backend is not None:
                cache_backend.set(
                    cache_key,
                    {"text": text, "reasoning": reasoning},
                )
            return reasoning, text
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(min(2**attempt, 4))

    raise RuntimeError(f"模型 {model} 调用连续失败 {max_retries} 次") from last_error


def _candidate_json_texts(text: str) -> list[str]:
    stripped = text.strip()
    candidates = [stripped]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(
            r"```(?:json)?\s*(.*?)```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char not in "[{":
            continue
        try:
            _, end = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        candidates.append(stripped[index : index + end])
    return candidates


def extract_json_from_advice_file(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response.

    Strict JSON is preferred. ``json_repair`` is only a parsing fallback here; its
    output is data and is never executed as a tool call.
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    for candidate in _candidate_json_texts(text):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            try:
                repaired = repair_json(candidate)
                value = json.loads(repaired)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        if isinstance(value, dict):
            return value
    return {}
