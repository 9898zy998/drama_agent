#!/usr/bin/env python3
"""从训练集正文剧本抽取带反转的集，写成只有 chosen 的 DPO 样本。

每条样本的用户消息沿用现有训练集的任务说明，并带上三段：
已有背景是前 10 集到前 2 集的人物行动（约 600 字），再加前一集约 100 字；
前置事件只写反转发生前的局面，不写出反转；
结束边界只写反转结束后的状态，能接上后文，也不写出反转。
chosen 是夹在这两端之间的剧情概述。没有反转的集跳过。情绪预期落空也算反转。
不写 rejected。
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

SOURCE_DIR = Path("/data/flux/zhangruizhi/Agent数据集/训练集正文")
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "dpo_reversal_chosen.json"
PROGRESS_PATH = BASE_DIR / "dpo_reversal_chosen.progress.json"
SKIP_PATH = BASE_DIR / "dpo_reversal_chosen.skip.json"
CACHE_DIR = BASE_DIR / "cache_reversal_chosen"
MODEL = "gemini-3.7-flash"
TEMPERATURE = float(os.getenv("DPO_TEMPERATURE", "0.4"))
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = int(os.getenv("DPO_MAX_WAIT", "240"))
CACHE_VERSION = "reversal-chosen-v6"
EPISODE_RE = re.compile(r"^第\s*(\d+)\s*集\s*$", re.M)
EARLIER_LIMIT = 1800
PREVIOUS_LIMIT = 3500
CURRENT_LIMIT = 6000

TASK_INSTRUCTION = (
    "请根据已有背景、前置事件和结束边界，补写中间的短剧剧情概述。"
    "已有背景与前置事件是已经发生的事，结束边界是本段之后的主线状态。"
    "保留人物的具体动作、回应及其先后因果，完整写出从前置状态到结束状态的过程；"
    "允许包含多个转折，不限定反转数量。不要写逐句剧本，也不要用“发生反转”等评价代替动作。\n"
    "只输出一段短剧剧情概述，不超过400字，不写逐句对白、环境铺陈和重复心理描写。\n"
    "至少包含一次反转：先建立观众预期，再通过后续行动或信息改变观众预期。\n"
    "到达结束边界后立即收束，不续写后续场景。"
)

JUDGE_PROMPT = """你在为短剧 DPO 整理一条训练样本。只根据给定剧本，不要编造剧本里没有的人物、动作和结果。

剧名：{title}
当前集：第{episode}集

【更早剧本：第{earlier_start}集到第{earlier_end}集，若为空表示没有】
{earlier}

【前一集剧本，若为空表示没有】
{previous}

【当前集剧本】
{current}

先判断当前集有没有反转。强反转和弱反转都算。弱反转包括：人物以为别人要伤害、背叛、拒绝或成全，结果对方没有那样做；观众或角色的情绪预期被后续行动改写。平铺的赶路、商量、重复争吵、没有预期落差的集，判为没有反转。

如果没有反转，只输出：
{{"status":"skip","reason":"一句话说明为什么没有预期落差"}}

如果有反转，输出一个 JSON 对象，不要使用 Markdown：
{{
  "status": "ok",
  "reason": "",
  "reversal_fact": "用不超过30字写出被改变的那个预期，例如人物以为对方要杀她，其实对方是来救她",
  "background": "已有背景正文",
  "prior": "前置事件正文",
  "ending": "结束边界正文",
  "chosen": "中间剧情概述"
}}

因果要求：不看剧本的人，只读 background、prior 和 chosen，也要能回答三件事：消息、字条或口头原话是什么；人物为什么慌、拒绝、改口或发出下一条；chosen 里的每一步是在回应 prior 里的哪一件事。答不上来就重写。为了压字数，可以删环境，不能删原因和原文。

- 写到编辑、发送或收到短信、字条时，同一句里用引号写出原文，例如：她编辑短信“我想见你”，一边数“一、二、三”，追求者进门，她怕收件人和这句话被看见，藏手机时误触发送。只写“编辑短信”“发了消息”“按下发送键”而不写引号里的原文，视为不合格。
- 引号里只放真正发出或写下的内容。逐字低语的输入、发送前单独念出的“一”“二”“三”、输入法选字，都不是正文。不要连成“我想见你一二三”。数数可以写在引号外面。
- 慌张、藏东西、误触发送、拒绝、改口，必须写出在躲什么或在回应哪一句。例如追求者进门时她慌，是因为短信收件人和“我想见你”不能被他看见。
- 两次行动不要并成一次，也不要用“重新发了一条”跳过差别。先写第一条的原文和后果，再写因为哪句话才有第二条，并写出第二条原文。
- 背景里出现过的短信、约定和误会，prior 或 chosen 必须接上它的后果。接不上就不要把它写进会交给模型续写的位置。
- chosen 只回应 prior 里已经发生的那件事，不能改去回应另一条没写清的消息。

字段要求：
- 已有背景和前置事件前后衔接，不能复述同一件事。前置事件只从已有背景结束之后接着写。
- 当前是第{episode}集。更早剧本若为“（无）”，background 必须是空字符串。不要写“尚无前文可供概述”，不要写任何概述。prior 写第一集里、反转发生之前已经发生的事，80到250字，关键原话和原因都要留。第1集就写本集开头到反转前；第2集就概括第一集，不要把第一集再写进 background。
- 更早剧本若存在：background 只写第{earlier_start}集到第{earlier_end}集各人物做了什么，500到700字，末尾再用不超过100字写前一集里尚未进入前置事件的部分。不要写当前集，也不要写前置事件里的场面。prior 写反转发生前的这一步，60到180字，必须带上触发下一步的原话或原因。
- ending：反转已经结束后，人物或主线处在什么状态，20到60字。要能接上后文，但不得写出反转动作、真相或 reversal_fact。
- chosen：从前置局面写到结束状态。每一步都写明是因为前一句或前一个动作才发生，80到400字。不写逐句对白，不铺陈环境，不重复心理，不用“发生反转”这类评价。
- reversal_fact 不得出现在 background、prior、ending 里。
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


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n……（后文已截断）"


def parse_script(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    matches = list(EPISODE_RE.finditer(text))
    episodes = []
    for index, match in enumerate(matches):
        number = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            episodes.append((number, body))
    episodes.sort(key=lambda item: item[0])
    return episodes


def build_context(episodes: list[tuple[int, str]], position: int) -> dict[str, str]:
    number, current = episodes[position]
    by_number = {item_number: body for item_number, body in episodes}
    earlier_numbers = [item for item in range(max(1, number - 10), number - 1)]
    earlier_parts = []
    for item in earlier_numbers:
        body = by_number.get(item)
        if body:
            earlier_parts.append(f"第{item}集\n{clip(body, EARLIER_LIMIT)}")
    previous = by_number.get(number - 1, "")
    return {
        "episode": str(number),
        "earlier_start": str(earlier_numbers[0]) if earlier_numbers else "0",
        "earlier_end": str(earlier_numbers[-1]) if earlier_numbers else "0",
        "earlier": "\n\n".join(earlier_parts) if earlier_parts else "（无）",
        "previous": clip(previous, PREVIOUS_LIMIT) if previous else "（无）",
        "current": clip(current, CURRENT_LIMIT),
    }


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fact_leaks(fact: str, text: str) -> bool:
    compact = re.sub(r"\s+", "", fact)
    target = re.sub(r"\s+", "", text)
    if len(compact) < 8:
        return compact in target
    for index in range(0, len(compact) - 7):
        if compact[index:index + 8] in target:
            return True
    return False


def shares_span(left: str, right: str, size: int = 12) -> bool:
    left = re.sub(r"\s+", "", left)
    right = re.sub(r"\s+", "", right)
    if len(left) < size or len(right) < size:
        return False
    return any(left[index:index + size] in right for index in range(0, len(left) - size + 1))


def count_inside_quote(text: str) -> bool:
    return re.search(r"[「“\"‘'][^」”\"’'\n]{1,40}一二三[」”\"’']", text) is not None


def message_missing_content(text: str) -> bool:
    for part in re.split(r"[。！？]", text):
        if not re.search(r"编辑短信|写短信|发短信|补发短信|发送键", part):
            continue
        quotes = re.findall(r"[「“\"‘']([^」”\"’'\n]{1,40})[」”\"’']", part)
        if any(len(item) >= 4 for item in quotes):
            continue
        return True
    return False


def parse_output(raw: str, episode: int) -> dict:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回空文本")
    text = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未找到 JSON 对象")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict) or data.get("status") not in {"ok", "skip"}:
        raise ValueError("status 必须是 ok 或 skip")
    if data["status"] == "skip":
        reason = data.get("reason", "")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("skip 缺少 reason")
        return {"status": "skip", "reason": reason.strip()}

    fields = {}
    for key in ("reversal_fact", "background", "prior", "ending", "chosen"):
        value = data.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"{key} 不是字符串")
        if key != "background" and not value.strip():
            raise ValueError(f"{key} 为空")
        fields[key] = value.strip()
    if "尚无前文" in fields["background"]:
        raise ValueError("前面没有剧情时不要写概述")
    if episode <= 2:
        if fields["background"]:
            raise ValueError("第1集和第2集没有更早背景，background 必须是空字符串")
        prior_low, prior_high = 40, 280
    else:
        if not 400 <= len(fields["background"]) <= 900:
            raise ValueError(f"background 为{len(fields['background'])}字，需要在400到900字")
        if shares_span(fields["prior"], fields["background"]):
            raise ValueError("已有背景和前置事件重复")
        prior_low, prior_high = 60, 180
    lengths = {
        "prior": (prior_low, prior_high),
        "ending": (12, 80),
        "chosen": (80, 400),
        "reversal_fact": (8, 40),
    }
    for key, (low, high) in lengths.items():
        size = len(fields[key])
        if not low <= size <= high:
            raise ValueError(f"{key} 为{size}字，需要在{low}到{high}字")
    if fact_leaks(fields["reversal_fact"], fields["prior"]) or fact_leaks(fields["reversal_fact"], fields["ending"]):
        raise ValueError("前置事件或结束边界写出了反转事实")
    if fields["background"] and fact_leaks(fields["reversal_fact"], fields["background"]):
        raise ValueError("已有背景写出了反转事实")
    for key in ("background", "prior", "chosen"):
        if message_missing_content(fields[key]):
            raise ValueError(f"{key} 写到短信或字条时，同一句必须用引号写出原文")
        if count_inside_quote(fields[key]):
            raise ValueError(f"{key} 把打字时的数数一二三写进了短信引号，引号里只留正文")
    return {"status": "ok", **fields}


def render_sample(fields: dict) -> dict:
    prompt = (
        f"{TASK_INSTRUCTION}\n"
        f"【已有背景】{fields['background']}\n"
        f"【前置事件】{fields['prior']}\n"
        f"【结束边界】{fields['ending']}"
    )
    return {
        "conversations": [{"from": "human", "value": prompt}],
        "chosen": {"from": "gpt", "value": fields["chosen"]},
    }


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

    def request(self, prompt: str, episode: int) -> dict:
        key = hashlib.sha256(
            json.dumps(
                {"version": CACHE_VERSION, "model": MODEL, "temperature": TEMPERATURE, "episode": episode, "prompt": prompt},
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()
        with self._cache_lock:
            cached = self.cache.get(key) if key in self.cache else None
        if isinstance(cached, str):
            try:
                return parse_output(cached, episode)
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
                parsed = parse_output(raw, episode)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                current = prompt + f"\n\n上次输出未通过校验：{exc}\n请只重新输出一个合法 JSON 对象。"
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


def collect_jobs(only: str | None) -> list[dict]:
    jobs = []
    for path in sorted(SOURCE_DIR.glob("*.md")):
        if only and only not in path.name:
            continue
        episodes = parse_script(path)
        for position, (number, _body) in enumerate(episodes):
            jobs.append({
                "drama": path.stem,
                "path": str(path),
                "episode": number,
                "position": position,
            })
    return jobs


def run_job(runner: ModelRunner, job: dict) -> dict:
    episodes = parse_script(Path(job["path"]))
    context = build_context(episodes, job["position"])
    prompt = JUDGE_PROMPT.format(title=job["drama"], **context)
    result = runner.request(prompt, int(context["episode"]))
    result.update({"drama": job["drama"], "episode": job["episode"]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="从训练集正文生成只有 chosen 的反转 DPO 样本")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default=None, help="只处理文件名包含该文字的剧本")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    install_wait_limit()

    jobs = collect_jobs(args.only)
    done = load_json(PROGRESS_PATH, [])
    finished = {(item["drama"], item["episode"]) for item in done}
    pending = [job for job in jobs if (job["drama"], job["episode"]) not in finished]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"剧本集数 {len(jobs)}，待处理 {len(pending)}", flush=True)

    samples = load_json(args.output, [])
    skips = load_json(SKIP_PATH, [])
    runner = ModelRunner(CACHE_DIR)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_job, runner, job): job for job in pending}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "error", "reason": str(exc), "drama": job["drama"], "episode": job["episode"]}
            with _write_lock:
                done.append({"drama": job["drama"], "episode": job["episode"], "status": result["status"]})
                if result["status"] == "ok":
                    samples.append(render_sample(result))
                else:
                    skips.append(result)
                atomic_write(PROGRESS_PATH, done)
                atomic_write(args.output, samples)
                atomic_write(SKIP_PATH, skips)
            print(f"{job['drama']} 第{job['episode']}集 {result['status']}", flush=True)
    runner.close()
    print(f"保留 {len(samples)} 条，写入 {args.output}", flush=True)


if __name__ == "__main__":
    main()
