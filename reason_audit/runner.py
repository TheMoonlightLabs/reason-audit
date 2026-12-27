"""Zero-dependency OpenAI-compatible /v1/chat/completions benchmark runner."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .detector import evaluate_suite


def query_openai_compatible(
    base_url: str,
    model: str,
    prompt: str,
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Send a single chat completion request to any OpenAI-compatible server."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_s = time.perf_counter() - t0
    data = json.loads(raw)

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    # Support both standard content and reasoning_content (DeepSeek/vLLM/SGLang)
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    full_trace = f"{reasoning}\n{content}".strip() if reasoning else content

    usage = data.get("usage") or {}
    completion_tokens = usage.get("completion_tokens") or len(full_trace.split())
    tps = round(completion_tokens / elapsed_s, 2) if elapsed_s > 0 else 0.0

    return {
        "trace": full_trace,
        "latency_s": round(elapsed_s, 4),
        "completion_tokens": completion_tokens,
        "tokens_per_sec": tps,
        "finish_reason": choice.get("finish_reason"),
    }


def run_benchmark(
    base_url: str,
    model: str,
    prompts: list[dict[str, Any]],
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout_s: float = 60.0,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run a prompt suite against an OpenAI-compatible server and return Reasoning Reliability summary."""
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    tps_values: list[float] = []

    for idx, item in enumerate(prompts):
        rec_id = str(item.get("id") or f"prompt-{idx + 1}")
        prompt = str(item.get("prompt") or "")
        resp = query_openai_compatible(
            base_url=base_url,
            model=model,
            prompt=prompt,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
        )
        latencies.append(resp["latency_s"])
        tps_values.append(resp["tokens_per_sec"])
        rec = {
            "id": rec_id,
            "model": model,
            "max_tokens": max_tokens,
            "trace": resp["trace"],
            "latency_s": resp["latency_s"],
            "tokens_per_sec": resp["tokens_per_sec"],
            "finish_reason": resp["finish_reason"],
        }
        records.append(rec)

    if out_jsonl is not None:
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")

    summary = evaluate_suite(records)
    summary["endpoint"] = base_url
    summary["model"] = model
    summary["mean_latency_s"] = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    summary["mean_tokens_per_sec"] = round(sum(tps_values) / len(tps_values), 2) if tps_values else 0.0
    return summary
