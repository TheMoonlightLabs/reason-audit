"""Zero-dependency CLI for reason-audit."""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Any

from .compaction import evaluate_compaction
from .detector import evaluate_suite
from .report import render_markdown_card, render_sarif
from .roofline import GPU_PRESETS, ModelSpec, estimate_roofline
from .runner import run_benchmark


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def cmd_analyze(args: argparse.Namespace) -> int:
    records = load_jsonl(Path(args.input))
    summary = evaluate_suite(records)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown_card(summary), encoding="utf-8")
    if args.sarif:
        sarif = render_sarif(summary, artifact_uri=str(args.input))
        Path(args.sarif).write_text(json.dumps(sarif, indent=2) + "\n", encoding="utf-8")
    if not args.json and not args.md and not args.sarif:
        print(render_markdown_card(summary))
    if args.fail_on_collapse and (
        summary["loop_collapse_rate"] > 0.0 or summary["masked_repair_rate"] > 0.0
    ):
        return 2
    return 0


def cmd_demo(_args: argparse.Namespace) -> int:
    fixture = Path(__file__).resolve().parent.parent / "fixtures" / "sample_traces.jsonl"
    records = load_jsonl(fixture)
    summary = evaluate_suite(records)
    print(render_markdown_card(summary))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    prompts = load_jsonl(Path(args.prompts))
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    summary = run_benchmark(
        base_url=args.base_url,
        model=args.model,
        prompts=prompts,
        api_key=api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_s=args.timeout,
        out_jsonl=Path(args.traces_out) if args.traces_out else None,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown_card(summary), encoding="utf-8")
    if not args.json and not args.md:
        print(render_markdown_card(summary))
    return 0


def cmd_roofline(args: argparse.Namespace) -> int:
    spec = ModelSpec(
        name=args.name,
        params_b=args.params_b,
        active_params_b=args.active_params_b or args.params_b,
        num_layers=args.layers,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        weight_bits=args.weight_bits,
        kv_bits=args.kv_bits,
        loop_passes=args.loop_passes,
        rtr_ro_reuse=args.rtr_ro,
    )
    res = estimate_roofline(
        spec,
        gpu_name=args.gpu,
        context_tokens=args.context,
        concurrency=args.concurrency,
        target_tpot_ms=args.target_tpot_ms,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_compaction(args: argparse.Namespace) -> int:
    pre = Path(args.pre).read_text(encoding="utf-8") if Path(args.pre).exists() else args.pre
    post = Path(args.post).read_text(encoding="utf-8") if Path(args.post).exists() else args.post
    anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]
    res = evaluate_compaction(pre, post, anchors, record_id=args.id)
    print(json.dumps(res, indent=2))
    if args.fail_on_amnesia and res["verdict"] == "AMNESIA":
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reason-audit",
        description="Reproducible Long-Horizon Reasoning Collapse & Loop-Detector Benchmark Suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze a JSONL file of reasoning traces")
    p_analyze.add_argument("input", help="Path to JSONL trace file")
    p_analyze.add_argument("--json", help="Optional output path for JSON summary")
    p_analyze.add_argument("--md", help="Optional output path for Markdown Reliability Card")
    p_analyze.add_argument("--sarif", help="Optional output path for SARIF 2.1.0 report")
    p_analyze.add_argument(
        "--fail-on-collapse",
        action="store_true",
        help="Exit with code 2 if any trace exhibits loop collapse or masked loop-repair",
    )
    p_analyze.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="Run on bundled sample traces (BF16 vs 1.58-bit ternary vs masked repair)")
    p_demo.set_defaults(func=cmd_demo)

    p_bench = sub.add_parser("bench", help="Benchmark any OpenAI-compatible server (vLLM, SGLang, Ollama, llama.cpp)")
    p_bench.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1)")
    p_bench.add_argument("--model", required=True, help="Model identifier")
    p_bench.add_argument("--prompts", required=True, help="Path to JSONL file with {id, prompt} entries")
    p_bench.add_argument("--api-key", default=None, help="Optional API key (defaults to OPENAI_API_KEY)")
    p_bench.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens")
    p_bench.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p_bench.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    p_bench.add_argument("--traces-out", default=None, help="Optional path to save raw JSONL traces")
    p_bench.add_argument("--json", default=None, help="Optional output path for JSON summary")
    p_bench.add_argument("--md", default=None, help="Optional output path for Markdown Reliability Card")
    p_bench.set_defaults(func=cmd_bench)

    p_roof = sub.add_parser("roofline", help="Estimate LLM inference compute vs KV-cache concurrency roofline")
    p_roof.add_argument("--gpu", default="h100-sxm", choices=sorted(GPU_PRESETS), help="GPU preset")
    p_roof.add_argument("--name", default="custom-llm", help="Model name")
    p_roof.add_argument("--params-b", type=float, default=30.0, help="Total parameters (billions)")
    p_roof.add_argument("--active-params-b", type=float, default=None, help="Active parameters (billions, for MoE)")
    p_roof.add_argument("--layers", type=int, default=48, help="Number of transformer layers")
    p_roof.add_argument("--kv-heads", type=int, default=4, help="Number of KV heads (GQA)")
    p_roof.add_argument("--head-dim", type=int, default=128, help="Attention head dimension")
    p_roof.add_argument("--weight-bits", type=float, default=8.0, help="Weight quantization bits")
    p_roof.add_argument("--kv-bits", type=float, default=8.0, help="KV cache quantization bits")
    p_roof.add_argument("--loop-passes", type=int, default=1, help="Looped transformer passes R")
    p_roof.add_argument("--rtr-ro", action="store_true", help="Enable arXiv:2612.41143v1 RTR-RO terminal KV reuse")
    p_roof.add_argument("--context", type=int, default=32768, help="Context length in tokens")
    p_roof.add_argument("--concurrency", type=int, default=16, help="Concurrent active requests")
    p_roof.add_argument("--target-tpot-ms", type=float, default=50.0, help="Target TPOT latency SLA (ms)")
    p_roof.set_defaults(func=cmd_roofline)

    p_comp = sub.add_parser("compaction", help="Audit context-compaction summary against critical anchors")
    p_comp.add_argument("--pre", required=True, help="Pre-compaction transcript text or file path")
    p_comp.add_argument("--post", required=True, help="Post-compaction summary text or file path")
    p_comp.add_argument("--anchors", required=True, help="Comma-separated critical anchors that must survive")
    p_comp.add_argument("--id", default="compaction-1", help="Optional record identifier")
    p_comp.add_argument("--fail-on-amnesia", action="store_true", help="Exit with code 2 if verdict is AMNESIA")
    p_comp.set_defaults(func=cmd_compaction)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
