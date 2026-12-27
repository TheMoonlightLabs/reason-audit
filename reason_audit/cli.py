"""Zero-dependency CLI for reason-audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .detector import evaluate_suite
from .report import render_markdown_card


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
    if not args.json and not args.md:
        print(render_markdown_card(summary))
    return 0


def cmd_demo(_args: argparse.Namespace) -> int:
    fixture = Path(__file__).resolve().parent.parent / "fixtures" / "sample_traces.jsonl"
    records = load_jsonl(fixture)
    summary = evaluate_suite(records)
    print(render_markdown_card(summary))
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
    p_analyze.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="Run on bundled sample traces (BF16 vs 1.58-bit ternary vs masked repair)")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
