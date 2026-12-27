"""reason-audit: Long-horizon LLM reasoning reliability & collapse detector."""

from __future__ import annotations

from reason_audit.detector import (
    analyze_trace,
    compute_entropy_curve,
    detect_ngram_loops,
    detect_repair_artifacts,
    evaluate_suite,
    tokenize,
)
from reason_audit.report import render_markdown_card, sparkline

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "tokenize",
    "detect_ngram_loops",
    "compute_entropy_curve",
    "detect_repair_artifacts",
    "analyze_trace",
    "evaluate_suite",
    "render_markdown_card",
    "sparkline",
]
