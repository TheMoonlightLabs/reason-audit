"""Markdown Reasoning Reliability Card renderer."""

from __future__ import annotations

from typing import Any

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float]) -> str:
    if not values:
        return "-"
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return SPARK_CHARS[3] * len(values)
    out = []
    for v in values:
        idx = int((v - lo) / (hi - lo) * (len(SPARK_CHARS) - 1))
        out.append(SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, idx))])
    return "".join(out)


def render_markdown_card(summary: dict[str, Any]) -> str:
    acc_str = f"{summary['accuracy'] * 100:.1f}%" if summary["accuracy"] is not None else "N/A"
    fp_str = (
        f"{summary['false_proceed_rate'] * 100:.1f}%"
        if summary["false_proceed_rate"] is not None
        else "N/A"
    )
    lines = [
        "# Reasoning Reliability Card (`reason-audit`)",
        "",
        f"- **Traces evaluated:** {summary['suite_size']}",
        f"- **Loop collapse rate:** {summary['loop_collapse_rate'] * 100:.1f}%",
        f"- **Masked loop-repair rate:** {summary['masked_repair_rate'] * 100:.1f}%",
        f"- **Mean loop onset token:** {summary['mean_onset_token'] if summary['mean_onset_token'] is not None else 'N/A'}",
        f"- **Accuracy:** {acc_str}",
        f"- **False-proceed rate:** {fp_str}",
        f"- **Reliability score:** **{summary['reliability_score']:.4f}** / 1.0000",
        "",
        "| Trace ID | Model | Tokens | Verdict | Severity | Loop Onset | Entropy Curve |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for r in summary["results"]:
        pts = [p["entropy"] for p in r["entropy"]["points"]]
        onset = r["loop"]["onset_token"] if r["loop"]["onset_token"] is not None else "-"
        lines.append(
            f"| `{r['id']}` | `{r['model']}` | {r['token_count']} | **{r['verdict']}** "
            f"| {r['severity_score']}/100 | {onset} | `{sparkline(pts)}` |"
        )
    lines.append("")
    return "\n".join(lines)
