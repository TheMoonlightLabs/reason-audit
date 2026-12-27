"""Markdown Reasoning Reliability Card & SARIF 2.1.0 renderer."""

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


def render_sarif(summary: dict[str, Any], artifact_uri: str = "traces.jsonl") -> dict[str, Any]:
    """Render a SARIF 2.1.0 report for GitHub Code Scanning CI integration."""
    rules = [
        {
            "id": "RA001",
            "name": "ReasoningLoopCollapse",
            "shortDescription": {"text": "Cyclic n-gram reasoning loop collapse detected."},
            "defaultConfiguration": {"level": "error"},
        },
        {
            "id": "RA002",
            "name": "MaskedLoopRepair",
            "shortDescription": {"text": "Hidden loop-repair or rewind artifact detected."},
            "defaultConfiguration": {"level": "warning"},
        },
        {
            "id": "RA003",
            "name": "EntropyCollapse",
            "shortDescription": {"text": "Rolling Shannon entropy collapse detected in trace."},
            "defaultConfiguration": {"level": "warning"},
        },
    ]
    sarif_results: list[dict[str, Any]] = []
    for idx, r in enumerate(summary.get("results", []), start=1):
        verdict = r.get("verdict")
        if verdict == "HEALTHY":
            continue
        if verdict == "COLLAPSED":
            rule_id, level = "RA001", "error"
            msg = (
                f"Trace `{r['id']}` ({r['model']}) collapsed into a period-{r['loop']['period']} "
                f"loop ({r['loop']['repeat_count']}x, onset token {r['loop']['onset_token']}, "
                f"severity {r['severity_score']}/100)."
            )
        elif verdict == "MASKED_REPAIR":
            rule_id, level = "RA002", "warning"
            msg = (
                f"Trace `{r['id']}` ({r['model']}) exhibits masked loop-repair artifacts "
                f"(phrases={r['repair']['phrase_hits']}, rewind_tags={r['repair']['rewind_tags']})."
            )
        else:
            rule_id, level = "RA003", "warning"
            msg = (
                f"Trace `{r['id']}` ({r['model']}) degraded with entropy drop "
                f"{r['entropy']['entropy_drop_ratio'] * 100:.1f}% (severity {r['severity_score']}/100)."
            )
        sarif_results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                            "region": {"startLine": idx},
                        }
                    }
                ],
            }
        )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "reason-audit",
                        "version": "0.6.0",
                        "informationUri": "https://github.com/TheMoonlightLabs/reason-audit",
                        "rules": rules,
                    }
                },
                "results": sarif_results,
            }
        ],
    }
