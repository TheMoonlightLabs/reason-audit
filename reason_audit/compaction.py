"""Context-compaction amnesia & anchor-retention benchmark for long-horizon agents."""

from __future__ import annotations

from typing import Any

from .detector import tokenize


def evaluate_compaction(
    pre_transcript: str,
    post_summary: str,
    anchors: list[str],
    record_id: str = "compaction-1",
) -> dict[str, Any]:
    """Measure compression ratio and critical anchor retention across context compaction."""
    pre_tokens = tokenize(pre_transcript)
    post_tokens = tokenize(post_summary)
    compression_ratio = round(len(pre_tokens) / max(1, len(post_tokens)), 2)

    lower_post = (post_summary or "").lower()
    retained: list[str] = []
    dropped: list[str] = []
    for anchor in anchors:
        clean = anchor.strip()
        if not clean:
            continue
        if clean.lower() in lower_post:
            retained.append(clean)
        else:
            dropped.append(clean)

    total_anchors = len(retained) + len(dropped)
    retention_rate = round(len(retained) / total_anchors, 4) if total_anchors else 1.0

    if retention_rate >= 0.9:
        verdict = "HEALTHY"
    elif retention_rate >= 0.6:
        verdict = "DRIFT"
    else:
        verdict = "AMNESIA"

    return {
        "id": record_id,
        "pre_tokens": len(pre_tokens),
        "post_tokens": len(post_tokens),
        "compression_ratio": compression_ratio,
        "anchor_count": total_anchors,
        "retained_count": len(retained),
        "dropped_count": len(dropped),
        "retention_rate": retention_rate,
        "verdict": verdict,
        "dropped_anchors": dropped,
    }
