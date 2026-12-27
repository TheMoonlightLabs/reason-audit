"""Core long-horizon reasoning collapse, entropy decay, and repair-artifact detectors."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9_]+|[^\s\w]")

REPAIR_PHRASES = (
    "wait, let me reconsider",
    "let me restart from scratch",
    "hold on, i seem to be repeating",
    "actually, let me step back",
    "wait, let's re-evaluate",
    "let me try a different approach",
    "i'm going in circles",
    "let me check that again",
    "breaking out of the loop",
    "proceeding without further verification",
)

REWIND_TAG_RE = re.compile(r"\[rewind\]|\[loop[-_ ]?repair\]|\[reset\]", re.IGNORECASE)
POWER_OF_TWO_CAPS = {1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072}


def tokenize(text: str) -> list[str]:
    """Deterministic lightweight tokenizer for reasoning traces."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def shannon_entropy(tokens: list[str]) -> float:
    """Shannon entropy in bits over token frequencies."""
    n = len(tokens)
    if n == 0:
        return 0.0
    counts = Counter(tokens)
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return round(h, 4)


def detect_ngram_loops(
    tokens: list[str],
    n: int = 8,
    min_repeats: int = 3,
    max_period: int = 8192,
) -> dict[str, Any]:
    """Detect earliest cyclic n-gram repetition loop in a token sequence."""
    total = len(tokens)
    if total < n * min_repeats:
        return {
            "loop_detected": False,
            "onset_token": None,
            "period": None,
            "repeat_count": 0,
            "loop_fraction": 0.0,
            "sample_cycle": "",
        }

    seen: dict[tuple[str, ...], list[int]] = {}
    for i in range(total - n + 1):
        gram = tuple(tokens[i : i + n])
        positions = seen.get(gram)
        if positions is None:
            seen[gram] = [i]
            continue
        prev = positions[-1]
        period = i - prev
        positions.append(i)

        if 4 <= period <= max_period:
            repeats = 1
            cursor = prev
            while cursor + period + n <= total:
                if tokens[cursor : cursor + n] == tokens[cursor + period : cursor + period + n]:
                    repeats += 1
                    cursor += period
                else:
                    break
            if repeats >= min_repeats:
                covered = min(total - prev, repeats * period)
                sample = " ".join(tokens[prev : min(prev + period, prev + 32)])
                return {
                    "loop_detected": True,
                    "onset_token": prev,
                    "period": period,
                    "repeat_count": repeats,
                    "loop_fraction": round(covered / total, 4),
                    "sample_cycle": sample,
                }

    return {
        "loop_detected": False,
        "onset_token": None,
        "period": None,
        "repeat_count": 0,
        "loop_fraction": 0.0,
        "sample_cycle": "",
    }


def compute_entropy_curve(
    tokens: list[str],
    window: int = 64,
    step: int = 32,
) -> dict[str, Any]:
    """Compute rolling Shannon entropy curve and detect entropy collapse."""
    if len(tokens) < window:
        h = shannon_entropy(tokens)
        return {
            "points": [{"offset": 0, "entropy": h}] if tokens else [],
            "initial_entropy": h,
            "min_entropy": h,
            "entropy_drop_ratio": 0.0,
            "entropy_collapse_detected": False,
            "collapse_onset_token": None,
        }

    points = [
        {"offset": i, "entropy": shannon_entropy(tokens[i : i + window])}
        for i in range(0, len(tokens) - window + 1, step)
    ]
    initial = points[0]["entropy"]
    min_e = initial
    collapse_onset = None
    for pt in points:
        if pt["entropy"] < min_e:
            min_e = pt["entropy"]
        if collapse_onset is None and initial > 1.5 and pt["entropy"] < initial * 0.55:
            collapse_onset = pt["offset"]

    drop_ratio = round((initial - min_e) / initial, 4) if initial > 0 else 0.0
    return {
        "points": points,
        "initial_entropy": initial,
        "min_entropy": min_e,
        "entropy_drop_ratio": drop_ratio,
        "entropy_collapse_detected": collapse_onset is not None,
        "collapse_onset_token": collapse_onset,
    }


def detect_repair_artifacts(
    text: str,
    tokens: list[str],
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Detect hidden loop-repair, token-banning rewind, or hard-cap truncation artifacts."""
    lower = (text or "").lower()
    phrase_hits = 0
    matched: list[dict[str, Any]] = []
    for phrase in REPAIR_PHRASES:
        count = lower.count(phrase)
        if count > 0:
            phrase_hits += count
            matched.append({"phrase": phrase, "count": count})

    rewind_tags = len(REWIND_TAG_RE.findall(text or ""))
    hard_truncated = (
        (max_tokens is not None and len(tokens) >= int(max_tokens * 0.98))
        or len(tokens) in POWER_OF_TWO_CAPS
    )
    return {
        "repair_suspected": phrase_hits >= 3 or rewind_tags >= 1,
        "phrase_hits": phrase_hits,
        "rewind_tags": rewind_tags,
        "hard_truncated": hard_truncated,
        "matched_phrases": matched,
    }


def analyze_trace(record: dict[str, Any] | str) -> dict[str, Any]:
    """Analyze a single reasoning trace record and produce a structured verdict."""
    if isinstance(record, str):
        text = record
        rec_id = "trace-1"
        model = "unknown"
        max_tokens = None
        correct = None
        false_proceed = None
    else:
        text = str(record.get("trace") or record.get("reasoning") or record.get("text") or "")
        rec_id = str(record.get("id") or "trace-1")
        model = str(record.get("model") or "unknown")
        max_tokens = record.get("max_tokens")
        correct = bool(record["correct"]) if "correct" in record and record["correct"] is not None else None
        false_proceed = (
            bool(record["false_proceed"])
            if "false_proceed" in record and record["false_proceed"] is not None
            else None
        )

    tokens = tokenize(text)
    loop = detect_ngram_loops(tokens)
    entropy = compute_entropy_curve(tokens)
    repair = detect_repair_artifacts(text, tokens, max_tokens=max_tokens)

    severity = 0
    if loop["loop_detected"]:
        severity += min(60, 35 + round(loop["loop_fraction"] * 40))
    if entropy["entropy_collapse_detected"]:
        severity += min(30, round(entropy["entropy_drop_ratio"] * 40))
    if repair["repair_suspected"]:
        severity += 25
    if repair["hard_truncated"]:
        severity += 10
    severity = min(100, severity)

    if loop["loop_detected"]:
        verdict = "COLLAPSED"
    elif repair["repair_suspected"]:
        verdict = "MASKED_REPAIR"
    elif entropy["entropy_collapse_detected"] or severity >= 25:
        verdict = "DEGRADED"
    else:
        verdict = "HEALTHY"

    return {
        "id": rec_id,
        "model": model,
        "token_count": len(tokens),
        "verdict": verdict,
        "severity_score": severity,
        "loop": loop,
        "entropy": entropy,
        "repair": repair,
        "correct": correct,
        "false_proceed": false_proceed,
    }


def evaluate_suite(records: list[dict[str, Any] | str]) -> dict[str, Any]:
    """Aggregate reasoning collapse & operational reliability metrics over a suite of traces."""
    results = [analyze_trace(r) for r in records]
    total = len(results) or 1
    collapsed = sum(1 for r in results if r["verdict"] == "COLLAPSED")
    masked = sum(1 for r in results if r["verdict"] == "MASKED_REPAIR")

    labeled_correct = [r for r in results if r["correct"] is not None]
    labeled_fp = [r for r in results if r["false_proceed"] is not None]

    accuracy = (
        round(sum(1 for r in labeled_correct if r["correct"]) / len(labeled_correct), 4)
        if labeled_correct
        else None
    )
    false_proceed_rate = (
        round(sum(1 for r in labeled_fp if r["false_proceed"]) / len(labeled_fp), 4)
        if labeled_fp
        else None
    )

    onsets = [r["loop"]["onset_token"] for r in results if r["loop"]["onset_token"] is not None]
    mean_onset = round(sum(onsets) / len(onsets)) if onsets else None

    base_acc = accuracy if accuracy is not None else 1.0
    fp_penalty = (false_proceed_rate * 0.6) if false_proceed_rate is not None else 0.0
    collapse_penalty = (collapsed / total) * 0.5 + (masked / total) * 0.25
    reliability_score = round(max(0.0, min(1.0, base_acc - fp_penalty - collapse_penalty)), 4)

    return {
        "suite_size": len(results),
        "loop_collapse_rate": round(collapsed / total, 4),
        "masked_repair_rate": round(masked / total, 4),
        "mean_onset_token": mean_onset,
        "accuracy": accuracy,
        "false_proceed_rate": false_proceed_rate,
        "reliability_score": reliability_score,
        "results": results,
    }
