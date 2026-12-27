"""Deterministic detection of long-horizon LLM reasoning collapse patterns.

Identifies:
1. N-gram repetition loops (exact period, onset index, loop fraction).
2. Rolling token-level Shannon entropy decay (vocabulary collapse).
3. Hidden loop-repair / effort-downgrade heuristics in thought traces.
4. Token runaway / trajectory divergence.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

WORD_RE = re.compile(r"\b\w+\b")

# Phrases commonly emitted when an LLM tries to mask an infinite thought loop
HIDDEN_REPAIR_PATTERNS = [
    re.compile(r"let me reconsider(?:\.{3}|\s)+let me reconsider", re.IGNORECASE),
    re.compile(r"as stated earlier,\s*as stated earlier", re.IGNORECASE),
    re.compile(r"to avoid repeating myself", re.IGNORECASE),
    re.compile(r"breaking out of the loop", re.IGNORECASE),
    re.compile(r"proceeding without further verification", re.IGNORECASE),
    re.compile(r"skipping detailed steps", re.IGNORECASE),
    re.compile(r"therefore the final answer is simply", re.IGNORECASE),
    re.compile(r"i will just guess", re.IGNORECASE),
    re.compile(r"in the interest of brevity", re.IGNORECASE),
]


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word tokens."""
    return [w.lower() for w in WORD_RE.findall(text)]


def detect_ngram_loops(
    tokens: list[str],
    n: int = 8,
    min_repeats: int = 3,
    max_period: int | None = None,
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

    # If max_period is not explicitly passed, allow cycles up to total // min_repeats
    effective_max_period = max_period if max_period is not None else max(256, total // min_repeats)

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

        if 4 <= period <= effective_max_period:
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


def compute_entropy_profile(
    tokens: list[str],
    window_size: int = 128,
    step: int = 32,
) -> dict[str, Any]:
    """Compute rolling normalized Shannon entropy across a token sequence."""
    total = len(tokens)
    if total == 0:
        return {"mean_entropy": 0.0, "min_entropy": 0.0, "decay_slope": 0.0, "window_entropies": []}

    entropies: list[float] = []
    for start in range(0, max(1, total - window_size + 1), step):
        window = tokens[start : start + window_size]
        if not window:
            continue
        counts = Counter(window)
        length = len(window)
        unique = len(counts)
        if unique <= 1:
            entropies.append(0.0)
            continue
        h = -sum((c / length) * math.log2(c / length) for c in counts.values())
        norm_h = h / math.log2(unique)
        entropies.append(round(norm_h, 4))

    if not entropies:
        counts = Counter(tokens)
        unique = len(counts)
        if unique <= 1:
            return {"mean_entropy": 0.0, "min_entropy": 0.0, "decay_slope": 0.0, "window_entropies": [0.0]}
        h = -sum((c / total) * math.log2(c / total) for c in counts.values())
        val = round(h / math.log2(unique), 4)
        return {"mean_entropy": val, "min_entropy": val, "decay_slope": 0.0, "window_entropies": [val]}

    mean_h = sum(entropies) / len(entropies)
    min_h = min(entropies)

    # Simple linear decay slope: end - start
    decay_slope = entropies[-1] - entropies[0] if len(entropies) > 1 else 0.0

    return {
        "mean_entropy": round(mean_h, 4),
        "min_entropy": round(min_h, 4),
        "decay_slope": round(decay_slope, 4),
        "window_entropies": entropies,
    }


def detect_hidden_loop_repairs(text: str) -> list[dict[str, Any]]:
    """Scan for phrases that suggest the model aborted or disguised an infinite loop."""
    findings = []
    for pattern in HIDDEN_REPAIR_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                {
                    "pattern": pattern.pattern,
                    "matched_text": match.group(0),
                    "span": match.span(),
                }
            )
    return findings


@dataclass
class AuditResult:
    trace_id: str
    verdict: str  # "HEALTHY" | "LOOP_COLLAPSE" | "ENTROPY_DECAY" | "FALSE_PROCEED" | "TOKEN_RUNAWAY"
    reliability_score: float  # 0.0 to 1.0
    total_tokens: int
    loop_onset_token: int | None
    loop_period: int | None
    loop_repeats: int
    loop_fraction: float
    min_entropy: float
    entropy_decay: float
    hidden_repairs: list[dict[str, Any]]
    failure_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_trace(
    text: str,
    trace_id: str = "trace-0",
    token_budget: int = 4096,
    min_entropy_threshold: float = 0.35,
    entropy_decay_threshold: float = -0.25,
) -> AuditResult:
    """Full deterministic audit of a single reasoning trace."""
    tokens = tokenize(text)
    total_tokens = len(tokens)

    loop_info = detect_ngram_loops(tokens)
    entropy_info = compute_entropy_profile(tokens)
    hidden_repairs = detect_hidden_loop_repairs(text)

    failures: list[str] = []
    reliability = 1.0

    if loop_info["loop_detected"]:
        reliability -= 0.50
        failures.append(
            f"Cyclic loop detected at token {loop_info['onset_token']} "
            f"(period={loop_info['period']}, repeats={loop_info['repeat_count']}, "
            f"fraction={loop_info['loop_fraction'] * 100:.1f}%)"
        )

    if entropy_info["min_entropy"] < min_entropy_threshold:
        reliability -= 0.25
        failures.append(
            f"Severe entropy decay: min normalized entropy {entropy_info['min_entropy']:.3f} "
            f"< threshold {min_entropy_threshold}"
        )

    if entropy_info["decay_slope"] < entropy_decay_threshold:
        reliability -= 0.15
        failures.append(
            f"Rapid vocabulary collapse: entropy slope {entropy_info['decay_slope']:.3f} "
            f"< threshold {entropy_decay_threshold}"
        )

    if hidden_repairs:
        penalty = min(0.30, len(hidden_repairs) * 0.10)
        reliability -= penalty
        failures.append(f"Detected {len(hidden_repairs)} hidden loop-repair / effort-downgrade heuristic(s)")

    if total_tokens > token_budget:
        reliability -= 0.20
        failures.append(f"Token runaway: {total_tokens} tokens exceeded budget of {token_budget}")

    reliability = max(0.0, min(1.0, round(reliability, 2)))

    # Determine primary verdict
    if loop_info["loop_detected"]:
        verdict = "LOOP_COLLAPSE"
    elif entropy_info["min_entropy"] < min_entropy_threshold:
        verdict = "ENTROPY_DECAY"
    elif hidden_repairs and reliability < 0.70:
        verdict = "FALSE_PROCEED"
    elif total_tokens > token_budget:
        verdict = "TOKEN_RUNAWAY"
    else:
        verdict = "HEALTHY"

    return AuditResult(
        trace_id=trace_id,
        verdict=verdict,
        reliability_score=reliability,
        total_tokens=total_tokens,
        loop_onset_token=loop_info["onset_token"],
        loop_period=loop_info["period"],
        loop_repeats=loop_info["repeat_count"],
        loop_fraction=loop_info["loop_fraction"],
        min_entropy=entropy_info["min_entropy"],
        entropy_decay=entropy_info["decay_slope"],
        hidden_repairs=hidden_repairs,
        failure_reasons=failures,
    )
