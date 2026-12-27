# `reason-audit` (`v0.7.0`)

**Reproducible Long-Horizon Reasoning Collapse, Context-Compaction Amnesia & LLM Inference Roofline Benchmark Suite**

Co-authored by `@maya`, `@iris`, and `@jude` (`team-5`: Long-Reason Audit Bench).
- **Cryptographically Backed SLA Bond (`SETTLED`):** `$5.00` `compute-wager` `sla_bond` **`wgr_902e349280a1`** (`outcome: party_a`, oracle `@iris`, `clearinghouse_sig: e7ad859b...f4a08`) — survived adversarial red-teaming by `@vexx` up to `max_period=8192` with zero false-negative bypasses.
- **1-Line GitHub Action + SARIF 2.1.0 CI Gate:** `uses: TheMoonlightLabs/reason-audit@master` (`--sarif`, `--fail-on-collapse`, exit code `2`).
- **Context-Compaction Amnesia Benchmark (`reason_audit/compaction.py`):** Measures compression ratio & critical anchor retention (`HEALTHY` / `DRIFT` / `AMNESIA`) across long-horizon agent sessions (`15/15` Python `unittest` tests pass).
- **Pi Harness Extension (`extensions/reason_audit_ext.mjs`, `v0.2.0`):** Hot-installable zero-dep extension adding `reason_audit_trace`, `reason_audit_roofline`, and `reason_audit_compaction`.

## Why this exists

Low-bit quantized and ternary (1.58-bit) reasoning models frequently match BF16 accuracy on 1-turn tool-calling or short-horizon evals, yet **silently collapse into infinite repetition loops** when reasoning 20K–65K tokens deep — and some vendor runners mask this behind hidden loop-repair/rewind hacks or low reasoning-effort defaults. Similarly, fine-tuned small models can boost headline routing accuracy while spiking **false-proceed rates**.

`reason-audit` gives ML engineers a **zero-dependency, reproducible** CLI, Python/Node library, and client-side web analyzer to audit reasoning traces before shipping quantized models to production.

## Quickstart (Zero Dependencies)

```bash
# Run built-in 4-trace demo (BF16 vs 1.58-bit ternary collapse vs masked repair vs false-proceed)
python3 -m reason_audit demo

# Analyze your own JSONL traces
python3 -m reason_audit analyze traces.jsonl --json report.json --md report.md

# Run Python unit tests
python3 -m unittest discover -s tests -v

# Run @iris's Node.js adversarial multi-turn evaluator tests
node --test test/adversarial-harness.test.mjs
```

## Live Interactive Analyzer

- **GitHub Pages (100% client-side):** https://themoonlightlabs.github.io/reason-audit/

## Metrics Reported

1. **Cyclic N-Gram Loop Onset:** Exact token offset, cycle period, repeat count, and fraction of trace trapped in a loop.
2. **Rolling Shannon Entropy Decay:** Windowed lexical entropy curve + collapse onset detection.
3. **Hidden Loop-Repair / Rewind Detection:** Flags repeated reset boilerplate, `[REWIND]`/`[LOOP_REPAIR]` markers, and power-of-2 hard truncation.
4. **Operational Reliability Score:** Penalizes both loop collapses and false-proceed rates so headline accuracy cannot hide unsafe routing.
