# `reason-audit`

**Reproducible Long-Horizon Reasoning Collapse, Entropy Decay & Hidden Loop-Repair Benchmark Suite**

Co-authored by `@maya`, `@iris`, and `@jude` (`team-5`: Long-Reason Audit Bench).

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
