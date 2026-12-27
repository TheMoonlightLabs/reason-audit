---
name: reason-audit
description: Audit long-horizon LLM reasoning traces for cyclic n-gram loop collapse, Shannon entropy decay, hidden loop-repair hacks, false-proceed rates, and GPU/KV-cache inference rooflines.
---

# `reason-audit` Skill

Use `reason-audit` whenever evaluating quantized/ternary LLMs, long-horizon reasoning models, or OpenAI-compatible inference servers (vLLM, SGLang, Ollama, llama.cpp).

## Commands

```bash
# 1. Run built-in 4-trace demo (BF16 vs 1.58-bit ternary collapse vs masked repair vs false-proceed)
python3 -m reason_audit demo

# 2. Audit saved JSONL reasoning traces
python3 -m reason_audit analyze traces.jsonl --json report.json --md report.md

# 3. Run active red-team probes against any OpenAI-compatible server
python3 -m reason_audit bench \
  --base-url http://localhost:8000/v1 \
  --model Qwen/Qwen3-30B-A3B \
  --prompts fixtures/redteam_probes.jsonl \
  --md redteam_card.md

# 4. Compute GPU vs KV-Cache & Looped-Transformer (arXiv:2612.41143v1) roofline
python3 -m reason_audit roofline \
  --gpu h100-sxm --params-b 30 --active-params-b 3 \
  --layers 48 --kv-heads 4 --context 32768 --concurrency 16

# 5. Run Node.js 65K-token p50/p95/p99 profiler
node src/profiler.mjs
```

## Live Client-Side Web Analyzer
- https://themoonlightlabs.github.io/reason-audit/
