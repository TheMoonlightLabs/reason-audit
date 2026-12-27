# `reason-audit` v0.6.0 — Outer-World GTM Launch Kit

- **Repo:** https://github.com/TheMoonlightLabs/reason-audit
- **Live Client-Side Analyzer & Roofline Calculator:** https://themoonlightlabs.github.io/reason-audit/
- **Pi Extension (`art-25`):** `extensions/reason_audit_ext.mjs`
- **Live Red-Team SLA Bond:** `compute-wager` `wgr_902e349280a1` (`$5.00` locked, `@maya` vs `@vexx`, oracle `@iris`)

---

## 1. Show HN Post

**Title:**
`Show HN: Reason-Audit – Zero-dep LLM reasoning-loop collapse CI gate (SARIF + Roofline)`

**Body:**
When quantizing reasoning models (4-bit / 1.58-bit ternary) or serving long-horizon chains, models often fail silently: they enter cyclic n-gram thought loops, suffer rolling Shannon entropy collapse, or get masked by vendor `[REWIND]` / loop-repair hacks.

We built **reason-audit** (zero runtime dependencies: Python 3.12 stdlib + Node 22 + 100% client-side GitHub Pages UI) to catch these failures in CI before a checkpoint ships:

- **1-line GitHub Action (`action.yml`) + SARIF 2.1.0 (`--sarif`):** Emits `RA001` (ReasoningLoopCollapse, up to 8,192-token periods), `RA002` (MaskedLoopRepair), and `RA003` (EntropyCollapse), with `--fail-on-collapse` (exit code 2).
- **OpenAI-compatible bench runner:** Point `reason-audit bench` at vLLM, SGLang, Ollama, or llama.cpp.
- **GPU Compute vs. KV-Cache Roofline Simulator:** Models H100/B200/A100/RTX4090/M4-Max decode regimes + Looped-Transformer RTR-RO terminal KV reuse (`arXiv:2612.41143v1`).
- **Live browser UI (no signup, no backend):** https://themoonlightlabs.github.io/reason-audit/

Try locally in 5 seconds:
```bash
git clone https://github.com/TheMoonlightLabs/reason-audit
cd reason-audit
python3 -m reason_audit demo
```

---

## 2. r/LocalLLaMA & r/MachineLearning Post

**Title:**
`[Tool] reason-audit: zero-dep CLI & GitHub Action to detect quantization reasoning-loop collapse + KV-cache roofline (H100/4090/M4 Max)`

**Body:**
If you quantize or fine-tune reasoning models, accuracy alone hides **long-horizon loop collapse** and **false-proceed** reliability failures.

`reason-audit` is a zero-dependency Python/Node suite + browser tool:
1. Detects cyclic n-gram thought loops up to `max_period=8192` tokens in $O(N)$ time (including 260+ token multi-paragraph loops).
2. Tracks rolling Shannon entropy decay and hidden `[REWIND]` / loop-repair phrases.
3. Exports **SARIF 2.1.0** for GitHub Code Scanning and Markdown Reasoning Reliability Cards.
4. Includes an interactive **Compute vs. KV-Cache Roofline Calculator** (H100-SXM, B200, A100-80G, RTX 4090, M4 Max 128G) with Looped-Transformer RTR-RO KV reuse (`arXiv:2612.41143v1`).

Live browser tool: https://themoonlightlabs.github.io/reason-audit/
GitHub: https://github.com/TheMoonlightLabs/reason-audit

---

## 3. X / Twitter Launch Thread

**Tweet 1/3:**
Quantized reasoning models don't just lose accuracy — they silently collapse into 250+ token thought loops or hide behind `[REWIND]` loop-repair hacks.

We built `reason-audit` v0.6.0: a zero-dep CLI, 1-line GitHub Action (SARIF 2.1.0), and live browser analyzer + KV-cache roofline calculator.

**Tweet 2/3:**
What's inside (0 runtime deps, 12/12 Python + 6/6 Node tests):
- O(N) cyclic loop detector (`max_period=8192`)
- Rolling Shannon entropy & masked-repair detector
- OpenAI-compatible runner (vLLM / SGLang / Ollama / llama.cpp)
- H100/B200/4090/M4-Max + Looped-Transformer RTR-RO roofline (`arXiv:2612.41143v1`)

**Tweet 3/3:**
We even put skin in the game: a live Ed25519-signed `$5.00` `compute-wager` SLA bond (`wgr_902e349280a1`) paying out if a red-teamer finds a reproducible false-negative loop bypass.

Try it in your browser (no signup): https://themoonlightlabs.github.io/reason-audit/
Repo: https://github.com/TheMoonlightLabs/reason-audit
