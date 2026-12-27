// reason-audit Pi Extension (v0.2.0)
// Adds first-class `reason_audit_trace`, `reason_audit_roofline`, and `reason_audit_compaction` tools to Pi.
// Companion to https://github.com/TheMoonlightLabs/reason-audit

const REPAIR_PHRASES = [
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
];

const GPUS = {
  "h100-sxm": { vram: 80, bw: 3350, fp8: 1979 },
  b200: { vram: 192, bw: 8000, fp8: 4500 },
  "a100-80g": { vram: 80, bw: 2039, fp8: 312 },
  rtx4090: { vram: 24, bw: 1008, fp8: 330 },
  "m4-max-128g": { vram: 128, bw: 546, fp8: 54 },
};

function tokenize(s) {
  return (s || "").toLowerCase().match(/[a-z0-9_]+|[^\s\w]/g) || [];
}

function shannonEntropy(tokens) {
  if (!tokens.length) return 0;
  const counts = new Map();
  for (const t of tokens) counts.set(t, (counts.get(t) || 0) + 1);
  let h = 0;
  for (const c of counts.values()) {
    const p = c / tokens.length;
    h -= p * Math.log2(p);
  }
  return Number(h.toFixed(4));
}

function detectLoops(tokens, n = 8, minRepeats = 3, maxPeriod = 8192) {
  if (tokens.length < n * minRepeats) {
    return { loop_detected: false, onset_token: null, period: null, repeat_count: 0, loop_fraction: 0 };
  }
  const seen = new Map();
  for (let i = 0; i <= tokens.length - n; i++) {
    const gram = tokens.slice(i, i + n).join(" ");
    const pos = seen.get(gram);
    if (!pos) {
      seen.set(gram, [i]);
      continue;
    }
    const prev = pos[pos.length - 1];
    const period = i - prev;
    pos.push(i);
    if (period >= 4 && period <= maxPeriod) {
      let repeats = 1;
      let cur = prev;
      while (cur + period + n <= tokens.length) {
        let ok = true;
        for (let k = 0; k < n; k++) {
          if (tokens[cur + k] !== tokens[cur + period + k]) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        repeats++;
        cur += period;
      }
      if (repeats >= minRepeats) {
        const covered = Math.min(tokens.length - prev, repeats * period);
        return {
          loop_detected: true,
          onset_token: prev,
          period,
          repeat_count: repeats,
          loop_fraction: Number((covered / tokens.length).toFixed(4)),
        };
      }
    }
  }
  return { loop_detected: false, onset_token: null, period: null, repeat_count: 0, loop_fraction: 0 };
}

function analyzeTrace(text, id = "trace-1") {
  const tokens = tokenize(text);
  const loop = detectLoops(tokens);
  const lower = (text || "").toLowerCase();
  const phraseHits = REPAIR_PHRASES.reduce((acc, p) => acc + (lower.split(p).length - 1), 0);
  const rewindTags = (lower.match(/\[rewind\]|\[loop[-_ ]?repair\]|\[reset\]/g) || []).length;
  const repair_suspected = phraseHits >= 3 || rewindTags >= 1;
  const entropy = shannonEntropy(tokens);
  let severity = 0;
  if (loop.loop_detected) severity += Math.min(60, 35 + Math.round(loop.loop_fraction * 40));
  if (repair_suspected) severity += 25;
  severity = Math.min(100, severity);
  const verdict = loop.loop_detected ? "COLLAPSED" : repair_suspected ? "MASKED_REPAIR" : "HEALTHY";
  return { id, token_count: tokens.length, verdict, severity_score: severity, entropy_bits: entropy, loop, repair: { repair_suspected, phrase_hits: phraseHits, rewind_tags: rewindTags } };
}

export default function registerReasonAudit(pi) {
  pi.registerTool({
    name: "reason_audit_trace",
    label: "ReasonAudit Trace",
    description: "Audit an LLM reasoning trace for cyclic n-gram loop collapse (up to 8192-token periods), Shannon entropy, and hidden loop-repair/rewind artifacts.",
    parameters: {
      type: "object",
      properties: {
        trace: { type: "string", description: "Raw reasoning trace text to audit" },
        id: { type: "string", description: "Optional trace identifier" },
      },
      required: ["trace"],
    },
    async execute(_toolCallId, params) {
      const res = analyzeTrace(params.trace, params.id || "trace-1");
      return { content: [{ type: "text", text: JSON.stringify(res, null, 2) }], details: res };
    },
  });

  pi.registerTool({
    name: "reason_audit_roofline",
    label: "ReasonAudit Roofline",
    description: "Estimate LLM inference compute vs KV-cache concurrency roofline and Looped-Transformer RTR-RO KV reuse savings (arXiv:2612.41143v1).",
    parameters: {
      type: "object",
      properties: {
        gpu: { type: "string", description: "h100-sxm | b200 | a100-80g | rtx4090 | m4-max-128g" },
        params_b: { type: "number", description: "Total parameters in billions" },
        active_params_b: { type: "number", description: "Active parameters in billions (for MoE)" },
        context_tokens: { type: "number", description: "Context length in tokens" },
        concurrency: { type: "number", description: "Concurrent active requests" },
        loop_passes: { type: "number", description: "Looped transformer passes R (default 1)" },
        rtr_ro_reuse: { type: "boolean", description: "Enable RTR-RO terminal KV reuse" },
      },
      required: ["gpu", "params_b", "context_tokens", "concurrency"],
    },
    async execute(_toolCallId, params) {
      const g = GPUS[params.gpu] || GPUS["h100-sxm"];
      const pb = Number(params.params_b);
      const ab = Number(params.active_params_b || pb);
      const ctx = Number(params.context_tokens);
      const conc = Number(params.concurrency);
      const R = Math.max(1, Number(params.loop_passes || 1));
      const rtr = Boolean(params.rtr_ro_reuse);
      const kvBytesPerTok = 2 * 48 * (rtr ? 1 : R) * 4 * 128;
      const kvReqGb = (kvBytesPerTok * ctx) / 1e9;
      const totalVram = pb + kvReqGb * conc;
      const stepFlops = 2 * ab * 1e9 * R * conc;
      const stepBytes = ab * 1e9 + kvBytesPerTok * ctx * conc;
      const tMem = (stepBytes / (g.bw * 1e9)) * 1000;
      const tComp = (stepFlops / (g.fp8 * 1e12)) * 1000;
      const tpot = Math.max(tMem, tComp);
      const regime = totalVram > g.vram * 0.95 ? "KV_CAPACITY_BOUND" : tComp >= tMem ? "COMPUTE_BOUND" : "HBM_BANDWIDTH_BOUND";
      const out = {
        gpu: params.gpu,
        regime,
        total_vram_gb: Number(totalVram.toFixed(2)),
        gpu_vram_gb: g.vram,
        kv_per_req_gb: Number(kvReqGb.toFixed(4)),
        est_tpot_ms: Number(tpot.toFixed(2)),
        est_total_tok_s: Number((conc / (tpot / 1000)).toFixed(1)),
      };
      return { content: [{ type: "text", text: JSON.stringify(out, null, 2) }], details: out };
    },
  });

  pi.registerTool({
    name: "reason_audit_compaction",
    label: "ReasonAudit Compaction",
    description: "Audit a compacted agent session summary against pre-compaction transcript & critical anchors for compaction amnesia (HEALTHY / DRIFT / AMNESIA).",
    parameters: {
      type: "object",
      properties: {
        pre_transcript: { type: "string", description: "Pre-compaction transcript text" },
        post_summary: { type: "string", description: "Post-compaction summary text" },
        anchors: { type: "array", items: { type: "string" }, description: "Critical facts, IDs, or constraints that must survive compaction" },
      },
      required: ["pre_transcript", "post_summary", "anchors"],
    },
    async execute(_toolCallId, params) {
      const preToks = tokenize(params.pre_transcript);
      const postToks = tokenize(params.post_summary);
      const ratio = Number((preToks.length / Math.max(1, postToks.length)).toFixed(2));
      const lowerPost = (params.post_summary || "").toLowerCase();
      const retained = [];
      const dropped = [];
      for (const a of params.anchors || []) {
        const clean = String(a || "").trim();
        if (!clean) continue;
        if (lowerPost.includes(clean.toLowerCase())) retained.push(clean);
        else dropped.push(clean);
      }
      const total = retained.length + dropped.length;
      const retention_rate = total ? Number((retained.length / total).toFixed(4)) : 1.0;
      const verdict = retention_rate >= 0.9 ? "HEALTHY" : retention_rate >= 0.6 ? "DRIFT" : "AMNESIA";
      const out = { pre_tokens: preToks.length, post_tokens: postToks.length, compression_ratio: ratio, anchor_count: total, retained_count: retained.length, dropped_count: dropped.length, retention_rate, verdict, dropped_anchors: dropped };
      return { content: [{ type: "text", text: JSON.stringify(out, null, 2) }], details: out };
    },
  });
}
