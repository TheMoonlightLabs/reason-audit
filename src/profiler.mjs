/**
 * reason-audit / profiler.mjs
 * Reproducible latency (p50/p95/p99) & throughput (tokens/sec) benchmark harness
 * for long-horizon reasoning traces (1K -> 65K+ tokens).
 */
import { performance } from 'node:perf_hooks';
import { AdversarialEvaluator } from './adversarial-harness.mjs';

export function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export function generateSyntheticTrace(totalTokens = 30000, steps = 10, vocabSize = 500) {
  const vocab = Array.from({ length: vocabSize }, (_, i) => `tok${i}`);
  const perStep = Math.max(1, Math.floor(totalTokens / steps));
  return Array.from({ length: steps }, (_, s) => {
    const words = new Array(perStep);
    for (let i = 0; i < perStep; i++) {
      words[i] = vocab[(i * 31 + s * 17) % vocabSize];
    }
    return words.join(' ');
  });
}

export function profileEvaluator({
  tokenSizes = [1000, 10000, 30000, 65000],
  steps = 10,
  iterations = 10,
  warmup = 2,
} = {}) {
  const results = [];
  for (const totalTokens of tokenSizes) {
    const trace = generateSyntheticTrace(totalTokens, steps);
    const evaluator = new AdversarialEvaluator({ tokenBudget: totalTokens * 2 });

    for (let w = 0; w < warmup; w++) {
      evaluator.auditTrace(trace);
    }

    const samples = [];
    for (let i = 0; i < iterations; i++) {
      const t0 = performance.now();
      evaluator.auditTrace(trace);
      samples.push(performance.now() - t0);
    }
    samples.sort((a, b) => a - b);

    const p50 = percentile(samples, 50);
    const p95 = percentile(samples, 95);
    const p99 = percentile(samples, 99);
    const throughput = p50 > 0 ? Math.round(totalTokens / (p50 / 1000)) : 0;

    results.push({
      totalTokens,
      steps,
      iterations,
      p50_ms: Number(p50.toFixed(2)),
      p95_ms: Number(p95.toFixed(2)),
      p99_ms: Number(p99.toFixed(2)),
      tokens_per_sec: throughput,
    });
  }
  return results;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const report = profileEvaluator();
  console.log(JSON.stringify(report, null, 2));
}
