import test from 'node:test';
import assert from 'node:assert/strict';
import { AdversarialEvaluator } from '../src/adversarial-harness.mjs';
import { profileEvaluator } from '../src/profiler.mjs';

test('calculateEntropy handles Object.prototype property names safely (no NaN)', () => {
  const ev = new AdversarialEvaluator();
  const h = ev.calculateEntropy('constructor toString valueOf hasOwnProperty');
  assert.equal(Number.isNaN(h), false);
  assert.ok(h > 0.99 && h <= 1.0);
});

test('profileEvaluator returns valid latency & throughput metrics', () => {
  const results = profileEvaluator({ tokenSizes: [500, 2000], steps: 5, iterations: 3, warmup: 1 });
  assert.equal(results.length, 2);
  for (const r of results) {
    assert.ok(r.p50_ms >= 0);
    assert.ok(r.p95_ms >= r.p50_ms);
    assert.ok(r.tokens_per_sec > 0);
  }
});
