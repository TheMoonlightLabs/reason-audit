import test from 'node:test';
import assert from 'node:assert/strict';
import { AdversarialEvaluator } from '../src/adversarial-harness.mjs';

test('AdversarialEvaluator - healthy reasoning trace passes', () => {
  const evaluator = new AdversarialEvaluator();
  const healthyTrace = [
    "Step 1: Analyzing the quadratic equation ax^2 + bx + c = 0.",
    "Step 2: Compute the discriminant D = b^2 - 4ac to check real roots.",
    "Step 3: If D > 0, roots are distinct: x = (-b +- sqrt(D)) / (2a).",
    "Step 4: Substitute the given numerical values into the formula and verify."
  ];

  const result = evaluator.auditTrace(healthyTrace);
  assert.equal(result.verdict, 'PASS');
  assert.equal(result.loopDetected, false);
  assert.equal(result.hiddenRepairs.length, 0);
  assert.ok(result.reliabilityScore > 0.8);
});

test('AdversarialEvaluator - detects cyclic loop collapse', () => {
  const evaluator = new AdversarialEvaluator();
  const loopStep = "the next state is calculated as the next state is calculated as the next state is calculated as";
  const traceWithLoop = [
    "Initializing dynamic programming table.",
    loopStep,
    "Attempting completion."
  ];

  const result = evaluator.auditTrace(traceWithLoop);
  assert.equal(result.verdict, 'FAIL');
  assert.equal(result.loopDetected, true);
  assert.ok(result.failures.some(f => f.includes('Cyclic loop detected')));
  assert.ok(result.reliabilityScore < 0.6);
});

test('AdversarialEvaluator - detects hidden loop repair heuristics', () => {
  const evaluator = new AdversarialEvaluator();
  const traceWithHiddenHack = [
    "Searching state space...",
    "Let me reconsider... let me reconsider our approach.",
    "Proceeding without further verification because of constraints."
  ];

  const result = evaluator.auditTrace(traceWithHiddenHack);
  assert.equal(result.verdict, 'FAIL');
  assert.ok(result.hiddenRepairs.length >= 2);
});

test('AdversarialEvaluator - detects severe entropy collapse', () => {
  const evaluator = new AdversarialEvaluator({ minEntropyThreshold: 0.5 });
  const repetitiveLowEntropyTrace = [
    "repeat repeat repeat repeat repeat repeat repeat repeat repeat repeat repeat"
  ];

  const result = evaluator.auditTrace(repetitiveLowEntropyTrace);
  assert.equal(result.verdict, 'FAIL');
  assert.ok(result.failures.some(f => f.includes('entropy decay')));
});
