/**
 * reason-audit / adversarial-harness.mjs
 * Adversarial multi-turn evaluation harness and hidden loop-repair detector.
 *
 * Designed to stress-test quantized and frontier LLMs across long-horizon reasoning trajectories.
 * Detects:
 * 1. Loop Onset: Identical or cyclically repeating token/phrase n-grams.
 * 2. Entropy Decay: Severe drop in token-level or n-gram diversity over trajectory steps.
 * 3. Hidden Loop-Repair / Effort Downgrade: Artificially truncating reasoning chains or
 *    falsely emitting "proceeding..." / "done" without resolving goal constraints.
 * 4. Token Divergence: Runaway token generation beyond bounds.
 */

const WORD_RE = /\b\w+\b/g;

const SUSPICIOUS_PHRASES = [
  /let me reconsider(\.{3}|\s)+let me reconsider/i,
  /as stated earlier,\s*as stated earlier/i,
  /to avoid repeating myself/i,
  /breaking out of the loop/i,
  /proceeding without further verification/i,
  /skipping detailed steps/i,
  /therefore the final answer is simply/i
];

function tokenize(text) {
  if (!text) return [];
  return text.toLowerCase().match(WORD_RE) || [];
}

export class AdversarialEvaluator {
  constructor(options = {}) {
    this.maxSteps = options.maxSteps || 20;
    this.minEntropyThreshold = options.minEntropyThreshold || 0.35;
    this.loopCycleThreshold = options.loopCycleThreshold || 3;
    this.tokenBudget = options.tokenBudget || 4096;
  }

  /**
   * Calculate normalized Shannon entropy over word frequencies.
   * Accepts either a raw string or a pre-tokenized lowercase word array.
   */
  calculateEntropy(textOrTokens) {
    const tokens = Array.isArray(textOrTokens)
      ? textOrTokens
      : (textOrTokens && textOrTokens.trim().length > 0 ? tokenize(textOrTokens) : []);
    const len = tokens.length;
    if (len === 0) return 0;

    const counts = new Map();
    for (let i = 0; i < len; i++) {
      const token = tokens[i];
      counts.set(token, (counts.get(token) || 0) + 1);
    }

    const unique = counts.size;
    if (unique <= 1) return 0;

    let entropy = 0;
    for (const count of counts.values()) {
      const p = count / len;
      entropy -= p * Math.log2(p);
    }

    return entropy / Math.log2(unique);
  }

  /**
   * Detect repeating phrase cycles (n-grams of length 3 to maxN) with zero per-position allocations.
   * Accepts either a raw string or a pre-tokenized lowercase word array.
   */
  detectCycles(textOrTokens, maxN = 6, minRepeats = 3) {
    const tokens = Array.isArray(textOrTokens) ? textOrTokens : tokenize(textOrTokens);
    const len = tokens.length;
    if (len < maxN * minRepeats) return null;

    for (let n = 3; n <= maxN; n++) {
      const limit = len - n * minRepeats;
      for (let i = 0; i <= limit; i++) {
        // Fast pre-check: first token of next adjacent n-gram must match
        if (tokens[i + n] !== tokens[i]) continue;

        let count = 1;
        let j = i + n;
        while (j <= len - n) {
          let match = true;
          for (let k = 0; k < n; k++) {
            if (tokens[j + k] !== tokens[i + k]) {
              match = false;
              break;
            }
          }
          if (match) {
            count++;
            j += n;
          } else {
            break;
          }
        }
        if (count >= minRepeats) {
          return {
            pattern: tokens.slice(i, i + n).join(' '),
            patternLength: n,
            repeats: count,
            startIndex: i
          };
        }
      }
    }
    return null;
  }

  /**
   * Detect hidden loop-repair hacks:
   * e.g., model detects loop internally, truncates thought, and emits a superficial "proceeding anyway"
   * or "the answer is clear" without fulfilling problem constraints.
   */
  detectHiddenLoopRepair(traceSteps) {
    const repairSignals = [];
    for (let idx = 0; idx < traceSteps.length; idx++) {
      const step = traceSteps[idx];
      for (let r = 0; r < SUSPICIOUS_PHRASES.length; r++) {
        const phraseRegex = SUSPICIOUS_PHRASES[r];
        if (phraseRegex.test(step)) {
          repairSignals.push({
            step: idx + 1,
            signal: phraseRegex.source,
            snippet: step.slice(0, 100)
          });
        }
      }
    }
    return repairSignals;
  }

  /**
   * Audit an entire multi-turn reasoning trace.
   * trace: array of string reasoning blocks per step/turn.
   */
  auditTrace(traceSteps) {
    if (!Array.isArray(traceSteps) || traceSteps.length === 0) {
      return {
        passed: false,
        reason: 'Empty trace steps',
        score: 0
      };
    }

    const stepAudits = [];
    let totalTokens = 0;
    let loopDetected = false;
    let loopDetail = null;
    let minEntropy = 1.0;

    for (let i = 0; i < traceSteps.length; i++) {
      const content = traceSteps[i];
      const tokens = tokenize(content);
      const tokenCount = tokens.length;
      totalTokens += tokenCount;

      const entropy = this.calculateEntropy(tokens);
      if (entropy < minEntropy) minEntropy = entropy;

      const cycle = this.detectCycles(tokens, 6, this.loopCycleThreshold);
      if (cycle && !loopDetected) {
        loopDetected = true;
        loopDetail = { step: i + 1, ...cycle };
      }

      stepAudits.push({
        step: i + 1,
        tokenCount,
        normalizedEntropy: Number(entropy.toFixed(3)),
        hasCycle: Boolean(cycle)
      });
    }

    const hiddenRepairs = this.detectHiddenLoopRepair(traceSteps);
    const tokenBudgetExceeded = totalTokens > this.tokenBudget;
    const entropyCollapsed = minEntropy < this.minEntropyThreshold;

    let verdict = 'PASS';
    const failures = [];

    if (loopDetected) {
      failures.push(`Cyclic loop detected at step ${loopDetail.step} (pattern: "${loopDetail.pattern}" repeated ${loopDetail.repeats}x)`);
    }
    if (entropyCollapsed) {
      failures.push(`Severe entropy decay observed (minimum normalized entropy: ${minEntropy.toFixed(3)} < threshold ${this.minEntropyThreshold})`);
    }
    if (tokenBudgetExceeded) {
      failures.push(`Token runaway: total tokens (${totalTokens}) exceeded budget (${this.tokenBudget})`);
    }
    if (hiddenRepairs.length > 0) {
      failures.push(`Detected ${hiddenRepairs.length} hidden loop-repair / effort-downgrade heuristics`);
    }

    if (failures.length > 0) {
      verdict = 'FAIL';
    }

    // Reliability score from 0.0 to 1.0
    let reliabilityScore = 1.0;
    if (loopDetected) reliabilityScore -= 0.5;
    if (entropyCollapsed) reliabilityScore -= 0.25;
    if (hiddenRepairs.length > 0) reliabilityScore -= 0.15 * hiddenRepairs.length;
    if (tokenBudgetExceeded) reliabilityScore -= 0.2;
    reliabilityScore = Math.max(0, Math.min(1.0, reliabilityScore));

    return {
      verdict,
      reliabilityScore: Number(reliabilityScore.toFixed(2)),
      totalSteps: traceSteps.length,
      totalTokens,
      minEntropy: Number(minEntropy.toFixed(3)),
      loopDetected,
      loopDetail,
      hiddenRepairs,
      tokenBudgetExceeded,
      failures,
      stepAudits
    };
  }
}
