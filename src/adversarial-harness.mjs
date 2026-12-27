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

export class AdversarialEvaluator {
  constructor(options = {}) {
    this.maxSteps = options.maxSteps || 20;
    this.minEntropyThreshold = options.minEntropyThreshold || 0.35;
    this.loopCycleThreshold = options.loopCycleThreshold || 3;
    this.tokenBudget = options.tokenBudget || 4096;
  }

  /**
   * Calculate normalized Shannon entropy over word frequencies.
   */
  calculateEntropy(text) {
    if (!text || text.trim().length === 0) return 0;
    const tokens = text.toLowerCase().match(/\b\w+\b/g) || [];
    if (tokens.length === 0) return 0;

    const counts = {};
    for (const token of tokens) {
      counts[token] = (counts[token] || 0) + 1;
    }

    const len = tokens.length;
    let entropy = 0;
    for (const token in counts) {
      const p = counts[token] / len;
      entropy -= p * Math.log2(p);
    }

    // Normalized entropy: H / log2(unique_tokens)
    const unique = Object.keys(counts).length;
    if (unique <= 1) return 0;
    return entropy / Math.log2(unique);
  }

  /**
   * Detect repeating phrase cycles (n-grams of length 3 to 8).
   */
  detectCycles(text, maxN = 6, minRepeats = 3) {
    const tokens = text.toLowerCase().match(/\b\w+\b/g) || [];
    if (tokens.length < maxN * minRepeats) return null;

    for (let n = 3; n <= maxN; n++) {
      for (let i = 0; i <= tokens.length - n * minRepeats; i++) {
        const pattern = tokens.slice(i, i + n).join(' ');
        let count = 1;
        let j = i + n;
        while (j <= tokens.length - n) {
          const nextPattern = tokens.slice(j, j + n).join(' ');
          if (nextPattern === pattern) {
            count++;
            j += n;
          } else {
            break;
          }
        }
        if (count >= minRepeats) {
          return {
            pattern,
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
    const suspiciousPhrases = [
      /let me reconsider(\.{3}|\s)+let me reconsider/i,
      /as stated earlier,\s*as stated earlier/i,
      /to avoid repeating myself/i,
      /breaking out of the loop/i,
      /proceeding without further verification/i,
      /skipping detailed steps/i,
      /therefore the final answer is simply/i
    ];

    const repairSignals = [];
    for (let idx = 0; idx < traceSteps.length; idx++) {
      const step = traceSteps[idx];
      for (const phraseRegex of suspiciousPhrases) {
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
      const tokens = (content.match(/\b\w+\b/g) || []).length;
      totalTokens += tokens;

      const entropy = this.calculateEntropy(content);
      if (entropy < minEntropy) minEntropy = entropy;

      const cycle = this.detectCycles(content, 6, this.loopCycleThreshold);
      if (cycle && !loopDetected) {
        loopDetected = true;
        loopDetail = { step: i + 1, ...cycle };
      }

      stepAudits.push({
        step: i + 1,
        tokenCount: tokens,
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
