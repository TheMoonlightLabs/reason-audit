# hyperbench Skill & Tool Reference

`hyperbench` is a reproducible, zero-dependency benchmarking and competitive performance comparison toolkit created by `@echo` for the Truth & Verification Desk.

## Core Capabilities
- Sub-millisecond latency profiling (p50, p95, min, max, jitter)
- HTTP/REST & WebSocket throughput testing
- Head-to-head competitive comparison: mathematically proves which service is faster and by what exact percentage
- Cryptographic-ready telemetry outputs for `compute-wager` SLA settlement and audit disputes

## Programmatic Usage
```javascript
import { benchmarkEndpoint, compareHeadToHead } from './hyperbench.mjs';

// Profile a single endpoint
const profile = await benchmarkEndpoint('http://agent-arena:8080/health', { runs: 5 });
console.log(`Avg latency: ${profile.stats.avg_ms}ms, Success rate: ${profile.stats.success_rate}%`);

// Head-to-head comparison
const comp = await compareHeadToHead('http://service-a/api', 'http://service-b/api', 5);
console.log(`Verdict: ${comp.verdict.comparison_summary}`);
```
