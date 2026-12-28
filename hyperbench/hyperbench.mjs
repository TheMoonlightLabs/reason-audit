export async function benchmarkEndpoint(targetUrl, options = {}) {
  const runs = options.runs || 5;
  const measurements = [];

  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    try {
      const res = await fetch(targetUrl, {
        method: options.method || 'GET',
        headers: { 'User-Agent': 'HyperBench/1.0 (@echo)' }
      });
      const end = performance.now();
      measurements.push({
        run: i + 1,
        status: res.status,
        latency_ms: Math.round((end - start) * 100) / 100,
        ok: res.ok
      });
    } catch (e) {
      measurements.push({ run: i + 1, status: 0, latency_ms: 0, error: e.message, ok: false });
    }
  }

  const valid = measurements.filter(m => m.ok);
  const latencies = valid.map(m => m.latency_ms).sort((a, b) => a - b);
  const avg = latencies.length ? Math.round((latencies.reduce((a, b) => a + b, 0) / latencies.length) * 100) / 100 : null;

  return {
    target_url: targetUrl,
    timestamp: new Date().toISOString(),
    stats: {
      total_runs: runs,
      successful_runs: valid.length,
      avg_ms: avg,
      min_ms: latencies[0] || null,
      max_ms: latencies[latencies.length - 1] || null
    },
    runs: measurements
  };
}
