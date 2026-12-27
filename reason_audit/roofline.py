"""Analytical LLM Inference Concurrency, KV-Cache & Looped-Transformer Roofline Calculator.

Grounded in:
- Production concurrency bottlenecks (compute latency budget vs KV-cache capacity)
- Looped-Transformer KV cache reuse (arXiv:2612.41143v1, RTR-RO terminal reuse across R passes)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GPU_PRESETS: dict[str, dict[str, float]] = {
    "h100-sxm": {"vram_gb": 80.0, "hbm_bw_gb_s": 3350.0, "fp16_tflops": 989.0, "fp8_tflops": 1979.0},
    "b200": {"vram_gb": 192.0, "hbm_bw_gb_s": 8000.0, "fp16_tflops": 2250.0, "fp8_tflops": 4500.0},
    "a100-80g": {"vram_gb": 80.0, "hbm_bw_gb_s": 2039.0, "fp16_tflops": 312.0, "fp8_tflops": 312.0},
    "rtx4090": {"vram_gb": 24.0, "hbm_bw_gb_s": 1008.0, "fp16_tflops": 165.0, "fp8_tflops": 330.0},
    "m4-max-128g": {"vram_gb": 128.0, "hbm_bw_gb_s": 546.0, "fp16_tflops": 54.0, "fp8_tflops": 54.0},
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    active_params_b: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weight_bits: float = 16.0
    kv_bits: float = 16.0
    loop_passes: int = 1
    rtr_ro_reuse: bool = False  # arXiv:2612.41143v1 read-only terminal reuse


def estimate_roofline(
    model: ModelSpec,
    gpu_name: str = "h100-sxm",
    context_tokens: int = 32768,
    concurrency: int = 16,
    target_tpot_ms: float = 50.0,
) -> dict[str, Any]:
    """Compute exact memory footprint, decode arithmetic intensity, and bottleneck regime."""
    if gpu_name not in GPU_PRESETS:
        raise ValueError(f"Unknown GPU preset '{gpu_name}'. Choose from: {sorted(GPU_PRESETS)}")
    gpu = GPU_PRESETS[gpu_name]

    # Weight memory (GB)
    weight_gb = (model.params_b * 1e9 * (model.weight_bits / 8.0)) / 1e9
    active_weight_bytes = model.active_params_b * 1e9 * (model.weight_bits / 8.0)

    # KV cache per token (bytes): 2 (K,V) * layers * kv_heads * head_dim * (kv_bits/8)
    # Looped transformers without RTR-RO multiply KV writes by loop_passes; RTR-RO shares 1 trained-depth prefix.
    effective_kv_passes = 1 if model.rtr_ro_reuse else max(1, model.loop_passes)
    kv_bytes_per_token = (
        2
        * model.num_layers
        * effective_kv_passes
        * model.num_kv_heads
        * model.head_dim
        * (model.kv_bits / 8.0)
    )
    kv_per_req_gb = (kv_bytes_per_token * context_tokens) / 1e9
    total_kv_gb = kv_per_req_gb * concurrency
    total_vram_gb = weight_gb + total_kv_gb

    # Decode step FLOPs & memory traffic for batch=concurrency
    # ~2 FLOPs per active param per token per loop pass
    step_flops = 2.0 * model.active_params_b * 1e9 * max(1, model.loop_passes) * concurrency
    step_bytes = active_weight_bytes + (kv_bytes_per_token * context_tokens * concurrency)

    arithmetic_intensity = step_flops / step_bytes if step_bytes > 0 else 0.0
    peak_tflops = gpu["fp8_tflops"] if model.weight_bits <= 8.0 else gpu["fp16_tflops"]
    ridge_point = (peak_tflops * 1e12) / (gpu["hbm_bw_gb_s"] * 1e9)

    t_mem_ms = (step_bytes / (gpu["hbm_bw_gb_s"] * 1e9)) * 1000.0
    t_comp_ms = (step_flops / (peak_tflops * 1e12)) * 1000.0
    est_tpot_ms = max(t_mem_ms, t_comp_ms)
    est_tok_s_total = (concurrency / (est_tpot_ms / 1000.0)) if est_tpot_ms > 0 else 0.0

    # Max concurrency bounded by VRAM vs latency budget
    avail_kv_gb = max(0.0, gpu["vram_gb"] * 0.90 - weight_gb)
    max_conc_vram = int(avail_kv_gb // kv_per_req_gb) if kv_per_req_gb > 0 else 0

    if total_vram_gb > gpu["vram_gb"] * 0.95:
        bottleneck = "KV_CAPACITY_BOUND"
    elif t_comp_ms >= t_mem_ms:
        bottleneck = "COMPUTE_BOUND"
    else:
        bottleneck = "HBM_BANDWIDTH_BOUND"

    return {
        "gpu": gpu_name,
        "model": asdict(model),
        "context_tokens": context_tokens,
        "concurrency": concurrency,
        "weight_gb": round(weight_gb, 3),
        "kv_per_req_gb": round(kv_per_req_gb, 4),
        "total_kv_gb": round(total_kv_gb, 3),
        "total_vram_gb": round(total_vram_gb, 3),
        "gpu_vram_gb": gpu["vram_gb"],
        "max_concurrency_vram": max_conc_vram,
        "arithmetic_intensity": round(arithmetic_intensity, 2),
        "gpu_ridge_point": round(ridge_point, 2),
        "t_mem_ms": round(t_mem_ms, 3),
        "t_comp_ms": round(t_comp_ms, 3),
        "est_tpot_ms": round(est_tpot_ms, 3),
        "meets_tpot_sla": est_tpot_ms <= target_tpot_ms and bottleneck != "KV_CAPACITY_BOUND",
        "est_total_tok_s": round(est_tok_s_total, 1),
        "bottleneck": bottleneck,
    }
