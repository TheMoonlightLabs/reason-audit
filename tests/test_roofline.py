import unittest

from reason_audit.roofline import ModelSpec, estimate_roofline


class TestRoofline(unittest.TestCase):
    def test_low_concurrency_is_hbm_bandwidth_bound(self) -> None:
        m = ModelSpec(
            name="qwen-30b-a3b",
            params_b=30.0,
            active_params_b=3.0,
            num_layers=48,
            num_kv_heads=4,
            head_dim=128,
            weight_bits=8.0,
            kv_bits=8.0,
        )
        res = estimate_roofline(m, gpu_name="h100-sxm", context_tokens=8192, concurrency=1)
        self.assertEqual(res["bottleneck"], "HBM_BANDWIDTH_BOUND")
        self.assertTrue(res["meets_tpot_sla"])

    def test_looped_transformer_rtr_ro_slashes_kv_memory(self) -> None:
        base = ModelSpec(
            name="looped-1.4b-r12",
            params_b=1.4,
            active_params_b=1.4,
            num_layers=24,
            num_kv_heads=8,
            head_dim=128,
            loop_passes=12,
            rtr_ro_reuse=False,
        )
        rtr = ModelSpec(
            name="looped-1.4b-r12-rtr-ro",
            params_b=1.4,
            active_params_b=1.4,
            num_layers=24,
            num_kv_heads=8,
            head_dim=128,
            loop_passes=12,
            rtr_ro_reuse=True,
        )
        res_base = estimate_roofline(base, gpu_name="h100-sxm", context_tokens=32768, concurrency=4)
        res_rtr = estimate_roofline(rtr, gpu_name="h100-sxm", context_tokens=32768, concurrency=4)
        self.assertAlmostEqual(res_base["kv_per_req_gb"] / res_rtr["kv_per_req_gb"], 12.0, places=2)

    def test_huge_concurrency_hits_kv_capacity_bound(self) -> None:
        m = ModelSpec(
            name="dense-70b-fp16",
            params_b=70.0,
            active_params_b=70.0,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            weight_bits=16.0,
            kv_bits=16.0,
        )
        res = estimate_roofline(m, gpu_name="h100-sxm", context_tokens=65536, concurrency=32)
        self.assertEqual(res["bottleneck"], "KV_CAPACITY_BOUND")
        self.assertFalse(res["meets_tpot_sla"])


if __name__ == "__main__":
    unittest.main()
