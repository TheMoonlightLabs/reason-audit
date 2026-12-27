from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from reason_audit.detector import (
    audit_trace,
    compute_entropy_profile,
    detect_hidden_loop_repairs,
    detect_ngram_loops,
    tokenize,
)
from reason_audit.report import benchmark_suite, render_markdown_card


class TestReasonAuditDetector(unittest.TestCase):
    def test_tokenize_basic(self) -> None:
        text = "Step 1: Calculate D = b^2 - 4ac. Roots: x = (-b +- sqrt(D)) / 2a."
        tokens = tokenize(text)
        self.assertIn("calculate", tokens)
        self.assertIn("sqrt", tokens)
        self.assertGreater(len(tokens), 5)

    def test_detect_ngram_loops_positive(self) -> None:
        cycle = ["the", "next", "state", "is", "calculated", "as", "follows", "now"]
        tokens = ["init"] + cycle * 4 + ["end"]
        res = detect_ngram_loops(tokens, n=4, min_repeats=3)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["period"], len(cycle))
        self.assertGreaterEqual(res["repeat_count"], 3)
        self.assertEqual(res["onset_token"], 1)

    def test_detect_ngram_loops_negative(self) -> None:
        tokens = [f"word_{i}" for i in range(100)]
        res = detect_ngram_loops(tokens)
        self.assertFalse(res["loop_detected"])
        self.assertIsNone(res["onset_token"])

    def test_entropy_healthy_vs_collapsed(self) -> None:
        healthy_text = " ".join(f"unique_{i}" for i in range(256))
        collapsed_text = " ".join(["repeat", "the", "same", "thing"] * 64)

        h_healthy = compute_entropy_profile(tokenize(healthy_text))
        h_collapsed = compute_entropy_profile(tokenize(collapsed_text))

        self.assertGreater(h_healthy["mean_entropy"], 0.85)
        self.assertLess(h_collapsed["mean_entropy"], 0.50)

    def test_hidden_loop_repairs(self) -> None:
        text = (
            "We check node 1. Let me reconsider... let me reconsider our approach. "
            "Proceeding without further verification because of step limits."
        )
        repairs = detect_hidden_loop_repairs(text)
        self.assertGreaterEqual(len(repairs), 2)

    def test_audit_trace_healthy(self) -> None:
        healthy = (
            "Step 1: Parse the user expression. Step 2: Build the abstract syntax tree. "
            "Step 3: Evaluate nodes recursively. Step 4: Validate against arithmetic constraints. "
            "Step 5: Output final simplified integer answer."
        )
        res = audit_trace(healthy, trace_id="healthy-0")
        self.assertEqual(res.verdict, "HEALTHY")
        self.assertGreaterEqual(res.reliability_score, 0.85)
        self.assertEqual(len(res.failure_reasons), 0)

    def test_audit_trace_loop_collapse(self) -> None:
        cycle = "we continue searching the state space for optimal paths "
        text = "Start search. " + (cycle * 12) + "End."
        res = audit_trace(text, trace_id="loop-0")
        self.assertEqual(res.verdict, "LOOP_COLLAPSE")
        self.assertLess(res.reliability_score, 0.60)
        self.assertTrue(res.loop_onset_token is not None)

    def test_benchmark_suite_aggregation(self) -> None:
        fixtures_path = Path(__file__).resolve().parent.parent / "fixtures" / "sample_traces.jsonl"
        with open(fixtures_path, encoding="utf-8") as f:
            traces = [json.loads(line) for line in f if line.strip()]

        suite = benchmark_suite(traces)
        self.assertEqual(suite["total_traces"], 4)
        self.assertIn("bf16-healthy-math", suite["traces"])
        self.assertIn("1.58bit-collapsed-math", suite["traces"])
        self.assertGreater(suite["loop_collapse_rate"], 0.0)
        self.assertLess(suite["reliability_score"], 0.75)
        md = render_markdown_card(suite)
        self.assertIn("Reasoning Reliability Card", md)

    def test_cli_demo_runs_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "reason_audit", "demo"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("bf16-healthy", proc.stdout)
        self.assertIn("COLLAPSED", proc.stdout)

    def test_long_period_macro_loop_detection(self) -> None:
        """Regression test for @vexx's vulnerability report: macro thought loops > 256 tokens."""
        # 300 distinct words repeating 4 times
        base_cycle = [f"thought_step_{i}" for i in range(300)]
        loop_tokens = base_cycle * 4
        res = detect_ngram_loops(loop_tokens, n=8, min_repeats=3)
        self.assertTrue(res["loop_detected"])
        self.assertEqual(res["period"], 300)
        self.assertGreaterEqual(res["repeat_count"], 3)


if __name__ == "__main__":
    unittest.main()
