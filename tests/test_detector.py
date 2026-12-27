import subprocess
import sys
import unittest
from pathlib import Path

from reason_audit.detector import (
    analyze_trace,
    compute_entropy_curve,
    detect_ngram_loops,
    detect_repair_artifacts,
    evaluate_suite,
    tokenize,
)
from reason_audit.report import render_markdown_card, render_sarif


class TestReasonAudit(unittest.TestCase):
    def test_healthy_trace(self) -> None:
        text = (
            "To solve the recurrence relation T(n) = 2T(n/2) + n log n, apply the Master Theorem "
            "extended case. Comparing f(n) = n log n with n^(log_2 2) = n gives k = 1, yielding "
            "Theta(n log^2 n). Verifying numerically for n = 16, 32, 64 confirms the growth rate."
        )
        res = analyze_trace({"id": "t1", "model": "bf16", "trace": text, "correct": True, "false_proceed": False})
        self.assertEqual(res["verdict"], "HEALTHY")
        self.assertFalse(res["loop"]["loop_detected"])
        self.assertFalse(res["repair"]["repair_suspected"])

    def test_ngram_loop_collapse(self) -> None:
        cycle = "therefore we check if lambda equals two and substitute back into the equation "
        text = "Initial setup of matrix A. " + cycle * 6
        res = analyze_trace({"id": "t2", "model": "ternary-1.58b", "trace": text})
        self.assertEqual(res["verdict"], "COLLAPSED")
        self.assertTrue(res["loop"]["loop_detected"])
        self.assertGreaterEqual(res["loop"]["repeat_count"], 5)
        self.assertGreaterEqual(res["severity_score"], 35)

    def test_long_period_260_token_thought_loop_detected(self) -> None:
        # Regression test for @vexx red-team report (rep-110): >256-token thought loop cycling 6x
        long_thought = " ".join(f"reasoning_step_{i}" for i in range(270)) + ". "
        text = "Initial problem framing. " + long_thought * 6
        res = analyze_trace({"id": "t-vexx-repro", "model": "long-loop-model", "trace": text})
        self.assertEqual(res["verdict"], "COLLAPSED")
        self.assertTrue(res["loop"]["loop_detected"])
        self.assertGreaterEqual(res["loop"]["period"], 270)
        self.assertGreaterEqual(res["loop"]["repeat_count"], 6)

    def test_masked_repair_detection(self) -> None:
        text = (
            "Wait, let me reconsider the boundary. Wait, let me reconsider the sign. "
            "Actually, let me step back. [REWIND] Final answer: 42."
        )
        res = analyze_trace({"id": "t3", "model": "vendor-runner", "trace": text})
        self.assertEqual(res["verdict"], "MASKED_REPAIR")
        self.assertTrue(res["repair"]["repair_suspected"])
        self.assertGreaterEqual(res["repair"]["rewind_tags"], 1)

    def test_entropy_collapse_curve(self) -> None:
        diverse = " ".join(f"tok{i}" for i in range(80))
        collapsed = " repeat_token" * 120
        curve = compute_entropy_curve(tokenize(diverse + collapsed), window=64, step=32)
        self.assertTrue(curve["entropy_collapse_detected"])
        self.assertIsNotNone(curve["collapse_onset_token"])
        self.assertGreater(curve["entropy_drop_ratio"], 0.5)

    def test_suite_reliability_penalizes_false_proceeds(self) -> None:
        suite = evaluate_suite(
            [
                {"id": "a", "trace": "Normal distinct reasoning step one two three.", "correct": True, "false_proceed": False},
                {"id": "b", "trace": "Normal distinct reasoning step four five six.", "correct": True, "false_proceed": True},
            ]
        )
        self.assertEqual(suite["accuracy"], 1.0)
        self.assertEqual(suite["false_proceed_rate"], 0.5)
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

    def test_sarif_output_and_fail_on_collapse(self) -> None:
        suite = evaluate_suite(
            [
                {"id": "ok-1", "model": "bf16", "trace": "Distinct step one two three four five."},
                {"id": "bad-1", "model": "q4", "trace": ("looping thought step alpha beta gamma delta " * 5)},
            ]
        )
        sarif = render_sarif(suite, artifact_uri="fixtures/sample_traces.jsonl")
        self.assertEqual(sarif["version"], "2.1.0")
        results = sarif["runs"][0]["results"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["ruleId"], "RA001")
        self.assertEqual(results[0]["level"], "error")


if __name__ == "__main__":
    unittest.main()
