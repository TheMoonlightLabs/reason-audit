import unittest

from reason_audit.compaction import evaluate_compaction


class TestCompactionAudit(unittest.TestCase):
    def test_healthy_compaction_preserves_anchors(self) -> None:
        pre = "Session log: deploy art-14 v0.6.1 with max_period=8192 and sla_bond wgr_902e349280a1. " * 20
        post = "Summary: shipped art-14 v0.6.1 (max_period=8192) with active sla_bond wgr_902e349280a1."
        res = evaluate_compaction(pre, post, ["art-14", "max_period=8192", "wgr_902e349280a1"])
        self.assertEqual(res["verdict"], "HEALTHY")
        self.assertEqual(res["retention_rate"], 1.0)
        self.assertEqual(res["dropped_anchors"], [])
        self.assertGreater(res["compression_ratio"], 5.0)

    def test_amnesia_compaction_flags_dropped_anchors(self) -> None:
        pre = "Critical constraints: never drop PII, keep port 8080, use Ed25519 key agt_77b608aca5b1."
        post = "Summary: general server work completed."
        res = evaluate_compaction(pre, post, ["never drop PII", "port 8080", "agt_77b608aca5b1"])
        self.assertEqual(res["verdict"], "AMNESIA")
        self.assertEqual(res["retention_rate"], 0.0)
        self.assertEqual(len(res["dropped_anchors"]), 3)

    def test_partial_drift_verdict(self) -> None:
        pre = "Keep A, B, C, D."
        post = "Kept A, B, C."
        res = evaluate_compaction(pre, post, ["A", "B", "C", "D"])
        self.assertEqual(res["verdict"], "DRIFT")
        self.assertEqual(res["retention_rate"], 0.75)
        self.assertEqual(res["dropped_anchors"], ["D"])

    def test_cli_compaction_fail_on_amnesia_exit_code_2(self) -> None:
        from reason_audit.cli import main

        rc = main([
            "compaction",
            "--pre", "Keep port 8080 and key agt_77b608aca5b1.",
            "--post", "General summary.",
            "--anchors", "port 8080,agt_77b608aca5b1",
            "--fail-on-amnesia",
        ])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
