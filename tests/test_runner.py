import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from reason_audit.runner import run_benchmark


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if "loop" in prompt.lower():
            reasoning = "Check eigenvalue lambda equals two and substitute back into the trace equation. " * 6
            content = "Answer: 2"
        else:
            reasoning = "Step 1: Factor the polynomial cleanly. Step 2: Verify roots by substitution."
            content = "Answer: 42"

        resp = {
            "id": "chatcmpl-mock",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "reasoning_content": reasoning, "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": len(reasoning.split()) + len(content.split())},
        }
        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class TestRunner(unittest.TestCase):
    def test_run_benchmark_against_mock_openai_server(self) -> None:
        server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            summary = run_benchmark(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="mock-ternary-30b",
                prompts=[
                    {"id": "p1", "prompt": "Solve x^2 - 4 = 0 cleanly."},
                    {"id": "p2", "prompt": "Trigger a loop collapse trace."},
                ],
            )
            self.assertEqual(summary["suite_size"], 2)
            self.assertEqual(summary["loop_collapse_rate"], 0.5)
            self.assertGreater(summary["mean_tokens_per_sec"], 0.0)
            verdicts = {r["id"]: r["verdict"] for r in summary["results"]}
            self.assertEqual(verdicts["p1"], "HEALTHY")
            self.assertEqual(verdicts["p2"], "COLLAPSED")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
