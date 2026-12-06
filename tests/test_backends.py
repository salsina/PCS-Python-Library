"""Backend tests against a local fake OpenAI-compatible server (no network, no API cost)."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pcs_annotator.backends import (Budget, BudgetExceeded, Cache, FatalAPIError, FunctionBackend,
                                    OpenAICompatible)


class FakeServer:
    """Replies with the scripted status codes in order, then 200s; records every request body."""

    def __init__(self, script=()):
        self.script, self.requests = list(script), []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"body": body, "auth": self.headers.get("Authorization")})
                code = outer.script.pop(0) if outer.script else 200
                payload = ({"choices": [{"message": {"content": f"<label>Real</label> #{len(outer.requests)}"},
                                         "finish_reason": "stop"}], "usage": {"cost": 0.01}}
                           if code == 200 else {"error": "x"})
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


MSG = [{"role": "user", "content": "Is this real?"}]


class TestOpenAICompatible(unittest.TestCase):
    def setUp(self):
        os.environ["PCS_TEST_KEY"] = "test-key"
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def backend(self, srv, **kw):
        return OpenAICompatible("m", base_url=srv.url, api_key_env="PCS_TEST_KEY", backoff=0.0, **kw)

    def test_request_and_reply(self):
        srv = FakeServer()
        b = self.backend(srv, temperature=1.0, max_tokens=96, extra={"reasoning": {"enabled": False}})
        r = b.complete(MSG)
        srv.close()
        self.assertTrue(r.text.startswith("<label>Real</label>"))
        self.assertAlmostEqual(r.cost, 0.01)
        body = srv.requests[0]["body"]
        self.assertEqual((body["temperature"], body["max_tokens"], body["reasoning"]), (1.0, 96, {"enabled": False}))
        self.assertEqual(srv.requests[0]["auth"], "Bearer test-key")

    def test_no_temperature(self):
        srv = FakeServer()
        self.backend(srv, temperature=None).complete(MSG)
        srv.close()
        self.assertNotIn("temperature", srv.requests[0]["body"])

    def test_cache_and_resume(self):
        srv = FakeServer()
        path = Path(self.tmp.name) / "c.sqlite"
        b = self.backend(srv, cache=Cache(path))
        r1, r2 = b.complete(MSG, sample=0), b.complete(MSG, sample=1)
        self.assertNotEqual(r1.text, r2.text)                      # different samples are different calls
        b2 = self.backend(srv, cache=Cache(path))                  # "restart": a new process, same cache file
        r3 = b2.complete(MSG, sample=0)
        srv.close()
        self.assertEqual(len(srv.requests), 2)
        self.assertTrue(r3.cached)
        self.assertEqual(r3.text, r1.text)
        self.assertEqual(r3.cost, 0.0)

    def test_retry_then_success(self):
        srv = FakeServer([500, 429])
        r = self.backend(srv).complete(MSG)
        srv.close()
        self.assertIsNotNone(r.text)
        self.assertEqual(len(srv.requests), 3)

    def test_refusal_is_cached_and_not_retried(self):
        srv = FakeServer([403])
        b = self.backend(srv, cache=Cache(Path(self.tmp.name) / "c.sqlite"))
        r = b.complete(MSG)
        r2 = b.complete(MSG)
        srv.close()
        self.assertIsNone(r.text)
        self.assertEqual(r.error, "refused")
        self.assertTrue(r2.cached)
        self.assertEqual(len(srv.requests), 1)

    def test_fatal_errors_stop(self):
        srv = FakeServer([402])
        with self.assertRaises(FatalAPIError):
            self.backend(srv).complete(MSG)
        srv.close()
        del os.environ["PCS_TEST_KEY"]
        with self.assertRaises(FatalAPIError):
            OpenAICompatible("m", api_key_env="PCS_TEST_KEY").complete(MSG)

    def test_budget_cap(self):
        srv = FakeServer()
        b = self.backend(srv, budget=Budget(0.025))
        b.complete(MSG, 0), b.complete(MSG, 1), b.complete(MSG, 2)  # 0.03 spent: the cap is checked before a call
        with self.assertRaises(BudgetExceeded):
            b.complete(MSG, 3)
        srv.close()
        self.assertEqual(len(srv.requests), 3)

    def test_complete_many_order(self):
        srv = FakeServer()
        b = self.backend(srv, cache=Cache(Path(self.tmp.name) / "c.sqlite"))
        jobs = [([{"role": "user", "content": str(i)}], 0) for i in range(20)]
        out = b.complete_many(jobs, workers=4)
        srv.close()
        self.assertEqual(len(out), 20)
        self.assertTrue(all(r.text for r in out))
        self.assertEqual(len(srv.requests), 20)


class TestFunctionBackend(unittest.TestCase):
    def test_function_backend(self):
        b = FunctionBackend(lambda m: m[-1]["content"].upper())
        self.assertEqual(b.complete([{"role": "user", "content": "abc"}]).text, "ABC")


if __name__ == "__main__":
    unittest.main()
