"""Regression tests for ambiguous and deeply nested dashboard JSON."""
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import unittest

from apex import WEIGHTS


class RequestJSONTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent
        cls.server = subprocess.Popen(
            [sys.executable, str(root / "serve.py"), "--port", "0"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        cls.addClassCleanup(cls.stop_server)
        ready = Queue()
        Thread(target=lambda: ready.put(cls.server.stdout.readline()), daemon=True).start()
        try:
            line = ready.get(timeout=15)
        except Empty as exc:
            raise RuntimeError("Dashboard failed to start.") from exc
        prefix = "Apex is listening on port "
        if not line.startswith(prefix):
            raise RuntimeError("Dashboard did not report a listening port.")
        cls.port = int(line[len(prefix):])

    @classmethod
    def stop_server(cls):
        if cls.server.poll() is None:
            cls.server.terminate()
            try:
                cls.server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.server.kill()
                cls.server.wait()
        cls.server.stdout.close()

    def post(self, path, body):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=20)) as conn:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), json.loads(response.read())

    def valid_requests(self):
        return {
            "/api/train": {"generations": 1, "seed": 808, "population": 16, "traffic": 0},
            "/api/replay": {"route": 0, "variant": 2001, "traffic": 0, "weights": [0] * WEIGHTS},
        }

    def test_duplicate_keys(self):
        for path, payload in self.valid_requests().items():
            valid = json.dumps(payload)
            for suffix in (', "traffic": 1}', ', "extra": {"x": 1, "x": 2}}'):
                with self.subTest(path=path, suffix=suffix):
                    status, content_type, result = self.post(path, (valid[:-1] + suffix).encode())
                    self.assertEqual(status, 400)
                    self.assertEqual(content_type, "application/json")
                    self.assertIn("Duplicate JSON key", result["error"])

    def test_deeply_nested_json(self):
        for path, payload in self.valid_requests().items():
            for count in (32, 2000):
                body = json.dumps(payload)[:-1] + ', "extra": ' + '[' * count + '0' + ']' * count + '}'
                with self.subTest(path=path, count=count):
                    status, content_type, result = self.post(path, body.encode())
                    self.assertEqual(status, 400)
                    self.assertEqual(content_type, "application/json")
                    self.assertIn("JSON nesting is too deep", result["error"])

    def test_ordinary_requests_still_work(self):
        for path, payload in self.valid_requests().items():
            with self.subTest(path=path):
                status, content_type, result = self.post(path, json.dumps(payload).encode())
                self.assertEqual(status, 200)
                self.assertEqual(content_type, "application/json")
                self.assertIn("trials" if path == "/api/train" else "frames", result)


if __name__ == "__main__":
    unittest.main()
