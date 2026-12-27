"""HTTP contract tests for the local dashboard (python -m unittest test_api)."""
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


class DashboardAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use the documented entry point with an OS-assigned port so tests
        # can run without an existing server or a fixed port.
        root = Path(__file__).resolve().parent
        cls.server = subprocess.Popen(
            [sys.executable, str(root / "serve.py"), "--port", "0"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        cls.addClassCleanup(cls.stop_server)
        ready = Queue()
        Thread(target=lambda: ready.put(cls.server.stdout.readline()), daemon=True).start()
        try:
            line = ready.get(timeout=15)
        except Empty as exc:
            raise RuntimeError("Dashboard did not start within 15 seconds.") from exc
        prefix = "Apex is listening on port "
        if not line.startswith(prefix):
            raise RuntimeError("Dashboard did not report its listening port.")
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

    def request(self, method, path, body=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=20)) as conn:
            conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()

    def post(self, path, data):
        return self.request("POST", path, json.dumps(data).encode("utf-8"))

    def assert_json_error(self, response, message):
        status, content_type, body = response
        self.assertEqual(status, 400)
        self.assertEqual(content_type, "application/json")
        self.assertIn(message, json.loads(body)["error"])

    def config(self):
        return {"generations": 1, "seed": 808, "population": 16, "traffic": 0}

    def test_dashboard_and_unknown_endpoint(self):
        status, content_type, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", content_type)
        self.assertIn(b"Apex Driving Lab", body)
        self.assertEqual(self.post("/api/unknown", {})[0], 404)

    def test_invalid_request_bodies(self):
        for path in ("/api/train", "/api/replay"):
            for body, message in [
                (b"", "Invalid request size"),
                (b" " * 20_001, "Invalid request size"),
                (b"[]", "Expected a JSON object"),
                (b"{", "Expecting"),
            ]:
                with self.subTest(path=path, size=len(body), message=message):
                    self.assert_json_error(self.request("POST", path, body), message)

    def test_invalid_training_parameters(self):
        bounds = {"generations": (0, 61), "seed": (0, 100_000_000),
                  "population": (15, 65), "traffic": (-1, 9)}
        for field, (low, high) in bounds.items():
            for value in (low, high, True, 1.5, "2", None):
                with self.subTest(field=field, value=value):
                    self.assert_json_error(self.post("/api/train", {**self.config(), field: value}),
                                           f"{field} must be an integer")
            with self.subTest(field=field, missing=True):
                data = self.config()
                del data[field]
                self.assert_json_error(self.post("/api/train", data), f"{field} must be an integer")

    def test_invalid_replay_weights(self):
        base = {"route": 0, "variant": 2001, "traffic": 0}
        cases = {"null": None, "empty": [], "wrong length": [0] * (WEIGHTS + 1)}
        for value in (True, "0", 5.01, -5.01, float("nan"), float("inf")):
            cases[f"invalid value {value!r}"] = [0] * (WEIGHTS - 1) + [value]
        for case, weights in cases.items():
            with self.subTest(case=case):
                self.assert_json_error(self.post("/api/replay", {**base, "weights": weights}),
                                       "Invalid driver weights")

    def test_invalid_replay_parameters(self):
        base = {"route": 0, "variant": 2001, "traffic": 0, "weights": [0] * WEIGHTS}
        for field, invalid in (("route", (-1, 3, True)), ("variant", (2000, 2003, "2001")),
                               ("traffic", (-1, 9, False))):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    self.assert_json_error(self.post("/api/replay", {**base, field: value}),
                                           f"{field} must be an integer")

    def test_training_results_can_be_replayed_through_http(self):
        status, content_type, body = self.post("/api/train", self.config())
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "application/json")
        run = json.loads(body)
        self.assertEqual(len(run["trials"]), 6)
        for trial in run["trials"]:
            for driver in ("initial", "champion"):
                with self.subTest(route=trial["route_id"], variant=trial["variant"], driver=driver):
                    status, content_type, body = self.post("/api/replay", {
                        "route": trial["route_id"], "variant": trial["variant"],
                        "traffic": run["traffic"], "weights": run[driver]["weights"],
                    })
                    self.assertEqual(status, 200)
                    self.assertEqual(content_type, "application/json")
                    replay = json.loads(body)
                    for key in ("outcome", "progress", "seconds", "score"):
                        self.assertEqual(replay[key], trial[driver][key])
                    self.assertTrue(replay["frames"])
                    self.assertTrue(replay["path"])
                    self.assertGreater(replay["edge"], 0)


if __name__ == "__main__":
    unittest.main()
