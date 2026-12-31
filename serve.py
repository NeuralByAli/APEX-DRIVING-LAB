"""Run the local Apex dashboard with Python 3.10 or later."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from apex import EDGE, WEIGHTS, evaluate, track, train


class Dashboard(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ("/api/train", "/api/replay"):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 20_000:
                raise ValueError("Invalid request size.")
            data = request_json(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            traffic = integer(data, "traffic", 0, 8)
            if self.path == "/api/train":
                result = train(integer(data, "generations", 1, 60),
                               integer(data, "seed", 1, 99999999),
                               integer(data, "population", 16, 64), traffic=traffic)
            else:
                weights = data.get("weights")
                if not isinstance(weights, list) or len(weights) != WEIGHTS or any(
                    type(weight) not in (int, float) or not -5 <= weight <= 5 for weight in weights
                ):
                    raise ValueError("Invalid driver weights.")
                route = integer(data, "route", 0, 2)
                variant = integer(data, "variant", 2001, 2002)
                result = evaluate(weights, route, variant, traffic, replay=True)
                result.update(edge=EDGE, path=[[p.x, p.y] for p in track(route, variant)[::4]])
        except ValueError as exc:
            self.respond({"error": str(exc)}, 400)
        else:
            self.respond(result)

    def respond(self, result, status=200):
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def request_json(body):
    """Reject ambiguous keys and excessively nested dashboard payloads."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key.")
            result[key] = value
        return result

    try:
        data = json.loads(body, object_pairs_hook=unique_object)
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep.") from exc

    # Iterative traversal avoids recursing through untrusted JSON. Ordinary
    # dashboard requests need only an object and, for replay, a weights list.
    pending = [(data, 1)]
    while pending:
        value, depth = pending.pop()
        if isinstance(value, (dict, list)):
            if depth > 32:
                raise ValueError("JSON nesting is too deep.")
            children = value.values() if isinstance(value, dict) else value
            pending.extend((child, depth + 1) for child in children)
    return data


def integer(data, name, low, high):
    value = data.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=3000, type=int)
    args = parser.parse_args()
    handler = partial(Dashboard, directory=Path(__file__).with_name("web"))
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Apex is listening on port {server.server_port}", flush=True)
        server.serve_forever()
