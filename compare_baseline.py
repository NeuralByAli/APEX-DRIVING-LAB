"""Compare evolved APEX drivers with a fixed lane-following baseline.

Example:
    python3 compare_baseline.py --seed 808 --generations 4 --population 16 --traffic 0 > comparison.json

This is a simulator-only comparison, not a real-world driving controller.
The baseline coefficients are fixed, not fitted to the held-out trials.
It ignores traffic proximity; traffic runs expose this limitation.
"""
import argparse
import json

from apex import WEIGHTS, evaluate, train


def baseline_weights():
    """Encode a fixed feedback controller using existing direct input weights.

    Hidden-layer weights are zero. Steering reacts to lane offset, heading
    error and near curvature. Pedal applies feedback to normalized speed.
    Coefficients are fixed illustrative values; no held-out fitting.
    """
    weights = [0.0] * WEIGHTS
    weights[89] = -0.5  # offset / 30
    weights[90] = -0.8  # heading * 2.5
    weights[91] = 0.52  # near curvature
    weights[113] = -1.0  # (speed - 80) / 60
    return weights


def summarize(trials, driver):
    records = [trial[driver] for trial in trials]
    return {
        "completed": sum(result["outcome"] == "Finished" for result in records),
        "collisions": sum(result["outcome"] == "Collision" for result in records),
        "total_trials": len(records),
        "mean_progress": sum(result["progress"] for result in records) / len(records),
        "mean_score": sum(result["score"] for result in records) / len(records),
    }


def compare(seed, generations, population, traffic):
    run = train(generations, seed, population, traffic=traffic)
    weights = baseline_weights()
    trials = [
        {
            **trial,
            "baseline": evaluate(weights, trial["route_id"], trial["variant"], traffic),
        }
        for trial in run["trials"]
    ]
    return {
        "configuration": {
            "seed": seed, "generations": generations,
            "population": population, "traffic": traffic,
        },
        "baseline": {
            "description": "Fixed lane and heading feedback, near curvature and speed feedback; no traffic avoidance.",
            "weights": weights,
        },
        "initial": run["initial"],
        "champion": run["champion"],
        "trials": trials,
        "summary": {
            driver: summarize(trials, driver)
            for driver in ("baseline", "initial", "champion")
        },
    }


def bounded_integer(low, high):
    def parse(value):
        try:
            result = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} to {high}") from None
        if not low <= result <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} to {high}")
        return result
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=bounded_integer(1, 99999999), default=808)
    parser.add_argument("--generations", type=bounded_integer(1, 60), default=4)
    parser.add_argument("--population", type=bounded_integer(16, 64), default=16)
    parser.add_argument("--traffic", type=bounded_integer(0, 8), default=0)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
