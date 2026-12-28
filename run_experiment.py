"""Run a reproducible APEX experiment without opening the dashboard.

Example:
    python3 run_experiment.py --seed 808 --generations 4 --population 16 --traffic 0 > run.json

The JSON output uses the same schema as the dashboard's /api/train response,
including both driver weight vectors, training history and held-out trials.
"""
import argparse
import json
import sys

from apex import train


def bounded_integer(low, high):
    """Build an argparse converter matching the dashboard's input limits."""
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"expected an integer from {low} to {high}"
            ) from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} to {high}")
        return value
    return parse


def main():
    parser = argparse.ArgumentParser(
        description="Run one APEX training experiment and write its results as JSON to stdout.",
        epilog="Redirect stdout to a file to keep the complete experiment for later analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=bounded_integer(1, 99999999), default=808, help="random seed (1–99999999)")
    parser.add_argument("--generations", type=bounded_integer(1, 60), default=4, help="number of generations (1–60)")
    parser.add_argument("--population", type=bounded_integer(16, 64), default=16, help="drivers per generation (16–64)")
    parser.add_argument("--traffic", type=bounded_integer(0, 8), default=0, help="traffic vehicles per trial (0–8)")
    args = parser.parse_args()
    result = train(args.generations, args.seed, args.population, traffic=args.traffic)
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
