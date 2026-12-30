"""Compare initial and trained drivers across several training seeds.

Example:
    python3 benchmark_seeds.py --seeds 808 42 2027 --generations 4 --population 16 --traffic 0

The held-out tracks and traffic settings stay fixed across training seeds.
This measures sensitivity to training randomness on those tracks, not
performance on new tracks or real-world driving.
"""
import argparse
import json
from statistics import mean
import sys

from apex import train


def summarize_run(run):
    """Record paired held-out results without selecting the best seed."""
    trials = []
    for trial in run["trials"]:
        trials.append({
            "route": trial["route"],
            "route_id": trial["route_id"],
            "variant": trial["variant"],
            "initial": trial["initial"],
            "champion": trial["champion"],
        })
    initial = sum(trial["initial"]["outcome"] == "Finished" for trial in trials)
    champion = sum(trial["champion"]["outcome"] == "Finished" for trial in trials)
    return {
        "seed": run["seed"],
        "initial_finished": initial,
        "champion_finished": champion,
        "finished_gain": champion - initial,
        "mean_score_gain": mean(
            trial["champion"]["score"] - trial["initial"]["score"] for trial in trials
        ),
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare every supplied training seed on the same held-out trials.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seeds", nargs="+", type=int, required=True,
                        help="at least two distinct training seeds (1–99999999)")
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--traffic", type=int, default=0)
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds requires at least two distinct integers")
    for name, values, low, high in (
        ("seeds", args.seeds, 1, 99999999),
        ("generations", [args.generations], 1, 60),
        ("population", [args.population], 16, 64),
        ("traffic", [args.traffic], 0, 8),
    ):
        if any(not low <= value <= high for value in values):
            parser.error(f"--{name} must be between {low} and {high}")

    runs = [
        summarize_run(train(args.generations, seed, args.population, traffic=args.traffic))
        for seed in args.seeds
    ]
    gains = [run["finished_gain"] for run in runs]
    report = {
        "settings": {
            "generations": args.generations,
            "population": args.population,
            "traffic": args.traffic,
            "seeds": args.seeds,
        },
        "runs": runs,
        "summary": {
            "seeds_count": len(runs),
            "trials_per_seed": len(runs[0]["trials"]),
            "mean_initial_finished": mean(run["initial_finished"] for run in runs),
            "mean_champion_finished": mean(run["champion_finished"] for run in runs),
            "mean_finished_gain": mean(gains),
            "min_finished_gain": min(gains),
            "max_finished_gain": max(gains),
            "improved_seeds": sum(gain > 0 for gain in gains),
            "tied_seeds": sum(gain == 0 for gain in gains),
            "worse_seeds": sum(gain < 0 for gain in gains),
            "mean_score_gain": mean(run["mean_score_gain"] for run in runs),
        },
        "scope": "Descriptive results on fixed held-out scenarios; not independent-track generalisation.",
    }
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
