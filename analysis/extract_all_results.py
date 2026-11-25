"""Summarize metrics from locally generated checkpoint evaluations."""

import argparse
import json
from pathlib import Path

import numpy as np


def extract_metrics(eval_path):
    """Extract aggregate metrics from evaluation_results.json"""
    with open(eval_path, encoding="utf-8") as f:
        data = json.load(f)

    results = {}
    condition_metrics = data.get("condition_metrics", {})

    for condition, metrics in condition_metrics.items():
        accs = metrics.get("accuracy", [])
        f1s = metrics.get("f1_macro", [])

        results[condition] = {
            "mean_accuracy": float(np.mean(accs) * 100),
            "std_accuracy": float(np.std(accs) * 100),
            "mean_f1_macro": float(np.mean(f1s) * 100),
            "std_f1_macro": float(np.std(f1s) * 100),
            "n_subjects": len(accs),
        }

    # Extract robustness curve data (noise sensitivity)
    robustness_data = data.get("robustness_data", {})
    if robustness_data:
        # Aggregate across subjects for each noise level
        noise_levels = {}
        for subject, curves in robustness_data.items():
            for point in curves:
                ns = point["noise_std"]
                if ns not in noise_levels:
                    noise_levels[ns] = []
                noise_levels[ns].append(point["accuracy"])

        results["noise_sensitivity"] = {
            str(ns): float(np.mean(accs))
            for ns, accs in sorted(noise_levels.items())
        }

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation_summary.json"))
    args = parser.parse_args()

    paths = sorted(args.results_dir.rglob("money_plots/evaluation_results.json"))
    if not paths:
        parser.error(f"No money_plots/evaluation_results.json files under {args.results_dir}")
    summary = {
        path.parent.parent.relative_to(args.results_dir).as_posix(): extract_metrics(path)
        for path in paths
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Summarized {len(summary)} runs in {args.output}")


if __name__ == "__main__":
    main()
