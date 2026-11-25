"""Report subject-averaged per-class F1 from a checkpoint evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def extract_perclass_subject_averaged(data, classes):
    subject_metrics = data.get("per_subject_condition_metrics")
    if not subject_metrics:
        raise ValueError("The evaluation has no per-subject metrics. Recompute with money_plots.py.")

    conditions = list(next(iter(subject_metrics.values())))
    results = {}
    for condition in conditions:
        scores = [
            metrics.get(condition, {}).get("f1_per_class", [])
            for metrics in subject_metrics.values()
        ]
        if any(len(row) != len(classes) for row in scores):
            raise ValueError(
                "Per-class scores do not match the dataset classes. Check --dataset-config "
                "and regenerate the evaluation with money_plots.py --force_recompute."
            )
        percentages = np.asarray(scores) * 100
        means = percentages.mean(axis=0)
        deviations = percentages.std(axis=0)
        results[condition] = {
            label: {"mean_f1": round(float(mean), 1), "std_f1": round(float(std), 1)}
            for label, mean, std in zip(classes, means, deviations)
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="evaluation_results.json from money_plots.py")
    parser.add_argument("--dataset-config", type=Path, default=Path("conf/dataset/har_dataset.yaml"))
    parser.add_argument("--output", type=Path, help="Defaults to perclass_results.json beside the input")
    args = parser.parse_args()

    config = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    try:
        report = extract_perclass_subject_averaged(evaluation, config["classes"])
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output or args.evaluation.with_name("perclass_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for condition, metrics in report.items():
        print(condition)
        for label, scores in metrics.items():
            print(f"  {label:<16} {scores['mean_f1']:>5.1f}% (SD {scores['std_f1']:.1f})")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
