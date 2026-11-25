"""
plot_switching.py

Reads simulation results from switching_results.json and generates
the multi-panel switching timeline figure.

Usage:
    python -m analysis.plot_switching RESULTS_JSON [--output FIGURE]
"""

from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches


def plot_switching_timeline(data, output_path):
    """
    Multi-panel switching timeline figure.
    Panel 1: Activity ground truth
    Panel 2: Sensor mode for each scenario
    Panel 3: Rolling accuracy for each scenario
    """
    try:
        import seaborn as sns
        sns.set_style("whitegrid")
        sns.set_context("paper", font_scale=2)
    except ImportError:
        pass

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "figure.dpi": 600,
    })

    config = data["config"]
    scenarios = data["scenarios"]
    class_names = config["class_names"]
    window_dur = config["window_duration_sec"]

    scenario_list = list(scenarios.values())
    n_scenarios = len(scenario_list)

    ref = scenario_list[0]["raw"]
    targets = np.array(ref["targets"])
    n_windows = len(targets)
    time_min = np.arange(n_windows) * window_dur / 60.0

    n_classes = len(class_names)
    activity_colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    fig = plt.figure(figsize=(12, 7))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.2, 1.5], hspace=0.15)

    # -- Panel 1: Activity Ground Truth --
    ax1 = fig.add_subplot(gs[0])
    for i in range(n_windows - 1):
        ax1.axvspan(time_min[i], time_min[i + 1],
                    color=activity_colors[targets[i]], alpha=0.85)

    patches = [mpatches.Patch(color=activity_colors[c], label=class_names[c])
               for c in range(n_classes)]
    ax1.legend(handles=patches, loc="upper center", ncol=4, fontsize=12,
               framealpha=0.9, bbox_to_anchor=(0.5, 1.35))
    ax1.set_ylabel("Activity", fontweight="bold", fontsize=14)
    ax1.set_yticks([])
    ax1.set_xlim(time_min[0], time_min[-1])
    ax1.tick_params(labelbottom=False)

    # -- Panel 2: Sensor Mode --
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    color_full = "#43A047"      # dark green — high contrast
    color_fallback = "#4343A0"  # dark red — high contrast

    for j, (name, sc) in enumerate(scenarios.items()):
        alpha_arr = np.array(sc["raw"]["alpha"])
        # Draw contiguous blocks for efficiency and solid appearance
        i = 0
        while i < n_windows:
            mode = alpha_arr[i]
            start = i
            while i < n_windows and alpha_arr[i] == mode:
                i += 1
            color = color_full if mode == 1 else color_fallback
            ax2.barh(j, time_min[min(i, n_windows - 1)] - time_min[start],
                     left=time_min[start], height=0.6, color=color,
                     edgecolor="none", linewidth=0)




    ax2.set_yticks(range(n_scenarios))
    scenario_labels = [sc["raw"]["name"] for sc in scenarios.values()]
    ax2.set_yticklabels(scenario_labels, fontsize=12, fontweight="bold")
    ax2.set_ylabel("Mode", fontweight="bold", fontsize=14)
    ax2.set_ylim(-0.5, n_scenarios - 0.5)

    full_patch = mpatches.Patch(color=color_full, label="Full (Acc+Gyro)")
    fallback_patch = mpatches.Patch(color=color_fallback, label="Fallback (Acc only)")
    ax2.legend(handles=[full_patch, fallback_patch], loc="upper right",
               fontsize=12, framealpha=0.9)
    ax2.tick_params(labelbottom=False)

    # -- Panel 3: Rolling Accuracy --
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    rolling_w = 20
    scenario_colors = ["#2196F3", "#FF5722", "#9C27B0", "#FF9800"]

    for j, (name, sc) in enumerate(scenarios.items()):
        correct = np.array(sc["raw"]["correct_adaptive"])
        rolling_acc = np.convolve(correct, np.ones(rolling_w) / rolling_w, mode="valid") * 100
        t_rolling = time_min[:len(rolling_acc)]
        ax3.plot(t_rolling, rolling_acc, color=scenario_colors[j % len(scenario_colors)],
                 linewidth=1.5, alpha=0.85, label=name)

    full_acc = np.mean(scenario_list[0]["raw"]["correct_full"]) * 100
    ax3.axhline(full_acc, color="gray", linestyle="--", linewidth=1, alpha=0.6,
                label=f"Full mode: {full_acc:.1f}%")

    ax3.set_xlabel("Time (minutes)", fontweight="bold", fontsize=14)
    ax3.set_ylabel("Accuracy (%)", fontweight="bold", fontsize=14)
    ax3.set_ylim(0, 105)
    ax3.legend(loc="lower left", fontsize=12, framealpha=0.9)
    ax3.set_xlim(time_min[0], time_min[-1])

    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def print_summary(data):
    """Print a summary table of results."""
    print(f"\nSubject: {data['config']['subject']}")
    print(f"Duration: {data['config']['duration_min']} min ({data['config']['n_windows']} windows)")
    print(f"{'='*60}")

    for name, sc in data["scenarios"].items():
        p = sc["power"]
        s = sc["stability"]
        print(f"\n  {name}")
        print(f"  {'─'*40}")
        print(f"  Transitions:     {s['n_transitions']}")
        print(f"  Mean delta:      {s['mean_delta']:+.1f}%")
        print(f"  Full/Fallback:   {p['full_mode_pct']:.0f}% / {p['fallback_mode_pct']:.0f}%")
        print(f"  Acc (adaptive):  {p['accuracy_adaptive']:.1f}%")
        print(f"  Power savings:   {p['power_savings_pct']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Plot switching simulation results")
    parser.add_argument("results", type=Path, help="JSON produced by simulate_switching.py")
    parser.add_argument("--output", type=Path, help="Output figure path")
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    print_summary(data)
    output = args.output or args.results.with_name("switching_timeline.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_switching_timeline(data, output)


if __name__ == "__main__":
    main()
