"""
simulate_switching.py

Runs the adaptive sensor control simulation and saves ALL raw data
to JSON for downstream plotting/analysis.

Usage:
    python -m analysis.simulate_switching RUN_DIR
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from src.models.factory import create_model
from src.data.splitter import LOSOSplitter
from src.data.dataset import HARDataset
from src.utils.common import load_model
from omegaconf import OmegaConf


# --- Configuration -----------------------------------------------------------

# IMU power (LSM6DS3 datasheet, high-performance mode)
I_ACC = 0.24    # mA
I_FULL = 1.25   # mA

GAMMA_SAVE = 25.0    # Battery threshold (%)
WINDOW_DURATION_SEC = 5.0
TRANSITION_WINDOW = 5


# --- Helper Functions --------------------------------------------------------

def load_experiment(run_dir, data_dir, subject):
    """Load a trained checkpoint and its LOSO split."""
    model_config = OmegaConf.load(run_dir / "model_config.yaml")
    train_config = OmegaConf.load(run_dir / "train_config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splitter = LOSOSplitter(data_dir or train_config.data_dir)
    n_classes = model_config.nb_classes
    classes = list(train_config.get("classes", [f"Class {i}" for i in range(n_classes)]))

    if subject is None:
        eval_path = run_dir / "money_plots" / "evaluation_results.json"
        if not eval_path.is_file():
            raise FileNotFoundError("Run money_plots.py first or specify --subject.")
        evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
        accuracy = {s: m["accuracy"] for s, m in evaluation["per_subject_metrics"].items()}
        mean_accuracy = np.mean(list(accuracy.values()))
        subject = min(accuracy, key=lambda s: abs(accuracy[s] - mean_accuracy))
    print(f"Test subject: {subject}")

    metadata = run_dir / "results.json"
    validation_subject = None
    if metadata.is_file():
        records = json.loads(metadata.read_text(encoding="utf-8")).get("subjects", {})
        validation_subject = records.get(subject, {}).get("val_subject")

    X_train, y_train, X_test, y_test = splitter.get_train_test_split(subject, validation_subject)
    mean, std = HARDataset(X_train, y_train).get_stats()
    model = create_model(model_config.name, model_config)
    load_model(model, run_dir / f"best_model_{subject}.pt", device)
    model.to(device).eval()
    return model, X_test, y_test, X_train, device, subject, mean, std, classes


def normalize_window(window, mean, std):
    return (window - mean) / std


def predict_window(model, window_normalized, device):
    with torch.no_grad():
        x = torch.tensor(window_normalized, dtype=torch.float32).unsqueeze(0).to(device)
        output = model(x)
        _, pred = torch.max(output, 1)
    return pred.item()


def compute_gyro_variance(window_raw):
    return float(np.var(window_raw[:, 3:6]))


def apply_gyro_dropout(normalized_window):
    """Mask the gyro channels in model inputs, as in robust training."""
    modified = normalized_window.copy()
    modified[:, 3:6] = 0.0
    return modified


# --- Scenarios ---------------------------------------------------------------

def simulate_battery_aware(X_test, y_test, model, device, norm_mean, norm_std):
    n = len(X_test)
    battery = np.linspace(100, 0, n)

    alpha = np.ones(n, dtype=int)
    correct_full = np.zeros(n, dtype=int)
    correct_fallback = np.zeros(n, dtype=int)
    correct_adaptive = np.zeros(n, dtype=int)

    for i in range(n):
        raw = X_test[i]
        target = y_test[i]

        norm_full = normalize_window(raw, norm_mean, norm_std)
        pred_full = predict_window(model, norm_full, device)
        correct_full[i] = int(pred_full == target)

        norm_dropout = apply_gyro_dropout(norm_full)
        pred_fallback = predict_window(model, norm_dropout, device)
        correct_fallback[i] = int(pred_fallback == target)

        alpha[i] = 0 if battery[i] < GAMMA_SAVE else 1
        pred_adaptive = pred_full if alpha[i] == 1 else pred_fallback
        correct_adaptive[i] = int(pred_adaptive == target)

    return {
        "name": "Battery-Aware",
        "alpha": alpha.tolist(),
        "battery": battery.tolist(),
        "targets": y_test.tolist(),
        "correct_full": correct_full.tolist(),
        "correct_fallback": correct_fallback.tolist(),
        "correct_adaptive": correct_adaptive.tolist(),
    }


def simulate_signal_quality(X_test, y_test, model, device, norm_mean, norm_std, tau_noise):
    n = len(X_test)
    rng = np.random.RandomState(42)

    alpha = np.ones(n, dtype=int)
    correct_full = np.zeros(n, dtype=int)
    correct_noisy_full = np.zeros(n, dtype=int)
    correct_fallback = np.zeros(n, dtype=int)
    correct_adaptive = np.zeros(n, dtype=int)
    gyro_variances = np.zeros(n)

    noise_mask = np.zeros(n, dtype=bool)
    burst_starts = rng.random(n) < 0.08
    for i in range(n):
        if burst_starts[i]:
            for j in range(min(3, n - i)):
                noise_mask[i + j] = True

    print(f"  Noise injection: {np.sum(noise_mask)}/{n} windows ({np.sum(noise_mask)/n*100:.1f}%)")

    for i in range(n):
        raw = X_test[i].copy()
        target = y_test[i]

        norm_clean = normalize_window(X_test[i], norm_mean, norm_std)
        pred_full = predict_window(model, norm_clean, device)
        correct_full[i] = int(pred_full == target)

        norm_dropout = apply_gyro_dropout(norm_clean)
        pred_fallback = predict_window(model, norm_dropout, device)
        correct_fallback[i] = int(pred_fallback == target)

        if noise_mask[i]:
            noise = rng.normal(0, 5.0, size=raw[:, 3:6].shape)
            raw[:, 3:6] += noise

        gyro_var = compute_gyro_variance(raw)
        gyro_variances[i] = gyro_var

        norm_noisy = normalize_window(raw, norm_mean, norm_std)
        pred_noisy = predict_window(model, norm_noisy, device)
        correct_noisy_full[i] = int(pred_noisy == target)

        alpha[i] = 0 if gyro_var > tau_noise else 1

        pred_adaptive = pred_noisy if alpha[i] == 1 else pred_fallback
        correct_adaptive[i] = int(pred_adaptive == target)

    return {
        "name": "Signal-Quality",
        "alpha": alpha.tolist(),
        "targets": y_test.tolist(),
        "correct_full": correct_full.tolist(),
        "correct_noisy_full": correct_noisy_full.tolist(),
        "correct_fallback": correct_fallback.tolist(),
        "correct_adaptive": correct_adaptive.tolist(),
        "gyro_variances": gyro_variances.tolist(),
        "noise_mask": noise_mask.astype(int).tolist(),
        "tau_noise": tau_noise,
    }


# --- Analysis ----------------------------------------------------------------

def compute_transition_stability(result, window_radius=TRANSITION_WINDOW):
    alpha = np.array(result["alpha"])
    correct = np.array(result["correct_adaptive"])
    n = len(alpha)

    transitions = []
    for i in range(1, n):
        if alpha[i] != alpha[i - 1]:
            direction = "full->fallback" if alpha[i] == 0 else "fallback->full"
            transitions.append({"index": i, "direction": direction})

    pre_accs, post_accs = [], []
    for t in transitions:
        idx = t["index"]
        pre_start = max(0, idx - window_radius)
        post_end = min(n, idx + window_radius)
        pre_acc = np.mean(correct[pre_start:idx]) * 100
        post_acc = np.mean(correct[idx:post_end]) * 100
        t["pre_accuracy"] = round(pre_acc, 1)
        t["post_accuracy"] = round(post_acc, 1)
        t["delta"] = round(post_acc - pre_acc, 1)
        pre_accs.append(pre_acc)
        post_accs.append(post_acc)

    return {
        "n_transitions": len(transitions),
        "mean_pre_accuracy": round(np.mean(pre_accs), 1) if pre_accs else 0,
        "mean_post_accuracy": round(np.mean(post_accs), 1) if post_accs else 0,
        "mean_delta": round(np.mean([t["delta"] for t in transitions]), 1) if transitions else 0,
        "max_delta": round(max([abs(t["delta"]) for t in transitions]), 1) if transitions else 0,
    }


def compute_power_stats(result):
    alpha = np.array(result["alpha"])
    n = len(alpha)
    n_full = int(np.sum(alpha == 1))
    n_fallback = int(np.sum(alpha == 0))

    avg_current = (n_full * I_FULL + n_fallback * I_ACC) / n
    savings = (1 - avg_current / I_FULL) * 100

    return {
        "total_windows": n,
        "total_time_min": round(n * WINDOW_DURATION_SEC / 60, 1),
        "full_mode_pct": round(n_full / n * 100, 1),
        "fallback_mode_pct": round(n_fallback / n * 100, 1),
        "avg_current_mA": round(avg_current, 3),
        "power_savings_pct": round(savings, 1),
        "accuracy_full_only": round(np.mean(result["correct_full"]) * 100, 1),
        "accuracy_fallback_only": round(np.mean(result["correct_fallback"]) * 100, 1),
        "accuracy_adaptive": round(np.mean(result["correct_adaptive"]) * 100, 1),
    }


# --- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Simulate adaptive gyroscope control")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Override the saved preprocessed data path")
    parser.add_argument("--subject", help="Select a subject with a trained checkpoint")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    args = parser.parse_args()
    output_path = args.output or args.run_dir / "switching_simulation" / "switching_results.json"

    print("=" * 60)
    print("DYNAMIC SWITCHING SIMULATION")
    print("=" * 60)

    model, X_test, y_test, X_train, device, subject, norm_mean, norm_std, classes = load_experiment(
        args.run_dir, args.data_dir, args.subject
    )
    n_windows = len(X_test)
    print(f"Test windows: {n_windows}")
    print(f"Duration: {n_windows * WINDOW_DURATION_SEC / 60:.1f} minutes")

    # Compute noise threshold
    train_gyro_vars = [compute_gyro_variance(X_train[i]) for i in range(len(X_train))]
    mean_var = np.mean(train_gyro_vars)
    std_var = np.std(train_gyro_vars)
    tau_noise = mean_var + 3 * std_var
    print(f"Noise threshold (tau_noise): {tau_noise:.4f}")

    # Sanity check
    print("\nSanity check (full-mode accuracy)...")
    full_correct = sum(
        1 for i in range(n_windows)
        if predict_window(model, normalize_window(X_test[i], norm_mean, norm_std), device) == y_test[i]
    )
    print(f"Full-mode accuracy: {full_correct/n_windows*100:.2f}%")

    # --- Run Scenarios ---
    print("\n-- Scenario A: Battery-Aware --")
    res_battery = simulate_battery_aware(X_test, y_test, model, device, norm_mean, norm_std)

    print("-- Scenario B: Signal-Quality --")
    res_signal = simulate_signal_quality(X_test, y_test, model, device, norm_mean, norm_std, tau_noise)

    scenarios = [res_battery, res_signal]

    # --- Analysis & Print ---
    summary = {
        "config": {
            "subject": subject,
            "n_windows": n_windows,
            "duration_min": round(n_windows * WINDOW_DURATION_SEC / 60, 1),
            "tau_noise": round(tau_noise, 4),
            "window_duration_sec": WINDOW_DURATION_SEC,
            "class_names": classes,
            "I_ACC_mA": I_ACC,
            "I_FULL_mA": I_FULL,
        },
        "scenarios": {},
    }

    for res in scenarios:
        name = res["name"]
        stability = compute_transition_stability(res)
        power = compute_power_stats(res)

        print(f"\n{'=' * 50}")
        print(f"  {name}")
        print(f"{'=' * 50}")
        print(f"  Transitions:          {stability['n_transitions']}")
        print(f"  Pre-switch accuracy:  {stability['mean_pre_accuracy']:.1f}%")
        print(f"  Post-switch accuracy: {stability['mean_post_accuracy']:.1f}%")
        print(f"  Mean delta accuracy:  {stability['mean_delta']:+.1f}%")
        print(f"  Max |delta| accuracy: {stability['max_delta']:.1f}%")
        print(f"  Full mode time:       {power['full_mode_pct']:.1f}%")
        print(f"  Fallback mode time:   {power['fallback_mode_pct']:.1f}%")
        print(f"  Avg current:          {power['avg_current_mA']:.3f} mA")
        print(f"  Power savings:        {power['power_savings_pct']:.1f}%")
        print(f"  Accuracy (full only): {power['accuracy_full_only']:.1f}%")
        print(f"  Accuracy (fallback):  {power['accuracy_fallback_only']:.1f}%")
        print(f"  Accuracy (adaptive):  {power['accuracy_adaptive']:.1f}%")

        if "correct_noisy_full" in res:
            naive_acc = round(np.mean(res["correct_noisy_full"]) * 100, 1)
            print(f"  Accuracy (no ctrl):   {naive_acc}% (noise hurts without switching)")
            power["accuracy_no_control"] = naive_acc

        summary["scenarios"][name] = {
            "stability": stability,
            "power": power,
            "raw": res,  # full per-window data for plotting
        }

    # --- Save ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
