"""
inference_profiling.py

Profiles inference latency, memory usage, model size, and parameter count
for all model architectures used in the paper.

Uses Hydra configs for model instantiation to maintain consistency with
the existing codebase.

Usage:
    python analysis/inference_profiling.py
"""

import argparse
import os
import sys
import json
import time
import torch
import numpy as np
from omegaconf import OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.models.factory import create_model


# Model configurations (matching conf/model/*.yaml)
MODEL_CONFIGS = {
    "DeepConvLSTM": {
        "name": "deepconvlstm",
        "nb_channels": 6,
        "nb_classes": 8,
        "window_size": 250,
        "conv_kernels": 64,
        "conv_kernel_size": 5,
        "lstm_units": 128,
        "lstm_layers": 2,
        "dropout": 0.5,
    },
    "MobileViT": {
        "name": "mobilevit",
        "use_aux_head": True,
        "window_size": 250,
        "nb_channels": 6,
        "nb_classes": 8,
        "dims": [16, 32, 64, 128],
        "num_transformer_layers": [1, 2],
        "patch_size": 2,
        "num_heads": 2,
        "dropout": 0.3,
    },
    "MobileHART": {
        "name": "mobilehart",
        "variant": "XS",
        "nb_classes": 8,
        "dropout": 0.3,
        "mlp_head_units": [1024],
        "use_aux_head": False,
    },
}

# Profiling parameters
BATCH_SIZE = 1
WINDOW_SIZE = 250
NB_CHANNELS = 6
WARMUP_RUNS = 50
BENCHMARK_RUNS = 200
DEVICE = "cpu"


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size_mb(model):
    """Get model size in MB from its serialized weights."""
    from io import BytesIO

    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / (1024 * 1024)


def estimate_macs(model, input_tensor):
    """Estimate MACs using thop if available, otherwise return None."""
    try:
        from thop import profile as thop_profile
        macs, _ = thop_profile(model, inputs=(input_tensor,), verbose=False)
        return macs
    except ImportError:
        print("  [INFO] 'thop' not installed. Skipping MACs estimation.")
        print("         Install with: pip install ultralytics-thop")
        return None
    except Exception as e:
        print(f"  [WARN] MACs estimation failed: {e}")
        return None


def profile_model(model_name, config):
    """Profile a single model for latency, memory, size, etc."""
    print(f"\n{'─' * 60}")
    print(f"Profiling: {model_name}")
    print(f"{'─' * 60}")

    # Create model
    cfg = OmegaConf.create(config)
    model = create_model(config["name"], cfg)
    model.eval()
    model.to(DEVICE)

    # All models accept (B, window_size, channels)
    dummy_input = torch.randn(BATCH_SIZE, WINDOW_SIZE, NB_CHANNELS).to(DEVICE)

    # Parameter count
    total_params, trainable_params = count_parameters(model)
    print(f"  Parameters (total):     {total_params:>12,}")
    print(f"  Parameters (trainable): {trainable_params:>12,}")

    # Model size
    model_size = get_model_size_mb(model)
    print(f"  Model size:             {model_size:>12.2f} MB")

    macs = estimate_macs(model, dummy_input)
    if macs is not None:
        print(f"  Estimated MACs:         {macs / 1e6:>12.2f} M")

    # Inference latency profiling
    print(f"\n  Running {WARMUP_RUNS} warmup + {BENCHMARK_RUNS} benchmark iterations...")

    with torch.no_grad():
        # Warmup
        for _ in range(WARMUP_RUNS):
            _ = model(dummy_input)

        # Benchmark
        latencies = []
        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()
            _ = model(dummy_input)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # ms

    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    std_lat = np.std(latencies)
    p50_lat = np.percentile(latencies, 50)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)

    print(f"  Latency (mean ± std):   {mean_lat:>8.2f} ± {std_lat:.2f} ms")
    print(f"  Latency (p50):          {p50_lat:>8.2f} ms")
    print(f"  Latency (p95):          {p95_lat:>8.2f} ms")
    print(f"  Latency (p99):          {p99_lat:>8.2f} ms")
    print(f"  Throughput:             {1000/mean_lat:>8.1f} windows/sec")

    results = {
        "model_name": model_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": round(model_size, 2),
        "macs": macs,
        "latency_mean_ms": round(mean_lat, 2),
        "latency_std_ms": round(std_lat, 2),
        "latency_p50_ms": round(p50_lat, 2),
        "latency_p95_ms": round(p95_lat, 2),
        "latency_p99_ms": round(p99_lat, 2),
        "throughput_wps": round(1000 / mean_lat, 1),
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "window_size": WINDOW_SIZE,
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark the three paper models on the PyTorch CPU backend")
    parser.add_argument("--output", default=os.path.join(REPO_ROOT, "results", "inference_profiling.json"))
    args = parser.parse_args()

    print("=" * 60)
    print("INFERENCE PROFILING — RobustHAR Models")
    print(f"Device: {DEVICE}")
    print(f"Input shape: ({BATCH_SIZE}, {WINDOW_SIZE}, {NB_CHANNELS})")
    print(f"Warmup: {WARMUP_RUNS}, Benchmark: {BENCHMARK_RUNS}")
    print("=" * 60)

    all_results = {
        model_name: profile_model(model_name, config)
        for model_name, config in MODEL_CONFIGS.items()
    }

    # Save results
    output_path = args.output
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print(f"\n{'=' * 80}")
    print("SUMMARY TABLE")
    print(f"{'=' * 80}")
    print(f"{'Model':<18} {'Params':>10} {'Size (MB)':>10} {'Latency (ms)':>14} {'Throughput':>12}")
    print(f"{'─' * 64}")

    for name, r in all_results.items():
        params_str = f"{r['total_params']/1e3:.0f}K" if r['total_params'] < 1e6 else f"{r['total_params']/1e6:.1f}M"
        print(f"{name:<18} {params_str:>10} {r['model_size_mb']:>10.2f} {r['latency_mean_ms']:>8.2f} ± {r['latency_std_ms']:<4.2f} {r['throughput_wps']:>10.1f}/s")

    # Print LaTeX row
    print(f"\n% LaTeX table rows:")
    for name, r in all_results.items():
        params_str = f"{r['total_params']/1e3:.0f}K" if r['total_params'] < 1e6 else f"{r['total_params']/1e6:.1f}M"
        macs_str = f"{r['macs']/1e6:.1f}M" if r['macs'] and r['macs'] < 1e9 else (f"{r['macs']/1e9:.1f}G" if r['macs'] else "---")
        print(f"% {name} & {params_str} & {r['model_size_mb']:.2f} & {macs_str} & {r['latency_mean_ms']:.2f} \\pm {r['latency_std_ms']:.2f} \\\\")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
