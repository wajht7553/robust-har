import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from hydra import initialize, compose
from omegaconf import OmegaConf
from src.models.factory import create_model

def convert_with_litert_torch(model, dummy_input, output_path):
    """
    Convert using the optional LiteRT Torch package.
    """
    try:
        import litert_torch
    except ImportError:
        print("Install litert-torch in a supported environment to use this backend.")
        return False

    print("\n[INFO] Converting directly to TFLite using LiteRT Torch...")
    try:
        edge_model = litert_torch.convert(model, (dummy_input,))
        edge_model.export(output_path)
        return True
    except Exception as e:
        print(f"[ERROR] LiteRT Torch conversion failed: {e}")
        return False

def convert_with_onnx2tf(model, dummy_input, output_path):
    """Convert a fixed-shape ONNX model using the optional onnx2tf package."""
    with tempfile.TemporaryDirectory(prefix="robusthar-export-") as work:
        onnx_path = Path(work) / "model.onnx"
        converted = Path(work) / "converted"
        try:
            torch.onnx.export(
                model,
                dummy_input,
                onnx_path,
                opset_version=18,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "onnx2tf", "-i", str(onnx_path),
                 "-o", str(converted), "-kat", "input"],
                check=True,
            )
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"[ERROR] ONNX-to-TFLite conversion failed: {exc}")
            return False

        candidates = sorted(converted.glob("*_float32.tflite"))
        if len(candidates) != 1:
            print(f"[ERROR] Expected one Float32 TFLite output, found {len(candidates)}.")
            return False
        shutil.copy2(candidates[0], output_path)
        return True


def validate_tflite(path, inputs, expected):
    """Check the model input layout and compare CPU logits before publishing the file."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_content=path.read_bytes(), num_threads=1)
    interpreter.allocate_tensors()
    input_info, = interpreter.get_input_details()
    output_info, = interpreter.get_output_details()
    interpreter.set_tensor(input_info["index"], inputs)
    interpreter.invoke()
    actual = interpreter.get_tensor(output_info["index"])
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)


def main():
    parser = argparse.ArgumentParser(description="Export a RobustHAR checkpoint to TFLite")
    parser.add_argument("--checkpoint", required=True)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-config", help="Path to the run's model_config.yaml")
    model.add_argument("--model_name", help="Hydra model configuration to use for a default architecture")
    parser.add_argument("--output", type=Path, default=Path("model.tflite"))
    parser.add_argument("--input_shape", type=int, nargs=3, default=None,
                        metavar=("BATCH", "WINDOW", "CHANNELS"))
    parser.add_argument("--method", choices=["litert-torch", "onnx2tf"], default="litert-torch")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".tflite":
        parser.error("--output must end in .tflite")

    if args.model_config:
        config = OmegaConf.load(args.model_config)
    else:
        with initialize(version_base=None, config_path="conf"):
            config = compose(config_name="config", overrides=[f"model={args.model_name}"]).model

    model = create_model(config.name, config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    elif "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    channels = config.get("nb_channels", config.get("channels", config.get("input_dim", 6)))
    shape = tuple(args.input_shape or (1, 250, channels))
    dummy_input = torch.randn(shape)
    with torch.inference_mode():
        logits = model(dummy_input)
    print(f"Validated input {shape} and output {tuple(logits.shape)}")

    convert = convert_with_litert_torch if args.method == "litert-torch" else convert_with_onnx2tf
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="robusthar-", dir=args.output.parent) as directory:
        candidate = Path(directory) / "model.tflite"
        if not convert(model, dummy_input, str(candidate)):
            raise SystemExit(1)
        try:
            validate_tflite(candidate, dummy_input.numpy(), logits.numpy())
        except (ImportError, RuntimeError, ValueError, AssertionError) as exc:
            parser.exit(1, f"TFLite CPU validation failed for {config.name}: {exc}\n")
        candidate.replace(args.output)
    print(f"Saved validated TFLite model to {args.output}")


if __name__ == "__main__":
    main()
