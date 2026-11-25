# Experiment guide

Install the [required dependencies](../README.md#install) before using this guide. Run the commands from the repository root, except where the dataset setup steps change directories.

## Prepare the datasets

Download the datasets from the original providers and follow their citation and usage terms. Each preprocessing pipeline generates `X.npy` with shape `(windows, 250, 6)`, `y.npy` with integer class IDs, and `subject_index.json` with half-open ranges for each subject. Channels are ordered as accelerometer XYZ and gyroscope XYZ. Use the directory names as written on case-sensitive systems.

| Dataset | Hydra option | Raw files to place |
| --- | --- | --- |
| [RealWorld-HAR 2016][rwhar] | `har_dataset` | `dataset/RWHAR/raw_all/proband1/data/` through `proband15/data/`. Keep the sensor recording ZIPs in each `data/` folder. |
| [PAMAP2][pamap2], wrist | `pamap2_dataset` | `subject101.dat` through `subject108.dat` from the `Protocol` directory in `dataset/PAMAP2/raw/`. |
| [PAMAP2][pamap2], ankle | `pamap2_ankle_dataset` | The same `.dat` files as for the wrist. |
| [WISDM 2019][wisdm], watch | `wisdm_dataset` | The extracted `raw/watch/accel/` and `raw/watch/gyro/` directories under `dataset/WISDM/`. Extract the inner dataset archive if the download contains one. |

Run each pair of commands for the dataset you want to use. The PAMAP2 ankle commands are optional for wrist-only experiments.

```sh
cd dataset/RWHAR
python get_acc_gyr_csvs.py
python preprocess.py
cd ../..
```

```sh
cd dataset/PAMAP2
python get_acc_gyr_csvs.py
python preprocess.py
python get_ankle_csvs.py
python preprocess_ankle.py
cd ../..
```

```sh
cd dataset/WISDM
python get_acc_gyr_csvs.py
python preprocess.py
cd ../..
```

All pipelines produce 250-sample windows with a 100-sample stride. RealWorld-HAR interpolates both streams onto a 50 Hz time grid, yielding 5-second windows with a 2-second stride. The PAMAP2 and WISDM scripts trim the streams to the common time range and pair samples by index at their native sampling intervals. Their window duration therefore differs from the 5-second protocol described in the paper. WISDM selects the first 30 subjects by ID and the 10 activities in [its preprocessing config](../dataset/WISDM/preprocess_config.yaml).

## Train

Start with one epoch and one fold after preparing PAMAP2 wrist data.

```sh
python train.py model=deepconvlstm dataset=pamap2_dataset strategy=robust device=cpu epochs=1 limit_folds=1
```

For a full experiment, omit `limit_folds`. In each leave-one-subject-out (LOSO) fold, a second subject serves as validation, and normalization statistics come from the training subjects. The training strategy `clean` uses unmodified windows. The `robust` strategy samples clean, degraded, and gyroscope-dropout windows with probabilities 0.4, 0.3, and 0.3.

```sh
python train.py dataset=har_dataset model=mobilevit strategy=clean lr=0.001 aux_weight=0.4
python train.py dataset=har_dataset model=mobilevit strategy=robust lr=0.001 aux_weight=0.4
```

For the other models, use `model=deepconvlstm` or `model=mobilehart` and omit `aux_weight`. Choose another dataset using the Hydra options above. The examples use the manuscript's stated learning rate and MobileViT auxiliary loss weight. The source configuration also supports other settings through Hydra overrides. The remaining manuscript settings are `epochs=50`, `batch_size=32`, `patience=20`, and `weight_decay=0.0001`.

Use `model=mobilevit` for the PAMAP2 wrist/ankle comparison. For RealWorld-HAR ablations, choose `strategy=modality_dropout_10`, `modality_dropout_30`, `modality_dropout_50`, or `signal_degradation_30`. Set `device=cpu` to force CPU execution. The default device is CUDA when available.

To run the included grid search on a subject-wise train/validation split, use `python train.py -m model=mobilevit dataset=har_dataset hparams_search=grid`.

For the optional Optuna search, install the Hydra sweeper and its SQLite-compatible dependencies. Then choose `hparams_search=optuna`.

```sh
python -m pip install -r requirements.txt "hydra-optuna-sweeper==1.3.0" "SQLAlchemy>=1.4,<2" "alembic>=1.13,<1.14"
python train.py -m model=mobilevit dataset=har_dataset hparams_search=optuna
```

Training prints the run directory under `results/<dataset>/<strategy>/`. It writes checkpoint weights, resolved configuration files, and fold metrics there. Continue an interrupted run with `python train.py resume_dir=RUN_DIR`, replacing `RUN_DIR` with the printed path.

## Evaluate and plot

Replace `RUN_DIR` with a completed training run directory. Evaluate both clean-trained and robust-trained checkpoints under clean, noisy, and gyroscope-dropout conditions. The plotting command also evaluates a range of noise levels.

Training and checkpoint evaluation apply the corruption transforms to normalized model inputs. The resulting noise levels are on that input scale. The switching simulator injects gyroscope bursts before normalization because the control policy reads the raw gyroscope variance.

```sh
python money_plots.py --experiment_dir "RUN_DIR"
python -m analysis.extract_perclass_metrics "RUN_DIR/money_plots/evaluation_results.json"
python -m analysis.extract_all_results --results-dir results
```

Use `--data_dir` on `money_plots.py` if the dataset has moved, and `--force_recompute` after changing the evaluation settings. Use `--skip_tsne` to save the metrics and other figures without calculating t-SNE. Use `--plot_only` to redraw figures from cached metrics using the saved model configuration, even if the dataset and checkpoints have moved. For per-class reports on WISDM, pass `--dataset-config conf/dataset/wisdm_dataset.yaml`.

For the adaptive gyroscope experiment, evaluate a robust MobileViT run on RealWorld-HAR first. The simulator selects the evaluated subject closest to the run's mean clean accuracy. Pass `--subject` to choose a specific trained fold.

```sh
python -m analysis.simulate_switching "RUN_DIR"
python -m analysis.plot_switching "RUN_DIR/switching_simulation/switching_results.json"
```

The simulation reports battery-aware and signal-quality switching. Its IMU current and savings are estimates based on the configured sensor currents. The simulation clock counts one 5-second interval per decision, including when the source windows overlap. Full sensing uses the observed signal, including any injected noise. Fallback masks the normalized gyroscope channels, consistent with the training transform. Switching metrics can vary with the preprocessing and simulator version.

## Profile and export

Run `python -m analysis.inference_profiling` for a local **PyTorch CPU** benchmark. Install `ultralytics-thop` separately for estimated multiply-accumulate counts (MACs) on supported layers. `python -m analysis.model_stats` also reports parameter and MAC counts, including both MobileHART variants. This benchmark writes `results/inference_profiling.json`.

In a [LiteRT Torch supported environment][litert], install `litert-torch` for optional TensorFlow Lite export. Substitute the checkpoint filename from the run. The default input shape is a batch of one 250-sample window with six channels for the manuscript models. The script checks the exported model with a CPU inference and compares its logits with PyTorch before saving it.

```sh
python convert_to_tflite.py --model-config "RUN_DIR/model_config.yaml" --checkpoint "RUN_DIR/CHECKPOINT.pt" --output "RUN_DIR/model.tflite"
```

For DeepConvLSTM on Windows, install [onnx2tf][onnx2tf] and append `--method onnx2tf`. This path was verified with onnx2tf 2.6.9. MobileViT and MobileHART hit operator layout errors with that converter on Windows.

For device latency, benchmark the exported flatbuffer on a CPU with the [LiteRT benchmark tool][benchmark]. Device and runtime settings affect the measurements.

## Run outputs

| File | Contents |
| --- | --- |
| `train_config.yaml`, `model_config.yaml` | Resolved dataset, model, and training settings |
| `best_model_<subject>.pt` | Weights selected on the validation subject for the fold |
| `results.json` | Fold history and metrics from training, plus the aggregate across completed folds |
| `money_plots/evaluation_results.json` | Checkpoint evaluations by condition, noise sweep, and per-subject scores |
| `switching_simulation/switching_results.json` | Simulated per-window decisions, switching statistics, and estimated IMU current |

The commands above generate these files in your local experiment directory.

## Troubleshooting

- **Missing dataset.** Run preprocessing in the dataset subdirectory, then return to the repository root. Check the case of the path or supply `data_dir=PATH` to Hydra. For paths with spaces or special characters, pass a quoted value such as `'data_dir="research data/processed_acc_gyr"'`.
- **Class-count mismatch.** Keep the class order in the preprocessing configuration and the Hydra dataset configuration aligned. WISDM defaults to ten classes. If you change the class set, also set `model.nb_classes` to its size.
- **Resume a partial run.** Use `resume_dir=RUN_DIR` to skip completed folds. An interrupted fold starts again from its beginning.
- **Platform or seed differences.** Metric values can vary with dataset versions, library versions, and hardware.

[rwhar]: https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/
[pamap2]: https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
[wisdm]: https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset
[litert]: https://github.com/google-ai-edge/litert-torch
[onnx2tf]: https://github.com/PINTO0309/onnx2tf
[benchmark]: https://ai.google.dev/edge/litert/models/measurement
