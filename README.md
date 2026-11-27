# RobustHAR

RobustHAR trains wearable human activity recognition (HAR) models that remain reliable when auxiliary sensors—such as the gyroscope—are noisy, degraded, or unavailable. The code accompanies [*Failure-Tolerant Activity Recognition for Energy Efficient Consumer Wearable Devices*](https://doi.org/10.1109/TCE.2026.3751816), published in *IEEE Transactions on Consumer Electronics*.

![RobustHAR framework. Training mixes clean, degraded, and gyroscope-dropout data. At inference, battery level and gyroscope signal quality determine whether the model receives both sensors or accelerometer data only.](docs/assets/framework.png)
*Framework diagram from the accepted manuscript, Ullah et al., 2026.*

## Install

Use Python 3.12.

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. For GPU training, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to select your CUDA build before installing the experiment dependencies.

```sh
python -m pip install -r requirements.txt
```

## Quickstart (Benchmark Presets)

1. Follow the [dataset setup instructions](docs/experiments.md#prepare-the-datasets) to download and preprocess included benchmark datasets (such as RealWorld-HAR, PAMAP2 wrist/ankle, or WISDM).
2. Run a quick smoke check by training DeepConvLSTM on a prepared dataset for one fold and one epoch on CPU:

   ```sh
   python train.py model=deepconvlstm dataset=pamap2_dataset strategy=robust device=cpu epochs=1 limit_folds=1
   ```

3. Use the printed run path to evaluate the checkpoint under clean, noisy, and gyroscope-dropout conditions.

   ```sh
   python money_plots.py --experiment_dir "RUN_DIR"
   ```

See the [experiment guide](docs/experiments.md) for full leave-one-subject-out (LOSO) training, clean vs. robust comparisons, ablations, metrics, adaptive switching, profiling, and optional device export.

## Using your own dataset
RobustHAR is dataset-agnostic as long as your inertial measurement unit (IMU) data conforms to the repository's windowed input and configuration structure:
1. Standardize sensor streams and units: Format your recordings into consistent 3-axis accelerometer channels `(acc_x, acc_y, acc_z)` and optional 3-axis gyroscope channels `(gyr_x, gyr_y, gyr_z)` using uniform physical units and sampling rates across subjects.
2. Preserve subject/session identifiers: Keep subject or recording IDs aligned with each segmented window so evaluation splits (such as LOSO or grouped cross-validation) prevent subject leakage between training and test folds.
3. Register a dataset configuration: Create a dataset config file matching the schema used by existing presets (defining data paths, sampling frequency, window length/stride, sensor channel indices, and activity classes), then launch training with `dataset=<your_dataset>`.
4. Configure sensor dropout and fallback behavior: Verify that gyroscope channel indices and dropout masks match your sensor layout—especially when adapting to datasets with different sampling frequencies, noise floors, or accelerometer-only recordings.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the article. The [MIT License](LICENSE) covers the repository code. Dataset terms come from their respective providers.
