# RobustHAR

RobustHAR trains wearable activity recognition models that can keep classifying from accelerometer data when the gyroscope is unavailable. The code accompanies [*Failure-Tolerant Activity Recognition for Energy Efficient Consumer Wearable Devices*](https://doi.org/10.1109/TCE.2026.3751816), published in *IEEE Transactions on Consumer Electronics*.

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

## Run an experiment

1. Use the [dataset setup instructions](docs/experiments.md#prepare-the-datasets) to download and preprocess RealWorld-HAR, PAMAP2 wrist or ankle, or WISDM.
2. For a quick check after preparing PAMAP2 wrist data, train DeepConvLSTM for one fold and one epoch on CPU.

   ```sh
   python train.py model=deepconvlstm dataset=pamap2_dataset strategy=robust device=cpu epochs=1 limit_folds=1
   ```

3. Use the printed run path to evaluate the checkpoint under clean, noisy, and gyroscope-dropout conditions.

   ```sh
   python money_plots.py --experiment_dir "RUN_DIR"
   ```

The [experiment guide](docs/experiments.md) covers full leave-one-subject-out training, clean and robust comparisons, ablations, metrics, adaptive switching, profiling, and optional device export.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the article. The [MIT License](LICENSE) covers the repository code. Dataset terms come from their respective providers.
