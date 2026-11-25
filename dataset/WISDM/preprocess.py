"""
WISDM Dataset Preprocessor

Reads configuration from preprocess_config.yaml to determine:
  - Which activities to include
  - How many subjects to process
  - Signal parameters (rate, window size, stride)

Usage:
    cd dataset/WISDM
    python preprocess.py                        # uses preprocess_config.yaml
    python preprocess.py --config my_config.yaml  # custom config
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import yaml


# ================================================================
# CONFIG LOADING
# ================================================================

def load_config(config_path="preprocess_config.yaml"):
    """Load preprocessing config from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"Loaded config from: {config_path}")
    print(f"  Activities ({len(cfg['activities'])}): {cfg['activities']}")
    print(f"  Max subjects: {cfg.get('max_subjects', 'all')}")
    print(f"  Target rate: {cfg['target_rate']} Hz")
    print(f"  Window: {cfg['window_size_sec']}s, Stride: {cfg['stride_sec']}s")

    return cfg


# ================================================================
# UTILITY FUNCTIONS
# ================================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_csv(path):
    """
    Loads CSV with columns:
    id, attr_time, attr_x, attr_y, attr_z
    Handles nanosecond scale UNIX timestamps from WISDM.
    """
    df = pd.read_csv(path)

    t = df["attr_time"].values.astype(float)

    # WISDM uses nanoseconds (e.g. 90426708196641) -> ~50 million diff between 20Hz samples
    diffs = np.diff(t)
    if len(diffs) > 0:
        med_diff = np.median(diffs)
        if med_diff > 1e6:
            t = t / 1e9  # convert ns → s
        elif med_diff > 1.0:
            t = t / 1000.0  # convert ms → s

    data = df[["attr_x", "attr_y", "attr_z"]].values.astype(float)
    return t, data


def synchronize_streams(acc_t, acc_v, gyr_t, gyr_v):
    """
    Finds the overlapping time interval and drops readings outside of it.
    Assumes signals are ~20Hz and aligns them by truncating the longer one.
    """
    t_start = max(acc_t[0], gyr_t[0])
    t_end = min(acc_t[-1], gyr_t[-1])

    if t_end - t_start < 2.5:
        return None, None, None

    # Find the overlapping interval
    acc_mask = (acc_t >= t_start) & (acc_t <= t_end)
    gyr_mask = (gyr_t >= t_start) & (gyr_t <= t_end)

    acc_t_crop = acc_t[acc_mask]
    acc_v_crop = acc_v[acc_mask]
    gyr_t_crop = gyr_t[gyr_mask]
    gyr_v_crop = gyr_v[gyr_mask]

    # Force equal length
    n = min(len(acc_t_crop), len(gyr_t_crop))
    if n == 0:
        return None, None, None

    return acc_t_crop[:n], acc_v_crop[:n], gyr_v_crop[:n]


def make_windows(signal_array, rate, win_sec=2.0, stride_sec=1.0):
    """
    Splits signal_array (N,6) into windows.
    Returns array: (num_windows, win_len, 6)
    """
    win_len = int(win_sec * rate)
    stride = int(stride_sec * rate)

    windows = []
    for start in range(0, len(signal_array) - win_len + 1, stride):
        w = signal_array[start : start + win_len]
        windows.append(w)

    if len(windows) == 0:
        return np.zeros((0, win_len, 6))

    return np.stack(windows)


# ================================================================
# MAIN PROCESSING PIPELINE
# ================================================================


def process_participant(proband, cfg):
    """
    Loads selected activities for a single participant,
    returns X, y arrays.
    """
    activities = cfg["activities"]
    activity_to_label = {act: i for i, act in enumerate(activities)}
    input_dir = cfg["input_dir"]
    target_rate = cfg["target_rate"]
    window_size_sec = cfg["window_size_sec"]
    stride_sec = cfg["stride_sec"]

    X_list, y_list, raw_list = [], [], []

    p_dir = os.path.join(input_dir, proband)
    acc_dir = os.path.join(p_dir, "acc")
    gyr_dir = os.path.join(p_dir, "gyr")

    if not os.path.isdir(acc_dir) or not os.path.isdir(gyr_dir):
        print(f"Skipping {proband}: missing acc/ or gyr/")
        return None, None, None

    for activity in activities:
        # find matching file names for acc & gyr
        acc_file = None
        gyr_file = None

        # find accelerometer file
        for f in os.listdir(acc_dir):
            if activity in f.lower() and f.endswith("_forearm.csv"):
                acc_file = os.path.join(acc_dir, f)
                break

        # find gyroscope file
        for f in os.listdir(gyr_dir):
            if activity in f.lower() and f.endswith("_forearm.csv"):
                gyr_file = os.path.join(gyr_dir, f)
                break

        if acc_file is None or gyr_file is None:
            continue

        print(f"   Processing {proband} | {activity}")

        # load CSVs
        acc_t, acc_v = load_csv(acc_file)
        gyr_t, gyr_v = load_csv(gyr_file)

        # synchronize
        t_u, acc_u, gyr_u = synchronize_streams(acc_t, acc_v, gyr_t, gyr_v)
        if t_u is None:
            print(f"      (Too short, skipping)")
            continue

        # combine acc+gyr → (N, 6)
        imu = np.hstack([acc_u, gyr_u])

        # store per-sample observations (time, 6-d imu, activity_id, subject_id)
        try:
            subj_id = int(proband.replace("proband", ""))
        except Exception:
            subj_id = proband
        n = imu.shape[0]
        if n > 0:
            times_col = t_u.reshape(-1, 1)
            labels_col = np.full((n, 1), activity_to_label[activity], dtype=int)
            subj_col = np.full((n, 1), subj_id, dtype=object)
            rec = np.hstack([times_col, imu, labels_col, subj_col])
            raw_list.append(rec)

        # create windows
        windows = make_windows(imu, target_rate, window_size_sec, stride_sec)
        labels = np.array([activity_to_label[activity]] * len(windows), dtype=int)

        if len(windows) == 0:
            continue

        X_list.append(windows)
        y_list.append(labels)

    if len(X_list) == 0:
        return None, None, None

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    raw_arr = np.vstack(raw_list) if raw_list else None

    return X, y, raw_arr


def build_dataset(cfg):
    input_dir = cfg["input_dir"]
    output_dir = cfg["output_dir"]
    max_subjects = cfg.get("max_subjects", None)

    ensure_dir(output_dir)

    all_X = []
    all_y = []
    all_raw = []
    participants = sorted(
        os.listdir(input_dir),
        key=lambda x: int(x.replace("proband", "")) if x.replace("proband", "").isdigit() else x
    )

    # Apply subject limit
    if max_subjects and max_subjects > 0 and len(participants) > max_subjects:
        print(f"\nAll participants ({len(participants)}): {participants[0]} ... {participants[-1]}")
        participants = participants[:max_subjects]
        print(f"Using first {max_subjects}: {participants[0]} ... {participants[-1]}")
    else:
        print(f"\nUsing all {len(participants)} participants")

    # store per-subject sizes (useful for LOSO)
    subject_index = {}

    sample_offset = 0
    for proband in participants:
        print(f"\n========== {proband} ==========")
        Xp, yp, rawp = process_participant(proband, cfg)
        if Xp is None and (rawp is None or len(rawp) == 0):
            print(f"No data for {proband}, skipping.")
            continue
        # only add to subject_index if there are windowed labels (y)
        if yp is not None:
            # Use cumulative sample counts (running offset), not number of subjects
            subject_index[proband] = (sample_offset, sample_offset + len(yp))
            all_X.append(Xp)
            all_y.append(yp)
            sample_offset += len(yp)
        # always collect raw per-sample observations if present
        if rawp is not None and len(rawp) > 0:
            all_raw.append(rawp)

    # Combine all participants windows (if any)
    if len(all_X) > 0:
        X = np.vstack(all_X)
        y = np.concatenate(all_y)
        # save windowed outputs as before
        np.save(os.path.join(output_dir, "X.npy"), X)
        np.save(os.path.join(output_dir, "y.npy"), y)
    else:
        X = np.zeros((0,))
        y = np.zeros((0,))

    # save subject_index
    with open(os.path.join(output_dir, "subject_index.json"), "w") as f:
        json.dump(subject_index, f, indent=4)

    # Save the config used for this preprocessing (for reproducibility)
    with open(os.path.join(output_dir, "preprocess_config_used.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    # Combine and save raw observations CSV
    if len(all_raw) > 0:
        raw_all = np.vstack(all_raw)
        cols = [
            "time",
            "acc_x", "acc_y", "acc_z",
            "gyr_x", "gyr_y", "gyr_z",
            "activity_id", "subject_id",
        ]
        df_raw = pd.DataFrame(raw_all, columns=cols)
        df_raw["activity_id"] = df_raw["activity_id"].astype(int)
        try:
            df_raw["subject_id"] = df_raw["subject_id"].astype(int)
        except Exception:
            pass
        csv_path = os.path.join(output_dir, "observations.csv")
        df_raw.to_csv(csv_path, index=False)
        print(f"Saved per-sample observations CSV to: {csv_path}")

    print("\n" + "=" * 50)
    print("Dataset created!")
    print(f"  Activities ({len(cfg['activities'])}): {cfg['activities']}")
    print(f"  Subjects: {len(subject_index)}")
    print(f"  X.shape = {X.shape}")
    print(f"  y.shape = {y.shape}")
    print(f"  Labels: {dict(enumerate(cfg['activities']))}")
    print(f"  Saved to: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WISDM Dataset Preprocessor")
    parser.add_argument(
        "--config", type=str, default="preprocess_config.yaml",
        help="Path to preprocessing config YAML (default: preprocess_config.yaml)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_dataset(cfg)
