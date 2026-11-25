"""
PAMAP2 Ankle Position — Raw Data Extraction

Extracts accelerometer and gyroscope data from the ANKLE IMU
of the PAMAP2 dataset, matching the same format as the existing
wrist-based pipeline (raw_acc_gyr/).

PAMAP2 Column Layout (per IMU, 17 columns each):
  Temp(1), Acc16g(3), Acc6g(3), Gyro(3), Mag(3), Orient(4)

  Hand/Wrist: columns 3–19
  Chest:      columns 20–36
  Ankle:      columns 37–53

We use Acc16g + Gyro for the ankle:
  Acc16g: columns 38, 39, 40
  Gyro:   columns 44, 45, 46

Usage:
    cd dataset/PAMAP2
    python get_ankle_csvs.py
"""

import os
import glob
import pandas as pd

RAW_DIR = "raw"
OUT_DIR = "raw_ankle"

# Same activity mapping as wrist
ACTIVITY_MAP = {
    1: 'lying',
    2: 'sitting',
    3: 'standing',
    4: 'walking',
    5: 'running',
    12: 'climbingup',
    13: 'climbingdown',
    24: 'jumping'
}


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def process_all():
    ensure_dir(OUT_DIR)
    files = glob.glob(os.path.join(RAW_DIR, "*.dat"))

    print(f"Found {len(files)} .dat files to process.")
    print(f"Extracting ANKLE IMU (Acc16g cols 38-40, Gyro cols 44-46)\n")

    for file_path in sorted(files):
        basename = os.path.basename(file_path)
        subject_id = basename.split('.')[0]

        print(f"Processing {subject_id} ...")

        acc_dir = os.path.join(OUT_DIR, subject_id, "acc")
        gyr_dir = os.path.join(OUT_DIR, subject_id, "gyr")
        ensure_dir(acc_dir)
        ensure_dir(gyr_dir)

        # Ankle IMU columns:
        #   0: timestamp, 1: activity
        #   38,39,40: Ankle Acc (±16g) x,y,z
        #   44,45,46: Ankle Gyro x,y,z
        cols_to_use = [0, 1, 38, 39, 40, 44, 45, 46]
        col_names = ["attr_time", "activity", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]

        # Read the file via space delimiter
        df = pd.read_csv(file_path, sep=r"\s+", usecols=cols_to_use, names=col_names, header=None)

        # Fill missing values
        df = df.interpolate(method='linear').bfill().ffill()

        # Filter to selected activities
        df_valid = df[df["activity"].isin(ACTIVITY_MAP.keys())].copy()

        act_counts = {}
        for act_code, group in df_valid.groupby("activity"):
            act_name = ACTIVITY_MAP[int(act_code)]
            act_counts[act_name] = len(group)

            # Output matching the downstream ingestion format
            # Use "_forearm.csv" suffix for compatibility with preprocess.py
            acc_csv_path = os.path.join(acc_dir, f"{act_name}_acc_forearm.csv")
            acc_df = group[["activity", "attr_time", "acc_x", "acc_y", "acc_z"]].copy()
            acc_df.rename(columns={
                "activity": "id", "acc_x": "attr_x", "acc_y": "attr_y", "acc_z": "attr_z"
            }, inplace=True)
            acc_df["id"] = subject_id
            acc_df.to_csv(acc_csv_path, index=False)

            gyr_csv_path = os.path.join(gyr_dir, f"{act_name}_gyr_forearm.csv")
            gyr_df = group[["activity", "attr_time", "gyr_x", "gyr_y", "gyr_z"]].copy()
            gyr_df.rename(columns={
                "activity": "id", "gyr_x": "attr_x", "gyr_y": "attr_y", "gyr_z": "attr_z"
            }, inplace=True)
            gyr_df["id"] = subject_id
            gyr_df.to_csv(gyr_csv_path, index=False)

        print(f"  Activities: {act_counts}")

    print("\nAnkle extraction complete!")
    print(f"Output: {OUT_DIR}/")


if __name__ == "__main__":
    process_all()
