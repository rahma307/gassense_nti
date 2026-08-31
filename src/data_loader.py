"""
data_loader.py
Loads the raw UCI Gas Sensor Array Drift Dataset (.dat files, libsvm-style
format) into a single pandas DataFrame with one row per measurement.

Format of one line in batch*.dat:
    <class>;<concentration> <idx>:<val> <idx>:<val> ... <idx>:<val>

Design decisions carried over from the reference EDA script:
- Feature vectors are initialized with NaN, not 0.0, so a genuinely absent
  index is distinguishable from a legitimate zero reading.
- Batch number is stored so downstream code can do temporal (batch-based)
  splitting instead of random splitting.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

N_FEATURES = 128

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}


def load_one_batch_file(path: str, batch_number: int) -> pd.DataFrame:
    """Read one batch*.dat file into a DataFrame with feature_1..feature_128,
    gas_label, concentration, and batch columns."""
    rows = []
    labels = []
    concentrations = []
    missing_index_counts = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # format: "<label>;<concentration> <idx>:<val> ..."
            head, rest = line.split(" ", 1)
            label_str, conc_str = head.split(";")
            label = int(float(label_str))
            concentration = float(conc_str)

            feat_vec = np.full(N_FEATURES, np.nan)
            seen = set()
            for tok in rest.split():
                idx_str, val_str = tok.split(":")
                idx = int(idx_str) - 1
                feat_vec[idx] = float(val_str)
                seen.add(idx)

            missing_index_counts.append(N_FEATURES - len(seen))
            rows.append(feat_vec)
            labels.append(label)
            concentrations.append(concentration)

    df_batch = pd.DataFrame(rows, columns=[f"feature_{i}" for i in range(1, N_FEATURES + 1)])
    df_batch["gas_label"] = labels
    df_batch["concentration"] = concentrations
    df_batch["batch"] = batch_number

    total_missing_idx = sum(missing_index_counts)
    if total_missing_idx > 0:
        rows_affected = sum(1 for c in missing_index_counts if c > 0)
        print(
            f"  [batch {batch_number}] {total_missing_idx} feature indices absent "
            f"across {rows_affected} row(s) -> stored as NaN"
        )
    return df_batch


def load_all_batches(data_dir: str, n_batches: int = 10) -> pd.DataFrame:
    """Load batch1.dat..batchN.dat from data_dir into one concatenated DataFrame."""
    parts = []
    for b in range(1, n_batches + 1):
        path = os.path.join(data_dir, f"batch{b}.dat")
        if os.path.exists(path):
            parts.append(load_one_batch_file(path, b))
        else:
            print(f"  WARNING: {path} not found, skipping.")
    if not parts:
        raise FileNotFoundError(f"No batch*.dat files found in {data_dir}")
    df = pd.concat(parts, ignore_index=True)
    df["gas_name"] = df["gas_label"].map(GAS_NAMES)
    return df


FEATURE_COLS = [f"feature_{i}" for i in range(1, N_FEATURES + 1)]


if __name__ == "__main__":
    df = load_all_batches("data")
    print(df.shape)
    print(df["batch"].value_counts().sort_index())
    print(df["gas_name"].value_counts())
