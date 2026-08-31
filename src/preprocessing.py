"""
preprocessing.py
Reproduces the cleaning steps from the reference "GasSense Master EDA" script:
  1. Drop rows with missing feature values
  2. Drop duplicate rows
  3. Drop rows with infinite feature values
  4. Remove extreme outliers PER BATCH (IQR, factor=3, row dropped only if
     more than `threshold_ratio` of its own batch's features are flagged)

IMPORTANT: this cleaning step is purely row-filtering (no learned parameters),
so running it on the full historical dataset before splitting is NOT leakage
in the sense the project cares about (no train statistic is fit on future
data). Learned transformations (StandardScaler, imputers, feature selectors)
are handled separately in `pipeline.py` and are ALWAYS fit on the training
batches only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import FEATURE_COLS


def clean_dataset(df: pd.DataFrame, feature_cols=None, threshold_ratio: float = 0.5, verbose: bool = True):
    feature_cols = feature_cols or FEATURE_COLS
    n_before = len(df)
    log = {}

    n_missing = int(df[feature_cols].isna().sum().sum())
    df = df.dropna(subset=feature_cols)
    log["missing_values_removed"] = n_missing

    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log["duplicate_rows_removed"] = n_dupes

    n_inf = int(np.isinf(df[feature_cols]).sum().sum())
    df = df[~np.isinf(df[feature_cols]).any(axis=1)]
    log["infinite_values_removed"] = n_inf

    df, n_outliers = _remove_outliers_per_batch(df, feature_cols, threshold_ratio=threshold_ratio)
    log["outlier_rows_removed"] = n_outliers

    df = df.reset_index(drop=True)
    log["n_before"] = n_before
    log["n_after"] = len(df)
    log["total_removed"] = n_before - len(df)

    if verbose:
        for k, v in log.items():
            print(f"  {k}: {v}")

    return df, log


def _remove_outliers_per_batch(data: pd.DataFrame, cols, batch_col="batch", threshold_ratio=0.5):
    kept_parts = []
    total_dropped = 0
    for batch_id, part in data.groupby(batch_col):
        Q1 = part[cols].quantile(0.25)
        Q3 = part[cols].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        is_outlier = (part[cols] < lower) | (part[cols] > upper)
        outlier_count_per_row = is_outlier.sum(axis=1)
        rows_to_drop = outlier_count_per_row > (len(cols) * threshold_ratio)
        total_dropped += int(rows_to_drop.sum())
        kept_parts.append(part[~rows_to_drop])
    return pd.concat(kept_parts, ignore_index=True), total_dropped


if __name__ == "__main__":
    from data_loader import load_all_batches

    raw = load_all_batches("data")
    print(f"Raw shape: {raw.shape}")
    clean, log = clean_dataset(raw)
    print(f"Clean shape: {clean.shape}")
    clean.to_csv("eda_output/final_clean_data.csv", index=False)
    print("Saved eda_output/final_clean_data.csv")
    print("\nRows per batch after cleaning:")
    print(clean["batch"].value_counts().sort_index())
