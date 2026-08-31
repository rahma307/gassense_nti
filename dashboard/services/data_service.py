"""
data_service.py

Single place that reads GasSense's existing artifacts / eda_output files and
exposes them as plain Python dicts/lists for the dashboard templates and API.

Design rules (mirrors the project's own leakage/ownership rules):
- Never hard-codes a metric value. Every number here is read from a file
  written earlier by src/train.py or src/experiments.py.
- Never re-computes ML metrics or touches the model directly (that stays in
  src/predict.py). This module is read-only reporting over existing outputs.
- Results are cached in-process after first load since the underlying files
  do not change while the dashboard is running.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
EDA_DIR = os.path.join(BASE_DIR, "eda_output")

GAS_ORDER = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def _read_csv(name, **kwargs):
    path = os.path.join(EDA_DIR, name)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, **kwargs)


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_metadata() -> dict:
    return _read_json(os.path.join(ARTIFACT_DIR, "model_metadata.json")) or {}


@lru_cache(maxsize=1)
def get_overview() -> dict:
    """Key numbers for the Overview page. All sourced from model_metadata.json."""
    meta = get_metadata()
    test_metrics = meta.get("test_metrics", {})
    per_batch = get_per_batch_test_accuracy()
    return {
        "project_name": "GasSense",
        "tagline": "Chemical Gas Classification under Sensor Drift",
        "final_model": meta.get("model_name"),
        "final_model_full": meta.get("model_name_full"),
        "n_features": meta.get("n_features"),
        "n_classes": len(meta.get("classes", [])),
        "classes": meta.get("classes", []),
        "train_batches": meta.get("final_model_trained_on_batches", meta.get("train_batches")),
        "test_batches": meta.get("test_batches"),
        "n_train_samples": meta.get("n_final_train_samples", meta.get("n_trainval_samples")),
        "n_test_samples": meta.get("n_test_samples"),
        "test_accuracy": test_metrics.get("accuracy"),
        "test_macro_f1": test_metrics.get("macro_f1"),
        "test_weighted_f1": test_metrics.get("weighted_f1"),
        "test_balanced_accuracy": test_metrics.get("balanced_accuracy"),
        "naive_random_split_accuracy": meta.get("naive_random_split_demo_metrics", {}).get("accuracy"),
        "per_batch_accuracy": per_batch,
        "drift_summary": meta.get("test_drift_summary", {}),
        "training_date": meta.get("training_date"),
        "scaler_type": meta.get("scaler_type"),
    }


@lru_cache(maxsize=1)
def get_per_batch_test_accuracy() -> list:
    df = _read_csv("final_test_per_batch_accuracy.csv")
    if df is None:
        return []
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_model_comparison_validation() -> list:
    """One best row per model family on the all-128-feature / StandardScaler
    setup (the feature set the project actually selected), for the
    Model Performance validation-comparison table/chart."""
    df = _read_csv("model_comparison_validation.csv")
    if df is None:
        return []
    preferred = df[df["feature_set"] == "all_128_features"]
    if preferred.empty:
        preferred = df
    preferred = preferred.sort_values("val_macro_f1", ascending=False)
    preferred = preferred.drop_duplicates(subset="model", keep="first")
    return preferred.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_cv_comparison() -> list:
    df = _read_csv("final_model_cv_comparison.csv")
    if df is None:
        return []
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_final_test_metrics() -> dict:
    meta = get_metadata()
    return {
        "test_metrics": meta.get("test_metrics", {}),
        "naive_random_split": meta.get("naive_random_split_demo_metrics", {}),
        "original_baseline": meta.get("original_baseline_test_metrics_batches1to5", {}),
        "more_data_ablation": meta.get("more_data_only_ablation_test_metrics_batches1to7", {}),
    }


@lru_cache(maxsize=1)
def get_classification_report() -> dict:
    return _read_json(os.path.join(EDA_DIR, "final_test_classification_report.json")) or {}


@lru_cache(maxsize=1)
def get_confusion_matrix() -> dict:
    df = _read_csv("final_test_confusion_matrix.csv", index_col=0)
    if df is None:
        return {}
    return {"labels": df.columns.tolist(), "matrix": df.values.tolist()}


@lru_cache(maxsize=1)
def get_drift_status() -> dict:
    """Classify overall drift severity from the real accuracy degradation
    number in model_metadata.json (test_drift_summary). Thresholds are a
    presentation choice only; the underlying number is never invented."""
    meta = get_metadata()
    summary = meta.get("test_drift_summary", {})
    degradation = summary.get("accuracy_degradation")
    if degradation is None:
        status = "Unknown"
    elif degradation < 0.05:
        status = "Stable"
    elif degradation < 0.12:
        status = "Moderate Drift"
    elif degradation < 0.25:
        status = "High Drift"
    else:
        status = "Critical Drift"
    return {
        "status": status,
        "early_batches_accuracy": summary.get("early_batches_accuracy"),
        "late_batches_accuracy": summary.get("late_batches_accuracy"),
        "accuracy_degradation": summary.get("accuracy_degradation"),
    }


@lru_cache(maxsize=1)
def get_mean_shift_by_batch() -> list:
    df = _read_csv("mean_shift_by_batch.csv")
    if df is None:
        return []
    df = df.rename(columns={df.columns[1]: "mean_shift"})
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_top_drift_features(limit: int = 20) -> list:
    df = _read_csv("top_drift_features_b1_vs_b10.csv")
    if df is None:
        return []
    df = df.rename(columns={df.columns[0]: "feature", df.columns[1]: "js_divergence"})
    df = df.sort_values("js_divergence", ascending=False).head(limit)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_feature_importance(limit: int = 20) -> list:
    df = _read_csv("final_model_top20_feature_importance.csv")
    if df is None:
        return []
    df = df.rename(columns={df.columns[0]: "feature", df.columns[1]: "importance"})
    df = df.sort_values("importance", ascending=False).head(limit)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_eda_summary() -> dict:
    """Reads only the lightweight columns needed (batch, gas_name) from the
    cleaned dataset rather than loading all 128 feature columns."""
    path = os.path.join(EDA_DIR, "final_clean_data.csv")
    result = {
        "gas_distribution": [],
        "batch_distribution": [],
        "n_rows": None,
        "n_features": 128,
    }
    if not os.path.exists(path):
        return result
    df = pd.read_csv(path, usecols=["batch", "gas_name"])
    result["n_rows"] = len(df)
    gas_counts = df["gas_name"].value_counts()
    gas_counts = gas_counts.reindex(GAS_ORDER).fillna(0).astype(int)
    result["gas_distribution"] = [{"gas": g, "count": int(c)} for g, c in gas_counts.items()]
    batch_counts = df["batch"].value_counts().sort_index()
    result["batch_distribution"] = [{"batch": int(b), "count": int(c)} for b, c in batch_counts.items()]
    return result


@lru_cache(maxsize=1)
def get_sensor_statistics(n_features: int = 8) -> list:
    """Basic descriptive stats for the first N sensor features (kept small
    on purpose since the file is 17MB and has 128 feature columns)."""
    path = os.path.join(EDA_DIR, "final_clean_data.csv")
    if not os.path.exists(path):
        return []
    cols = [f"feature_{i}" for i in range(1, n_features + 1)]
    df = pd.read_csv(path, usecols=cols)
    stats = df.describe().T.reset_index().rename(columns={"index": "feature"})
    return stats.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_pipeline_stats() -> dict:
    """High level cleaning stats, read from preprocessing's own logged
    numbers where available (README documents them; if the raw log file
    is not persisted, fall back to counting rows in the artifacts we do have)."""
    meta = get_metadata()
    clean_path = os.path.join(EDA_DIR, "final_clean_data.csv")
    n_clean = None
    if os.path.exists(clean_path):
        with open(clean_path) as f:
            n_clean = sum(1 for _ in f) - 1
    return {
        "n_clean_rows": n_clean,
        "n_train": meta.get("n_train_samples"),
        "n_val": meta.get("n_val_samples"),
        "n_trainval": meta.get("n_trainval_samples"),
        "n_test": meta.get("n_test_samples"),
    }
