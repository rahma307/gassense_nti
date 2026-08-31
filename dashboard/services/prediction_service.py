"""
prediction_service.py

Thin wrapper around src/predict.py — the single source of truth for
validation and inference. This module never re-implements preprocessing,
scaling, imputation, or prediction; it only:
  - shapes incoming request data (JSON body / uploaded CSV / manual form)
    into a DataFrame,
  - calls validate_input_df() and predict_dataframe() from src/predict.py,
  - attaches optional batch/true-label columns back onto the results for
    display purposes only (never used as model input),
  - caches the last few result sets in memory so the dashboard can offer a
    "Download Results" link without re-running prediction.
"""
from __future__ import annotations

import io
import sys
import os
import uuid

import pandas as pd

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import predict as predict_module  # noqa: E402

EXPECTED_ALL_FEATURES = predict_module.EXPECTED_ALL_FEATURES

# In-memory cache of recent result sets, keyed by a short id, so the browser
# can download them after the fact without resubmitting the data.
_RESULTS_CACHE: dict[str, pd.DataFrame] = {}
_MAX_CACHED_RESULTS = 20


def _cache_results(df: pd.DataFrame) -> str:
    result_id = uuid.uuid4().hex[:12]
    _RESULTS_CACHE[result_id] = df
    if len(_RESULTS_CACHE) > _MAX_CACHED_RESULTS:
        oldest_key = next(iter(_RESULTS_CACHE))
        _RESULTS_CACHE.pop(oldest_key, None)
    return result_id


def get_cached_results(result_id: str) -> pd.DataFrame | None:
    return _RESULTS_CACHE.get(result_id)


def _attach_context_columns(results_df: pd.DataFrame, normalized_df: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Adds batch / true-label / correctness columns for display + optional
    evaluation. These columns are read from the uploaded file only after
    prediction has already happened — they never influence the prediction."""
    out = results_df.copy()
    batch_col = info.get("batch_column")
    label_col = info.get("label_column")

    if batch_col and batch_col in normalized_df.columns:
        out.insert(1, "batch", normalized_df[batch_col].values)

    if label_col and label_col in normalized_df.columns:
        raw_labels = normalized_df[label_col]
        # label column may be numeric gas_label (1-6) or a gas name string
        if pd.api.types.is_numeric_dtype(raw_labels):
            true_gas = raw_labels.map(predict_module.CLASS_ID_TO_NAME)
        else:
            true_gas = raw_labels.astype(str).str.strip().str.title()
        out.insert(2, "true_gas", true_gas.values)
        out["correct"] = out["true_gas"] == out["predicted_gas"]

    return out


def evaluation_summary(results_df: pd.DataFrame) -> dict | None:
    if "correct" not in results_df.columns:
        return None
    n = len(results_df)
    n_correct = int(results_df["correct"].sum())
    return {
        "n_samples": n,
        "n_correct": n_correct,
        "accuracy": (n_correct / n) if n else None,
    }


def run_csv_prediction(file_storage) -> dict:
    """file_storage: a Werkzeug FileStorage from request.files['file']."""
    filename = file_storage.filename or ""
    if not filename.lower().endswith(".csv"):
        return {"ok": False, "message": "Please upload a .csv file."}

    try:
        raw_bytes = file_storage.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:  # malformed file, wrong encoding, etc.
        return {"ok": False, "message": f"Could not read the CSV file: {exc}"}

    is_valid, message, info = predict_module.validate_input_df(df)
    if not is_valid:
        return {"ok": False, "message": message, "info": {k: v for k, v in info.items() if k != "normalized_df"}}

    normalized_df = info.pop("normalized_df")
    results_df = predict_module.predict_dataframe(normalized_df)
    results_df = _attach_context_columns(results_df, normalized_df, info)
    result_id = _cache_results(results_df)

    return {
        "ok": True,
        "message": message,
        "result_id": result_id,
        "summary": {
            "n_rows": info.get("n_rows"),
            "n_features_detected": info.get("n_features_detected"),
            "n_missing_values": info.get("n_missing_values"),
            "n_infinite_values": info.get("n_infinite_values"),
            "has_batch_column": bool(info.get("batch_column")),
            "has_label_column": bool(info.get("label_column")),
        },
        "evaluation": evaluation_summary(results_df),
        "results": results_df.to_dict(orient="records"),
    }


def run_manual_prediction(feature_values: dict) -> dict:
    """feature_values: dict of {"feature_1": 0.12, ..., "feature_128": ...}."""
    row = {feat: feature_values.get(feat) for feat in EXPECTED_ALL_FEATURES}
    df = pd.DataFrame([row])

    is_valid, message, info = predict_module.validate_input_df(df)
    if not is_valid:
        return {"ok": False, "message": message}

    normalized_df = info.pop("normalized_df")
    results_df = predict_module.predict_dataframe(normalized_df)

    return {
        "ok": True,
        "message": message,
        "result": results_df.to_dict(orient="records")[0],
    }


def get_example_row() -> dict | None:
    """Returns the feature_1..feature_128 values from the first row of the
    project's own shipped example CSV, for the 'Load Example Values'
    convenience button on the manual-input form. Does not run prediction."""
    example_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts", "example_sensor_readings.csv",
    )
    if not os.path.exists(example_path):
        return None
    df = pd.read_csv(example_path, nrows=1)
    return {feat: float(df.iloc[0][feat]) for feat in EXPECTED_ALL_FEATURES if feat in df.columns}


def run_json_prediction(samples: list[dict]) -> dict:
    """samples: list of {"feature_1": ..., ...} dicts, as documented in the
    project's /api/predict contract."""
    if not samples:
        return {"ok": False, "message": "No samples provided."}

    df = pd.DataFrame(samples)
    is_valid, message, info = predict_module.validate_input_df(df)
    if not is_valid:
        return {"ok": False, "message": message}

    normalized_df = info.pop("normalized_df")
    results_df = predict_module.predict_dataframe(normalized_df)
    return {"ok": True, "message": message, "results": results_df.to_dict(orient="records")}
