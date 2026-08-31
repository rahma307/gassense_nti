"""
predict.py — the ONE inference path used by both the dashboard and the API.
Never retrains. Loads saved artifacts and exposes:
  - validate_input_df(df) -> (is_valid, message, cleaned_df_or_None)
  - predict_dataframe(df) -> DataFrame of predictions with probabilities
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import joblib

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

CLASS_ID_TO_NAME = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}
EXPECTED_ALL_FEATURES = [f"feature_{i}" for i in range(1, 129)]

CONFIDENCE_HIGH = 0.80
CONFIDENCE_MEDIUM = 0.50


class GasSenseModel:
    _instance = None

    def __init__(self):
        self.model = joblib.load(os.path.join(ARTIFACT_DIR, "model.joblib"))
        self.scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.joblib"))
        self.imputer = joblib.load(os.path.join(ARTIFACT_DIR, "imputer.joblib"))
        self.features = joblib.load(os.path.join(ARTIFACT_DIR, "feature_selector.joblib"))
        import json
        with open(os.path.join(ARTIFACT_DIR, "model_metadata.json")) as f:
            self.metadata = json.load(f)

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def required_features(self):
        return self.features


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Safe, unambiguous normalization only: case + underscore/space variants
    of feature_N. Never guesses at unrelated column names."""
    rename_map = {}
    for col in df.columns:
        stripped = col.strip()
        lowered = stripped.lower().replace(" ", "_")
        if lowered.startswith("feature_") or lowered.startswith("feature"):
            # normalize "Feature 1", "FEATURE_1", "feature1" -> "feature_1"
            digits = "".join(ch for ch in lowered if ch.isdigit())
            if digits:
                rename_map[col] = f"feature_{int(digits)}"
    return df.rename(columns=rename_map)


def validate_input_df(df: pd.DataFrame):
    """Returns (is_valid: bool, message: str, info: dict).
    info includes detected metadata columns (batch/label) if present."""
    if df is None or df.empty:
        return False, "The uploaded file is empty.", {}

    df = normalize_column_names(df)
    present_features = [c for c in EXPECTED_ALL_FEATURES if c in df.columns]
    missing_features = [c for c in EXPECTED_ALL_FEATURES if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_ALL_FEATURES]

    if len(present_features) == 0:
        return False, (
            "No recognizable sensor feature columns were found. Expected columns "
            "named feature_1 ... feature_128. Please use the CSV template."
        ), {}

    if len(missing_features) > 0:
        preview = ", ".join(missing_features[:5])
        more = f" (+{len(missing_features)-5} more)" if len(missing_features) > 5 else ""
        return False, (
            f"Your file is missing {len(missing_features)} required sensor feature(s): "
            f"{preview}{more}. Required: 128 sensor features. Download the CSV template "
            f"to see the expected format."
        ), {"missing_features": missing_features}

    # non-numeric check
    non_numeric = []
    for c in present_features:
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.isna().sum() > df[c].isna().sum():
            non_numeric.append(c)
    if non_numeric:
        preview = ", ".join(non_numeric[:5])
        return False, f"The uploaded CSV contains non-numeric values in: {preview}.", {}

    # infinite values
    numeric_df = df[present_features].apply(pd.to_numeric, errors="coerce")
    n_inf = np.isinf(numeric_df.values).sum()
    n_missing = int(numeric_df.isna().sum().sum())

    batch_col = next((c for c in df.columns if c.lower() in ("batch", "batch_id", "batch id")), None)
    label_col = next((c for c in df.columns if c.lower() in ("gas_label", "gas_name", "label", "true_label")), None)

    info = {
        "n_rows": len(df),
        "n_features_detected": len(present_features),
        "n_missing_values": n_missing,
        "n_infinite_values": int(n_inf),
        "batch_column": batch_col,
        "label_column": label_col,
        "extra_columns": [c for c in extra_cols if c not in (batch_col, label_col) and c is not None],
        "normalized_df": df,
    }
    return True, "File loaded successfully.", info


def confidence_level(p: float) -> str:
    if p >= CONFIDENCE_HIGH:
        return "High"
    elif p >= CONFIDENCE_MEDIUM:
        return "Medium"
    return "Low"


def predict_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """df must already be validated (see validate_input_df). Returns a results
    DataFrame with prediction, confidence, and full per-class probabilities.
    Never uses any label/batch column present in df for the prediction itself."""
    gm = GasSenseModel.instance()
    features = gm.required_features()

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X_imp = gm.imputer.transform(X) if set(features) == set(EXPECTED_ALL_FEATURES) else _partial_impute(gm, X, features)
    X_scaled = gm.scaler.transform(X_imp)

    proba = gm.model.predict_proba(X_scaled)
    classes = gm.model.classes_  # numeric labels 1..6, in model's internal order
    pred_idx = np.argmax(proba, axis=1)
    pred_class = classes[pred_idx]

    results = []
    for i in range(len(df)):
        row_proba = {CLASS_ID_TO_NAME[c]: float(proba[i, j]) for j, c in enumerate(classes)}
        sorted_probs = sorted(row_proba.items(), key=lambda kv: kv[1], reverse=True)
        top_gas, top_conf = sorted_probs[0]
        alt_gas, alt_conf = sorted_probs[1] if len(sorted_probs) > 1 else (None, 0.0)
        results.append({
            "sample_id": i + 1,
            "predicted_gas": top_gas,
            "predicted_label": int(pred_class[i]),
            "confidence": top_conf,
            "confidence_level": confidence_level(top_conf),
            "alternative_gas": alt_gas,
            "alternative_confidence": alt_conf,
            **{f"probability_{g.lower()}": row_proba.get(g, 0.0) for g in CLASS_ID_TO_NAME.values()},
        })
    return pd.DataFrame(results)


def _partial_impute(gm, X, features):
    # if a caller ever passes a feature subset that differs from the saved
    # imputer's fitted columns, fall back to simple median fill from the
    # array (should not normally happen since `features` always equals the
    # artifact's saved feature list).
    return X.fillna(X.median()).values
