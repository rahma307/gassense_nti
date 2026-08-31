"""
drift_detection.py

Two distinct kinds of analysis live here, and the project spec is explicit
that they must NOT be conflated:

1. EDA-level drift quantification (`compute_mean_shift`, `compute_js_divergence`)
   - Can use the FULL historical dataset (all batches). This is pure
     description/visualization, never fed into a fitted model parameter.

2. Drift-aware feature selection for MODELING (`drift_stability_scores`)
   - Must be computed using ONLY the training batches (1-5), because the
     whole point is to pick features ahead of time without ever looking at
     batches 6-10. We approximate "stability across time" using the
     variability of a feature's per-batch mean *within the training batches*.
   - This is a proxy: it cannot know about drift that only appears later,
     but that is an honest, unavoidable limitation of a truly leakage-free
     drift-aware selection method, and the README states this explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


def compute_mean_shift(df: pd.DataFrame, feature_cols, batch_col="batch") -> pd.Series:
    """EDA only: mean absolute shift in feature means between consecutive batches."""
    batch_means = df.groupby(batch_col)[feature_cols].mean()
    return batch_means.diff().abs().mean(axis=1)


def compute_js_divergence_per_feature(df: pd.DataFrame, feature_cols, batch_a: int, batch_b: int, batch_col="batch", bins=50) -> pd.Series:
    """EDA only: per-feature Jensen-Shannon divergence between two batches."""
    a = df[df[batch_col] == batch_a][feature_cols].values
    b = df[df[batch_col] == batch_b][feature_cols].values
    scores = {}
    for i, col in enumerate(feature_cols):
        ha, _ = np.histogram(a[:, i], bins=bins, density=True)
        hb, _ = np.histogram(b[:, i], bins=bins, density=True)
        scores[col] = jensenshannon(ha + 1e-10, hb + 1e-10)
    return pd.Series(scores).sort_values(ascending=False)


def drift_stability_scores(df_train: pd.DataFrame, feature_cols, batch_col="batch") -> pd.Series:
    """MODELING use: for each feature, how much does its per-batch mean move
    around across the TRAINING batches only, relative to its overall spread?
    Lower score = more stable across time (within what we're allowed to see).

    score = std(per-batch mean) / (overall std + eps)
    """
    batch_means = df_train.groupby(batch_col)[feature_cols].mean()
    overall_std = df_train[feature_cols].std() + 1e-9
    instability = batch_means.std(axis=0) / overall_std
    return instability.sort_values()  # ascending: most stable first


def select_stable_and_useful_features(
    df_train: pd.DataFrame,
    feature_cols,
    y_train,
    batch_col="batch",
    top_k_stability: int = 90,
    top_k_importance: int = 90,
    final_k: int = 60,
):
    """Combine classification usefulness (RF importance, fit on TRAIN ONLY)
    with time-stability (also computed on TRAIN ONLY) to pick a feature set
    that is both useful and relatively drift-resistant.

    Returns: list of selected feature names, plus a diagnostic DataFrame.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[feature_cols])

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    importance = pd.Series(rf.feature_importances_, index=feature_cols)

    stability = drift_stability_scores(df_train, feature_cols, batch_col=batch_col)

    diag = pd.DataFrame({
        "feature": feature_cols,
        "classification_importance": importance.reindex(feature_cols).values,
        "drift_instability": stability.reindex(feature_cols).values,
    })
    diag["importance_rank"] = diag["classification_importance"].rank(ascending=False)
    diag["stability_rank"] = diag["drift_instability"].rank(ascending=True)

    candidate = diag[
        (diag["importance_rank"] <= top_k_importance) &
        (diag["stability_rank"] <= top_k_stability)
    ].copy()
    candidate["combined_rank"] = candidate["importance_rank"] + candidate["stability_rank"]
    candidate = candidate.sort_values("combined_rank")

    selected = candidate.head(final_k)["feature"].tolist()
    if len(selected) < final_k:
        # backfill with next-best importance features not yet selected
        remaining = diag[~diag["feature"].isin(selected)].sort_values("importance_rank")
        selected += remaining.head(final_k - len(selected))["feature"].tolist()

    return selected, diag.sort_values("importance_rank")
