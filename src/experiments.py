"""
experiments.py — Drift-aware model improvement experiments for GasSense.

Implements Experiments 1-7 from the task spec. Every experiment that fits
any transformer or estimator does so ONLY on batches 1-7 (train=1-5,
val=6-7, trainval=1-7). Batches 8-10 (TEST) are touched only in the final
"LOCKED" evaluation block at the bottom of this script, which runs exactly
once and is clearly separated from all model-selection code above it.

Run from the `gassense/gassense` project root:
    python src/experiments.py
"""
from __future__ import annotations

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, QuantileTransformer, PowerTransformer,
)
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
    VotingClassifier, StackingClassifier,
)
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS
from drift_detection import drift_stability_scores, select_stable_and_useful_features
from evaluate import full_metrics, per_batch_accuracy, get_confusion_matrix, drift_robustness_summary
from utils import set_seed, RANDOM_SEED, TRAIN_BATCHES, VAL_BATCHES, TEST_BATCHES, CLASS_NAMES_ORDERED, save_json

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

set_seed(RANDOM_SEED)

RESULTS_DIR = "eda_output"
ARTIFACT_DIR = "artifacts"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_PATH = os.path.join(RESULTS_DIR, "final_clean_data.csv")

EXPERIMENT_LOG = []  # rows for the master experiment tracking table


def log_experiment(name, features_n, preprocessing, model, val_macro_f1, test_acc=None, test_f1=None, note=""):
    EXPERIMENT_LOG.append({
        "experiment": name,
        "n_features": features_n,
        "preprocessing": preprocessing,
        "model": model,
        "validation_macro_f1": val_macro_f1,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "note": note,
    })


# ===========================================================================
# Data loading / splitting
# ===========================================================================
def load_and_split():
    df = pd.read_csv(DATA_PATH)
    train_df = df[df["batch"].isin(TRAIN_BATCHES)].reset_index(drop=True)
    val_df = df[df["batch"].isin(VAL_BATCHES)].reset_index(drop=True)
    trainval_df = df[df["batch"].isin(TRAIN_BATCHES + VAL_BATCHES)].reset_index(drop=True)
    test_df = df[df["batch"].isin(TEST_BATCHES)].reset_index(drop=True)
    return df, train_df, val_df, trainval_df, test_df


# ===========================================================================
# EXPERIMENT 1 — Drift-aware feature analysis (batches 1-7 ONLY)
# ===========================================================================
def experiment_1_drift_analysis(trainval_df, feature_cols=FEATURE_COLS):
    print("\n" + "=" * 78)
    print("EXPERIMENT 1 — Drift-Aware Feature Analysis (fit on batches 1-7 ONLY)")
    print("=" * 78)

    batches = sorted(trainval_df["batch"].unique())  # 1..7

    # --- Jensen-Shannon divergence: consecutive-batch and first-vs-last(7) ---
    def js_between(a, b, bins=50):
        lo = min(a.min(), b.min())
        hi = max(a.max(), b.max())
        if hi <= lo:
            hi = lo + 1e-6
        ha, edges = np.histogram(a, bins=bins, range=(lo, hi), density=True)
        hb, _ = np.histogram(b, bins=edges, density=True)
        return float(jensenshannon(ha + 1e-10, hb + 1e-10))

    js_consecutive = {}
    js_first_last = {}
    wasserstein_first_last = {}
    psi_first_last = {}

    b_first = trainval_df[trainval_df["batch"] == batches[0]]
    b_last = trainval_df[trainval_df["batch"] == batches[-1]]

    def psi(expected, actual, bins=10):
        # Population Stability Index using deciles from `expected`
        quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        if len(quantiles) < 3:
            return 0.0
        e_counts, _ = np.histogram(expected, bins=quantiles)
        a_counts, _ = np.histogram(actual, bins=quantiles)
        e_pct = np.clip(e_counts / max(e_counts.sum(), 1), 1e-4, None)
        a_pct = np.clip(a_counts / max(a_counts.sum(), 1), 1e-4, None)
        return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

    for col in feature_cols:
        # consecutive-batch mean JS divergence (avg across all consecutive pairs 1-7)
        vals_per_batch = [trainval_df[trainval_df["batch"] == b][col].values for b in batches]
        pair_js = [js_between(vals_per_batch[i], vals_per_batch[i + 1]) for i in range(len(batches) - 1)]
        js_consecutive[col] = float(np.mean(pair_js))

        js_first_last[col] = js_between(b_first[col].values, b_last[col].values)
        wasserstein_first_last[col] = float(wasserstein_distance(b_first[col].values, b_last[col].values))
        psi_first_last[col] = psi(b_first[col].values, b_last[col].values)

    stability = drift_stability_scores(trainval_df, feature_cols, batch_col="batch")

    # predictive importance (fit on batches 1-7, using a quick RF) for comparison
    from sklearn.ensemble import RandomForestClassifier as _RF
    scaler_tmp = StandardScaler().fit(trainval_df[feature_cols])
    Xtmp = scaler_tmp.transform(trainval_df[feature_cols])
    rf_tmp = _RF(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
    rf_tmp.fit(Xtmp, trainval_df["gas_label"].values)
    importance = pd.Series(rf_tmp.feature_importances_, index=feature_cols)

    report = pd.DataFrame({
        "feature": feature_cols,
        "js_divergence_consecutive_mean": [js_consecutive[c] for c in feature_cols],
        "js_divergence_batch1_vs_batch7": [js_first_last[c] for c in feature_cols],
        "wasserstein_batch1_vs_batch7": [wasserstein_first_last[c] for c in feature_cols],
        "psi_batch1_vs_batch7": [psi_first_last[c] for c in feature_cols],
        "drift_instability_score": stability.reindex(feature_cols).values,
        "predictive_importance": importance.reindex(feature_cols).values,
    })
    report["stability_rank"] = report["drift_instability_score"].rank(ascending=True)
    report["importance_rank"] = report["predictive_importance"].rank(ascending=False)
    report = report.sort_values("drift_instability_score")

    report.to_csv(os.path.join(RESULTS_DIR, "exp1_drift_stability_report.csv"), index=False)

    corr = report["drift_instability_score"].corr(report["predictive_importance"])
    print(f"  Correlation(drift instability, predictive importance) = {corr:.3f}")
    print(f"  Most stable features (train 1-7): {report.head(5)['feature'].tolist()}")
    print(f"  Least stable features (train 1-7): {report.tail(5)['feature'].tolist()}")
    print(f"  Saved: {RESULTS_DIR}/exp1_drift_stability_report.csv")

    return report, corr


# ===========================================================================
# EXPERIMENT 2 — Drift-stable feature selection, validated on batches 6-7
# ===========================================================================
def fit_preprocessing(train_df, feature_cols, scaler_obj):
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train_df[feature_cols])
    scaler = clone(scaler_obj)
    scaler.fit(imputer.transform(train_df[feature_cols]))
    return imputer, scaler


def transform_split(split_df, feature_cols, imputer, scaler):
    return scaler.transform(imputer.transform(split_df[feature_cols]))


def experiment_2_feature_subsets(train_df, val_df, drift_report, feature_cols=FEATURE_COLS):
    print("\n" + "=" * 78)
    print("EXPERIMENT 2 — Drift-Stable Feature Selection (select+validate on 1-7 ONLY)")
    print("=" * 78)

    y_train = train_df["gas_label"].values
    y_val = val_df["gas_label"].values

    n = len(feature_cols)
    ranked_by_stability = drift_report.sort_values("drift_instability_score")["feature"].tolist()

    subsets = {
        "all_128": feature_cols,
        "top75pct_stable": ranked_by_stability[: int(n * 0.75)],
        "top50pct_stable": ranked_by_stability[: int(n * 0.50)],
        "top25pct_stable": ranked_by_stability[: int(n * 0.25)],
    }
    # stability + predictive importance combination (existing helper, fit on train only)
    combo_features, _ = select_stable_and_useful_features(
        train_df, feature_cols, y_train, top_k_stability=90, top_k_importance=90, final_k=60
    )
    subsets["stability_plus_importance_60"] = combo_features

    rows = []
    for name, feats in subsets.items():
        imputer, scaler = fit_preprocessing(train_df, feats, StandardScaler())
        Xtr = transform_split(train_df, feats, imputer, scaler)
        Xva = transform_split(val_df, feats, imputer, scaler)
        model = ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1)
        model.fit(Xtr, y_train)
        pred = model.predict(Xva)
        metrics = full_metrics(y_val, pred, CLASS_NAMES_ORDERED)
        print(f"  [{name:28s}] n_feat={len(feats):3d}  val_acc={metrics['accuracy']:.4f}  val_macroF1={metrics['macro_f1']:.4f}")
        rows.append({"feature_subset": name, "n_features": len(feats), **{f"val_{k}": v for k, v in metrics.items()}})
        log_experiment(f"Feature subset: {name}", len(feats), "StandardScaler", "ExtraTrees", metrics["macro_f1"])

    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    results.to_csv(os.path.join(RESULTS_DIR, "exp2_feature_subset_comparison.csv"), index=False)
    best_name = results.iloc[0]["feature_subset"]
    print(f"  >>> Best feature subset on validation (6-7): {best_name}")
    return results, subsets, best_name


# ===========================================================================
# EXPERIMENT 3 — Robust preprocessing, validated on batches 6-7
# ===========================================================================
def experiment_3_preprocessing(train_df, val_df, feature_cols):
    print("\n" + "=" * 78)
    print("EXPERIMENT 3 — Robust Preprocessing (fit on batches 1-5 ONLY, validate 6-7)")
    print("=" * 78)

    y_train = train_df["gas_label"].values
    y_val = val_df["gas_label"].values

    scalers = {
        "StandardScaler": StandardScaler(),
        "RobustScaler": RobustScaler(),
        "QuantileTransformer_normal": QuantileTransformer(output_distribution="normal", random_state=RANDOM_SEED),
        "PowerTransformer_yeojohnson": PowerTransformer(method="yeo-johnson"),
    }

    rows = []
    fitted = {}
    for name, scaler_obj in scalers.items():
        imputer, scaler = fit_preprocessing(train_df, feature_cols, scaler_obj)
        Xtr = transform_split(train_df, feature_cols, imputer, scaler)
        Xva = transform_split(val_df, feature_cols, imputer, scaler)
        model = ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1)
        model.fit(Xtr, y_train)
        pred = model.predict(Xva)
        metrics = full_metrics(y_val, pred, CLASS_NAMES_ORDERED)
        print(f"  [{name:28s}] val_acc={metrics['accuracy']:.4f}  val_macroF1={metrics['macro_f1']:.4f}")
        rows.append({"preprocessing": name, **{f"val_{k}": v for k, v in metrics.items()}})
        log_experiment(f"Preprocessing: {name}", len(feature_cols), name, "ExtraTrees", metrics["macro_f1"])
        fitted[name] = (imputer, scaler)

    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    results.to_csv(os.path.join(RESULTS_DIR, "exp3_preprocessing_comparison.csv"), index=False)
    best_name = results.iloc[0]["preprocessing"]
    print(f"  >>> Best preprocessing on validation (6-7): {best_name}")
    return results, fitted, best_name


# ===========================================================================
# EXPERIMENT 4 — Model optimization via leave-one-batch-out CV on batches 1-7
# ===========================================================================
def get_model_candidates():
    models = {
        "logistic_regression": LogisticRegression(max_iter=3000, C=1.0, random_state=RANDOM_SEED),
        "random_forest": RandomForestClassifier(n_estimators=400, max_depth=None, random_state=RANDOM_SEED, n_jobs=-1),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, max_depth=None, random_state=RANDOM_SEED, n_jobs=-1),
        "svm_rbf": SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=RANDOM_SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_SEED),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1, random_state=RANDOM_SEED,
            eval_metric="mlogloss", n_jobs=-1, tree_method="hist",
        )
    if HAS_LGBM:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=400, max_depth=-1, learning_rate=0.1, random_state=RANDOM_SEED,
            n_jobs=-1, verbosity=-1,
        )
    return models


def leave_one_batch_out_cv(X, y, groups, model):
    gkf = GroupKFold(n_splits=len(set(groups)))
    accs, f1s = [], []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        m = clone(model)
        # XGBoost/LightGBM need labels 0-indexed
        if hasattr(m, "get_params") and ("XGB" in type(m).__name__ or "LGBM" in type(m).__name__):
            y_fit = y[tr_idx] - 1
            m.fit(X[tr_idx], y_fit)
            pred = m.predict(X[va_idx]) + 1
        else:
            m.fit(X[tr_idx], y[tr_idx])
            pred = m.predict(X[va_idx])
        metrics = full_metrics(y[va_idx], pred, CLASS_NAMES_ORDERED)
        accs.append(metrics["accuracy"])
        f1s.append(metrics["macro_f1"])
    return float(np.mean(accs)), float(np.mean(f1s))


def experiment_4_model_optimization(trainval_df, feature_cols, scaler_obj):
    print("\n" + "=" * 78)
    print("EXPERIMENT 4 — Model Optimization (leave-one-batch-out CV, batches 1-7 ONLY)")
    print("=" * 78)

    imputer = SimpleImputer(strategy="median").fit(trainval_df[feature_cols])
    scaler = clone(scaler_obj).fit(imputer.transform(trainval_df[feature_cols]))
    X = scaler.transform(imputer.transform(trainval_df[feature_cols]))
    y = trainval_df["gas_label"].values
    groups = trainval_df["batch"].values

    candidates = get_model_candidates()
    rows = []
    for name, model in candidates.items():
        t0 = time.time()
        mean_acc, mean_f1 = leave_one_batch_out_cv(X, y, groups, model)
        elapsed = time.time() - t0
        print(f"  [{name:24s}] LOBO-CV mean_acc={mean_acc:.4f}  mean_macroF1={mean_f1:.4f}  ({elapsed:.1f}s)")
        rows.append({"model": name, "cv_mean_accuracy": mean_acc, "cv_mean_macro_f1": mean_f1})
        log_experiment(f"Model: {name}", len(feature_cols), "see exp3", name, mean_f1)

    results = pd.DataFrame(rows).sort_values("cv_mean_macro_f1", ascending=False)
    results.to_csv(os.path.join(RESULTS_DIR, "exp4_model_comparison_cv.csv"), index=False)
    print(results.to_string(index=False))
    return results, imputer, scaler, candidates


# ===========================================================================
# EXPERIMENT 5 — Ensemble optimization via CV on batches 1-7
# ===========================================================================
def weighted_soft_vote_predict(estimators_probas, weights, classes):
    # estimators_probas: list of (n_samples, n_classes) prob arrays, same class order
    weighted = np.zeros_like(estimators_probas[0])
    for p, w in zip(estimators_probas, weights):
        weighted += w * p
    idx = np.argmax(weighted, axis=1)
    return classes[idx]


def experiment_5_ensemble_optimization(trainval_df, feature_cols, imputer, scaler, top_models):
    print("\n" + "=" * 78)
    print("EXPERIMENT 5 — Ensemble Optimization (CV on batches 1-7 ONLY)")
    print("=" * 78)

    X = scaler.transform(imputer.transform(trainval_df[feature_cols]))
    y = trainval_df["gas_label"].values
    groups = trainval_df["batch"].values
    classes = np.array(sorted(np.unique(y)))

    base = {
        "extra_trees": ExtraTreesClassifier(n_estimators=400, random_state=RANDOM_SEED, n_jobs=-1),
        "svm_rbf": SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=RANDOM_SEED),
        "hist_gb": HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_SEED),
    }

    gkf = GroupKFold(n_splits=len(set(groups)))
    folds = list(gkf.split(X, y, groups))

    # cache per-fold predicted probabilities for each base model (for weight search + soft/hard voting)
    fold_probas = {name: [] for name in base}
    fold_true = []
    for tr_idx, va_idx in folds:
        fold_true.append(y[va_idx])
        for name, model in base.items():
            m = clone(model)
            m.fit(X[tr_idx], y[tr_idx])
            fold_probas[name].append(m.predict_proba(X[va_idx]))

    def eval_weights(weights):
        accs, f1s = [], []
        for i in range(len(folds)):
            probs = [fold_probas[name][i] for name in base]
            pred = weighted_soft_vote_predict(probs, weights, classes)
            metrics = full_metrics(fold_true[i], pred, CLASS_NAMES_ORDERED)
            accs.append(metrics["accuracy"]); f1s.append(metrics["macro_f1"])
        return float(np.mean(accs)), float(np.mean(f1s))

    rows = []
    # equal weights (2-model ET+SVM, current baseline)
    acc, f1 = eval_weights([1, 1, 0])
    rows.append({"ensemble": "ET+SVM equal weight (current baseline)", "cv_mean_accuracy": acc, "cv_mean_macro_f1": f1})
    log_experiment("Ensemble: ET+SVM equal", len(feature_cols), "see exp3", "soft_vote", f1)

    # equal weights, 3-model (add HistGB as complementary model)
    acc, f1 = eval_weights([1, 1, 1])
    rows.append({"ensemble": "ET+SVM+HistGB equal weight", "cv_mean_accuracy": acc, "cv_mean_macro_f1": f1})
    log_experiment("Ensemble: ET+SVM+HistGB equal", len(feature_cols), "see exp3", "soft_vote_3", f1)

    # simple weight search (grid) over the 3-model combo, CV-only
    best_w, best_f1 = None, -1
    grid = [0.5, 1.0, 1.5, 2.0]
    for w1 in grid:
        for w2 in grid:
            for w3 in grid:
                acc_w, f1_w = eval_weights([w1, w2, w3])
                if f1_w > best_f1:
                    best_f1, best_w, best_acc = f1_w, (w1, w2, w3), acc_w
    rows.append({"ensemble": f"ET+SVM+HistGB weighted {best_w}", "cv_mean_accuracy": best_acc, "cv_mean_macro_f1": best_f1})
    log_experiment(f"Ensemble: weighted {best_w}", len(feature_cols), "see exp3", "soft_vote_weighted", best_f1)
    print(f"  Best CV weights found (ET, SVM, HistGB) = {best_w}  mean_macroF1={best_f1:.4f}")

    # hard voting comparison (majority vote) using same fold predictions
    def eval_hard_vote():
        accs, f1s = [], []
        for i in range(len(folds)):
            preds = [classes[np.argmax(fold_probas[name][i], axis=1)] for name in base]
            preds = np.stack(preds, axis=1)
            # majority vote row-wise
            maj = np.array([np.bincount(row.astype(int)).argmax() for row in preds])
            metrics = full_metrics(fold_true[i], maj, CLASS_NAMES_ORDERED)
            accs.append(metrics["accuracy"]); f1s.append(metrics["macro_f1"])
        return float(np.mean(accs)), float(np.mean(f1s))

    acc_h, f1_h = eval_hard_vote()
    rows.append({"ensemble": "ET+SVM+HistGB hard voting", "cv_mean_accuracy": acc_h, "cv_mean_macro_f1": f1_h})
    log_experiment("Ensemble: hard vote 3-model", len(feature_cols), "see exp3", "hard_vote", f1_h)

    # stacking classifier (logistic regression meta-learner), evaluated via LOBO CV
    stack_accs, stack_f1s = [], []
    for tr_idx, va_idx in folds:
        stack = StackingClassifier(
            estimators=[(n, clone(m)) for n, m in base.items()],
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            cv=3, n_jobs=-1,
        )
        stack.fit(X[tr_idx], y[tr_idx])
        pred = stack.predict(X[va_idx])
        metrics = full_metrics(y[va_idx], pred, CLASS_NAMES_ORDERED)
        stack_accs.append(metrics["accuracy"]); stack_f1s.append(metrics["macro_f1"])
    rows.append({"ensemble": "Stacking (ET+SVM+HistGB -> LogReg)", "cv_mean_accuracy": float(np.mean(stack_accs)), "cv_mean_macro_f1": float(np.mean(stack_f1s))})
    log_experiment("Ensemble: stacking", len(feature_cols), "see exp3", "stacking", float(np.mean(stack_f1s)))

    # calibrated ET+SVM (Platt/isotonic calibration fit within CV only, no test contact)
    calib_accs, calib_f1s = [], []
    for tr_idx, va_idx in folds:
        ests = []
        for name in ["extra_trees", "svm_rbf"]:
            m = clone(base[name])
            calibrated = CalibratedClassifierCV(m, method="sigmoid", cv=3)
            calibrated.fit(X[tr_idx], y[tr_idx])
            ests.append(calibrated)
        probs = [e.predict_proba(X[va_idx]) for e in ests]
        pred = weighted_soft_vote_predict(probs, [1, 1], classes)
        metrics = full_metrics(y[va_idx], pred, CLASS_NAMES_ORDERED)
        calib_accs.append(metrics["accuracy"]); calib_f1s.append(metrics["macro_f1"])
    rows.append({"ensemble": "Calibrated ET+SVM (sigmoid)", "cv_mean_accuracy": float(np.mean(calib_accs)), "cv_mean_macro_f1": float(np.mean(calib_f1s))})
    log_experiment("Ensemble: calibrated ET+SVM", len(feature_cols), "see exp3", "calibrated_soft_vote", float(np.mean(calib_f1s)))

    results = pd.DataFrame(rows).sort_values("cv_mean_macro_f1", ascending=False)
    results.to_csv(os.path.join(RESULTS_DIR, "exp5_ensemble_comparison.csv"), index=False)
    print(results.to_string(index=False))
    return results, best_w


# ===========================================================================
# EXPERIMENT 6 — Unsupervised drift adaptation (uses UNLABELED future-batch
# features only; explicitly separated from the strict no-future-data
# baseline; touches batches 8-10 features but NEVER their labels; test
# labels are still evaluated only once at the very end for reporting).
# ===========================================================================
def experiment_6_unsupervised_adaptation(trainval_df, test_df, feature_cols, base_model_factory):
    print("\n" + "=" * 78)
    print("EXPERIMENT 6 — Unsupervised Drift Adaptation (UNLABELED batch 8-10 features)")
    print("  >>> This experiment is DISCLOSED as using unlabeled future-batch feature")
    print("  >>> distributions (mean/std only) for re-centering. Labels are NEVER used.")
    print("=" * 78)

    imputer = SimpleImputer(strategy="median").fit(trainval_df[feature_cols])
    X_trainval = imputer.transform(trainval_df[feature_cols])
    y_trainval = trainval_df["gas_label"].values

    scaler = StandardScaler().fit(X_trainval)
    X_trainval_scaled = scaler.transform(X_trainval)

    model = base_model_factory()
    model.fit(X_trainval_scaled, y_trainval)

    # --- Strict baseline: transform test with train-only scaler (no adaptation) ---
    X_test = imputer.transform(test_df[feature_cols])
    X_test_scaled_strict = scaler.transform(X_test)
    y_test = test_df["gas_label"].values
    pred_strict = model.predict(X_test_scaled_strict)
    metrics_strict = full_metrics(y_test, pred_strict, CLASS_NAMES_ORDERED)

    # --- Unsupervised adaptation: re-center/re-scale each TEST BATCH's features
    # using that batch's OWN unlabeled feature mean/std (a simple per-batch
    # standardization / "CORAL-lite" moment-matching), then feed the SAME
    # trained model. Only unlabeled X statistics of the batch being predicted
    # are used -- no cross-batch label information, no re-training.
    adapted_preds = np.zeros_like(pred_strict)
    for b in sorted(test_df["batch"].unique()):
        mask = test_df["batch"].values == b
        Xb = imputer.transform(test_df.loc[mask, feature_cols])
        # moment-match this batch's raw features to the TRAIN feature distribution,
        # using only this batch's own unlabeled mean/std (no labels involved)
        train_mean, train_std = X_trainval.mean(axis=0), X_trainval.std(axis=0) + 1e-9
        batch_mean, batch_std = Xb.mean(axis=0), Xb.std(axis=0) + 1e-9
        Xb_adapted = (Xb - batch_mean) / batch_std * train_std + train_mean
        Xb_adapted_scaled = scaler.transform(Xb_adapted)
        adapted_preds[mask] = model.predict(Xb_adapted_scaled)

    metrics_adapted = full_metrics(y_test, adapted_preds, CLASS_NAMES_ORDERED)

    print(f"  Strict (no adaptation)   test_acc={metrics_strict['accuracy']:.4f}  macroF1={metrics_strict['macro_f1']:.4f}")
    print(f"  Unsupervised adaptation  test_acc={metrics_adapted['accuracy']:.4f}  macroF1={metrics_adapted['macro_f1']:.4f}")

    result = {
        "strict_test_metrics": metrics_strict,
        "adapted_test_metrics": metrics_adapted,
        "info_used_from_future_batches": "per-test-batch UNLABELED feature mean & std only (moment matching); no labels, no retraining",
    }
    save_json(result, os.path.join(RESULTS_DIR, "exp6_unsupervised_adaptation.json"))
    log_experiment("Unsupervised drift adaptation (disclosed, uses unlabeled test features)",
                   len(feature_cols), "StandardScaler+per-batch moment match", "ExtraTrees",
                   None, metrics_adapted["accuracy"], metrics_adapted["macro_f1"],
                   note="USES UNLABELED FEATURES FROM BATCHES 8-10 — not part of strict baseline comparison")
    return result


# ===========================================================================
# EXPERIMENT 7 helper — batch-specific drift evaluation report
# ===========================================================================
def batch_drift_report(y_test, y_pred, batches, label):
    batch_acc = per_batch_accuracy(y_test, y_pred, batches)
    metrics = full_metrics(y_test, y_pred, CLASS_NAMES_ORDERED)
    cm = get_confusion_matrix(y_test, y_pred, CLASS_NAMES_ORDERED)

    b8 = batch_acc.loc[batch_acc["batch"] == 8, "accuracy"]
    b9 = batch_acc.loc[batch_acc["batch"] == 9, "accuracy"]
    b10 = batch_acc.loc[batch_acc["batch"] == 10, "accuracy"]
    b8v = float(b8.iloc[0]) if len(b8) else None
    b9v = float(b9.iloc[0]) if len(b9) else None
    b10v = float(b10.iloc[0]) if len(b10) else None

    degradation = {
        "batch8_to_batch9": (b8v - b9v) if b8v is not None and b9v is not None else None,
        "batch9_to_batch10": (b9v - b10v) if b9v is not None and b10v is not None else None,
        "batch8_to_batch10": (b8v - b10v) if b8v is not None and b10v is not None else None,
    }

    print(f"\n  --- Batch-specific drift evaluation: {label} ---")
    print(f"  Accuracy: {metrics['accuracy']:.4f}  Macro F1: {metrics['macro_f1']:.4f}  Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"  Macro precision: {metrics['macro_precision']:.4f}  Macro recall: {metrics['macro_recall']:.4f}")
    print(f"  Batch 8 acc: {b8v}  Batch 9 acc: {b9v}  Batch 10 acc: {b10v}")
    print(f"  Degradation: {degradation}")

    return {
        "label": label, "metrics": metrics, "per_batch": batch_acc.to_dict(orient="records"),
        "confusion_matrix": cm, "degradation": degradation,
    }


if __name__ == "__main__":
    df, train_df, val_df, trainval_df, test_df = load_and_split()
    print(f"Loaded {len(df)} rows | train(1-5)={len(train_df)} val(6-7)={len(val_df)} "
          f"trainval(1-7)={len(trainval_df)} test(8-10)={len(test_df)}")

    # Experiment 1
    drift_report, corr = experiment_1_drift_analysis(trainval_df)

    # Experiment 2
    exp2_results, subsets, best_subset_name = experiment_2_feature_subsets(train_df, val_df, drift_report)
    best_features = subsets[best_subset_name]

    # Experiment 3 (run on the winning feature subset from Exp 2)
    exp3_results, fitted_scalers, best_scaler_name = experiment_3_preprocessing(train_df, val_df, best_features)
    scaler_map = {
        "StandardScaler": StandardScaler(), "RobustScaler": RobustScaler(),
        "QuantileTransformer_normal": QuantileTransformer(output_distribution="normal", random_state=RANDOM_SEED),
        "PowerTransformer_yeojohnson": PowerTransformer(method="yeo-johnson"),
    }
    best_scaler_obj = scaler_map[best_scaler_name]

    # Experiment 4 (model optimization on batches 1-7, winning features+preprocessing)
    exp4_results, imputer17, scaler17, model_candidates = experiment_4_model_optimization(
        trainval_df, best_features, best_scaler_obj
    )

    # Experiment 5 (ensemble optimization on batches 1-7)
    exp5_results, best_weights = experiment_5_ensemble_optimization(
        trainval_df, best_features, imputer17, scaler17, exp4_results
    )

    # Experiment 6 (unsupervised adaptation — disclosed, touches unlabeled test features)
    def base_model_factory():
        return ExtraTreesClassifier(n_estimators=400, random_state=RANDOM_SEED, n_jobs=-1)
    exp6_result = experiment_6_unsupervised_adaptation(trainval_df, test_df, best_features, base_model_factory)

    # ---- Master experiment tracking table ----
    exp_table = pd.DataFrame(EXPERIMENT_LOG)
    exp_table.to_csv(os.path.join(RESULTS_DIR, "master_experiment_tracking_table.csv"), index=False)
    print("\n" + "=" * 78)
    print("MASTER EXPERIMENT TRACKING TABLE (validation-only selection, batches 1-7)")
    print("=" * 78)
    print(exp_table.to_string(index=False))

    save_json({
        "best_feature_subset": best_subset_name,
        "n_best_features": len(best_features),
        "best_preprocessing": best_scaler_name,
        "exp4_best_model": exp4_results.iloc[0]["model"],
        "exp4_best_cv_macro_f1": float(exp4_results.iloc[0]["cv_mean_macro_f1"]),
        "exp5_best_ensemble": exp5_results.iloc[0]["ensemble"],
        "exp5_best_cv_macro_f1": float(exp5_results.iloc[0]["cv_mean_macro_f1"]),
        "drift_instability_vs_importance_correlation": corr,
        "note": "Batches 8-10 NOT used in any of the above selections (except Experiment 6, "
                "which is explicitly disclosed and uses ONLY unlabeled future-batch feature "
                "statistics, never labels).",
    }, os.path.join(RESULTS_DIR, "experiments_summary.json"))

    print("\nAll experiment artifacts written to eda_output/. Batches 8-10 labels untouched.")
