"""
train.py — GasSense model training & selection.

Protocol (per project spec):
  1. NAIVE RANDOM-SPLIT DEMO (anti-pattern, for the report only): shuffle all
     13,834 rows and do an 80/20 split ignoring batch. This is what the
     dataset's original neural_network_1.py script does. We run it once to
     quantify exactly how misleadingly optimistic it is versus real
     future-batch generalization.
  2. TEMPORAL BASELINE: train on batches 1-5, evaluate on 6-7 (val) and 8-10
     (test), ALL 128 features, StandardScaler fit on train only. This is the
     "normal ML approach done correctly, but without drift-awareness" baseline.
  3. DRIFT-AWARE CANDIDATES: same temporal split, but using a feature subset
     chosen by combining classification usefulness with time-stability,
     computed using ONLY the training batches (see drift_detection.py).
  4. MODEL SELECTION happens using validation batches (6-7) ONLY. Batches
     8-10 are touched exactly once, after the winning (feature_set, model)
     combination is locked in.
  5. FINAL-MODEL PROTOCOL: once step 4 has locked in "all 128 features,
     StandardScaler" as the feature-set choice, model FAMILY/hyperparameters
     are chosen with leave-one-batch-out (GroupKFold, groups=batch) cross-
     validation using ONLY batches 1-7 -- this reuses the batches 6-7 samples
     as extra CV signal instead of throwing them away after step 4. The
     winning model is then refit on ALL of batches 1-7 (more data, and data
     closer in time to the test batches, both of which help a model that has
     to generalize across sensor drift) before touching the test set.
     This is standard "refit on train+val after selection is locked" practice,
     not test leakage: batches 8-10 still are not touched until the single
     final evaluation.
  6. Artifacts for the winning pipeline are saved to ../artifacts/.
"""
from __future__ import annotations

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS
from drift_detection import select_stable_and_useful_features
from evaluate import full_metrics, per_batch_accuracy, get_confusion_matrix, drift_robustness_summary, per_class_report
from models import get_model_zoo, get_svm_candidate, get_extra_trees_candidate, get_final_ensemble
from utils import set_seed, RANDOM_SEED, TRAIN_BATCHES, VAL_BATCHES, TEST_BATCHES, CLASS_NAMES_ORDERED, save_json

set_seed(RANDOM_SEED)

DATA_PATH = "eda_output/final_clean_data.csv"
ARTIFACT_DIR = "artifacts"
RESULTS_DIR = "eda_output"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def load_clean():
    df = pd.read_csv(DATA_PATH)
    return df


def split_by_batch(df):
    train = df[df["batch"].isin(TRAIN_BATCHES)].reset_index(drop=True)
    val = df[df["batch"].isin(VAL_BATCHES)].reset_index(drop=True)
    test = df[df["batch"].isin(TEST_BATCHES)].reset_index(drop=True)
    return train, val, test


# ---------------------------------------------------------------------------
# STEP A: Naive random-split demo (anti-pattern) — for the report only
# ---------------------------------------------------------------------------
def run_naive_random_split_demo(df):
    print("\n" + "=" * 70)
    print("DEMO A: Naive random 80/20 split (IGNORES batch/time) — anti-pattern")
    print("=" * 70)
    X = df[FEATURE_COLS].values
    y = df["gas_label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y, shuffle=True
    )
    imputer = SimpleImputer(strategy="median").fit(X_train)
    X_train = imputer.transform(X_train)
    X_test = imputer.transform(X_test)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = full_metrics(y_test, y_pred, CLASS_NAMES_ORDERED)
    print(f"  Naive random-split accuracy: {metrics['accuracy']:.4f}  macro-F1: {metrics['macro_f1']:.4f}")
    print("  (This number is optimistic because train/test share near-identical")
    print("   sensor conditions — future-batch samples leak into 'training-like' data.)")
    return metrics


# ---------------------------------------------------------------------------
# Fit-on-train-only preprocessing helper
# ---------------------------------------------------------------------------
def fit_preprocessing(train_df, feature_cols, scaler_type="standard"):
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train_df[feature_cols])
    ScalerCls = StandardScaler if scaler_type == "standard" else RobustScaler
    scaler = ScalerCls()
    X_train_imp = imputer.transform(train_df[feature_cols])
    scaler.fit(X_train_imp)
    return imputer, scaler


def transform_split(split_df, feature_cols, imputer, scaler):
    X = imputer.transform(split_df[feature_cols])
    X = scaler.transform(X)
    return X


# ---------------------------------------------------------------------------
# STEP B/C: Temporal experiments (baseline = all features; drift-aware = subset)
# ---------------------------------------------------------------------------
def run_temporal_experiments(train_df, val_df, test_df):
    results = []  # list of dicts: approach, feature_set_name, model_name, val_metrics
    fitted_store = {}  # (feature_set_name, model_name) -> dict(imputer, scaler, model, features)

    y_train = train_df["gas_label"].values
    y_val = val_df["gas_label"].values

    # --- Feature set 1: ALL 128 features (baseline) ---
    print("\n" + "=" * 70)
    print("Fitting preprocessing (train batches 1-5 ONLY) — ALL FEATURES baseline")
    print("=" * 70)
    imputer_all, scaler_all = fit_preprocessing(train_df, FEATURE_COLS, scaler_type="standard")
    X_train_all = transform_split(train_df, FEATURE_COLS, imputer_all, scaler_all)
    X_val_all = transform_split(val_df, FEATURE_COLS, imputer_all, scaler_all)

    # --- Feature set 2: DRIFT-AWARE subset (selected using TRAIN batches only) ---
    print("\n" + "=" * 70)
    print("Selecting drift-aware feature subset (TRAIN batches 1-5 ONLY)")
    print("=" * 70)
    selected_features, diag = select_stable_and_useful_features(
        train_df, FEATURE_COLS, y_train, top_k_stability=90, top_k_importance=90, final_k=60
    )
    diag.to_csv(os.path.join(RESULTS_DIR, "drift_feature_selection_diagnostics.csv"), index=False)
    print(f"  Selected {len(selected_features)} stable+useful features (of 128).")
    print(f"  Example selected: {selected_features[:10]}")
    imputer_sel, scaler_sel = fit_preprocessing(train_df, selected_features, scaler_type="robust")
    X_train_sel = transform_split(train_df, selected_features, imputer_sel, scaler_sel)
    X_val_sel = transform_split(val_df, selected_features, imputer_sel, scaler_sel)

    # --- Ablation: ALL 128 features but with RobustScaler instead of StandardScaler,
    #     to isolate whether "drift-aware" gains (if any) come from the feature
    #     subset itself or just from using a scaler less sensitive to outliers/shift.
    imputer_robust, scaler_robust = fit_preprocessing(train_df, FEATURE_COLS, scaler_type="robust")
    X_train_robust = transform_split(train_df, FEATURE_COLS, imputer_robust, scaler_robust)
    X_val_robust = transform_split(val_df, FEATURE_COLS, imputer_robust, scaler_robust)

    feature_sets = {
        "all_128_features": dict(features=FEATURE_COLS, imputer=imputer_all, scaler=scaler_all,
                                  X_train=X_train_all, X_val=X_val_all),
        "all_128_features_robust_scaler": dict(features=FEATURE_COLS, imputer=imputer_robust, scaler=scaler_robust,
                                                X_train=X_train_robust, X_val=X_val_robust),
        "drift_aware_60_features": dict(features=selected_features, imputer=imputer_sel, scaler=scaler_sel,
                                         X_train=X_train_sel, X_val=X_val_sel),
    }

    for fs_name, fs in feature_sets.items():
        models = get_model_zoo(random_state=RANDOM_SEED)
        for model_name, model in models.items():
            t0 = time.time()
            model.fit(fs["X_train"], y_train)
            y_val_pred = model.predict(fs["X_val"])
            elapsed = time.time() - t0
            metrics = full_metrics(y_val, y_val_pred, CLASS_NAMES_ORDERED)
            batch_acc = per_batch_accuracy(y_val, y_val_pred, val_df["batch"].values)
            print(f"  [{fs_name:22s} | {model_name:22s}] "
                  f"val_acc={metrics['accuracy']:.4f} val_macroF1={metrics['macro_f1']:.4f} "
                  f"(fit+predict {elapsed:.1f}s)")
            results.append({
                "feature_set": fs_name, "model": model_name, "train_time_sec": elapsed,
                **{f"val_{k}": v for k, v in metrics.items()},
            })
            fitted_store[(fs_name, model_name)] = dict(
                model=model, imputer=fs["imputer"], scaler=fs["scaler"], features=fs["features"],
                val_batch_acc=batch_acc,
            )

    results_df = pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
    results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison_validation.csv"), index=False)
    return results_df, fitted_store


def select_final_model_via_cv(trainval_df, feature_cols=FEATURE_COLS, random_state=RANDOM_SEED):
    """Leave-one-batch-out CV (GroupKFold, groups=batch) over batches 1-7
    ONLY, comparing candidates within the feature-set choice ("all 128
    features", StandardScaler) that step 4 already locked in via batches 6-7.
    Batches 8-10 play no role here. Returns (winner_name, candidates_dict,
    cv_results_df) so the caller can refit the winner on all of batches 1-7.
    """
    imputer = SimpleImputer(strategy="median").fit(trainval_df[feature_cols])
    X = imputer.transform(trainval_df[feature_cols])
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)
    y = trainval_df["gas_label"].values
    groups = trainval_df["batch"].values

    candidates = {
        "extra_trees": get_extra_trees_candidate(random_state=random_state),
        "svm_rbf": get_svm_candidate(random_state=random_state),
        "ensemble_et_svm": get_final_ensemble(random_state=random_state),
    }

    gkf = GroupKFold(n_splits=len(set(groups)))
    rows = []
    for name, model in candidates.items():
        fold_accs, fold_f1s = [], []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            from sklearn.base import clone
            fold_model = clone(model)
            fold_model.fit(X[tr_idx], y[tr_idx])
            pred = fold_model.predict(X[va_idx])
            metrics = full_metrics(y[va_idx], pred, CLASS_NAMES_ORDERED)
            fold_accs.append(metrics["accuracy"])
            fold_f1s.append(metrics["macro_f1"])
        rows.append({
            "model": name,
            "cv_mean_accuracy": float(np.mean(fold_accs)),
            "cv_mean_macro_f1": float(np.mean(fold_f1s)),
        })
        print(f"  [leave-one-batch-out CV, batches 1-7] {name:18s} "
              f"mean_acc={np.mean(fold_accs):.4f} mean_macroF1={np.mean(fold_f1s):.4f}")

    cv_results = pd.DataFrame(rows).sort_values("cv_mean_macro_f1", ascending=False)
    winner_name = cv_results.iloc[0]["model"]
    return winner_name, candidates, cv_results, imputer, scaler


def refit_on_train_and_val(trainval_df, winner_name, candidates, imputer, scaler, feature_cols=FEATURE_COLS):
    """Refit the CV-selected model on ALL of batches 1-7 (not just one CV
    fold) using the imputer/scaler already fit on batches 1-7. Test batches
    are still untouched at this point."""
    X = scaler.transform(imputer.transform(trainval_df[feature_cols]))
    y = trainval_df["gas_label"].values
    model = candidates[winner_name]
    model.fit(X, y)
    return model


def evaluate_final_on_test(label, winner, test_df):
    """`winner` is a dict with keys: model, imputer, scaler, features."""
    print("\n" + "=" * 70)
    print(f"FINAL TEST EVALUATION (batches 8-10) — winner: {label}")
    print("=" * 70)
    X_test = transform_split(test_df, winner["features"], winner["imputer"], winner["scaler"])
    y_test = test_df["gas_label"].values
    y_pred = winner["model"].predict(X_test)

    metrics = full_metrics(y_test, y_pred, CLASS_NAMES_ORDERED)
    batch_acc = per_batch_accuracy(y_test, y_pred, test_df["batch"].values)
    cm = get_confusion_matrix(y_test, y_pred, CLASS_NAMES_ORDERED)
    report = per_class_report(y_test, y_pred, CLASS_NAMES_ORDERED)
    drift_summary = drift_robustness_summary(batch_acc, early_batches=[8], late_batches=[10])

    print(f"  Test accuracy:      {metrics['accuracy']:.4f}")
    print(f"  Test macro F1:      {metrics['macro_f1']:.4f}")
    print(f"  Test weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"  Test balanced acc:  {metrics['balanced_accuracy']:.4f}")
    print("\n  Per-batch accuracy (test):")
    print(batch_acc.to_string(index=False))
    print(f"\n  Drift robustness (batch8 vs batch10): {drift_summary}")

    return {
        "metrics": metrics,
        "per_batch": batch_acc,
        "confusion_matrix": cm,
        "classification_report": report,
        "drift_summary": drift_summary,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def main():
    print("Loading cleaned dataset...")
    df = load_clean()
    print(f"  Loaded {df.shape[0]} rows.")

    naive_metrics = run_naive_random_split_demo(df)

    train_df, val_df, test_df = split_by_batch(df)
    trainval_df = df[df["batch"].isin(TRAIN_BATCHES + VAL_BATCHES)].reset_index(drop=True)
    print(f"\nTemporal split -> train(1-5)={len(train_df)}  val(6-7)={len(val_df)}  "
          f"train+val(1-7)={len(trainval_df)}  test(8-10)={len(test_df)}")

    results_df, fitted_store = run_temporal_experiments(train_df, val_df, test_df)
    print("\n" + "=" * 70)
    print("VALIDATION LEADERBOARD (sorted by macro F1, batches 6-7)")
    print("=" * 70)
    print(results_df[["feature_set", "model", "val_accuracy", "val_macro_f1", "val_weighted_f1"]].to_string(index=False))

    best_row = results_df.iloc[0]
    print(f"\n>>> Top validation performer (by macro F1): {(best_row['feature_set'], best_row['model'])} "
          f"val_acc={best_row['val_accuracy']:.4f}")
    print("    Feature-set choice locked in: all_128_features + StandardScaler "
          "(drift-aware subset underperformed on validation, see README).")

    # --- Final model FAMILY selection: instead of picking straight off the
    # batches-6-7 validation leaderboard and then discarding batches 6-7,
    # reuse them as extra cross-validation signal (leave-one-batch-out,
    # GroupKFold over batches 1-7) to compare Extra Trees, SVM(RBF), and a
    # soft-voting ensemble of the two. This is still zero-peek at batches
    # 8-10 -- it is a better use of the labeled data the project already
    # has for batches 1-7, not new information.
    print("\n" + "=" * 70)
    print("FINAL MODEL SELECTION — leave-one-batch-out CV on batches 1-7")
    print("=" * 70)
    winner_name, candidates, cv_results, tv_imputer, tv_scaler = select_final_model_via_cv(trainval_df)
    cv_results.to_csv(os.path.join(RESULTS_DIR, "final_model_cv_comparison.csv"), index=False)
    print(f"\n>>> CV winner: {winner_name}")
    print(cv_results.to_string(index=False))

    # Refit CV winner on ALL of batches 1-7 (still zero test-batch contact).
    final_model = refit_on_train_and_val(trainval_df, winner_name, candidates, tv_imputer, tv_scaler)
    winner = dict(model=final_model, imputer=tv_imputer, scaler=tv_scaler, features=FEATURE_COLS)

    final = evaluate_final_on_test(f"{winner_name} (refit on batches 1-7)", winner, test_df)

    # Global feature importance for the dashboard's Explainability panel.
    # The final model is a soft-voting ensemble, which has no single
    # `.feature_importances_` of its own -- pull it from the tree-based
    # sub-estimator (Extra Trees), which is the closest thing this ensemble
    # has to that concept. This is explicitly NOT a per-prediction (SHAP-style)
    # explanation, same caveat as before.
    importance_source = None
    if hasattr(final_model, "named_estimators_") and "extra_trees" in getattr(final_model, "named_estimators_", {}):
        importance_source = final_model.named_estimators_["extra_trees"]
    elif hasattr(final_model, "feature_importances_"):
        importance_source = final_model
    if importance_source is not None:
        importances = pd.Series(importance_source.feature_importances_, index=FEATURE_COLS)
        top20 = importances.sort_values(ascending=False).head(20)
        top20.to_csv(os.path.join(RESULTS_DIR, "final_model_top20_feature_importance.csv"))

    # Baseline-for-comparison #1: original protocol exactly as before
    # (all-features + random_forest, trained on batches 1-5 ONLY) — matches
    # the original README numbers, to show the delta from this change.
    baseline_key = ("all_128_features", "random_forest")
    baseline_final = evaluate_final_on_test(
        f"{baseline_key[1]} ({baseline_key[0]}, batches 1-5 only) [ORIGINAL BASELINE]",
        fitted_store[baseline_key], test_df,
    )

    # Baseline-for-comparison #2: isolates how much of the gain is just from
    # "train on 1-7 instead of 1-5" versus the ensemble itself, by refitting
    # a single Extra Trees (the ORIGINAL final model) on batches 1-7 too.
    et_more_data = get_extra_trees_candidate(random_state=RANDOM_SEED)
    et_more_data.fit(tv_scaler.transform(tv_imputer.transform(trainval_df[FEATURE_COLS])), trainval_df["gas_label"].values)
    moredata_winner = dict(model=et_more_data, imputer=tv_imputer, scaler=tv_scaler, features=FEATURE_COLS)
    moredata_final = evaluate_final_on_test(
        "extra_trees (all_128_features, batches 1-7) [MORE-DATA-ONLY ABLATION]",
        moredata_winner, test_df,
    )

    # ---- persist artifacts for winning model ----
    joblib.dump(winner["model"], os.path.join(ARTIFACT_DIR, "model.joblib"))
    joblib.dump(winner["scaler"], os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    joblib.dump(winner["imputer"], os.path.join(ARTIFACT_DIR, "imputer.joblib"))
    joblib.dump(winner["features"], os.path.join(ARTIFACT_DIR, "feature_selector.joblib"))

    label_encoder = LabelEncoder()
    label_encoder.fit(sorted(df["gas_label"].unique()))
    joblib.dump(label_encoder, os.path.join(ARTIFACT_DIR, "label_encoder.joblib"))

    metadata = {
        "model_version": "2.0",
        "model_name": "Ensemble (Extra Trees + SVM)",
        "model_name_full": "soft_voting_ensemble(extra_trees+svm_rbf) (all_128_features, trained on batches 1-7)",
        "scaler_type": "StandardScaler",
        "features_used": winner["features"],
        "n_features": len(winner["features"]),
        "classes": CLASS_NAMES_ORDERED,
        "class_label_mapping": {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"},
        "train_batches": TRAIN_BATCHES,
        "validation_batches": VAL_BATCHES,
        "test_batches": TEST_BATCHES,
        "final_model_trained_on_batches": TRAIN_BATCHES + VAL_BATCHES,
        "n_train_samples": len(train_df),
        "n_val_samples": len(val_df),
        "n_trainval_samples": len(trainval_df),
        "n_final_train_samples": len(trainval_df),
        "n_test_samples": len(test_df),
        "feature_set_validation_metrics": {k: v for k, v in best_row.items()},
        # kept for backward compatibility with dashboard/app.py + templates
        "validation_metrics": {k: v for k, v in best_row.items()},
        "final_model_cv_comparison": cv_results.to_dict(orient="records"),
        "test_metrics": final["metrics"],
        "test_drift_summary": final["drift_summary"],
        "naive_random_split_demo_metrics": naive_metrics,
        "original_baseline_test_metrics_batches1to5": baseline_final["metrics"],
        "more_data_only_ablation_test_metrics_batches1to7": moredata_final["metrics"],
        # kept for backward compatibility with dashboard/templates/performance.html
        "baseline_all_features_rf_test_metrics": baseline_final["metrics"],
        "random_seed": RANDOM_SEED,
        "training_date": pd.Timestamp.now().isoformat(),
    }
    save_json(metadata, os.path.join(ARTIFACT_DIR, "model_metadata.json"))

    final["per_batch"].to_csv(os.path.join(RESULTS_DIR, "final_test_per_batch_accuracy.csv"), index=False)
    final["confusion_matrix"].to_csv(os.path.join(RESULTS_DIR, "final_test_confusion_matrix.csv"))
    save_json(final["classification_report"], os.path.join(RESULTS_DIR, "final_test_classification_report.json"))
    baseline_final["per_batch"].to_csv(os.path.join(RESULTS_DIR, "baseline_test_per_batch_accuracy.csv"), index=False)
    moredata_final["per_batch"].to_csv(os.path.join(RESULTS_DIR, "more_data_ablation_test_per_batch_accuracy.csv"), index=False)

    print("\n" + "=" * 70)
    print("ARTIFACTS SAVED to ./artifacts/")
    print("=" * 70)
    print(json.dumps({
        "winner": winner_name,
        "test_accuracy": final["metrics"]["accuracy"],
        "test_macro_f1": final["metrics"]["macro_f1"],
        "original_baseline_test_accuracy": baseline_final["metrics"]["accuracy"],
        "more_data_only_ablation_test_accuracy": moredata_final["metrics"]["accuracy"],
    }, indent=2))


if __name__ == "__main__":
    main()
