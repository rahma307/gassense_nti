"""
tests/test_gassense.py — run with: PYTHONPATH=src python3 -m pytest tests/ -v
"""
import os
import sys
import numpy as np
import pandas as pd

try:
    import pytest
except ImportError:  # pytest not installed in this environment; tests can still
    # be run directly (see bottom of file) or once the user installs pytest
    # via requirements.txt. A tiny shim provides just what this file uses.
    class _PytestShim:
        class _Skipped(Exception):
            pass

        def skip(self, msg):
            raise self._Skipped(msg)

        def fixture(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator if not (args and callable(args[0])) else args[0]

    pytest = _PytestShim()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import load_all_batches, FEATURE_COLS
from preprocessing import clean_dataset
from predict import validate_input_df, predict_dataframe, GasSenseModel, EXPECTED_ALL_FEATURES
from drift_detection import compute_mean_shift, drift_stability_scores
from utils import TRAIN_BATCHES, VAL_BATCHES, TEST_BATCHES

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
EDA_DIR = os.path.join(os.path.dirname(__file__), "..", "eda_output")


# ---------------- Data tests ----------------
def test_raw_data_loads_and_matches_official_count():
    df = load_all_batches(DATA_DIR)
    assert df.shape[0] == 13910
    assert df.shape[1] == 132  # 128 features + gas_label + concentration + batch + gas_name (added after)


def test_cleaning_matches_reference_eda():
    df = load_all_batches(DATA_DIR)
    clean, log = clean_dataset(df, verbose=False)
    assert clean.shape[0] == 13834
    assert log["missing_values_removed"] == 0
    assert log["duplicate_rows_removed"] == 0
    assert log["infinite_values_removed"] == 0
    assert log["outlier_rows_removed"] == 76


def test_validate_rejects_missing_features():
    bad = pd.DataFrame({"feature_1": [1.0], "feature_2": [2.0]})
    ok, msg, info = validate_input_df(bad)
    assert not ok
    assert "missing" in msg.lower()


def test_validate_rejects_non_numeric():
    row = {f: [1.0] for f in EXPECTED_ALL_FEATURES}
    row["feature_1"] = ["not_a_number"]
    df = pd.DataFrame(row)
    ok, msg, info = validate_input_df(df)
    assert not ok
    assert "non-numeric" in msg.lower()


def test_validate_rejects_empty_csv():
    ok, msg, info = validate_input_df(pd.DataFrame())
    assert not ok
    assert "empty" in msg.lower()


def test_validate_accepts_valid_input_with_extra_columns():
    row = {f: [1.0] for f in EXPECTED_ALL_FEATURES}
    row["batch"] = [1]
    row["gas_label"] = [1]
    df = pd.DataFrame(row)
    ok, msg, info = validate_input_df(df)
    assert ok
    assert info["batch_column"] == "batch"
    assert info["label_column"] == "gas_label"


# ---------------- Prediction tests ----------------
@pytest.fixture(scope="module")
def example_df():
    path = os.path.join(ARTIFACT_DIR, "example_sensor_readings.csv")
    if not os.path.exists(path):
        pytest.skip("example_sensor_readings.csv not generated yet")
    return pd.read_csv(path)


def test_single_sample_prediction(example_df):
    ok, msg, info = validate_input_df(example_df.iloc[[0]])
    assert ok
    results = predict_dataframe(info["normalized_df"])
    assert len(results) == 1
    assert results.iloc[0]["predicted_gas"] in [
        "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"
    ]


def test_multi_sample_prediction(example_df):
    ok, msg, info = validate_input_df(example_df)
    assert ok
    results = predict_dataframe(info["normalized_df"])
    assert len(results) == len(example_df)


def test_probabilities_sum_to_one(example_df):
    ok, msg, info = validate_input_df(example_df)
    results = predict_dataframe(info["normalized_df"])
    prob_cols = [c for c in results.columns if c.startswith("probability_")]
    sums = results[prob_cols].sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6)


def test_output_labels_are_valid(example_df):
    ok, msg, info = validate_input_df(example_df)
    results = predict_dataframe(info["normalized_df"])
    assert set(results["predicted_label"].unique()).issubset({1, 2, 3, 4, 5, 6})


# ---------------- Pipeline / artifact tests ----------------
def test_artifacts_load_correctly():
    model = GasSenseModel.instance()
    assert model.model is not None
    assert model.scaler is not None
    assert model.imputer is not None
    assert len(model.features) > 0


def test_preprocessing_output_dimensions():
    model = GasSenseModel.instance()
    n_features = len(model.features)
    X = np.random.rand(5, n_features)
    X_scaled = model.scaler.transform(model.imputer.transform(X))
    assert X_scaled.shape == (5, n_features)


# ---------------- Drift tests ----------------
def test_drift_metric_functions_return_valid_values():
    df = load_all_batches(DATA_DIR)
    clean, _ = clean_dataset(df, verbose=False)
    shift = compute_mean_shift(clean, FEATURE_COLS)
    assert shift.notna().sum() > 0
    assert (shift.dropna() >= 0).all()


def test_batch_comparison_works():
    df = load_all_batches(DATA_DIR)
    clean, _ = clean_dataset(df, verbose=False)
    train = clean[clean["batch"].isin([1, 2, 3, 4, 5])]
    scores = drift_stability_scores(train, FEATURE_COLS)
    assert len(scores) == len(FEATURE_COLS)
    assert (scores >= 0).all()


# ---------------- Temporal-protocol / leakage-audit tests ----------------
def test_temporal_split_is_disjoint_and_covers_all_batches():
    """Train/val/test batch sets must never overlap and must cover 1-10."""
    train_set, val_set, test_set = set(TRAIN_BATCHES), set(VAL_BATCHES), set(TEST_BATCHES)
    assert train_set == {1, 2, 3, 4, 5}
    assert val_set == {6, 7}
    assert test_set == {8, 9, 10}
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(1, 11))


def test_saved_model_metadata_matches_locked_temporal_protocol():
    """The artifacts actually shipped must have been trained only on
    batches 1-7 and evaluated on 8-10, matching utils.py's constants."""
    import json
    meta_path = os.path.join(ARTIFACT_DIR, "model_metadata.json")
    with open(meta_path) as f:
        meta = json.load(f)
    assert meta["train_batches"] == TRAIN_BATCHES
    assert meta["validation_batches"] == VAL_BATCHES
    assert meta["test_batches"] == TEST_BATCHES
    assert sorted(meta["final_model_trained_on_batches"]) == sorted(TRAIN_BATCHES + VAL_BATCHES)
    # test batches must never appear in the batches the final model was trained on
    assert set(meta["final_model_trained_on_batches"]).isdisjoint(set(TEST_BATCHES))


def test_experiment_tracking_table_has_no_test_batch_selection_signal():
    """Every row in the master experiment tracking table produced by
    src/experiments.py (Experiments 1-5) must be selectable using only
    validation_macro_f1 (batches 1-7) — none of the rows used for pipeline
    selection may report a test metric, since batches 8-10 must never be
    used to choose the best experiment. The one disclosed exception is the
    unsupervised-adaptation experiment, which is explicitly excluded here."""
    table_path = os.path.join(EDA_DIR, "master_experiment_tracking_table.csv")
    if not os.path.exists(table_path):
        pytest.skip("experiments.py has not been run in this environment")
    table = pd.read_csv(table_path)
    disclosed = table["experiment"].str.contains("Unsupervised", case=False, na=False)
    selection_rows = table[~disclosed]
    assert selection_rows["test_accuracy"].isna().all(), (
        "A pipeline-selection experiment reported a test_accuracy — this would mean "
        "batches 8-10 influenced model/feature/preprocessing selection."
    )


# ---------------------------------------------------------------------------
# Standalone runner: lets this file run with plain `python3 test_gassense.py`
# in environments without pytest installed (this project uses pytest when
# available; this fallback exists purely so `tests/` is runnable everywhere).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys as _sys

    no_fixture_tests = [
        test_raw_data_loads_and_matches_official_count,
        test_cleaning_matches_reference_eda,
        test_validate_rejects_missing_features,
        test_validate_rejects_non_numeric,
        test_validate_rejects_empty_csv,
        test_validate_accepts_valid_input_with_extra_columns,
        test_artifacts_load_correctly,
        test_preprocessing_output_dimensions,
        test_drift_metric_functions_return_valid_values,
        test_batch_comparison_works,
        test_temporal_split_is_disjoint_and_covers_all_batches,
        test_saved_model_metadata_matches_locked_temporal_protocol,
        test_experiment_tracking_table_has_no_test_batch_selection_signal,
    ]
    fixture_tests = [
        test_single_sample_prediction,
        test_multi_sample_prediction,
        test_probabilities_sum_to_one,
        test_output_labels_are_valid,
    ]

    _example_path = os.path.join(ARTIFACT_DIR, "example_sensor_readings.csv")
    _example_df = pd.read_csv(_example_path) if os.path.exists(_example_path) else None

    passed, failed, skipped = 0, 0, 0
    for fn in no_fixture_tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed += 1

    for fn in fixture_tests:
        if _example_df is None:
            print(f"SKIP  {fn.__name__} (no example_sensor_readings.csv)")
            skipped += 1
            continue
        try:
            fn(_example_df)
            print(f"PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    _sys.exit(1 if failed else 0)
