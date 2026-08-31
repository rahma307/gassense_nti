"""
app.py — GasSense Flask dashboard + REST API.

This file only wires up HTTP routes. It never:
  - retrains or reconfigures the model,
  - re-implements preprocessing/scaling/prediction (see services/prediction_service.py
    and src/predict.py for the single source of truth),
  - hard-codes any metric (see services/data_service.py, which reads every
    number from artifacts/model_metadata.json and eda_output/*.csv).
"""
from __future__ import annotations

import os
import sys

from flask import Flask, render_template, request, jsonify, send_file, abort
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from services import data_service as ds  # noqa: E402
from services import prediction_service as ps  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25MB upload cap


# ----------------------------------------------------------------------
# Dashboard pages
# ----------------------------------------------------------------------

@app.route("/")
def home():
    try:
        overview = ds.get_overview()
        return render_template("overview.html", active_page="overview", overview=overview)
    except Exception as exc:
        return render_template("error.html", message=str(exc)), 500


@app.route("/performance")
def performance():
    try:
        data = {
            "validation_comparison": ds.get_model_comparison_validation(),
            "cv_comparison": ds.get_cv_comparison(),
            "final_test_metrics": ds.get_final_test_metrics(),
            "classification_report": ds.get_classification_report(),
            "confusion_matrix": ds.get_confusion_matrix(),
            "feature_importance": ds.get_feature_importance(15),
            "metadata": ds.get_metadata(),
        }
        return render_template("performance.html", active_page="performance", data=data)
    except Exception as exc:
        return render_template("error.html", message=str(exc)), 500


@app.route("/drift")
def drift():
    try:
        data = {
            "status": ds.get_drift_status(),
            "per_batch": ds.get_per_batch_test_accuracy(),
            "mean_shift": ds.get_mean_shift_by_batch(),
        }
        return render_template("drift.html", active_page="drift", data=data)
    except Exception as exc:
        return render_template("error.html", message=str(exc)), 500


@app.route("/drift-features")
def drift_features():
    try:
        data = {
            "top_features": ds.get_top_drift_features(20),
        }
        return render_template("drift_features.html", active_page="drift_features", data=data)
    except Exception as exc:
        return render_template("error.html", message=str(exc)), 500


@app.route("/predict")
def predict_page():
    return render_template("predict.html", active_page="predict")


@app.route("/eda")
def eda():
    try:
        data = {
            "summary": ds.get_eda_summary(),
            "sensor_stats": ds.get_sensor_statistics(8),
            "pipeline": ds.get_pipeline_stats(),
        }
        return render_template("eda.html", active_page="eda", data=data)
    except Exception as exc:
        return render_template("error.html", message=str(exc)), 500


@app.route("/about")
def about():
    return render_template("about.html", active_page="about", metadata=ds.get_metadata())


# ----------------------------------------------------------------------
# File downloads (templates / examples / results)
# ----------------------------------------------------------------------

@app.route("/download-template")
def download_template():
    path = os.path.join(ARTIFACT_DIR, "csv_template.csv")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, as_attachment=True, download_name="gassense_csv_template.csv")


@app.route("/download-example")
def download_example():
    path = os.path.join(ARTIFACT_DIR, "example_sensor_readings.csv")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, as_attachment=True, download_name="gassense_example_readings.csv")


@app.route("/download-results/<result_id>")
def download_results(result_id):
    df = ps.get_cached_results(result_id)
    if df is None:
        abort(404)
    buffer_path = f"/tmp/gassense_results_{result_id}.csv"
    df.to_csv(buffer_path, index=False)
    return send_file(buffer_path, as_attachment=True, download_name=f"gassense_predictions_{result_id}.csv")


# ----------------------------------------------------------------------
# Prediction endpoints used by the Predict page (also documented as a
# public API below)
# ----------------------------------------------------------------------

@app.route("/predict-upload", methods=["POST"])
def predict_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "No file was uploaded."}), 400
    result = ps.run_csv_prediction(request.files["file"])
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


@app.route("/predict-manual", methods=["POST"])
def predict_manual():
    payload = request.get_json(silent=True) or {}
    features = payload.get("features", {})
    result = ps.run_manual_prediction(features)
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


# ----------------------------------------------------------------------
# REST API (documented in README) — shares the same prediction logic
# ----------------------------------------------------------------------

@app.route("/api/health")
def api_health():
    try:
        model = ps.predict_module.GasSenseModel.instance()
        return jsonify({
            "status": "ok",
            "model_loaded": model.model is not None,
            "n_features_expected": len(ps.EXPECTED_ALL_FEATURES),
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/model-info")
def api_model_info():
    return jsonify(ds.get_metadata())


@app.route("/api/metrics")
def api_metrics():
    return jsonify({
        "overview": ds.get_overview(),
        "validation_comparison": ds.get_model_comparison_validation(),
        "cv_comparison": ds.get_cv_comparison(),
        "final_test_metrics": ds.get_final_test_metrics(),
    })


@app.route("/api/drift")
def api_drift():
    return jsonify({
        "status": ds.get_drift_status(),
        "per_batch_accuracy": ds.get_per_batch_test_accuracy(),
        "mean_shift_by_batch": ds.get_mean_shift_by_batch(),
        "top_drift_features": ds.get_top_drift_features(20),
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    samples = payload.get("samples", [])
    result = ps.run_json_prediction(samples)
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


@app.route("/api/example-row")
def api_example_row():
    """Small convenience endpoint (not in the original API list) used only by
    the manual-input form's 'Load Example Values' button. Read-only, no
    prediction is run here."""
    features = ps.get_example_row()
    if features is None:
        return jsonify({"ok": False, "message": "Example file not found."}), 404
    return jsonify({"ok": True, "features": features})


@app.route("/api/predict/csv", methods=["POST"])
def api_predict_csv():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "No file provided (expected multipart field 'file')."}), 400
    result = ps.run_csv_prediction(request.files["file"])
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


# ----------------------------------------------------------------------
# Error handlers
# ----------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", message="Page not found."), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "message": "File is too large (max 25MB)."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)
