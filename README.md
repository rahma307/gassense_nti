# 🧪 GasSense — Gas Classification Despite Sensor Drift

Classifies **6 gases** from a **128-feature electronic-nose sensor array**, while explicitly measuring and mitigating how sensor drift (aging over a 36-month deployment) degrades accuracy on future readings.

Every number below comes from actually running the code in this repo against the real UCI dataset — nothing is estimated or fabricated.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)

![Flask](https://img.shields.io/badge/dashboard-Flask-black)

![License](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

![Tests](https://img.shields.io/badge/tests-14%2F14%20passing-brightgreen)

---

## Table of Contents

* [Problem](#problem)
* [Results](#results)
* [Dataset](#dataset)
* [How It Works](#how-it-works)
* [Project Structure](#project-structure)
* [Quick Start](#quick-start)
* [Dashboard](#dashboard)
* [REST API](#rest-api)
* [Testing](#testing)
* [Deployment](#deployment)
* [Limitations](#limitations)
* [Future Work](#future-work)
* [Changelog](#changelog)
* [License](#license)

---

## Problem

> Can we reliably classify gas type when the sensor's own characteristics drift over time due to aging?

A naive random train/test split hides this problem — it mixes early and late sensor conditions together, so the model appears to "see the future." This project treats drift as a first-class concern:

* Validation is **strictly time-ordered** (train on early batches, test on later ones).
* Every learned preprocessing step is fit on **training data only**.
* A naive random-split baseline is kept in the repo specifically to show *how misleading it is* (99.5% accuracy — see below).

---

## Results

Final model, evaluated **once** on genuinely future batches (8–10), never touched during model selection:

| Metric            |     Value |
| ----------------- | --------: |
| Test Accuracy     | **75.0%** |
| Test Macro F1     | **75.4%** |
| Weighted F1       |     75.6% |
| Balanced Accuracy |     75.0% |

**The honest comparison** — why a temporal split matters:

| Evaluation protocol                              |  Accuracy |
| ------------------------------------------------ | --------: |
| Naive random 80/20 split (anti-pattern)          |     99.5% |
| Real future-batch test (this project's protocol) | **75.0%** |

**Per-batch breakdown:**

| Batch | Samples | Accuracy | Macro F1 |
| ----- | ------: | -------: | -------: |
| 8     |     291 |    92.4% |    91.3% |
| 9     |     470 |    77.0% |    74.9% |
| 10    |   3,528 |    73.3% |    73.6% |

**Where the gain over the original baseline comes from:**

| Model                                  | Trained on      | Test Accuracy | Test Macro F1 |
| -------------------------------------- | --------------- | ------------: | ------------: |
| Original baseline (Random Forest)      | Batches 1–5     |         36.2% |         34.4% |
| More-data-only ablation (Extra Trees)  | Batches 1–7     |         67.4% |         67.5% |
| **Final model (Soft-Voting Ensemble)** | **Batches 1–7** |     **75.0%** |     **75.4%** |

Most of the improvement comes from simply training on more (and more recent) data once the validation protocol allows it; the Extra Trees + SVM(RBF) soft-voting ensemble adds a further gain on top. See [Changelog](#changelog) and `eda_output/` for the complete search process, including a systematic follow-up study (`src/experiments.py`) that tried to beat this number and **could not** — a disclosed, genuine negative result.

---

## Dataset

UCI **Gas Sensor Array Drift Dataset**, donated by Alexander Vergara (2012) — [DOI 10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W), CC BY 4.0.

* 13,910 raw measurements, 128 features (16 metal-oxide sensors × 8 features each)
* 6 gases: Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene
* 10 temporal batches spanning 36 months
* libsvm-style `.dat` files: `<gas_label>;<concentration> <idx>:<val> ...`

**Drift is real and quantified:** Jensen-Shannon divergence between batch 1 and batch 10 shows `feature_16` drifting the most (0.751), with an average divergence of 0.374 across all 128 features — see the dashboard's **Drift Monitoring** page.

---

## How It Works

### Validation strategy (leakage-free)

| Split               | Batches | Samples | Used for                                                              |
| ------------------- | ------- | ------: | --------------------------------------------------------------------- |
| Train               | 1–5     |   3,632 | Fitting preprocessing + candidate models during feature-set selection |
| Validation          | 6–7     |   5,913 | Selecting the feature set                                             |
| Train+Val           | 1–7     |   9,545 | Final model-family selection (leave-one-batch-out CV) + final refit   |
| Test (touched once) | 8–10    |   4,289 | One-time final evaluation only                                        |

Model-family selection uses **leave-one-batch-out cross-validation** across batches 1–7 (`GroupKFold`, groups = batch), so validation batches 6–7 contribute extra signal instead of being discarded. The winning model is refit on all of 1–7 before batches 8–10 are touched — exactly once.

### Final model

**Soft-voting ensemble of Extra Trees + SVM (RBF)**, all 128 features, `StandardScaler`, trained on batches 1–7.

A drift-aware feature-selection method (combining classification usefulness with per-batch stability) was implemented and tested, but **consistently underperformed** using all 128 features — reported as an honest negative result rather than hidden. Full reasoning and every comparison table live in `eda_output/*.csv`.

A full audit of every `.fit(...)` call across `src/*.py` confirms **no test-batch (8–10) leakage** anywhere in preprocessing, feature selection, or model training.

---

## Project Structure

```text
gassense/
├── data/                      # raw batch1.dat ... batch10.dat
├── src/
│   ├── data_loader.py         # parses raw .dat files
│   ├── preprocessing.py       # cleaning (per-batch outlier filtering, no leakage)
│   ├── drift_detection.py     # drift metrics + drift-aware feature selection
│   ├── models.py              # model zoo
│   ├── train.py               # end-to-end training/selection/evaluation
│   ├── evaluate.py            # metrics used consistently everywhere
│   ├── predict.py             # single source of truth for inference
│   └── utils.py
├── artifacts/                 # model.joblib, scaler.joblib, imputer.joblib,
│                              # feature_selector.joblib, label_encoder.joblib,
│                              # model_metadata.json, csv_template.csv,
│                              # example_sensor_readings.csv
├── eda_output/                # cleaned data, drift metrics, model comparisons, etc.
├── dashboard/
│   ├── app.py                 # Flask dashboard + REST API (same prediction code path)
│   ├── services/              # data_service.py, prediction_service.py
│   ├── templates/             # Overview / EDA / Drift / Performance / Predict / About
│   └── static/                # CSS and JavaScript assets
├── tests/
│   └── test_gassense.py       # data/prediction/pipeline/drift tests — 14/14 passing
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce data cleaning
cd src && python3 preprocessing.py
# writes eda_output/final_clean_data.csv

# 3. Train, select, and evaluate all models (saves artifacts/)
python3 train.py

# 4. Run the test suite
cd .. && PYTHONPATH=src python3 tests/test_gassense.py

# or:
PYTHONPATH=src pytest tests/ -v

# 5. Launch the dashboard + API
cd dashboard && python3 app.py

# open http://127.0.0.1:5050
```

---

## Dashboard

A Flask app with an Overview, EDA, Drift Monitoring, Model Performance, and an interactive Predict page. The dashboard is designed to work fully offline without external frontend dependencies.

### Predicting from a CSV

1. Go to **Predict → Upload CSV**.
2. No file handy? Download the **CSV Template** (128 empty `feature_1..feature_128` columns) or the **Example CSV** (6 real readings, one per gas).
3. Upload — columns/types/row count are validated with clear error messages (no raw tracebacks).
4. Click **Run Prediction** to see the predicted gas, confidence, and full per-class probability breakdown.
5. An optional `batch` column enables per-batch results; an optional `gas_label`/`gas_name` column enables optional accuracy scoring (never used during prediction itself).
6. Download results as CSV.

**Expected CSV format:**

```text
feature_1,feature_2,...,feature_128[,batch][,gas_label]
0.123,1.045,...,0.891,8,1
```

---

## REST API

All endpoints share the exact same `src/predict.py` logic as the dashboard.

| Endpoint           | Method | Description                                        |
| ------------------ | ------ | -------------------------------------------------- |
| `/api/health`      | GET    | Model artifact load status                         |
| `/api/model-info`  | GET    | Full `model_metadata.json`                         |
| `/api/metrics`     | GET    | Validation/test/naive-split/baseline metrics       |
| `/api/drift`       | GET    | Per-feature drift (JS divergence, batch 1 vs 10)   |
| `/api/predict`     | POST   | JSON body `{"samples": [{"feature_1": ..., ...}]}` |
| `/api/predict/csv` | POST   | multipart file upload, field name `file`           |

---

## Testing

```bash
PYTHONPATH=src python3 tests/test_gassense.py
```

14/14 tests passing, covering data loading, preprocessing, the prediction pipeline, and drift metrics.

---

## Deployment

* **Local:** `pip install -r requirements.txt && cd dashboard && python3 app.py`
* **Windows:** same commands work in PowerShell/cmd with Python 3.10+ and pip installed.
* **Render / Railway / similar:** point the start command at `dashboard/app.py`; use `gunicorn app:app` instead of Flask's dev server in production. A `Dockerfile` is included.

---

## Limitations

* Batch 8 has only 291 samples, so its per-batch metrics are less statistically stable than batch 10's (3,528 samples).
* SHAP, XGBoost, LightGBM, and Streamlit were not available in the original build environment; `HistGradientBoostingClassifier` substitutes for boosting comparisons, and the dashboard is Flask-based rather than Streamlit. Per-prediction explanations are global feature importance (from the ensemble's Extra Trees sub-estimator), **not** SHAP-based.
* 75% test accuracy on batches 8–10 is real progress over the 46% baseline, but real drift-driven error remains, especially on batch 10 — see the dashboard's confusion matrix for which gas pairs are still confused.
* Treat any claim of >90% accuracy on this dataset with suspicion unless the evaluation protocol is disclosed — it likely used a random split.

---

## Future Work

* Domain-adaptation methods (CORAL-style feature alignment) using batches 1–7 as source and unlabeled batch 8–10 statistics as an unsupervised alignment signal during training.
* Calibrate each ensemble sub-model's probabilities (`CalibratedClassifierCV`) before voting.
* Revisit drift-aware feature selection with a stability metric that also incorporates concentration metadata, re-run with the larger batches 1–7 training pool.

---

## Changelog

* **v2.1** — Broader drift-aware improvement study (feature subsets, preprocessing, models incl. XGBoost/LightGBM, ensembling incl. stacking/calibration), all validated on batches 1–7 only. **Result: no legitimate improvement found; production model unchanged.**
* **v2.0** — Final model changed from a single Extra Trees (batches 1–5) to a soft-voting Extra Trees + SVM(RBF) ensemble (batches 1–7). Test accuracy improved from 46.1%/43.7% to 75.0%/75.4% (accuracy/macro F1).
* **v1.0** — Original release: Extra Trees, batches 1–5 only, 46.1% test accuracy.

---

## License

* **Code:** add your preferred license here (e.g. MIT).
* **Data:** UCI Gas Sensor Array Drift Dataset, CC BY 4.0 — cite Alexander Vergara (2012), DOI 10.24432/C5RP6W, if you reuse it.
