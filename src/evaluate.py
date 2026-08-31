"""evaluate.py — metrics used consistently across baseline / drift-aware / final models."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report,
)


def full_metrics(y_true, y_pred, class_names) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def per_class_report(y_true, y_pred, class_names) -> dict:
    return classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)


def per_batch_accuracy(y_true, y_pred, batches) -> pd.DataFrame:
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "batch": batches})
    rows = []
    for b, part in df.groupby("batch"):
        acc = accuracy_score(part["y_true"], part["y_pred"])
        f1m = f1_score(part["y_true"], part["y_pred"], average="macro", zero_division=0)
        rows.append({"batch": b, "n_samples": len(part), "accuracy": acc, "macro_f1": f1m})
    return pd.DataFrame(rows).sort_values("batch").reset_index(drop=True)


def get_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(1, len(class_names) + 1)))
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def drift_robustness_summary(batch_acc_df: pd.DataFrame, early_batches, late_batches) -> dict:
    """Quantifies how much accuracy degrades from early to late (future) batches."""
    early = batch_acc_df[batch_acc_df["batch"].isin(early_batches)]
    late = batch_acc_df[batch_acc_df["batch"].isin(late_batches)]
    early_acc = float((early["accuracy"] * early["n_samples"]).sum() / early["n_samples"].sum()) if len(early) else None
    late_acc = float((late["accuracy"] * late["n_samples"]).sum() / late["n_samples"].sum()) if len(late) else None
    degradation = None
    if early_acc is not None and late_acc is not None:
        degradation = early_acc - late_acc
    return {
        "early_batches_accuracy": early_acc,
        "late_batches_accuracy": late_acc,
        "accuracy_degradation": degradation,
    }
