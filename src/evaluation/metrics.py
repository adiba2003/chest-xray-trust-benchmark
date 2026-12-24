"""Classification metrics and patient-clustered bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, Sensitivity, Specificity, F1, Accuracy, FNR, and FPR."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    preds = (probs >= threshold).astype(np.int64)

    has_both = len(np.unique(labels)) > 1
    auroc = float(roc_auc_score(labels, probs)) if has_both else np.nan
    auprc = float(average_precision_score(labels, probs)) if has_both else np.nan

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))
    fnr = float(fn / max(tp + fn, 1))  # Underdiagnosis rate
    fpr = float(fp / max(tn + fp, 1))

    return {
        "n_samples": int(len(labels)),
        "n_pos": int((labels == 1).sum()),
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
        "fnr": fnr,
        "fpr": fpr,
    }


def bootstrap_classification_ci(
    probs: np.ndarray,
    labels: np.ndarray,
    patient_ids: Optional[np.ndarray] = None,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute stratified or patient-clustered bootstrap 95% CIs for key classification metrics."""
    rng = np.random.default_rng(seed)
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    if patient_ids is None:
        groups = np.arange(len(labels))
    else:
        groups = np.asarray(patient_ids)

    unique_groups = np.unique(groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    metric_keys = ["auroc", "sensitivity", "specificity", "f1", "fnr"]
    boot_vals: Dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_indices[g] for g in sampled_groups])
        m = compute_classification_metrics(probs[idx], labels[idx])
        for k in metric_keys:
            if not np.isnan(m[k]):
                boot_vals[k].append(m[k])

    alpha = (1.0 - confidence) / 2.0
    summary: Dict[str, Dict[str, float]] = {}
    point = compute_classification_metrics(probs, labels)
    for k in metric_keys:
        vals = np.asarray(boot_vals[k], dtype=np.float64)
        if len(vals) == 0:
            summary[k] = {"mean": point[k], "ci_low": np.nan, "ci_high": np.nan}
        else:
            summary[k] = {
                "mean": point[k],
                "ci_low": float(np.quantile(vals, alpha)),
                "ci_high": float(np.quantile(vals, 1.0 - alpha)),
            }
    return summary
