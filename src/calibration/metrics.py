"""Calibration metrics: ECE, Adaptive ECE, MCE, Brier score, NLL, and reliability bins."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute ECE, Adaptive ECE (equal-mass bins), MCE, Brier score, NLL, and bin data."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    labels = np.asarray(labels, dtype=np.float64)

    # Top-label confidence & correctness (standard binary/multiclass reliability definition)
    preds = (probs >= 0.5).astype(np.float64)
    confidences = np.where(preds == 1.0, probs, 1.0 - probs)
    accuracies = (preds == labels).astype(np.float64)

    # Standard uniform-width ECE and MCE
    bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_rows: List[Dict[str, float]] = []
    n = len(probs)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bin_rows.append({"bin_low": lo, "bin_high": hi, "count": 0, "avg_conf": np.nan, "avg_acc": np.nan})
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(accuracies[mask].mean())
        gap = abs(avg_acc - avg_conf)
        ece += (cnt / max(n, 1)) * gap
        mce = max(mce, gap)
        bin_rows.append({"bin_low": lo, "bin_high": hi, "count": cnt, "avg_conf": avg_conf, "avg_acc": avg_acc})

    # Adaptive ECE (equal-mass quantiles)
    order = np.argsort(confidences)
    sorted_conf = confidences[order]
    sorted_acc = accuracies[order]
    chunks_c = np.array_split(sorted_conf, n_bins)
    chunks_a = np.array_split(sorted_acc, n_bins)
    ace = 0.0
    for cc, ca in zip(chunks_c, chunks_a):
        if len(cc) > 0:
            ace += (len(cc) / max(n, 1)) * abs(float(ca.mean()) - float(cc.mean()))

    brier = float(brier_score_loss(labels, probs))
    nll = float(log_loss(labels, probs, labels=[0.0, 1.0]))

    return {
        "ece": float(ece),
        "ace": float(ace),
        "mce": float(mce),
        "brier": brier,
        "nll": nll,
        "bins": bin_rows,
    }
