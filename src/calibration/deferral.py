"""Selective prediction (confidence/uncertainty-based deferral) and AURC metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


def compute_uncertainty_scores(probs: np.ndarray, mode: str = "confidence") -> np.ndarray:
    """Compute per-sample uncertainty (higher = more uncertain, deferred first)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if mode == "confidence":
        return 1.0 - np.maximum(p, 1.0 - p)
    if mode == "entropy":
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    raise ValueError(f"Unsupported uncertainty mode '{mode}'.")


def compute_deferral_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    deferral_rates: List[float],
    uncertainty_scores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Evaluate accuracy, AUROC, FNR, and risk across deferral rates (1 - coverage)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if uncertainty_scores is None:
        uncertainty_scores = compute_uncertainty_scores(probs, mode="confidence")

    n = len(probs)
    # Sort ascending by uncertainty so most certain samples are retained first
    order = np.argsort(uncertainty_scores)
    rows: List[Dict[str, float]] = []

    for rate in sorted(deferral_rates):
        coverage = max(0.0, min(1.0, 1.0 - float(rate)))
        k = max(1, int(round(coverage * n)))
        keep_idx = order[:k]
        p_keep = probs[keep_idx]
        y_keep = labels[keep_idx]
        preds = (p_keep >= 0.5).astype(np.int64)

        acc = float(accuracy_score(y_keep, preds))
        risk = 1.0 - acc
        auc = float(roc_auc_score(y_keep, p_keep)) if len(np.unique(y_keep)) > 1 else np.nan
        pos_mask = y_keep == 1
        fnr = float((preds[pos_mask] == 0).mean()) if pos_mask.any() else np.nan

        rows.append(
            {
                "deferral_rate": float(rate),
                "coverage": float(k / n),
                "retained_samples": int(k),
                "accuracy": acc,
                "risk": risk,
                "auroc": auc,
                "fnr": fnr,
            }
        )
    return pd.DataFrame(rows)


_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def compute_aurc(deferral_df: pd.DataFrame) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better)."""
    ordered = deferral_df.sort_values("coverage")
    return float(_TRAPEZOID(ordered["risk"].to_numpy(), ordered["coverage"].to_numpy()))
