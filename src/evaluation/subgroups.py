"""Subgroup fairness evaluation for classification, calibration, and XAI quality."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.calibration.metrics import compute_calibration_metrics
from src.evaluation.metrics import compute_classification_metrics


def evaluate_subgroups(
    preds_df: pd.DataFrame,
    xai_df: Optional[pd.DataFrame] = None,
    dimensions: List[str] = ("sex", "age_group"),
    intersectional: bool = False,
    prob_col: str = "prob_cal",
    n_bins: int = 15,
    min_samples: int = 20,
) -> pd.DataFrame:
    """Compute classification, calibration, and explanation quality metrics across demographic subgroups."""
    df = preds_df.copy()
    if intersectional and "sex_x_age" not in df.columns:
        df["sex_x_age"] = df["sex"].astype(str) + "_" + df["age_group"].astype(str)

    active_dims = list(dimensions)
    if intersectional and "sex_x_age" not in active_dims:
        active_dims.append("sex_x_age")

    rows: List[Dict[str, object]] = []
    for dim in active_dims:
        if dim not in df.columns:
            continue
        for grp_val, sub in df.groupby(dim):
            if str(grp_val) in {"Unknown", "Unknown_Unknown"} or len(sub) < min_samples:
                continue

            probs = sub[prob_col].to_numpy()
            labels = sub["label"].to_numpy()
            cls_m = compute_classification_metrics(probs, labels)
            cal_m = compute_calibration_metrics(probs, labels, n_bins=n_bins)

            rec: Dict[str, object] = {
                "dimension": dim,
                "subgroup": str(grp_val),
                **cls_m,
                "ece": cal_m["ece"],
                "ace": cal_m["ace"],
                "brier": cal_m["brier"],
            }

            if xai_df is not None and not xai_df.empty:
                sub_ids = set(sub["image_id"].astype(str))
                x_sub = xai_df[xai_df["image_id"].astype(str).isin(sub_ids)]
                for xai_method, xm in x_sub.groupby("xai_method"):
                    rec_x = dict(rec)
                    rec_x["xai_method"] = str(xai_method)
                    for col in ["deletion_auc", "insertion_auc", "stability_spearman", "border_share"]:
                        if col in xm.columns:
                            rec_x[col] = float(xm[col].mean())
                    rows.append(rec_x)
            else:
                rec["xai_method"] = "none"
                rows.append(rec)

    return pd.DataFrame(rows)
