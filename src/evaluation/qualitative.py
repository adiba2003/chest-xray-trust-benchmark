"""Failure case taxonomy and qualitative clinical audit extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def export_failure_taxonomy(
    preds_df: pd.DataFrame,
    xai_df: pd.DataFrame,
    out_csv: str | Path,
    prob_col: str = "prob_cal",
    top_k: int = 20,
) -> Dict[str, int]:
    """Identify high-confidence false positives/negatives and high-border-shortcut predictions."""
    df = preds_df.copy()
    df["pred"] = (df[prob_col] >= 0.5).astype(int)
    df["confidence"] = df[prob_col].where(df["pred"] == 1, 1.0 - df[prob_col])

    if not xai_df.empty and "border_share" in xai_df.columns:
        border_avg = xai_df.groupby("image_id", as_index=False)["border_share"].mean()
        df = df.merge(border_avg, on="image_id", how="left")
    else:
        df["border_share"] = float("nan")

    fp = df[(df["label"] == 0) & (df["pred"] == 1)].sort_values("confidence", ascending=False).head(top_k).copy()
    fp["failure_category"] = "HighConf_FP"

    fn = df[(df["label"] == 1) & (df["pred"] == 0)].sort_values("confidence", ascending=False).head(top_k).copy()
    fn["failure_category"] = "HighConf_FN_Underdiagnosis"

    tp_clean = df[(df["label"] == 1) & (df["pred"] == 1)].sort_values("confidence", ascending=False).head(top_k).copy()
    tp_clean["failure_category"] = "HighConf_TP"

    shortcut = df.dropna(subset=["border_share"]).sort_values("border_share", ascending=False).head(top_k).copy()
    shortcut["failure_category"] = "HighBorderAttribution"

    combined = pd.concat([fp, fn, tp_clean, shortcut], ignore_index=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)

    return {
        "total_fp": int(((df["label"] == 0) & (df["pred"] == 1)).sum()),
        "total_fn": int(((df["label"] == 1) & (df["pred"] == 0)).sum()),
        "high_conf_fp_rate": float(((df["label"] == 0) & (df["pred"] == 1) & (df["confidence"] >= 0.85)).mean()),
        "high_conf_fn_rate": float(((df["label"] == 1) & (df["pred"] == 0) & (df["confidence"] >= 0.85)).mean()),
    }
