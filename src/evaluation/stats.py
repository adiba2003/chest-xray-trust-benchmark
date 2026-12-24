"""Statistical aggregation and non-parametric significance tests across seeds/samples."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests


def aggregate_mean_std(
    df: pd.DataFrame,
    group_cols: List[str],
    metric_cols: List[str],
) -> pd.DataFrame:
    """Compute mean, std, and count over seeds or runs."""
    agg_spec = {m: ["mean", "std", "count"] for m in metric_cols if m in df.columns}
    grouped = df.groupby(group_cols, dropna=False).agg(agg_spec)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()


def friedman_across_methods(
    df: pd.DataFrame,
    method_col: str,
    value_col: str,
    subject_col: str,
) -> Dict[str, float]:
    """Run paired Friedman test comparing >2 methods across identical test subjects."""
    pivot = df.pivot_table(index=subject_col, columns=method_col, values=value_col, aggfunc="mean").dropna()
    if pivot.shape[1] < 3 or pivot.shape[0] < 5:
        return {"statistic": np.nan, "p_value": np.nan, "n_subjects": int(pivot.shape[0])}
    stat, pval = friedmanchisquare(*[pivot[c].to_numpy() for c in pivot.columns])
    return {"statistic": float(stat), "p_value": float(pval), "n_subjects": int(pivot.shape[0])}


def pairwise_wilcoxon_holm(
    df: pd.DataFrame,
    method_col: str,
    value_col: str,
    subject_col: str,
    correction: str = "holm",
) -> pd.DataFrame:
    """Run paired Wilcoxon signed-rank tests between all method pairs with multiple-test correction."""
    pivot = df.pivot_table(index=subject_col, columns=method_col, values=value_col, aggfunc="mean").dropna()
    methods = list(pivot.columns)
    rows = []
    pvals = []

    for m1, m2 in combinations(methods, 2):
        a = pivot[m1].to_numpy()
        b = pivot[m2].to_numpy()
        diff = a - b
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            stat, pval = wilcoxon(a, b)
        rows.append(
            {
                "method_a": m1,
                "method_b": m2,
                "mean_diff_a_minus_b": float(np.mean(diff)),
                "wilcoxon_stat": float(stat),
                "p_raw": float(pval),
            }
        )
        pvals.append(float(pval))

    out = pd.DataFrame(rows)
    if not out.empty and correction:
        reject, p_adj, _, _ = multipletests(pvals, method=correction)
        out["p_adjusted"] = p_adj
        out["significant_0_05"] = reject
    return out
