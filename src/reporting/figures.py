"""Publication-grade figure generation (300 DPI PDF + PNG) for Conference and Journal tracks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_calibration_summary(cal_df: pd.DataFrame, bins_df: Optional[pd.DataFrame], out_dir: Path) -> None:
    """Plot calibration ECE/Brier before vs after scaling and reliability diagram."""
    if cal_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    sns.barplot(data=cal_df, x="arch", y="ece", hue="cal_method", ax=axes[0], errorbar="sd")
    axes[0].set_title("Expected Calibration Error (ECE)")
    axes[0].set_ylabel("ECE (lower is better)")
    axes[0].set_xlabel("Backbone")
    axes[0].tick_params(axis="x", rotation=15)

    if bins_df is not None and not bins_df.empty:
        axes[1].plot([0.5, 1.0], [0.5, 1.0], "k--", label="Perfect Calibration")
        for method, grp in bins_df.groupby("cal_method"):
            agg = grp.groupby("bin_low", as_index=False)[["avg_conf", "avg_acc"]].mean().dropna()
            axes[1].plot(agg["avg_conf"], agg["avg_acc"], marker="o", label=method)
        axes[1].set_title("Reliability Diagram (Test Set)")
        axes[1].set_xlabel("Mean Predicted Confidence")
        axes[1].set_ylabel("Empirical Accuracy")
        axes[1].legend(frameon=True)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig01_calibration_reliability")


def plot_xai_faithfulness_stability(xai_summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Deletion AUC, Insertion AUC, and Stability Spearman rho across XAI methods."""
    if xai_summary_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    sns.barplot(data=xai_summary_df, x="xai_method", y="deletion_auc", hue="arch", ax=axes[0], errorbar="sd")
    axes[0].set_title("Deletion AUC (lower = more faithful)")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(data=xai_summary_df, x="xai_method", y="insertion_auc", hue="arch", ax=axes[1], errorbar="sd")
    axes[1].set_title("Insertion AUC (higher = more faithful)")
    axes[1].tick_params(axis="x", rotation=25)

    sns.barplot(data=xai_summary_df, x="xai_method", y="stability_spearman", hue="arch", ax=axes[2], errorbar="sd")
    axes[2].set_title("Noise Stability (Spearman rho)")
    axes[2].tick_params(axis="x", rotation=25)

    for ax in axes[1:]:
        if ax.get_legend():
            ax.get_legend().remove()

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig02_xai_faithfulness_stability")


def plot_subgroup_fairness(sub_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Subgroup AUROC, Underdiagnosis (FNR), and ECE across Sex and Age."""
    if sub_df.empty:
        return
    dedup = sub_df.drop_duplicates(subset=["arch", "seed", "dimension", "subgroup"])
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    sns.barplot(data=dedup, x="subgroup", y="auroc", hue="arch", ax=axes[0], errorbar="sd")
    axes[0].set_title("Subgroup AUROC")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(data=dedup, x="subgroup", y="fnr", hue="arch", ax=axes[1], errorbar="sd")
    axes[1].set_title("Underdiagnosis Rate (FNR)")
    axes[1].tick_params(axis="x", rotation=25)

    sns.barplot(data=dedup, x="subgroup", y="ece", hue="arch", ax=axes[2], errorbar="sd")
    axes[2].set_title("Subgroup Calibration (ECE)")
    axes[2].tick_params(axis="x", rotation=25)

    for ax in axes[1:]:
        if ax.get_legend():
            ax.get_legend().remove()

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig03_subgroup_fairness")


def plot_shift_and_corruptions(shift_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot In-Domain vs External (Kermany) shift and corruption degradation curves."""
    if shift_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

    domain_df = shift_df[shift_df["shift_type"].isin(["in_domain_nih", "external_kermany", "other_findings_hard_neg"])]
    if not domain_df.empty:
        sns.barplot(data=domain_df, x="shift_type", y="auroc", hue="arch", ax=axes[0], errorbar="sd")
        axes[0].set_title("Cross-Dataset Shift Performance")
        axes[0].tick_params(axis="x", rotation=15)

    corr_df = shift_df[shift_df["shift_type"] == "corruption"]
    if not corr_df.empty:
        sns.lineplot(data=corr_df, x="severity", y="auroc", hue="corruption_name", style="arch", marker="o", ax=axes[1])
        axes[1].set_title("AUROC Under Image Corruptions")
        axes[1].set_xlabel("Corruption Severity")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig04_shift_and_corruptions")


def plot_shortcuts(xai_summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot border attribution share and border occlusion logit sensitivity."""
    if xai_summary_df.empty or "border_share" not in xai_summary_df.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.barplot(data=xai_summary_df, x="xai_method", y="border_share", hue="arch", ax=axes[0], errorbar="sd")
    axes[0].set_title("Border Attribution Share (Shortcut Proxy)")
    axes[0].tick_params(axis="x", rotation=25)

    if "border_abs_delta_logit" in xai_summary_df.columns:
        occ = xai_summary_df.drop_duplicates(subset=["arch", "seed"])
        sns.barplot(data=occ, x="arch", y="border_abs_delta_logit", ax=axes[1], errorbar="sd")
        axes[1].set_title("Prediction Shift on Border Occlusion (|Delta Logit|)")
        axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig05_shortcut_detection")


def plot_deferral_curves(defer_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot coverage vs accuracy trade-off for confidence-based deferral."""
    if defer_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    sns.lineplot(data=defer_df, x="coverage", y="accuracy", hue="arch", style="uncertainty_mode", marker="o", ax=axes[0])
    axes[0].set_title("Selective Prediction: Coverage vs Accuracy")
    axes[0].invert_xaxis()

    sns.lineplot(data=defer_df, x="coverage", y="fnr", hue="arch", style="uncertainty_mode", marker="o", ax=axes[1])
    axes[1].set_title("Selective Prediction: Coverage vs FNR")
    axes[1].invert_xaxis()

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig06_deferral_curves")


def plot_adebayo_sanity(adebayo_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Adebayo cascading weight randomization decay (Journal track)."""
    if adebayo_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.lineplot(
        data=adebayo_df,
        x="stage_order",
        y="spearman_to_intact",
        hue="xai_method",
        style="arch",
        marker="o",
        ax=ax,
    )
    ax.set_title("Adebayo Cascading Weight Randomization Sanity Check")
    ax.set_xlabel("Randomization Depth (1=Head -> 4=Full Backbone)")
    ax.set_ylabel("Spearman Correlation to Intact Explanation")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig07_adebayo_sanity")


def generate_all_figures(output_dir: str | Path, figures_dir: str | Path) -> None:
    """Load saved evaluation CSVs and render all applicable Conference/Journal figures."""
    out_path = Path(output_dir)
    fig_path = Path(figures_dir)

    def _read_opt(name: str) -> pd.DataFrame:
        p = out_path / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    plot_calibration_summary(_read_opt("calibration_metrics.csv"), _read_opt("calibration_bins.csv"), fig_path)
    xai_df = _read_opt("xai_metrics.csv")
    plot_xai_faithfulness_stability(xai_df, fig_path)
    plot_shortcuts(xai_df, fig_path)
    plot_subgroup_fairness(_read_opt("subgroup_metrics.csv"), fig_path)
    plot_shift_and_corruptions(_read_opt("shift_metrics.csv"), fig_path)
    plot_deferral_curves(_read_opt("deferral_curves.csv"), fig_path)
    plot_adebayo_sanity(_read_opt("adebayo_sanity.csv"), fig_path)
