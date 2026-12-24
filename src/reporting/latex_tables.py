"""Auto-generate publication-ready LaTeX booktabs tables from experiment CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd


def _tex_escape(text: object) -> str:
    return str(text).replace("_", "\\_")


def _format_mean_std(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    agg = df.groupby(group_cols, dropna=False)[metrics].agg(["mean", "std"]).reset_index()
    out = pd.DataFrame()
    for col in group_cols:
        out[_tex_escape(col)] = agg[col].map(_tex_escape)
    for m in metrics:
        mean_s = agg[(m, "mean")]
        std_s = agg[(m, "std")].fillna(0.0)
        out[_tex_escape(m)] = [f"{mu:.3f} $\\pm$ {sd:.3f}" for mu, sd in zip(mean_s, std_s)]
    return out


def _write_tex_table(df: pd.DataFrame, out_path: Path, caption: str, label: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latex_body = df.to_latex(index=False, escape=False)
    wrapped = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"{latex_body}"
        "}\n"
        "\\end{table*}\n"
    )
    out_path.write_text(wrapped, encoding="utf-8")


def generate_all_latex_tables(output_dir: str | Path, tables_dir: str | Path) -> None:
    """Convert experiment CSV results into formatted LaTeX tables."""
    out_path = Path(output_dir)
    tbl_path = Path(tables_dir)

    cls_csv = out_path / "classification_calibration_summary.csv"
    if cls_csv.exists():
        df = pd.read_csv(cls_csv)
        fmt = _format_mean_std(
            df,
            ["arch", "prep_variant", "cal_method"],
            [c for c in ["auroc", "sensitivity", "specificity", "f1", "ece", "brier"] if c in df.columns],
        )
        _write_tex_table(
            fmt,
            tbl_path / "table1_classification_calibration.tex",
            "Classification and calibration performance (mean $\\pm$ SD across seeds) on NIH ChestX-ray14 test split.",
            "tab:cls_cal",
        )

    xai_csv = out_path / "xai_metrics.csv"
    if xai_csv.exists():
        df = pd.read_csv(xai_csv)
        fmt = _format_mean_std(
            df,
            ["arch", "xai_method"],
            [c for c in ["deletion_auc", "insertion_auc", "stability_spearman", "border_share"] if c in df.columns],
        )
        _write_tex_table(
            fmt,
            tbl_path / "table2_xai_faithfulness_stability.tex",
            "Explanation faithfulness, noise stability, and border shortcut share across architectures and XAI methods.",
            "tab:xai_eval",
        )

    sub_csv = out_path / "subgroup_metrics.csv"
    if sub_csv.exists():
        df = pd.read_csv(sub_csv).drop_duplicates(subset=["arch", "seed", "dimension", "subgroup"])
        fmt = _format_mean_std(
            df,
            ["arch", "dimension", "subgroup"],
            [c for c in ["auroc", "sensitivity", "fnr", "ece"] if c in df.columns],
        )
        _write_tex_table(
            fmt,
            tbl_path / "table3_subgroup_fairness.tex",
            "Demographic subgroup performance, underdiagnosis rate (FNR), and calibration error.",
            "tab:subgroups",
        )

    shift_csv = out_path / "shift_metrics.csv"
    if shift_csv.exists():
        df = pd.read_csv(shift_csv)
        fmt = _format_mean_std(
            df,
            ["arch", "shift_type", "corruption_name", "severity"],
            [c for c in ["auroc", "sensitivity", "ece"] if c in df.columns],
        )
        _write_tex_table(
            fmt,
            tbl_path / "table4_shift_shortcuts.tex",
            "Model robustness under cross-dataset shift (NIH to Kermany) and synthetic corruptions.",
            "tab:shift",
        )
