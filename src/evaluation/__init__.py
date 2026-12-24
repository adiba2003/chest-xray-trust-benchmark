"""Evaluation metrics, subgroup fairness, distribution shift, statistics, and qualitative audit."""

from .metrics import bootstrap_classification_ci, compute_classification_metrics
from .qualitative import export_failure_taxonomy
from .shift import CorruptedChestXrayDataset, apply_corruption, inject_hospital_tag
from .stats import aggregate_mean_std, friedman_across_methods, pairwise_wilcoxon_holm
from .subgroups import evaluate_subgroups

__all__ = [
    "compute_classification_metrics",
    "bootstrap_classification_ci",
    "evaluate_subgroups",
    "CorruptedChestXrayDataset",
    "apply_corruption",
    "inject_hospital_tag",
    "aggregate_mean_std",
    "friedman_across_methods",
    "pairwise_wilcoxon_holm",
    "export_failure_taxonomy",
]
