"""Heatmap stability under input perturbations (Spearman correlation, SSIM, Top-k IoU)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim

from .attribution import AttributionExtractor


def _top_k_iou(map_a: np.ndarray, map_b: np.ndarray, top_frac: float = 0.20) -> float:
    thresh_a = np.quantile(map_a, 1.0 - top_frac)
    thresh_b = np.quantile(map_b, 1.0 - top_frac)
    mask_a = map_a >= thresh_a
    mask_b = map_b >= thresh_b
    inter = float(np.logical_and(mask_a, mask_b).sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    return inter / max(union, 1.0)


def compute_heatmap_stability(
    extractor: AttributionExtractor,
    img_tensor: torch.Tensor,
    method: str,
    sigmas: List[float],
    trials: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    """Measure Spearman rho, SSIM, and Top-20% IoU under additive Gaussian noise."""
    if img_tensor.ndim == 3:
        img_tensor = img_tensor.unsqueeze(0)

    clean_map = extractor.generate(img_tensor, method)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    results: Dict[str, float] = {}

    for sigma in sigmas:
        rhos, ssims, ious = [], [], []
        for _ in range(trials):
            noise = torch.randn(img_tensor.shape, generator=rng) * float(sigma)
            perturbed = img_tensor.cpu() + noise
            pert_map = extractor.generate(perturbed, method)

            rho_val, _ = spearmanr(clean_map.reshape(-1), pert_map.reshape(-1))
            if np.isnan(rho_val):
                rho_val = 0.0
            ssim_val = float(ssim(clean_map, pert_map, data_range=1.0))
            iou_val = _top_k_iou(clean_map, pert_map, top_frac=0.20)

            rhos.append(float(rho_val))
            ssims.append(ssim_val)
            ious.append(iou_val)

        tag = f"sigma_{sigma:.2f}"
        results[f"stability_spearman_{tag}"] = float(np.mean(rhos))
        results[f"stability_ssim_{tag}"] = float(np.mean(ssims))
        results[f"stability_top20_iou_{tag}"] = float(np.mean(ious))

    # Provide canonical default stability key from the first sigma (e.g., 0.05)
    primary_sigma = 0.05 if 0.05 in sigmas else sigmas[0]
    p_tag = f"sigma_{primary_sigma:.2f}"
    results["stability_spearman"] = results[f"stability_spearman_{p_tag}"]
    results["stability_ssim"] = results[f"stability_ssim_{p_tag}"]
    results["stability_top20_iou"] = results[f"stability_top20_iou_{p_tag}"]
    return results
