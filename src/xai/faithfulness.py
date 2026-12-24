"""Faithfulness evaluation: Deletion AUC, Insertion AUC, and MoRF-vs-LeRF gap."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF


_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _make_baseline(img_tensor: torch.Tensor, baseline: str) -> torch.Tensor:
    if baseline == "zero":
        return torch.zeros_like(img_tensor)
    if baseline == "blur":
        return TF.gaussian_blur(img_tensor, kernel_size=[21, 21], sigma=[11.0, 11.0])
    raise ValueError(f"Unknown baseline '{baseline}'. Use 'zero' or 'blur'.")


@torch.no_grad()
def _predict_prob_batch(model: nn.Module, batch: torch.Tensor) -> np.ndarray:
    logits = model(batch)
    if logits.ndim > 1:
        logits = logits.squeeze(-1)
    return torch.sigmoid(logits).detach().cpu().numpy()


def compute_deletion_insertion_auc(
    model: nn.Module,
    img_tensor: torch.Tensor,
    heatmap: np.ndarray,
    steps: int = 20,
    baseline: str = "zero",
    device: str = "cuda",
) -> Dict[str, float]:
    """Compute Deletion AUC (lower is better) and Insertion AUC (higher is better)."""
    model.eval()
    if img_tensor.ndim == 3:
        img_tensor = img_tensor.unsqueeze(0)
    x = img_tensor.to(device)
    base = _make_baseline(x, baseline)

    _, _, h, w = x.shape
    flat_order = np.argsort(-heatmap.reshape(-1))  # Descending importance (MoRF)
    total_pixels = h * w
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_imgs = []
    ins_imgs = []
    for frac in fractions:
        k = int(round(frac * total_pixels))
        mask = torch.zeros(total_pixels, dtype=torch.bool, device=device)
        if k > 0:
            idx_t = torch.tensor(flat_order[:k], dtype=torch.long, device=device)
            mask[idx_t] = True
        mask_2d = mask.view(1, 1, h, w).expand_as(x)

        del_img = torch.where(mask_2d, base, x)
        ins_img = torch.where(mask_2d, x, base)
        del_imgs.append(del_img)
        ins_imgs.append(ins_img)

    del_batch = torch.cat(del_imgs, dim=0)
    ins_batch = torch.cat(ins_imgs, dim=0)
    del_probs = _predict_prob_batch(model, del_batch)
    ins_probs = _predict_prob_batch(model, ins_batch)

    del_auc = float(_TRAPEZOID(del_probs, fractions))
    ins_auc = float(_TRAPEZOID(ins_probs, fractions))
    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "initial_prob": float(del_probs[0]),
        "final_del_prob": float(del_probs[-1]),
    }


def compute_morf_lerf_gap(
    model: nn.Module,
    img_tensor: torch.Tensor,
    heatmap: np.ndarray,
    steps: int = 20,
    baseline: str = "blur",
    device: str = "cuda",
) -> float:
    """Compute LeRF Deletion AUC minus MoRF Deletion AUC (larger positive gap = stronger faithfulness)."""
    morf = compute_deletion_insertion_auc(model, img_tensor, heatmap, steps=steps, baseline=baseline, device=device)
    # Least Relevant First corresponds to inverted saliency map
    lerf = compute_deletion_insertion_auc(
        model, img_tensor, 1.0 - heatmap, steps=steps, baseline=baseline, device=device
    )
    return float(lerf["deletion_auc"] - morf["deletion_auc"])
