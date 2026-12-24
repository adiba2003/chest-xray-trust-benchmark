"""Shortcut learning detection: border attribution, border occlusion, lung prior, and BBox localization."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


def _border_mask(height: int, width: int, border_fraction: float = 0.10) -> np.ndarray:
    """Create boolean mask selecting the outer border frame."""
    bh = max(1, int(round(height * border_fraction)))
    bw = max(1, int(round(width * border_fraction)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:bh, :] = True
    mask[-bh:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    return mask


def compute_border_attribution_share(heatmap: np.ndarray, border_fraction: float = 0.10) -> float:
    """Fraction of total saliency mass concentrated on the outer image border."""
    h, w = heatmap.shape
    mask = _border_mask(h, w, border_fraction=border_fraction)
    total = float(heatmap.sum())
    if total < 1e-8:
        return 0.0
    return float(heatmap[mask].sum() / total)


def compute_central_lung_ratio(heatmap: np.ndarray) -> float:
    """Fraction of total saliency mass inside a canonical central thoracic region [15%..85%]."""
    h, w = heatmap.shape
    y0, y1 = int(0.15 * h), int(0.85 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    total = float(heatmap.sum())
    if total < 1e-8:
        return 0.0
    return float(heatmap[y0:y1, x0:x1].sum() / total)


@torch.no_grad()
def compute_border_occlusion_delta(
    model: nn.Module,
    img_tensor: torch.Tensor,
    border_fraction: float = 0.10,
    device: str = "cuda",
) -> Dict[str, float]:
    """Measure absolute logit and probability shift when outer image borders are masked out."""
    model.eval()
    if img_tensor.ndim == 3:
        img_tensor = img_tensor.unsqueeze(0)
    x = img_tensor.to(device)
    _, _, h, w = x.shape

    border_np = _border_mask(h, w, border_fraction=border_fraction)
    border_t = torch.tensor(border_np, dtype=torch.bool, device=device).view(1, 1, h, w).expand_as(x)
    occluded = torch.where(border_t, torch.zeros_like(x), x)

    orig_logit = float(model(x).reshape(-1)[0].item())
    occ_logit = float(model(occluded).reshape(-1)[0].item())
    orig_prob = float(1.0 / (1.0 + np.exp(-orig_logit)))
    occ_prob = float(1.0 / (1.0 + np.exp(-occ_logit)))

    return {
        "border_abs_delta_logit": abs(orig_logit - occ_logit),
        "border_abs_delta_prob": abs(orig_prob - occ_prob),
        "border_signed_delta_prob": occ_prob - orig_prob,
    }


def compute_bbox_pointing_and_iou(
    heatmap: np.ndarray,
    bbox: Optional[List[float]],
    orig_size: tuple[int, int] = (1024, 1024),
    top_k_frac: float = 0.20,
) -> Dict[str, float]:
    """Evaluate Pointing Game hit, energy-based pointing, and top-k IoU against NIH BBox_List_2017."""
    if bbox is None or len(bbox) != 4 or any(np.isnan(bbox)):
        return {"bbox_pointing_hit": np.nan, "bbox_energy_ratio": np.nan, "bbox_topk_iou": np.nan}

    h, w = heatmap.shape
    orig_w, orig_h = orig_size
    bx, by, bw, bh = bbox

    x0 = max(0, min(w - 1, int(round((bx / orig_w) * w))))
    y0 = max(0, min(h - 1, int(round((by / orig_h) * h))))
    x1 = max(x0 + 1, min(w, int(round(((bx + bw) / orig_w) * w))))
    y1 = max(y0 + 1, min(h, int(round(((by + bh) / orig_h) * h))))

    gt_mask = np.zeros((h, w), dtype=bool)
    gt_mask[y0:y1, x0:x1] = True

    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    pointing_hit = float(gt_mask[max_y, max_x])

    total_energy = float(heatmap.sum())
    energy_ratio = float(heatmap[gt_mask].sum() / total_energy) if total_energy > 1e-8 else 0.0

    thresh = np.quantile(heatmap, 1.0 - top_k_frac)
    pred_mask = heatmap >= thresh
    inter = float(np.logical_and(pred_mask, gt_mask).sum())
    union = float(np.logical_or(pred_mask, gt_mask).sum())

    return {
        "bbox_pointing_hit": pointing_hit,
        "bbox_energy_ratio": energy_ratio,
        "bbox_topk_iou": inter / max(union, 1.0),
    }
