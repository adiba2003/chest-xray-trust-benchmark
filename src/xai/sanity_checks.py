"""Adebayo et al. (NeurIPS 2018) cascading model parameter randomization sanity check."""

from __future__ import annotations

import gc
from copy import deepcopy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim

from .attribution import AttributionExtractor


def _reset_module_weights(module: nn.Module) -> None:
    for layer in module.modules():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()


def _get_randomization_stages(model: nn.Module, arch_name: str) -> List[tuple[str, List[nn.Module]]]:
    """Return ordered list of (stage_name, modules_to_randomize) from top head to early blocks."""
    bb = model.backbone if hasattr(model, "backbone") else model
    key = arch_name.lower()
    stages: List[tuple[str, List[nn.Module]]] = [("head", [model.classifier])]

    if key == "resnet50":
        stages.extend([("layer4", [bb.layer4]), ("layer3", [bb.layer3]), ("full_backbone", [bb])])
    elif key == "densenet121":
        stages.extend(
            [
                ("denseblock4", [bb.features.denseblock4]),
                ("denseblock3", [bb.features.denseblock3]),
                ("full_backbone", [bb]),
            ]
        )
    elif key == "convnext_tiny":
        stages.extend([("stage3", [bb.stages[3]]), ("stage2", [bb.stages[2]]), ("full_backbone", [bb])])
    elif key == "swin_tiny":
        stages.extend([("layer3", [bb.layers[3]]), ("layer2", [bb.layers[2]]), ("full_backbone", [bb])])
    else:
        stages.append(("full_backbone", [bb]))
    return stages


def run_adebayo_cascading_randomization(
    model: nn.Module,
    arch_name: str,
    img_tensors: List[torch.Tensor],
    method: str,
    device: str = "cuda",
) -> List[Dict[str, float | str]]:
    """Run cascading weight randomization and compare explanations to intact model maps."""
    intact_extractor = AttributionExtractor(model, arch_name=arch_name, device=device)
    ref_maps = [intact_extractor.generate(img, method) for img in img_tensors]
    intact_extractor.close()
    del intact_extractor

    rand_model = deepcopy(model).to(device).eval()
    stages = _get_randomization_stages(rand_model, arch_name)
    rows: List[Dict[str, float | str]] = []

    for stage_idx, (stage_name, modules) in enumerate(stages, start=1):
        for mod in modules:
            _reset_module_weights(mod)

        ext = AttributionExtractor(rand_model, arch_name=arch_name, device=device)
        rhos, ssims = [], []
        for img, ref in zip(img_tensors, ref_maps):
            cur = ext.generate(img, method)
            rho_val, _ = spearmanr(ref.reshape(-1), cur.reshape(-1))
            rhos.append(0.0 if np.isnan(rho_val) else float(rho_val))
            ssims.append(float(ssim(ref, cur, data_range=1.0)))
        ext.close()
        del ext

        rows.append(
            {
                "arch": arch_name,
                "xai_method": method,
                "stage_order": stage_idx,
                "stage": stage_name,
                "spearman_to_intact": float(np.mean(rhos)),
                "ssim_to_intact": float(np.mean(ssims)),
            }
        )
    del rand_model, stages, ref_maps
    gc.collect()
    return rows
