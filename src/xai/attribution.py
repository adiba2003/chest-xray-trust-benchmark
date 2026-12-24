"""Unified XAI attribution wrapper for CAM methods, Integrated Gradients, and Random baseline."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM, ScoreCAM, XGradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.ndimage import gaussian_filter

from src.models.factory import get_reshape_transform, get_target_layer

CAM_CLASSES = {
    "gradcam": GradCAM,
    "gradcam_pp": GradCAMPlusPlus,
    "scorecam": ScoreCAM,
    "layercam": LayerCAM,
    "xgradcam": XGradCAM,
}


class _Logit2DWrapper(nn.Module):
    """Ensure model forward outputs shape (B, 1) for pytorch-grad-cam and Captum compatibility."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_model(x)
        if out.ndim == 1:
            return out.unsqueeze(-1)
        return out


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize 2D attribution map into [0, 1]."""
    arr = np.maximum(arr, 0.0).astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


class AttributionExtractor:
    """Computes normalized 2D saliency heatmaps for a trained model and architecture."""

    def __init__(self, model: nn.Module, arch_name: str, device: str = "cuda", seed: int = 42) -> None:
        self.raw_model = model.eval()
        self.wrapped_model = _Logit2DWrapper(self.raw_model).eval()
        self.arch_name = arch_name
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.target_layer = get_target_layer(self.raw_model, arch_name)
        self.reshape_transform = get_reshape_transform(arch_name)
        self.ig = IntegratedGradients(self.wrapped_model)
        self._cam_cache: Dict[str, object] = {}

    def _get_cam(self, method: str) -> object:
        if method not in self._cam_cache:
            cam_cls = CAM_CLASSES[method]
            self._cam_cache[method] = cam_cls(
                model=self.wrapped_model,
                target_layers=[self.target_layer],
                reshape_transform=self.reshape_transform,
            )
        return self._cam_cache[method]

    def close(self) -> None:
        """Release registered PyTorch CAM hooks to avoid circular-reference RAM leaks."""
        for cam in self._cam_cache.values():
            act = getattr(cam, "activations_and_grads", None)
            if act is not None and hasattr(act, "release"):
                act.release()
        self._cam_cache.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def generate(self, img_tensor: torch.Tensor, method: str) -> np.ndarray:
        """Generate a normalized (H, W) heatmap in [0, 1] for a single image tensor (1, C, H, W) or (C, H, W)."""
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
        x = img_tensor.to(self.device)
        _, _, h, w = x.shape

        if method == "random":
            noise = self.rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
            return _normalize_map(gaussian_filter(noise, sigma=8.0))

        if method == "integrated_gradients":
            x_req = x.clone().detach().requires_grad_(True)
            baseline = torch.zeros_like(x_req)
            attr = self.ig.attribute(x_req, baselines=baseline, target=0, n_steps=25)
            # Sum absolute attributions across RGB channels
            saliency = attr.squeeze(0).abs().sum(dim=0).detach().cpu().numpy()
            return _normalize_map(saliency)

        if method in CAM_CLASSES:
            cam = self._get_cam(method)
            targets = [ClassifierOutputTarget(0)]
            grayscale_cam = cam(input_tensor=x, targets=targets)[0]
            return _normalize_map(grayscale_cam)

        raise ValueError(f"Unsupported XAI method '{method}'.")
