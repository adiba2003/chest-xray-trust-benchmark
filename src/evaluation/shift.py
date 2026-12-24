"""Distribution shift stressors: synthetic image corruptions and hospital tag injection."""

from __future__ import annotations

import io
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from src.data.datasets import build_eval_transform


def apply_corruption(img: Image.Image, corruption_name: str, severity: int = 1, seed: int = 42) -> Image.Image:
    """Apply reproducible severity 1-5 image corruption prior to model normalization."""
    severity = int(max(1, min(5, severity)))
    rng = np.random.default_rng(seed)

    if corruption_name == "gaussian_noise":
        sigmas = [0.04, 0.08, 0.12, 0.18, 0.25]
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, sigmas[severity - 1], size=arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255).astype(np.uint8))

    if corruption_name == "gaussian_blur":
        radii = [0.6, 1.2, 1.8, 2.5, 3.5]
        return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radii[severity - 1]))

    if corruption_name == "brightness_shift":
        factors = [1.15, 1.30, 1.45, 0.70, 0.55]
        return ImageEnhance.Brightness(img.convert("RGB")).enhance(factors[severity - 1])

    if corruption_name == "contrast_shift":
        factors = [0.85, 0.70, 0.55, 0.40, 0.30]
        return ImageEnhance.Contrast(img.convert("RGB")).enhance(factors[severity - 1])

    if corruption_name == "jpeg_compression":
        qualities = [60, 40, 25, 15, 8]
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=qualities[severity - 1])
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if corruption_name == "resolution_drop":
        scales = [0.75, 0.55, 0.40, 0.25, 0.15]
        rgb = img.convert("RGB")
        w, h = rgb.size
        sw, sh = max(16, int(w * scales[severity - 1])), max(16, int(h * scales[severity - 1]))
        return rgb.resize((sw, sh), resample=Image.BILINEAR).resize((w, h), resample=Image.BILINEAR)

    raise ValueError(f"Unsupported corruption '{corruption_name}'.")


def inject_hospital_tag(
    img: Image.Image,
    text: str = "PORTABLE AP",
    corner: str = "top_left",
) -> Image.Image:
    """Overlay a synthetic radiographic corner marker to probe border shortcut sensitivity."""
    rgb = img.convert("RGB").copy()
    w, h = rgb.size
    draw = ImageDraw.Draw(rgb)
    margin_x, margin_y = int(0.04 * w), int(0.04 * h)
    pos = (margin_x, margin_y) if corner == "top_left" else (max(margin_x, w - int(0.32 * w)), margin_y)
    # Dark box + bright white marker mimicking clinical stamps
    draw.rectangle([pos[0] - 4, pos[1] - 4, pos[0] + int(0.28 * w), pos[1] + int(0.08 * h)], fill=(10, 10, 10))
    draw.text(pos, text, fill=(245, 245, 245))
    return rgb


class CorruptedChestXrayDataset(Dataset):
    """Dataset applying a deterministic corruption or synthetic tag before evaluation transforms."""

    def __init__(
        self,
        df: pd.DataFrame,
        corruption_name: Optional[str] = None,
        severity: int = 1,
        inject_tag: bool = False,
        image_size: int = 224,
        use_clahe: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.corruption_name = corruption_name
        self.severity = severity
        self.inject_tag = inject_tag
        self.transform: Callable = build_eval_transform(image_size=image_size, use_clahe=use_clahe)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            rgb = img.convert("RGB")
        if self.inject_tag:
            rgb = inject_hospital_tag(rgb)
        if self.corruption_name:
            rgb = apply_corruption(rgb, self.corruption_name, severity=self.severity, seed=self.seed + idx)
        tensor = self.transform(rgb)
        return tensor, torch.tensor(float(row["label"]), dtype=torch.float32), {"image_id": str(row["image_id"])}
