"""Post-hoc confidence calibration methods fitted strictly on validation data."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class BaseCalibrator:
    """Base interface for binary logit-to-probability calibrators."""

    name: str = "base"

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "BaseCalibrator":
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class UncalibratedCalibrator(BaseCalibrator):
    name = "uncalibrated"

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return expit(logits)


class TemperatureScalingCalibrator(BaseCalibrator):
    """Optimize scalar temperature T > 0 on validation NLL via L-BFGS."""

    name = "temperature_scaling"

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "TemperatureScalingCalibrator":
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.float32)
        log_temp = nn.Parameter(torch.zeros(1))
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
            loss = criterion(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(_closure)
        self.temperature = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return expit(logits / self.temperature)


class PlattScalingCalibrator(BaseCalibrator):
    """Logistic calibration (Platt scaling): sigmoid(a * z + b)."""

    name = "platt_scaling"

    def __init__(self) -> None:
        self.clf = LogisticRegression(C=1e6, solver="lbfgs")

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "PlattScalingCalibrator":
        self.clf.fit(val_logits.reshape(-1, 1), val_labels.astype(int))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(logits.reshape(-1, 1))[:, 1]


class VectorScalingCalibrator(BaseCalibrator):
    """Regularized affine logit scaling with L2 penalty toward identity."""

    name = "vector_scaling"

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = reg
        self.w = 1.0
        self.b = 0.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "VectorScalingCalibrator":
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.float32)
        w = nn.Parameter(torch.ones(1))
        b = nn.Parameter(torch.zeros(1))
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([w, b], lr=0.05, max_iter=100)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(w * logits_t + b, labels_t) + self.reg * ((w - 1.0) ** 2 + b**2)
            loss.backward()
            return loss

        optimizer.step(_closure)
        self.w = float(w.item())
        self.b = float(b.item())
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return expit(self.w * logits + self.b)


class IsotonicCalibrator(BaseCalibrator):
    """Non-parametric monotonic calibration fitted on validation sigmoid probabilities."""

    name = "isotonic"

    def __init__(self) -> None:
        self.iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> "IsotonicCalibrator":
        probs = expit(val_logits)
        self.iso.fit(probs, val_labels.astype(float))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(expit(logits)), 1e-6, 1.0 - 1e-6)


CALIBRATOR_REGISTRY = {
    "uncalibrated": UncalibratedCalibrator,
    "temperature_scaling": TemperatureScalingCalibrator,
    "platt_scaling": PlattScalingCalibrator,
    "vector_scaling": VectorScalingCalibrator,
    "isotonic": IsotonicCalibrator,
}


def fit_calibrator(method: str, val_logits: np.ndarray, val_labels: np.ndarray) -> BaseCalibrator:
    """Instantiate and fit a named calibrator on validation logits."""
    if method not in CALIBRATOR_REGISTRY:
        raise ValueError(f"Unknown calibration method '{method}'.")
    return CALIBRATOR_REGISTRY[method]().fit(val_logits, val_labels)


def fit_group_temperature_scalers(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    val_groups: np.ndarray,
    min_group_samples: int = 30,
) -> Dict[str, TemperatureScalingCalibrator]:
    """Fit separate Temperature Scaling models per demographic subgroup with global fallback."""
    global_ts = TemperatureScalingCalibrator().fit(val_logits, val_labels)
    scalers: Dict[str, TemperatureScalingCalibrator] = {"__global__": global_ts}
    for grp in np.unique(val_groups):
        mask = val_groups == grp
        if int(mask.sum()) >= min_group_samples and len(np.unique(val_labels[mask])) > 1:
            scalers[str(grp)] = TemperatureScalingCalibrator().fit(val_logits[mask], val_labels[mask])
        else:
            scalers[str(grp)] = global_ts
    return scalers
