"""Confidence calibration, reliability metrics, and selective deferral."""

from .calibrators import (
    IsotonicCalibrator,
    PlattScalingCalibrator,
    TemperatureScalingCalibrator,
    UncalibratedCalibrator,
    VectorScalingCalibrator,
    fit_calibrator,
    fit_group_temperature_scalers,
)
from .deferral import compute_aurc, compute_deferral_curve
from .metrics import compute_calibration_metrics

__all__ = [
    "UncalibratedCalibrator",
    "TemperatureScalingCalibrator",
    "PlattScalingCalibrator",
    "VectorScalingCalibrator",
    "IsotonicCalibrator",
    "fit_calibrator",
    "fit_group_temperature_scalers",
    "compute_calibration_metrics",
    "compute_deferral_curve",
    "compute_aurc",
]
