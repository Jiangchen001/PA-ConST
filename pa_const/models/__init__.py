"""Predictability-Aware Gated Models (Module A) and baselines for H&E-to-ST."""

from .pa_predictor import (
    GaussianNLLPredictor,
    PAConSTPredictor,
    RidgePredictor,
    build_spatial_adj,
    compute_gradient_conflict,
)

__all__ = [
    "PAConSTPredictor",
    "GaussianNLLPredictor",
    "RidgePredictor",
    "build_spatial_adj",
    "compute_gradient_conflict",
]
