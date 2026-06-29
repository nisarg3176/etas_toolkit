"""Model-consistency checks and residual diagnostics."""

from __future__ import annotations

from .validate import (
    ValidationReport,
    check_likelihood_monotonicity,
    check_magnitude_normalisation,
    check_probability_conservation,
    check_spatial_normalisation,
    check_temporal_normalisation,
    ks_uniformity_test,
    transformed_time_residuals,
    validate_model,
)

__all__ = [
    "ValidationReport",
    "check_likelihood_monotonicity",
    "check_magnitude_normalisation",
    "check_probability_conservation",
    "check_spatial_normalisation",
    "check_temporal_normalisation",
    "ks_uniformity_test",
    "transformed_time_residuals",
    "validate_model",
]
