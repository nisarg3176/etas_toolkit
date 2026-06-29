"""Background-rate estimation via kernel density estimation.

Implements the variable / fixed-bandwidth Gaussian KDE of the background
seismicity field ``mu(x, y)``, with bandwidth chosen by likelihood
cross-validation (Helmstetter et al., 2007), weighted by the background
probabilities produced in the EM E-step (Zhuang et al., 2002).
"""

from etas.background.kde import (
    BackgroundField,
    cross_validate_bandwidth,
    estimate_background_field,
)

__all__ = [
    "BackgroundField",
    "estimate_background_field",
    "cross_validate_bandwidth",
]
