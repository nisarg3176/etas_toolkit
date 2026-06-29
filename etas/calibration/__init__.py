"""ETAS parameter calibration via the EM (Veen-Schoenberg) algorithm.

* :mod:`etas.calibration.intensity` -- conditional intensity, triggering
  densities, the latent-variable Q-function and the observed-data
  log-likelihood.
* :mod:`etas.calibration.em`        -- the :class:`~etas.calibration.em.ETASCalibrator`
  driving the E-step / M-step iteration with multiple restarts.

References
----------
Veen, A., & Schoenberg, F. P. (2008). Estimation of space-time branching
process models in seismology using an EM-type algorithm. *JASA*, 103(482),
614-624.
"""

from etas.calibration.em import CalibrationResult, ETASCalibrator
from etas.calibration.intensity import (
    EventGeometry,
    TriggerPairs,
    intensity_at_events,
    log_likelihood,
)

__all__ = [
    "ETASCalibrator",
    "CalibrationResult",
    "EventGeometry",
    "TriggerPairs",
    "intensity_at_events",
    "log_likelihood",
]
