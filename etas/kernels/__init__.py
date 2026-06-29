"""Mathematical kernels of the ETAS model.

This subpackage collects the elementary functions that define the
Epidemic-Type Aftershock Sequence (ETAS) conditional intensity:

* :mod:`etas.kernels.productivity` -- magnitude productivity ``kappa(m)``
* :mod:`etas.kernels.temporal`     -- modified Omori-Utsu time decay ``g(t)``
* :mod:`etas.kernels.spatial`      -- isotropic power-law space decay ``f(r; m)``
* :mod:`etas.kernels.magnitude`    -- Gutenberg-Richter magnitude distribution

Together they build the conditional intensity (Ogata, 1988):

.. math::

    \\lambda(t, x, y \\mid \\mathcal{H}_t) =
        \\mu\\, u(x, y)
        + \\sum_{i:\\, t_i < t} \\kappa(m_i)\\, g(t - t_i)\\, f(r_{i}; m_i)

where :math:`r_i` is the epicentral distance between the target point and
source event ``i``.

References
----------
Ogata, Y. (1988). Statistical models for earthquake occurrences and residual
analysis for point processes. *JASA*, 83(401), 9-27.
"""

from etas.kernels.magnitude import (
    estimate_beta_tinti,
    estimate_b_value,
    gutenberg_richter_pdf,
    gutenberg_richter_survival,
)
from etas.kernels.productivity import productivity, productivity_grad_params
from etas.kernels.spatial import (
    spatial_kernel,
    spatial_scale,
    simulate_spatial_offsets,
)
from etas.kernels.temporal import (
    omori_kernel,
    omori_integral,
    simulate_omori_times,
)

__all__ = [
    "productivity",
    "productivity_grad_params",
    "omori_kernel",
    "omori_integral",
    "simulate_omori_times",
    "spatial_kernel",
    "spatial_scale",
    "simulate_spatial_offsets",
    "estimate_beta_tinti",
    "estimate_b_value",
    "gutenberg_richter_pdf",
    "gutenberg_richter_survival",
]
