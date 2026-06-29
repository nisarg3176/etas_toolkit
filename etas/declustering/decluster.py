"""Stochastic declustering: the ``rho_ij`` matrix and background separation.

Given a calibrated ETAS fit, the E-step responsibilities define a probabilistic
genealogy:

* ``rho_ij`` -- probability that event ``j`` was triggered directly by event
  ``i`` (a sparse matrix; rows are sources, columns targets);
* ``phi_j``  -- probability that event ``j`` is background (``= 1 - sum_i rho_ij``);
* ``most_likely_parent_j`` -- the source maximising ``rho_ij`` for target ``j``.

Stochastic declustering (Zhuang et al., 2002) realises a *thinning*: each event
is independently assigned to the background with probability ``phi_j``, giving a
background sub-catalogue whose expected size is ``sum_j phi_j``.

References
----------
Zhuang, J., Ogata, Y., & Vere-Jones, D. (2002). *JASA*, 97(458), 369-380.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from etas.calibration.em import CalibrationResult
from etas.io.catalog import Catalog
from etas.utils.logging import get_logger

__all__ = ["DeclusteringResult", "decluster", "stochastic_decluster"]

logger = get_logger(__name__)


@dataclass
class DeclusteringResult:
    """Probabilistic genealogy derived from a calibrated ETAS fit.

    Attributes:
        rho_matrix: Sparse ``(n, n)`` matrix of triggering probabilities;
            ``rho_matrix[i, j]`` is ``P(i -> j)``.
        background_probability: ``phi_j`` for each event.
        triggered_probability: ``1 - phi_j`` for each event.
        most_likely_parent: Index of the most probable parent per event, or
            ``-1`` where background dominates.
        parent_probability: ``max_i rho_ij`` for each event.
        expected_n_background: ``sum_j phi_j``.
    """

    rho_matrix: csr_matrix
    background_probability: NDArray[np.float64]
    triggered_probability: NDArray[np.float64]
    most_likely_parent: NDArray[np.int64]
    parent_probability: NDArray[np.float64]
    expected_n_background: float

    def to_dataframe(self, catalog: Catalog) -> pd.DataFrame:
        """Annotate a catalogue with declustering quantities.

        Args:
            catalog: The calibrated catalogue (same ordering as the fit).

        Returns:
            A copy of ``catalog.events`` with added ``background_probability``,
            ``triggered_probability``, ``most_likely_parent`` and
            ``parent_probability`` columns.
        """
        df = catalog.events.copy()
        df["background_probability"] = self.background_probability
        df["triggered_probability"] = self.triggered_probability
        df["most_likely_parent"] = self.most_likely_parent
        df["parent_probability"] = self.parent_probability
        return df


def decluster(result: CalibrationResult) -> DeclusteringResult:
    """Build the probabilistic genealogy from a calibration result.

    Args:
        result: A fitted :class:`~etas.calibration.em.CalibrationResult`.

    Returns:
        A :class:`DeclusteringResult`.
    """
    n = result.geometry.n
    pairs = result.pairs
    rho = result.responsibilities

    rho_matrix = csr_matrix(
        (rho, (pairs.source, pairs.target)), shape=(n, n)
    )
    phi = np.asarray(result.background_probability, dtype=np.float64)
    triggered = 1.0 - phi

    most_likely_parent = np.full(n, -1, dtype=np.int64)
    parent_probability = np.zeros(n, dtype=np.float64)
    # For each target, find the source with the largest rho.
    order = np.argsort(pairs.target, kind="stable")
    tgt_sorted = pairs.target[order]
    src_sorted = pairs.source[order]
    rho_sorted = rho[order]
    start = 0
    for tgt, grp in _group_runs(tgt_sorted):
        sl = slice(start, start + grp)
        start += grp
        local = rho_sorted[sl]
        if local.size == 0:
            continue
        best = np.argmax(local)
        parent_probability[tgt] = local[best]
        if local[best] >= phi[tgt]:
            most_likely_parent[tgt] = src_sorted[sl][best]

    expected_bg = float(np.sum(phi))
    logger.info(
        "Declustering: expected background events = %.1f / %d (%.1f%%).",
        expected_bg, n, 100.0 * expected_bg / n,
    )
    return DeclusteringResult(
        rho_matrix=rho_matrix,
        background_probability=phi,
        triggered_probability=triggered,
        most_likely_parent=most_likely_parent,
        parent_probability=parent_probability,
        expected_n_background=expected_bg,
    )


def _group_runs(sorted_targets: NDArray[np.int64]):
    """Yield ``(target_index, run_length)`` over a sorted target array."""
    if sorted_targets.size == 0:
        return
    boundaries = np.flatnonzero(np.diff(sorted_targets)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [sorted_targets.size]))
    for s, e in zip(starts, ends):
        yield int(sorted_targets[s]), int(e - s)


def stochastic_decluster(
    result: CalibrationResult,
    catalog: Catalog,
    seed: int | None = None,
) -> tuple[Catalog, Catalog]:
    """Realise one stochastic thinning into background / triggered catalogues.

    Each event is assigned to the background with probability ``phi_j`` and to
    the triggered set otherwise.

    Args:
        result: A fitted calibration result.
        catalog: The calibrated catalogue.
        seed: Optional random seed for reproducibility.

    Returns:
        Tuple ``(background_catalog, triggered_catalog)``.
    """
    rng = np.random.default_rng(seed)
    phi = np.asarray(result.background_probability, dtype=np.float64)
    is_background = rng.uniform(size=phi.size) < phi
    bg = catalog.events[is_background].drop(columns=["days"], errors="ignore")
    tr = catalog.events[~is_background].drop(columns=["days"], errors="ignore")
    logger.info(
        "Stochastic decluster: %d background, %d triggered.",
        int(is_background.sum()), int((~is_background).sum()),
    )
    return (
        Catalog.from_dataframe(bg, catalog.reference_time),
        Catalog.from_dataframe(tr, catalog.reference_time),
    )
