"""Stochastic declustering and probabilistic genealogy.

Turns a calibrated ETAS fit into the probabilistic triggering structure of the
catalogue: the sparse ``rho_ij`` matrix, per-event background and triggered
probabilities, most-likely parents, and stochastic thinning into background and
triggered sub-catalogues (Zhuang et al., 2002).
"""

from etas.declustering.decluster import (
    DeclusteringResult,
    decluster,
    stochastic_decluster,
)

__all__ = ["DeclusteringResult", "decluster", "stochastic_decluster"]
