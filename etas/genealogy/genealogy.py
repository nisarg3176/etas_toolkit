"""Probabilistic genealogy of an earthquake catalogue.

Stochastic declustering assigns to every ordered pair ``(i, j)`` a probability
``rho_ij`` that event ``i`` directly triggered event ``j`` (Zhuang, Ogata &
Vere-Jones, 2002). Collecting these probabilities yields a weighted directed
acyclic graph -- the *probabilistic genealogy* -- whose nodes are events and
whose edges carry the triggering probabilities. This module builds that graph
with :mod:`networkx` and provides summary statistics (generation depth, family
sizes, productivity per event) and the maximum-probability *parent tree*.

References:
    Zhuang, J., Ogata, Y. & Vere-Jones, D. (2002). Stochastic declustering of
        space-time earthquake occurrences. *JASA* 97, 369-380.
    Marsan, D. & Lengline, O. (2008). Extending earthquakes' reach through
        cascading. *Science* 319, 1076-1079.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from ..declustering.decluster import DeclusteringResult
from ..io.catalog import Catalog
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GenealogyGraph:
    """A probabilistic triggering graph and its summary statistics.

    Attributes:
        graph: Directed weighted graph; edge ``(i, j)`` weight is ``rho_ij``.
        parent_tree: Directed tree keeping, for each event, only the single
            most-likely parent edge (omitted when the background probability is
            larger than any triggering probability).
        expected_productivity: Expected number of direct offspring of each event
            (row sums of the triggering matrix).
        background_probability: Probability that each event is a background
            (immigrant) event.
        generation: Expected branching generation of each event under the
            most-likely-parent tree (``0`` for roots/background).
    """

    graph: nx.DiGraph
    parent_tree: nx.DiGraph
    expected_productivity: NDArray[np.float64]
    background_probability: NDArray[np.float64]
    generation: NDArray[np.int64]

    def family_sizes(self) -> NDArray[np.int64]:
        """Return the number of descendants of each event in the parent tree.

        Returns:
            Integer array; entry ``i`` is the size of the subtree rooted at ``i``
            (excluding ``i`` itself).
        """
        n = self.graph.number_of_nodes()
        sizes = np.zeros(n, dtype=np.int64)
        for node in nx.topological_sort(self.parent_tree.reverse(copy=False)):
            for child in self.parent_tree.successors(node):
                sizes[node] += 1 + sizes[child]
        return sizes

    def to_edge_dataframe(self, threshold: float = 0.0) -> pd.DataFrame:
        """Export triggering edges above ``threshold`` as a DataFrame.

        Args:
            threshold: Minimum ``rho_ij`` for an edge to be included.

        Returns:
            DataFrame with columns ``source``, ``target``, ``probability``.
        """
        rows = [
            (src, tgt, data["weight"])
            for src, tgt, data in self.graph.edges(data=True)
            if data["weight"] >= threshold
        ]
        return pd.DataFrame(rows, columns=["source", "target", "probability"])


def _triggering_generation(
    parent_tree: nx.DiGraph, n_events: int
) -> NDArray[np.int64]:
    """Compute the generation depth of every node in the parent tree.

    Args:
        parent_tree: Most-likely-parent forest.
        n_events: Total number of events.

    Returns:
        Integer array of generations (roots are ``0``).
    """
    generation = np.zeros(n_events, dtype=np.int64)
    for node in nx.topological_sort(parent_tree):
        preds = list(parent_tree.predecessors(node))
        if preds:
            generation[node] = generation[preds[0]] + 1
    return generation


def build_genealogy(
    result: DeclusteringResult,
    catalog: Catalog,
    edge_threshold: float = 1e-3,
) -> GenealogyGraph:
    """Construct the probabilistic genealogy graph from declustering output.

    Args:
        result: A :class:`DeclusteringResult` carrying the sparse ``rho`` matrix
            and background/parent probabilities.
        catalog: The catalogue the result was computed for; event attributes
            (time, magnitude, coordinates) are attached to graph nodes.
        edge_threshold: Minimum triggering probability for an edge to be added
            to the full graph. The most-likely-parent tree is unaffected.

    Returns:
        A :class:`GenealogyGraph`.

    Raises:
        ValueError: If the catalogue length does not match the result.
    """
    rho: csr_matrix = result.rho_matrix
    n_events = rho.shape[0]
    if len(catalog) != n_events:
        raise ValueError(
            f"Catalog length {len(catalog)} != result size {n_events}."
        )

    graph = nx.DiGraph()
    mags = catalog.magnitudes
    lons = catalog.longitudes
    lats = catalog.latitudes
    days = catalog.days
    for idx in range(n_events):
        graph.add_node(
            idx,
            magnitude=float(mags[idx]),
            longitude=float(lons[idx]),
            latitude=float(lats[idx]),
            days=float(days[idx]),
            background_probability=float(result.background_probability[idx]),
        )

    coo = rho.tocoo()
    for src, tgt, weight in zip(coo.row, coo.col, coo.data):
        if weight >= edge_threshold:
            graph.add_edge(int(src), int(tgt), weight=float(weight))

    expected_productivity = np.asarray(rho.sum(axis=1)).ravel()

    # Most-likely-parent tree: keep the parent edge only when triggering is the
    # most probable origin (i.e. some parent beats the background probability).
    parent_tree = nx.DiGraph()
    parent_tree.add_nodes_from(range(n_events))
    parent = result.most_likely_parent
    parent_prob = result.parent_probability
    bg_prob = result.background_probability
    for idx in range(n_events):
        if parent[idx] >= 0 and parent_prob[idx] >= bg_prob[idx]:
            parent_tree.add_edge(int(parent[idx]), idx,
                                 weight=float(parent_prob[idx]))

    generation = _triggering_generation(parent_tree, n_events)

    logger.info(
        "Genealogy: %d nodes, %d probabilistic edges, %d parent-tree edges.",
        n_events, graph.number_of_edges(), parent_tree.number_of_edges(),
    )
    return GenealogyGraph(
        graph=graph,
        parent_tree=parent_tree,
        expected_productivity=expected_productivity,
        background_probability=bg_prob,
        generation=generation,
    )


def genealogy_statistics(genealogy: GenealogyGraph) -> dict[str, float]:
    """Summarise a genealogy graph.

    Args:
        genealogy: A :class:`GenealogyGraph`.

    Returns:
        Dictionary of scalar statistics: number of roots, maximum generation,
        mean/max expected productivity, largest family size, and the expected
        number of background events.
    """
    family_sizes = genealogy.family_sizes()
    roots = [
        node
        for node in genealogy.parent_tree.nodes
        if genealogy.parent_tree.in_degree(node) == 0
    ]
    return {
        "n_events": float(genealogy.graph.number_of_nodes()),
        "n_roots": float(len(roots)),
        "max_generation": float(genealogy.generation.max(initial=0)),
        "mean_productivity": float(genealogy.expected_productivity.mean()),
        "max_productivity": float(genealogy.expected_productivity.max(initial=0.0)),
        "largest_family": float(family_sizes.max(initial=0)),
        "expected_background": float(genealogy.background_probability.sum()),
    }


def compute_genealogy(
    result,
    catalog: Catalog,
    rng: np.random.Generator | None = None,
    edge_threshold: float = 1e-3,
) -> GenealogyGraph:
    """Convenience: decluster a calibration result and build its genealogy.

    Wraps :func:`etas.declustering.decluster.decluster` followed by
    :func:`build_genealogy`, returning the probabilistic triggering graph
    (the ``rho_ij`` matrix, background probabilities and most-likely-parent
    tree) in one call.

    Args:
        result: A :class:`~etas.calibration.em.CalibrationResult`.
        catalog: The catalogue the result was fitted on.
        rng: Unused placeholder for API symmetry with stochastic declustering.
        edge_threshold: Minimum ``rho_ij`` retained as a graph edge.

    Returns:
        A :class:`GenealogyGraph`.
    """
    from ..declustering.decluster import decluster

    decl = decluster(result)
    return build_genealogy(decl, catalog, edge_threshold=edge_threshold)


__all__ = [
    "GenealogyGraph",
    "build_genealogy",
    "compute_genealogy",
    "genealogy_statistics",
]
