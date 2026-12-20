"""Prior knowledge of molecular relationships (Methods, "Prior knowledge of molecular relationships").

Profiles are compared after mapping standardized features through :math:`K_t^{1/2}`, where
:math:`K_t = \\exp(-tL)` and :math:`L` is the symmetric normalized Laplacian of the prior graph restricted to
the features of both sections. Features without an edge are left unchanged, and :math:`t = 0` is the identity.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

__all__ = ["Edges", "read_edges", "heat_kernel_root", "section_kernels", "smooth_profiles", "protein_feature_edges"]

Edges = list[tuple[str, str, float]]
"""Undirected weighted edges ``(feature, feature, weight)``."""


def read_edges(graph: str | os.PathLike | pd.DataFrame | Iterable[tuple[str, str, float]]) -> Edges:
    """Read prior-graph edges.

    Parameters
    ----------
    graph
        A CSV file with a header whose first three columns are two feature names and a positive weight,
        a :class:`~pandas.DataFrame` with the same columns, or an iterable of ``(feature, feature, weight)``.

    Returns
    -------
    List of ``(feature, feature, weight)`` tuples.
    """
    if isinstance(graph, (str, os.PathLike)):
        graph = pd.read_csv(graph)
    if isinstance(graph, pd.DataFrame):
        if graph.shape[1] < 3:
            raise ValueError("a gene graph table needs three columns: feature, feature and weight")
        return list(graph.iloc[:, :3].itertuples(index=False, name=None))
    return [tuple(edge) for edge in graph]


def heat_kernel_root(features: Sequence[str], edges: Edges, heat_time: float) -> np.ndarray:
    """:math:`K_t^{1/2} = \\exp(-tL/2)` over ``features``.

    Self-loops, nonpositive weights and edges to other features are ignored; duplicated edges keep the
    largest weight. Each connected component is diagonalized separately, so features of different components
    stay exactly uncoupled.

    Returns
    -------
    ``(len(features), len(features))`` float32 array.
    """
    n = len(features)
    if heat_time == 0:
        return np.eye(n, dtype=np.float32)
    position = {f: i for i, f in enumerate(features)}
    weights = np.zeros((n, n))
    for u, v, w in edges:
        if u in position and v in position and u != v and w > 0:
            i, j = position[u], position[v]
            weights[i, j] = weights[j, i] = max(weights[i, j], w)
    root = np.eye(n, dtype=np.float64)
    n_components, labels = connected_components(weights > 0, directed=False)
    for component in range(n_components):
        idx = np.flatnonzero(labels == component)
        if len(idx) <= 1:
            continue
        sub = weights[np.ix_(idx, idx)]
        inv_sqrt = 1.0 / np.sqrt(np.maximum(sub.sum(1), 1e-12))
        laplacian = np.eye(len(idx)) - inv_sqrt[:, None] * sub * inv_sqrt[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        root[np.ix_(idx, idx)] = (eigenvectors * np.exp(-heat_time * eigenvalues / 2)) @ eigenvectors.T
    return root.astype(np.float32)


def section_kernels(features_a: Sequence[str], features_b: Sequence[str], edges: Edges,
                    heat_time: float) -> dict[str, np.ndarray]:
    """:math:`K_t^{1/2}` for each section, ordered as [its measured features, its unmeasured features]."""
    return {"a": heat_kernel_root(list(features_a) + list(features_b), edges, heat_time),
            "b": heat_kernel_root(list(features_b) + list(features_a), edges, heat_time)}


def smooth_profiles(query: np.ndarray, reference: np.ndarray, kernel_root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth query and reference profiles by ``kernel_root`` in pooled standardized units (equation (21))."""
    pooled = np.vstack([query, reference])
    mean, std = pooled.mean(0), pooled.std(0) + 1e-6
    return ((query - mean) / std @ kernel_root) * std + mean, ((reference - mean) / std @ kernel_root) * std + mean


def protein_feature_edges(gene_edges: Edges, protein_genes: Mapping[str, Sequence[str]],
                          genes: Sequence[str]) -> Edges:
    """Lift a gene-gene graph to a graph over measured genes and proteins.

    The graph contains gene-gene edges between measured genes, an edge from each protein to every measured
    gene linked to one of its coding genes (the largest weight is kept), and protein-protein edges through
    edges between their coding genes. A protein is never linked to its own coding genes: in the manuscript the
    coding genes of measured proteins were removed from the RNA inputs, and a measured coding gene keeps only
    its gene-gene edges.

    Parameters
    ----------
    gene_edges
        Gene-gene edges, for example STRING functional associations.
    protein_genes
        Coding genes of each measured protein, ``{protein: [gene, ...]}``.
    genes
        Measured genes of the RNA section.

    Returns
    -------
    Edges over ``genes`` and the proteins.
    """
    coding = {gene for encoding in protein_genes.values() for gene in encoding}
    protein_of = {gene: protein for protein, encoding in protein_genes.items() for gene in encoding}
    measured, usable = set(genes), set(genes) - coding
    gene_partner: dict[tuple[str, str], float] = {}
    edges: Edges = []
    for u, v, w in gene_edges:
        if u in measured and v in measured:
            edges.append((u, v, w))
        for source, target in ((u, v), (v, u)):
            if source in protein_of and target in usable:
                key = (protein_of[source], target)
                gene_partner[key] = max(gene_partner.get(key, -np.inf), w)
        if u in protein_of and v in protein_of and protein_of[u] != protein_of[v]:
            edges.append((protein_of[u], protein_of[v], w))
    return [(protein, gene, w) for (protein, gene), w in gene_partner.items()] + edges
