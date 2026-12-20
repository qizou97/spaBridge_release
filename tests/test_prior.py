"""Prior graph: heat kernel and the gene-to-protein lift."""
from __future__ import annotations

import numpy as np
import pandas as pd

from spabridge.prior import heat_kernel_root, protein_feature_edges, read_edges


def test_heat_kernel_root_components():
    features = ["a0", "a1", "a2", "b0", "b1", "b2", "b3"]
    edges = [("a0", "b0", 0.8), ("a1", "a2", 0.7), ("b1", "b2", 0.9), ("a0", "unknown", 1.0)]
    root = heat_kernel_root(features, edges, 0.5).astype(np.float64)
    kernel_ab = (root @ root)[:3, 3:]
    assert np.abs(kernel_ab[:, 0]).sum() > 1e-4
    assert np.all(kernel_ab[:, 1:] == 0.0)
    np.testing.assert_allclose(root, root.T, atol=1e-6)
    assert np.array_equal(heat_kernel_root(features, edges, 0.0), np.eye(len(features), dtype=np.float32))


def test_read_edges(tmp_path):
    table = pd.DataFrame({"u": ["x"], "v": ["y"], "w": [0.5], "extra": [1]})
    table.to_csv(tmp_path / "g.csv", index=False)
    assert read_edges(tmp_path / "g.csv") == read_edges(table) == read_edges([("x", "y", 0.5)]) == [("x", "y", 0.5)]


def test_protein_feature_edges():
    protein_genes = {"CD8": ["CD8A", "CD8B"], "CD20": ["MS4A1"]}
    gene_edges = [("CD8A", "G1", 0.5), ("G1", "CD8B", 0.9), ("G1", "G2", 0.4), ("CD8A", "MS4A1", 0.6),
                  ("CD8A", "CD8B", 0.99), ("G3", "G4", 0.7)]
    edges = protein_feature_edges(gene_edges, protein_genes, ["G1", "G2", "G3"])
    assert sorted(edges) == sorted([("CD8", "G1", 0.9), ("G1", "G2", 0.4), ("CD8", "CD20", 0.6)])
