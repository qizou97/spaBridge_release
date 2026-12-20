"""Public interface: inputs, outputs, variants and input validation."""
from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import spabridge as sb
from spabridge.cli import main

from .conftest import FAST


def test_complete_sections_output(sections):
    a, b = sections
    completed_a, completed_b = sb.complete_sections(a, b, **FAST)
    features = list(a.var_names) + list(b.var_names)
    for source, completed in ((a, completed_a), (b, completed_b)):
        assert completed.obs_names.equals(source.obs_names)
        assert list(completed.var_names) == features
        assert completed.var["measured"].tolist() == [f in source.var_names for f in features]
        np.testing.assert_array_equal(completed[:, source.var_names].X, source.layers["log1p"])
        predicted = completed[:, ~completed.var["measured"].to_numpy()].X
        assert np.isfinite(predicted).all() and (predicted >= 0).all()
        np.testing.assert_array_equal(completed.obsm["spatial"], source.obsm["spatial"])
        assert completed.obsm["X_spabridge"].shape == (source.n_obs, 128)
        estimate = completed.obsm["spabridge_initial_estimate"]
        assert list(estimate.columns) == [f for f in features if f not in source.var_names]
        assert completed.uns["spabridge"]["refinement"]["n_rounds"] == 3
    assert a.shape == (150, 6) and "measured" not in a.var  # inputs untouched


def test_write_and_read(sections, tmp_path):
    completed_a, _ = sb.complete_sections(*sections, **FAST)
    completed_a.write_h5ad(tmp_path / "a.h5ad")
    reloaded = ad.read_h5ad(tmp_path / "a.h5ad")
    np.testing.assert_array_equal(reloaded.X, completed_a.X)
    assert reloaded.uns["spabridge"]["section"] == "a"


def test_variants(sections):
    a, b = sections
    edges = [("A_feature0", "B_feature0", 0.9), ("A_feature1", "B_feature2", 0.6)]
    full = sb.PanelCompletion(edges, **FAST)
    full.run(a, b)
    no_prior = sb.PanelCompletion(None, **FAST)
    no_prior.run(a, b)
    no_refinement = sb.PanelCompletion(edges, refinement=sb.RefinementConfig(n_rounds=0), **FAST)
    no_refinement.run(a, b)
    # spaBridge-R returns the translator estimates and never pairs cells.
    assert no_refinement.pairings_ == []
    for s in "ab":
        np.testing.assert_array_equal(no_refinement.estimates_[s], full.translation_result_.initial_estimate[s])
        assert not np.array_equal(full.estimates_[s], no_prior.estimates_[s])
    assert full.kernels_ is not None and no_prior.kernels_ is None
    assert len(full.pairings_) == 3


def test_reads_x_sparse_and_custom_keys(sections):
    a, b = sections
    for adata in (a, b):
        adata.X = sparse.csr_matrix(adata.layers.pop("log1p"))
        adata.obsm["aligned"] = adata.obsm.pop("spatial")
    completed_a, _ = sb.complete_sections(a, b, layer=None, spatial_key="aligned", **FAST)
    np.testing.assert_array_equal(completed_a[:, a.var_names].X, a.X.toarray())
    assert "aligned" in completed_a.obsm


def test_gene_graph_from_csv(sections, tmp_path):
    path = tmp_path / "graph.csv"
    pd.DataFrame({"feature_a": ["A_feature0"], "feature_b": ["B_feature0"], "score": [0.8]}).to_csv(path, index=False)
    model = sb.PanelCompletion(path, refinement=sb.RefinementConfig(n_rounds=1), **FAST)
    model.run(*sections)
    kernel = model.kernels_["a"].astype(np.float64)
    assert (kernel @ kernel)[0, 6] > 0  # A_feature0 is coupled with B_feature0


def _shared_feature(a, b):
    b.var_names = ["A_feature0"] + list(b.var_names[1:])


def _negative_values(a, b):
    a.layers["log1p"] = -a.layers["log1p"] - 1


def _one_coordinate(a, b):
    a.obsm["spatial"] = a.obsm["spatial"][:, :1]


def _missing_layer(a, b):
    del a.layers["log1p"]


def _duplicated_cells(a, b):
    a.obs_names = ["c"] * a.n_obs


@pytest.mark.parametrize("change, message", [
    (_shared_feature, "disjoint"), (_negative_values, "nonnegative"), (_one_coordinate, r"\(n_cells, 2\)"),
    (_missing_layer, "no layer"), (_duplicated_cells, "unique"),
])
def test_invalid_input(sections, change, message):
    a, b = sections
    change(a, b)
    with pytest.raises(ValueError, match=message):
        sb.PanelCompletion(**FAST).preprocess(a, b)


def test_invalid_config():
    with pytest.raises(ValueError, match="divisible"):
        sb.TranslationConfig(point_dim=30, n_heads=4)
    with pytest.raises(TypeError):
        sb.PairingConfig(n_candiates=5)
    with pytest.raises(ValueError, match="n_rounds"):
        sb.RefinementConfig(n_rounds=-1)


def test_pairing_consistency(sections):
    a, b = sections
    model = sb.PanelCompletion([("A_feature0", "B_feature0", 0.9)], **FAST)
    model.run(a, b)
    scores = model.pairing_consistency(n_permutations=2)
    assert set(scores) == {"a", "b"} and all(np.isfinite(v["score"]) for v in scores.values())
    with pytest.raises(ValueError, match="prior graph"):
        no_prior = sb.PanelCompletion(**FAST)
        no_prior.run(a, b)
        no_prior.pairing_consistency()


def test_rna_protein_lifts_gene_graph(sections):
    rna, protein = sections
    protein.var_names = ["CD8", "CD20", "CD3e", "PanCK", "CD68"]
    protein_genes = pd.DataFrame({"protein": ["CD8", "CD8", "CD20"], "gene": ["CD8A", "CD8B", "MS4A1"]})
    gene_graph = [("CD8A", "A_feature0", 0.7), ("A_feature1", "CD8B", 0.9), ("MS4A1", "CD8B", 0.5),
                  ("A_feature0", "A_feature2", 0.4)]
    model = sb.RNAProteinCompletion(gene_graph, protein_genes, **FAST)
    assert model.translation.batch_size == 64  # FAST overrides the RNA-protein default of 512
    assert sb.RNAProteinCompletion().translation.batch_size == 512
    completed_rna, completed_protein = model.run(rna, protein)
    assert set(completed_rna.var_names[~completed_rna.var["measured"].to_numpy()]) == set(protein.var_names)
    root = model.kernels_["a"].astype(np.float64)
    kernel = root @ root
    features = list(rna.var_names) + list(protein.var_names)
    assert kernel[features.index("A_feature0"), features.index("CD8")] > 0
    assert kernel[features.index("A_feature1"), features.index("CD8")] > 0
    assert kernel[features.index("A_feature3"), features.index("CD8")] == 0


def test_cli(sections, tmp_path):
    a, b = sections
    a.write_h5ad(tmp_path / "a.h5ad")
    b.write_h5ad(tmp_path / "b.h5ad")
    config = {"translation": {"n_neighbors": 16, "epochs": 1, "batch_size": 64, "precision": "32"},
              "pairing": {"n_candidates": 10}, "refinement": {"n_rounds": 1}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    main([str(tmp_path / "a.h5ad"), str(tmp_path / "b.h5ad"), "--output", str(tmp_path / "out"),
          "--config", str(tmp_path / "config.json"), "--device", "cpu"])
    completed = ad.read_h5ad(tmp_path / "out" / "section_b.h5ad")
    assert completed.shape == (170, 11)
    assert completed.uns["spabridge"]["refinement"]["n_rounds"] == 1
