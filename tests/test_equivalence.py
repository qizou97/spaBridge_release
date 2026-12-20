"""Numerical equivalence with the reference implementation that produced the manuscript results.

The reference package is loaded from ``$SPABRIDGE_REFERENCE`` (the directory containing its ``__init__.py``),
by default ``../spaBridge_release_v1/src/spabridge`` next to this repository. The tests are skipped when it is
not available. On CPU, both implementations perform the same floating-point operations in the same order, so
the outputs are compared for exact equality.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import spabridge as sb

from .conftest import simulated_section

DEFAULT_REFERENCE = Path(__file__).resolve().parents[2] / "spaBridge_release_v1" / "src" / "spabridge"


@pytest.fixture(scope="module")
def reference():
    path = Path(os.environ.get("SPABRIDGE_REFERENCE", DEFAULT_REFERENCE))
    if not (path / "__init__.py").is_file():
        pytest.skip(f"reference implementation not found at {path}")
    pytest.importorskip("lightning")
    if "spabridge_reference" not in sys.modules:
        spec = importlib.util.spec_from_file_location("spabridge_reference", path / "__init__.py",
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["spabridge_reference"]


def quickstart_case():
    """The simulated sections of the quick-start tutorial."""
    rng = np.random.default_rng(42)
    a, b = simulated_section(rng, "A", 192, 6), simulated_section(rng, "B", 224, 5)
    return a, b, None


def graph_case():
    """Two sections of 300 cells with a random prior graph linking the panels."""
    rng = np.random.default_rng(7)
    a, b = simulated_section(rng, "A", 300, 8), simulated_section(rng, "B", 260, 7)
    features = list(a.var_names) + list(b.var_names)
    pairs = rng.choice(len(features), size=(20, 2))
    edges = [(features[i], features[j], float(w)) for (i, j), w in zip(pairs, rng.uniform(0.4, 1.0, 20))]
    return a, b, edges


CASES = {"quickstart": quickstart_case, "graph": graph_case}
SETTINGS = dict(n_neighbors=16, epochs=3, batch_size=64, precision="32")


def run_reference(ref, a, b, edges):
    """Reference stage 1 and the three variants (spaBridge, -P, -R) from one stage-1 fit."""
    from spabridge_reference.gene_graph import section_kernels
    from spabridge_reference.refinement import refine
    from spabridge_reference.stage1 import train_stage1

    x, y = a.layers["log1p"], b.layers["log1p"]
    coords = {"a": a.obsm["spatial"], "b": b.obsm["spatial"]}
    stage2 = ref.Stage2Config(n_candidates=10)
    _, out = train_stage1(coords["a"], x, coords["b"], y, ref.Stage1Config(**SETTINGS), device="cpu", verbose=False)
    measured = {"a": x, "b": y}
    translation = {s: out[f"translation_{s}"] for s in "ab"}
    geometry = {s: out[f"geometry_{s}"] for s in "ab"}
    results = {"stage1": out, "spabridge_r": translation}
    kernels = None if edges is None else section_kernels(list(a.var_names), list(b.var_names), edges, 0.5)
    for variant, k in (("spabridge_p", None), ("spabridge", kernels)):
        results[variant] = refine(measured, coords, translation, geometry, stage2, k, "cpu", return_pairings=True)
    return results


def run_package(a, b, edges, n_rounds=3):
    model = sb.PanelCompletion(edges, translation=sb.TranslationConfig(**SETTINGS),
                               pairing=sb.PairingConfig(n_candidates=10),
                               refinement=sb.RefinementConfig(n_rounds=n_rounds), device="cpu")
    completed = model.run(a, b)
    return model, completed


def max_differences(ref, a, b, edges):
    """Maximum absolute differences between the reference and this package, by output."""
    expected = run_reference(ref, a, b, edges)
    diffs = {}
    for variant, graph, n_rounds in (("spabridge", edges, 3), ("spabridge_p", None, 3), ("spabridge_r", edges, 0)):
        model, completed = run_package(a, b, graph, n_rounds)
        result = model.translation_result_
        for s in "ab":
            stage1 = expected["stage1"]
            for name, ours, theirs in (("embedding", result.embedding[s], stage1[f"embedding_{s}"]),
                                       ("initial_estimate", result.initial_estimate[s], stage1[f"translation_{s}"]),
                                       ("geometry_estimate", result.geometry_estimate[s], stage1[f"geometry_{s}"])):
                diffs[f"{variant}/{name}_{s}"] = float(np.abs(ours - theirs).max())
            unmeasured = completed["ab".index(s)][:, ~completed["ab".index(s)].var["measured"].to_numpy()].X
            if variant == "spabridge_r":
                theirs = expected[variant][s]
            else:
                estimate, rounds = expected[variant]
                theirs = estimate[s]
                for i, (pairing, (candidates, plan)) in enumerate(zip(model.pairings_, (r[s] for r in rounds))):
                    assert np.array_equal(pairing[s].candidates, candidates), f"{variant} round {i} candidates"
                    diffs[f"{variant}/plan_round{i}_{s}"] = float(np.abs(pairing[s].plan - plan).max())
            diffs[f"{variant}/prediction_{s}"] = float(np.abs(unmeasured - theirs).max())
    return diffs


@pytest.mark.parametrize("case", list(CASES))
def test_matches_reference(reference, case):
    a, b, edges = CASES[case]()
    diffs = max_differences(reference, a, b, edges)
    assert diffs and max(diffs.values()) == 0.0, {k: v for k, v in diffs.items() if v}


def test_pairing_consistency_matches_reference(reference):
    from spabridge_reference.consistency import pairing_consistency
    from spabridge_reference.gene_graph import section_kernels

    a, b, edges = graph_case()
    model, _ = run_package(a, b, edges)
    measured = {"a": a.layers["log1p"], "b": b.layers["log1p"]}
    coords = {"a": a.obsm["spatial"], "b": b.obsm["spatial"]}
    kernels = section_kernels(list(a.var_names), list(b.var_names), edges, 0.5)
    expected = pairing_consistency(measured, coords, model.translation_result_.initial_estimate, kernels,
                                   reference.Stage2Config(n_candidates=10), n_permutations=3, device="cpu")
    assert model.pairing_consistency(n_permutations=3) == expected
