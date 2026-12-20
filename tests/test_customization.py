"""Customization hooks: overriding pipeline steps and injecting components."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from torch import nn

import spabridge as sb
from spabridge.pairing import cosine_neighbors

from .conftest import FAST


def test_steps_called_in_order(sections):
    calls = []

    class Traced(sb.SpaBridge):
        def preprocess(self, a, b):
            calls.append("preprocess")
            return super().preprocess(a, b)

        def prior_kernels(self, s):
            calls.append("prior_kernels")
            return super().prior_kernels(s)

        def translate(self, s):
            calls.append("translate")
            return super().translate(s)

        def pair(self, s, estimates, section):
            calls.append(f"pair_{section}")
            return super().pair(s, estimates, section)

        def regress(self, inputs, target):
            calls.append("regress")
            return super().regress(inputs, target)

    Traced(refinement=sb.RefinementConfig(n_rounds=2), **FAST).run(*sections)
    assert calls == ["preprocess", "prior_kernels", "translate"] + ["pair_a", "regress", "pair_b", "regress"] * 2


def test_custom_preprocess_subsets_cells(sections):
    class FirstHundred(sb.PanelCompletion):
        def preprocess(self, a, b):
            data = super().preprocess(a, b)
            for s in "ab":
                data.measured[s], data.coords[s] = data.measured[s][:100], data.coords[s][:100]
                data.obs_names[s] = data.obs_names[s][:100]
            return data

    a, b = sections
    completed_a, completed_b = FirstHundred(**FAST).run(a, b)
    assert completed_a.obs_names.equals(a.obs_names[:100]) and completed_b.n_obs == 100
    np.testing.assert_array_equal(completed_b.obsm["spatial"], b.obsm["spatial"][:100])


def test_custom_encoder(sections):
    class MeanDistanceEncoder(nn.Module):
        """Embeds a cell by an MLP of its sorted neighbour distances."""

        def __init__(self, k, dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(k, 32), nn.ReLU(), nn.Linear(32, dim))

        def forward(self, offsets):
            return self.net(offsets.norm(dim=-1).sort(dim=-1).values)

    class DistanceModel(sb.PanelCompletion):
        def build_encoder(self):
            return MeanDistanceEncoder(self.translation.n_neighbors, self.translation.embedding_dim)

    model = DistanceModel(**FAST)
    model.run(*sections)
    assert isinstance(model.translator_.encoder, MeanDistanceEncoder)


def test_custom_niches(sections):
    class RadiusNiches(sb.PanelCompletion):
        def build_niches(self, coords):
            return super().build_niches(coords) * 2.0

    base, scaled = sb.PanelCompletion(**FAST), RadiusNiches(**FAST)
    base.run(*sections)
    scaled.run(*sections)
    assert not np.allclose(base.translation_result_.embedding["a"], scaled.translation_result_.embedding["a"])


def test_custom_pairing(sections):
    class NearestTranslation(sb.PanelCompletion):
        """Pair each cell with its five most similar cells, with equal weights."""

        def pair(self, s, estimates, section):
            other = "b" if section == "a" else "a"
            query = np.hstack([s.measured[section], estimates[section]])
            reference = np.hstack([estimates[other], s.measured[other]])
            candidates, _ = cosine_neighbors(query, reference, 5)
            return sb.Pairing(candidates, np.ones(candidates.shape, dtype=np.float32))

    model = NearestTranslation(refinement=sb.RefinementConfig(n_rounds=1), **FAST)
    model.run(*sections)
    assert model.pairings_[0]["a"].candidates.shape == (150, 5)
    np.testing.assert_allclose(model.pairings_[0]["b"].weights.sum(1), 1.0)


def test_injected_regressor_and_override(sections):
    injected = sb.PanelCompletion(regressor=LinearRegression(), **FAST)
    injected.run(*sections)
    assert isinstance(injected.regressor, LinearRegression)

    class GeometryOnly(sb.PanelCompletion):
        def regress(self, inputs, target):
            assert list(inputs) == ["measured", "local_mean", "geometry"]
            return super().regress({"geometry": inputs["geometry"]}, target)

    default, geometry_only = sb.PanelCompletion(**FAST), GeometryOnly(**FAST)
    default.run(*sections)
    geometry_only.run(*sections)
    for model in (injected, geometry_only):
        assert not np.allclose(model.estimates_["a"], default.estimates_["a"])


def test_steps_reused_without_run(sections):
    """The steps can be called individually, e.g. to refine one translation with several settings."""
    model = sb.PanelCompletion(**FAST)
    data = model.preprocess(*sections)
    translation = model.translate(data)
    estimates = model.refine(data, translation)
    assert estimates["a"].shape == (150, 5) and estimates["b"].shape == (170, 6)
    assert torch.is_tensor(next(model.translator_.parameters()))
