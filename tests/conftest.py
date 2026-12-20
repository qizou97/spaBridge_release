from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import torch

import spabridge as sb

torch.set_num_threads(2)

FAST = dict(translation=sb.TranslationConfig(n_neighbors=16, epochs=1, batch_size=64, precision="32"),
            pairing=sb.PairingConfig(n_candidates=10), device="cpu")


def simulated_section(rng: np.random.Generator, name: str, n_cells: int, n_features: int) -> ad.AnnData:
    """Counts with a spatial trend, as in the quick-start tutorial."""
    xy = rng.uniform(0, 100, (n_cells, 2))
    rate = 1 + (xy[:, :1] / 50) * np.linspace(0.2, 1.0, n_features)
    values = np.log1p(rng.poisson(rate)).astype("float32")
    adata = ad.AnnData(X=values)
    adata.obs_names = [f"{name}_cell{i}" for i in range(n_cells)]
    adata.var_names = [f"{name}_feature{i}" for i in range(n_features)]
    adata.obsm["spatial"] = xy
    adata.layers["log1p"] = values.copy()
    return adata


@pytest.fixture
def sections() -> tuple[ad.AnnData, ad.AnnData]:
    rng = np.random.default_rng(0)
    return simulated_section(rng, "A", 150, 6), simulated_section(rng, "B", 170, 5)
