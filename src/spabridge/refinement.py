"""Regression refinement (Methods, "Regression refinement")."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.base import RegressorMixin, clone

__all__ = ["standardize", "fit_predict"]


def standardize(block: np.ndarray) -> np.ndarray:
    """Standardize each column across cells (a constant column becomes zero)."""
    return (block - block.mean(0)) / (block.std(0) + 1e-6)


def fit_predict(blocks: Sequence[np.ndarray], target: np.ndarray, regressor: RegressorMixin) -> np.ndarray:
    """Fit a clone of ``regressor`` on the standardized, concatenated ``blocks`` and predict the same cells.

    Implements equations (23), (25) and (26): predictions are clipped at zero.

    Parameters
    ----------
    blocks
        ``(n_cells, p_k)`` input blocks, standardized separately and concatenated in order.
    target
        ``(n_cells, n_targets)`` regression target :math:`\\mathbf{p}_i`.
    regressor
        A scikit-learn regressor; it is cloned before fitting.
    """
    design = np.hstack([standardize(b) for b in blocks])
    return np.maximum(clone(regressor).fit(design, target).predict(design), 0.0)
