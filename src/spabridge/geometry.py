"""Within-section spatial neighbourhoods (Methods, "Local cellular geometry" and equation (24))."""
from __future__ import annotations

import logging
import math

import numpy as np
import torch
from scipy.spatial import cKDTree

__all__ = ["spatial_neighbors", "build_niches", "neighbor_mean", "rotate_niches"]

logger = logging.getLogger(__name__)

_CHUNK = 16384


def _query_excluding_self(tree: cKDTree, coords: np.ndarray, rows: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Indices of the ``n_neighbors`` nearest other cells of ``rows``, the cell itself excluded by index.

    With duplicated coordinates the cell need not come first among the cells at distance zero, so it is
    removed by index; if it is not among the ``n_neighbors + 1`` nearest cells, the farthest one is dropped.
    """
    _, idx = tree.query(coords[rows], k=n_neighbors + 1, workers=-1)
    is_self = idx == rows[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    return idx[~is_self].reshape(len(rows), n_neighbors)


def spatial_neighbors(coords: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Indices of each cell's nearest other cells within its section.

    Parameters
    ----------
    coords
        ``(n_cells, 2)`` coordinates.
    n_neighbors
        Number of neighbours; capped at ``n_cells - 1`` with a warning.

    Returns
    -------
    ``(n_cells, n_neighbors)`` integer array, nearest first.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n_cells = coords.shape[0]
    if n_neighbors > n_cells - 1:
        logger.warning("Capping %d neighbours at %d for a section of %d cells.", n_neighbors, n_cells - 1, n_cells)
        n_neighbors = n_cells - 1
    tree = cKDTree(coords)
    return np.concatenate([_query_excluding_self(tree, coords, np.arange(s, min(s + _CHUNK, n_cells)), n_neighbors)
                           for s in range(0, n_cells, _CHUNK)])


def build_niches(coords: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Normalized relative offsets of each cell's ``n_neighbors`` nearest cells (equation (1)).

    Offsets are divided by the median nearest-neighbour distance :math:`d_{nn}` of the section. The factor
    :math:`\\sqrt{k/\\pi}` is applied by the encoder (:attr:`GeometryEncoder.offset_scale`).

    Parameters
    ----------
    coords
        ``(n_cells, 2)`` coordinates in the frame of the section.
    n_neighbors
        Number :math:`k` of neighbours; must be smaller than ``n_cells``.

    Returns
    -------
    ``(n_cells, n_neighbors, 2)`` float32 array.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n_cells = coords.shape[0]
    if not 0 < n_neighbors < n_cells:
        raise ValueError(f"n_neighbors ({n_neighbors}) must be between 1 and the number of cells minus one "
                         f"({n_cells - 1})")
    tree = cKDTree(coords)
    nearest, _ = tree.query(coords, k=2, workers=-1)
    median_nn_distance = np.median(nearest[:, 1])
    if median_nn_distance == 0:
        raise ValueError("the median nearest-neighbour distance is zero: most cells share their coordinates")
    offsets = np.empty((n_cells, n_neighbors, 2), dtype=np.float32)
    for start in range(0, n_cells, _CHUNK):
        rows = np.arange(start, min(start + _CHUNK, n_cells))
        idx = _query_excluding_self(tree, coords, rows, n_neighbors)
        offsets[rows] = ((coords[idx] - coords[rows][:, None, :]) / median_nn_distance).astype(np.float32)
    return offsets


def neighbor_mean(values: np.ndarray, coords: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Mean of ``values`` over each cell's ``n_neighbors`` nearest other cells (equation (24)).

    ``n_neighbors`` is capped at ``n_cells - 1`` with a warning.
    """
    idx = spatial_neighbors(coords, n_neighbors)
    return np.concatenate([values[chunk].mean(1) for chunk in np.array_split(idx, 64)])


def rotate_niches(offsets: torch.Tensor) -> torch.Tensor:
    """Rotate every local geometry of a ``(batch, k, 2)`` tensor by an independent uniform random angle."""
    theta = torch.rand(offsets.shape[0], device=offsets.device, dtype=offsets.dtype) * (2 * math.pi)
    cos, sin = torch.cos(theta), torch.sin(theta)
    rotation = torch.stack([torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2)
    return torch.bmm(offsets, rotation.transpose(1, 2))
