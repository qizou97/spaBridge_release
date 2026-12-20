"""Cell pairing by sparse unbalanced optimal transport (Methods, "Cell pairing").

Query cell :math:`i` of one section is represented as :math:`u_i = [x_i, \\hat{x}_i]` (measured features,
estimate of the other section's features) and reference cell :math:`j` of the other section as
:math:`v_j = [\\hat{x}_j, x_j]`, both over the query section's features followed by the reference section's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import PairingConfig
from .geometry import neighbor_mean

__all__ = ["Pairing", "cosine_neighbors", "csls_neighbors", "merge_candidates", "pair_cost", "unbalanced_sinkhorn",
           "transport_mean", "pair_cells"]

_CHUNK = 1024
DeviceLike = str | torch.device


@dataclass
class Pairing:
    """Candidate partners and transport plan of the query cells of one section.

    Attributes
    ----------
    candidates
        ``(n_query, n_slots)`` indices of candidate reference cells; a reference may repeat within a row.
    plan
        ``(n_query, n_slots)`` transport plan :math:`\\pi_{ij}` on the candidate slots; repeated candidates
        carry zero mass.
    """

    candidates: np.ndarray
    plan: np.ndarray

    @property
    def weights(self) -> np.ndarray:
        """Pairing weights :math:`w_{ij}`: the plan normalized per query cell (rows without mass stay zero)."""
        row_sum = self.plan.sum(1, keepdims=True)
        return self.plan / np.where(row_sum > 0, row_sum, 1.0)


def _tensor(array: np.ndarray, device: DeviceLike) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)


def _unit(t: torch.Tensor) -> torch.Tensor:
    return t / (t.norm(dim=1, keepdim=True) + 1e-8)


def cosine_neighbors(query: np.ndarray, reference: np.ndarray, k: int,
                     device: DeviceLike = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the ``k`` most similar references of each query (``k`` is capped)."""
    q, r = _unit(_tensor(query, device)), _unit(_tensor(reference, device))
    k = min(k, r.shape[0])
    index = np.empty((q.shape[0], k), dtype=np.int64)
    similarity = np.empty((q.shape[0], k), dtype=np.float32)
    for s in range(0, q.shape[0], _CHUNK):
        top = torch.topk(q[s:s + _CHUNK] @ r.T, k=k, dim=1, largest=True)
        index[s:s + _CHUNK], similarity[s:s + _CHUNK] = top.indices.cpu().numpy(), top.values.cpu().numpy()
    return index, similarity


def csls_neighbors(query: np.ndarray, reference: np.ndarray, k: int, hub_neighbors: int,
                   device: DeviceLike = "cpu") -> np.ndarray:
    """The ``k`` references with the highest cross-domain similarity local scaling (equation (13)).

    The score is :math:`2\\cos(q, r) - h(r)`, with :math:`h(r)` the mean similarity of reference :math:`r`
    to its ``hub_neighbors`` most similar queries. The query's own hub term does not change its ranking.
    """
    _, reference_to_query = cosine_neighbors(reference, query, hub_neighbors, device)
    hub = torch.as_tensor(reference_to_query.mean(1), device=device)
    q, r = _unit(_tensor(query, device)), _unit(_tensor(reference, device))
    k = min(k, r.shape[0])
    index = np.empty((q.shape[0], k), dtype=np.int64)
    for s in range(0, q.shape[0], _CHUNK):
        index[s:s + _CHUNK] = torch.topk(2 * (q[s:s + _CHUNK] @ r.T) - hub[None, :], k, dim=1).indices.cpu().numpy()
    return index


def merge_candidates(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate candidate lists and flag references repeated within a row (the first occurrence is kept)."""
    index = np.hstack(lists)
    order = np.argsort(index, axis=1, kind="stable")
    ranked = np.take_along_axis(index, order, axis=1)
    duplicate = np.zeros(index.shape, dtype=bool)
    np.put_along_axis(duplicate, order[:, 1:], ranked[:, 1:] == ranked[:, :-1], axis=1)
    return index, duplicate


def pair_cost(query_measured: np.ndarray, query_estimate: np.ndarray, reference_estimate: np.ndarray,
              reference_measured: np.ndarray, candidates: np.ndarray, device: DeviceLike = "cpu") -> np.ndarray:
    """Pair cost :math:`c_{ij}` of every (query, candidate) slot (equation (14)).

    The mean squared error between the reference's measured features and the query's estimate of them, plus
    that between the query's measured features and the reference's estimate of them.
    """
    qm, qe, re, rm = (_tensor(v, device) for v in (query_measured, query_estimate, reference_estimate,
                                                     reference_measured))
    idx = torch.as_tensor(candidates, dtype=torch.long, device=device)
    cost = np.empty(idx.shape, dtype=np.float32)
    for s in range(0, idx.shape[0], _CHUNK):
        c = idx[s:s + _CHUNK]
        cost_reference = ((rm[c] - qe[s:s + _CHUNK, None, :]) ** 2).mean(2)
        cost_query = ((qm[s:s + _CHUNK, None, :] - re[c]) ** 2).mean(2)
        cost[s:s + _CHUNK] = (cost_reference + cost_query).cpu().numpy()
    return cost


def unbalanced_sinkhorn(candidates: np.ndarray, cost: np.ndarray, n_reference: int, epsilon: float,
                        marginal_relaxation: float, n_iterations: int, device: DeviceLike = "cpu") -> np.ndarray:
    """Entropic unbalanced transport plan on uniform marginals, restricted to the candidate slots.

    Solves equation (15) with the scaling iterations of equations (16)-(18). Slots with infinite cost get
    zero mass.

    Returns
    -------
    ``(n_query, n_slots)`` plan entries.
    """
    idx = torch.as_tensor(candidates, dtype=torch.long, device=device)
    kernel = torch.exp(-torch.as_tensor(cost, dtype=torch.float32, device=device) / epsilon)
    n_query = idx.shape[0]
    power = marginal_relaxation / (marginal_relaxation + epsilon)
    mass_query = torch.full((n_query,), 1.0 / n_query, device=device)
    mass_reference = torch.full((n_reference,), 1.0 / n_reference, device=device)
    u = torch.full((n_query,), 1.0 / n_query, device=device)
    v = torch.full((n_reference,), 1.0 / n_reference, device=device)
    for _ in range(n_iterations):
        column = torch.zeros(n_reference, device=device).scatter_add_(0, idx.reshape(-1),
                                                                       (kernel * u.unsqueeze(1)).reshape(-1))
        v = (mass_reference / (column + 1e-8)).pow(power)
        u = (mass_query / ((kernel * v[idx]).sum(dim=1) + 1e-8)).pow(power)
    return (u.unsqueeze(1) * kernel * v[idx]).cpu().numpy()


def transport_mean(pairing: Pairing, values: np.ndarray, device: DeviceLike = "cpu") -> np.ndarray:
    """Pairing-weighted mean of reference ``values`` for every query cell (equation (22))."""
    values = _tensor(values, device)
    idx = torch.as_tensor(pairing.candidates, dtype=torch.long, device=device)
    w = _tensor(pairing.plan, device)
    row_sum = w.sum(dim=1, keepdim=True)
    w = w / torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
    return torch.cat([torch.einsum("ck,ckg->cg", w[s:s + _CHUNK], values[idx[s:s + _CHUNK]])
                      for s in range(0, idx.shape[0], _CHUNK)]).cpu().numpy()


def pair_cells(query_measured: np.ndarray, query_estimate: np.ndarray, reference_estimate: np.ndarray,
               reference_measured: np.ndarray, query_coords: np.ndarray, reference_coords: np.ndarray,
               config: PairingConfig, device: DeviceLike = "cpu") -> Pairing:
    """Pair every query cell with candidate reference cells by unbalanced optimal transport.

    Parameters
    ----------
    query_measured, query_estimate
        Measured features of the query cells and their estimates of the reference section's features.
    reference_estimate, reference_measured
        Estimates of the query section's features in the reference cells and their measured features.
    query_coords, reference_coords
        Within-section coordinates, used by the local-mean-profile candidate list.
    config
        Pairing parameters.
    device
        Torch device of the similarity, cost and transport computations.

    Returns
    -------
    The candidates (cosine, CSLS and local-mean-profile lists, concatenated) and their transport plan.
    """
    query = np.hstack([query_measured, query_estimate]).astype(np.float32)
    reference = np.hstack([reference_estimate, reference_measured]).astype(np.float32)
    pooled = np.vstack([query, reference])
    mean, std = pooled.mean(0), pooled.std(0) + 1e-6
    zq, zr = (query - mean) / std, (reference - mean) / std
    k = config.n_candidates
    candidates, duplicate = merge_candidates([
        cosine_neighbors(zq, zr, k, device)[0],
        csls_neighbors(zq, zr, k, config.csls_hub_neighbors, device),
        cosine_neighbors(neighbor_mean(zq, query_coords, config.niche_profile_neighbors),
                         neighbor_mean(zr, reference_coords, config.niche_profile_neighbors), k, device)[0],
    ])
    cost = pair_cost(query_measured, query_estimate, reference_estimate, reference_measured, candidates, device)
    cost = cost - cost[~duplicate].min()
    cost = cost / max(float(np.median(cost[~duplicate])), 1e-8)
    cost[duplicate] = np.inf
    plan = unbalanced_sinkhorn(candidates, cost, reference.shape[0], config.epsilon, config.marginal_relaxation,
                               config.n_iterations, device)
    return Pairing(candidates, plan)
