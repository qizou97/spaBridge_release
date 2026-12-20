"""Permutation-invariant geometry encoder shared across sections (Methods, "Shared geometry encoder").

Each normalized offset is expanded into Fourier features and projected into a point feature. Pooling by
multi-head attention (PMA) condenses the point features into learned representatives, set attention blocks
(SABs) model their interactions, and a second PMA with one query pools them into the geometry embedding.
"""
from __future__ import annotations

import math

import torch
from torch import nn

__all__ = ["fourier_features", "AttentionBlock", "AttentionPooling", "GeometryEncoder"]


def fourier_features(offsets: torch.Tensor, n_frequency_bands: int) -> torch.Tensor:
    """Map ``(..., 2)`` offsets to :math:`[\\delta, \\sin(2^l\\pi\\delta), \\cos(2^l\\pi\\delta)]_{l<L}` (equation (2))."""
    frequencies = 2 ** torch.arange(n_frequency_bands, device=offsets.device, dtype=offsets.dtype) * math.pi
    angles = offsets.unsqueeze(-1) * frequencies
    encoded = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    return torch.cat([offsets, encoded.flatten(-2)], dim=-1)


class AttentionBlock(nn.Module):
    """Attention block :math:`\\mathcal{A}(Q, M) = LN(U + FFN(U))`, :math:`U = LN(Q + MHA(Q, M))` (equations (4)-(6))."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.norm_attention = nn.LayerNorm(dim)
        self.norm_feed_forward = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(query, context, context, need_weights=False)
        hidden = self.norm_attention(query + attended)
        return self.norm_feed_forward(hidden + self.feed_forward(hidden))


class AttentionPooling(nn.Module):
    """Pooling by multi-head attention: ``n_queries`` learned queries attending over a point set."""

    def __init__(self, dim: int, n_heads: int, n_queries: int) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, n_queries, dim))
        nn.init.xavier_uniform_(self.queries)
        self.block = AttentionBlock(dim, n_heads)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.block(self.queries.expand(points.shape[0], -1, -1), points)


class GeometryEncoder(nn.Module):
    """Shared geometry encoder :math:`E`: offsets ``(batch, k, 2)`` to embeddings ``(batch, embedding_dim)``.

    Parameters
    ----------
    offset_scale
        Factor dividing the offsets before the Fourier expansion, :math:`\\sqrt{k/\\pi}` by default.
    n_frequency_bands
        Number :math:`L` of Fourier frequency bands.
    point_dim
        Dimension of the point features and attention blocks.
    n_representatives
        Number of learned queries of the first PMA.
    n_self_attention_blocks
        Number of SABs.
    n_heads
        Number of attention heads; must divide ``point_dim``.
    embedding_dim
        Dimension of the output embedding.
    """

    def __init__(self, offset_scale: float, n_frequency_bands: int = 6, point_dim: int = 64,
                 n_representatives: int = 32, n_self_attention_blocks: int = 2, n_heads: int = 4,
                 embedding_dim: int = 128) -> None:
        super().__init__()
        if point_dim % n_heads:
            raise ValueError(f"point_dim ({point_dim}) must be divisible by n_heads ({n_heads})")
        self.offset_scale = offset_scale
        self.n_frequency_bands = n_frequency_bands
        self.point_projection = nn.Sequential(nn.Linear(2 * (1 + 2 * n_frequency_bands), point_dim), nn.ReLU())
        self.pool_representatives = AttentionPooling(point_dim, n_heads, n_representatives)
        self.self_attention = nn.ModuleList(
            [AttentionBlock(point_dim, n_heads) for _ in range(n_self_attention_blocks)])
        self.pool_niche = AttentionPooling(point_dim, n_heads, 1)
        self.output = nn.Linear(point_dim, embedding_dim)

    def forward(self, offsets: torch.Tensor) -> torch.Tensor:
        points = self.point_projection(fourier_features(offsets / self.offset_scale, self.n_frequency_bands))
        representatives = self.pool_representatives(points)
        for block in self.self_attention:
            representatives = block(representatives, representatives)
        return self.output(self.pool_niche(representatives)[:, 0])
