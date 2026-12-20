"""Parameters of the three spaBridge steps.

Defaults are the settings of the manuscript (Methods, "The spaBridge model" and "Model optimization").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

__all__ = ["TranslationConfig", "PairingConfig", "RefinementConfig"]


def _require_positive(config: object, names: tuple[str, ...]) -> None:
    for name in names:
        if getattr(config, name) <= 0:
            raise ValueError(f"{type(config).__name__}.{name} must be positive, got {getattr(config, name)!r}")


@dataclass(frozen=True)
class TranslationConfig:
    """Geometry-guided translation: geometry encoder, decoders, translators and their training.

    Parameters
    ----------
    n_neighbors
        Number :math:`k` of nearest cells describing the local cellular geometry of each cell.
        Must be smaller than the number of cells of either section.
    offset_scale
        Factor dividing the offsets (in median nearest-neighbour distances) before the Fourier expansion.
        ``None`` uses the expected neighbourhood radius :math:`\\sqrt{k/\\pi}`.
    n_frequency_bands
        Number :math:`L` of Fourier frequency bands.
    point_dim
        Dimension of the projected point features; must be divisible by ``n_heads``.
    n_representatives
        Number of learned queries of the first pooling by multi-head attention (PMA).
    n_self_attention_blocks
        Number of set attention blocks (SABs) applied to the representatives.
    n_heads
        Number of attention heads.
    embedding_dim
        Dimension of the geometry embedding :math:`\\mathbf{z}_i`.
    decoder_hidden_dim
        Hidden units of the section-specific decoders.
    translator_hidden_dim
        Hidden units of the cross-section translators.
    epochs
        Training epochs; each epoch covers the smaller section once.
    batch_size
        Cells drawn from each section per training step.
    learning_rate
        Adam learning rate.
    random_rotation
        Rotate each local geometry by an independent random angle during training.
    seed
        Seed of parameter initialization and batch order.
    precision
        ``"32"`` trains in float32; ``"bf16"`` uses bfloat16 autocast on CUDA devices; ``"auto"`` selects
        ``"bf16"`` on CUDA devices that support it and ``"32"`` otherwise.
    """

    n_neighbors: int = 1024
    offset_scale: float | None = None
    n_frequency_bands: int = 6
    point_dim: int = 64
    n_representatives: int = 32
    n_self_attention_blocks: int = 2
    n_heads: int = 4
    embedding_dim: int = 128
    decoder_hidden_dim: int = 1024
    translator_hidden_dim: int = 64
    epochs: int = 50
    batch_size: int = 2048
    learning_rate: float = 1e-3
    random_rotation: bool = False
    seed: int = 0
    precision: Literal["auto", "32", "bf16"] = "auto"

    def __post_init__(self) -> None:
        _require_positive(self, ("n_neighbors", "n_frequency_bands", "point_dim", "n_representatives", "n_heads",
                                 "embedding_dim", "decoder_hidden_dim", "translator_hidden_dim", "epochs",
                                 "batch_size", "learning_rate"))
        if self.n_self_attention_blocks < 0:
            raise ValueError("TranslationConfig.n_self_attention_blocks must be nonnegative")
        if self.point_dim % self.n_heads:
            raise ValueError(f"point_dim ({self.point_dim}) must be divisible by n_heads ({self.n_heads})")
        if self.offset_scale is not None and self.offset_scale <= 0:
            raise ValueError("TranslationConfig.offset_scale must be positive or None")
        if self.precision not in ("auto", "32", "bf16"):
            raise ValueError(f"precision must be 'auto', '32' or 'bf16', got {self.precision!r}")

    @property
    def resolved_offset_scale(self) -> float:
        """The offset scale in use: ``offset_scale``, or :math:`\\sqrt{k/\\pi}` when it is ``None``."""
        return math.sqrt(self.n_neighbors / math.pi) if self.offset_scale is None else self.offset_scale


@dataclass(frozen=True)
class PairingConfig:
    """Cell pairing by unbalanced entropic optimal transport over candidate partners.

    Parameters
    ----------
    n_candidates
        Length of each of the three candidate lists (cosine similarity, CSLS and local mean profile);
        their union holds at most ``3 * n_candidates`` partners per cell.
    csls_hub_neighbors
        Number of nearest query cells defining the hub score :math:`h_j` of a reference cell in CSLS.
    niche_profile_neighbors
        Number of nearest other cells averaged into the local mean profile of the third candidate list.
    epsilon
        Entropic regularization :math:`\\varepsilon`.
    marginal_relaxation
        Weight :math:`\\gamma` of the Kullback-Leibler marginal penalties.
    n_iterations
        Number of Sinkhorn scaling iterations.
    heat_time
        Diffusion time :math:`t` of the prior-graph heat kernel; ``0`` disables the prior.
    """

    n_candidates: int = 50
    csls_hub_neighbors: int = 10
    niche_profile_neighbors: int = 10
    epsilon: float = 1.0
    marginal_relaxation: float = 0.5
    n_iterations: int = 50
    heat_time: float = 0.5

    def __post_init__(self) -> None:
        _require_positive(self, ("n_candidates", "csls_hub_neighbors", "niche_profile_neighbors", "epsilon",
                                 "marginal_relaxation", "n_iterations"))
        if self.heat_time < 0:
            raise ValueError("PairingConfig.heat_time must be nonnegative")


@dataclass(frozen=True)
class RefinementConfig:
    """Regression refinement.

    Parameters
    ----------
    n_rounds
        Rounds of cell pairing and regression: an initial fit followed by ``n_rounds - 1`` refinements.
        ``0`` returns the translator estimates of geometry-guided translation (spaBridge-R).
    local_mean_neighbors
        Number of nearest other cells averaged into the neighbour mean :math:`\\bar{\\mathbf{x}}_i`.
    ridge_alpha
        Ridge penalty :math:`\\lambda`.
    """

    n_rounds: int = 3
    local_mean_neighbors: int = 10
    ridge_alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.n_rounds < 0:
            raise ValueError("RefinementConfig.n_rounds must be nonnegative")
        _require_positive(self, ("local_mean_neighbors",))
        if self.ridge_alpha < 0:
            raise ValueError("RefinementConfig.ridge_alpha must be nonnegative")
