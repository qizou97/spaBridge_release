"""Geometry-guided translation (Methods, "Geometry-guided translation" and "Model optimization")."""
from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import TranslationConfig
from .geometry import rotate_niches

__all__ = ["PanelDecoder", "PanelTranslator", "GeometryTranslator", "TranslationResult", "fit_geometry_translator"]

logger = logging.getLogger(__name__)

_INFERENCE_BATCH = 2048


class PanelDecoder(nn.Module):
    """Section-specific decoder: geometry embedding to the measured features of one section."""

    def __init__(self, embedding_dim: int, n_features: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, n_features), nn.Softplus())

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


class PanelTranslator(nn.Module):
    """Cross-section translator: the measured profile of a cell to the features of the other section."""

    def __init__(self, n_features_in: int, hidden_dim: int, n_features_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features_in, hidden_dim), nn.LeakyReLU(0.1),
                                 nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, n_features_out), nn.Softplus())

    def forward(self, expression: torch.Tensor) -> torch.Tensor:
        return self.net(expression)


class GeometryTranslator(nn.Module):
    """Shared geometry encoder :math:`E`, decoders :math:`Dec_1, Dec_2` and translators :math:`T_{1\\to2}, T_{2\\to1}`.

    Parameters
    ----------
    encoder
        Module mapping ``(batch, k, 2)`` offsets to ``(batch, config.embedding_dim)`` embeddings.
    n_features_a, n_features_b
        Number of measured features of sections a and b.
    config
        Translation parameters.
    """

    def __init__(self, encoder: nn.Module, n_features_a: int, n_features_b: int, config: TranslationConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder
        self.decoder_a = PanelDecoder(config.embedding_dim, n_features_a, config.decoder_hidden_dim)
        self.decoder_b = PanelDecoder(config.embedding_dim, n_features_b, config.decoder_hidden_dim)
        self.translator_ab = PanelTranslator(n_features_a, config.translator_hidden_dim, n_features_b)
        self.translator_ba = PanelTranslator(n_features_b, config.translator_hidden_dim, n_features_a)

    def loss(self, niches_a: torch.Tensor, x: torch.Tensor, niches_b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Training loss :math:`\\mathcal{L}_{rec} + \\mathcal{L}_{cross} + \\mathcal{L}_{cycle}` (equations (29)-(32))."""
        if self.config.random_rotation:
            niches_a, niches_b = rotate_niches(niches_a), rotate_niches(niches_b)
        z_a, z_b = self.encoder(niches_a), self.encoder(niches_b)
        d_a, d_b = self.decoder_b(z_a).detach(), self.decoder_a(z_b).detach()  # sg[D_1], sg[D_2]
        # Terms are evaluated and summed in a fixed order so that training is reproducible bit for bit.
        loss = (F.mse_loss(self.decoder_a(z_a), x) + F.mse_loss(self.decoder_b(z_b), y)          # L_rec
                + F.mse_loss(self.translator_ab(x), d_a) + F.mse_loss(self.translator_ba(y), d_b))  # L_cross
        return loss + F.mse_loss(self.translator_ab(d_b), y) + F.mse_loss(self.translator_ba(d_a), x)  # L_cycle

    @torch.no_grad()
    def _infer(self, module: Callable[[torch.Tensor], torch.Tensor], inputs: np.ndarray, clip: bool) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        out = np.concatenate([
            module(torch.as_tensor(inputs[s:s + _INFERENCE_BATCH], dtype=torch.float32, device=device)).cpu().numpy()
            for s in range(0, len(inputs), _INFERENCE_BATCH)])
        return np.maximum(out, 0.0) if clip else out

    def embed(self, niches: np.ndarray) -> np.ndarray:
        """Geometry embeddings :math:`Z` of ``(n_cells, k, 2)`` offsets."""
        return self._infer(self.encoder, niches, clip=False)

    def geometry_estimate(self, niches: np.ndarray, section: str) -> np.ndarray:
        """Geometry-based estimate :math:`D` of the unmeasured features: :math:`Dec_2(Z_1)` for ``"a"``, :math:`Dec_1(Z_2)` for ``"b"``."""
        decoder = self.decoder_b if section == "a" else self.decoder_a
        return self._infer(lambda n: decoder(self.encoder(n)), niches, clip=True)

    def initial_estimate(self, measured: np.ndarray, section: str) -> np.ndarray:
        """Translator estimate :math:`\\hat{x}^{(0)}` of the unmeasured features from the measured profiles."""
        return self._infer(self.translator_ab if section == "a" else self.translator_ba, measured, clip=True)


@dataclass
class TranslationResult:
    """Outputs of geometry-guided translation; each field maps a section (``"a"``, ``"b"``) to an array.

    Attributes
    ----------
    embedding
        Geometry embeddings :math:`\\mathbf{z}`, ``(n_cells, embedding_dim)``.
    geometry_estimate
        Geometry-based estimates :math:`\\mathbf{d}` of the unmeasured features, ``(n_cells, n_unmeasured)``.
    initial_estimate
        Translator estimates :math:`\\hat{\\mathbf{x}}^{(0)}` of the unmeasured features, ``(n_cells, n_unmeasured)``.
    """

    embedding: dict[str, np.ndarray]
    geometry_estimate: dict[str, np.ndarray]
    initial_estimate: dict[str, np.ndarray]


@contextlib.contextmanager
def seeded(seed: int, device: torch.device) -> Iterator[None]:
    """Seed the torch generators inside the block and restore the caller's generator states afterwards."""
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def _autocast(config: TranslationConfig, device: torch.device) -> contextlib.AbstractContextManager:
    precision = config.precision
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "32"
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _loader(niches: np.ndarray, measured: np.ndarray, batch_size: int) -> DataLoader:
    # A final batch of one cell would break batch normalization in training mode; it is dropped.
    tensors = (torch.as_tensor(np.asarray(niches, dtype=np.float32)),
               torch.as_tensor(np.asarray(measured, dtype=np.float32)))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size,
                      shuffle=True, drop_last=len(measured) % batch_size == 1)


def fit_geometry_translator(model: GeometryTranslator, niches: dict[str, np.ndarray],
                            measured: dict[str, np.ndarray], device: torch.device) -> GeometryTranslator:
    """Train ``model`` with Adam; each step draws one batch of cells from each section.

    Each epoch covers the smaller section once. Batch order follows the global torch generator; seed it
    (see ``spabridge.translation.seeded``) before building the model for reproducible results.
    """
    config = model.config
    model.to(device)
    loaders = [_loader(niches[s], measured[s], config.batch_size) for s in ("a", "b")]
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    autocast = _autocast(config, device)
    start = time.time()
    model.train()
    for epoch in range(config.epochs):
        total, steps = torch.zeros((), device=device), 0
        for (niches_a, x), (niches_b, y) in zip(*loaders):
            optimizer.zero_grad()
            with autocast:
                loss = model.loss(niches_a.to(device), x.to(device), niches_b.to(device), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.detach()
            steps += 1
        logger.debug("Epoch %d/%d: loss %.4f", epoch + 1, config.epochs, total.item() / max(steps, 1))
    logger.info("Trained geometry-guided translation for %d epochs in %.1f s (final loss %.4f).",
                config.epochs, time.time() - start, total.item() / max(steps, 1))
    return model
