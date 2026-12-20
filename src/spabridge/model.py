"""The spaBridge pipeline and its ready-made tasks."""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.base import RegressorMixin
from sklearn.linear_model import Ridge
from torch import nn

from . import geometry
from .config import PairingConfig, RefinementConfig, TranslationConfig
from .encoder import GeometryEncoder
from .pairing import Pairing, pair_cells, transport_mean
from .prior import protein_feature_edges, read_edges, section_kernels, smooth_profiles
from .refinement import fit_predict
from .translation import GeometryTranslator, TranslationResult, fit_geometry_translator, seeded

__all__ = ["Sections", "SpaBridge", "PanelCompletion", "RNAProteinCompletion", "complete_sections"]

logger = logging.getLogger(__name__)

SECTIONS = ("a", "b")
GeneGraph = str | os.PathLike | pd.DataFrame | Iterable[tuple[str, str, float]]


def _other(section: str) -> str:
    return "b" if section == "a" else "a"


@dataclass
class Sections:
    """Measured data of the two sections; each field maps ``"a"`` and ``"b"`` to that section's value.

    Attributes
    ----------
    measured
        ``(n_cells, n_features)`` float32 measured profiles :math:`X`.
    coords
        ``(n_cells, 2)`` float64 coordinates in the frame of the section.
    features
        Names of the measured features; the two sections share none.
    obs_names
        Names of the cells, a subset of the input AnnData's ``obs_names`` in the row order of ``measured``.
    """

    measured: dict[str, np.ndarray]
    coords: dict[str, np.ndarray]
    features: dict[str, list[str]]
    obs_names: dict[str, pd.Index]


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device 'cuda' was requested but CUDA is not available; use device='cpu'")
    return device


def read_section(adata: ad.AnnData, layer: str | None, spatial_key: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Validated measured profiles and coordinates of one section.

    Returns
    -------
    ``(n_cells, n_features)`` float32 values from ``adata.layers[layer]`` (``adata.X`` if ``layer`` is None)
    and ``(n_cells, 2)`` float64 coordinates from ``adata.obsm[spatial_key]``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError(f"section {name} must be an AnnData object, got {type(adata).__name__}")
    if adata.n_obs < 2 or adata.n_vars < 1:
        raise ValueError(f"section {name} needs at least two cells and one feature, got shape {adata.shape}")
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError(f"cell and feature names of section {name} must be unique")
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"section {name} has no layer {layer!r} (layers: {list(adata.layers)}); "
                         "pass layer=None to read X")
    if spatial_key not in adata.obsm:
        raise ValueError(f"section {name} has no obsm[{spatial_key!r}] (obsm keys: {list(adata.obsm)})")
    matrix = adata.X if layer is None else adata.layers[layer]
    values = np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float32)
    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if coords.shape != (adata.n_obs, 2) or not np.isfinite(coords).all():
        raise ValueError(f"obsm[{spatial_key!r}] of section {name} must be a finite (n_cells, 2) array, "
                         f"got shape {coords.shape}")
    if not np.isfinite(values).all() or (values < 0).any():
        source = "X" if layer is None else f"layers[{layer!r}]"
        raise ValueError(f"{source} of section {name} must hold finite, nonnegative values (log1p expression)")
    return values, coords


def _feature_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of ``a`` with the same column of ``b``; constant columns score 0."""
    a, b = a - a.mean(0), b - b.mean(0)
    denominator = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return np.where(denominator > 0, (a * b).sum(0) / np.where(denominator > 0, denominator, 1.0), 0.0)


class SpaBridge:
    """Reconstruct the unmeasured features of two sections that measure disjoint feature sets.

    The pipeline runs three steps (Methods, "The spaBridge model"), each an overridable method:

    1. :meth:`translate`, geometry-guided translation: a shared geometry encoder (:meth:`build_encoder`)
       embeds the local cellular geometry of each cell (:meth:`build_niches`); section-specific decoders and
       cross-section translators give initial estimates of each section's unmeasured features.
    2. :meth:`pair`, cell pairing: unbalanced optimal transport pairs each cell with candidate partners of the
       other section, optionally on profiles smoothed by a prior graph (:meth:`prior_kernels`).
    3. :meth:`regress`, regression refinement: a ridge regression predicts the pairing-weighted measured
       profiles of the partners. :meth:`refine` alternates pairing and regression.

    :meth:`preprocess` reads and checks the input and :meth:`run` executes the steps in order. Subclass and
    override any step to customize it; see the customization guide.

    Parameters
    ----------
    gene_graph
        Prior graph over the features of both sections: a CSV file whose first three columns are two feature
        names and a positive weight, an equivalent :class:`~pandas.DataFrame`, or ``(feature, feature,
        weight)`` tuples. ``None`` pairs cells on standardized profiles alone (spaBridge-P).
    translation
        Geometry-guided translation parameters.
    pairing
        Cell pairing parameters.
    refinement
        Regression refinement parameters; ``RefinementConfig(n_rounds=0)`` stops after translation
        (spaBridge-R).
    regressor
        scikit-learn regressor of the refinement step; ``None`` uses ``Ridge(alpha=refinement.ridge_alpha)``.
    layer
        Layer holding nonnegative log1p values; ``None`` reads ``X``.
    spatial_key
        Key of the ``(n_cells, 2)`` coordinates in ``obsm``.
    device
        Torch device; ``None`` selects CUDA when available.

    Attributes
    ----------
    sections_
        :class:`Sections` read by :meth:`preprocess` in the last :meth:`run`.
    kernels_
        Prior-graph kernels :math:`K_t^{1/2}` of each section, or ``None`` without a prior graph.
    translation_result_
        :class:`~spabridge.translation.TranslationResult` of the last run.
    translator_
        Trained :class:`~spabridge.translation.GeometryTranslator`.
    pairings_
        One ``{section: Pairing}`` dictionary per refinement round.
    estimates_
        Final estimates of each section's unmeasured features.
    """

    def __init__(self, gene_graph: GeneGraph | None = None, *, translation: TranslationConfig | None = None,
                 pairing: PairingConfig | None = None, refinement: RefinementConfig | None = None,
                 regressor: RegressorMixin | None = None, layer: str | None = "log1p", spatial_key: str = "spatial",
                 device: str | torch.device | None = None) -> None:
        self.gene_graph = gene_graph
        self.translation = translation or TranslationConfig()
        self.pairing = pairing or PairingConfig()
        self.refinement = refinement or RefinementConfig()
        self.regressor = Ridge(alpha=self.refinement.ridge_alpha) if regressor is None else regressor
        self.layer = layer
        self.spatial_key = spatial_key
        self.device = _resolve_device(device)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(gene_graph={'None' if self.gene_graph is None else 'given'}, "
                f"translation={self.translation}, pairing={self.pairing}, refinement={self.refinement}, "
                f"device={str(self.device)!r})")

    # Step 0: input --------------------------------------------------------------------------------------------

    def preprocess(self, section_a: ad.AnnData, section_b: ad.AnnData) -> Sections:
        """Read and check the measured profiles and coordinates of both sections.

        Parameters
        ----------
        section_a, section_b
            Sections with their measured features only. The feature names of the two sections must be disjoint.

        Returns
        -------
        The :class:`Sections` passed to the other steps. An override may transform values or coordinates or
        keep a subset of cells (listed in ``obs_names``).
        """
        overlap = set(section_a.var_names) & set(section_b.var_names)
        if overlap:
            raise ValueError(f"the measured features of the two sections must be disjoint; {len(overlap)} shared "
                             f"names, e.g. {sorted(overlap)[:5]}. Rename features measured in different "
                             "modalities (for example protein 'CD68' as 'CD68_protein').")
        measured, coords = {}, {}
        for name, adata in zip(SECTIONS, (section_a, section_b)):
            measured[name], coords[name] = read_section(adata, self.layer, self.spatial_key, name)
        return Sections(measured, coords, {"a": list(section_a.var_names), "b": list(section_b.var_names)},
                        {"a": section_a.obs_names.copy(), "b": section_b.obs_names.copy()})

    # Step 1: geometry-guided translation ---------------------------------------------------------------------

    def build_niches(self, coords: np.ndarray) -> np.ndarray:
        """Local cellular geometry of each cell: ``(n_cells, k, 2)`` normalized offsets of its nearest cells."""
        k, n_cells = self.translation.n_neighbors, len(coords)
        if k >= n_cells:
            raise ValueError(f"TranslationConfig.n_neighbors ({k}) must be smaller than the number of cells of each "
                             f"section; a section has {n_cells} cells")
        return geometry.build_niches(coords, k)

    def build_encoder(self) -> nn.Module:
        """Shared geometry encoder mapping ``(batch, k, 2)`` offsets to ``(batch, embedding_dim)`` embeddings.

        Called once per :meth:`translate`, after the training seed is set.
        """
        config = self.translation
        return GeometryEncoder(offset_scale=config.resolved_offset_scale, n_frequency_bands=config.n_frequency_bands,
                               point_dim=config.point_dim, n_representatives=config.n_representatives,
                               n_self_attention_blocks=config.n_self_attention_blocks, n_heads=config.n_heads,
                               embedding_dim=config.embedding_dim)

    def translate(self, sections: Sections) -> TranslationResult:
        """Geometry-guided translation: train the encoder, decoders and translators on both sections.

        Parameters
        ----------
        sections
            Output of :meth:`preprocess`.

        Returns
        -------
        Geometry embeddings, geometry-based estimates :math:`D` and initial estimates
        :math:`\\hat{X}^{(0)}` of each section's unmeasured features.
        """
        config = self.translation
        niches = {s: self.build_niches(sections.coords[s]) for s in SECTIONS}
        with seeded(config.seed, self.device):
            model = GeometryTranslator(self.build_encoder(), sections.measured["a"].shape[1],
                                       sections.measured["b"].shape[1], config)
            fit_geometry_translator(model, niches, sections.measured, self.device)
        self.translator_ = model
        return TranslationResult(
            embedding={s: model.embed(niches[s]) for s in SECTIONS},
            geometry_estimate={s: model.geometry_estimate(niches[s], s) for s in SECTIONS},
            initial_estimate={s: model.initial_estimate(sections.measured[s], s) for s in SECTIONS})

    # Step 2: cell pairing ------------------------------------------------------------------------------------

    def prior_kernels(self, sections: Sections) -> dict[str, np.ndarray] | None:
        """Heat-kernel roots :math:`K_t^{1/2}` of the prior graph, ordered [measured, unmeasured] per section.

        Returns ``None`` when no prior graph is given (identity metric, spaBridge-P).
        """
        if self.gene_graph is None:
            return None
        return section_kernels(sections.features["a"], sections.features["b"], read_edges(self.gene_graph),
                               self.pairing.heat_time)

    def pair(self, sections: Sections, estimates: Mapping[str, np.ndarray], section: str) -> Pairing:
        """Pair the cells of ``section`` with cells of the other section.

        Parameters
        ----------
        sections
            Output of :meth:`preprocess`.
        estimates
            Current estimates of each section's unmeasured features.
        section
            ``"a"`` or ``"b"``, the section whose cells are paired.

        Returns
        -------
        Candidate partners and transport plan of each cell of ``section``.
        """
        if not hasattr(self, "kernels_"):
            self.kernels_ = self.prior_kernels(sections)
        other = _other(section)
        query = np.hstack([sections.measured[section], estimates[section]])
        reference = np.hstack([estimates[other], sections.measured[other]])
        if self.kernels_ is not None:
            query, reference = smooth_profiles(query, reference, self.kernels_[section])
        n = sections.measured[section].shape[1]
        return pair_cells(query[:, :n], query[:, n:], reference[:, :n], reference[:, n:], sections.coords[section],
                          sections.coords[other], self.pairing, self.device)

    # Step 3: regression refinement ---------------------------------------------------------------------------

    def regress(self, inputs: Mapping[str, np.ndarray], target: np.ndarray) -> np.ndarray:
        """Fit the refinement regression on one section and predict its unmeasured features.

        Parameters
        ----------
        inputs
            ``"measured"`` profiles, their spatial-neighbour ``"local_mean"`` and the ``"geometry"`` estimate,
            each ``(n_cells, p_k)``.
        target
            ``(n_cells, n_unmeasured)`` pairing-weighted measured profiles of the partners.

        Returns
        -------
        ``(n_cells, n_unmeasured)`` refined estimates.
        """
        return fit_predict(list(inputs.values()), target, self.regressor)

    def refine(self, sections: Sections, translation: TranslationResult) -> dict[str, np.ndarray]:
        """Alternate :meth:`pair` and :meth:`regress` for ``refinement.n_rounds`` rounds.

        Both sections are updated from the estimates of the previous round, starting from the initial
        estimates. Returns the initial estimates when ``n_rounds`` is 0.
        """
        config = self.refinement
        estimates = translation.initial_estimate
        self.pairings_ = []
        if config.n_rounds == 0:
            return dict(estimates)
        local_mean = {s: geometry.neighbor_mean(sections.measured[s], sections.coords[s], config.local_mean_neighbors)
                      for s in SECTIONS}
        for round_index in range(config.n_rounds):
            start = time.time()
            updated, pairings = {}, {}
            for section in SECTIONS:
                pairings[section] = self.pair(sections, estimates, section)
                target = transport_mean(pairings[section], sections.measured[_other(section)], self.device)
                inputs = {"measured": sections.measured[section], "local_mean": local_mean[section],
                          "geometry": translation.geometry_estimate[section]}
                updated[section] = self.regress(inputs, target)
            estimates = updated
            self.pairings_.append(pairings)
            logger.info("Refinement round %d/%d done in %.1f s.", round_index + 1, config.n_rounds, time.time() - start)
        return estimates

    # Pipeline ------------------------------------------------------------------------------------------------

    def run(self, section_a: ad.AnnData, section_b: ad.AnnData) -> tuple[ad.AnnData, ad.AnnData]:
        """Complete both sections.

        Parameters
        ----------
        section_a, section_b
            Sections with their measured features only, as nonnegative log1p values in ``layers[layer]`` (or
            ``X``) and coordinates in ``obsm[spatial_key]``, each in its own frame. Feature names must be disjoint.
            The inputs are not modified.

        Returns
        -------
        The completed sections. ``X`` holds the features of section a followed by those of section b, with
        measured values kept and the others reconstructed; ``var["measured"]`` marks the measured features.
        ``obsm["X_spabridge"]`` holds the geometry embeddings, ``obsm["spabridge_initial_estimate"]`` and
        ``obsm["spabridge_geometry_estimate"]`` the translator and geometry-based estimates of the unmeasured
        features, and ``uns["spabridge"]`` the parameters.
        """
        start = time.time()
        self.sections_ = sections = self.preprocess(section_a, section_b)
        self.kernels_ = self.prior_kernels(sections)
        logger.info("Section a: %d cells x %d features; section b: %d cells x %d features; prior graph: %s.",
                    *sections.measured["a"].shape, *sections.measured["b"].shape, self.kernels_ is not None)
        self.translation_result_ = self.translate(sections)
        self.estimates_ = self.refine(sections, self.translation_result_)
        logger.info("spaBridge finished in %.1f s.", time.time() - start)
        return self._completed(section_a, "a"), self._completed(section_b, "b")

    def _completed(self, source: ad.AnnData, section: str) -> ad.AnnData:
        sections, result = self.sections_, self.translation_result_
        measured, estimate = sections.measured[section], self.estimates_[section]
        values = np.hstack([measured, estimate] if section == "a" else [estimate, measured]).astype(np.float32)
        rows = source.obs_names.get_indexer(sections.obs_names[section])
        if (rows < 0).any():
            raise ValueError(f"Sections.obs_names of section {section} must be cells of the input section")
        unmeasured = sections.features[_other(section)]
        out = ad.AnnData(values, obs=source.obs.iloc[rows].copy(),
                         var=pd.DataFrame(index=sections.features["a"] + sections.features["b"]))
        out.var["measured"] = out.var_names.isin(sections.features[section])
        out.obsm[self.spatial_key] = np.asarray(source.obsm[self.spatial_key])[rows].copy()
        out.obsm["X_spabridge"] = result.embedding[section]
        for key in ("initial_estimate", "geometry_estimate"):
            out.obsm[f"spabridge_{key}"] = pd.DataFrame(getattr(result, key)[section], index=out.obs_names,
                                                        columns=unmeasured)
        translation = {**asdict(self.translation), "offset_scale": self.translation.resolved_offset_scale}
        out.uns["spabridge"] = {"section": section, "prior_graph": self.kernels_ is not None,
                                "translation": translation, "pairing": asdict(self.pairing),
                                "refinement": asdict(self.refinement)}
        return out

    # Diagnostics ---------------------------------------------------------------------------------------------

    def pairing_consistency(self, n_permutations: int = 10, seed: int = 1000) -> dict[str, dict[str, float]]:
        """Pairing consistency score (PCS) of each section (Methods, "Pairing consistency score").

        Compares the first-round pairing of the last :meth:`run` with pairings recomputed after permuting the
        initial estimates across the cells of each section. Requires a prior graph.

        Parameters
        ----------
        n_permutations
            Number of permutations averaged into the null agreement.
        seed
            Permutation ``i`` draws from ``numpy.random.default_rng(seed + i)``.

        Returns
        -------
        ``{section: {"score": PCS, "observed": r_obs, "null": r_null}}``.
        """
        if self.kernels_ is None:
            raise ValueError("the pairing consistency score needs a prior graph (gene_graph)")
        sections, initial = self.sections_, self.translation_result_.initial_estimate
        scores = {}
        for section in SECTIONS:
            other = _other(section)
            observed = self._pairing_agreement(initial, section)
            null = []
            for i in range(n_permutations):
                rng = np.random.default_rng(seed + i)
                permuted = {section: initial[section][rng.permutation(len(initial[section]))]}
                permuted[other] = initial[other][rng.permutation(len(initial[other]))]
                null.append(self._pairing_agreement(permuted, section))
            null_mean = float(np.mean(null))
            scores[section] = {"score": (observed - null_mean) / (1 - null_mean), "observed": observed,
                               "null": null_mean}
        return scores

    def _pairing_agreement(self, estimates: Mapping[str, np.ndarray], section: str) -> float:
        """Mean feature-wise correlation between the kernel-projected measured profiles of ``section`` (equation
        (27)) and the measured profiles of their partners; cells without transport mass are left out."""
        sections = self.sections_
        x = sections.measured[section]
        root = self.kernels_[section].astype(np.float64)
        projected = ((x - x.mean(0)) / (x.std(0) + 1e-6)) @ (root @ root)[:x.shape[1], x.shape[1]:]
        pairing = self.pair(sections, estimates, section)
        paired = pairing.plan.sum(1) > 0
        partners = transport_mean(pairing, sections.measured[_other(section)], self.device)
        return float(_feature_pearson(projected[paired], partners[paired]).mean())


class PanelCompletion(SpaBridge):
    """Complete complementary gene panels measured on two adjacent sections.

    Each section measures its own gene panel; spaBridge reconstructs the other panel in both sections. A
    gene-gene graph such as STRING functional associations (``gene_graph``) informs cell pairing. All
    parameters are those of :class:`SpaBridge`, with the defaults of the manuscript.
    """


class RNAProteinCompletion(SpaBridge):
    """Complete an RNA section and an adjacent protein section.

    Section a measures RNA and section b proteins. The predicted proteins of the RNA section and the
    predicted genes of the protein section place both sections in a shared feature space.

    Parameters
    ----------
    gene_graph
        Prior graph. With ``protein_genes``, a gene-gene graph (for example STRING) that is lifted to the
        measured genes and proteins by :func:`~spabridge.prior.protein_feature_edges`; without it, a graph
        that already links genes and proteins by their feature names.
    protein_genes
        Coding genes of each measured protein, as ``{protein: [gene, ...]}`` or a table whose first two
        columns are protein and gene.
    translation
        Geometry-guided translation parameters; the default uses batches of 512 cells, as in the manuscript's
        RNA-protein analysis.
    **kwargs
        Other :class:`SpaBridge` parameters.
    """

    def __init__(self, gene_graph: GeneGraph | None = None,
                 protein_genes: Mapping[str, Sequence[str]] | pd.DataFrame | None = None, *,
                 translation: TranslationConfig | None = None, **kwargs) -> None:
        super().__init__(gene_graph, translation=translation or TranslationConfig(batch_size=512), **kwargs)
        if isinstance(protein_genes, pd.DataFrame):
            protein_genes = {p: list(g.iloc[:, 1]) for p, g in protein_genes.groupby(protein_genes.columns[0],
                                                                                     sort=False)}
        if protein_genes is not None and gene_graph is None:
            raise ValueError("protein_genes needs a gene_graph to lift")
        self.protein_genes = protein_genes

    def prior_kernels(self, sections: Sections) -> dict[str, np.ndarray] | None:
        """As :meth:`SpaBridge.prior_kernels`, with the gene graph lifted to genes and proteins by ``protein_genes``."""
        if self.protein_genes is None:
            return super().prior_kernels(sections)
        edges = protein_feature_edges(read_edges(self.gene_graph), self.protein_genes, sections.features["a"])
        unknown = set(self.protein_genes) - set(sections.features["b"])
        if unknown:
            logger.warning("%d proteins of protein_genes are not measured in section b, e.g. %s.", len(unknown),
                           sorted(unknown)[:5])
        return section_kernels(sections.features["a"], sections.features["b"], edges, self.pairing.heat_time)


def complete_sections(section_a: ad.AnnData, section_b: ad.AnnData, gene_graph: GeneGraph | None = None,
                      **kwargs) -> tuple[ad.AnnData, ad.AnnData]:
    """Complete two sections with disjoint measured features in one call.

    Equivalent to ``PanelCompletion(gene_graph, **kwargs).run(section_a, section_b)``.

    Parameters
    ----------
    section_a, section_b
        Sections with their measured features only (see :meth:`SpaBridge.run`).
    gene_graph
        Optional prior graph; ``None`` selects spaBridge-P.
    **kwargs
        Parameters of :class:`SpaBridge`, e.g. ``translation``, ``pairing``, ``refinement``, ``layer``,
        ``spatial_key`` and ``device``.

    Returns
    -------
    The completed sections a and b.

    Examples
    --------
    >>> import spabridge as sb
    >>> completed_a, completed_b = sb.complete_sections(section_a, section_b, gene_graph="string.csv")  # doctest: +SKIP
    >>> predicted = completed_a[:, ~completed_a.var["measured"]]  # doctest: +SKIP
    """
    return PanelCompletion(gene_graph, **kwargs).run(section_a, section_b)
