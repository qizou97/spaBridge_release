# API reference

```{eval-rst}
.. currentmodule:: spabridge
```

## Pipelines

```{eval-rst}
.. autoclass:: SpaBridge
   :members: run, preprocess, build_niches, build_encoder, translate, prior_kernels, pair, regress, refine,
             pairing_consistency

.. autoclass:: PanelCompletion

.. autoclass:: RNAProteinCompletion

.. autofunction:: complete_sections
```

## Configuration

```{eval-rst}
.. autoclass:: TranslationConfig

.. autoclass:: PairingConfig

.. autoclass:: RefinementConfig
```

## Intermediate results

```{eval-rst}
.. autoclass:: Sections

.. autoclass:: TranslationResult

.. autoclass:: Pairing
   :members: weights
```

## Building blocks

The functions and modules used by the default steps, for reuse in custom steps.

### Geometry

```{eval-rst}
.. autofunction:: spabridge.geometry.build_niches

.. autofunction:: spabridge.geometry.spatial_neighbors

.. autofunction:: spabridge.geometry.neighbor_mean

.. autoclass:: spabridge.encoder.GeometryEncoder

.. autoclass:: spabridge.translation.GeometryTranslator
   :members: loss, embed, geometry_estimate, initial_estimate

.. autofunction:: spabridge.translation.fit_geometry_translator
```

### Pairing

```{eval-rst}
.. autofunction:: spabridge.pairing.pair_cells

.. autofunction:: spabridge.pairing.cosine_neighbors

.. autofunction:: spabridge.pairing.csls_neighbors

.. autofunction:: spabridge.pairing.pair_cost

.. autofunction:: spabridge.pairing.unbalanced_sinkhorn

.. autofunction:: spabridge.pairing.transport_mean
```

### Prior graph

```{eval-rst}
.. autofunction:: spabridge.prior.read_edges

.. autofunction:: spabridge.prior.heat_kernel_root

.. autofunction:: spabridge.prior.section_kernels

.. autofunction:: spabridge.prior.smooth_profiles

.. autofunction:: spabridge.prior.protein_feature_edges
```

### Refinement

```{eval-rst}
.. autofunction:: spabridge.refinement.fit_predict
```

## Command line

```text
spabridge SECTION_A.h5ad SECTION_B.h5ad --output DIR [--gene-graph CSV] [--layer LAYER]
          [--spatial-key KEY] [--config JSON] [--device DEVICE]
```

`--config` takes a JSON file with optional `translation`, `pairing` and `refinement` objects whose entries override the fields of the configuration classes, for example `{"translation": {"n_neighbors": 256}, "refinement": {"n_rounds": 0}}`. The command writes `section_a.h5ad` and `section_b.h5ad` to `DIR`.
