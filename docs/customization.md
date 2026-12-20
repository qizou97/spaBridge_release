# Customize spaBridge

{class}`spabridge.SpaBridge` implements the method as a sequence of methods. The ready-made tasks, {class}`~spabridge.PanelCompletion` and {class}`~spabridge.RNAProteinCompletion`, are subclasses that change defaults or a single step. A custom model is built the same way: subclass `SpaBridge` (or a task class), override the step to change, and run it with the same {meth}`~spabridge.SpaBridge.run` call.

```python
import spabridge as sb

class MyModel(sb.PanelCompletion):
    def regress(self, inputs, target):
        ...  # custom step; everything else is unchanged

completed_a, completed_b = MyModel(gene_graph="string.csv").run(section_a, section_b)
```

## The pipeline

{meth}`~spabridge.SpaBridge.run` calls the steps in this order:

```text
sections = preprocess(section_a, section_b)          # read and check the input
kernels_ = prior_kernels(sections)                   # prior-graph kernels, or None
result   = translate(sections)                       # 1. geometry-guided translation
              └─ build_niches(coords), build_encoder()
estimates = refine(sections, result)                 # 2.-3. alternate for n_rounds rounds:
              ├─ pair(sections, estimates, "a" / "b")   #    2. cell pairing
              └─ regress(inputs, target)                #    3. regression refinement
```

and assembles the completed AnnData objects from `sections`, `result` and `estimates`. Sections are keyed `"a"` and `"b"` throughout.

| Method | Receives | Returns |
| --- | --- | --- |
| {meth}`~spabridge.SpaBridge.preprocess` | the two input AnnData objects | {class}`~spabridge.Sections`: float32 measured profiles, coordinates, feature names and cell names of each section |
| {meth}`~spabridge.SpaBridge.build_niches` | `(n_cells, 2)` coordinates of one section | `(n_cells, k, 2)` normalized neighbour offsets |
| {meth}`~spabridge.SpaBridge.build_encoder` | nothing (reads `self.translation`) | a `torch.nn.Module` mapping `(batch, k, 2)` offsets to `(batch, embedding_dim)` embeddings |
| {meth}`~spabridge.SpaBridge.translate` | `Sections` | {class}`~spabridge.TranslationResult`: embeddings, geometry-based estimates and initial estimates per section |
| {meth}`~spabridge.SpaBridge.prior_kernels` | `Sections` | `{section: K_t^(1/2)}` over [measured, unmeasured] features, or `None` |
| {meth}`~spabridge.SpaBridge.pair` | `Sections`, current estimates `{section: array}`, the section to pair | {class}`~spabridge.Pairing`: candidate partner indices and transport plan |
| {meth}`~spabridge.SpaBridge.regress` | `{"measured", "local_mean", "geometry"}` input blocks of one section, the regression target | `(n_cells, n_unmeasured)` estimates |
| {meth}`~spabridge.SpaBridge.refine` | `Sections`, `TranslationResult` | final estimates `{section: array}` |

Guidelines for overrides:

- Keep the signature of the method you override, and call `super()` to reuse the default behaviour.
- Put new options in `__init__` of your subclass, after calling `super().__init__(**kwargs)`, rather than in `run`.
- Each override is used wherever the step appears. For example, an overridden `pair` is also used by {meth}`~spabridge.SpaBridge.pairing_consistency`.
- After `run`, the intermediate results are available as `sections_`, `kernels_`, `translation_result_`, `translator_`, `pairings_` and `estimates_`.

The {doc}`customization tutorial <tutorials/03_customization>` runs the examples below on simulated data.

## Input: `preprocess`

The default reads `layers[layer]` (or `X`) and `obsm[spatial_key]` and checks them. Override it to transform the input, for example to log-normalize raw counts:

```python
import numpy as np

class CountsInput(sb.PanelCompletion):
    def preprocess(self, section_a, section_b):
        sections = super().preprocess(section_a, section_b)
        for s, counts in sections.measured.items():
            total = np.maximum(counts.sum(1, keepdims=True), 1)
            sections.measured[s] = np.log1p(1e4 * counts / total).astype(np.float32)
        return sections

model = CountsInput(layer="counts")
```

An override may also keep a subset of cells: shorten `measured`, `coords` and `obs_names` consistently, and the completed sections will contain those cells only.

## Geometry-guided translation: `build_niches`, `build_encoder`, `translate`

`build_niches` defines the local cellular geometry. The default takes the `TranslationConfig.n_neighbors` nearest cells, with offsets in units of the median nearest-neighbour distance. `build_encoder` returns the module that embeds it. It is called after the training seed is set, so custom modules are initialized reproducibly:

```python
from torch import nn

class DistanceEncoder(nn.Module):
    """Embed a cell by an MLP of its sorted neighbour distances (rotation invariant)."""

    def __init__(self, k, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, dim))

    def forward(self, offsets):
        return self.net(offsets.norm(dim=-1).sort(dim=-1).values)

class DistanceModel(sb.PanelCompletion):
    def build_encoder(self):
        return DistanceEncoder(self.translation.n_neighbors, self.translation.embedding_dim)
```

Override `translate` itself to replace the whole step, for example with estimates from another method. It must return a {class}`~spabridge.TranslationResult` whose `geometry_estimate` and `initial_estimate` have one column per unmeasured feature, in the order of the other section's features.

## Cell pairing: `prior_kernels`, `pair`

`prior_kernels` turns `gene_graph` into heat-kernel roots that smooth the profiles before pairing. {class}`~spabridge.RNAProteinCompletion` overrides it to lift a gene–gene graph to genes and proteins. `pair` pairs the cells of one section with the other section given the current estimates. The returned {class}`~spabridge.Pairing` may hold any number of candidates per cell; refinement uses its row-normalized plan as pairing weights:

```python
from spabridge.pairing import cosine_neighbors

class NearestNeighbours(sb.PanelCompletion):
    """Pair each cell with its 10 most similar cells of the other section, with equal weights."""

    def pair(self, sections, estimates, section):
        other = "b" if section == "a" else "a"
        query = np.hstack([sections.measured[section], estimates[section]])
        reference = np.hstack([estimates[other], sections.measured[other]])
        candidates, _ = cosine_neighbors(query, reference, 10)
        return sb.Pairing(candidates, np.ones(candidates.shape, dtype=np.float32))
```

## Regression refinement: `regress`, `refine`

To use another scikit-learn regressor, pass it directly; it is cloned for every fit:

```python
from sklearn.neural_network import MLPRegressor

model = sb.PanelCompletion(regressor=MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=0))
```

Override `regress` to change the inputs or the model. The default standardizes each input block, fits the regressor and clips predictions at zero:

```python
class WithoutNeighbours(sb.PanelCompletion):
    def regress(self, inputs, target):
        return super().regress({"measured": inputs["measured"], "geometry": inputs["geometry"]}, target)
```

## Run steps individually

The steps can be called one by one, for example to refine one translation with several settings:

```python
full = sb.PanelCompletion(gene_graph="string.csv")
sections = full.preprocess(section_a, section_b)
result = full.translate(sections)
estimates_full = full.refine(sections, result)

no_prior = sb.PanelCompletion(gene_graph=None)            # spaBridge-P from the same translation
estimates_no_prior = no_prior.refine(sections, result)
estimates_translation_only = result.initial_estimate      # spaBridge-R
```

## Write a task class

A task class sets defaults and overrides the steps that differ. {class}`~spabridge.RNAProteinCompletion`, for instance, trains on batches of 512 cells and overrides `prior_kernels`:

```python
class RNAProteinCompletion(sb.SpaBridge):
    def __init__(self, gene_graph=None, protein_genes=None, *, translation=None, **kwargs):
        super().__init__(gene_graph, translation=translation or sb.TranslationConfig(batch_size=512), **kwargs)
        self.protein_genes = protein_genes

    def prior_kernels(self, sections):
        ...  # lift the gene graph to genes and proteins
```
