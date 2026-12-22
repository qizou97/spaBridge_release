# spaBridge

spaBridge reconstructs unmeasured molecular features across two adjacent spatial omics sections that measure different features, such as complementary gene panels or RNA and protein. A shared encoder of local cellular geometry links the two sections and gives initial estimates of each section's missing features. Unbalanced optimal transport then pairs cells across sections, optionally guided by a gene–gene prior graph, and a ridge regression refines the estimates over several rounds. Every cell keeps its measured values and gains reconstructed values for the features measured only in the other section.

<p align="center">
  <img src="docs/_static/overview.png" width="680" alt="Overview of the spaBridge workflow and its applications">
</p>

## Installation

spaBridge needs Python 3.10 or later and runs on a CPU or an NVIDIA GPU; a GPU is recommended for sections with more than a few thousand cells. From the root of this repository:

```bash
conda create -n spabridge python=3.12 -y
conda activate spabridge
python -m pip install .
```

Install PyTorch for your CUDA version first if the default wheel does not match it (see the [PyTorch instructions](https://pytorch.org/get-started/locally/)). The extras `.[tutorials]`, `.[test]` and `.[docs]` add the packages for the notebooks, the test suite and the documentation. See the [installation guide](docs/installation.md) for details.

## Quick start

### Input data

Provide one AnnData object per section, each holding only the features measured on that section.

| Field | Requirement |
| --- | --- |
| `adata.layers["log1p"]` | Cells × measured features, finite nonnegative log1p-normalized values. Use `layer=None` to read `adata.X`; sparse matrices are accepted. |
| `adata.var_names` | Unique feature names. The two sections must share no feature names. |
| `adata.obs_names` | Unique cell names within each section. |
| `adata.obsm["spatial"]` | `(n_cells, 2)` coordinates in the section's own frame; the sections need not be registered. Use `spatial_key` for another key. |

The default geometry uses the 1,024 nearest cells of each cell, so each section needs more than 1,024 cells; set `TranslationConfig(n_neighbors=...)` for smaller sections.

### Run

```python
import anndata as ad
import spabridge as sb

section_a = ad.read_h5ad("section_a.h5ad")  # measures panel A
section_b = ad.read_h5ad("section_b.h5ad")  # measures panel B

model = sb.PanelCompletion(gene_graph="string_edges.csv")  # optional prior graph
completed_a, completed_b = model.run(section_a, section_b)

predicted_b = completed_a[:, ~completed_a.var["measured"]]  # panel B reconstructed in section a
completed_a.write_h5ad("section_a_completed.h5ad")
```

The gene graph is a CSV file whose first three columns are two feature names and a positive weight, for example STRING functional associations; leave it out to pair cells without prior knowledge. `sb.complete_sections(section_a, section_b, gene_graph=...)` does the same in one call, and `spabridge section_a.h5ad section_b.h5ad --output completed/` runs it from the command line.

### Output

Each completed section keeps its cells, annotations and coordinates.

| Field | Content |
| --- | --- |
| `X` | Features of section a followed by those of section b: measured values are kept, the others are reconstructed. |
| `var["measured"]` | `True` for the features measured on this section. |
| `obsm["X_spabridge"]` | Geometry embeddings of the cells. |
| `obsm["spabridge_initial_estimate"]`, `obsm["spabridge_geometry_estimate"]` | Translator and geometry-based estimates of the unmeasured features from geometry-guided translation. |
| `uns["spabridge"]` | Parameters of the run. |

## Tutorials

The tutorials and the full documentation are at <https://spabridge.readthedocs.io/en/latest>.

- [Quick start on simulated sections (CPU)](docs/tutorials/01_quickstart.ipynb)
- [Complementary gene panels in breast cancer sections](docs/tutorials/02_breast_cancer.ipynb)
- [Customizing a pipeline step](docs/tutorials/03_customization.ipynb)

## Ready-made tasks

| Task | Class | Input |
| --- | --- | --- |
| Complementary gene panels | `sb.PanelCompletion` | Two sections measuring disjoint gene panels; optional gene–gene graph |
| RNA–protein completion | `sb.RNAProteinCompletion` | An RNA section and a protein section; optional gene–gene graph and the coding genes of each protein |

Both accept the same options. The ablated variants of the manuscript are one argument away:

| Variant | Setting |
| --- | --- |
| spaBridge | `gene_graph=...` (default refinement) |
| spaBridge−P (no prior graph) | `gene_graph=None` |
| spaBridge−R (geometry-guided translation only) | `refinement=sb.RefinementConfig(n_rounds=0)` |

## Customization

`sb.SpaBridge` exposes each step of the method as a method that a subclass can override: `preprocess`, `build_niches`, `build_encoder` and `translate` (geometry-guided translation), `prior_kernels` and `pair` (cell pairing), and `regress` and `refine` (regression refinement). A scikit-learn regressor can also be passed directly with `regressor=...`.

```python
class CountsInput(sb.PanelCompletion):
    """Read raw counts and log-normalize them before running spaBridge."""

    def preprocess(self, section_a, section_b):
        sections = super().preprocess(section_a, section_b)
        for s, counts in sections.measured.items():
            total = np.maximum(counts.sum(1, keepdims=True), 1)
            sections.measured[s] = np.log1p(1e4 * counts / total).astype(np.float32)
        return sections

model = CountsInput(layer="counts")
```

The [customization guide](docs/customization.md) documents what each step receives and returns.

## Panel splits

[`panel_splits/`](panel_splits/README.md) holds the gene panels of every benchmark in the manuscript, with the settings of each dataset, so that the same reconstructions can be run with the package.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest
```

`tests/test_equivalence.py` compares the package with the implementation used for the manuscript when that implementation is available (set `SPABRIDGE_REFERENCE`); otherwise it is skipped.

## Citation

spaBridge is described in a manuscript in preparation. Citation details will be added on publication.

## License

spaBridge is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
