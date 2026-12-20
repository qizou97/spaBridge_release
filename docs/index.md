# spaBridge

spaBridge reconstructs unmeasured molecular features across two adjacent spatial omics sections that measure different features, such as complementary gene panels or RNA and protein. Each cell keeps its measured values and gains reconstructed values for the features measured only in the other section.

```{image} _static/overview.png
:alt: Overview of the spaBridge workflow and its applications
:width: 640px
:align: center
```

The method has three steps (panels b–d):

1. **Geometry-guided translation.** A shared encoder embeds the local cellular geometry of each cell, the positions of its nearest cells. Section-specific decoders map the embeddings to each section's measured features, and cross-section translators trained on the decoded estimates give initial estimates of the unmeasured features.
2. **Cell pairing.** Unbalanced entropic optimal transport pairs each cell with candidate partners of the other section in the common molecular space. A gene–gene prior graph, such as STRING, can inform the comparison.
3. **Regression refinement.** A ridge regression predicts the pairing-weighted measured profiles of each cell's partners from its own features, its spatial neighbours and its geometry-based estimate. Pairing and regression alternate over three rounds.

| Goal | Start here |
| --- | --- |
| Install the package | {doc}`installation` |
| Run spaBridge on a CPU in a few seconds | {doc}`tutorials/01_quickstart` |
| Complete gene panels with a STRING graph | {doc}`tutorials/02_breast_cancer` |
| Replace a step of the pipeline | {doc}`customization` |
| Look up a class or function | {doc}`api` |

```{toctree}
:hidden:
:caption: Getting started

installation
tutorials/index
```

```{toctree}
:hidden:
:caption: Advanced usage

customization
api
```
