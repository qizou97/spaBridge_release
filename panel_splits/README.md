# Panel splits

The gene panels of every benchmark in the manuscript. In each split, one section keeps panel A as input and the other keeps panel B; the withheld genes serve as ground truth.

| Folder | Sections | Splits | Used in |
| --- | --- | --- | --- |
| `dataset1_breast_xenium` | Dataset 1 | 10 random, 10 program | Figs. 2–4 |
| `dataset2_breast_cosmx` | Dataset 2 | 10 random | Fig. 2 |
| `dataset3_breast_xenium` | Dataset 3 | 10 random | Fig. 2 |
| `dataset4_breast_xenium` | Dataset 4 | 10 random | Fig. 2 |
| `dataset5_prostate_xenium` | Dataset 5 | 10 random | Fig. 2 |
| `dataset6_prostate_cosmx` | Dataset 6 | 10 random | Fig. 2 |
| `dataset7_brain_xenium` | Dataset 7 | 10 random | Fig. 2 |
| `brain_merfish_series` | MERFISH mouse brain series, same split for every section pair | 1 random | Fig. 4b,h |
| `lymph_node_openst_series` | Open-ST lymph node series, same splits for every section pair | 10 random; Fig. 4c shows `random_00` | Fig. 4c |
| `breast_platforms_patients` | Spatial Touchstone breast cancer target with adjacent, cross-platform and other-patient sources | 10 random | Fig. 4e–h |
| `breast_patients` | Xenium breast cancer sections of two patients | 10 random | Supplementary Fig. 9 |
| `colon_platforms` | Xenium and CosMx colorectal cancer sections | 10 random | Supplementary Fig. 9 |

Each CSV file lists the genes measured in both sections with their `panel` (`A` or `B`) and the `seed` of the split. Section 1, or the target section in Fig. 4, measures panel A; section 2, or the source section, measures panel B. Random splits (`random_*.csv`) divide the genes into two halves. Program splits (`program_*.csv`) also give the cell-type-associated `program` of each gene and assign whole programs to one panel.

```python
import pandas as pd
import spabridge as sb

split = pd.read_csv("panel_splits/dataset1_breast_xenium/random_00.csv")
panel_a = split.loc[split["panel"] == "A", "gene"]
panel_b = split.loc[split["panel"] == "B", "gene"]

model = sb.PanelCompletion("string_edges.csv", spatial_key="spatial_aligned")
completed_1, completed_2 = model.run(section_1[:, panel_a].copy(), section_2[:, panel_b].copy())
```

The [breast cancer tutorial](../docs/tutorials/02_breast_cancer.ipynb) walks through the same steps with `dataset1_breast_xenium/random_00.csv`.

The defaults of `sb.PanelCompletion` are the settings of the manuscript, with two exceptions: Datasets 2, 3, 5 and 6 and `breast_platforms_patients` use `translation=sb.TranslationConfig(random_rotation=True)`, and Dataset 4 uses `translation=sb.TranslationConfig(n_neighbors=2048, point_dim=128, decoder_hidden_dim=512)`.
