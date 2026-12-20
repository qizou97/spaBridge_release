# Tutorials

Install the tutorial dependencies with `python -m pip install ".[tutorials]"` and open the notebooks in JupyterLab.

| Notebook | Data | What you will do |
| --- | --- | --- |
| {doc}`01_quickstart` | Simulated in memory | Complete two small sections on a CPU, inspect the output and run the ablated variants |
| {doc}`02_breast_cancer` | Two Xenium breast cancer sections and a STRING graph | Split a gene panel between adjacent sections and reconstruct each half with a prior graph |
| {doc}`03_customization` | Simulated in memory | Override the input and regression steps of the pipeline |

The tutorials use small CPU fits that demonstrate the interface; they do not assess reconstruction accuracy.

```{toctree}
:hidden:

01_quickstart
02_breast_cancer
03_customization
```
