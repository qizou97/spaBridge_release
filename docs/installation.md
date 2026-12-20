# Installation

spaBridge needs Python 3.10 or later. It runs on a CPU, and on an NVIDIA GPU through PyTorch; a GPU is recommended for sections with more than a few thousand cells.

## From source

Create an environment and install the package from the root of the repository:

```bash
conda create -n spabridge python=3.12 -y
conda activate spabridge
python -m pip install .
```

pip installs the default PyTorch wheel. If it does not match your CUDA driver, install PyTorch first by following the [PyTorch instructions](https://pytorch.org/get-started/locally/) and then install spaBridge.

Check the installation and whether PyTorch sees a GPU:

```bash
python -c "import spabridge, torch; print(spabridge.__version__, torch.cuda.is_available())"
```

## Optional dependencies

| Extra | Command | Adds |
| --- | --- | --- |
| `tutorials` | `python -m pip install ".[tutorials]"` | JupyterLab and Matplotlib for the tutorial notebooks |
| `test` | `python -m pip install ".[test]"` | pytest for the test suite |
| `docs` | `python -m pip install ".[docs]"` | Sphinx, MyST-NB and the theme of this documentation |

## Tests and documentation

Run the tests from the repository root:

```bash
python -m pytest
```

Build this documentation; the notebooks are rendered with their stored outputs and are not executed:

```bash
sphinx-build -b html docs docs/_build/html
```

## Devices and precision

By default spaBridge uses the first CUDA device when one is available and the CPU otherwise; pass `device="cpu"` or `device="cuda:1"` to choose. On GPUs that support bfloat16, geometry-guided translation trains with bfloat16 autocast; set `TranslationConfig(precision="32")` to train in float32. With the same seed, CPU runs are reproducible bit for bit.
