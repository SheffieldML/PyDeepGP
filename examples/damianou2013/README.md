# Damianou & Lawrence (AISTATS 2013) — PyDeepGP ports

Ports of the official Matlab demos in
[SheffieldML/deepGP](https://github.com/SheffieldML/deepGP)
(`deepGP/matlab/`). See [SOURCE.md](SOURCE.md) for the file-level mapping.

These are **not** bit-identical to Matlab (optimiser / kernel stack differ), but
they use the same reference data files, model widths, and evaluation metrics
as the demos — not invented protocols.

Paper: [Damianou & Lawrence, AISTATS 2013](https://proceedings.mlr.press/v31/damianou13a.html).

## Notebooks (primary)

Self-contained Colab walkthroughs (helpers inlined; no `_common` imports).
Install with `%pip` from GitHub `main` for GPy and PyDeepGP — same style as
GPc `mlp_olympic.ipynb`, no repo clone. Details: [notebooks/README.md](notebooks/README.md).

| Paper | Notebook | Matlab demo |
| --- | --- | --- |
| §4.1 fig. 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SheffieldML/PyDeepGP/blob/main/examples/damianou2013/notebooks/01_toy_hierarchy.ipynb) [01](notebooks/01_toy_hierarchy.ipynb) | `demToyUnsupervised.m` |
| §4.1 fig. 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SheffieldML/PyDeepGP/blob/main/examples/damianou2013/notebooks/02_toy_warped_regression.ipynb) [02](notebooks/02_toy_warped_regression.ipynb) | `demToyRegressionSimple.m` |
| §4.3 figs. 6–8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SheffieldML/PyDeepGP/blob/main/examples/damianou2013/notebooks/03_usps_digits.ipynb) [03](notebooks/03_usps_digits.ipynb) | `demUsps.m` / `demDigitsDemonstration.m` exp. 19 |
| §4.2 figs. 4–5 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SheffieldML/PyDeepGP/blob/main/examples/damianou2013/notebooks/04_highfive_mrd.ipynb) [04](notebooks/04_highfive_mrd.ipynb) | `demHighFiveDemonstration.m` / exp. 9 |

## CLI scripts (mirrors)

Same settings as the notebooks, for batch / headless runs:

```bash
cd examples/damianou2013
python toy_hierarchy.py --quick --no-plot
python toy_warped_regression.py --quick --no-plot
python highfive_shared.py --quick --no-plot
python usps_digits.py --quick --no-plot          # H=5 smoke
python usps_digits.py --no-plot                 # full exp. 19
```

## Setup

```bash
python -m pip install -e .  # from repo root
# Isomap comparison in toy_hierarchy: pip install scikit-learn
```

## Citation

```
@inproceedings{damianou2013deep,
  title={Deep {G}aussian {P}rocesses},
  author={Damianou, Andreas and Lawrence, Neil},
  booktitle={AISTATS},
  year={2013}
}
```
