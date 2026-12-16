# Colab notebooks (Matlab-aligned)

These notebooks are the primary form of the Damianou & Lawrence (AISTATS 2013)
ports. Each one walks through data → fit → plots using the same settings as the
Matlab demos. Shared helpers: `../_common.py`, `../_matlab_data.py`.

See [../SOURCE.md](../SOURCE.md) and [../README.md](../README.md).
Matlab: [SheffieldML/deepGP](https://github.com/SheffieldML/deepGP).

| Notebook | Matlab demo | Locked settings |
| --- | --- | --- |
| [01_toy_hierarchy.ipynb](01_toy_hierarchy.ipynb) | `demToyUnsupervised.m` | Q={6,4}, SNR={100,50} |
| [02_toy_warped_regression.ipynb](02_toy_warped_regression.ipynb) | `demToyRegressionSimple.m` | N=150,D=15,Ntr=25 (`PAPER` → 120/10) |
| [03_usps_digits.ipynb](03_usps_digits.ipynb) | `demDigitsDemonstration.m` exp. 19 | H=5, Q={15..6}, K=80, per-layer SNR & 1-NN |
| [04_highfive_mrd.ipynb](04_highfive_mrd.ipynb) | high-five exp. 9 | Q=[12,6], SNR=[100,1000], M=N |

Each notebook starts with `QUICK = True` for a short smoke run. Set
`QUICK = False` for the full Matlab schedule (slow, especially USPS).
