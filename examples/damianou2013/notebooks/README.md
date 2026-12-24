# Colab notebooks (Matlab-aligned)

Self-contained walkthroughs for Damianou & Lawrence (AISTATS 2013). Each notebook
inlines its helpers and data loaders — no imports from `../_common.py`.

**Install (same style as GPc `mlp_olympic.ipynb`):**

```python
%pip install --quiet --upgrade "GPy @ git+https://github.com/SheffieldML/GPy.git@main"
%pip install --quiet --upgrade "git+https://github.com/SheffieldML/PyDeepGP.git@main"
```

No `git clone` of the repos. Mat files are fetched with `urllib` from raw GitHub.

| Notebook | Matlab demo |
| --- | --- |
| [01_toy_hierarchy.ipynb](01_toy_hierarchy.ipynb) | `demToyUnsupervised.m` |
| [02_toy_warped_regression.ipynb](02_toy_warped_regression.ipynb) | `demToyRegressionSimple.m` |
| [03_usps_digits.ipynb](03_usps_digits.ipynb) | `demDigitsDemonstration.m` exp. 19 |
| [04_highfive_mrd.ipynb](04_highfive_mrd.ipynb) | high-five exp. 9 |

Start with `QUICK = True`; set `False` for the full Matlab schedule.

CLI mirrors of the same settings: `../toy_hierarchy.py`, etc. (see [../README.md](../README.md)).
