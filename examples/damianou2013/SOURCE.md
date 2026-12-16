# Provenance: Matlab deepGP demos

Python scripts and notebooks in this directory are ports of the official
AISTATS 2013 Matlab package:

**https://github.com/SheffieldML/deepGP** (`deepGP/matlab/`)

| Paper | Matlab demo | Notebook (primary) | CLI mirror |
| --- | --- | --- | --- |
| §4.1 fig. 2 hierarchy | `demToyUnsupervised.m` + `hgplvmSampleDataTr1.mat` | `notebooks/01_toy_hierarchy.ipynb` | `toy_hierarchy.py` |
| §4.1 fig. 3 regression | `demToyRegressionSimple.m` + `demToyDynamicsCreateData.m` | `notebooks/02_toy_warped_regression.ipynb` | `toy_warped_regression.py` |
| §4.2 figs. 4–5 high-five | `demHighFiveDemonstration.m` + `demHighFiveHgplvm1.mat` | `notebooks/04_highfive_mrd.ipynb` | `highfive_shared.py` |
| §4.3 figs. 6–8 USPS | `demUsps.m` / `demDigitsDemonstration.m` exp. 19 | `notebooks/03_usps_digits.ipynb` | `usps_digits.py` |

Walkthrough narrative: `tutorial.m`.

These are still **not** bit-identical to Matlab (GPy uses L-BFGS-B rather than
``scg``/``scg2``, and kernel implementations differ), but the scripts follow the
demo settings for data construction, ``Q`` / ``H`` / ``K``, per-layer
``initSNR``, ``initVardistIters`` + ``itNo`` staging, ARD kernels, and
evaluation (per-layer 1-NN for USPS; ARD + reference latents for high-five).

| Script | Demo defaults locked in |
| --- | --- |
| `usps_digits.py` | H=5, Q={15,12,10,8,6}, K=80, SNR={70,100,300,2000,3000}, initVardist=500, itNo=[3000,3000]; per-layer 1-NN. Optional `--compare-depths`. |
| `highfive_shared.py` | Q=[12,6], M=N, SNR=[100,1000], initVardist=800, itNo=[500,500,1000,1000] |
| `toy_hierarchy.py` | Q={6,4}, SNR={100,50}, initVardist=100 |
