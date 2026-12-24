---
id: "2026-12-24_pyproject-uv-metadata"
title: "Move metadata to pyproject.toml, rename to pydeepgp, add uv.lock (CIP-0004 Steps 1-2)"
status: "Completed"
priority: "High"
created: "2026-12-24"
last_updated: "2026-12-24"
category: "infrastructure"
related_cips: ["0004"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- packaging
- uv
---

# Task: Move metadata to `pyproject.toml`, rename to `pydeepgp`, add `uv.lock`

## Description

Steps 1 and 2 of CIP-0004. Write the `[project]`, `[dependency-groups]`, `[tool.uv]`, `[tool.uv.sources]` and `[tool.setuptools]` tables in `pyproject.toml` with distribution name `pydeepgp` (import name stays `deepgp`), delete `setup.py`, `MANIFEST.in`, `tox.ini` and the stale `DGP.egg-info/`, commit `uv.lock`, and verify the built artefacts.

## Acceptance Criteria

- [x] `pyproject.toml` declares `name = "pydeepgp"`, `requires-python = ">=3.11.5,<4"`, and NumPy/SciPy floors matching GPy
- [x] Authors, classifiers and licence carried over from `setup.py`
- [x] GPy is taken from git `main` through `[tool.uv.sources]`; the published dependency is `gpy>=1.15`
- [x] Test dependencies are in `[dependency-groups] dev`, installed by default by uv
- [x] `setup.py`, `MANIFEST.in` and `tox.ini` removed
- [x] `uv.lock` committed; `uv sync --locked` succeeds
- [x] `uv build` produces `pydeepgp-1.0*` wheel and sdist containing every `deepgp.*` subpackage and the `deepgp/testing` data files
- [x] A wheel installed into a clean environment imports `deepgp`
- [x] Existing unit tests pass under `uv run`

## Implementation Notes

Keep setuptools as the build backend (CIP-0004, design decision 2). Check the sdist contents before deleting `MANIFEST.in`.

## Related

- CIP: 0004

## Progress Updates

### 2026-12-24

Task created and started on branch `cip0004-uv-packaging`.

Implementation complete on `cip0004-uv-packaging`: 151 tests pass at 87% coverage under `uv sync --locked` (GPy `09538df`). Wheel and sdist verified; clean pip and uv installs import `deepgp`. Found that the old `setup.py` omitted `deepgp.functional`; `packages.find` fixes it. Awaiting PR review before status moves to Completed.

### 2026-12-24 (later)

PR #50 reviewed and merged. Completed.
