---
id: "2026-12-24_pyproject-uv-metadata"
title: "Move metadata to pyproject.toml, rename to pydeepgp, add uv.lock (CIP-0004 Steps 1-2)"
status: "In Progress"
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

- [ ] `pyproject.toml` declares `name = "pydeepgp"`, `requires-python = ">=3.11.5,<4"`, and NumPy/SciPy floors matching GPy
- [ ] Authors, classifiers and licence carried over from `setup.py`
- [ ] GPy is taken from git `main` through `[tool.uv.sources]`; the published dependency is `gpy>=1.15`
- [ ] Test dependencies are in `[dependency-groups] dev`, installed by default by uv
- [ ] `setup.py`, `MANIFEST.in` and `tox.ini` removed
- [ ] `uv.lock` committed; `uv sync --locked` succeeds
- [ ] `uv build` produces `pydeepgp-1.0*` wheel and sdist containing every `deepgp.*` subpackage and the `deepgp/testing` data files
- [ ] A wheel installed into a clean environment imports `deepgp`
- [ ] Existing unit tests pass under `uv run`

## Implementation Notes

Keep setuptools as the build backend (CIP-0004, design decision 2). Check the sdist contents before deleting `MANIFEST.in`.

## Related

- CIP: 0004

## Progress Updates

### 2026-12-24

Task created and started on branch `cip0004-uv-packaging`.
