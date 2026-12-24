---
id: "2026-12-24_pydeepgp-rename-downstream-docs"
title: "Downstream references and docs for the pydeepgp rename (CIP-0004 Steps 4-5)"
status: "In Progress"
priority: "Medium"
created: "2026-12-24"
last_updated: "2026-12-24"
category: "infrastructure"
related_cips: ["0004"]
owner: "Neil Lawrence"
dependencies: ["2026-12-24_pyproject-uv-metadata"]
tags:
- backlog
- packaging
- documentation
---

# Task: Downstream references and docs for the `pydeepgp` rename

## Description

Steps 4 and 5 of CIP-0004. `mlatcl/gpss/requirements-smoke.txt` installs PyDeepGP with `#egg=DGP`, which pip rejects once the distribution is `pydeepgp`. Drop the fragment there (it works with both names), and update PyDeepGP's README and pre-commit note from pip/tox to uv.

## Acceptance Criteria

- [ ] `mlatcl/gpss` change drops `#egg=DGP` from `requirements-smoke.txt` and lands before or with the PyDeepGP change
- [ ] `mlatcl/gpss` smoke notebooks 11 and 12 pass against the branch
- [x] PyDeepGP `README.md` documents `uv sync` / `uv run`, one plain `pip install` line, and the one-off `pip uninstall DGP`
- [x] `.pre-commit-config.yaml` install note no longer assumes pip
- [ ] The `find_spec('PyDeepGP')` always-reinstall quirk in the lecture helper is reported to `mlatcl/gpss` (not fixed here)

## Related

- CIP: 0004

## Progress Updates

### 2026-12-24

Task created.

PyDeepGP README and pre-commit note done on `cip0004-uv-packaging`. The `mlatcl/gpss` items remain (separate repository).
