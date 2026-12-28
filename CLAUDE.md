# CLAUDE.md

Python package `causal` (src layout): causal inference for observational data and quasi-experiments.
Randomized A/B testing lives in the sister repo `experimentation_ab_testing`, not here.

## Commands
- Setup: `uv venv .venv && uv pip install -p .venv -e ".[dev]"` (or `pip install -e ".[dev]"`)
- Test: `.venv/bin/pytest -q`
- Lint/format: `.venv/bin/ruff check . && .venv/bin/ruff format --check .` (fix with `ruff format .`)
- Rehearsal scores (about 50 minutes): `uv pip install -p .venv -e ".[ml]"`, then `.venv/bin/python sims/rehearsal.py`.
  Writes `sims/rehearsal.json` and `demo/data.js`. Numbers in `docs/REHEARSAL.md` come from the JSON.
- Real-data scores (about 10 minutes): install `.[ml,real]`, then `.venv/bin/python sims/real_data.py`. Writes
  `sims/real_data.json` and `demo/real.js`. These are a test: don't tune on them.

## Conventions
- Methods in `counterfactual.py` and `adoption.py` return a point estimate (users: plus an SE), not a dataclass.
  `rehearsal.py` builds the interval from their errors. To add one, write the function and add it to the dictionary.
- Tune rehearsal rules on seeds from 900,000 up. `sims/rehearsal.py` scores on other seeds; don't tune on those.
- One module per method family in `src/causal/`; export public functions in `__init__.py`.
- Every estimator returns a frozen dataclass with the point estimate, SE, p-value and CI.
- Docstrings state the identifying assumptions (parallel trends, unconfoundedness, overlap, ...).
- Tests simulate data with a known true effect (fixed seed) and check the estimate recovers it,
  and that a naive estimator is biased where the method should fix that.
- Keep dependencies to numpy and scipy unless there's a strong reason; next roadmap item may justify more.

## Workflow
- Run tests and ruff before every commit; CI (`.github/workflows/ci.yml`) must stay green.
- Work on a feature branch; don't push directly to `main` unless the owner asks.
- Pick new work from `docs/ROADMAP.md` and tick items off there.
