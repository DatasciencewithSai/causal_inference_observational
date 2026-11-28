# causal_inference_observational

Causal inference for **uncontrolled experiments**: when you can't randomize, estimate effects from
observational data and quasi-experiments.

Sister repos: [experimentation_ab_testing](https://github.com/DatasciencewithSai/experimentation_ab_testing)
(randomized A/B tests) and [Experimentation_guide](https://github.com/DatasciencewithSai/Experimentation_guide) (docs and reading list).

## Methods

| Module | Method | Key assumption |
|---|---|---|
| `causal.did` | Difference-in-differences (2x2), cluster-robust SEs | Parallel trends |
| `causal.event_study` | Staggered-adoption event study: group-time ATTs vs never-treated units, aggregated by event time, joint pre-trend test | Parallel trends per cohort, no anticipation |
| `causal.synthetic_control` | Synthetic control for one treated unit, placebo-in-space p-value | Treated unit's counterfactual is a convex mix of donors; no spillovers |
| `causal.propensity` | Propensity scores, IPW average treatment effect, covariate balance (SMD) | No unmeasured confounding, overlap |

Why not a two-way fixed effects regression for staggered rollouts? When effects differ by cohort or grow
over time, TWFE uses already-treated units as controls and can be badly biased (Goodman-Bacon 2021);
`tests/test_event_study.py` shows it underestimating the true effect by about half on simulated data
while `event_study` recovers it.

Planned (see [docs/ROADMAP.md](docs/ROADMAP.md)): market matching,
regression discontinuity, Bayesian structural time series (CausalImpact-style), matching estimators.

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from causal import (
    diff_in_diff,
    event_study,
    synthetic_control,
    ipw_ate,
    propensity_scores,
    ipw_weights,
    standardized_mean_differences,
)

# Difference-in-differences on a panel (one row per unit x period)
diff_in_diff(y, treated=is_treated_group, post=is_after_launch, clusters=unit_id)

# Staggered rollout: first_treated = launch period per row (np.inf if never launched)
es = event_study(y, unit_id, period, first_treated, leads=4, lags=6)
es.event_times, es.estimates, es.ci_low, es.ci_high  # event-study plot
es.att, es.pretrend_p_value  # overall effect; small pre-trend p = parallel trends doubtful

# One treated market vs donor markets (rows = markets, columns = weeks)
sc = synthetic_control(outcomes, treated=0, n_pre=30)
sc.att, sc.p_value, sc.weights

# Propensity score weighting
ipw_ate(y, treated, X=covariates)  # ATE with bootstrap CI
ps = propensity_scores(covariates, treated)
standardized_mean_differences(covariates, treated, ipw_weights(ps, treated))  # balance check
```

## Visual explainers

`visuals/did_pre_post/` is a one-minute animated explainer of pre/post analysis with a DiD
regression (`did_pre_post.mp4`). Every number on screen comes from `did_numbers.py`, which
simulates the store panel and runs `diff_in_diff`. Re-render with `node render.js` from that
folder (Playwright + ffmpeg).

## Development

```bash
pytest
ruff check . && ruff format --check .
```

CI runs both on every push and pull request (Python 3.10–3.13).
