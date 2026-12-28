# causal_inference_observational

Causal inference for **uncontrolled experiments**: when you can't randomize, estimate effects from
observational data and quasi-experiments.

Sister repos: [experimentation_ab_testing](https://github.com/DatasciencewithSai/experimentation_ab_testing)
(randomized A/B tests) and [Experimentation_guide](https://github.com/DatasciencewithSai/Experimentation_guide) (docs and reading list).

## Which method should you trust?

When a launch can't be randomized, several methods will each give a confident answer, and they often
disagree. The **dress rehearsal** tests every method where the true effect is known to be zero, rejects
the ones that find something anyway, and blends the ones left. If none is left, it
gives no answer.

```python
from causal import Panel, analyze

v = analyze(Panel(y, launched, launch=70))  # y: markets x days; launched: True per market
print(v)
# effect: +0.9376 (+0.5701 to +1.305), from did_trend 100%, could detect 0.5187; rejected before_after, did, ...
```

- **Demo:** open `demo/index.html`, and keep the `demo` folder together.
- **Tested on real data:** Uber pickups where nothing launched, and job training with a randomized trial as the answer.
- **How it works, how well, and what it can't see:** [docs/REHEARSAL.md](docs/REHEARSAL.md).

## Methods

| Module | Method | Key assumption |
|---|---|---|
| `causal.did` | Difference-in-differences (2x2), cluster-robust SEs | Parallel trends |
| `causal.did` | Market-level difference-in-differences, for launches in few markets | Parallel trends, equally noisy markets |
| `causal.propensity` | Propensity scores, IPW average treatment effect, covariate balance (SMD) | No unmeasured confounding, overlap |
| `causal.counterfactual` | DiD with own trend, synthetic control, synthetic DiD, factor model, structural time series (CausalImpact-style) | In each docstring |
| `causal.doubly_robust` | AIPW average treatment effect | As propensity scores, but only one of two models must be right |
| `causal.adoption` | Methods for opt-in features, including double ML through EconML (`ml` extra) | In each docstring |
| `causal.rehearsal` | Tests all of the above on your data and blends the ones that pass, or refuses | Errors at launch look like errors before it |
| `causal.worlds` | Simulated launches with a known effect and chosen problems | |

Planned (see [docs/ROADMAP.md](docs/ROADMAP.md)): event-study DiD, market matching,
regression discontinuity, matching estimators.

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from causal import (
    diff_in_diff,
    ipw_ate,
    propensity_scores,
    ipw_weights,
    market_diff_in_diff,
    standardized_mean_differences,
)

# Difference-in-differences on a panel (one row per unit x period)
diff_in_diff(y, treated=is_treated_group, post=is_after_launch, clusters=unit_id)

# The same for a launch in only a few markets (one row per market x day)
market_diff_in_diff(y, treated=is_launch_market, post=is_after_launch, markets=market_id)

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
