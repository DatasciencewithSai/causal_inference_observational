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

- **[Live demo](https://datasciencewithsai.github.io/causal_inference_observational/demo/)**, or open `demo/index.html` from a copy of this repo.
- **Tested on real data:** Uber pickups where nothing launched, and job training with a randomized trial as the answer.
- **How it works, how well, and what it can't see:** [docs/REHEARSAL.md](docs/REHEARSAL.md).

## Methods

| Module | Method | Key assumption |
|---|---|---|
| `causal.did` | Difference-in-differences (2x2), cluster-robust SEs | Parallel trends |
| `causal.did` | Market-level difference-in-differences, for launches in few markets | Parallel trends, equally noisy markets |
| `causal.propensity` | Propensity scores, IPW average treatment effect, covariate balance (SMD) | No unmeasured confounding, overlap |
| `causal.impact` | CausalImpact (Brodersen et al. 2015): synthetic control from unaffected series + random-walk level, exact Bayesian intervals | Controls unaffected; pre-period relationship holds |
| `causal.counterfactual` | DiD with own trend, synthetic control, synthetic DiD, factor model, structural time series (CausalImpact-style) | In each docstring |
| `causal.doubly_robust` | AIPW average treatment effect | As propensity scores, but only one of two models must be right |
| `causal.adoption` | Methods for opt-in features, including double ML through EconML (`ml` extra) | In each docstring |
| `causal.rehearsal` | Tests the `counterfactual` or `adoption` methods on your data and blends the ones that pass, or refuses | Errors at launch look like errors before it |
| `causal.worlds` | Simulated launches with a known effect and chosen problems | |

`causal_impact` follows Brodersen et al. (2015) and Google's CausalImpact defaults (local level +
static regression on standardized data, one-step-ahead pre-period fit, one-sided posterior
tail-area p-value) with two deliberate differences: no spike-and-slab selection of controls, and a
uniform prior on the level's drift by default. Google's informative default level prior
(`prior_level_sd=0.01`) is available, but when the series has its own drift it is overconfident:
in `docs/calibration/causal_impact_coverage.py` its 95% intervals covered 61% (100 days) and 82%
(45 days) of null effects, against 97% and 99% for the uniform prior. It is fine (98%) when the
controls explain everything.

The rehearsal uses `counterfactual.structural`, a fast point estimate from the same model with one control (the
average of the other markets), because it needs hundreds of fits per answer. For one series, use `causal_impact`:
it gives the full path, the cumulative effect and an exact interval.

Planned (see [docs/ROADMAP.md](docs/ROADMAP.md)): event-study DiD, market matching,
regression discontinuity, matching estimators.

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from causal import (
    causal_impact,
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

# CausalImpact-style: one treated series, control series the intervention didn't touch
r = causal_impact(y_market, X=control_markets, n_pre=30)  # first 30 steps are pre-period
r.effect, r.ci_low, r.ci_high, r.cumulative, r.relative_effect, r.p_value
# Google's default level prior instead of the uniform default:
r_google = causal_impact(y_market, X=control_markets, n_pre=30, prior_level_sd=0.01)
```

## Visual explainers

`visuals/did_pre_post/` is a one-minute animated explainer of pre/post analysis with a DiD
regression (`did_pre_post.mp4`). Every number on screen comes from `did_numbers.py`, which
simulates the store panel and runs `diff_in_diff`. Re-render with `node render.js` from that
folder (Playwright + ffmpeg).

`visuals/causal_impact/` has two one-minute animated explainers of CausalImpact (45 days, launch
on day 31), from one page: a TV ad in one city (`causal_impact.mp4`) and a product feature shipped
to all iOS users with no A/B test (`causal_impact_feature.mp4`). `impact_numbers.py` simulates each story, runs
`causal_impact`, checks the on-screen arithmetic and writes `<story>.data.js`, which the page
loads (`causal_impact.html?story=feature`). Re-render from that folder with
`PAGE='causal_impact.html?story=feature' node render.js causal_impact_feature.mp4` (Playwright + ffmpeg).

## Development

```bash
pytest
ruff check . && ruff format --check .
```

CI runs both on every push and pull request (Python 3.10–3.13).
