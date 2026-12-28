import warnings

import numpy as np
import pytest

from causal import causal_impact
from causal.impact import _forecast, _kalman, _log_prior


def _series(effect, n=100, n_pre=70, seed=1):
    """Treated series driven by two trending controls plus a slowly drifting level."""
    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.normal(0.3, 1, (n, 2)), axis=0) + 50  # controls trend upward
    y = 10 + 0.8 * X[:, 0] + 0.3 * X[:, 1] + np.cumsum(rng.normal(0, 0.3, n))
    y = y + rng.normal(0, 1, n)
    y[n_pre:] += effect
    return y, X, n_pre


def test_filter_and_forecast_match_statsmodels():
    # Reference: statsmodels' local level + regression with the weights in the state.
    sm = pytest.importorskip("statsmodels.tsa.statespace.structural")
    y, X, n_pre = _series(effect=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.UnobservedComponents(
            y[:n_pre], level="llevel", exog=X[:n_pre], mle_regression=False
        )
        ref = model.fit(disp=False)
    s2o, s2l = np.array([ref.params[0]]), np.array([ref.params[1]])
    Z = np.column_stack([np.ones(len(y)), X])
    ll, _, _, a, P = _kalman(y[:n_pre], Z[:n_pre], s2o, s2l)
    assert np.isclose(ll[0], ref.llf, atol=1e-4)
    mean, var, cvar = _forecast(a, P, Z[n_pre:], s2o, s2l)
    f = ref.get_forecast(len(y) - n_pre, exog=X[n_pre:])
    assert np.allclose(mean[0], f.predicted_mean, atol=1e-3)
    assert np.allclose(var[0], f.var_pred_mean, rtol=1e-4)
    # Variance of running sums: compare with the full forecast covariance from simulation
    # of the same Gaussian (closed form vs explicit matrix).
    h = len(y) - n_pre
    L = np.tril(np.ones((h, h)))
    Zp = Z[n_pre:]
    cov = Zp @ P[0] @ Zp.T + s2l[0] * L @ L.T + s2o[0] * np.eye(h)
    assert np.allclose(cvar[0], np.cumsum(np.cumsum(cov, axis=0), axis=1).diagonal())


def test_intervals_are_calibrated():
    # 95% intervals for a null effect should cover 0 about 95% of the time.
    covered = [
        r.ci_low < 0 < r.ci_high for r in (causal_impact(*_series(0.0, seed=s)) for s in range(60))
    ]
    assert np.mean(covered) >= 0.88


def test_recovers_effect_where_naive_pre_post_is_biased():
    y, X, n_pre = _series(effect=5.0)
    r = causal_impact(y, X, n_pre)
    assert r.ci_low < 5.0 < r.ci_high
    assert r.p_value < 0.01
    # Controls trend upward, so a plain before/after comparison credits the trend too.
    naive = y[n_pre:].mean() - y[:n_pre].mean()
    assert naive > 10.0


def test_null_effect_not_significant():
    y, X, n_pre = _series(effect=0.0, seed=4)
    r = causal_impact(y, X, n_pre)
    assert r.ci_low < 0 < r.ci_high
    assert r.cumulative_ci_low < 0 < r.cumulative_ci_high


def test_internal_consistency():
    y, X, n_pre = _series(effect=3.0)
    r = causal_impact(y, X, n_pre)
    h = len(y) - n_pre
    assert np.isclose(r.cumulative, r.effect * h)
    assert np.isclose(r.cumulative_path[-1], r.cumulative)
    assert np.isclose(r.pointwise[n_pre:].sum(), r.cumulative)
    assert np.isclose(r.cumulative_ci_high - r.cumulative, (r.ci_high - r.effect) * h)
    assert np.isnan(r.predicted[:3]).all()  # diffuse start: intercept + 2 weights
    assert np.isfinite(r.predicted[3:]).all()
    widths = r.cumulative_path_high - r.cumulative_path_low
    assert (np.diff(widths) > 0).all()  # uncertainty accumulates


def test_level_only_without_controls():
    rng = np.random.default_rng(7)
    y = 100 + np.cumsum(rng.normal(0, 0.2, 80)) + rng.normal(0, 1, 80)
    y[60:] += 4
    r = causal_impact(y, n_pre=60)
    assert r.ci_low < 4.0 < r.ci_high
    assert r.beta.shape == (0,)


def test_paper_default_prior_is_tighter_and_one_sided_p():
    y, X, n_pre = _series(effect=5.0)
    uniform = causal_impact(y, X, n_pre)
    paper = causal_impact(y, X, n_pre, prior_level_sd=0.01)  # CausalImpact's default
    # The informative prior shrinks the level drift, so intervals narrow.
    assert paper.sigma_level < uniform.sigma_level
    assert paper.ci_high - paper.ci_low < uniform.ci_high - uniform.ci_low
    # One-sided tail-area probability: a null result sits near 0.5, never above it.
    null = causal_impact(*_series(effect=0.0, seed=4))
    assert 0 < null.p_value <= 0.5


def test_short_window_45_days():
    y, X, n_pre = _series(effect=6.0, n=45, n_pre=30, seed=2)
    r = causal_impact(y, X, n_pre)
    assert r.ci_low < 6.0 < r.ci_high
    assert len(r.cumulative_path) == 15


def test_level_prior_matches_scipy_inverse_gamma():
    # Density per unit of log sd = invgamma.pdf(sd^2) * d(sd^2)/d(log sd) = pdf * 2 sd^2.
    from scipy import stats

    log_sd = np.linspace(np.log(0.003), np.log(0.05), 9)
    s2 = np.exp(2 * log_sd)
    ref = np.log(stats.invgamma.pdf(s2, a=16, scale=32 * 0.01**2 / 2) * 2 * s2)
    ours = _log_prior(np.zeros_like(log_sd), log_sd, 0.01)
    assert np.allclose(ours - ours[0], ref - ref[0])
    # uniform prior on sd -> density proportional to sd per unit of log sd
    assert np.allclose(_log_prior(log_sd, log_sd, None), 2 * log_sd)


def test_recovers_control_weights_and_relative_effect():
    # No level drift here, so the weights are identified (with drift, the random-walk
    # level and trending controls are partly collinear).
    rng = np.random.default_rng(11)
    X = np.cumsum(rng.normal(0.3, 1, (100, 2)), axis=0) + 50
    y = 10 + 0.8 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 1, 100)
    y[70:] += 5.0
    r = causal_impact(y, X, 70)
    assert np.allclose(r.beta, [0.8, 0.3], atol=0.1)
    assert r.ci_low < 5.0 < r.ci_high
    n_pre = 70
    cf = r.predicted[n_pre:].mean()
    assert np.isclose(r.relative_effect, r.effect / cf)
    assert np.isclose(r.relative_ci_low, r.ci_low / cf)
    assert np.isclose(r.relative_ci_high, r.ci_high / cf)


def test_p_value_agrees_with_interval():
    # p and the CI come from the same posterior: the 95% CI excludes 0 iff p < 0.025.
    for seed, effect in [(1, 5.0), (4, 0.0), (5, 1.0), (6, 2.0), (7, 0.5)]:
        r = causal_impact(*_series(effect=effect, seed=seed))
        assert (r.ci_low > 0 or r.ci_high < 0) == (r.p_value < 0.025)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_pre": None},
        {"n_pre": 2},
        {"n_pre": 100},
        {"alpha": 1.5, "n_pre": 70},
        {"prior_level_sd": 0.0, "n_pre": 70},
        {"prior_level_sd": -0.1, "n_pre": 70},
        {"alpha": 0.0, "n_pre": 70},
        {"n_pre": 6},  # 2 controls: needs at least 7 pre steps
        {"n_pre": 70.5},
    ],
)
def test_rejects_bad_arguments(kwargs):
    y, X, _ = _series(effect=0.0)
    with pytest.raises(ValueError):
        causal_impact(y, X, **kwargs)


def test_rejects_bad_data():
    y, X, n_pre = _series(effect=0.0)
    with pytest.raises(ValueError):
        causal_impact(y, X[:-1], n_pre)
    bad = y.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError):
        causal_impact(bad, X, n_pre)
    X2 = X.copy()
    X2[:n_pre, 0] = 1.0
    with pytest.raises(ValueError):
        causal_impact(y, X2, n_pre)
    with pytest.raises(ValueError):
        causal_impact(np.column_stack([y, y]), X, n_pre)  # 2-D y
    with pytest.raises(ValueError):
        causal_impact(np.full(len(y), 3.0), X, n_pre)  # constant y
    assert causal_impact(y, X, 70.0).effect == causal_impact(y, X, 70).effect
