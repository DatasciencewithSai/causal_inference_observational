import numpy as np
import pytest

from causal import event_study


def tau(e):
    """True dynamic effect: starts at 1 and grows by 0.5 per period after adoption."""
    return np.where(e >= 0, 1.0 + 0.5 * e, 0.0)


def staggered_panel(seed=0, n_per_group=100, T=14, cohorts=(3, 9), trend_cohort=None, noise=1.0):
    rng = np.random.default_rng(seed)
    groups = list(cohorts) + [np.inf]
    first = np.repeat(groups, n_per_group)
    n = len(first)
    times = np.arange(1, T + 1)
    unit_fe = rng.normal(0, 3, n)
    time_fe = 0.3 * times + np.sin(times)  # non-linear common shock
    e = times[None, :] - first[:, None]
    Y = unit_fe[:, None] + time_fe[None, :] + tau(e) + rng.normal(0, noise, (n, T))
    if trend_cohort is not None:  # parallel trends violated for one cohort
        Y += np.where(first[:, None] == trend_cohort, 0.4 * times[None, :], 0.0)
    unit = np.repeat(np.arange(n), T)
    time = np.tile(times, n)
    return Y.ravel(), unit, time, np.repeat(first, T), first, times


def twfe_static(y, unit, time, first):
    """Naive two-way fixed effects: y ~ unit FE + time FE + treated_now (balanced panel)."""
    d = (time >= first).astype(float)
    n_u, n_t = len(np.unique(unit)), len(np.unique(time))
    Y, D = y.reshape(n_u, n_t), d.reshape(n_u, n_t)

    def demean(M):
        return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()

    Dt = demean(D)
    return float((Dt * demean(Y)).sum() / (Dt**2).sum())


def true_overall_att(first_units, times):
    e = times[None, :] - first_units[np.isfinite(first_units)][:, None]
    return float(tau(e)[e >= 0].mean())


def test_noise_free_recovers_dynamic_effects_exactly():
    y, unit, time, first, _, _ = staggered_panel(noise=0.0)
    r = event_study(y, unit, time, first, n_boot=99)
    expected = tau(r.event_times)
    assert np.allclose(r.estimates, expected, atol=1e-9)
    assert -1 not in r.event_times


def test_recovers_effects_and_twfe_is_biased():
    y, unit, time, first, first_units, times = staggered_panel(seed=1)
    r = event_study(y, unit, time, first, leads=4, lags=4)
    truth = tau(r.event_times)
    assert np.all(np.abs(r.estimates - truth) < 4 * r.se)
    assert np.mean((r.ci_low <= truth) & (truth <= r.ci_high)) >= 0.75
    assert r.pretrend_p_value > 0.05

    att_true = true_overall_att(first_units, times)
    full = event_study(y, unit, time, first)
    assert full.ci_low_att < att_true < full.ci_high_att
    assert full.p_value < 1e-6
    # TWFE uses already-treated units as controls while their effect is still growing,
    # which drags the estimate well below the true average effect.
    naive = twfe_static(y, unit, time, first)
    assert att_true - naive > 1.0
    assert abs(full.att - att_true) < 3 * full.att_se


def test_pretrend_test_flags_violation():
    y, unit, time, first, _, _ = staggered_panel(seed=2, trend_cohort=9)
    r = event_study(y, unit, time, first)
    assert r.pretrend_p_value < 0.01


def test_null_effect_pretrend_size():
    # Under parallel trends the pre-trend test should reject about alpha of the time.
    rejections = 0
    for s in range(40):
        y, unit, time, first, _, _ = staggered_panel(seed=100 + s, n_per_group=40)
        rejections += event_study(y, unit, time, first, n_boot=199, seed=s).pretrend_p_value < 0.05
    assert rejections / 40 <= 0.15


def test_invalid_inputs():
    y, unit, time, first, _, _ = staggered_panel(n_per_group=5)
    with pytest.raises(ValueError):
        event_study(y[:-1], unit[:-1], time[:-1], first[:-1])  # unbalanced
    with pytest.raises(ValueError):
        event_study(y, unit, time, np.where(np.isfinite(first), first, 5))  # no never-treated
    bad = first.copy()
    bad[0] = 99
    with pytest.raises(ValueError):
        event_study(y, unit, time, bad)  # first_treated varies within a unit
    with pytest.raises(ValueError):
        event_study(y, unit, time * 2, first)  # non-consecutive periods
    with pytest.raises(ValueError):
        event_study(y, unit, time, first, n_boot=10)
