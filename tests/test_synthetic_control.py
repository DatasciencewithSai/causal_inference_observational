import numpy as np
import pytest

from causal import synthetic_control


def factor_panel(effect=5.0, seed=0, n_donors=20, T=40, n_pre=30, noise=0.3):
    """Donors follow y = a + loading * f_t; the treated unit is a convex mix of donors 0-2,
    with a higher loading than the donor average, so plain DiD is biased."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    f = 0.05 * t**1.5 + np.sin(t / 3)
    a = rng.normal(10, 2, n_donors)
    load = rng.uniform(0.2, 1.0, n_donors)
    load[:3] = [2.0, 1.8, 1.6]
    donors = a[:, None] + load[:, None] * f[None, :]
    w_true = np.zeros(n_donors)
    w_true[:3] = [0.5, 0.3, 0.2]
    treated = w_true @ donors
    treated = treated + np.where(t >= n_pre, effect, 0.0)
    Y = np.vstack([treated, donors]) + rng.normal(0, noise, (n_donors + 1, T))
    return Y, w_true, n_pre


def naive_did(Y, n_pre):
    gap = Y[0] - Y[1:].mean(axis=0)
    return gap[n_pre:].mean() - gap[:n_pre].mean()


def test_noise_free_recovers_weights_and_effect():
    Y, w_true, n_pre = factor_panel(noise=0.0)
    r = synthetic_control(Y, treated=0, n_pre=n_pre)
    assert r.weights.sum() == pytest.approx(1.0)
    assert (r.weights >= 0).all()
    assert r.att == pytest.approx(5.0, abs=1e-3)
    assert r.pre_rmspe < 1e-3
    # With one common factor many donor mixes fit exactly, so weights are not unique;
    # the synthetic path (and hence the effect) is.
    assert r.synthetic == pytest.approx(w_true @ Y[1:], abs=1e-3)


def test_recovers_effect_where_did_is_biased():
    Y, _, n_pre = factor_panel(seed=1)
    r = synthetic_control(Y, treated=0, n_pre=n_pre)
    assert r.att == pytest.approx(5.0, abs=0.5)
    assert r.p_value == pytest.approx(1 / 21)  # most extreme of 21 units
    assert abs(naive_did(Y, n_pre) - 5.0) > 2.0
    assert len(r.placebo_atts) == 20
    assert r.gaps[n_pre:].mean() == pytest.approx(r.att)


def test_null_effect():
    Y, _, n_pre = factor_panel(effect=0.0, seed=2)
    r = synthetic_control(Y, treated=0, n_pre=n_pre)
    assert abs(r.att) < 0.5
    assert r.p_value > 0.1
    assert r.ci_low < 0 < r.ci_high


def test_invalid_inputs():
    Y, _, n_pre = factor_panel()
    with pytest.raises(ValueError):
        synthetic_control(Y[0], 0, n_pre)
    with pytest.raises(ValueError):
        synthetic_control(Y, 99, n_pre)
    with pytest.raises(ValueError):
        synthetic_control(Y, 0, Y.shape[1])
    with pytest.raises(ValueError):
        synthetic_control(Y[:2], 0, n_pre)
    bad = Y.copy()
    bad[1, 1] = np.nan
    with pytest.raises(ValueError):
        synthetic_control(bad, 0, n_pre)
