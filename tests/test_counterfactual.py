from dataclasses import replace

import numpy as np
import pytest

from causal import METHODS, Panel, causal_impact
from causal.counterfactual import simplex_weights
from causal.worlds import WORLDS, World


@pytest.mark.parametrize("name", METHODS)
def test_an_added_effect_is_recovered_exactly(name):
    # Raising the launch markets by 2 after launch must raise the estimate by exactly 2.
    p = WORLDS["shared_wave"].draw(1)
    y = p.y.copy()
    y[np.ix_(p.launched, np.arange(y.shape[1]) >= p.launch)] += 2
    moved = METHODS[name](Panel(y, p.launched, p.launch)) - METHODS[name](p)
    assert moved == pytest.approx(2, abs=1e-6)


@pytest.mark.parametrize("name", [m for m in METHODS if m != "before_after"])
def test_unbiased_when_nothing_goes_wrong(name):
    errors = [METHODS[name](World(effect=1).draw(s)) - 1 for s in range(40)]
    assert abs(np.mean(errors)) < 3 * np.std(errors) / np.sqrt(len(errors)) + 0.02


def bias(name, world, runs=30):
    return abs(np.mean([METHODS[name](world.draw(s)) for s in range(runs)]))


def test_own_trend_fools_did_but_not_the_trend_version():
    world = WORLDS["own_trend"]
    assert bias("did", world) > 1
    assert bias("did_trend", world) < 0.15


def test_unlike_others_fools_synthetic_control_but_not_synthetic_did():
    world = replace(WORLDS["unlike_others"], wave=0.0)
    assert bias("synthetic_control", world) > 2
    assert bias("synthetic_did", world) < 0.15


def test_simplex_weights_find_an_exact_mix():
    donors = np.random.default_rng(0).normal(size=(50, 6))
    truth = np.array([0.5, 0.3, 0.2, 0, 0, 0])
    np.testing.assert_allclose(simplex_weights(donors, donors @ truth), truth, atol=1e-6)


def test_simplex_weights_are_a_valid_mix_when_nothing_fits():
    rng = np.random.default_rng(0)
    w = simplex_weights(rng.normal(size=(30, 5)), rng.normal(size=30) + 100)
    assert (w >= 0).all() and w.sum() == pytest.approx(1)


def test_pretend_hides_the_future_and_the_real_launch():
    p = World(effect=5).draw(0)
    fake = p.pretend([10], launch=30)
    assert fake.y.shape == (len(p.others), 30 + p.days_after)
    assert fake.launched.sum() == 1
    with pytest.raises(ValueError, match="before their real launch"):
        p.pretend([0], launch=p.launch)


@pytest.mark.parametrize(
    "change",
    [
        {"launch": 1},
        {"launched": np.zeros(5)},
        {"launched": np.array([1, 1, 1, 1, 0])},
        {"y": np.full((5, 20), np.nan)},
        {"launched": np.array([2, 0, 0, 0, 0])},
    ],
)
def test_panel_rejects_bad_input(change):
    good = {"y": np.zeros((5, 20)), "launched": np.array([1, 0, 0, 0, 0]), "launch": 10}
    with pytest.raises(ValueError):
        Panel(**{**good, **change})


@pytest.mark.parametrize("name", ["calm", "own_trend", "dip_before"])
def test_fast_structural_estimate_agrees_with_causal_impact(name):
    p = WORLDS[name].draw(0)
    full = causal_impact(p.launch_mean, p.others.mean(axis=0), n_pre=p.launch)
    assert abs(METHODS["structural"](p) - full.effect) < 0.25 * full.se
