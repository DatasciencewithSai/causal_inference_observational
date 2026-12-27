from dataclasses import replace

import numpy as np
import pytest

from causal import Adoption, Panel, aipw_ate, analyze, analyze_adoption
from causal.rehearsal import pretend_launches
from causal.worlds import ADOPTION_WORLDS, WORLDS, World, surprise


def passed(verdict, method):
    return next(r.passed for r in verdict.rehearsals if r.method == method)


def test_finds_a_real_effect():
    v = analyze(World(effect=1).draw(0))
    assert v.status == "effect"
    assert v.ci_low < 1 < v.ci_high


def test_rejects_did_when_launch_markets_have_their_own_trend():
    verdicts = [analyze(WORLDS["own_trend"].draw(s)) for s in range(10)]
    assert sum(passed(v, "did") for v in verdicts) == 0
    assert sum(passed(v, "did_trend") for v in verdicts) >= 8


def test_no_answer_when_every_method_fails():
    def level_gap(p):  # ignores that launch markets always sat higher
        return float((p.launch_mean - p.others.mean(axis=0))[p.after].mean())

    v = analyze(World(size_gap=8).draw(0), {"level_gap": level_gap})
    assert v.status == "no answer" and v.method is None and np.isnan(v.effect)
    assert "no answer" in str(v)


def test_a_same_day_event_is_a_blind_spot():
    # Documented limit: with no true effect, it still reports one.
    v = analyze(WORLDS["same_day_event"].draw(0))
    assert v.status == "effect"


def test_pretend_launches_use_only_untouched_markets():
    p = World(launch_markets=4).draw(0)
    groups = pretend_launches(p)
    assert {len(g) for g in groups} == {4}
    assert min(g.min() for g in groups) >= 4
    assert len(pretend_launches(World(launch_markets=1).draw(0))) == 23


def test_same_data_gives_the_same_answer():
    p = surprise(3).draw(3)
    assert str(analyze(p)) == str(analyze(p))


def test_needs_enough_history():
    p = World().draw(0)
    with pytest.raises(ValueError, match="days before launch"):
        analyze(Panel(p.y[:, 50:], p.launched, 20))


def test_hidden_trait_is_caught_and_the_change_version_survives():
    data = replace(ADOPTION_WORLDS["hidden"], effect=0.5).draw(0)
    v = analyze_adoption(data)
    assert not passed(v, "weighting") and not passed(v, "doubly_robust")
    assert v.method == "doubly_robust_change"
    assert v.ci_low < 0.5 < v.ci_high


def test_curved_links_leave_no_answer_without_machine_learning():
    v = analyze_adoption(ADOPTION_WORLDS["curved"].draw(0))
    assert v.status == "no answer"


def test_double_ml_answers_when_links_are_curved():
    pytest.importorskip("econml")
    from causal.adoption import double_ml

    v = analyze_adoption(replace(ADOPTION_WORLDS["curved"], effect=1).draw(0), {"ml": double_ml})
    assert v.status == "effect" and v.ci_low < 1 < v.ci_high


def test_adoption_needs_two_periods_before_launch():
    d = ADOPTION_WORLDS["logged"].draw(0)
    with pytest.raises(ValueError, match="two periods before"):
        analyze_adoption(Adoption(d.y[:, 1:], d.adopted, d.traits))


def test_aipw_removes_logged_confounding():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20_000)
    t = rng.random(len(x)) < 1 / (1 + np.exp(-x))
    y = 2 * x + 1.0 * t + rng.normal(size=len(x))
    assert y[t].mean() - y[~t].mean() > 1.5
    r = aipw_ate(y, t, x)
    assert r.ci_low < 1 < r.ci_high
    with pytest.raises(ValueError):
        aipw_ate(y, np.ones(len(y)), x)
