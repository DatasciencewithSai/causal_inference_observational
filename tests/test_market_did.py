import numpy as np
import pytest
from scipy import stats

from causal import diff_in_diff, market_diff_in_diff

N_COMPARISON = 10
N_DAYS = 14  # before the launch, and again after it
SEASON = 0.02
RUNS = 2000


def _launch(n_launch, effect, rng):
    """Purchase rate per market per day. Launch markets start higher; the season lifts everyone."""
    n = n_launch + N_COMPARISON
    market = np.repeat(np.arange(n), 2 * N_DAYS)
    post = np.tile(np.repeat([0, 1], N_DAYS), n)
    treated = (market < n_launch).astype(int)
    level = rng.normal(0.10, 0.01, n)[market]
    drift = rng.normal(0, 0.005, n)[market]  # each market's own before/after change
    y = level + 0.03 * treated + (SEASON + drift + effect * treated) * post
    return y + rng.normal(0, 0.005, len(y)), treated, post, market


def _score(n_launch, effect):
    """Mean estimate, and how often each method's 95% interval contains the true effect."""
    rng = np.random.default_rng([n_launch, int(effect > 0)])
    att, market_hits, clustered_hits = [], 0, 0
    for _ in range(RUNS):
        y, d, t, m = _launch(n_launch, effect, rng)
        r = market_diff_in_diff(y, d, t, m)
        c = diff_in_diff(y, d, t, clusters=m)
        assert np.isclose(r.att, c.att)  # only the interval differs
        att.append(r.att)
        market_hits += r.ci_low < effect < r.ci_high
        clustered_hits += c.ci_low < effect < c.ci_high
    return np.mean(att), market_hits / RUNS, clustered_hits / RUNS


# The most the clustered interval may cover: it should be far off at 1 market and still short at 10.
@pytest.mark.parametrize(("n_launch", "clustered_max"), [(1, 0.60), (3, 0.90), (10, 0.945)])
@pytest.mark.parametrize("effect", [0.0, 0.03])
def test_interval_covers_truth_95_percent_of_the_time(n_launch, clustered_max, effect):
    att, market, clustered = _score(n_launch, effect)
    assert abs(att - effect) < 0.0005
    # 0.02 is about four standard errors of a 95% rate over 2,000 runs. With no effect,
    # the false alarm rate is one minus this coverage.
    assert abs(market - 0.95) < 0.02
    assert clustered < clustered_max


@pytest.mark.parametrize("n_launch", [1, 3, 10])
def test_recovers_effect_where_simple_comparisons_are_biased(n_launch):
    effect = 0.03
    y, d, t, m = _launch(n_launch, effect, np.random.default_rng(0))
    r = market_diff_in_diff(y, d, t, m)
    assert r.ci_low < effect < r.ci_high
    assert r.p_value < 0.05

    before_after = y[(d == 1) & (t == 1)].mean() - y[(d == 1) & (t == 0)].mean()
    launch_vs_rest = y[(d == 1) & (t == 1)].mean() - y[(d == 0) & (t == 1)].mean()
    assert before_after - effect > 0.01  # credits the season to the launch
    assert launch_vs_rest - effect > 0.01  # credits the higher starting level to the launch


def test_matches_pooled_t_test_on_market_changes():
    # Changes are 5, 7 and 9 in launch markets, and 1, 2, 3 and 6 elsewhere.
    launch, comparison = [5.0, 7.0, 9.0], [1.0, 2.0, 3.0, 6.0]
    change = np.array(launch + comparison)
    y = np.column_stack([np.zeros(7), change]).ravel()
    r = market_diff_in_diff(
        y,
        treated=np.repeat([1, 1, 1, 0, 0, 0, 0], 2),
        post=np.tile([0, 1], 7),
        markets=np.repeat(list("abcdefg"), 2),
    )
    expected = stats.ttest_ind(launch, comparison)
    ci = expected.confidence_interval(0.95)
    assert np.isclose(r.att, 4.0)
    assert np.isclose(r.p_value, expected.pvalue)
    assert np.allclose([r.ci_low, r.ci_high], [ci.low, ci.high])


def test_one_launch_market_by_hand():
    # Comparison changes 1, 2, 3: mean 2, variance 1, 2 degrees of freedom. Launch change: 6.
    y = [0, 6, 0, 1, 0, 2, 0, 3]
    r = market_diff_in_diff(y, [1, 1, 0, 0, 0, 0, 0, 0], [0, 1] * 4, [0, 0, 1, 1, 2, 2, 3, 3])
    se = np.sqrt(1 + 1 / 3)
    assert np.isclose(r.att, 4.0)
    assert np.isclose(r.se, se)
    assert np.isclose(r.ci_high, 4.0 + 4.302653 * se)


def test_more_days_do_not_add_certainty():
    # Repeating every row adds no new markets, so nothing should change.
    y, d, t, m = _launch(3, 0.03, np.random.default_rng(1))
    once = market_diff_in_diff(y, d, t, m)
    tenfold = market_diff_in_diff(*(np.tile(v, 10) for v in (y, d, t, m)))
    assert np.isclose(once.se, tenfold.se)
    assert np.isclose(once.p_value, tenfold.p_value)


@pytest.mark.parametrize(
    ("y", "treated", "post", "markets", "message"),
    [
        ([1, 2, 3], [1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], "same length"),
        ([1, 2, 3, np.nan], [1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], "finite"),
        ([1, 2, 3, 4], [2, 2, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], "treated must be 0/1"),
        ([1, 2, 3, 4], [1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], "at least three"),
        ([1, 2, 3, 4, 5, 6], [0] * 6, [0, 1] * 3, [0, 0, 1, 1, 2, 2], "need launch"),
        ([1, 2, 3, 4], [1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], "before and after"),
        ([1, 2, 3, 4], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1], "vary within"),
        ([0, 5, 0, 1, 0, 1], [1, 1, 0, 0, 0, 0], [0, 1] * 3, [0, 0, 1, 1, 2, 2], "do not vary"),
    ],
)
def test_rejects_unusable_input(y, treated, post, markets, message):
    with pytest.raises(ValueError, match=message):
        market_diff_in_diff(y, treated, post, markets)
