"""Difference-in-differences (2x2 design)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from causal._ols import ols


@dataclass(frozen=True)
class DiDResult:
    att: float  # average treatment effect on the treated
    se: float
    p_value: float
    ci_low: float
    ci_high: float


def diff_in_diff(
    y,
    treated,
    post,
    clusters=None,
    alpha: float = 0.05,
) -> DiDResult:
    """Estimate the 2x2 DiD effect via y ~ treated + post + treated:post.

    y: outcome per observation.
    treated: 1 if the unit is in the treatment group, else 0.
    post: 1 if the observation is after the intervention, else 0.
    clusters: optional unit ids for cluster-robust SEs (recommended for panels).

    The interval uses a normal cutoff, so it is too narrow when either group has few clusters.
    Use market_diff_in_diff for launches in a handful of markets.

    Identifying assumption: parallel trends between groups absent treatment.
    """
    y = np.asarray(y, dtype=float)
    d = np.asarray(treated, dtype=float)
    t = np.asarray(post, dtype=float)
    if not (len(y) == len(d) == len(t)):
        raise ValueError("y, treated and post must have the same length")
    for name, v in (("treated", d), ("post", t)):
        if not np.isin(v, (0, 1)).all():
            raise ValueError(f"{name} must be 0/1")
    cells = {(a, b) for a, b in zip(d, t, strict=True)}
    if len(cells) < 4:
        raise ValueError("need observations in all four treated x post cells")
    X = np.column_stack([np.ones_like(y), d, t, d * t])
    cl = None if clusters is None else np.asarray(clusters)
    beta, se = ols(X, y, cl)
    att, s = beta[3], se[3]
    z = att / s
    p = 2 * stats.norm.sf(abs(z))
    crit = stats.norm.ppf(1 - alpha / 2)
    return DiDResult(att, s, p, att - crit * s, att + crit * s)


def market_diff_in_diff(
    y,
    treated,
    post,
    markets,
    alpha: float = 0.05,
) -> DiDResult:
    """Estimate the DiD effect of a market launch, with an interval that suits few markets.

    Each market is reduced to one number: its mean outcome after launch minus its mean before.
    The launch and comparison markets' changes are then compared with a pooled two-sample t-test
    on (number of markets - 2) degrees of freedom. One launch market is enough, as long as there
    are at least two comparison markets.

    y: outcome per observation, such as the purchase rate per market per day.
    treated: 1 if the market launched, else 0. Must not vary within a market.
    post: 1 if the observation is after the launch, else 0.
    markets: market id per observation. Every market needs observations before and after.

    Every market counts equally, whatever its size or number of observations.

    Identifying assumption: parallel trends between launch and comparison markets absent the launch.
    The interval also assumes that the markets' changes are independent, roughly normal and equally
    noisy in both groups. If the launch markets are noisier, it is too narrow and false alarms rise,
    most of all when they are few. With one launch market the noise is estimated from the comparison
    markets alone, so the data cannot show whether this has happened.
    """
    y = np.asarray(y, dtype=float)
    d = np.asarray(treated, dtype=float)
    t = np.asarray(post, dtype=float)
    m = np.asarray(markets)
    if not (len(y) == len(d) == len(t) == len(m)):
        raise ValueError("y, treated, post and markets must have the same length")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    for name, v in (("treated", d), ("post", t)):
        if not np.isin(v, (0, 1)).all():
            raise ValueError(f"{name} must be 0/1")

    ids, idx = np.unique(m, return_inverse=True)
    n_obs = np.bincount(idx)
    n_post = np.bincount(idx, weights=t)
    n_pre = n_obs - n_post
    if (n_pre == 0).any() or (n_post == 0).any():
        raise ValueError("every market needs observations before and after the launch")
    share_treated = np.bincount(idx, weights=d) / n_obs
    if not np.isin(share_treated, (0, 1)).all():
        raise ValueError("treated must not vary within a market")

    change = (
        np.bincount(idx, weights=y * t) / n_post - np.bincount(idx, weights=y * (1 - t)) / n_pre
    )
    launch, comparison = change[share_treated == 1], change[share_treated == 0]
    n1, n0 = len(launch), len(comparison)
    df = len(ids) - 2
    if n1 == 0 or n0 == 0 or df < 1:
        raise ValueError("need launch and comparison markets, and at least three in total")

    att = launch.mean() - comparison.mean()
    ss = ((launch - launch.mean()) ** 2).sum() + ((comparison - comparison.mean()) ** 2).sum()
    if ss == 0:
        raise ValueError("market changes do not vary, so the standard error cannot be estimated")
    s = np.sqrt(ss / df * (1 / n1 + 1 / n0))
    p = 2 * stats.t.sf(abs(att / s), df)
    crit = stats.t.ppf(1 - alpha / 2, df)
    return DiDResult(att, s, p, att - crit * s, att + crit * s)
