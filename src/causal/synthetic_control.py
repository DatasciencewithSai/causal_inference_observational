"""Synthetic control for a single treated unit (Abadie, Diamond & Hainmueller 2010).

Builds a weighted average of untreated "donor" units whose pre-period outcomes
track the treated unit, and uses it as the counterfactual after treatment.
Typical use: a launch in one market, city or country, with a few dozen others
that never got it.

Inference is by placebo-in-space: refit pretending each donor was treated and
see how unusual the treated unit's post/pre RMSPE ratio is (a permutation
p-value, valid with few units but coarse: the smallest possible value is
1 / (number of donors + 1)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize


@dataclass(frozen=True)
class SyntheticControlResult:
    att: float  # mean gap (treated - synthetic) over the post period
    se: float  # sd of the same statistic across placebo (donor) fits
    p_value: float  # placebo permutation p-value on the post/pre RMSPE ratio
    ci_low: float  # att +/- z * se (approximate; see module docstring)
    ci_high: float
    weights: np.ndarray  # donor weights (>= 0, sum to 1)
    synthetic: np.ndarray  # synthetic outcome path, all periods
    gaps: np.ndarray  # treated - synthetic, all periods
    pre_rmspe: float  # fit quality before treatment
    placebo_atts: np.ndarray  # mean post gap for each donor treated as placebo


def _fit_weights(target: np.ndarray, donors: np.ndarray) -> np.ndarray:
    """Simplex-constrained least squares: min ||target - donors.T @ w||, w >= 0, sum w = 1.

    target: (T0,), donors: (J, T0).
    """
    j = donors.shape[0]
    if j == 1:
        return np.ones(1)
    scale = np.abs(target).mean() or 1.0
    A, b = donors.T / scale, target / scale

    def loss(w):
        r = A @ w - b
        return r @ r, 2 * A.T @ r

    res = minimize(
        loss,
        np.full(j, 1 / j),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * j,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(j)}],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def _fit(Y: np.ndarray, i: int, donors: np.ndarray, n_pre: int):
    w = _fit_weights(Y[i, :n_pre], Y[donors, :n_pre])
    synth = w @ Y[donors]
    gaps = Y[i] - synth
    pre = np.sqrt(np.mean(gaps[:n_pre] ** 2))
    post = np.sqrt(np.mean(gaps[n_pre:] ** 2))
    return w, synth, gaps, pre, post


def synthetic_control(
    outcomes,
    treated: int,
    n_pre: int,
    alpha: float = 0.05,
) -> SyntheticControlResult:
    """Synthetic control estimate of the effect on one treated unit.

    outcomes: (units, periods) matrix; row `treated` is the treated unit, every
        other row is a donor that was never treated.
    treated: row index of the treated unit.
    n_pre: number of pre-treatment periods (the first n_pre columns).

    Identifying assumptions: the treated unit's untreated outcome is (close to)
    a convex combination of donors' outcomes, as shown by a good pre-period fit;
    donors are unaffected by the treatment (no spillovers); no anticipation.
    """
    Y = np.asarray(outcomes, dtype=float)
    if Y.ndim != 2:
        raise ValueError("outcomes must be a 2-D (units x periods) array")
    n_units, n_periods = Y.shape
    if not np.isfinite(Y).all():
        raise ValueError("outcomes must be finite")
    if not 0 <= treated < n_units:
        raise ValueError("treated must be a valid row index")
    if n_units < 3:
        raise ValueError("need at least 2 donor units")
    if not 2 <= n_pre < n_periods:
        raise ValueError("n_pre must be >= 2 and leave at least one post period")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    donors = np.array([u for u in range(n_units) if u != treated])
    w, synth, gaps, pre, post = _fit(Y, treated, donors, n_pre)
    att = float(gaps[n_pre:].mean())

    ratios, placebo_atts = [], []
    for d in donors:
        pool = np.array([u for u in donors if u != d])
        _, _, g, p_pre, p_post = _fit(Y, d, pool, n_pre)
        ratios.append(p_post / max(p_pre, 1e-12))
        placebo_atts.append(g[n_pre:].mean())
    ratio = post / max(pre, 1e-12)
    p = (1 + sum(r >= ratio for r in ratios)) / (1 + len(ratios))
    placebo_atts = np.array(placebo_atts)
    se = float(placebo_atts.std(ddof=1))
    crit = stats.norm.ppf(1 - alpha / 2)
    return SyntheticControlResult(
        att=att,
        se=se,
        p_value=float(p),
        ci_low=att - crit * se,
        ci_high=att + crit * se,
        weights=w,
        synthetic=synth,
        gaps=gaps,
        pre_rmspe=float(pre),
        placebo_atts=placebo_atts,
    )
