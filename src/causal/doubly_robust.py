"""Doubly robust estimates of a treatment effect from observational data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from causal.propensity import propensity_scores


@dataclass(frozen=True)
class AIPWResult:
    ate: float
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    n_trimmed: int


def aipw_ate(y, treated, X, trim: float = 0.01, alpha: float = 0.05) -> AIPWResult:
    """Average treatment effect by augmented inverse probability weighting (Robins et al. 1994).

    Combines a logistic model of who gets treated with a linear model of the outcome in each group.
    The estimate is right if either model is. Units with propensity outside [trim, 1 - trim] are
    dropped, which changes who the average is over.
    Identifying assumptions: no unmeasured confounding and overlap.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treated, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if not len(y) == len(t) == len(X):
        raise ValueError("y, treated and X must have the same length")
    if set(np.unique(t)) != {0.0, 1.0}:
        raise ValueError("treated must contain both 0 and 1, and nothing else")
    ps = propensity_scores((X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12), t)
    keep = (ps >= trim) & (ps <= 1 - trim)
    y, t, X, ps = y[keep], t[keep], X[keep], ps[keep]
    if min(t.sum(), (1 - t).sum()) <= X.shape[1] + 1:
        raise ValueError("too few comparable units left in one group")

    design = np.column_stack([np.ones(len(X)), X])
    m1, m0 = (design @ np.linalg.lstsq(design[t == g], y[t == g], rcond=None)[0] for g in (1, 0))
    score = m1 - m0 + t * (y - m1) / ps - (1 - t) * (y - m0) / (1 - ps)
    ate, se = float(score.mean()), float(score.std(ddof=1) / np.sqrt(len(score)))
    crit = stats.norm.ppf(1 - alpha / 2)
    p_value = float(2 * stats.norm.sf(abs(ate / se)))
    return AIPWResult(ate, se, p_value, ate - crit * se, ate + crit * se, int((~keep).sum()))
