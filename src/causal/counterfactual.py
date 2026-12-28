"""Ways to answer "what would the launch markets have done without the launch?"

Each function takes a Panel and returns one number: the average effect per launch market per day.
Intervals are left out on purpose. `causal.rehearsal` measures each method's error on the same data
and builds the interval from that.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize_scalar, nnls

from causal.panel import Panel

Method = Callable[[Panel], float]


def before_after(panel: Panel) -> float:
    """Launch markets after minus before.

    Assumes nothing else changed over time. Included as the baseline to beat.
    """
    y = panel.launch_mean
    return float(y[panel.after].mean() - y[panel.before].mean())


def did(panel: Panel) -> float:
    """Difference-in-differences.

    Assumes parallel trends: without the launch, both groups would have moved by the same amount.
    """
    gap = panel.launch_mean - panel.others.mean(axis=0)
    return float(gap[panel.after].mean() - gap[panel.before].mean())


def did_trend(panel: Panel) -> float:
    """Difference-in-differences that lets the launch markets have their own straight-line trend.

    Assumes the gap between the groups would have kept moving along its pre-launch line.
    """
    gap = panel.launch_mean - panel.others.mean(axis=0)
    day = np.arange(len(gap))
    slope, level = np.polyfit(day[panel.before], gap[panel.before], 1)
    return float((gap - level - slope * day)[panel.after].mean())


def simplex_weights(donors: np.ndarray, target: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Weights w >= 0 that sum to 1 and minimize |donors @ w - target|^2 + ridge * |w|^2."""
    k = donors.shape[1]
    # With the weights summing to 1, donors @ w - target equals (donors - target) @ w. Solving
    # that without the constraint, next to a row of ones, gives the answer up to a scale.
    gaps = donors - target[:, None]
    scale = max(float(np.sqrt((gaps**2).mean())), 1e-12)
    rows = [gaps / scale, np.ones((1, k))]
    if ridge > 0:
        rows.insert(1, np.sqrt(ridge) / scale * np.eye(k))
    a = np.vstack(rows)
    b = np.zeros(len(a))
    b[-1] = 1.0
    w, _ = nnls(a, b)
    return w / w.sum()


def synthetic_control(panel: Panel) -> float:
    """Synthetic control (Abadie, Diamond and Hainmueller 2010), matched on pre-launch outcomes.

    Assumes a weighted average of other markets tracks the launch markets, before and after.
    Fails when the launch markets lie outside the range of the others.
    """
    donors, y = panel.others, panel.launch_mean
    w = simplex_weights(donors[:, panel.before].T, y[panel.before])
    return float((y - w @ donors)[panel.after].mean())


def synthetic_did(panel: Panel) -> float:
    """Synthetic difference-in-differences (Arkhangelsky et al. 2021).

    Assumes parallel trends after reweighting markets and days. Fixed gaps in level are allowed.
    """
    donors, y = panel.others, panel.launch_mean
    pre, post = donors[:, panel.before], donors[:, panel.after]
    noise = np.diff(pre, axis=1).std(ddof=1)
    n_after = panel.launched.sum() * panel.days_after

    def centered(a: np.ndarray) -> np.ndarray:
        return a - a.mean(axis=0)  # the same as fitting an intercept

    market_ridge = np.sqrt(n_after) * noise**2 * pre.shape[1]
    market = simplex_weights(centered(pre.T), centered(y[panel.before]), market_ridge)
    day = simplex_weights(centered(pre), centered(post.mean(axis=1)), 1e-12 * noise**2 * len(pre))
    gap = y - market @ donors
    return float(gap[panel.after].mean() - day @ gap[panel.before])


def factor_model(panel: Panel, max_factors: int = 4) -> float:
    """Generalized synthetic control (Xu 2017): learn shared patterns, then project them forward.

    Assumes a few hidden patterns drive every market, each market reacting by its own fixed amount.
    The number of patterns is chosen by predicting held-out blocks of pre-launch days.
    """
    donors, y = panel.others, panel.launch_mean
    centered = donors - donors[:, panel.before].mean(axis=1, keepdims=True)
    common = centered.mean(axis=0)
    _, _, patterns = np.linalg.svd(centered - common, full_matrices=False)
    n_pre = panel.launch
    most = min(max_factors, len(donors) - 2, n_pre // 5)
    target = y - common

    def design(r: int) -> np.ndarray:
        return np.column_stack([np.ones(len(y)), patterns[:r].T])

    def held_out_error(r: int) -> float:
        x, total = design(r), 0.0
        for block in np.array_split(np.arange(n_pre), 5):
            rest = np.setdiff1d(np.arange(n_pre), block)
            b, *_ = np.linalg.lstsq(x[rest], target[rest], rcond=None)
            total += float(((target[block] - x[block] @ b) ** 2).sum())
        return total

    best = min(range(max(most, 0) + 1), key=held_out_error)
    x = design(best)
    b, *_ = np.linalg.lstsq(x[panel.before], target[panel.before], rcond=None)
    return float((target - x @ b)[panel.after].mean())


def structural(panel: Panel) -> float:
    """Structural time series: the idea behind CausalImpact (Brodersen et al. 2015).

    Launch markets = level that drifts day by day + slope * other markets + noise. Fitted by maximum
    likelihood with one predictor, the average of the other markets, where CausalImpact is Bayesian
    and can select among many. Assumes that relationship would have held after launch.
    A fast point estimate for rehearsals; use `causal.causal_impact` to analyze a single series.
    """
    y, n = panel.launch_mean, panel.launch
    x = np.column_stack([np.ones(len(y)), panel.others.mean(axis=0)])
    x[:, 1] -= x[:n, 1].mean()
    day = np.arange(1, n + 1)
    walk = np.minimum.outer(day, day).astype(float)

    def fit(log_drift: float) -> tuple[float, np.ndarray, np.ndarray]:
        cov = np.eye(n) + np.exp(log_drift) * walk
        chol = np.linalg.cholesky(cov)
        xs, ys = np.linalg.solve(chol, x[:n]), np.linalg.solve(chol, y[:n])
        b, *_ = np.linalg.lstsq(xs, ys, rcond=None)
        rest = ys - xs @ b
        loss = n * np.log(rest @ rest) + 2 * np.log(np.diag(chol)).sum()
        return float(loss), b, np.linalg.solve(chol.T, rest)

    log_drift = minimize_scalar(lambda q: fit(q)[0], bounds=(-14, 4), method="bounded").x
    _, b, rest = fit(log_drift)
    last_level = np.exp(log_drift) * day @ rest  # the best forecast of the drifting level
    return float((y - x @ b)[panel.after].mean() - last_level)


METHODS: dict[str, Method] = {
    "before_after": before_after,
    "did": did,
    "did_trend": did_trend,
    "synthetic_control": synthetic_control,
    "synthetic_did": synthetic_did,
    "factor_model": factor_model,
    "structural": structural,
}
