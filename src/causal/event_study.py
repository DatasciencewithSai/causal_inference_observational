"""Event-study difference-in-differences for staggered adoption.

Units start treatment at different times (cohorts). For every cohort g and
period t we compute a 2x2 DiD against never-treated units, relative to the
period just before treatment (g - 1):

    ATT(g, t) = [Y_g(t) - Y_g(g-1)] - [Y_never(t) - Y_never(g-1)]

then average them by event time e = t - g (cohort-size weights). This is the
Callaway & Sant'Anna (2021) estimator without covariates, with a universal
base period. Unlike a two-way fixed effects regression it never uses
already-treated units as controls, so it stays unbiased when effects differ
across cohorts or grow over time.

Pre-period estimates (e < 0) are placebo checks: under parallel trends they
should be close to zero, and `pretrend_p_value` tests that jointly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class EventStudyResult:
    event_times: np.ndarray  # e = t - first treated period; -1 is the reference, so omitted
    estimates: np.ndarray  # average ATT at each event time
    se: np.ndarray
    ci_low: np.ndarray  # pointwise
    ci_high: np.ndarray
    att: float  # overall ATT: mean of post-treatment ATT(g, t), weighted by cohort size
    att_se: float
    p_value: float
    ci_low_att: float
    ci_high_att: float
    pretrend_p_value: float  # joint Wald test that all pre-period estimates are 0 (nan if none)


def _panel(y, unit, time, first_treated):
    y = np.asarray(y, dtype=float)
    unit = np.asarray(unit)
    time = np.asarray(time)
    g = np.asarray(first_treated, dtype=float)
    if not (len(y) == len(unit) == len(time) == len(g)):
        raise ValueError("y, unit, time and first_treated must have the same length")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    units, ui = np.unique(unit, return_inverse=True)
    times, ti = np.unique(time, return_inverse=True)
    if len(y) != len(units) * len(times):
        raise ValueError("panel must be balanced: one row per unit and period")
    Y = np.full((len(units), len(times)), np.nan)
    Y[ui, ti] = y
    if np.isnan(Y).any():
        raise ValueError("panel must be balanced: one row per unit and period")
    G = np.full(len(units), np.nan)
    G[ui] = g
    for u in range(len(units)):
        gu = g[ui == u]
        if not (np.all(gu == gu[0]) or np.all(~np.isfinite(gu))):
            raise ValueError("first_treated must be constant within a unit")
    never = ~np.isfinite(G)
    return Y, G, never, times.astype(float)


def event_study(
    y,
    unit,
    time,
    first_treated,
    leads: int | None = None,
    lags: int | None = None,
    alpha: float = 0.05,
    n_boot: int = 999,
    seed: int | None = 0,
) -> EventStudyResult:
    """Staggered-adoption event study against never-treated units.

    y: outcome, one row per unit x period (balanced panel).
    unit: unit id per row.
    time: integer period per row (consecutive integers).
    first_treated: first treated period of the row's unit; np.inf or np.nan for
        never-treated units (at least two are required).
    leads, lags: keep event times in [-leads, lags] (default: all available).
    n_boot: unit-level bootstrap draws for SEs (cluster-robust by unit).

    Identifying assumptions: parallel trends between each cohort and the
    never-treated units, and no anticipation (no effect before first_treated).
    """
    Y, G, never, times = _panel(y, unit, time, first_treated)
    if not np.allclose(np.diff(times), 1):
        raise ValueError("time must be consecutive integers")
    if never.sum() < 2:
        raise ValueError("need at least two never-treated units")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 99:
        raise ValueError("n_boot must be >= 99")
    cohorts = np.unique(G[~never])
    t_index = {t: i for i, t in enumerate(times)}
    cohorts = np.array([g for g in cohorts if g - 1 in t_index])  # need a pre-period
    if len(cohorts) == 0:
        raise ValueError("no treated cohort has a pre-treatment period in the data")

    # cells: (cohort index, base column, column t, event time, cohort size)
    cells = []
    for c, g in enumerate(cohorts):
        base = t_index[g - 1]
        for j, t in enumerate(times):
            e = int(t - g)
            if e == -1:
                continue
            if (leads is not None and e < -leads) or (lags is not None and e > lags):
                continue
            cells.append((c, base, j, e))
    if not cells:
        raise ValueError("no event times left inside [-leads, lags]")
    cell_c = np.array([c[0] for c in cells])
    cell_b = np.array([c[1] for c in cells])
    cell_t = np.array([c[2] for c in cells])
    cell_e = np.array([c[3] for c in cells])
    event_times = np.unique(cell_e)
    post = cell_e >= 0

    member = np.vstack([G == g for g in cohorts] + [never]).astype(float)  # (C+1) x N

    def estimate(w):
        """w: (B, N) unit weights -> (B, n_event_times), (B,) overall ATT."""
        wm = w[:, None, :] * member[None]  # B x (C+1) x N
        tot = wm.sum(axis=2)  # B x (C+1)
        means = np.einsum("bcn,nt->bct", wm, Y) / tot[:, :, None]  # B x (C+1) x T
        treated = means[:, cell_c, cell_t] - means[:, cell_c, cell_b]
        control = means[:, -1, cell_t] - means[:, -1, cell_b]
        att_gt = treated - control  # B x cells
        cw = tot[:, cell_c]  # cohort sizes in this draw
        out = np.empty((w.shape[0], len(event_times)))
        for k, e in enumerate(event_times):
            m = cell_e == e
            out[:, k] = (att_gt[:, m] * cw[:, m]).sum(1) / cw[:, m].sum(1)
        if post.any():
            overall = (att_gt[:, post] * cw[:, post]).sum(1) / cw[:, post].sum(1)
        else:
            overall = np.full(w.shape[0], np.nan)
        return out, overall

    n = Y.shape[0]
    est, att = estimate(np.ones((1, n)))
    est, att = est[0], float(att[0])

    rng = np.random.default_rng(seed)
    # Resample units within cohorts and within the never-treated group so every
    # cohort stays present in each draw (stratified cluster bootstrap).
    w = np.zeros((n_boot, n))
    for row in member:
        idx = np.flatnonzero(row)
        draws = rng.integers(0, len(idx), (n_boot, len(idx)))
        np.add.at(w, (np.repeat(np.arange(n_boot), len(idx)), idx[draws].ravel()), 1)
    boot_est, boot_att = estimate(w)

    se = boot_est.std(axis=0, ddof=1)
    crit = stats.norm.ppf(1 - alpha / 2)
    att_se = float(np.std(boot_att, ddof=1)) if post.any() else float("nan")
    p = float(2 * stats.norm.sf(abs(att / att_se))) if post.any() else float("nan")

    pre = event_times < 0
    pretrend_p = float("nan")
    if pre.any():
        cov = np.atleast_2d(np.cov(boot_est[:, pre], rowvar=False))
        b = est[pre]
        wald = float(b @ np.linalg.pinv(cov) @ b)
        pretrend_p = float(stats.chi2.sf(wald, df=int(pre.sum())))

    return EventStudyResult(
        event_times=event_times,
        estimates=est,
        se=se,
        ci_low=est - crit * se,
        ci_high=est + crit * se,
        att=att,
        att_se=att_se,
        p_value=p,
        ci_low_att=att - crit * att_se,
        ci_high_att=att + crit * att_se,
        pretrend_p_value=pretrend_p,
    )
