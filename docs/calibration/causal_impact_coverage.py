"""Coverage of causal_impact's 95% intervals under a null effect, for both level priors.

Data-generating processes (fixed seeds):
  drift  - y = 10 + 0.8 x1 + 0.3 x2 + random-walk level (SD 0.3) + noise (SD 1),
           controls are trending random walks (same as tests/test_impact.py::_series)
  static - same without the random-walk level

Run: .venv/bin/python docs/calibration/causal_impact_coverage.py   (a few minutes)
"""

import numpy as np

from causal import causal_impact

SEEDS = range(150)


def drift(n, n_pre, seed):
    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.normal(0.3, 1, (n, 2)), axis=0) + 50
    y = 10 + 0.8 * X[:, 0] + 0.3 * X[:, 1] + np.cumsum(rng.normal(0, 0.3, n))
    return y + rng.normal(0, 1, n), X, n_pre


def static(n, n_pre, seed):
    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.normal(0.3, 1, (n, 2)), axis=0) + 50
    return 10 + 0.8 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 1, n), X, n_pre


CASES = {
    "drift, 100 days (70 pre)": lambda s: drift(100, 70, s),
    "drift, 45 days (30 pre)": lambda s: drift(45, 30, s),
    "static, 45 days (30 pre)": lambda s: static(45, 30, s),
}

if __name__ == "__main__":
    print(f"{'case':26s} {'prior_level_sd':>14s} {'coverage':>9s} {'p<0.025':>8s} {'CI width':>9s}")
    for name, gen in CASES.items():
        for prior in (None, 0.01):
            res = [causal_impact(*gen(s), prior_level_sd=prior) for s in SEEDS]
            cov = np.mean([r.ci_low < 0 < r.ci_high for r in res])
            fp = np.mean([r.p_value < 0.025 for r in res])
            width = np.median([r.ci_high - r.ci_low for r in res])
            print(f"{name:26s} {str(prior):>14s} {cov:9.1%} {fp:8.1%} {width:9.2f}")
