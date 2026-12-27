"""Rehearse methods for a feature that users opt in to.

People who opt in were already different. So ask each method about the period before launch, when
the feature could not have had any effect: a method that finds one there has not removed the
difference. The most precise method that passes gives the answer, and if none passes, none is given.

What this can't see: a difference that first appears at launch, such as users who opted in because
their need had just changed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats

from causal.doubly_robust import aipw_ate
from causal.propensity import ipw_ate
from causal.rehearsal import Rehearsal, Verdict


@dataclass(frozen=True)
class Adoption:
    """One row per user. `y` has one column per period; the last is the only one after launch."""

    y: np.ndarray
    adopted: np.ndarray
    traits: np.ndarray  # logged before launch, one column each

    def __post_init__(self) -> None:
        y, adopted, traits = (
            np.asarray(a, dtype=float) for a in (self.y, self.adopted, self.traits)
        )
        if y.ndim != 2 or y.shape[1] < 2:
            raise ValueError("y needs at least two periods")
        if traits.ndim != 2 or not len(y) == len(adopted) == len(traits):
            raise ValueError("y, adopted and traits need one row per user")
        if set(np.unique(adopted)) != {0.0, 1.0}:
            raise ValueError("adopted must contain both 0 and 1, and nothing else")
        for name, value in (("y", y), ("adopted", adopted), ("traits", traits)):
            object.__setattr__(self, name, value)

    @property
    def outcome(self) -> np.ndarray:
        return self.y[:, -1]

    @property
    def previous(self) -> np.ndarray:
        return self.y[:, -2]


UserMethod = Callable[[Adoption], tuple[float, float]]  # effect and standard error


def simple_difference(data: Adoption) -> tuple[float, float]:
    """Adopters minus everyone else. Assumes adoption is as good as random."""
    a, b = data.outcome[data.adopted == 1], data.outcome[data.adopted == 0]
    return float(a.mean() - b.mean()), float(
        np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    )


def weighting(data: Adoption) -> tuple[float, float]:
    """Propensity weighting on traits. Assumes they explain who adopts, through a logistic model."""
    r = ipw_ate(data.outcome, data.adopted, data.traits, n_boot=50)
    return r.ate, r.se


def doubly_robust(data: Adoption) -> tuple[float, float]:
    """AIPW on traits and the previous period. Assumes nothing unlogged drives both."""
    r = aipw_ate(data.outcome, data.adopted, np.column_stack([data.traits, data.previous]))
    return r.ate, r.se


def doubly_robust_change(data: Adoption) -> tuple[float, float]:
    """AIPW on each user's change since the previous period (Sant'Anna and Zhao 2020).

    Unlogged differences are fine as long as they are stable: they cancel in the change.
    """
    r = aipw_ate(data.outcome - data.previous, data.adopted, data.traits)
    return r.ate, r.se


def double_ml(data: Adoption) -> tuple[float, float]:
    """Double machine learning on each user's change, with boosted trees, from PyWhy's EconML.

    Like `doubly_robust_change`, but the trees can learn curved relationships. Needs the `ml` extra.
    """
    from econml.dml import LinearDML
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    trees = {"max_iter": 60, "max_leaf_nodes": 8, "learning_rate": 0.1, "random_state": 0}
    model = LinearDML(
        model_y=HistGradientBoostingRegressor(**trees),
        model_t=HistGradientBoostingClassifier(**trees),
        discrete_treatment=True,
        cv=5,
        random_state=0,
    )
    model.fit(data.outcome - data.previous, data.adopted, X=None, W=data.traits)
    result = model.ate_inference()
    return float(result.mean_point), float(result.stderr_mean)


USER_METHODS: dict[str, UserMethod] = {
    "simple_difference": simple_difference,
    "weighting": weighting,
    "doubly_robust": doubly_robust,
    "doubly_robust_change": doubly_robust_change,
}


def analyze_adoption(
    data: Adoption, methods: Mapping[str, UserMethod] = USER_METHODS, alpha: float = 0.05
) -> Verdict:
    """Rehearse every method one period early, then answer with the most precise one that passed.

    Needs at least three periods: two before launch and one after.
    Assumes the differences between adopters and others were already there before launch.
    """
    if not methods:
        raise ValueError("need at least one method")
    if data.y.shape[1] < 3:
        raise ValueError("need at least two periods before launch to rehearse")
    earlier = Adoption(data.y[:, :-1], data.adopted, data.traits)
    rehearsals = []
    for name, method in methods.items():
        effect, se = method(data)
        wrong_by, wrong_se = method(earlier)
        p_value = float(2 * stats.norm.sf(abs(wrong_by / wrong_se)))
        error = max(se, abs(wrong_by))
        own, others = np.array([wrong_by]), np.empty((0, 0))
        rehearsals.append(Rehearsal(name, effect, others, own, error, p_value, p_value >= alpha))
    return Verdict.from_rehearsals(tuple(rehearsals), stats.norm, alpha)
