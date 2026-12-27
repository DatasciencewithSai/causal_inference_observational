"""Rehearse every method where the true effect is known to be zero, then decide what to trust.

A method's assumptions can't be checked after a launch, but its track record can be. Before the
launch, and in markets that never launched, the right answer is zero, so whatever a method reports
there is its error. `analyze` uses that three ways:

1. Reject a method that was wrong about the launch markets themselves before they launched.
2. Among the rest, use the one with the smallest rehearsal error.
3. Build the interval from that error, not from the method's own formula.

If every method is rejected, there is no answer, and it says so. `causal.adoption` does the same for
features that users opt in to.

What this can't see: anything that starts with the launch, such as another change on the same day,
or an effect that leaks into the comparison markets. No method here can see those either.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats

from causal.counterfactual import METHODS, Method
from causal.panel import Panel

MIN_TRAINING_DAYS = 14


@dataclass(frozen=True)
class Rehearsal:
    """One method's record on data where the true effect is zero."""

    method: str
    effect: float  # what it says about the real launch
    others: np.ndarray  # errors in markets that never launched: (pretend launches, windows)
    own: np.ndarray  # errors in the launch markets before launch, latest window first
    error: float  # typical error (root mean square), the worse of `others` and `own`
    p_value: float  # how surprising errors this big in the launch markets would be
    passed: bool


@dataclass(frozen=True)
class Verdict:
    """The answer, or the reason there isn't one."""

    status: str  # "effect", "no clear effect" or "no answer"
    method: str | None
    effect: float
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    detectable: float  # smallest true effect this data would find 80% of the time
    rehearsals: tuple[Rehearsal, ...]

    @property
    def rejected(self) -> tuple[str, ...]:
        return tuple(r.method for r in self.rehearsals if not r.passed)

    @classmethod
    def from_rehearsals(cls, rehearsals: tuple[Rehearsal, ...], noise, alpha: float) -> Verdict:
        """Answer with the most accurate method that passed. `noise` is a scipy distribution."""
        passed = [r for r in rehearsals if r.passed]
        if not passed:
            nan = float("nan")
            return cls("no answer", None, nan, nan, nan, nan, nan, nan, rehearsals)
        best = min(passed, key=lambda r: r.error)
        crit = noise.ppf(1 - alpha / 2)
        p_value = float(2 * noise.sf(abs(best.effect / best.error)))
        return cls(
            status="effect" if p_value < alpha else "no clear effect",
            method=best.method,
            effect=best.effect,
            se=best.error,
            p_value=p_value,
            ci_low=float(best.effect - crit * best.error),
            ci_high=float(best.effect + crit * best.error),
            detectable=float((crit + noise.ppf(0.8)) * best.error),
            rehearsals=rehearsals,
        )

    def __str__(self) -> str:
        if self.status == "no answer":
            return "no answer: every method was wrong about the period before the launch"
        rejected = f"; rejected {', '.join(self.rejected)}" if self.rejected else ""
        return (
            f"{self.status}: {self.effect:+.4g} ({self.ci_low:+.4g} to {self.ci_high:+.4g}), "
            f"by {self.method}, could detect {self.detectable:.4g}{rejected}"
        )


def pretend_launches(panel: Panel, rounds: int = 4, seed: int = 0) -> list[np.ndarray]:
    """Groups of never-launched markets, each the size of the real launch.

    Each round shuffles the markets and deals them into groups that don't overlap. With one launch
    market, a single round already uses every market once.
    """
    others = np.flatnonzero(~panel.launched)
    size = min(int(panel.launched.sum()), len(others) // 3)
    if size == 0 or len(others) - size < 2:
        raise ValueError("need at least three markets that never launched")
    if size == 1:
        return [np.array([m]) for m in others]
    rng = np.random.default_rng(seed)
    n_groups = len(others) // size
    return [
        group
        for _ in range(rounds)
        for group in rng.permutation(others)[: n_groups * size].reshape(n_groups, size)
    ]


def rehearse(
    panel: Panel, name: str, method: Method, windows: int = 3, alpha: float = 0.05, seed: int = 0
) -> Rehearsal:
    """Run one method on pretend launches: other markets, and these markets at earlier dates."""
    length = panel.days_after
    earlier = [panel.launch - length * (i + 1) for i in range(windows)]
    earlier = [day for day in earlier if day >= MIN_TRAINING_DAYS]
    if not earlier:
        raise ValueError(
            f"need at least {MIN_TRAINING_DAYS + length} days before launch to rehearse"
        )
    groups = pretend_launches(panel, seed=seed)
    others = np.array(
        [[method(panel.pretend(g, day)) for day in [panel.launch, *earlier]] for g in groups]
    )
    real = np.flatnonzero(panel.launched)
    own = np.array([method(panel.pretend(real, day)) for day in earlier])

    # Were the errors in the launch markets bigger than those in markets that never launched, over
    # the same earlier windows? Both would be about equal if the method suited them equally well.
    ratio = (own**2).mean() / (others[:, 1:] ** 2).mean()
    p_value = float(stats.f.sf(ratio, len(own), _independent_markets(panel) - 1))
    # Being right elsewhere doesn't excuse being wrong here, so take the worse of the two records.
    error = float(np.sqrt(max((others**2).mean(), (own**2).mean())))
    return Rehearsal(name, method(panel), others, own, error, p_value, p_value >= alpha)


def analyze(
    panel: Panel,
    methods: Mapping[str, Method] = METHODS,
    windows: int = 3,
    alpha: float = 0.05,
    seed: int = 0,
) -> Verdict:
    """Rehearse every method, then answer with the most accurate one that passed, or don't answer.

    Assumes the chosen method errs on the real launch about as much as it did in rehearsal: nothing
    else hit the launch markets at the same time, and the effect didn't leak into the others.
    """
    if not methods:
        raise ValueError("need at least one method")
    rehearsals = tuple(rehearse(panel, k, m, windows, alpha, seed) for k, m in methods.items())
    return Verdict.from_rehearsals(rehearsals, stats.t(_independent_markets(panel) - 1), alpha)


def _independent_markets(panel: Panel) -> int:
    """Degrees of freedom come from the number of markets, not of pretend launches."""
    return int((~panel.launched).sum())
