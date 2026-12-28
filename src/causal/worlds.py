"""Simulated launches where you choose the true effect, and what goes wrong.

Outcomes are purchase rates in percent, so an effect of 1.0 is one percentage point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from causal.adoption import Adoption
from causal.panel import Panel


@dataclass(frozen=True)
class World:
    """A recipe for a launch. Every field after `effect` is one way real studies go wrong."""

    effect: float = 0.0
    markets: int = 24
    launch_markets: int = 4
    days_before: int = 70
    days_after: int = 14
    trend: float = 0.0  # extra drift in launch markets, points per 14 days
    wave: float = 0.0  # how much harder a shared, wandering wave hits launch markets
    size_gap: float = 0.0  # how far above the others the launch markets sit, in points
    dip: float = 0.0  # temporary drop just before launch, which is what prompted it
    leak: float = 0.0  # share of the effect that reaches the other markets
    chase: float = 0.0  # each market's own growth comes and goes; launch where it was fastest
    same_day_event: float = 0.0  # something else that starts on launch day in launch markets

    def draw(self, seed: int) -> Panel:
        """One simulated launch. The same seed always gives the same data."""
        rng = np.random.default_rng(seed)
        n, days = self.markets, self.days_before + self.days_after
        day = np.arange(days)
        launched = np.arange(n) < self.launch_markets
        after = day >= self.days_before

        level = 10 + rng.normal(0, 1, n) + self.size_gap * launched
        season = 0.4 * np.sin(2 * np.pi * (day + rng.uniform(0, 90)) / 90) + 0.3 * (day % 7 >= 5)
        wave = np.cumsum(rng.normal(0, 0.12, days))
        reaction = rng.normal(0, 0.5, n) + self.wave * launched
        shocks = rng.normal(0, 0.25, (n, days))  # local conditions that fade over a few days
        for t in range(1, days):
            shocks[:, t] += 0.6 * shocks[:, t - 1]
        noise = rng.normal(0, 0.3, (n, days))
        if self.chase:
            own_growth = self._passing_growth(rng)
            speed = np.polyfit(day[~after], own_growth[:, ~after].T, 1)[0]
            launched = np.isin(np.arange(n), np.argsort(-speed)[: self.launch_markets])
        y = level[:, None] + season + np.outer(reaction, wave) + shocks + noise

        if self.chase:
            y += own_growth
        y += np.outer(launched, self.trend * (day - self.days_before) / 14)
        recent = (day >= self.days_before - 7) & ~after
        y -= self.dip * np.outer(launched, recent)
        y += np.outer(launched, after) * (self.effect + self.same_day_event)
        y += np.outer(~launched, after) * self.effect * self.leak
        return Panel(y, launched, self.days_before)

    def _passing_growth(self, rng: np.random.Generator) -> np.ndarray:
        """Growth that differs by market and fades over about a month, added up day by day."""
        days, fade = self.days_before + self.days_after, 30.0
        keep = np.exp(-1 / fade)
        speed = np.empty((self.markets, days))
        speed[:, 0] = rng.normal(0, 1, self.markets)
        push = rng.normal(0, np.sqrt(1 - keep**2), (self.markets, days))
        for t in range(1, days):
            speed[:, t] = keep * speed[:, t - 1] + push[:, t]
        return self.chase * np.cumsum(speed, axis=1) / 14  # chase: usual points per 14 days


WORLDS: dict[str, World] = {
    "calm": World(),
    "one_market": World(launch_markets=1),
    "own_trend": World(trend=0.6),
    "shared_wave": World(wave=1.5),
    "unlike_others": World(size_gap=6.0, wave=1.0),
    "dip_before": World(dip=1.5),
    "chased_growth": World(chase=0.5),
    "leak": World(leak=0.5),
    "same_day_event": World(same_day_event=1.0),
}


def surprise(seed: int, effect: float = 0.0) -> World:
    """A launch with a random mix of problems, none of which a method is told about."""
    rng = np.random.default_rng([seed, 1])

    def maybe(low: float, high: float) -> float:
        return float(rng.uniform(low, high)) if rng.random() < 0.35 else 0.0

    return World(
        effect=effect,
        markets=int(rng.integers(16, 41)),
        launch_markets=int(rng.integers(1, 7)),
        trend=maybe(-0.6, 0.6),
        wave=maybe(-1.5, 1.5),
        size_gap=maybe(-5, 5),
        dip=maybe(0.5, 1.5),
    )


@dataclass(frozen=True)
class AdoptionWorld:
    """A recipe for a feature that users opt in to. The outcome is sessions per week."""

    effect: float = 0.0
    users: int = 3_000
    logged: float = 0.7  # how strongly logged traits drive both adopting and the outcome
    hidden: float = 0.0  # the same for a stable trait nobody logged
    curved: float = 0.0  # a U-shaped link that straight-line models miss, growing over time
    new_need: float = 0.0  # a need that appears at launch and makes people adopt

    def draw(self, seed: int) -> Adoption:
        """One simulated launch. The same seed always gives the same data."""
        rng = np.random.default_rng(seed)
        n = self.users
        traits = rng.normal(0, 1, (n, 3))
        hidden, need = rng.normal(0, 1, (2, n))
        habit = traits @ np.array([1.0, 0.5, 0.0])
        bend = traits[:, 2] ** 2 - 1
        push = self.logged * habit + self.hidden * hidden + self.curved * bend
        adopted = rng.random(n) < expit(-0.5 + push + self.new_need * need)
        base = 8 + self.logged * habit + self.hidden * hidden
        y = np.column_stack([base + p * self.curved * bend for p in range(3)])
        y += rng.normal(0, 1.5, y.shape)
        y[:, -1] += self.effect * adopted + self.new_need * need
        return Adoption(y, adopted, traits)


ADOPTION_WORLDS: dict[str, AdoptionWorld] = {
    "logged": AdoptionWorld(),
    "hidden": AdoptionWorld(hidden=1.0),
    "curved": AdoptionWorld(curved=0.6),
    "new_need": AdoptionWorld(new_need=0.7),
}
