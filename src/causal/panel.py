"""The data every launch method reads: one number per market per day."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Panel:
    """Outcomes for markets (rows) over days (columns), some launched on day `launch`.

    y: outcome, shape (markets, days). Column `launch` is the first day with the change.
    launched: True for each market that got the change. All launch on the same day.
    """

    y: np.ndarray
    launched: np.ndarray
    launch: int

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=float)
        launched = np.asarray(self.launched)
        if y.ndim != 2 or launched.shape != (len(y),):
            raise ValueError("y must be markets x days, with one launched flag per market")
        if not np.isfinite(y).all():
            raise ValueError("y must not contain missing or infinite values")
        if not np.isin(launched, (0, 1)).all():
            raise ValueError("launched must be True/False or 0/1")
        launched = launched.astype(bool)
        if not launched.any() or (~launched).sum() < 2:
            raise ValueError("need at least one launch market and two comparison markets")
        if not 2 <= self.launch < y.shape[1]:
            raise ValueError("need at least two days before launch and one after")
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "launched", launched)

    @property
    def before(self) -> slice:
        return slice(0, self.launch)

    @property
    def after(self) -> slice:
        return slice(self.launch, None)

    @property
    def days_after(self) -> int:
        return self.y.shape[1] - self.launch

    @property
    def launch_mean(self) -> np.ndarray:
        """Average of the launch markets, per day."""
        return self.y[self.launched].mean(axis=0)

    @property
    def others(self) -> np.ndarray:
        """The comparison markets, shape (markets, days)."""
        return self.y[~self.launched]

    def pretend(self, markets: Sequence[int], launch: int) -> Panel:
        """A panel with no launch in it, where `markets` are treated as if they launched.

        Real launch markets are dropped unless they are the pretend ones. Days after the pretend
        window are dropped too, so a method sees only what it would have seen at the time.
        """
        end = launch + self.days_after
        chosen = np.zeros(len(self.y), dtype=bool)
        chosen[np.asarray(markets)] = True
        if (chosen & self.launched).any() and end > self.launch:
            raise ValueError("launch markets can only pretend before their real launch")
        keep = chosen | ~self.launched
        return Panel(self.y[keep, :end], chosen[keep], launch)
