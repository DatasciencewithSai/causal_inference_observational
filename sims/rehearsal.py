"""Score every method, and the rehearsal that picks between them, on launches with a known answer.

Writes sims/rehearsal.json and demo/data.js. Needs the `ml` extra. About 50 minutes on two cores.
Tuning used seeds 900,000 and up. These runs use different seeds.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats

from causal import USER_METHODS, Verdict, analyze, analyze_adoption, diff_in_diff
from causal.adoption import double_ml
from causal.panel import Panel
from causal.worlds import ADOPTION_WORLDS, WORLDS, surprise

RUNS = 300
EXAMPLES = 4
EFFECTS = (0.0, 1.0)
ALL_USER_METHODS = {**USER_METHODS, "double_ml": double_ml}

Call = tuple[float, float, float] | None  # effect, interval low, interval high; None: no answer


def answer(v: Verdict) -> Call:
    return None if v.status == "no answer" else (v.effect, v.ci_low, v.ci_high)


def textbook_did(panel: Panel) -> Call:
    """Difference-in-differences as usually run: market-clustered errors and a normal cutoff."""
    n, days = panel.y.shape
    after = np.tile(np.arange(days) >= panel.launch, n)
    markets = np.repeat(np.arange(n), days)
    r = diff_in_diff(panel.y.ravel(), np.repeat(panel.launched, days), after, clusters=markets)
    return r.att, r.ci_low, r.ci_high


def panel_run(job: tuple[str, float, int]) -> tuple[Verdict, dict[str, Call]]:
    world, effect, seed = job
    recipe = (
        surprise(seed, effect) if world == "surprise" else replace(WORLDS[world], effect=effect)
    )
    return compare(recipe.draw(seed))


def compare(panel: Panel) -> tuple[Verdict, dict[str, Call]]:
    """The rehearsal's answer, next to what each method says when used on its own."""
    v = analyze(panel)
    crit = stats.t.ppf(0.975, (~panel.launched).sum() - 1)
    calls: dict[str, Call] = {"rehearsal": answer(v), "textbook_did": textbook_did(panel)}
    # The usual alternative: pick one method, and judge it against other markets on the launch date
    placebo = {r.method: crit * np.sqrt((r.others[:, 0] ** 2).mean()) for r in v.rehearsals}
    for r in v.rehearsals:
        half = placebo[r.method]
        calls[r.method] = (r.effect, r.effect - half, r.effect + half)
    # What blending adds: use only the most accurate method that passed
    passed = [r for r in v.rehearsals if r.passed]
    top = min(passed, key=lambda r: r.error) if passed else None
    half = crit * top.error if top else 0
    calls["pick_one"] = (top.effect, top.effect - half, top.effect + half) if top else None
    # What rejecting adds: choose the most accurate method elsewhere, without checking these markets
    best = min(v.rehearsals, key=lambda r: (r.others**2).mean())
    calls["no_rejecting"] = calls[best.method]
    return v, calls


def user_run(job: tuple[str, float, int]) -> tuple[Verdict, dict[str, Call]]:
    world, effect, seed = job
    warnings.filterwarnings("ignore")
    data = replace(ADOPTION_WORLDS[world], effect=effect).draw(seed)
    v = analyze_adoption(data, ALL_USER_METHODS)
    calls: dict[str, Call] = {"rehearsal": answer(v)}
    for r in v.rehearsals:
        _, se = ALL_USER_METHODS[r.method](data)
        calls[r.method] = (r.effect, r.effect - 1.96 * se, r.effect + 1.96 * se)
    return v, calls


def lifted(calls: dict[str, Call], by: float) -> dict[str, Call]:
    """The same calls with a real effect added. Exact for launches: every method is additive."""
    return {m: None if c is None else tuple(x + by for x in c) for m, c in calls.items()}


def rate(flags: list[bool]) -> dict | None:
    if not flags:
        return None
    ci = stats.binomtest(sum(flags), len(flags)).proportion_ci(0.95)
    return {"rate": round(sum(flags) / len(flags), 3), "ci95": [round(float(c), 3) for c in ci]}


def score(calls: list[Call], truth: float) -> dict:
    """A wrong call is a clear effect when there is none, or in the wrong direction."""
    given = [c for c in calls if c is not None]
    says = [int(lo > 0) - int(hi < 0) for _, lo, hi in given]  # +1 up, -1 down, 0 unclear
    out = {
        "answered": rate([c is not None for c in calls]),
        "covers_truth": rate([lo <= truth <= hi for _, lo, hi in given]),
        "says_effect": rate([s != 0 for s in says] + [False] * (len(calls) - len(given))),
        "wrong_call": rate(
            [s != 0 and s != np.sign(truth) for s in says] + [False] * (len(calls) - len(given))
        ),
    }
    if given:
        errors = np.array([e - truth for e, _, _ in given])
        out["average_error"] = round(float(errors.mean()), 3)
        out["typical_miss"] = round(float(np.sqrt((errors**2).mean())), 3)
    return out


def example(world: str, seed: int, v: Verdict, truth: float) -> dict:
    """One run, small enough to draw on the demo page."""

    def tidy(x):
        return np.round(np.asarray(x, dtype=float), 2).tolist()

    out = {
        "seed": seed,
        "truth": truth,
        "status": v.status,
        "answer": None if not v.weights else tidy([v.effect, v.ci_low, v.ci_high]),
        "methods": [
            {
                "name": r.method,
                "effect": tidy(r.effect),
                "others": tidy(r.others.ravel()),
                "own": tidy(r.own),
                "weight": tidy(v.weights.get(r.method, 0)),
                "passed": bool(r.passed),
            }
            for r in v.rehearsals
        ],
    }
    if world in WORLDS or world == "surprise":
        recipe = (
            surprise(seed, truth) if world == "surprise" else replace(WORLDS[world], effect=truth)
        )
        panel = recipe.draw(seed)
        out |= {
            "launch": panel.launch,
            "launch_markets": tidy(panel.launch_mean),
            "others": tidy(panel.others.mean(axis=0)),
        }
    return out


def main(runs: int) -> None:
    out: dict = {"runs": runs, "launch": {}, "opt_in": {}}
    examples: dict = {}
    tracks = (
        ("launch", [*WORLDS, "surprise"], panel_run),
        ("opt_in", [*ADOPTION_WORLDS], user_run),
    )
    with ProcessPoolExecutor() as pool:
        for track, worlds, run in tracks:
            for i, world in enumerate(worlds):
                out[track][world] = {}
                no_effect: list = []
                for effect in EFFECTS:
                    seeds = [10_000 * (i + 1) + k for k in range(runs)]
                    jobs = [(world, effect, s) for s in seeds]
                    if effect and track == "launch" and world != "leak":
                        results = [(v, lifted(calls, effect)) for v, calls in no_effect]
                        for k, redrawn in enumerate(pool.map(run, jobs[:EXAMPLES])):
                            results[k] = redrawn
                    else:
                        results = list(pool.map(run, jobs, chunksize=4))
                    if not effect:
                        no_effect = results
                    names = results[0][1]
                    out[track][world][f"effect_{effect:g}"] = {
                        "scores": {m: score([c[m] for _, c in results], effect) for m in names},
                        "leading": dict(
                            Counter(next(iter(v.weights), "no answer") for v, _ in results)
                        ),
                        "passed": {
                            r.method: rate([v.rehearsals[j].passed for v, _ in results])
                            for j, r in enumerate(results[0][0].rehearsals)
                        },
                    }
                    examples.setdefault(world, {})[f"{effect:g}"] = [
                        example(world, s, v, effect)
                        for s, (v, _) in list(zip(seeds, results, strict=True))[:EXAMPLES]
                    ]
                    print(
                        world,
                        effect,
                        out[track][world][f"effect_{effect:g}"]["scores"]["rehearsal"],
                        flush=True,
                    )
    here = Path(__file__).parent
    (here / "rehearsal.json").write_text(json.dumps(out, indent=1) + "\n")
    data = json.dumps({"scores": out, "examples": examples}, separators=(",", ":"))
    (here.parent / "demo").mkdir(exist_ok=True)
    (here.parent / "demo" / "data.js").write_text(f"window.REHEARSAL = {data};\n")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else RUNS)
