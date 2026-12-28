"""Test the rehearsal on real data where the right answer is known.

1. Job training (LaLonde 1986; Dehejia and Wahba 1999): a randomized trial gives the answer. Swap
   its control group for people from national surveys, and see if the rehearsal still gets there.
2. Uber pickups across New York City: pretend some zones launched something. Nothing launched, so
   the true effect is zero, while the trends, dips and noise are real. The 2015 results showed that
   picking one method fails in fast-growing zones. The 2014 data was first used after the fix.

Writes sims/real_data.json and demo/real.js. Needs the `ml` and `real` extras.
About 10 minutes on two cores.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import urllib.request
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rehearsal import ALL_USER_METHODS, answer, compare, lifted, rate, score

from causal import Adoption, Panel, Verdict, analyze_adoption

HERE = Path(__file__).parent
JOBS_URL = "https://raw.githubusercontent.com/xuyiqing/lalonde/main/data/lalonde.RData"
JOBS_SHA256 = "253b6f3c6d5e230b9a8a6f5568f3d0d6592fc6a3af0b837f15d54689dd9ccba8"
TRAITS = ["age", "education", "black", "hispanic", "married", "nodegree"]
EARNINGS = ["re74", "re75", "re78"]

ZONES, LAUNCHED, BEFORE, AFTER = 24, 4, 70, 14  # the same shape as the simulated launches
RUNS = 300
LIFT = float(np.log(1.1))  # a real effect of +10%, on the log scale
FILES = {2014: "uber_cells_2014.csv", 2015: "uber_zones_2015.csv"}
PLACED = ("random", "growing", "dipped", "biggest")


def job_training() -> dict:
    import pyreadr

    raw = urllib.request.urlopen(JOBS_URL, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != JOBS_SHA256:
        raise RuntimeError("the job training data has changed since these results were written")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "lalonde.RData"
        file.write_bytes(raw)
        tables = pyreadr.read_r(str(file))

    out = {}
    for name, table in (("trial", "ldw"), ("cps", "ldw_cps"), ("psid", "ldw_psid")):
        d = tables[table]
        data = Adoption(d[EARNINGS].to_numpy(), d["treat"].to_numpy(), d[TRAITS].to_numpy())
        v = analyze_adoption(data, ALL_USER_METHODS)
        out[name] = {
            "people": len(d),
            "trained": int(d["treat"].sum()),
            "status": v.status,
            "weights": {m: round(share, 3) for m, share in v.weights.items()},
            "answer": None if not v.weights else [round(x) for x in answer(v)],
            "methods": {
                r.method: {
                    "effect": round(r.effect),
                    "before_training": round(float(r.own[0])),
                    "p_value": round(r.p_value, 3),
                    "passed": bool(r.passed),
                }
                for r in v.rehearsals
            },
        }
    return out


def pickups(year: int) -> np.ndarray:
    """Log pickups, shape (markets, days)."""
    with open(HERE.parent / "data" / FILES[year]) as f:
        rows = list(csv.reader(f))[1:]
    return np.log(np.array([[float(x) for x in row[1:]] for row in rows])).T


def pretend_launch(year: int, placed: str, seed: int) -> Panel:
    """Draw zones and a date, then choose launch zones the way a team might. Nothing launched."""
    rng = np.random.default_rng([seed, 7])
    y = pickups(year)
    start = int(rng.integers(0, y.shape[1] - BEFORE - AFTER + 1))
    y = y[rng.permutation(len(y))[:ZONES], start : start + BEFORE + AFTER]
    before = y[:, :BEFORE]
    rank = {
        "random": np.arange(ZONES),
        "growing": -np.polyfit(np.arange(BEFORE), before.T, 1)[0],
        "dipped": before[:, -7:].mean(axis=1) - before[:, :-7].mean(axis=1),
        "biggest": -before.mean(axis=1),
    }[placed]
    launched = np.zeros(ZONES, dtype=bool)
    launched[np.argsort(rank)[:LAUNCHED]] = True
    return Panel(y, launched, BEFORE)


def zone_run(job: tuple[int, str, int]) -> tuple[Verdict, dict]:
    return compare(pretend_launch(*job))


def uber(pool: ProcessPoolExecutor, year: int) -> dict:
    out = {}
    for placed in PLACED:
        results = list(pool.map(zone_run, [(year, placed, s) for s in range(RUNS)], chunksize=4))
        names = results[0][1]
        nothing = {m: [c[m] for _, c in results] for m in names}
        lift = {m: [lifted(c, LIFT)[m] for _, c in results] for m in names}
        out[placed] = {
            "no_effect": {m: score(c, 0.0) for m, c in nothing.items()},
            "lift_10_percent": {m: score(c, LIFT) for m, c in lift.items()},
            "leading": dict(Counter(next(iter(v.weights), "no answer") for v, _ in results)),
            "passed": {
                r.method: rate([v.rehearsals[j].passed for v, _ in results])
                for j, r in enumerate(results[0][0].rehearsals)
            },
        }
        print(year, placed, out[placed]["no_effect"]["rehearsal"], flush=True)
    return out


def for_demo(results: dict) -> str:
    """The few numbers the demo page shows."""

    def found(r: dict, method: str) -> float:
        lift = r["lift_10_percent"][method]
        return round(lift["says_effect"]["rate"] - lift["wrong_call"]["rate"], 3)

    shown = ("rehearsal", "textbook_did", "synthetic_did")
    small = {
        "runs": results["runs"],
        "jobs": results["job_training"],
        "uber": {
            placed: {
                "false_claims": {m: r["no_effect"][m]["wrong_call"]["rate"] for m in shown},
                "found_lift": {m: found(r, m) for m in shown},
            }
            for placed, r in results["uber"]["2014"].items()
        },
    }
    return f"window.REAL = {json.dumps(small, separators=(',', ':'))};\n"


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    with ProcessPoolExecutor() as pool:
        results = {
            "runs": RUNS,
            "job_training": job_training(),
            "uber": {str(year): uber(pool, year) for year in FILES},
        }
    (HERE / "real_data.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE.parent / "demo" / "real.js").write_text(for_demo(results))
