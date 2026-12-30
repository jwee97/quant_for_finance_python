#!/usr/bin/env python
"""Seeded, simulated studies behind docs/research_architecture.md: writes reports/research_architecture_studies.json.

    python scripts/run_research_architecture_studies.py [--seed 2026]

Everything here is SIMULATED (synthetic prices, hand-built rate books): it shows that the mechanisms work and how large the effects they guard against can be on a constructed market; it is not evidence about
any real market. The same seed gives the same file.
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research import integrity as it
from src.research import units as un
from src.research import universe_pit as up  # noqa: E402


def survivorship_study(seed: int, n_names: int = 200, n_years: int = 10, delist_hazard: float = 0.04) -> dict:
    """A constructed market of independent stocks with the SAME drift. A fraction fails each year (a failing stock loses 60% in its last year). The average annual return of today's survivors overstates the
    return of the universe that existed at the start by an amount we can compute exactly because we generated the data."""
    rng = np.random.default_rng(seed)
    days = 252
    idx = pd.bdate_range("2010-01-04", periods=n_years * days)
    mu, sig = 0.0003, 0.015
    R = pd.DataFrame(rng.normal(mu, sig, (len(idx), n_names)), index=idx, columns=[f"S{i:03d}" for i in range(n_names)])
    u = up.PitUniverse("sim")
    u.declare_coverage(idx[0], "complete")
    for c in R.columns:
        u.record(c, "add", idx[0])
    alive = pd.DataFrame(True, index=idx, columns=R.columns)
    for y in range(n_years):
        for c in R.columns:
            if alive[c].iloc[y * days] and rng.random() < delist_hazard:
                d = y * days + int(rng.integers(60, days))
                R.iloc[d - 60:d, R.columns.get_loc(c)] = rng.normal(-0.6 / 60 * 1.0, sig, 60)         # a 60-day slide before failing
                alive.iloc[d:, R.columns.get_loc(c)] = False
                u.record(c, "delist", idx[d])
    R = R.where(alive)
    surv = R.columns[alive.iloc[-1]]
    ann = lambda df: float(((1 + df.mean(axis=1)).prod() ** (1 / n_years)) - 1)                    # equal-weight, daily rebalanced, annualised
    full_eligible, rep = u.eligible(idx, list(R.columns), strict=True)
    full = ann(R.where(full_eligible))
    survivors_only = ann(R[surv])
    return {"n_names": n_names, "n_survivors": int(len(surv)), "universe_with_history_annual_return": full, "survivors_only_annual_return": survivors_only, "survivorship_overstatement": survivors_only - full,
            "history_complete": bool(rep["complete_for_all_dates"]), "label": "simulated: delistings and the 60-day slide are generated, the size of the bias depends on those assumptions"}


def fx_study(seed: int, n: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    b = un.FxRateBook("USD")
    ccys = ["EUR", "JPY", "GBP", "CHF"]
    for c, r0 in zip(ccys, (1.1, 0.0067, 1.27, 1.12)):
        for k in range(10):
            b.add(c, pd.Timestamp("2024-01-01") + pd.Timedelta(days=k), r0 * float(np.exp(rng.normal(0, 0.005))), pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=k, hours=17))      # an explicit zone: a zone-less clock time is refused by the strict gate
    pol = un.StalePolicy("carry_forward")
    worst_rt, worst_rec = 0.0, 0.0
    for _ in range(n):
        at = pd.Timestamp("2024-01-02 18:00", tz="UTC") + pd.Timedelta(hours=float(rng.uniform(0, 160)))
        m = un.Money(float(rng.uniform(-1e9, 1e9)), str(rng.choice(ccys)))
        worst_rt = max(worst_rt, un.roundtrip_error(b, m, str(rng.choice(ccys + ["USD"])), at, pol))
    for _ in range(200):
        pos = [un.Position(f"P{i}", float(rng.normal(0, 1e3)), float(rng.uniform(1, 500)), str(rng.choice(ccys + ["USD"])), float(rng.choice([1, 10, 50]))) for i in range(int(rng.integers(2, 12)))]
        v = un.value_portfolio(pos, b, pd.Timestamp("2024-01-05 12:00", tz="UTC"), pol)
        worst_rec = max(worst_rec, v["reconciliation"]["relative_difference"])
    return {"conversions": n, "worst_relative_roundtrip_error": worst_rt, "valuations": 200, "worst_relative_reconciliation_difference": worst_rec, "label": "simulated rates"}


def run(seed: int = 2026) -> dict:
    ctrl = it.controls()
    return {"seed": seed, "label": "all simulated",
            "controls": {"n": len(ctrl), "planted": sum(1 for r in ctrl if not r["expect_pass"]), "planted_caught": sum(1 for r in ctrl if not r["expect_pass"] and not r["passed"]),
                         "clean": sum(1 for r in ctrl if r["expect_pass"]), "clean_passed": sum(1 for r in ctrl if r["expect_pass"] and r["passed"])},
            "survivorship": survivorship_study(seed), "fx": fx_study(seed)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    out = run(ap.parse_args().seed)
    p = ROOT / "reports" / "research_architecture_studies.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
