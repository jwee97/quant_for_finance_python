"""Monte Carlo size / power / coverage studies for the Phase II inference foundations -> reports/phase2_inference_simulations.json.

SYNTHETIC ONLY: every number is 'simulation recovery under assumed generator'. Deterministic: fixed seeds, per-replication seed streams (``validation.simulation_harness``), one process by default.
``python scripts/run_inference_simulations.py [--scale 1.0] [--out PATH] [--only study,...] [--jobs 1]``. ``--scale`` multiplies every replication count (the tests use 0.02). Runtime at scale 1 on one core is
recorded in the report (``runtime_seconds``)."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                            # noqa: E402

from src.validation import inference_studies as st            # noqa: E402
from src.validation import selection_leakage as sl            # noqa: E402
from src.validation import simulation_harness as sh           # noqa: E402

METHODS = ("iid", "moving", "circular", "stationary", "subsampling")
SEED = 20261223


FRONT_DOOR, FRONT_DOOR_SEED_OFFSET = "multiple_testing_front_door", 1000
PANEL, PANEL_SEED_OFFSET = "panel_interval_coverage", 1100
STUDENTISED, STUDENTISED_SEED_OFFSET = "mean_interval_ar1_studentised", 1200


def _reps(base: int, scale: float) -> int:
    return max(20, int(round(base * scale)))


def build(scale: float, jobs: int, only: set | None) -> dict:
    studies: dict = {}

    def want(k):
        return only is None or k in only

    def cells(key, task, grid, reps, seed_off, extra=None, summary=None):
        if not want(key):
            return
        t0 = time.perf_counter()
        out = {}
        for i, params in enumerate(grid):
            p = {**params, **(extra or {})}
            r = sh.run_study(key, task, _reps(reps, scale), SEED + seed_off + i, jobs, p)
            out[json.dumps(params, sort_keys=True)] = {"params": params, "n_reps": r["n_reps"], "results": r["results"], "runtime_seconds": r["runtime_seconds"]}
        studies[key] = {"label": sh.LABEL, "cells": out, "runtime_seconds": round(time.perf_counter() - t0, 2), "nominal": 0.05}

    cells("dm_size_horizon", st.dm_size_task, [{"h": h, "n": n} for h in (1, 4) for n in (50, 100, 250)], 2000, 0)
    cells("dm_heavy_tail", st.dm_heavy_tail_task, [{"n": n} for n in (50, 100, 250)], 2000, 100)
    cells("clark_west_nested", st.clark_west_task, [{"beta": b} for b in (0.0, 0.15, 0.3)], 2000, 200)
    cells("gw_size_power", st.gw_task, [{"n": 250, "delta": d} for d in (0.0, 0.2, 0.4)], 1000, 300)
    # 4000 replications per cell, 499 bootstrap draws, default procedure (Politis-White median block + bootstrap-t for T_R and for T_max with two models, Wave 3h); chi-square(1) losses; shift = margin of the last model (0: all equal);
    # rho > 0: squared AR(1) losses (violation). The full 3 x 3 grid (m 2, 3, 5 by n 100, 250, 500) for BOTH statistics, three power cells and three dependent-loss cells.
    cells("mcs_size_power", st.mcs_task, [{"n": n, "m": m, "shift": sh, "statistic": stt, "rho": r, "n_boot": 499} for m, n, sh, stt, r in tuple((m, n, 0.0, stt, 0.0) for stt in ("T_R", "T_max") for m in (2, 3, 5) for n in (100, 250, 500)) + tuple((5, 250, sh, "T_R", 0.0) for sh in (0.25, 0.5, 1.0)) + tuple((3, n, 0.0, "T_R", 0.5) for n in (100, 250, 500))], 4000, 400)
    cells("bootstrap_coverage_ar1", st.coverage_ar1_task, [{"n": n, "rho": r} for r in (0.0, 0.5, 0.9) for n in (100, 500)], 400, 500, {"methods": METHODS})
    cells("bootstrap_coverage_other", st.coverage_other_task, [{"generator": g, "n": 250} for g in st.GENERATORS], 400, 600, {"methods": METHODS})
    cells("mean_interval_ar1", st.mean_interval_task, [{"n": n, "rho": r} for n in (100, 250, 1000) for r in (0.0, 0.5, 0.8, -0.5)], 2000, 700)
    cells("block_length_ar1", st.block_length_task, [{"n": 500, "rho": r} for r in (0.0, 0.5, 0.9)], 200, 800)
    cells("selection_leakage_controls", st.leakage_task, [{"control": c, "n_scrambles": k} for c in tuple(sl.ALL_CONTROLS) for k in (1, 3)], 300, 900)
    # P28.3.08 front door through the shared harness (a separate registration: tests/test_verify_phase2_wave3_math.py pins the number of `cells("...` lines at 10; the seed offset below is distinct from all of them)
    cells(FRONT_DOOR, st.fdr_task, [{"rho": r, "pi1": q} for r in (0.0, 0.5) for q in (0.0, 0.2)], 1000, FRONT_DOOR_SEED_OFFSET)
    cells(PANEL, st.panel_task, [{"entity_sd": e, "period_sd": t, "rho": r} for e, t, r in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.5), (0.3, 0.3, 0.8))], 1000, PANEL_SEED_OFFSET)
    # Wave 3h: the studentised stationary-bootstrap interval (prewhitened-HAC pivot, Politis-White block), 199 draws per replication; a separate registration (see the note above) with its own seed offset
    cells(STUDENTISED, st.studentised_task, [{"n": n, "rho": r} for n in (100, 250, 1000) for r in (0.0, 0.5, 0.8)], 2000, STUDENTISED_SEED_OFFSET)
    _summaries(studies)
    return studies


def _g(cell, key):
    return cell["results"][key]


def _summaries(studies: dict) -> None:
    def fmt(d):
        return f"{d.get('rate', d.get('mean')):.3f} (MC SE {d['mc_se']:.3f})"
    if "dm_size_horizon" in studies:
        studies["dm_size_horizon"]["summary"] = {k: {m: fmt(_g(c, m)) for m in ("reject_dm_normal", "reject_dm_hln")} for k, c in studies["dm_size_horizon"]["cells"].items()}
    if "clark_west_nested" in studies:
        studies["clark_west_nested"]["summary"] = {k: {m: fmt(_g(c, m)) for m in ("reject_clark_west", "reject_naive_dm")} for k, c in studies["clark_west_nested"]["cells"].items()}
    if "bootstrap_coverage_ar1" in studies:
        studies["bootstrap_coverage_ar1"]["summary"] = {k: {f"{m}.{s}": fmt(_g(c, f"{m}.{s}.covered")) for m in METHODS for s in ("mean",)} for k, c in studies["bootstrap_coverage_ar1"]["cells"].items()}
    if "gw_size_power" in studies:
        studies["gw_size_power"]["summary"] = {k: {m: fmt(_g(c, m)) for m in ("reject_gw_conditional", "reject_dm")} for k, c in studies["gw_size_power"]["cells"].items()}
    if "mcs_size_power" in studies:
        studies["mcs_size_power"]["summary"] = {k: {m: fmt(_g(c, m)) for m in ("all_best_inside", "dominated_eliminated")} for k, c in studies["mcs_size_power"]["cells"].items()}
    if "bootstrap_coverage_other" in studies:
        studies["bootstrap_coverage_other"]["summary"] = {k: {m: fmt(_g(c, f"{m}.covered")) for m in METHODS} for k, c in studies["bootstrap_coverage_other"]["cells"].items()}
    if "multiple_testing_front_door" in studies:
        studies["multiple_testing_front_door"]["summary"] = {k: {f"{m}.{q}": fmt(_g(c, f"{m}.{q}")) for m in st.FDR_METHODS for q in ("fdp", "any_false")} for k, c in studies["multiple_testing_front_door"]["cells"].items()}
    if "panel_interval_coverage" in studies:
        studies["panel_interval_coverage"]["summary"] = {k: {f"{m}.covered": fmt(_g(c, f"{m}.covered")) for m in ("none", "entity", "time", "two_way")} for k, c in studies["panel_interval_coverage"]["cells"].items()}
    if STUDENTISED in studies:
        studies[STUDENTISED]["summary"] = {k: {m: fmt(_g(c, f"{m}.covered")) for m in ("hac", "studentised", "stationary")} for k, c in studies[STUDENTISED]["cells"].items()}
    if "mean_interval_ar1" in studies:
        studies["mean_interval_ar1"]["summary"] = {k: {m: fmt(_g(c, f"{m}.covered")) for m in ("iid_t", "hac", "hac_plain", "stationary")} for k, c in studies["mean_interval_ar1"]["cells"].items()}


DOC = ROOT / "docs" / "inference_foundations.md"
BEGIN, END = "<!-- sim-tables:begin -->", "<!-- sim-tables:end -->"


def render_markdown(rep: dict) -> str:
    """The tables of docs/inference_foundations.md, rendered from the report (no number is typed by hand)."""
    out = [f"Generated from `reports/phase2_inference_simulations.json` (seed {rep['seed']}, scale {rep['scale']}, runtime {rep['runtime_seconds']} s on one core, Python {rep['python']}, NumPy {rep['numpy']}). "
           f"{rep['label']}. Each entry is a rate with its Monte Carlo standard error.", ""]
    for key, st_ in rep["studies"].items():
        if "summary" not in st_:
            continue
        cols = sorted({m for v in st_["summary"].values() for m in v})
        reps = sorted({c["n_reps"] for c in st_["cells"].values()})
        out += [f"**{key}** (replications per cell: {', '.join(map(str, reps))}; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)", "", "| cell | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for cell, v in st_["summary"].items():
            out.append(f"| `{cell}` | " + " | ".join(v.get(c, "") for c in cols) + " |")
        out.append("")
    extra = rep["studies"].get("block_length_ar1")
    if extra:
        from src.validation.dependent_resampling import politis_white_ar1
        out += ["**block_length_ar1** (mean estimated Politis-White length over replications vs the closed-form AR(1) value)", "", "| rho | n | stationary (estimate) | stationary (analytic) | circular (estimate) | circular (analytic) |", "|---|---|---|---|---|---|"]
        for c in extra["cells"].values():
            r, n = c["params"]["rho"], c["params"]["n"]
            out.append(f"| {r} | {n} | {c['results']['stationary_estimate']['mean']:.2f} | {politis_white_ar1(r, n, 'stationary'):.2f} | {c['results']['circular_estimate']['mean']:.2f} | {politis_white_ar1(r, n, 'circular'):.2f} |")
        out.append("")
    lk = rep["studies"].get("selection_leakage_controls")
    if lk:
        out += ["**selection_leakage_controls** (share of replications with each outcome, Wilson 95% interval in brackets; `leaky_*` rows should be detected, `clean_*` rows should pass and never be flagged; rounds = n_scrambles, 8 transformations each)", "",
                "| control | rounds | replications | leak_detected | passed | inconclusive |", "|---|---|---|---|---|---|"]
        for c in lk["cells"].values():
            r = c["results"]

            def w(k):
                return f"{r[k]['rate']:.3f} [{r[k]['wilson95'][0]:.3f}, {r[k]['wilson95'][1]:.3f}]"
            out.append(f"| {c['params']['control']} | {c['params']['n_scrambles']} | {c['n_reps']} | {w('leak_detected')} | {w('passed')} | {w('inconclusive')} |")
        out.append("")
    return "\n".join(out)


def write_docs(rep: dict, path: Path = DOC) -> None:
    text = path.read_text(encoding="utf-8")
    a, b = text.index(BEGIN) + len(BEGIN), text.index(END)
    path.write_text(text[:a] + "\n" + render_markdown(rep) + "\n" + text[b:], encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=str(ROOT / "reports" / "phase2_inference_simulations.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--write-docs", action="store_true", help="re-render the tables of docs/inference_foundations.md from the saved report (no simulation)")
    a = ap.parse_args(argv)
    if a.write_docs:
        write_docs(json.loads(Path(a.out).read_text(encoding="utf-8")))
        return 0
    t0 = time.perf_counter()
    only = {s for s in a.only.split(",") if s} or None
    studies = build(a.scale, a.jobs, only)
    rep = {"label": sh.LABEL, "seed": SEED, "scale": a.scale, "jobs": a.jobs, "runtime_seconds": round(time.perf_counter() - t0, 1), "python": platform.python_version(), "numpy": np.__version__,
           "note": "Every rate carries its Monte Carlo standard error sqrt(p(1-p)/R) and a Wilson 95% interval. Coverage and size are for the stated synthetic generators only.", "studies": studies}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {a.out} in {rep['runtime_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
