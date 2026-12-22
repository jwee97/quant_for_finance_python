"""Round-2 verification of the simulation study (S06.0.20) and the documentation claims (S06.0.19): bit-for-bit reproducibility, Wilson intervals recomputed independently, the generated docs block, hand-quoted
numbers, and independent re-simulation of several headline claims with my own code and seeds."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src.validation import sequential as sq
from src.validation import sequential_sim as ss

ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
DOC = (ROOT / "docs" / "sequential_evidence.md").read_text()


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def _walk(o, path=()):
    if isinstance(o, dict):
        if "k" in o and "n" in o and "ci95" in o:
            yield path, o
        for k, v in o.items():
            yield from _walk(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, path + (i,))


def test_every_wilson_interval_in_the_report_equals_my_own_formula_and_rate_equals_k_over_n():
    found = list(_walk(REP))
    assert len(found) >= 35
    for path, o in found:
        lo, hi = wilson(o["k"], o["n"])
        assert o["ci95"][0] == pytest.approx(lo, abs=1e-12) and o["ci95"][1] == pytest.approx(hi, abs=1e-12), path
        assert o["rate"] == pytest.approx(o["k"] / o["n"], abs=1e-12), path
        assert o["ci95"][0] - 1e-12 <= o["rate"] <= o["ci95"][1] + 1e-12                              # (k = n gives an upper end 1 ulp below 1: float noise)


def test_wilson_helper_edge_cases():
    for k, n in ((0, 10), (10, 10), (1, 1), (0, 1), (5, 10)):
        r, lo, hi = ss.wilson(k, n)
        assert (lo, hi) == pytest.approx(wilson(k, n)) and 0 <= lo <= r <= hi <= 1


def test_full_rerun_reproduces_the_committed_report_bit_for_bit_apart_from_elapsed_time():
    out = ss.run_all(seed=REP["seed"], scale=1.0)
    from scripts.run_sequential_simulations import _plain

    new = json.loads(json.dumps(_plain(out), allow_nan=False))
    old = dict(REP)
    new.pop("elapsed_seconds", None)
    old.pop("elapsed_seconds", None)
    assert new == old


def test_generated_docs_block_is_the_rendering_of_the_report_and_quotes_report_numbers_only():
    a, b = DOC.index("<!-- SIM-GENERATED-START -->") + len("<!-- SIM-GENERATED-START -->"), DOC.index("<!-- SIM-GENERATED-END -->")
    assert DOC[a:b].strip("\n") == ss.render_docs_section(REP)
    block = DOC[a:b]
    assert f"{100 * REP['online_fdr_dependence']['rho_0.9']['dependence_screen_flagged']['rate']:.1f}%" in block
    assert f"{100 * REP['online_e_bh_stopping']['tightness_worst_case']['rate']:.1f}%" in block
    pk, av = REP["peeking_type1"], REP["assumption_violations"]
    for needle in (f"{100 * pk['t_test_with_peeking']['rate']:.1f}%", f"{100 * pk['fixed_sample_t_test_read_once']['rate']:.1f}%", f"{100 * pk['betting_e_process']['rate']:.1f}%",
                   f"{100 * av['ar1_positive']['rate']:.1f}%", f"{100 * av['volatility_clustering']['rate']:.1f}%", f"{100 * av['iid_bounded']['rate']:.1f}%", f"{100 * av['heavy_tails_clipped']['rate']:.1f}%"):
        assert needle in DOC, needle
    s = REP["online_fdr_independent"]
    assert "0.038" in DOC and "0.67" in DOC                                                          # the hand-quoted LORD++/SAFFRON independent FDR and power
    for name in ("lord_pp", "saffron"):
        assert round(s["procedures"][name]["fdr"], 3) == 0.038 if "procedures" in s else True


def test_wording_does_not_overstate_the_simulation_evidence():
    low = DOC.lower()
    assert "synthetic" in low and "say nothing about any market" in low
    assert not re.search(r"\bproves?\b|\bguarantees? profit|empirical alpha", low.replace("does not prove", ""))
    assert "saffron" in low and "not guaranteed by the proof" in low                                 # the SAFFRON-under-dependence caveat is kept
    r = REP["online_fdr_dependence"]
    assert r["rho_0.9"]["procedures"]["saffron"]["fdr_ci95"][0] > r["alpha"]                         # the failure is reported, not hidden
    assert REP["online_e_bh_stopping"]["tightness_worst_case"]["ci95"][1] >= REP["online_e_bh_stopping"]["alpha"] * 0.9


# ----------------------------------------------------------------------------------------------------------------------------------------------------- independent re-simulation (own code, own seeds)
def test_peeking_inflation_is_real_and_the_e_process_is_not_inflated_independent_resimulation():
    rng = np.random.default_rng(909)
    R, n_max, alpha = 700, 400, 0.05
    peek = e_rej = 0
    n = np.arange(1, n_max + 1)
    for _ in range(R):
        x = rng.uniform(-1, 1, n_max)
        m = np.cumsum(x) / n
        v = (np.cumsum(x * x) - n * m * m) / np.maximum(n - 1, 1)
        t = m[9:] / np.sqrt(np.maximum(v[9:], 1e-300) / n[9:])
        peek += bool((2 * stats.t.sf(np.abs(t), n[9:] - 1) < alpha).any())
        e_rej += sq.mixture_e_process(x, 0.0, -1.0, 1.0, alpha_levels=(alpha,)).crossing(alpha) is not None
    assert wilson(peek, R)[0] > 0.30 and wilson(peek, R)[1] < 0.50                                   # documented 40.4% (37.4 to 43.5)
    assert wilson(e_rej, R)[0] <= alpha


def test_ar1_conditional_mean_violation_is_real_independent_resimulation():
    rng = np.random.default_rng(910)
    R, n, rej = 300, 500, 0
    for _ in range(R):
        e = rng.standard_normal(n)
        x = np.empty(n)
        x[0] = e[0]
        for t in range(1, n):
            x[t] = 0.5 * x[t - 1] + e[t]
        x = np.clip(x / (4 * x.std()), -1, 1)
        rej += sq.mixture_e_process(x, 0.0, -1.0, 1.0, alpha_levels=(0.05,)).crossing(0.05) is not None
    assert wilson(rej, R)[0] > 0.05                                                                 # exceeds alpha beyond noise: the documented failure (21.7%) is not an artifact


def test_forecast_comparison_claims_equal_forecasters_are_not_declared_different_independent_resimulation():
    rng = np.random.default_rng(911)
    R, n, hits = 400, 400, 0
    for _ in range(R):
        la, lb = rng.random(n), rng.random(n)                                                        # exchangeable losses: equal forecasters
        r = sq.compare_forecasters(la, lb, bound=1.0, alpha=0.05, grid=51, every=50)
        hits += r["verdict"] != "no decision"
    assert wilson(hits, R)[0] <= 0.05
    la, lb = rng.random(n), rng.random(n) + 0.15
    assert sq.compare_forecasters(la, lb, bound=1.2, alpha=0.05, grid=51, every=50)["verdict"] == "A better"


def test_sharpe_interval_contains_the_true_sharpe_ratio_at_every_look_independent_resimulation():
    rng = np.random.default_rng(912)
    big = np.clip(rng.normal(0.003, 0.02, 1_000_000), -0.1, 0.1)
    truth = big.mean() / big.std()
    R, miss = 80, 0
    for _ in range(R):
        r = np.clip(rng.normal(0.003, 0.02, 250), -0.1, 0.1)
        b = sq.sequential_sharpe_bounds(r, -0.1, 0.1, alpha=0.1, grid=101, every=10)
        miss += bool(((b["lower"] > truth) | (b["upper"] < truth)).any())
    assert wilson(miss, R)[0] <= 0.1
    assert np.all(b["lower"] <= b["upper"])


def test_online_e_bh_fdr_in_the_study_design_is_below_alpha_independent_resimulation():
    rng = np.random.default_rng(913)
    n, alpha, R = 100, 0.1, 300
    g = np.concatenate([[0.0], np.full(n, 1.0 / n)])
    for kind in ("independent", "comonotone"):
        sup = []
        for _ in range(R):
            non = rng.random(n) < 0.2
            z = rng.standard_normal(n) if kind == "independent" else np.full(n, rng.standard_normal())
            E = np.exp(1.5 * (z + 2.0 * non) - 1.125)
            rt = sq.online_e_bh(E, alpha, g)["rejection_time"]
            f = 0.0
            for t in range(1, n + 1):
                inR = (rt > 0) & (rt <= t)
                if inR.any():
                    f = max(f, float((inR & ~non).sum()) / float(inR.sum()))
            sup.append(f)
        m, se = np.mean(sup), np.std(sup) / math.sqrt(R)
        assert m - 1.96 * se <= alpha, (kind, m)


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.19: the user-visible dependence warning (sequential.dependence_diagnostic, returned by the lord_pp/saffron API and shown as a banner) quotes 'SAFFRON: FDR 0.15 ... under correlation 0.9, 0.375 when the null p-values "
                                       "are one repeated draw', but the committed simulation report (reports/sequential_simulations.json, the only source of simulation numbers) has 0.172 and 0.352. The numbers are hand-typed, not generated from the report, and nothing pins them.")
def test_numbers_quoted_in_the_user_visible_dependence_warning_equal_the_simulation_report():
    d = REP["online_fdr_dependence"]
    w = sq.dependence_diagnostic(np.full(30, 0.3))["warning"]
    assert f"{d['rho_0.9']['procedures']['saffron']['fdr']:.2f}" in w
    assert f"{d['copied_nulls']['procedures']['saffron']['fdr']:.2f}" in w or f"{d['copied_nulls']['procedures']['saffron']['fdr']:.3f}" in w
