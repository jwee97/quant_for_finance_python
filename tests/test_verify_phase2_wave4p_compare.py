"""Independent verification (Wave 4 verifier) of P29.1.03 comparison report: DM-HLN re-derived by hand, Holm by hand, evidence hash reuse, search-size declaration, size (null experiment) and power at
larger replication counts than the implementer's, and the retrospective-study protocol-before-results chain. SYNTHETIC data (plus git history for the chain check). Strict xfail pins fail today."""
from __future__ import annotations

import math
import pathlib
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.forecast import evaluate as ev
from src.forecast.registry import METHODS
from src.research.ts_forecast import comparison_report, evaluate_fair
from src.validation import dm_tests as dm
from src.webapp.tsresearch_api import simulate

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RW = type(METHODS["random_walk"])


def wilson(k, n, z=2.576):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


def fair_from(L, names=None, horizon=1):
    m = L.shape[1]
    names = names or ["random_walk"] + [f"c{i}" for i in range(m - 1)]
    return {"models": names, "candidates": names[1:], "loss": L, "horizon": horizon, "identity": {"hash": "x"}, "status": {"tier": "formal"}, "evidence_class": "synthetic"}


# ------------------------------------------------------------------------------------------------------------------------------- hand derivations
def hand_dm_hln_less(a, b, h):
    d = a - b
    n = len(d)
    db = d.mean()
    g = [np.sum((d[k:] - db) * (d[:n - k] - db)) / n for k in range(h)]
    V = g[0] + 2 * sum(g[1:])
    stat = db / math.sqrt(V / n)
    f = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat * f, float(stats.t.cdf(stat * f, n - 1)), f


@pytest.mark.parametrize("h,step,horizon", [(1, 10, 5), (3, 10, 21), (2, 10, 12)])
def test_report_dm_statistic_and_p_equal_a_hand_derived_hln_dm(h, step, horizon):
    rng = np.random.default_rng(5)
    n = 120
    base = np.abs(rng.standard_normal(n + 3)) + 1
    ma = lambda x: np.convolve(x, np.ones(h) / h, "valid")[:n] if h > 1 else x[:n]
    L = np.column_stack([ma(base) + 0.2 * rng.standard_normal(n), ma(base) * 0.93 + 0.2 * rng.standard_normal(n)])
    rep = comparison_report(fair_from(L, horizon=horizon), step=step, n_boot=49)
    c = rep["comparisons"][0]
    stat, p, f = hand_dm_hln_less(L[:, 1], L[:, 0], h)
    assert rep["dm_effective_horizon"] == h and c["hln_factor"] == pytest.approx(f, rel=1e-12)
    assert c["dm_statistic"] == pytest.approx(stat, rel=1e-8) and c["dm_p_one_sided"] == pytest.approx(p, rel=1e-8)
    assert c["skill"] == pytest.approx(1 - L[:, 1].mean() / L[:, 0].mean(), rel=1e-12)


def test_holm_adjustment_matches_the_textbook_stepdown_over_all_model_vs_benchmark_tests():
    rng = np.random.default_rng(6)
    n = 150
    base = np.abs(rng.standard_normal(n)) + 1
    L = np.column_stack([base] + [base * s + 0.2 * rng.standard_normal(n) for s in (0.95, 1.0, 1.05, 0.9)])
    rep = comparison_report(fair_from(L), step=1, n_boot=49)
    p = np.array([c["dm_p_one_sided"] for c in rep["comparisons"]])
    order = np.argsort(p)
    m, run, hand = len(p), 0.0, np.empty(len(p))
    for rk, i in enumerate(order):
        run = max(run, (m - rk) * p[i])
        hand[i] = min(1.0, run)
    assert np.allclose([c["dm_p_holm"] for c in rep["comparisons"]], hand, rtol=1e-12)
    assert all(c["beats_benchmark_holm_5pct"] == (c["dm_p_holm"] < 0.05 and c["skill"] > 0) for c in rep["comparisons"])


def test_gw_and_mcs_are_present_and_mcs_drops_a_clearly_worse_model_and_keeps_equal_ones():
    rng = np.random.default_rng(7)
    n = 300
    base = np.abs(rng.standard_normal(n)) + 1
    L = np.column_stack([base + 0.1 * rng.standard_normal(n), base + 0.1 * rng.standard_normal(n), base + 0.1 * rng.standard_normal(n), base * 1.5 + 0.1 * rng.standard_normal(n)])
    rep = comparison_report(fair_from(L, ["random_walk", "a", "b", "bad"]), step=1, n_boot=199)
    assert "bad" not in rep["model_confidence_set"]["members"] and {"random_walk", "a", "b"} <= set(rep["model_confidence_set"]["members"])
    assert all(np.isfinite(c["gw_p"]) for c in rep["comparisons"])
    eq = comparison_report(fair_from(L[:, :3], ["random_walk", "a", "b"]), step=1, n_boot=199)
    assert set(eq["model_confidence_set"]["members"]) == {"random_walk", "a", "b"}


def test_report_uses_the_protocol_identity_hash_and_it_is_recomputable_from_the_spec():
    from src.benchmarks import policy as bp
    h = simulate("random_walk", 1000, 2)
    fair = evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, horizon=5, n_origins=30, step=10, n_paths=100, baselines=ev.default_baselines())
    rep = comparison_report(fair, step=10, n_boot=49)
    assert rep["evidence_hash"] == fair["identity"]["hash"] == bp.identity_hash(fair["identity"]["spec"])
    assert rep["status"] == fair["status"] and rep["status"]["promotion_eligible"] is False


def test_report_states_models_compared_candidates_and_search_size_and_refuses_understating_the_candidates():
    h = simulate("random_walk", 1000, 2)
    fair = evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]}, horizon=5, n_origins=30, step=10, n_paths=100, baselines=ev.default_baselines())
    rep = comparison_report(fair, step=10, n_boot=49)
    assert rep["models_compared"] == 6 and rep["candidates_compared"] == 2 and rep["search_size"] == 2 and len(rep["comparisons"]) == 5
    assert comparison_report(fair, step=10, n_boot=49, search_size=500)["search_size"] == 500
    with pytest.raises(dm.InferenceError):
        comparison_report(fair, step=10, n_boot=49, search_size=1)


@pytest.mark.xfail(strict=True, reason="DEFECT D7: search_size is only checked against the number of CANDIDATES, but the report DM-tests and Holm-adjusts every non-benchmark model (here 5 hypotheses incl. baselines), "
                                       "so the declared search can be smaller than the number of hypotheses actually tested (default search_size=2 while 5 p-values are produced; the retrospective run declares 32 "
                                       "while each run tests 7 models: 4 assets x 2 metrics x 7 = 56). The declared search size is also never used in any correction.")
def test_search_size_cannot_be_smaller_than_the_number_of_hypotheses_actually_tested():
    h = simulate("random_walk", 1000, 2)
    fair = evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]}, horizon=5, n_origins=30, step=10, n_paths=100, baselines=ev.default_baselines())
    rep = comparison_report(fair, step=10, n_boot=49)
    assert rep["search_size"] >= len(rep["comparisons"])


@pytest.mark.xfail(strict=True, reason="DEFECT D8 (substantive): skill = 1 - L_model/L_benchmark and beats_benchmark_holm_5pct = (p_holm < 0.05 and skill > 0) assume POSITIVE losses. QLIKE (log v + y^2/v) is "
                                       "negative at return scale (mean about -7), so a model with LOWER loss gets NEGATIVE skill and the 'beats benchmark' flag can never be True for the pre-declared QLIKE metric; "
                                       "any narrative that reads skill or the flag for QLIKE runs is inverted or empty.")
def test_skill_and_beats_flag_have_the_right_sign_for_negative_valued_losses_such_as_qlike():
    rng = np.random.default_rng(0)
    n = 200
    base = -7.0 + 0.3 * rng.standard_normal(n)
    L = np.column_stack([base, base - 0.5 + 0.1 * rng.standard_normal(n)])                    # model is clearly BETTER (lower loss)
    c = comparison_report(fair_from(L), step=1, n_boot=19)["comparisons"][0]
    assert c["dm_p_holm"] < 0.01 and c["mean_loss"] < c["mean_loss_benchmark"]               # inference is right (differences)
    assert c["skill"] > 0 and c["beats_benchmark_holm_5pct"] is True


def test_dm_p_values_themselves_are_unaffected_by_the_loss_sign():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(200) * 0.3
    L1 = np.column_stack([base, base - 0.5 + 0.1 * rng.standard_normal(200)])
    c_pos = comparison_report(fair_from(L1 + 20.0), step=1, n_boot=19)["comparisons"][0]
    c_neg = comparison_report(fair_from(L1 - 20.0), step=1, n_boot=19)["comparisons"][0]
    assert c_pos["dm_p_one_sided"] == pytest.approx(c_neg["dm_p_one_sided"], rel=1e-9) and c_pos["skill"] > 0 and c_neg["skill"] < 0      # the sign of skill flips with the sign of the level


def test_unknown_benchmark_and_too_few_origins_refused():
    rng = np.random.default_rng(1)
    L = np.abs(rng.standard_normal((200, 3))) + 1
    with pytest.raises(dm.InferenceError):
        comparison_report(fair_from(L), benchmark="nope", step=1)
    with pytest.raises(dm.InferenceError):
        comparison_report(fair_from(L[:15]), step=1)


# ------------------------------------------------------------------------------------------------------------------------------- size (null) and power
def _loss_null(R, n, seed0, m=3, dep=0):
    rej = 0
    for s in range(R):
        r = np.random.default_rng(seed0 + s)
        cols = []
        for _ in range(m + 1):
            x = np.abs(r.standard_normal(n + dep)) + 1
            cols.append((np.convolve(x, np.ones(dep + 1) / (dep + 1), "valid") if dep else x)[:n])
        rep = comparison_report(fair_from(np.column_stack(cols), horizon=1 + 10 * dep if dep else 1), step=10 if dep else 1, n_boot=19)
        rej += any(c["dm_p_holm"] < 0.05 for c in rep["comparisons"])
    return rej


def test_null_experiment_familywise_holm_rejection_3_candidates_1500_replications_n200():
    """Measured while verifying: 2000 reps, n=200: 0.0535 (95% Wilson 0.0445-0.0642); n=60: 0.0445. The implementer's 300-rep figure of 0.063 was within Monte-Carlo error."""
    R = 1500
    rej = _loss_null(R, 200, 0)
    lo, hi = wilson(rej, R)
    assert lo <= 0.05 <= hi + 0.005 and rej / R < 0.07, (rej / R, lo, hi)


def test_null_experiment_overlapping_origins_is_nominal_at_100_origins_and_mildly_oversized_at_40():
    r100 = _loss_null(1000, 100, 70000, dep=2) / 1000
    assert r100 < 0.07, r100                                              # measured 0.049 at 2000 reps
    r40 = _loss_null(1000, 40, 90000, dep=2) / 1000
    assert 0.04 < r40 < 0.09, r40                                         # measured 0.0625 at 2000 reps: HAC-DM-HLN with 40 origins and h_eff=3 is slightly oversized (documented, not a failure of the null)


def test_end_to_end_null_three_copies_of_the_random_walk_through_the_real_protocol():
    """Candidates are 3 name-distinct instances of the benchmark model: every candidate loss differs from the benchmark only by Monte-Carlo noise. Measured 1000 reps: 0.021 (random walk DGP, h=5), 0.032 (GARCH DGP)."""
    R, rej = 300, 0
    for s in range(R):
        h = simulate("random_walk", 1000, s)
        fair = evaluate_fair(h, {f"c{i}": RW() for i in range(3)}, horizon=5, n_origins=40, step=10, n_paths=100, seed=s, baselines=ev.default_baselines())
        rep = comparison_report(fair, step=10, n_boot=19)
        rej += any(c["dm_p_holm"] < 0.05 for c in rep["comparisons"])
    assert rej / R < 0.07, rej / R


def test_power_loss_level_ten_percent_better_model_is_found_more_than_80_percent():
    R, rej = 300, 0
    for s in range(R):
        r = np.random.default_rng(3000 + s)
        base = np.abs(r.standard_normal(200)) + 1
        L = np.column_stack([base, base * 0.9 + 0.1 * r.standard_normal(200)])
        rej += comparison_report(fair_from(L), step=1, n_boot=19)["comparisons"][0]["beats_benchmark_holm_5pct"]
    assert rej / R > 0.8


def test_power_end_to_end_on_a_regime_dgp_power_is_low_with_40_origins():
    """DGP with persistent volatility regimes (0.5% / 2% daily). RiskMetrics should beat the constant-spread random walk. Finding (measured, 60 reps, QLIKE, 40 origins, Holm over 5 tests): the mean
    loss is lower in only about 60% of replications and the Holm-adjusted rejection rate is LOW (about 0.05) because the squared-return proxy makes QLIKE noisy and Holm also covers the 4 baselines.
    The protocol is conservative, not powerful, at 40 origins; the API default is 40."""
    R, better, hit = 40, 0, 0
    for s in range(R):
        h = simulate("regimes", 1400, s)
        fair = evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, horizon=5, n_origins=40, step=10, n_paths=100, seed=s, baselines=ev.default_baselines(), primary_metric="qlike")
        rep = comparison_report(fair, step=10, n_boot=19)
        c = [c for c in rep["comparisons"] if c["model"] == "riskmetrics"][0]
        better += c["mean_loss"] < c["mean_loss_benchmark"]
        hit += c["dm_p_holm"] < 0.05
    assert better / R >= 0.5 and hit / R < 0.4, (better / R, hit / R)


# ------------------------------------------------------------------------------------------------------------------------------- retrospective chain
def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_retrospective_protocol_was_committed_before_the_script_and_results_and_was_not_edited_after():
    try:
        proto = _git("log", "--format=%H %ct", "--", "docs/phase_ii/ts_retrospective_protocol.md").splitlines()
        script = _git("log", "--format=%H %ct", "--diff-filter=A", "--", "scripts/run_ts_retrospective.py").splitlines()
        res = _git("log", "--format=%H %ct", "--diff-filter=A", "--", "docs/phase_ii/ts_retrospective_results.md").splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history unavailable")
    if not proto or not script or not res:
        pytest.skip("shallow history")
    assert len(proto) == 1, "the protocol was edited after its first commit"
    p_hash, p_t = proto[0].split()
    s_hash, s_t = script[-1].split()
    r_hash, r_t = res[-1].split()
    assert int(p_t) <= int(s_t) and int(p_t) <= int(r_t)
    assert subprocess.run(["git", "merge-base", "--is-ancestor", p_hash, r_hash], cwd=ROOT).returncode == 0


def test_retrospective_protocol_text_declares_design_and_search_before_results():
    t = (ROOT / "docs/phase_ii/ts_retrospective_protocol.md").read_text(encoding="utf-8")
    for needle in ("written BEFORE any result", "SPY, TLT, GLD, EEM", "Horizon 5 days", "120 origins", "32", "no outperformance threshold".lower()):
        assert needle.lower() in t.lower(), needle
    assert "ridge_ar" not in t        # characterisation: the protocol names only three baselines but default_baselines() has four, so each run Holm-adjusts 7 (not 6) tests
