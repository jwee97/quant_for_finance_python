"""Independent verification of MASTER_SPEC S13.0.22-.26 (deterioration monitoring, multiple-testing-adjusted discovery, prospective ledger, promotion and retirement, comparative dashboard).

Independent references: the exact average run length of a one-sided normal CUSUM from the integral equation (Nystrom / Gauss-Legendre), statsmodels multipletests, an explicit e-BH, explicit family-wise error
simulations with Wilson intervals, and hand-built ledger scenarios on a simulated clock."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.alphalab import dashboard as dbd
from src.alphalab import discover as dv
from src.alphalab import lifecycle as lc
from src.alphalab import monitor as mo
from src.alphalab import signal_eval as se
from src.alphalab.world import simulate_alpha_world
from src.models.regression import cross_sectional_ic
from src.validation import sequential as sq


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.22 monitoring
def exact_arl(k: float, h: float, shift: float = 0.0, n: int = 120) -> float:
    """ARL of S_t = max(0, S_{t-1} - z_t - k), alarm when S_t > h, z ~ N(-shift, 1): L(x) = 1 + L(0) P(S' = 0 | x) + int_0^h L(y) f(y | x) dy, solved with Gauss-Legendre (Nystrom)."""
    nodes, wts = np.polynomial.legendre.leggauss(n)
    y = 0.5 * h * (nodes + 1)
    w = 0.5 * h * wts
    x = np.concatenate([[0.0], y])
    a = norm.cdf(-(x - k) - shift)                                              # P(z >= x - k) = P(S' = 0)
    kern = norm.pdf(x[:, None] - k - y[None, :] + shift) * w[None, :]            # density of S' at y given x: z = x - k - y
    A = np.eye(n + 1) - np.column_stack([a, kern])
    return float(np.linalg.solve(A, np.ones(n + 1))[0])


def test_the_exact_arl_solver_agrees_with_a_brute_force_simulation_before_it_is_used_as_the_reference():
    rng = np.random.default_rng(0)
    for k, h in ((0.5, 3.0), (0.5, 4.0)):
        rl = []
        for _ in range(4000):
            s, t = 0.0, 0
            while s <= h and t < 20000:
                t += 1
                s = max(0.0, s - rng.standard_normal() - k)
            rl.append(t)
        assert np.mean(rl) == pytest.approx(exact_arl(k, h), rel=0.06)
    # the textbook value for k = 0.5, h = 5 in-control (Montgomery / Siegmund tables): about 930
    assert exact_arl(0.5, 5.0) == pytest.approx(930, rel=0.02)


def test_cusum_path_matches_the_recursion_and_known_special_cases():
    z = np.array([0.0, -1.0, -2.0, 3.0, -0.5, 0.2])
    want, s = [], 0.0
    for v in z:
        s = max(0.0, s - v - 0.5)
        want.append(s)
    assert np.allclose(mo.cusum_path(z, 0.5), want)
    assert (mo.cusum_path(np.ones(10), 0.5) == 0).all()                          # increases of the mean never accumulate
    assert mo.cusum_path(-np.ones(4), 0.5)[-1] == pytest.approx(4 * 0.5)


def test_calibrated_threshold_gives_the_target_in_control_arl_according_to_the_exact_integral_equation_and_siegmunds_approximation_is_within_a_few_percent():
    for arl0 in (150, 500):
        cal = mo.calibrate_h(0.5, arl0, n_sim=4000, seed=3)
        exact = exact_arl(0.5, cal["h"])
        assert exact == pytest.approx(arl0, rel=0.08), (arl0, cal["h"], exact)                  # simulation se is 1/sqrt(4000) = 1.6%
        assert cal["arl0_simulated"] == pytest.approx(arl0, rel=0.03)
        # the approximation, judged against the EXACT value at the same threshold
        assert mo.siegmund_arl(0.5, cal["h"]) == pytest.approx(exact, rel=0.10)
        assert cal["siegmund_arl0"] == mo.siegmund_arl(0.5, cal["h"])
    for k, h in ((0.25, 5.0), (1.0, 2.5)):
        assert mo.siegmund_arl(k, h) == pytest.approx(exact_arl(k, h), rel=0.12), (k, h)


def test_the_cusum_detection_delay_matches_the_exact_out_of_control_arl_after_a_one_sigma_drop():
    h = mo.calibrate_h(0.5, 500, n_sim=2000, seed=4)["h"]
    exact_delay = exact_arl(0.5, h, shift=1.0)
    delays, early = [], 0
    for k in range(120):
        rng = np.random.default_rng(1000 + k)
        x = 0.04 + 0.12 * rng.standard_normal(1100)
        x[600:] -= 0.12                                                          # a drop of exactly one sd of the IC, at monitored date 350 (burn-in 250)
        ic = pd.Series(x, index=pd.bdate_range("2012-01-02", periods=1100))
        a = mo.monitor_ic(ic, 250, 1.0, h=h)["cusum"]["alarm_index"]
        if a is None or a < 350:
            early += 1
        else:
            delays.append(a - 350)
    assert 0.35 <= early / 120 <= 0.75                                           # P(false alarm in 350 dates) = 1 - exp(-350/500) = 0.50 for ARL0 500, a little more with an estimated reference
    assert np.mean(delays) == pytest.approx(exact_delay, rel=0.25), (np.mean(delays), exact_delay)


def test_false_alarm_rates_follow_the_run_length_laws_and_the_e_detector_respects_p_alarm_le_alpha_n():
    n_mon, reps = 400, 120
    cus = edt = 0
    for k in range(reps):
        ic = pd.Series(0.04 + 0.12 * np.random.default_rng(5000 + k).standard_normal(250 + n_mon), index=pd.bdate_range("2012-01-02", periods=250 + n_mon))
        m = mo.monitor_ic(ic, 250, 1.0, arl0=400, alpha=0.0005, n_sim=400, seed=1)
        cus += m["cusum"]["alarm_index"] is not None
        edt += m["e_detector"]["alarm_index"] is not None
    nominal = 1 - np.exp(-n_mon / 400)                                           # about 0.63 for a geometric run length (ARL0 is large)
    lo, hi = dv.wilson(cus, reps)
    assert lo <= nominal * 1.15 and hi >= nominal * 0.7, (cus, reps)             # reference mean and sd are ESTIMATED from 250 ICs, which makes false alarms a little more frequent than nominal
    assert dv.wilson(edt, reps)[0] <= 0.0005 * n_mon + 0.0                      # P(alarm by n) <= alpha n = 0.2: the Wilson lower bound must not exceed it
    assert edt / reps <= 0.30


def test_monitor_ic_uses_only_the_burn_in_for_its_reference_and_is_point_in_time():
    rng = np.random.default_rng(6)
    x = pd.Series(0.04 + 0.12 * rng.standard_normal(700), index=pd.bdate_range("2012-01-02", periods=700))
    a = mo.monitor_ic(x, 250, 1.0, h=4.0)
    assert a["reference"]["mean"] == pytest.approx(x.iloc[:250].mean(), abs=1e-14)
    assert a["reference"]["sd"] == pytest.approx(x.iloc[:250].std(ddof=1), abs=1e-14)
    z = (x.iloc[250:].to_numpy() - x.iloc[:250].mean()) / x.iloc[:250].std(ddof=1)
    np.testing.assert_allclose(a["cusum"]["path"].to_numpy(), mo.cusum_path(z, 0.5), atol=1e-12)
    cut = 500
    y = x.copy()
    y.iloc[cut + 1:] = -1.0 + 0.5 * rng.standard_normal(len(y) - cut - 1)           # a dramatic collapse after the cut
    b = mo.monitor_ic(y, 250, 1.0, h=4.0)
    n_before = cut + 1 - 250
    pd.testing.assert_series_equal(a["cusum"]["path"].iloc[:n_before], b["cusum"]["path"].iloc[:n_before], check_exact=True)
    pd.testing.assert_series_equal(a["e_detector"]["statistic"].iloc[:n_before], b["e_detector"]["statistic"].iloc[:n_before], check_exact=True)
    assert b["cusum"]["alarm_index"] is not None and b["cusum"]["alarm_index"] >= n_before - 1 or a["cusum"]["alarm_index"] is not None
    # thinning: with horizon-thin 5 only every 5th IC is monitored
    t5 = mo.monitor_ic(x, 100, 1.0, thin=5, h=4.0)
    assert t5["n_monitored"] == len(x.iloc[::5]) - 100
    with pytest.raises(ValueError):
        mo.monitor_ic(x.iloc[:200], 250)
    with pytest.raises(ValueError):
        mo.monitor_ic(pd.Series(np.ones(400)), 250)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.23 discovery
def test_holm_bh_by_adjustments_equal_statsmodels_exactly_and_e_bh_equals_an_explicit_implementation():
    rng = np.random.default_rng(1)
    for m in (2, 7, 30, 61):
        p = np.sort(rng.random(m) ** 3)
        rng.shuffle(p)
        for ours, method in ((dv._holm(p), "holm"), (dv._bh(p), "fdr_bh"), (dv._bh(p, by=True), "fdr_by")):
            ref = multipletests(p, method=method)[1]
            np.testing.assert_allclose(ours, ref, atol=1e-12, err_msg=f"{method} m={m}")
    for _ in range(200):
        m = int(rng.integers(2, 40))
        e = np.exp(rng.normal(0, 2.5, m))
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        order = np.argsort(-e)
        kstar = max([k for k in range(1, m + 1) if e[order[k - 1]] >= m / (alpha * k)] or [0])
        want = np.zeros(m, bool)
        want[order[:kstar]] = True
        assert (sq.e_bh(e, alpha)["rejected"] == want).all()


def test_discover_table_matches_independent_ic_series_hac_t_and_the_family_wise_counts_and_effective_tests():
    sig, fwd = dv.null_family(12, 40, 300, 0.05, 2, 3)
    d = dv.discover(sig, fwd, 1, 0.05, reality_check=False)
    t = d["table"]
    ics = pd.DataFrame({k: [stats.spearmanr(v.iloc[i], fwd.iloc[i])[0] for i in range(300)] for k, v in sig.items()})
    for k in sig:
        x = ics[k].to_numpy()
        assert t.loc[k, "mean_ic"] == pytest.approx(x.mean(), abs=1e-12)
        tt = x.mean() / (x.std(ddof=0) / np.sqrt(300))                           # horizon 1: no HAC lags
        assert t.loc[k, "t"] == pytest.approx(tt, rel=1e-9)
        assert t.loc[k, "p_two_sided"] == pytest.approx(2 * norm.sf(abs(tt)), rel=1e-9)
    p = t["p_two_sided"].to_numpy()
    np.testing.assert_allclose(t["p_holm"], multipletests(p, method="holm")[1], atol=1e-12)
    np.testing.assert_allclose(t["q_bh"], multipletests(p, method="fdr_bh")[1], atol=1e-12)
    np.testing.assert_allclose(t["p_bonferroni"], np.minimum(p * 12, 1), atol=1e-14)
    C = ics.corr().to_numpy()
    ev = np.linalg.eigvalsh(C)
    assert d["effective_tests"] == pytest.approx(ev.sum() ** 2 / (ev ** 2).sum(), rel=1e-9)
    assert d["counts"]["rejected_holm"] == int((t["p_holm"] < 0.05).sum())
    assert (t["p_holm"] >= t["p_two_sided"] - 1e-15).all() and (t["q_bh"] <= t["p_holm"] + 1e-12).all()      # Holm is stricter than BH
    assert d["table"].index[0] == t["p_two_sided"].idxmin()
    with pytest.raises(ValueError):
        dv.discover({"a": sig["sig_000"]}, fwd)


def test_e_values_are_valid_under_the_null_mean_below_one_and_a_small_tail_and_grow_for_a_real_signal():
    rng = np.random.default_rng(2)
    es = []
    for _ in range(1500):
        x = np.clip(0.12 * rng.standard_normal(150), -0.5, 0.5)
        up = sq.mixture_e_process(x, 0.0, -0.5, 0.5, side="greater", clip=True).e[-1]
        dn = sq.mixture_e_process(x, 0.0, -0.5, 0.5, side="less", clip=True).e[-1]
        es.append(0.5 * (up + dn))
    es = np.array(es)
    assert es.mean() < 1.0 + 3 * es.std() / np.sqrt(len(es))                      # E[e] <= 1 under the null (it is a supermartingale)
    assert (es >= 20).mean() <= 0.05 + 0.02                                       # Markov: P(e >= 1/alpha) <= alpha
    x = np.clip(0.04 + 0.12 * rng.standard_normal(600), -0.5, 0.5)
    assert 0.5 * (sq.mixture_e_process(x, 0.0, -0.5, 0.5, side="greater", clip=True).e[-1] + sq.mixture_e_process(x, 0.0, -0.5, 0.5, side="less", clip=True).e[-1]) > 20


def test_error_control_on_thirty_null_signals_unadjusted_fwer_is_above_sixty_percent_and_holm_and_bonferroni_do_not_exceed_five_percent():
    reps = 150
    res = dv.simulate_discovery(30, 0, 0.0, 50, 250, reps, 0.05, 2026)
    p = res["procedures"]
    assert res["unadjusted_fwer_theory"] == pytest.approx(1 - 0.95 ** 30, abs=1e-12)
    assert p["unadjusted_significant"]["fwer"] > 0.6
    for name in ("rejected_holm", "rejected_bonferroni", "rejected_by"):
        k = round(p[name]["fwer"] * reps)
        assert dv.wilson(k, reps)[0] <= 0.05, name                                  # not significantly above the level
    assert dv.wilson(round(p["rejected_ebh"]["fwer"] * reps), reps)[0] <= 0.05
    # the claim in the tracker evidence, 'Holm's Wilson interval is below 5%', is not what a 0.05-level procedure shows: the interval around a rate near 5% contains 5% (a 5.0% rate with n = 150 has [2.5, 9.9])
    lo, hi = p["rejected_holm"]["fwer_ci95"]
    assert lo < 0.05 < hi or hi < 0.05


def test_false_discovery_control_bh_by_ebh_and_the_documented_power_ordering_with_real_signals():
    reps = 120
    res = dv.simulate_discovery(30, 5, 0.04, 50, 250, reps, 0.05, 11)
    p = res["procedures"]
    for name in ("rejected_bh", "rejected_by", "rejected_ebh", "rejected_holm"):
        assert p[name]["mean_fdp"] <= 0.05 + 0.025, name                           # FDR (mean FDP) <= alpha m0/m <= alpha, with Monte Carlo slack
    assert p["unadjusted_significant"]["mean_fdp"] > 0.1                           # the naive search is mostly false discoveries among its hits
    assert p["rejected_ebh"]["power"] <= p["rejected_bh"]["power"] + 1e-12         # e-BH is conservative relative to BH
    assert p["rejected_holm"]["power"] <= p["rejected_bh"]["power"] + 0.02
    assert p["rejected_bh"]["power"] > 0.5
    assert p["rejected_bh"]["fwer"] > p["rejected_holm"]["fwer"]                  # BH controls the rate, not the chance of any false discovery


def test_discovery_on_a_family_with_a_duplicated_signal_counts_the_effective_number_of_tests_below_k():
    sig, fwd = dv.null_family(10, 40, 300, 0.0, 0, 5)
    sig2 = dict(sig)
    for i in range(5):
        sig2[f"copy_{i}"] = sig["sig_000"] * (1 + 0.001 * i)
    d = dv.discover(sig2, fwd, 1, 0.05, reality_check=False)
    assert d["effective_tests"] < 12.0 < 15.0
    d_ind = dv.discover(sig, fwd, 1, 0.05, reality_check=False)
    assert d_ind["effective_tests"] > 8.5


def test_reality_check_rejects_a_family_with_a_real_signal_and_is_not_liberal_under_the_null():
    sig, fwd = dv.null_family(20, 50, 300, 0.06, 1, 4)
    d = dv.discover(sig, fwd, 1, 0.05, reality_check=True, n_boot=300)
    assert d["reality_check"]["p_value"] < 0.05 and d["reality_check"]["best"] == "sig_000"
    rej, reps = 0, 40
    for k in range(reps):
        s0, f0 = dv.null_family(20, 40, 250, 0.0, 0, 700 + k)
        rej += dv.discover(s0, f0, 1, 0.05, reality_check=True, n_boot=200)["reality_check"]["p_value"] < 0.05
    assert dv.wilson(rej, reps)[0] <= 0.05 + 0.02, rej


def test_discovery_is_point_in_time_per_signal_library_and_ics():
    rng = np.random.default_rng(7)
    px = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * rng.standard_normal((700, 12)), axis=0)), index=pd.bdate_range("2014-01-01", periods=700), columns=[f"A{i}" for i in range(12)])
    lib = dv.signal_library(px)
    cut = 500
    px2 = px.copy()
    px2.iloc[cut + 1:] = px2.iloc[cut + 1:] * rng.uniform(0.2, 5, px2.iloc[cut + 1:].shape)
    lib2 = dv.signal_library(px2)
    for k in lib:
        pd.testing.assert_frame_equal(lib[k].iloc[: cut + 1], lib2[k].iloc[: cut + 1], check_exact=True)


def test_signal_library_definitions_match_explicit_formulas():
    rng = np.random.default_rng(8)
    px = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * rng.standard_normal((400, 5)), axis=0)), index=pd.bdate_range("2014-01-01", periods=400), columns=list("abcde"))
    lib = dv.signal_library(px)
    t = 300
    assert np.allclose(lib["mom_126"].iloc[t], px.iloc[t - 21] / px.iloc[t - 126] - 1)
    assert np.allclose(lib["rev_5"].iloc[t], -(px.iloc[t] / px.iloc[t - 5] - 1))
    r = px.pct_change()
    assert np.allclose(lib["lowvol_63"].iloc[t], -r.iloc[t - 62: t + 1].std())
    assert np.allclose(lib["trend_100"].iloc[t], px.iloc[t] / px.iloc[t - 99: t + 1].mean() - 1)
    assert np.allclose(lib["high_252"].iloc[t], px.iloc[t] / px.iloc[t - 251: t + 1].max())


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.25 promotion and retirement
GOOD = {"n_dates": 800, "t_hac": 3.6, "adjusted_pass": True, "ic_stability": 0.8, "incremental_share": 0.7, "marginal_t": 3.0, "breakeven_bps": 20.0, "turnover_per_year": 20.0}


def test_research_promotion_requires_every_criterion_missing_evidence_fails_and_thresholds_are_inclusive():
    out = lc.evaluate_stage("research", GOOD, lc.Policy(), 5.0)
    assert out["decision"] == "promote" and out["to_stage"] == "candidate" and len(out["checks"]) == 8
    for key in GOOD:
        ev = {k: v for k, v in GOOD.items() if k != key}
        o = lc.evaluate_stage("research", ev, lc.Policy(), 5.0)
        assert o["decision"] == "hold", key
        assert any(c["status"] == "missing" for c in o["checks"]), key
    # inclusive thresholds: exactly at the threshold passes, a hair below fails
    assert lc.evaluate_stage("research", {**GOOD, "t_hac": 3.0}, lc.Policy(), 5.0)["decision"] == "promote"
    assert lc.evaluate_stage("research", {**GOOD, "t_hac": 2.999999}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("research", {**GOOD, "t_hac": -3.5}, lc.Policy(), 5.0)["decision"] == "promote"        # the sign of an IC is not a criterion; its |t| is
    assert lc.evaluate_stage("research", {**GOOD, "breakeven_bps": 10.0}, lc.Policy(), 5.0)["decision"] == "promote"   # exactly cost_margin x assumed cost
    assert lc.evaluate_stage("research", {**GOOD, "breakeven_bps": 9.99}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("research", {**GOOD, "turnover_per_year": 60.0}, lc.Policy(), 5.0)["decision"] == "promote"
    assert lc.evaluate_stage("research", {**GOOD, "turnover_per_year": 60.01}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("research", {**GOOD, "adjusted_pass": False}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("research", {**GOOD, "t_hac": float("nan")}, lc.Policy(), 5.0)["decision"] == "hold"        # NaN is missing evidence
    # a switched-off criterion (None) is not checked
    off = lc.Policy(min_marginal_t=None, max_turnover_per_year=None)
    ev = {k: v for k, v in GOOD.items() if k not in ("marginal_t", "turnover_per_year")}
    assert lc.evaluate_stage("research", ev, off, 5.0)["decision"] == "promote"


def test_candidate_and_paper_stages_need_prospective_evidence_signoff_and_capacity_and_a_retirement_trigger_overrides_everything():
    cand = {"prospective_decisions": 30, "prospective_e": 20.0, "decay_alarms": 0, "marginal_t": 2.5, "breakeven_bps": 20.0}
    assert lc.evaluate_stage("candidate", cand, lc.Policy(), 5.0)["decision"] == "promote"
    assert lc.evaluate_stage("candidate", {**cand, "prospective_decisions": 29}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("candidate", {**cand, "prospective_e": 19.99}, lc.Policy(), 5.0)["decision"] == "hold"
    paper = {"prospective_decisions": 60, "prospective_e": 25.0, "decay_alarms": 0, "capacity": 5e8, "owner_signoff": True, "marginal_t": 2.5, "breakeven_bps": 20.0}
    assert lc.evaluate_stage("paper", paper, lc.Policy(), 5.0, 1e8)["decision"] == "promote"
    assert lc.evaluate_stage("paper", {k: v for k, v in paper.items() if k != "owner_signoff"}, lc.Policy(), 5.0, 1e8)["decision"] == "hold"
    assert lc.evaluate_stage("paper", {**paper, "owner_signoff": False}, lc.Policy(), 5.0, 1e8)["decision"] == "hold"
    assert lc.evaluate_stage("paper", {**paper, "capacity": 1.9e8}, lc.Policy(), 5.0, 1e8)["decision"] == "retire" or lc.evaluate_stage("paper", {**paper, "capacity": 1.9e8}, lc.Policy(), 5.0, 1e8)["decision"] == "hold"
    # retirement triggers: each fires on its own and overrides an otherwise perfect record
    for key, val, trig in (("decay_alarms", 1, "deterioration_alarm"), ("marginal_t", 0.5, "redundant"), ("breakeven_bps", 5.0, "uneconomic"), ("prospective_e_against", 25.0, "prospective_evidence_against")):
        o = lc.evaluate_stage("paper", {**paper, key: val}, lc.Policy(), 5.0, 1e8)
        assert o["decision"] == "retire" and o["to_stage"] == "retired" and any(t["trigger"] == trig and t["fired"] for t in o["triggers"]), key
    o = lc.evaluate_stage("paper", {**paper, "capacity": 5e7}, lc.Policy(), 5.0, 1e8)
    assert o["decision"] == "retire" and any(t["trigger"] == "capacity" and t["fired"] for t in o["triggers"])
    # missing evidence never retires (retirement needs positive evidence) and the research stage has no triggers
    assert lc.evaluate_stage("candidate", {}, lc.Policy(), 5.0)["decision"] == "hold"
    assert lc.evaluate_stage("research", {**GOOD, "decay_alarms": 5}, lc.Policy(), 5.0)["decision"] == "promote"
    assert lc.evaluate_stage("retired", GOOD)["decision"] == "hold" and lc.evaluate_stage("retired", GOOD)["to_stage"] == "retired"
    live = lc.evaluate_stage("live", {"decay_alarms": 1})
    assert live["decision"] == "retire"
    with pytest.raises(ValueError):
        lc.evaluate_stage("nirvana", {})


def test_record_hash_is_deterministic_and_changes_with_the_evidence_the_policy_and_the_stage():
    a = lc.evaluate_stage("research", GOOD, lc.Policy(), 5.0)
    b = lc.evaluate_stage("research", dict(reversed(list(GOOD.items()))), lc.Policy(), 5.0)
    assert a["hash"] == b["hash"]
    assert a["hash"] != lc.evaluate_stage("research", {**GOOD, "t_hac": 3.7}, lc.Policy(), 5.0)["hash"]
    assert a["hash"] != lc.evaluate_stage("research", GOOD, lc.Policy(min_abs_t=2.5), 5.0)["hash"]
    assert a["hash"] != lc.evaluate_stage("candidate", GOOD, lc.Policy(), 5.0)["hash"]
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        lc.Policy().min_dates = 1                                                # type: ignore[misc]


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.25, minor): the decision record's hash covers policy, evidence and stage but NOT the assumed cost or the planned capital, although both change the decision (break-even margin, "
                                       "capacity criterion and trigger). Two different decisions on the same evidence share one hash, defeating 'a later reader can see exactly what was decided on what'.")
def test_the_record_hash_covers_the_assumed_cost_and_the_planned_capital_that_change_the_decision():
    cheap = lc.evaluate_stage("research", GOOD, lc.Policy(), 5.0)
    dear = lc.evaluate_stage("research", GOOD, lc.Policy(), 15.0)                  # at 15 bp the break-even margin (30 bp needed) fails
    assert cheap["decision"] != dear["decision"]
    assert cheap["hash"] != dear["hash"]


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.24 prospective ledger
def _ledger(tmp_path):
    from src.ml import registry as rg

    return rg.Registry(tmp_path / "ml")


def _world(n_days=140, strength=0.3):
    w = simulate_alpha_world(40, n_days, (strength,), (0.3,), seed=5)
    return w["signals"]["signal_0"], w["prices"]


def _commit(reg, sig, d, now, name="x", horizon=1, model_created=True, **kw):
    ts = sig.index[d]
    mc = ts - pd.Timedelta(days=5) if model_created is True else model_created
    return lc.commit_signal(reg, name, "1", ts, sig.loc[ts], horizon, model_created=mc, now=now.timestamp() if hasattr(now, "timestamp") else now, **kw)


def test_ledger_only_counts_commitments_made_before_the_outcome_and_a_replay_never_counts_however_it_is_labelled(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    on_time = []
    for d in range(10, 70):                                                       # committed the evening of the decision date, model built days before
        ts = sig.index[d]
        r = _commit(reg, sig, d, ts + pd.Timedelta(hours=20))
        assert r["classification"] == "prospective", r
        lc.settle_from_prices(reg, r["commitment_id"], ts, 1, px)
        on_time.append(r["commitment_id"])
    late_now = sig.index[-1] + pd.Timedelta(days=30)
    for d in range(70, 110):                                                      # a backtest of the same signal written after the outcomes: a replay
        ts = sig.index[d]
        r = _commit(reg, sig, d, late_now)
        assert r["classification"] == "replay" and "already" in r["why"]
        lc.settle_from_prices(reg, r["commitment_id"], ts, 1, px)
    out = lc.prospective_evidence(reg, "x", "1", 1)
    assert out["counts"]["prospective"]["settled"] == 60 and out["counts"]["replay"]["settled"] == 40
    assert out["evidence"]["n_used"] == 60 and out["evidence"]["eligibility"] == "ok"
    summ = lc.evidence_summary(out)
    assert summ["prospective_decisions"] == 60
    # independent: the settled rank IC of each on-time decision from prices, and their mean
    ics = []
    for d in range(10, 70):
        ts = sig.index[d]
        realised = px.iloc[d + 1] / px.iloc[d] - 1
        ics.append(stats.spearmanr(sig.loc[ts], realised)[0])
    assert summ["mean_settled_ic"] == pytest.approx(np.mean(ics), abs=1e-9)
    # a ledger with ONLY replays has no evidence at all, whatever their number
    reg2 = _ledger(tmp_path / "second")
    for d in range(10, 100):
        r = _commit(reg2, sig, d, late_now, name="y")
        lc.settle_from_prices(reg2, r["commitment_id"], sig.index[d], 1, px)
    o2 = lc.prospective_evidence(reg2, "y", "1", 1)
    assert o2["counts"]["prospective"]["settled"] == 0 and o2["evidence"]["eligibility"] == "insufficient"
    assert lc.evidence_summary(o2)["prospective_e"] is None


def test_attempts_to_make_a_replay_count_each_is_classified_a_replay_through_the_alpha_layer(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    ts = sig.index[50]
    after = (sig.index[60]).timestamp()                                           # the clock says 10 sessions later: the outcome was observable
    attempts = {
        "no model artifact": dict(model_created=None),
        "model built after the commitment": dict(model_created=sig.index[100]),
        "data cutoff after the decision": dict(model_created=ts - pd.Timedelta(days=5), data_cutoff=ts + pd.Timedelta(days=3)),
        "fit cutoff after the decision": dict(model_created=ts - pd.Timedelta(days=5), fit_cutoff=ts + pd.Timedelta(days=3)),
        "plain late commit": dict(model_created=ts - pd.Timedelta(days=5)),
    }
    for i, (label, kw) in enumerate(attempts.items()):
        r = lc.commit_signal(reg, f"atk{i}", "1", ts, sig.loc[ts], 1, now=after, **kw)
        assert r["classification"] == "replay", (label, r)
    # even a commitment 'on time' but with no model artifact recorded (what the API's commit action does for platform history) is a replay
    r = lc.commit_signal(reg, "api_like", "1", sig.index[-1], sig.iloc[-1], 1, "platform-default", data_cutoff=sig.index[-1], fit_cutoff=sig.index[-1], model_created=None, actor="alpha_lab_ui")
    assert r["classification"] == "replay"
    with pytest.raises(ValueError):
        lc.commit_signal(reg, "thin", "1", ts, sig.loc[ts].iloc[:3], 1)
    with pytest.raises(ValueError):
        lc.strategy_version(" ", "1")


def test_a_replay_cannot_be_upgraded_by_recommitting_with_an_earlier_clock_and_the_content_hash_does_not_cover_the_classification_inputs_that_matter(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    ts = sig.index[30]
    late = sig.index[-1].timestamp() + 86400 * 30
    r1 = lc.commit_signal(reg, "up", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), now=late)
    assert r1["classification"] == "replay"
    again = lc.commit_signal(reg, "up", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), now=(ts + pd.Timedelta(hours=20)).timestamp())    # the same key, the same content, a back-dated clock
    assert again["status"] == "unchanged" and again["commitment_id"] == r1["commitment_id"]
    lc.settle_from_prices(reg, r1["commitment_id"], ts, 1, px)
    c = lc.prospective_evidence(reg, "up", "1", 1)["counts"]
    assert c["prospective"]["committed"] == 0 and c["replay"]["committed"] == 1


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.24, module level; the API does not expose it): lifecycle.commit_signal passes the caller's label_start to the ledger, whose rule is 'written before the label's first return day'. A HISTORICAL decision "
                                       "whose outcome is already observable, committed with label_start in the future (and a self-declared model_created), is classified 'prospective' and can then be settled from prices: a replay that counts.")
def test_a_historical_decision_cannot_be_made_prospective_by_declaring_a_future_label_start(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    ts = sig.index[30]                                                             # long in the past relative to the real clock: the next-day return is known
    r = lc.commit_signal(reg, "lie", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=pd.Timestamp("2099-01-01"))
    assert r["classification"] == "replay", r


def test_ledger_commitments_are_immutable_settlement_needs_a_complete_window_and_revisions_need_a_reason(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world(60)
    ts = sig.index[20]
    now = (ts + pd.Timedelta(hours=20)).timestamp()
    a = lc.commit_signal(reg, "z", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=2), now=now)
    again = lc.commit_signal(reg, "z", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=2), now=now + 5)
    assert again["status"] == "unchanged" and again["commitment_id"] == a["commitment_id"]
    from src.ml.prospective import CommitmentConflict

    with pytest.raises(CommitmentConflict):
        lc.commit_signal(reg, "z", "1", ts, sig.loc[ts] * 2 + 1, 1, model_created=ts - pd.Timedelta(days=2), now=now)
    # an incomplete window refuses to settle: the last date has no following close, a horizon-5 window needs 5 more closes
    last = sig.index[-1]
    c_last = lc.commit_signal(reg, "z", "1", last, sig.loc[last], 1, model_created=last - pd.Timedelta(days=2), now=(last + pd.Timedelta(hours=20)).timestamp())
    with pytest.raises(ValueError, match="not complete"):
        lc.settle_from_prices(reg, c_last["commitment_id"], last, 1, px)
    d = sig.index[-4]
    c5 = lc.commit_signal(reg, "z5", "1", d, sig.loc[d], 5, model_created=d - pd.Timedelta(days=2), now=(d + pd.Timedelta(hours=20)).timestamp())
    with pytest.raises(ValueError, match="not complete"):
        lc.settle_from_prices(reg, c5["commitment_id"], d, 5, px)
    d_ok = sig.index[-6]                                                           # exactly 5 closes after: complete
    c5b = lc.commit_signal(reg, "z5", "1", d_ok, sig.loc[d_ok], 5, model_created=d_ok - pd.Timedelta(days=2), now=(d_ok + pd.Timedelta(hours=20)).timestamp())
    s = lc.settle_from_prices(reg, c5b["commitment_id"], d_ok, 5, px)
    assert s["status"] == "settled"
    from src.ml import prospective as pr

    out = {k: v for k, v in pr._settlements(reg, [c5b["commitment_id"]])[c5b["commitment_id"]][0].items()}
    outcomes = pd.Series(__import__("json").loads(out["outcomes"]))
    want = (px.iloc[-1] / px.loc[d_ok] - 1.0)
    assert np.allclose(outcomes.sort_index().to_numpy(), want.sort_index().to_numpy(), atol=1e-12)     # close of the decision date to the close 5 sessions later
    with pytest.raises(pr.LedgerError):
        pr.settle(reg, c5b["commitment_id"], {k: v + 1 for k, v in outcomes.items()}, actor="x")      # a revision needs a reason
    with pytest.raises(ValueError, match="not in the price history"):
        lc.settle_from_prices(reg, c5b["commitment_id"], pd.Timestamp("1990-01-01"), 5, px)


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.24, design): prospective_evidence thins the settled decisions by the CALLER-supplied horizon, not by the horizon stored with each commitment. A ledger of 5-day-horizon decisions read with "
                                       "horizon=1 (the field's default in the API) treats overlapping outcome windows as independent observations, which breaks the e-process's conditional null.")
def test_evidence_thins_by_the_horizon_of_the_commitments_not_by_whatever_horizon_the_reader_passes(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world(140)
    for d in range(10, 100):
        ts = sig.index[d]
        r = lc.commit_signal(reg, "ov", "1", ts, sig.loc[ts], 5, model_created=ts - pd.Timedelta(days=5), now=(ts + pd.Timedelta(hours=20)).timestamp())
        lc.settle_from_prices(reg, r["commitment_id"], ts, 5, px)
    right = lc.prospective_evidence(reg, "ov", "1", 5)["evidence"]["n_used"]
    wrong = lc.prospective_evidence(reg, "ov", "1", 1)["evidence"]["n_used"]
    assert right == 18 or right == 17
    assert wrong == right


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.26 dashboard
def test_dashboard_columns_agree_with_independent_computations_and_the_planted_structure_is_visible():
    w = simulate_alpha_world(40, 1000, (0.08, 0.06, 0.0, 0.0), (0.7, 0.5, 0.5, 0.5), redundant_of={3: 0}, redundancy_noise=0.35, seed=4)
    sigs = {k: w["signals"][k] for k in ("signal_0", "signal_1", "signal_2", "signal_3")}
    r = dbd.compare_signals(sigs, w["returns"], 1, 5.0, include_combinations=True)
    t = r["table"]
    fwd = w["returns"].shift(-1)
    for k in sigs:
        ic = pd.Series([stats.spearmanr(sigs[k].iloc[i], fwd.iloc[i])[0] for i in range(len(fwd) - 1)])
        assert t.loc[k, "mean_ic"] == pytest.approx(ic.mean(), abs=1e-9), k
        assert t.loc[k, "t_hac"] == pytest.approx(ic.mean() / (ic.std(ddof=0) / np.sqrt(len(ic))), rel=1e-6), k
    # structure: the planted signals have the highest IC, the unloaded one none; the noisy copy clusters with signal_0
    assert t.loc["signal_0", "mean_ic"] > t.loc["signal_2", "mean_ic"] and t.loc["signal_1", "mean_ic"] > 0.015
    assert abs(t.loc["signal_2", "mean_ic"]) < 0.01
    assert any({"signal_0", "signal_3"} <= set(g) for g in r["clusters"])
    assert t.loc["signal_3", "vif"] > 2 and t.loc["signal_0", "vif"] > 2 and t.loc["signal_2", "vif"] < 1.5
    # the family-wise columns are the discovery module's
    d = dv.discover(sigs, fwd, 1, 0.05, "spearman", 5, reality_check=False)
    for k in sigs:
        assert t.loc[k, "p_holm"] == pytest.approx(d["table"].loc[k, "p_holm"], abs=1e-12)
        assert t.loc[k, "e_value"] == pytest.approx(d["table"].loc[k, "e_value"], rel=1e-9)
    # marginal contributions: the leave-one-out table of the books
    from src.alphalab import economics as ec
    from src.alphalab import orthogonal as og

    books = pd.DataFrame({k: ec.signal_book(sigs[k], w["returns"])["gross"] for k in sigs}).dropna()
    loo = og.leave_one_out(books)
    for k in sigs:
        assert t.loc[k, "marginal_sr2"] == pytest.approx(loo.loc[k, "marginal_sr2"], rel=1e-9)
    # break-even and turnover columns are the economics module's
    b = ec.signal_book(sigs["signal_0"], w["returns"])
    both = pd.concat([b["gross"], b["turnover"]], axis=1, keys=["g", "tau"]).dropna()                    # the same dates for both (the first date has a return but no turnover)
    assert t.loc["signal_0", "breakeven_bps"] == pytest.approx(1e4 * both["g"].mean() / both["tau"].mean(), rel=1e-9)
    assert t.loc["signal_0", "turnover_per_year"] == pytest.approx(252 * both["tau"].mean(), rel=1e-9)
    # portfolio construction: the long-only information ratio never exceeds the unconstrained one and TC is in [0, 1]
    for k in sigs:
        assert 0 <= t.loc[k, "transfer_coefficient"] <= 1 + 1e-9
        assert t.loc[k, "ir_long_only"] <= t.loc[k, "ir_unconstrained"] + 1e-9
        assert t.loc[k, "ir_long_only"] == pytest.approx(t.loc[k, "transfer_coefficient"] * t.loc[k, "ir_unconstrained"], rel=1e-9)
    assert "combination: optimal" in t.index and t.loc["combination: optimal", "kind"].startswith("combination")
    with pytest.raises(ValueError):
        dbd.compare_signals({"a": sigs["signal_0"]}, w["returns"])
    assert cross_sectional_ic is not None and se is not None
