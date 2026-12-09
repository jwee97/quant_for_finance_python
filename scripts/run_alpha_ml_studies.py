"""Seeded studies behind docs/alpha_ml_lab.md (MASTER_SPEC sections 13 and 14): every number in the document comes from here, into ``reports/alpha_ml_studies.json``.

    python scripts/run_alpha_ml_studies.py [--seed 2026] [--only alpha|ml|platform] [--out reports/alpha_ml_studies.json]

All studies are on SIMULATED worlds with a known truth (so a method can be compared with what was put in) except ``platform``: an illustration on the bundled daily ETF prices (HISTORICAL, restricted to the train
and validation segments of the default plan; no protected segment is read), reported as it comes (most ideas do not work out of sample). Monte Carlo rates carry Wilson 95% intervals. Single thread; about
10 minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                                       # noqa: E402
import pandas as pd                                                                      # noqa: E402

from src.alphalab import combine as cb                                                   # noqa: E402
from src.alphalab import crowding as cr                                                  # noqa: E402
from src.alphalab import discover as dv                                                  # noqa: E402
from src.alphalab import economics as ec                                                 # noqa: E402
from src.alphalab import interact as it                                                  # noqa: E402
from src.alphalab import monitor as mo                                                   # noqa: E402
from src.alphalab import orthogonal as og                                                # noqa: E402
from src.alphalab import signal_eval as se                                               # noqa: E402
from src.alphalab.world import hmm_filter, simulate_alpha_world                          # noqa: E402
from src.models.regression import cross_sectional_ic                                     # noqa: E402
from src.mllab import ablate as ab                                                       # noqa: E402
from src.mllab import core as cm                                                         # noqa: E402
from src.mllab import economics as me                                                    # noqa: E402
from src.mllab import frontier as fr                                                     # noqa: E402
from src.mllab import leakage as lk                                                      # noqa: E402
from src.mllab import online as on                                                      # noqa: E402
from src.mllab import shift as sh                                                        # noqa: E402
from src.mllab import stability as sb                                                    # noqa: E402
from src.mllab import uncertainty as un                                                  # noqa: E402


def r(x, d=4):
    if isinstance(x, (tuple, list)):
        return [r(v, d) for v in x]
    if isinstance(x, dict):
        return {k: r(v, d) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), d)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def rate(k, n):
    lo, hi = dv.wilson(int(k), int(n))
    return {"rate": round(k / n, 4), "wilson95": [round(lo, 4), round(hi, 4)], "k": int(k), "n": int(n)}


# =================================================================================================================== alpha
def a_ic(seed):
    b = 0.06
    rho = b / np.sqrt(b * b + 1.0)
    rank, pear, irs = [], [], []
    for k in range(20):
        w = simulate_alpha_world(60, 1000, (b, 0.0), (0.5, 0.5), seed=seed + k)
        f = w["forward"]
        rank.append(cross_sectional_ic(w["signals"]["signal_0"], f, "spearman", 5).mean())
        ic = cross_sectional_ic(w["signals"]["signal_0"], f, "pearson", 5).dropna()
        pear.append(ic.mean())
        irs.append(ic.mean() / ic.std())
    return {"population_pearson_ic": rho, "mean_pearson_ic": np.mean(pear), "population_spearman_ic": se.spearman_from_pearson(rho), "mean_spearman_ic": np.mean(rank),
            "ic_ir_closed_form": rho * np.sqrt(59) / (1 - rho ** 2), "ic_ir_measured": np.mean(irs), "worlds": 20, "assets": 60, "dates": 1000}


def a_decay(seed):
    w = simulate_alpha_world(80, 2500, (0.12,), (0.0,), tau=(5.0,), seed=seed)
    rep = se.decay_report(w["signals"]["signal_0"], w["returns"], (1, 2, 3, 5, 8, 12, 21), 5, 100, seed)
    return {"true_tau": 5.0, "true_half_life": 5 * np.log(2), "fitted_half_life": rep["fit"]["half_life"], "half_life_ci95": rep["half_life_ci95"], "bootstrap_share_without_halflife": rep["bootstrap_share_without_halflife"]}


def a_marginal(seed):
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(40):
        base = pd.DataFrame(rng.standard_normal((300, 3)) * 0.01 + 0.0004, columns=list("abc"))
        new = 0.5 * base["a"] + 0.0004 + 0.01 * pd.Series(rng.standard_normal(300))
        m = og.marginal_sharpe(base, new)
        gaps.append(abs(og.max_sharpe_sq(pd.concat([base, new.rename("n")], axis=1)) - og.max_sharpe_sq(base) - m["gain_sr2"]))
    fp = 0
    for _ in range(300):
        base = pd.DataFrame(rng.standard_normal((250, 2)) * 0.01 + 0.0005, columns=list("ab"))
        new = 0.5 * base["a"] + 0.01 * pd.Series(rng.standard_normal(250)) + 0.00025
        fp += abs(og.marginal_sharpe(base, new)["t"]) > 1.96
    return {"max_identity_gap_over_40_draws": max(gaps), "false_positive_rate_alpha_zero_at_5pct": rate(fp, 300)}


def a_economics(seed):
    out = {}
    for phi in (0.0, 0.5, 0.9):
        w = simulate_alpha_world(300, 400, (0.0,), (phi,), seed=seed)
        rep = ec.turnover_report(w["signals"]["signal_0"], w["returns"])
        out[f"phi_{phi}"] = {"closed_form_one_way_turnover": np.sqrt((1 - phi) / 2), "measured": rep["turnover_per_period"]}
    g, T, c, k = 0.08, 6.0, 0.0005, 2e-6
    cf = ec.capacity_closed_form(g, T, c, k)
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(lambda a: -a * (g - T * (c + k * np.sqrt(a))), bounds=(1.0, cf["A0"]), method="bounded", options={"xatol": 1e-3})
    out["capacity"] = {"A0": cf["A0"], "A_star_closed_form": cf["A_star"], "A_star_numerical": res.x, "relative_error": abs(cf["A_star"] / res.x - 1)}
    return out


def a_combination(seed):
    C3 = np.array([[1.0, 0.6, 0.6], [0.6, 1.0, 0.3], [0.6, 0.3, 1.0]])
    beta = np.array([0.30, 0.10, 0.0])
    rows = {k: [] for k in ("equal", "ic", "icir", "optimal", "s0")}
    for rep in range(5):
        rng = np.random.default_rng(seed + rep)
        L = np.linalg.cholesky(C3)
        Z = rng.standard_normal((700, 150, 3)) @ L.T
        idx = pd.bdate_range("2015-01-01", periods=700)
        cols = [f"A{i}" for i in range(150)]
        y = Z @ beta + rng.standard_normal((700, 150))
        sig = {f"s{k}": pd.DataFrame(Z[:, :, k], index=idx, columns=cols) for k in range(3)}
        wf = cb.walk_forward_combination(sig, pd.DataFrame(y, index=idx, columns=cols), 1, ("equal", "ic", "icir", "optimal"), 250, 21, 0.0)
        for k in ("equal", "ic", "icir", "optimal"):
            rows[k].append(wf["summary"].loc[k, "mean_ic"])
        rows["s0"].append(wf["summary"].loc["s0", "mean_ic"])
    return {"population_ic_of_optimal": float(np.sqrt(beta @ C3 @ beta / (beta @ C3 @ beta + 1))), "mean_oos_ic": {k: np.mean(v) for k, v in rows.items()}, "worlds": 5}


def a_bayes(seed):
    rng = np.random.default_rng(seed)
    K, T, reps = 15, 250, 400
    raw, eb, hits, bias_raw, bias_eb = [], [], 0, [], []
    for _ in range(reps):
        theta = 0.02 + 0.01 * rng.standard_normal(K)
        ic = pd.DataFrame(theta + 0.1 * rng.standard_normal((T, K)))
        t = cb.bayes_ic(ic, n_draws=10)["table"]
        raw.append(np.mean((t["estimate"].to_numpy() - theta) ** 2))
        eb.append(np.mean((t["posterior_mean"].to_numpy() - theta) ** 2))
        hits += int(((theta >= t["ci95_low"]) & (theta <= t["ci95_high"])).sum())
        j = int(t["estimate"].to_numpy().argmax())
        bias_raw.append(t["estimate"].iloc[j] - theta[j])
        bias_eb.append(t["posterior_mean"].iloc[j] - theta[j])
    return {"mse_ratio_eb_over_raw": np.mean(eb) / np.mean(raw), "nominal_95_interval_coverage": rate(hits, reps * K), "winners_curse_bias_raw": np.mean(bias_raw), "winners_curse_bias_eb": np.mean(bias_eb), "signals": K, "dates": T, "reps": reps}


def a_regime(seed):
    def world(s, flip=True, T=1000, N=40):
        b = (0.08, -0.08) if flip else (0.04, 0.04)
        w = simulate_alpha_world(N, T, (b[0], 0.0, 0.0), (0.5, 0.5, 0.5), regime_betas={0: b}, regime_stay=(0.97, 0.97), regime_obs_noise=0.6, seed=s)
        ll = np.column_stack([-(w["obs"].to_numpy() - s_) ** 2 / (2 * 0.6 ** 2) for s_ in (0, 1)])
        return w, pd.DataFrame(hmm_filter(ll, (0.97, 0.97)), index=w["obs"].index, columns=["r0", "r1"])

    def diff(w, probs):
        ic = cb.ic_matrix(w["signals"], w["forward"], "pearson")
        rw = cb.regime_weights(ic, probs, 1, 250)
        a = cross_sectional_ic(cb.apply_weights(w["signals"], rw["weights"]), w["forward"], "pearson", 8)
        b = cross_sectional_ic(cb.apply_weights(w["signals"], rw["base"]), w["forward"], "pearson", 8)
        d = (a - b).dropna()
        return se.hac_mean(d.to_numpy(), 0), a.mean(), b.mean()
    w, p = world(seed)
    h, ar, br = diff(w, p)
    fp = 0
    for k in range(40):
        w0, _ = world(seed + 100 + k, False, 700, 30)
        q = np.random.default_rng(k).random(len(w0["obs"]))
        fp += diff(w0, pd.DataFrame({"r0": q, "r1": 1 - q}, index=w0["obs"].index))[0]["t"] > 1.96
    return {"oracle_filter_world": {"regime_ic": ar, "unconditional_ic": br, "difference_t": h["t"]}, "negative_control_random_probabilities_false_positive_rate": rate(fp, 40),
            "note": "the filter uses the world's TRUE parameters (an oracle): an upper bound on what a regime filter can add"}


def a_monitor(seed):
    cal = mo.calibrate_h(0.5, 300, n_sim=1000, seed=seed)
    h = mo.calibrate_h(0.5, 1500, n_sim=300, seed=seed + 1)["h"]
    delays, early = [], 0
    for k in range(60):
        rng = np.random.default_rng(seed + k)
        x = 0.04 + 0.12 * rng.standard_normal(900)
        x[500:] -= 0.12
        ic = pd.Series(x, index=pd.bdate_range("2014-01-01", periods=900))
        a = mo.monitor_ic(ic, 250, 1.0, h=h)["cusum"]["alarm_index"]
        if a is None or a < 250:
            early += 1
        else:
            delays.append(a - 250)
    cus = edt = 0
    reps = 120
    for k in range(reps):
        ic = pd.Series(0.04 + 0.12 * np.random.default_rng(500 + seed + k).standard_normal(750), index=pd.bdate_range("2014-01-01", periods=750))
        m = mo.monitor_ic(ic, 250, 1.0, arl0=500, alpha=0.001, n_sim=300, seed=seed)
        cus += m["cusum"]["alarm_index"] is not None
        edt += m["e_detector"]["alarm_index"] is not None
    return {"cusum_calibration_arl0_300": {"simulated": cal["arl0_simulated"], "siegmund_approximation": cal["siegmund_arl0"], "h": cal["h"]}, "one_sigma_drop": {"median_detection_delay_dates": float(np.median(delays)), "runs_with_false_alarm_before_the_drop": rate(early, 60)},
            "false_alarm_within_500_dates_no_change": {"cusum_arl0_500": rate(cus, reps), "e_detector_alpha_0.001_bound_0.5": rate(edt, reps)}}


def a_discovery(seed):
    out = {}
    for name, kw in (("all_null_30_signals", dict(n_true=0)), ("5_real_of_30_ic_0.04", dict(n_true=5, true_ic=0.04))):
        res = dv.simulate_discovery(30, kw.get("n_true", 0), kw.get("true_ic", 0.0), 50, 250, 80, 0.05, seed)
        out[name] = {k.replace("rejected_", ""): {"fwer": rate(round(v["fwer"] * 80), 80), "mean_fdp": v["mean_fdp"], "power": v["power"]} for k, v in res["procedures"].items()}
        out[name]["unadjusted_fwer_theory"] = res["unadjusted_fwer_theory"]
    return out


def a_timing(seed):
    def fw(rng, n, b):
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + np.sqrt(1 - 0.49) * rng.standard_normal()
        r_ = np.zeros(n)
        r_[1:] = 0.01 * (b * x[:-1] + rng.standard_normal(n - 1))
        idx = pd.bdate_range("2010-01-04", periods=n)
        return pd.Series(r_, index=idx), pd.Series(x, index=idx, name="x")
    f, x = fw(np.random.default_rng(seed), 3500, 0.15)
    t = it.factor_timing(f, x)
    rej, r2 = 0, []
    for k in range(80):
        ff, xx = fw(np.random.default_rng(seed + 200 + k), 900, 0.0)
        o = it.factor_timing(ff, xx)
        r2.append(o["oos_r2"])
        rej += o["clark_west"]["p_value"] < 0.05
    return {"planted_b_0.15": {"population_r2": 0.15 ** 2 / (1 + 0.15 ** 2), "oos_r2": t["oos_r2"], "clark_west_p": t["clark_west"]["p_value"], "sharpe_net_timed": t["timing"]["sharpe_net"], "sharpe_static": t["static"]["sharpe"]},
            "no_predictability_80_worlds": {"mean_oos_r2": np.mean(r2), "clark_west_rejections_at_5pct": rate(rej, 80)}}


def a_crowding_interactions(seed):
    rng = np.random.default_rng(seed)
    T, N, g = 500, 60, 18
    R = 0.01 * rng.standard_normal((T, N))
    R[:, :g] += 0.01 * 1.0 * rng.standard_normal(T)[:, None]
    idx = pd.bdate_range("2018-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = pd.DataFrame(np.tile(np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)], (T, 1)), index=idx, columns=cols)
    out = cr.comomentum(pd.DataFrame(R, index=idx, columns=cols), sig, 250, 0.3, 25)
    fp = 0
    for k in range(120):
        r2 = np.random.default_rng(seed + 50 + k)
        mk = lambda: pd.DataFrame(r2.standard_normal((120, 40)), index=pd.bdate_range("2016-01-01", periods=120), columns=[f"A{i}" for i in range(40)])   # noqa: E731
        a, b, e = mk(), mk(), mk()
        fp += abs(it.interaction_study(a, b, 0.2 * a + e)["fama_macbeth"]["a_x_b"]["t"]) > 1.96
    return {"comomentum_winners_closed_form_0.5": {"measured": out["winner"].mean(), "losers": out["loser"].mean()}, "interaction_false_positive_rate_additive_world": rate(fp, 120)}


# =================================================================================================================== ml
def m_ladder(seed):
    out = {}
    for name, kw in (("linear", dict(truth="linear", strength=0.3)), ("nonlinear", dict(truth="nonlinear", strength=0.6)), ("null", dict(truth="null"))):
        p = cm.simulate_panel(40, 600, 6, 3, seed=seed, **kw)
        t = ab.benchmark_ladder(p, ("naive", "ridge", "forest", "gbm"))["table"]
        out[name] = {m: {"ic": t.loc[m, "ic"], "t": t.loc[m, "ic_t"], "earns_complexity": bool(t.loc[m, "earns_complexity"])} for m in t.index}
    fp = 0
    for k in range(20):
        z = cm.simulate_panel(30, 400, 6, 3, truth="null", seed=seed + 300 + k)
        fp += bool(ab.benchmark_ladder(z, ("naive", "ridge", "gbm"))["table"]["earns_complexity"].any())
    out["null_worlds_where_any_rung_earns_complexity"] = rate(fp, 20)
    return out


def m_ablation_frontier(seed):
    p = cm.simulate_panel(40, 600, 6, 3, truth="linear", strength=0.25, seed=seed)
    fa = ab.feature_ablation(p, {"informative": ["f0", "f1"], "noise": ["f3", "f4", "f5"]}, "ridge", n_boot=100)["groups"]
    z = cm.simulate_panel(30, 450, 6, 0, truth="null", seed=seed)
    f = fr.complexity_frontier(z, "tree", [1, 3, 6, 10], first_test=200, step=50)["table"]
    return {"feature_ablation": {g: {"delta_ic": fa.loc[g, "delta_ic"], "t": fa.loc[g, "t"], "perm_delta_ic": fa.loc[g, "perm_delta_ic"]} for g in fa.index},
            "null_world_tree_frontier": {str(i): {"in_sample_ic": f.loc[i, "ic_in_sample"], "out_of_sample_ic": f.loc[i, "ic_out_of_sample"]} for i in f.index}}


def _persistent_joint_tests(seed, reps=60, power_reps=40):
    """Size and power of the joint shift tests on PERSISTENT panels (the lab's simulated world, AR(1) features), by persistence phi in {0, 0.5, 0.9, 0.97, 0.99}: the lab's block permutation with its
    AUTOMATIC block length (shift.block_plan) against a row-wise permutation, on the same panels (20 assets, 300 dates, 4 features, 600 rows per sample, 39 permutations, nominal 5%). Size on ``reps`` null panels
    (Wilson intervals), power on ``power_reps`` panels with a mean shift of feature 0 of 0.5 and of 1.0 sd (phi 0.9 and 0.97 only). The plan's ``size_controlled`` flag is reported per phi: where it is False the
    page warns and the p-values must not be read."""
    out = {"n_null_panels": reps, "n_power_panels": power_reps, "size": {}, "power": {}}
    for phi in (0.0, 0.5, 0.9, 0.97, 0.99):
        cnt = {"row": [0, 0], "block": [0, 0]}
        plans = []
        for k in range(reps):
            pn = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=phi, seed=seed + 8000 + k)
            di = pn.X.index.get_level_values(0)
            cut = pn.dates[int(0.6 * len(pn.dates))]
            rdf, ndf = pn.X[di < cut], pn.X[di >= cut]
            plan = sh.block_plan(rdf, ndf)
            plans.append(plan)
            ga, gb, _ = sh.panel_block_groups(rdf, ndf, plan["block"])
            rng = np.random.default_rng(seed + k)
            ia, ib = np.sort(rng.choice(len(rdf), 600, replace=False)), np.sort(rng.choice(len(ndf), 600, replace=False))
            a_, b_ = rdf.to_numpy()[ia], ndf.to_numpy()[ib]
            cnt["row"][0] += sh.c2st(a_, b_, "logistic", 4, 39, seed=k)["p_value"] < 0.05
            cnt["row"][1] += sh.mmd_test(a_, b_, 39, seed=k)["p_value"] < 0.05
            cnt["block"][0] += sh.c2st(a_, b_, "logistic", 4, 39, seed=k, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
            cnt["block"][1] += sh.mmd_test(a_, b_, 39, seed=k, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
        out["size"][str(phi)] = {"estimated_phi_median": float(np.median([q["phi"] for q in plans])), "block_length_median": int(np.median([q["block"] for q in plans])), "block_needed_median": int(np.median([q["block_needed"] for q in plans])),
                                 "size_controlled_share": float(np.mean([q["size_controlled"] for q in plans])),
                                 **{m: {"c2st": rate(kc, reps), "mmd": rate(km, reps)} for m, (kc, km) in cnt.items()}}
    for phi in (0.9, 0.97):
        for shift in (0.5, 1.0):
            kc = km = 0
            for k in range(power_reps):
                pn = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=phi, seed=seed + 8000 + k)
                di = pn.X.index.get_level_values(0)
                cut = pn.dates[int(0.6 * len(pn.dates))]
                rdf, ndf = pn.X[di < cut], pn.X[di >= cut]
                plan = sh.block_plan(rdf, ndf)
                ga, gb, _ = sh.panel_block_groups(rdf, ndf, plan["block"])
                rng = np.random.default_rng(seed + k)
                ia, ib = np.sort(rng.choice(len(rdf), 600, replace=False)), np.sort(rng.choice(len(ndf), 600, replace=False))
                a_, b_ = rdf.to_numpy()[ia], ndf.to_numpy()[ib].copy()
                b_[:, 0] += shift * float(rdf.iloc[:, 0].std())
                kc += sh.c2st(a_, b_, "logistic", 4, 39, seed=k, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
                km += sh.mmd_test(a_, b_, 39, seed=k, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
            out["power"][f"phi_{phi}_shift_{shift}_sd_feature_0"] = {"c2st": rate(kc, power_reps), "mmd": rate(km, power_reps)}
    return out


def m_shift_transfer(seed):
    rng = np.random.default_rng(seed)
    s, d = 1.0, 1.2
    target = 2 * np.sqrt(s * s / (s * s + 2)) * (1 - np.exp(-d * d / (2 * (s * s + 2))))
    est = [sh.mmd2_unbiased(rng.standard_normal((500, 1)), d + rng.standard_normal((500, 1)), s) for _ in range(30)]
    rc = rm = 0
    for k in range(40):
        A, B = rng.standard_normal((150, 3)), rng.standard_normal((150, 3))
        rc += sh.c2st(A, B, "logistic", 4, 30, k)["p_value"] < 0.05
        rm += sh.mmd_test(A, B, 40, k)["p_value"] < 0.05
    A, B = rng.standard_normal((300, 3)), rng.standard_normal((300, 3)) + np.array([0.6, 0, 0])
    tt = {}
    for rho in (0.95, -0.9):
        o = sh.cross_market(sh.simulate_two_markets(rho, 20, 600, 5, 0.35, seed=seed), 0.5, 0.6, 1, 10.0, "model", 0.15)
        tt[str(rho)] = {"verdict": o["verdict"], "transfer_ic": o["transfer_ic"], "scratch_ic": o["scratch_ic"]}
    a = sh.adapt_compare(sh.covariate_shift_world(4000, 1.5, 0.5, seed=seed))
    n = sh.adapt_compare(sh.covariate_shift_world(4000, 0.0, 1.0, seed=seed + 1))
    st = cm.simulate_panel(40, 800, 6, 3, truth="linear", strength=0.35, seed=seed)
    cs = cm.simulate_panel(40, 800, 6, 3, truth="linear", strength=0.35, concept_shift=True, shift_at=0.7, seed=seed)
    tp = {k: sh.temporal_transfer(v, "ridge", train_frac=0.4, window=63) for k, v in (("stable", st), ("concept_shift", cs))}
    return {"mmd_closed_form": {"closed_form": target, "mean_unbiased_estimate_30_draws": np.mean(est)}, "size_at_5pct_40_null_draws_iid_rows": {"c2st": rate(rc, 40), "mmd": rate(rm, 40)}, "persistent_panel_joint_tests": _persistent_joint_tests(seed), "power_mean_shift_0.6": {"c2st_p": sh.c2st(A, B, "logistic", 4, 40, 0)["p_value"], "mmd_p": sh.mmd_test(A, B, 60, 0)["p_value"]},
            "cross_market_short_target_history": tt, "domain_adaptation_target_mse": {"covariate_shift": {k: a[k] for k in ("mse_unadapted", "mse_importance", "mse_coral", "mse_oracle")}, "no_shift": {k: n[k] for k in ("mse_unadapted", "mse_importance", "mse_coral", "mse_oracle")}},
            "temporal_transfer": {k: {"frozen_first_half": v["frozen_first_half"], "frozen_second_half": v["frozen_second_half"], "refit_mean": v["refit_mean"]} for k, v in tp.items()}}


def m_uncertainty_ensemble(seed):
    rng = np.random.default_rng(seed)

    def ps(vs=None):
        T, N = 700, 40
        idx = pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
        sg = np.full(T, 1.0)
        if vs:
            sg[350:] *= 2.5
        pred = pd.Series(rng.standard_normal(T * N), index=idx)
        return pred, pd.Series(pred.to_numpy() + (rng.standard_normal((T, N)) * sg[:, None]).reshape(-1), index=idx)
    stable, shock = un.interval_report(*ps(), level=0.9, window=60), un.interval_report(*ps(True), level=0.9, window=60)
    ens = {}
    for rho in (0.0, 0.5, 0.9):
        n, M = 60000, 5
        common = rng.standard_normal(n)
        y = pd.Series(rng.standard_normal(n))
        preds = {f"m{i}": y + np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n) for i in range(M)}
        o = un.ensemble_diversity(preds, y)
        ens[str(rho)] = {"ensemble_mse": o["ensemble_mse"], "closed_form": un.equicorrelated_ensemble_mse(1.0, rho, M), "ambiguity_identity_gap": o["identity_gap"]}
    return {"coverage_stable_world_claim_90": {"static_gaussian": stable["gaussian"]["coverage"], "rolling_conformal": stable["conformal"]["coverage"]},
            "coverage_after_2.5x_volatility_shock_last_block": {"static_gaussian": shock["gaussian"]["by_block"][-1], "rolling_conformal": shock["conformal"]["by_block"][-1]}, "equicorrelated_ensemble_5_members": ens}


def m_stability_robustness(seed):
    real = cm.simulate_panel(40, 800, 6, 2, truth="linear", strength=0.4, seed=seed)
    a = sb.importance_stability(real, "ridge", n_blocks=5, top_k=2)
    ws = [sb.importance_stability(cm.simulate_panel(40, 800, 6, 0, truth="null", seed=seed + 30 + k), "ridge", n_blocks=5, top_k=2)["kendall_w"] for k in range(10)]
    ss = sb.stability_selection(cm.simulate_panel(30, 500, 12, 2, truth="linear", strength=0.35, seed=seed), 0.03, 40, 0.5, 0.8, seed)
    rb = sb.robustness_curve(cm.simulate_panel(40, 500, 6, 3, truth="linear", strength=0.4, seed=seed), "ridge", None, (0.0, 0.25, 1.0, 2.0), first_test=250)["table"]
    return {"kendall_w": {"real_signal": a["kendall_w"], "null_mean_of_10": float(np.mean(ws)), "expected_for_unrelated_rankings": 1 / 5}, "stability_selection_frequency": {k: v for k, v in ss["frequency"].items()}, "mb_bound": ss["mb_bound"],
            "robustness_ic": {str(e): {"clean": rb.loc[e, "ic_clean"], "attacked": rb.loc[e, "ic_attacked"], "random_noise": rb.loc[e, "ic_random"]} for e in rb.index}}


def m_online_economics(seed):
    rng = np.random.default_rng(seed)
    reg = {}
    for _ in range(60):
        T, N = int(rng.integers(50, 400)), int(rng.integers(2, 8))
        o = on.run_hedge(rng.random((T, N)))
        reg[len(reg)] = o["regret"] / o["bound"]
    shift = cm.simulate_panel(40, 900, 6, 3, truth="linear", strength=0.35, concept_shift=True, shift_at=0.55, seed=seed)
    late = lambda pred, p: cm.daily_ic(pred, p.y)[lambda s_: s_.index >= p.dates[int(0.7 * 900)]].mean()    # noqa: E731
    onl = {lam: late(on.online_ridge(shift, lam, 100.0, 300), shift) for lam in (1.0, 0.97)}
    p = cm.simulate_panel(30, 600, 4, 2, truth="linear", strength=0.2, phi_x=0.8, seed=seed)
    u = me.utility_comparison(p, 5.0, 60.0, 0.5, 250, 70)
    X = rng.standard_normal((2000, 4))
    y = X @ np.array([0.3, -0.2, 0.0, 0.1]) + rng.standard_normal(2000)
    return {"hedge_regret_over_bound_60_random_sequences": {"max": max(reg.values()), "mean": float(np.mean(list(reg.values())))}, "online_ridge_late_ic_after_concept_shift": onl,
            "utility_identity_max_abs_gap": float(np.abs(me.train_utility(X, y, 5.0)["beta"] - np.linalg.lstsq(X, y, rcond=None)[0] / (5.0 * y.var())).max()),
            "utility_vs_mse_training_cost_60bp_cap_0.5": {"turnover_mse": u["mse_trained"]["turnover"], "turnover_utility": u["utility_trained"]["turnover"], "net_utility_mse": u["mse_trained"]["utility"], "net_utility_utility": u["utility_trained"]["utility"]}}


def m_leakage(seed):
    out = {}
    for kind, kw in (("selection", dict(reps=30)), ("tuning", dict(reps=20)), ("overlap", dict(reps=20)), ("graph", dict(reps=30, n_assets=30)), ("scaling", dict(reps=20))):
        a = lk.run_audit(kind, seed=seed, **kw)
        out[kind] = {k: {"mean_ic": a[k]["mean_ic"], "share_significant": rate(round(a[k]["share_significant"] * a["reps"]), a["reps"])} for k in ("honest", "leaky")}
    return out


# =================================================================================================================== platform illustration
def platform(seed):
    from src.utils.config import load_config
    from src.webapp.alpha_kinds_data import make_ctx
    from src.webapp.universe import load_default_bundle

    cfg = load_config()
    bundle = load_default_bundle(cfg)
    app = types.SimpleNamespace(builder=types.SimpleNamespace(default_bundle=lambda: bundle))
    ctx = make_ctx(app, {"source": "platform", "horizon": 5, "seed": seed})
    d = dv.discover(ctx.signals, ctx.forward, 5, 0.05, "spearman", 5, reality_check=True, n_boot=500)
    top = d["table"].head(5)
    from src.webapp.ml_kinds_data import make_panel

    panel = make_panel(app, {"source": "platform", "horizon": 5, "seed": seed})
    lad = ab.benchmark_ladder(panel, ("naive", "ridge", "gbm"))["table"]
    return {"description": ctx.description, "n_assets": int(ctx.prices.shape[1]), "alpha_discovery_14_library_signals_horizon_5": {"counts": d["counts"], "reality_check_p": d["reality_check"]["p_value"], "effective_tests": d["effective_tests"],
            "top5": {k: {"mean_ic": top.loc[k, "mean_ic"], "t": top.loc[k, "t"], "p_holm": top.loc[k, "p_holm"]} for k in top.index}}, "ml_ladder_platform_features": {m: {"ic": lad.loc[m, "ic"], "t": lad.loc[m, "ic_t"], "earns_complexity": bool(lad.loc[m, "earns_complexity"])} for m in lad.index},
            "reading": "HISTORICAL illustration on a handful of ETFs: no claim of alpha; what survives a correction here is the finding, whatever it is"}


GROUPS = {"alpha": [a_ic, a_decay, a_marginal, a_economics, a_combination, a_bayes, a_regime, a_monitor, a_discovery, a_timing, a_crowding_interactions],
          "ml": [m_ladder, m_ablation_frontier, m_shift_transfer, m_uncertainty_ensemble, m_stability_robustness, m_online_economics, m_leakage], "platform": [platform]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", choices=list(GROUPS), default=None)
    ap.add_argument("--out", default="reports/alpha_ml_studies.json")
    a = ap.parse_args()
    out = {"seed": a.seed, "label": "SIMULATED worlds with a known truth, except 'platform' (HISTORICAL, train/validation segments only); no empirical alpha is claimed", "studies": {}}
    for g, fns in GROUPS.items():
        if a.only and g != a.only:
            continue
        for fn in fns:
            t = time.time()
            out["studies"][fn.__name__] = {"group": g, "result": r(fn(a.seed)), "seconds": round(time.time() - t, 1)}
            print(f"{fn.__name__:28s} {time.time() - t:6.1f}s", flush=True)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
