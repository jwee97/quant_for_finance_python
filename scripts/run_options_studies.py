"""Seeded studies behind docs/options_vol_lab.md (MASTER_SPEC section 16): every number quoted in the document comes from ``reports/options_studies.json`` written by this script.

``python scripts/run_options_studies.py [--out reports/options_studies.json] [--only name1,name2]``

Everything here is SIMULATED (generated smiles, a seeded synthetic option market, simulated paths, exact closed forms) except where a study says otherwise; none of it is evidence about a market. Each
study is deterministic given its seed. Total run time is about two minutes on one core."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.derivatives import arbfree, hedging, levy, modelrisk, pricing_validation, roughvol, volstrat  # noqa: E402
from src.derivatives import fourier  # noqa: E402
from src.derivatives.pricing import bsm_price  # noqa: E402
from src.derivatives.surface import fit_svi_slice, ssvi_total_variance, svi_butterfly_density, svi_total_variance  # noqa: E402

VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)


def _f(x):
    return float(x)


def study_svi() -> dict:
    k = np.linspace(-1.5, 1.5, 41)
    iv = np.sqrt(svi_total_variance(k, *VOGT))
    dense = np.linspace(-4.4, 4.4, 5001)
    fit = arbfree.fit_svi_arbfree(k, iv, 1.0, seed=1)
    old = fit_svi_slice(k, iv, 1.0, n_starts=6, seed=1)
    d = arbfree.svi_diagnostics(VOGT, 1.0)
    return {"vogt_min_g": d["min_g"], "vogt_argmin_k": d["argmin_k"], "constrained_rmse_vol": fit.rmse_vol, "constrained_min_g": _f(np.min(svi_butterfly_density(dense, *fit.slice.params))), "constraints_met": fit.constraints_met,
            "penalty_fit_rmse_vol": old.rmse, "penalty_fit_min_g": _f(np.min(svi_butterfly_density(dense, *old.params))), "active_constraints": fit.active, "seed": 1}


def study_essvi() -> dict:
    chk = arbfree.check_essvi_conditions_numerically(4000, 0)
    return {k: v for k, v in chk.items() if k != "counterexamples"} | {"counterexamples": len(chk["counterexamples"]), "seed": 0}


def study_localvol() -> dict:
    w = lambda k, T: ssvi_total_variance(k, 0.08 * T, -0.6, 1.0, 0.5)         # noqa: E731
    out = {}
    for n_space, n_time in ((301, 60), (701, 200), (1201, 400)):
        r = arbfree.dupire_forward_pde(w, 0.5, n_space=n_space, n_time=n_time)
        out[f"{n_space}x{n_time}"] = r["max_abs_error"]
    return {"max_abs_price_error_by_grid": out}


def study_rough() -> dict:
    out = {"rbergomi_skew_slope": {}}
    for H in (0.1, 0.3, 0.5):
        rb = roughvol.RoughBergomi(H, 1.5, -0.7, 0.04)
        sim = rb.simulate(0.5, 100, 150_000, seed=1)
        r = roughvol.atm_skew_term_structure(sim, rb, [10, 20, 40, 60, 80, 100])
        out["rbergomi_skew_slope"][str(H)] = {"observed": r["loglog_slope"], "theory": H - 0.5, "skew_at_T": dict(zip([round(t, 3) for t in r["T"]], r["skew"].tolist()))}
    ratios = {}
    for H in (0.1, 0.5):
        rh = roughvol.RoughHeston(0.04, 1.0, 0.04, 0.35, -0.7, H)
        sk = []
        for T in (0.25, 1.0):
            iv = rh.implied_vols(np.exp([-0.04, 0.04]), T, n_steps=400, n_u=240, u_max=200.0)
            sk.append(abs((iv[1] - iv[0]) / 0.08))
        ratios[str(H)] = {"skew_T_0.25": sk[0], "skew_T_1.0": sk[1], "ratio": sk[0] / sk[1], "theory_ratio": 4 ** (0.5 - H)}
    out["rough_heston_skew_ratio"] = ratios
    rh = roughvol.RoughHeston(0.04, 2.0, 0.05, 0.5, -0.7, 0.5)
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    K = np.array([0.8, 0.9, 1.0, 1.1, 1.3])
    out["rough_heston_h_half_vs_heston_max_price_diff"] = {str(n): _f(np.max(np.abs(rh.call_prices(K, 1.0, n_steps=n) - fourier.price(he, 1.0, K, 1.0, call=True)))) for n in (50, 100, 200, 400)}
    hs = {}
    for H in (0.1, 0.3, 0.5):
        est = [roughvol.estimate_hurst(roughvol.simulate_fbm(H, 1500, seed=s))["H"] for s in range(8)]
        hs[str(H)] = {"mean": float(np.mean(est)), "sd": float(np.std(est, ddof=1))}
    x = roughvol.simulate_fbm(0.3, 1500, seed=2)
    noisy = {str(nz): roughvol.estimate_hurst(x + nz * np.random.default_rng(0).standard_normal(len(x)))["H"] for nz in (0.0, 0.5, 1.0, 2.0)}
    out["hurst_exact_fbm"] = hs
    out["hurst_true_0.3_with_noise_sd"] = noisy
    he_q = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    kk = np.linspace(-0.1, 0.1, 21)
    r = roughvol.vol_of_vol_from_smile(kk, fourier.implied_vols(he_q, 1.0, np.exp(kk), 0.05), window=0.1)
    out["heston_smile_implied_vol_of_vol"] = {"estimated_nu": r["vol_of_vol"], "estimated_rho": r["rho"], "xi_over_2_sqrt_v0": 0.5 / (2 * 0.2), "true_rho": -0.7}
    return out


def study_swaps() -> dict:
    p = dict(T=0.5, v0=0.04, kappa=2.0, theta=0.05, xi=0.6)
    rng = np.random.default_rng(0)
    n, m = 400_000, 100
    dt = p["T"] / m
    v = np.full(n, p["v0"])
    I = np.zeros(n)
    d, c = 4 * p["kappa"] * p["theta"] / p["xi"] ** 2, p["xi"] ** 2 * (1 - math.exp(-p["kappa"] * dt)) / (4 * p["kappa"])
    for _ in range(m):
        vn = c * rng.noncentral_chisquare(d, v * math.exp(-p["kappa"] * dt) / c)
        I += 0.5 * (v + vn) * dt
        v = vn
    rv = I / p["T"]
    ex = volstrat.heston_volatility_swap_strike(**p)
    return {"exact": ex, "monte_carlo": {"n": n, "volatility_strike": _f(np.sqrt(rv).mean()), "se": _f(np.sqrt(rv).std() / math.sqrt(n)), "variance_of_rv": _f(rv.var()), "variance_strike": _f(rv.mean())},
            "variance_strike_closed_form": volstrat.heston_variance_swap_strike(p["T"], p["v0"], p["kappa"], p["theta"]), "seed": 0}


def study_vrp() -> dict:
    from src.derivatives import synthetic as sy
    import pandas as pd
    pi, n = 0.01, 30
    spec = sy.SyntheticMarketSpec()
    hits, hits0, est, ts0 = 0, 0, [], 0
    for seed in range(n):
        for prem in (pi, 0.0):
            und = sy.simulate_underlying(spec, 1500, seed=seed)
            v = und["var"].to_numpy()
            h = 21 / 252.0
            ev = spec.theta_p + (v - spec.theta_p) * (1 - math.exp(-spec.kappa_p * h)) / (spec.kappa_p * h) + spec.jump_intensity * (spec.jump_mean ** 2 + spec.jump_std ** 2) + prem
            r = volstrat.vrp_estimates(pd.Series(ev, index=und.index), und["spot"], 21, min_train=250)["ex_post"]
            if prem == pi:
                est.append(r["mean"])
                hits += int(abs(r["mean"] - pi) <= 1.96 * r["se"])
            else:
                ts0 += int(abs(r["t"]) > 1.96)
    return {"true_premium": pi, "mean_estimate": float(np.mean(est)), "sd_estimate": float(np.std(est, ddof=1)), "hac_coverage": hits / n, "hac_coverage_wilson": volstrat.wilson(hits, n), "null_rejection_rate_5pct": ts0 / n,
            "null_rejection_wilson": volstrat.wilson(ts0, n), "worlds": n}


def study_dispersion() -> dict:
    return {"null": {k: v for k, v in volstrat.dispersion_study(12, n_days=1260, implied_corr_premium=0.0, seed=1).items() if k != "worlds"},
            "premium_0.10": {k: v for k, v in volstrat.dispersion_study(12, n_days=1260, implied_corr_premium=0.10, seed=1).items() if k != "worlds"}}


def study_signals() -> dict:
    from src.derivatives import synthetic as sy
    from src.derivatives.backtest import OptionBacktester
    from src.derivatives.strategies import CalendarSpread, RiskReversal
    m = sy.generate_market(sy.SyntheticMarketSpec(), n_days=300, seed=3, every=2, warm=100)
    sig = volstrat.signal_series(m)
    chains = volstrat.market_chains(m)
    bt = OptionBacktester(chains, m.underlying["spot"], 1e6)
    rows = {}
    for label, strat in (("risk_reversal_untimed", RiskReversal()), ("risk_reversal_rr_timed", volstrat.SignalTimed(RiskReversal(), "rr", 0.0, 1, min_obs=30)), ("calendar_untimed", CalendarSpread()),
                         ("calendar_slope_timed", volstrat.SignalTimed(CalendarSpread(), "term_slope", 0.0, 1, min_obs=30))):
        rows[label] = {k: float(v) for k, v in bt.run(strat).summary().items()}
    pred = {n: volstrat.signal_predictiveness(sig[n].dropna(), sig[n].dropna(), 10, 40) for n in ("rr", "term_slope", "atm_front")}
    return {"signal_means": sig.mean().to_dict(), "predictiveness_horizon_10": pred, "backtest": rows, "market": {"n_days": 300, "every": 2, "seed": 3, "variance_premium": 0.25}}


def study_hedging() -> dict:
    book = [{"type": "option", "qty": -1.0, "K": 100.0, "T": 0.25, "call": True}]
    H3 = [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5, "call": True}, {"type": "option", "K": 110.0, "T": 1.0, "call": True}]
    levels = {"delta": H3[:1], "delta_gamma": H3[:2], "delta_gamma_vega": H3[:3]}
    spot = hedging.static_hedge_errors(book, levels, 100.0, 0.02, 0.0, 0.2, (0.0025, 0.005, 0.01, 0.02), 0.0)
    joint = hedging.static_hedge_errors(book, levels, 100.0, 0.02, 0.0, 0.2, (0.005, 0.01, 0.02, 0.04), 0.5)
    tgt = {"K": 100.0, "T": 0.25, "call": True}
    out = {"static_orders_pure_spot": {k: v["order"] for k, v in spot["levels"].items()}, "static_orders_with_vol_shock": {k: v["order"] for k, v in joint["levels"].items()}, "dynamic": {}}
    for label, kw in (("constant_vol_21_dates", dict(nu=1e-6, kappa=50.0, steps=21)), ("constant_vol_84_dates", dict(nu=1e-6, kappa=50.0, steps=84)), ("stochastic_vol", dict(nu=0.8, kappa=3.0, rho=-0.6, steps=21)),
                      ("stochastic_vol_10bp_costs", dict(nu=0.8, kappa=3.0, rho=-0.6, steps=21, cost_bps=10.0)), ("stochastic_vol_10bp_costs_tolerance_0.4", dict(nu=0.8, kappa=3.0, rho=-0.6, steps=21, cost_bps=10.0, tolerance=0.4))):
        r = hedging.dynamic_hedge_study(tgt, H3[1:], n_paths=8000, seed=7, **kw)
        out["dynamic"][label] = {lv: {k: v for k, v in x.items() if k not in ("pnl", "n_paths")} for lv, x in r["levels"].items()}
    rl = hedging.rl_hedge(N=8, n_nodes=33, n_hold=9, cost=0.002, n_rounds=250, batch=3000, seed=2, eval_paths=30000)
    out["rl"] = rl
    return out


def study_rl_samples() -> dict:
    """How the tabular Q-learner approaches dynamic programming as the sample budget grows (same MDP as the hedging study, three seeds per budget). Relative regret is ``(V_dp - V_policy) / |V_dp|`` at
    the start state with the learned policy evaluated EXACTLY on the MDP (never negative); ``estimate_error`` is the learner's own start-state value minus V_dp over ``|V_dp|`` (positive: optimistic)."""
    mdp = hedging.HedgeMDP(100.0, 100.0, 0.25, 0.2, 8, 33, 9, 0.002, 1.0, 0.0)
    dp = mdp.solve_dp()
    j0 = int(np.argmin(np.abs(mdp.x)))
    v_dp = float(dp["V"][0][j0, 0])
    rows = []
    for label, rounds, batch in (("API default", 200, 2000), ("study setting", 250, 3000), ("4 x samples per round", 250, 12000), ("8 x samples per round", 250, 24000)):
        reg, est, agr = [], [], []
        for seed in (2, 3, 4):
            ql = mdp.q_learning(rounds, batch, seed=seed)
            reg.append(float((v_dp - mdp.policy_value(ql["policy"])[0][j0, 0]) / abs(v_dp)))
            est.append(float((ql["Q"][0][j0, 0].max() - v_dp) / abs(v_dp)))
            agr.append(float(np.mean(ql["policy"] == dp["policy"])))
        rows.append({"label": label, "n_rounds": rounds, "batch": batch, "seeds": [2, 3, 4], "relative_regret": reg, "estimate_error": est, "policy_agreement": agr})
    return {"v_dp": v_dp, "rows": rows}


def study_mot() -> dict:
    out = {}
    s1, T1, sp, T2 = 0.2, 0.25, 0.25, 1.0
    s2 = math.sqrt((s1 ** 2 * T1 + sp ** 2) / T2)
    for n in (41, 81):
        r = modelrisk.mot_bounds(lambda x, y: np.maximum(y / x - 1.0, 0.0), s1, T1, s2, T2, n=n)
        out[f"forward_start_call_n{n}"] = {"lower": r["lower"]["value"], "upper": r["upper"]["value"], "independent_increment_model": float(bsm_price(1.0, 1.0, 1.0, 0.0, 0.0, sp, True)),
                                           "dual_violation": max(r["lower"]["dual_violation"], r["upper"]["dual_violation"])}
    r = modelrisk.mot_bounds(lambda x, y: (y - x) ** 2, s1, T1, s2, T2, n=61)
    out["squared_increment"] = {"lower": r["lower"]["value"], "upper": r["upper"]["value"], "variance_difference": r["variances"][1] - r["variances"][0]}
    return out


def study_modelrisk() -> dict:
    MER = levy.Merton(sigma=0.15, lam=0.6, mu_j=-0.08, sigma_j=0.12)
    q = modelrisk.quotes_from_model(MER, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], np.linspace(-0.3, 0.3, 11), 0.002, 2)
    r = modelrisk.calibration_stability("merton", q, n_boot=40, seed=3, n_random_starts=8)
    return {"true": dict(MER.params), "base_params": r["base"]["params"], "base_rmse": r["base"]["rmse"], "condition": r["base"]["condition"], "std_errors": r["base"]["std_errors"], "bootstrap_sd": r["bootstrap"]["sd"],
            "bootstrap_cv": r["bootstrap"]["cv"], "bootstrap_over_asymptotic": r["bootstrap_over_asymptotic_se"], "extrapolated_price_relative_sd": r["bootstrap"]["extrapolated_price"]["relative_sd"],
            "multi_start": r["multi_start"], "noise": r["noise"], "n_boot_ok": r["n_boot_ok"]}


def study_scenarios_attribution() -> dict:
    legs = [{"K": 100.0, "T": 0.1, "call": True, "qty": -10.0}, {"K": 100.0, "T": 0.1, "call": False, "qty": -10.0}]
    sc = modelrisk.joint_scenarios(legs, 100.0, 0.2, 0.0, 0.0, spot_shocks=(0.0,), vol_shocks=(0.0,), rate_shocks=(0.0,),
                                   mc={"n": 20000, "horizon_days": 20, "vol_spot": 0.2, "vol_vol": 0.5, "vol_rate": 0.01, "seed": 3, "corr": [[1, -0.7, 0], [-0.7, 1, 0], [0, 0, 1]], "source": "hypothetical"})["monte_carlo"]
    att = []
    for sc_ in (1.0, 0.5, 0.25):
        a = modelrisk.pnl_attribution([{"K": 100.0, "T": 0.25, "call": True, "qty": -1.0}, {"K": 95.0, "T": 0.25, "call": False, "qty": 2.0}], 100.0, 100.0 * (1 + 0.04 * sc_), 0.02, 0.02 + 0.003 * sc_, 0.0, 6.0 * sc_ * sc_,
                                      [0.2, 0.22], [0.2 + 0.03 * sc_, 0.22 + 0.03 * sc_], shares=0.4)
        att.append({"scale": sc_, "actual": a["actual"], "unexplained": a["unexplained"], "residual_share": a["residual_share"]})
    return {"short_straddle_10_days": {k: sc[k] for k in ("full_revaluation", "taylor_gamma", "delta_normal", "taylor_rmse_vs_full", "delta_normal_rmse_vs_full")}, "attribution_scaling": att,
            "residual_ratio_halving": [att[0]["unexplained"] / att[1]["unexplained"], att[1]["unexplained"] / att[2]["unexplained"]]}


def study_validation() -> dict:
    r = pricing_validation.run_validation()
    return {"n": r["n"], "passed": r["passed"], "failed": r["failed"], "seconds": r["seconds"], "checks": {c["name"]: {"passed": c["passed"], "note": c.get("note", "")} for c in r["checks"]}}


STUDIES = {"svi": study_svi, "essvi": study_essvi, "localvol": study_localvol, "rough": study_rough, "swaps": study_swaps, "vrp": study_vrp, "dispersion": study_dispersion, "signals": study_signals, "hedging": study_hedging, "rl_samples": study_rl_samples,
           "mot": study_mot, "modelrisk": study_modelrisk, "scenarios_attribution": study_scenarios_attribution, "validation": study_validation}


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def run(only=None) -> dict:
    out = {"description": "Seeded SIMULATED studies behind docs/options_vol_lab.md; none is evidence about a market.", "studies": {}, "seconds": {}}
    for name, fn in STUDIES.items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        out["studies"][name] = _clean(fn())
        out["seconds"][name] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "options_studies.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--markdown", action="store_true", help="print the numbers block of the document from the existing JSON and exit")
    a = ap.parse_args()
    if a.markdown:
        sys.path.insert(0, str(ROOT / "scripts"))
        from options_studies_doc import markdown
        print(markdown(json.loads(Path(a.out).read_text())))
        raise SystemExit(0)
    res = run([s for s in a.only.split(",") if s] or None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, allow_nan=False))
    print(f"wrote {a.out}: {', '.join(f'{k} {v}s' for k, v in res['seconds'].items())}")
