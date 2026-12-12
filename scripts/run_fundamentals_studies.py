"""Reproducible studies behind docs/fundamentals_lab.md: python scripts/run_fundamentals_studies.py [--out reports/fundamentals_studies.json] [--quick]

Everything is seeded. Labels: HISTORICAL = the real SEC annual statements bundled for tests (3 companies, 2016 on); SIMULATED = a generated world with planted effects (a mechanism check); FOMC texts are real
public statements used only to exercise the text-change detector (they are not annual reports). No result here is evidence about a market or an alpha.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.fundamentals.lab import earnings as E  # noqa: E402
from src.fundamentals.lab import events as EV  # noqa: E402
from src.fundamentals.lab import factorlab as F  # noqa: E402
from src.fundamentals.lab import graph as G  # noqa: E402
from src.fundamentals.lab import identities as ID  # noqa: E402
from src.fundamentals.lab import surprise as S  # noqa: E402
from src.fundamentals.lab import textlab as T  # noqa: E402
from src.fundamentals.lab import valuation as V  # noqa: E402
from src.fundamentals.lab.book import StatementBook, simulate_world  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def identities_real():
    b = StatementBook.from_sec_fixtures()
    v = ID.validate(b, "2040-01-01")
    fails = [{k: c[k] for k in ("check", "ticker", "period_end", "relative", "severity")} for c in v["checks"] if c["status"] == "fail"]
    return {"label": "HISTORICAL: AAPL, WMT, JPM annual 2016 on", "summary": v["summary"], "failures": fails}


def beneish_study(quick):
    out = {"label": "SIMULATED world, 60 firms x 8 years, 10 planted manipulators from year 4"}
    aucs, late, null, fp = [], [], [], []
    for seed in range(3 if quick else 8):
        b = simulate_world(60, 8, seed, manipulators=10, manip_start=4)
        m = E.beneish(b, "2040-01-01").dropna(subset=["m_score"])
        aucs.append(E.auc(m["m_score"], m["ticker"].isin(b.truth)))
        l = m[m["period_end"] >= "2014-01-01"]
        late.append(E.auc(l["m_score"], l["ticker"].isin(b.truth)))
        fp.append(float(m[~m["ticker"].isin(b.truth)]["flag"].mean()))
        n = E.beneish(simulate_world(60, 8, seed), "2040-01-01").dropna(subset=["m_score"])
        null.append(E.auc(n["m_score"], n["ticker"].isin(b.truth)))
    out.update(auc_all_years=[round(float(np.mean(aucs)), 3), round(float(np.min(aucs)), 3)], auc_after_manipulation_starts=[round(float(np.mean(late)), 3), round(float(np.min(late)), 3)],
               auc_null_world=[round(float(np.mean(null)), 3), round(float(np.min(null)), 3), round(float(np.max(null)), 3)], false_flag_rate_honest_firms=round(float(np.mean(fp)), 4), seeds=len(aucs))
    real = E.beneish(StatementBook.from_sec_fixtures(), "2040-01-01").dropna(subset=["m_score"])
    out["real_filings"] = {"label": "HISTORICAL", "scored": int(len(real)), "tickers": sorted(real["ticker"].unique()), "share_below_cutoff": round(float((real["m_score"] < E.BENEISH_CUTOFF).mean()), 3),
                           "median_m": round(float(real["m_score"].median()), 3), "note": "JPM is a bank and is refused by design only when its sector is recorded; here no sector is stored, so its inputs are simply missing"}
    return out


def factor_study(quick):
    b = simulate_world(80, 12, 11, lag_jitter=75)
    names = list(F.FACTORS) + ["quality_composite"]
    ev = F.factor_events(b, names)
    dates = pd.date_range("2012-06-30", "2021-06-30", freq="ME")
    P = {n: F.factor_panel(ev, n, dates) for n in names}
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    rep = F.evaluate_family(P, pl["forward"], pl["returns"])
    top = [{k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in ("factor", "rank_ic", "p_raw", "p_holm", "survives_holm")} for r in rep["table"][:6]]
    from src.alphalab import orthogonal as ao
    inc = ao.incremental_ic(P["roa"], {"gross_profitability": P["gross_profitability"]}, pl["forward"])
    o = F.orthogonalise({k: P[k] for k in ("gross_profitability", "roa", "roe")})
    runs = 10 if quick else 40
    fw = 0
    for seed in range(runs):
        nl = F.planted_returns(P["gross_profitability"], 0.0, 0.05, 0.0, 100 + seed)
        r = F.evaluate_family(P, nl["forward"], nl["returns"])
        fw += any(x["survives_holm"] for x in r["table"])
    decay = {}
    for label, gamma, sigma in (("gamma_over_sigma_1", 0.03, 0.03), ("gamma_over_sigma_0.2", 0.01, 0.05), ("gamma_over_sigma_0.06", 0.003, 0.05)):
        for rho in (0.5, 0.7, 0.85):
            est, raw, rel = [], [], []
            for seed in range(3 if quick else 6):
                R = F.planted_event_returns(ev, "gross_profitability", pd.date_range("2011-01-31", "2022-12-31", freq="ME"), gamma, rho, sigma, seed)
                a = F.announcement_decay(ev, "gross_profitability", R)
                est.append(a["fit"]["half_life"])
                raw.append(a["fit_on_raw_ic"]["half_life"])
                rel.append(bool(a["fit"]["reliable"]))
            true = math.log(2) / -math.log(rho)
            decay[f"{label}/rho_{rho}"] = {"true_half_life_months": round(true, 3), "estimated_mean": round(float(np.nanmean(est)), 3), "relative_bias": round(float(np.nanmean(est)) / true - 1, 3),
                                           "untransformed_mean": round(float(np.nanmean(raw)), 3), "untransformed_relative_bias": round(float(np.nanmean(raw)) / true - 1, 3), "share_reliable": float(np.mean(rel))}
    flat = F.decay_report(P["gross_profitability"].reindex(dates), F.planted_returns(P["gross_profitability"].reindex(dates), 0.02, 0.05, 0.7, 1)["returns"], lags=(1, 2, 3, 6, 9, 12))
    return {"label": "SIMULATED: 80 firms x 12 years, annual factors on a point-in-time book, planted effect on gross_profitability (gamma 0.01, sigma 0.05)", "top_factors": top, "n_factors": len(P),
            "correlated_factor": {"roa_ic_before": round(inc["ic_before"]["mean"], 4), "roa_ic_after_removing_gross_profitability": round(inc["ic_after"]["mean"], 4), "share_kept": round(inc["share_kept"], 3)},
            "orthogonalisation": {"mean_abs_corr_before": round(o["mean_abs_correlation_before"], 3), "mean_abs_corr_after": float(f"{o['mean_abs_correlation_after']:.2e}")},
            "null_world_family_wise_false_positive": {"runs": runs, "rejections": int(fw), "rate": fw / runs, "wilson_95": wilson(fw, runs), "nominal": 0.05},
            "event_time_decay": decay, "lagged_ic_of_step_panel": {"ic_lag1": round(flat["curve"]["1"]["ic"], 4), "ic_lag12": round(flat["curve"]["12"]["ic"], 4)}}


def event_study(quick):
    runs = 40 if quick else 120
    out = {"label": "SIMULATED panels of 60 firms, one event each", "runs": runs}
    for mult in (1.0, 9.0):
        rej = {"bmp": 0, "patell": 0, "t": 0}
        for seed in range(runs):
            s = EV.simulate_panel(60, 700, 0.0, seed=1000 + seed, event_variance_mult=mult)
            r = EV.study(s["returns"], s["market"], s["events"])
            rej["bmp"] += r["tests"]["bmp"]["p"] < 0.05
            rej["patell"] += r["tests"]["patell_z"]["p"] < 0.05
            rej["t"] += r["tests"]["cross_sectional_t"]["p"] < 0.05
        out[f"type_one_error_variance_x{mult:g}"] = {k: {"rate": v / runs, "wilson_95": wilson(v, runs)} for k, v in rej.items()}
    for eff in (0.005, 0.01, 0.02):
        hit = 0
        for seed in range(runs):
            s = EV.simulate_panel(60, 700, eff, seed=2000 + seed)
            hit += EV.study(s["returns"], s["market"], s["events"])["tests"]["bmp"]["p"] < 0.05
        out[f"power_bmp_effect_{eff:g}"] = {"rate": hit / runs, "wilson_95": wilson(hit, runs)}
    return out


def nowcast_study(quick):
    from tests.test_fund_lab_research import _nowcast_world
    out = {"label": "SIMULATED quarterly series, 80 quarters; test of the indicator against the company's own-history model"}
    for name, coef in (("informative_indicator", 0.9), ("irrelevant_indicator", 0.0)):
        ratios, rej = [], 0
        runs = 10 if quick else 40
        for seed in range(runs):
            y, ind = _nowcast_world(coef if coef else 0.9, seed)
            if not coef:
                rng = np.random.default_rng(900 + seed)
                ind = pd.Series(np.exp(np.cumsum(0.02 * rng.standard_normal(len(y)))), index=y.index)
            r = S.nowcast_backtest(y, ind, min_train=20)
            ratios.append(r["ratio"])
            rej += r["dm"]["p_value"] < 0.05
        out[name] = {"mean_rmse_ratio": round(float(np.mean(ratios)), 3), "dm_rejection_rate": rej / runs, "wilson_95": wilson(rej, runs), "runs": runs}
    return out


def graph_study(quick):
    from src.alphalab.ic import ic_series
    out = {"label": "SIMULATED supply chain, 60 suppliers, 20 customers, 300 weeks"}
    for kappa in (0.4, 0.0):
        ts_ = []
        for seed in range(3 if quick else 8):
            sc = G.simulate_supply_chain(60, 20, 300, kappa, 0.05, seed)
            sig = G.customer_momentum(G.KnowledgeGraph().add(sc["links"]), sc["returns"])
            ic = ic_series(sig[sc["suppliers"]].dropna(how="all"), sc["returns"].shift(-1)[sc["suppliers"]], min_assets=10)
            ts_.append(float(ic.mean() / ic.std() * math.sqrt(len(ic))))
        out[f"kappa_{kappa:g}"] = {"t_mean": round(float(np.mean(ts_)), 2), "t_min": round(float(np.min(ts_)), 2), "t_max": round(float(np.max(ts_)), 2)}
    return out


def valuation_study():
    err = []
    rng = np.random.default_rng(0)
    for _ in range(200):
        g, r, n, gt = rng.uniform(-0.05, 0.25), rng.uniform(0.06, 0.15), int(rng.integers(1, 30)), rng.uniform(0.0, 0.04)
        ev = V.dcf_value(50.0, g, r, n, gt)
        try:
            err.append(abs(V.reverse_dcf(ev, 50.0, r, n, gt)["implied_growth"] - g))
        except V.ValuationError:
            continue
    vd = max(abs(V.value_driver(100, g, ro, w) - V.explicit_value_driver(100, g, ro, w)) / V.value_driver(100, g, ro, w) for g, ro, w in [(0.03, 0.12, 0.08), (0.05, 0.2, 0.09), (-0.02, 0.1, 0.07)])
    return {"label": "analytical checks", "reverse_dcf_round_trip_max_abs_error": float(max(err)), "n_round_trips": len(err), "value_driver_vs_explicit_sum_max_rel_error": float(vd)}


def text_study():
    fs = T.load_fomc(Path(__file__).resolve().parents[1] / "data" / "raw" / "text" / "fomc")
    consecutive = [T.compare(a["text"], b["text"], 0)["change_share"] for a, b in zip(fs[:-1], fs[1:])]
    far = [T.compare(fs[i]["text"], fs[i + 40]["text"], 0)["change_share"] for i in range(0, len(fs) - 40, 10)]
    return {"label": "real FOMC statements (HISTORICAL public texts, NOT annual reports): the detector exercised on real language", "n_statements": len(fs), "first": fs[0]["date"], "last": fs[-1]["date"],
            "consecutive_change_share": {"median": round(float(np.median(consecutive)), 3), "q10": round(float(np.quantile(consecutive, 0.1)), 3), "q90": round(float(np.quantile(consecutive, 0.9)), 3)},
            "forty_statements_apart": {"median": round(float(np.median(far)), 3), "n": len(far)}}


def confidence_study():
    rng = np.random.default_rng(3)
    true_acc = {"xbrl": 0.995, "html_table": 0.93, "pdf_text": 0.84, "pdf_ocr": 0.70, "ai_extract": 0.62}
    rows = []
    for method, acc in true_acc.items():
        for _ in range(800):
            ok = rng.uniform() < acc
            passed = int(rng.uniform() < (0.8 if ok else 0.2))
            failed = int(not passed and rng.uniform() < (0.05 if ok else 0.6))
            second = "agree" if rng.uniform() < 0.3 and ok else "disagree" if rng.uniform() < 0.1 and not ok else "none"
            rows.append((ID.confidence(method, None, passed, failed, second)["score"], float(ok)))
    a = np.array(rows)
    idx = rng.permutation(len(a))
    train, test = a[idx[:len(a) // 2]], a[idx[len(a) // 2:]]
    before = ID.calibration_report(test[:, 0], test[:, 1])
    cal = ID.calibration_report(train[:, 0], train[:, 1])["recalibration"]
    mapped = np.array([next((c["calibrated"] for c in cal if s <= c["score_up_to"]), cal[-1]["calibrated"]) for s in test[:, 0]])
    after = ID.calibration_report(np.clip(mapped, 0, 1), test[:, 1])
    return {"label": "SIMULATED extraction errors with known true accuracy per method (the heuristic weights are not calibrated on real filings)", "n": len(a), "held_out": {"ece_heuristic": round(before["ece"], 4), "brier_heuristic": round(before["brier"], 4),
            "ece_after_isotonic_recalibration": round(after["ece"], 4), "brier_after": round(after["brier"], 4)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/fundamentals_studies.json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    steps = [("identities_real_sec", lambda: identities_real()), ("beneish", lambda: beneish_study(a.quick)), ("factors", lambda: factor_study(a.quick)), ("event_study", lambda: event_study(a.quick)),
             ("nowcast", lambda: nowcast_study(a.quick)), ("customer_momentum", lambda: graph_study(a.quick)), ("valuation", valuation_study), ("text_fomc", text_study), ("confidence", confidence_study)]
    out = {"seed_note": "every study is seeded; --quick uses fewer repetitions", "quick": a.quick}
    for name, fn in steps:
        s = time.time()
        out[name] = fn()
        out[name]["seconds"] = round(time.time() - s, 1)
        print(f"{name}: {out[name]['seconds']} s", flush=True)
    out["total_seconds"] = round(time.time() - t0, 1)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", p)


if __name__ == "__main__":
    main()
