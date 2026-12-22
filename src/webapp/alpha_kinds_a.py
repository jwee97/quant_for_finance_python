"""Alpha Lab expansion, tabs ``ic``, ``factors`` and ``economics`` (MASTER_SPEC 13.0.01-18): request declarations and result builders over the tested modules in ``src/alphalab``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..alphalab import crowding as cr
from ..alphalab import economics as ec
from ..alphalab import ic as icm
from ..alphalab import interact as it
from ..alphalab import orthogonal as og
from ..alphalab import signal_eval as se
from ..alphalab.world import simulate_alpha_world
from .alpha_kinds_data import HORIZON, SOURCE, WORLD, make_ctx, signal_field, signals_field, wc
from .alpha_ml_common import Fld, Kind, Result, bars, df_heatmap, df_table, kv, line, table, text
from .api import ApiError
from src.utils.timeparse import as_timestamp

DATA = [SOURCE] + WORLD
ANN = 252.0


def _cum(x: pd.Series) -> np.ndarray:
    return np.cumsum(x.fillna(0.0).to_numpy())


def _book(ctx, name, sig, lag=1, scheme="zscore"):
    return ec.signal_book(sig, ctx.returns, lag, scheme)


# ===================================================================================================================== ic
def may_hand_on(ctx, name: str) -> bool:
    """A library signal may be offered to the Portfolio lab; an EXTERNAL one only when its origin is 'historical' AND that origin was verified by the Fundamentals Lab's panel token (a declared label never counts)."""
    if name != "external":
        return True
    rec = (ctx.info or {}).get("external_signal") or {}
    return rec.get("origin") == "historical" and bool(rec.get("origin_verified_by_token"))


def latest_cross_section(ctx, name: str, sig, rank_ic: float) -> dict | None:
    """The signal's most recent cross-section as z-scores with its date (what the Portfolio Construction Lab can take as an external alpha): only dates on which the signal is observed for at least five assets,
    standardised across assets on that date alone (no later information), with the provenance of the data it came from."""
    ok = sig.notna().sum(axis=1) >= 5
    if not ok.any():
        return None
    date = sig.index[ok.to_numpy()][-1]
    row = sig.loc[date].dropna().astype(float)
    sd = float(row.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0 or len(row) > 60:
        return None
    z = ((row - row.mean()) / sd).clip(-8, 8)
    return {"signal": name, "as_of": str(as_timestamp(date).date()), "source": ctx.source, "z": {str(k): float(v) for k, v in z.items()}, "rank_ic_mean": float(rank_ic) if np.isfinite(rank_ic) else None,
            "note": "z-scores of the last cross-section on which at least five assets have a value, standardised on that date alone; a hand-off carries settings, not a result"}


def run_cross_section(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    rep = se.rank_ic_report(sig, ctx.forward, p["horizon"], 5, p["winsor"])
    ir = se.ic_information_ratio(rep["series"]["rank"], p["horizon"], n_boot=150)
    r = rep["series"]["rank"]
    roll = r.rolling(63, min_periods=30).mean()
    blocks = [kv("Rank (Spearman) and Pearson IC with HAC inference", {"rank_ic": rep["rank_ic"], "pearson_ic": rep["pearson_ic"], "pearson_ic_winsorised": rep["pearson_ic_winsorised"],
                                                                      "pearson_over_rank": rep["pearson_over_rank"]}, "HAC t uses horizon - 1 Newey-West lags: overlapping forward windows make neighbouring ICs dependent."),
              kv("IC information ratio (mean IC / sd IC)", {"ir_per_period": ir["ir"], "ir_annualised": ir["ir_annualised"], "se_iid": ir["se_iid"], "se_hac": ir["se_hac"], "ci95_hac": ir["ci95_hac"], "ci95_bootstrap": ir["ci95_bootstrap"],
                                                           "hac_inflation": ir["hac_inflation"]}, "An IC IR is a property of the IC series; it is not a portfolio Sharpe ratio (that needs the breadth)."),
              line("Cumulative rank IC", r.index, {"cumulative IC": _cum(r)}, "date"), line("63-day mean rank IC", r.index, {"63-day mean IC": roll.to_numpy()}, "date")]
    truth = ""
    if ctx.sim and name == "signal_0":
        b = ctx.truth["betas"][0]
        rho = b / np.sqrt(sum(x * x for x in ctx.truth["betas"][:3]) + 1.0)
        truth = f" Truth in this world: population Pearson IC {rho:.4f}, Spearman {se.spearman_from_pearson(rho):.4f}."
    return Result(blocks, ctx.source, ctx.description, f"{name}: rank IC {rep['rank_ic']['mean']:.4f} (t {rep['rank_ic']['t']:.2f}), Pearson {rep['pearson_ic']['mean']:.4f}, IC IR {ir['ir']:.3f} per period." + truth,
                  notes=["An IC is a prediction statistic: association between a signal and a later return, not causation."], data={"handoff": latest_cross_section(ctx, name, sig, rep["rank_ic"]["mean"]) if may_hand_on(ctx, name) else None})


def run_time_series(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    r = se.time_series_ic(sig, ctx.forward, p["method"], min(60, max(20, len(sig) // 10)), p["horizon"], p["n_boot"], p["seed"])
    per = r["per_asset"].sort_values("t", key=abs, ascending=False).head(30)
    cs = icm.ic_series(sig, ctx.forward, "spearman", 5).dropna()
    blocks = [kv("Time-series IC (one correlation per asset, over time)", {"mean_ic": r["mean_ic"], "mean_ic_ci95_block_bootstrap": r["mean_ic_ci95"], "share_of_assets_positive": r["share_positive"], "pooled_within_asset_ic": r["pooled_within_ic"],
                                                                          "pooled_ci95": r["pooled_ci95"], "n_assets": r["n_assets"], "n_dates": r["n_dates"]},
                "The interval resamples DATES in blocks, which keeps the dependence between assets that a standard error over assets would ignore."),
              kv("For comparison: the cross-sectional (ranking) IC of the same signal", {"mean_rank_ic": float(cs.mean()), "n_dates": int(len(cs))}, "Ranking skill and timing skill are different things: a signal can have either without the other."),
              df_table("Assets with the largest |t| (the t treats n / horizon observations as independent)", per.round(5), "asset")]
    return Result(blocks, ctx.source, ctx.description, f"{name}: mean time-series IC {r['mean_ic']:.4f} (95% block-bootstrap interval {r['mean_ic_ci95'][0]:.4f} to {r['mean_ic_ci95'][1]:.4f}); cross-sectional rank IC {cs.mean():.4f}.")


def run_conditional(app, p) -> Result:
    extra = None
    if p["source"] == "simulated" and p["regime_flip"]:
        extra = {"betas": (p["strength"], 0.75 * p["strength"], 0.0, 0.0), "regime_betas": {0: (p["strength"], -p["strength"])}, "regime_stay": (0.98, 0.98)}
    ctx = make_ctx(app, p, extra)
    name, sig = ctx.pick(p["signal"])
    ic = icm.ic_series(sig, ctx.forward, "spearman", 5).dropna()
    st = p["state"]
    if st == "obs":
        if not ctx.sim or not p["regime_flip"]:
            raise ApiError("the 'obs' state exists only in a simulated world with regime_flip on")
        state, label = ctx.world["obs"], "a noisy observable of the hidden regime (simulated)"
    elif st == "market_vol":
        state, label = ctx.returns.mean(axis=1).rolling(21, min_periods=15).std(), "21-day volatility of the equal-weight market"
    else:
        state, label = (1 + ctx.returns.mean(axis=1)).rolling(63, min_periods=40).apply(np.prod, raw=True) - 1, "63-day return of the equal-weight market"
    r = se.conditional_ic(ic, state, p["n_bins"], p["horizon"], p["lag"], min(60, max(20, len(ic) // 8)))
    b = r["bins"]
    blocks = [df_table(f"IC by bin of {label} (point-in-time expanding quantiles, state lagged {p['lag']})", b.round(5), "bin"),
              bars("Mean IC by state bin", [f"bin {int(i)}" for i in b.index], b["mean_ic"].to_numpy()),
              kv("Top bin minus bottom bin, and the regression IC_t = a + b z(t-1)", {"top_minus_bottom": r["top_minus_bottom"], "regression": r["regression"]}, r["note"])]
    return Result(blocks, ctx.source, ctx.description, f"Top minus bottom bin IC: {r['top_minus_bottom']['difference']:.4f} (t {r['top_minus_bottom']['t']:.2f}); regression slope t {r['regression']['t']:.2f}. A conditional IC is an association estimated on the past, not a causal effect of the state.")


def run_decay(app, p) -> Result:
    extra = {"tau": (p["tau"], None, None, None), "phi": (0.0, 0.5, 0.5, 0.5)} if (p["source"] == "simulated" and p["tau"] > 0) else None      # an i.i.d. signal, so IC(k) shows the decay of the effect alone
    ctx = make_ctx(app, p, extra)
    name, sig = ctx.pick(p["signal"])
    lags = sorted(set(int(round(x)) for x in p["lags"]))
    rep = se.decay_report(sig, ctx.returns, lags, 5, p["n_boot"], p["seed"])
    f = rep["fit"]
    c = rep["curve"]
    blocks = [df_table("Lagged IC: the signal of date t against the one-period return of date t + k", c.round(5), "lag k"),
              line("IC(k) and the exponential fit", list(c.index), {"IC(k)": c["ic"].to_numpy(), "fit": np.array([float(rep["fitted"].get(k, np.nan)) for k in c.index])}, "lag k"),
              kv("Exponential decay IC(k) = IC(1) exp(-(k-1)/tau)", {**f, "half_life_ci95_block_bootstrap": rep["half_life_ci95"], "bootstrap_share_without_halflife": rep["bootstrap_share_without_halflife"]},
                 "half_life is NaN when the first-lag IC is not significant: a decay rate of noise is noise."),
              ]
    tr = f" Truth: tau = {p['tau']}, half-life {p['tau'] * np.log(2):.2f} periods." if ctx.sim and p["tau"] > 0 else ""
    hl = f["half_life"]
    if hl is not None and np.isfinite(hl) and all(np.isfinite(v) for v in rep["half_life_ci95"]):
        reading = f"First-lag IC {f['ic1']:.4f}; half-life {hl:.2f} periods (95% bootstrap interval {rep['half_life_ci95'][0]:.2f} to {rep['half_life_ci95'][1]:.2f})."
    else:
        reading = f"First-lag IC {f['ic1']:.4f}; no half-life is reported: the decay of an IC that is not distinguishable from zero (or that does not decay) is not a number worth reading."
    return Result(blocks, ctx.source, ctx.description, reading + tr,
                  notes=["Lagged IC mixes the decay of information with the persistence of the signal itself (a slowly changing signal keeps predicting the same return)."])


# ===================================================================================================================== factors
def _controls(ctx) -> dict:
    r = ctx.returns
    m = r.mean(axis=1)
    beta = r.rolling(126, min_periods=60).cov(m).div(m.rolling(126, min_periods=60).var(), axis=0)
    return {"beta": beta, "momentum": ctx.prices.shift(21) / ctx.prices.shift(252) - 1.0, "volatility": r.rolling(63, min_periods=40).std()}


def run_orthogonalise(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 2, 6)
    out = og.orthogonalise(sigs, p["method"], min_assets=min(8, max(4, ctx.returns.shape[1] // 2)))
    names = list(sigs)
    before = og.mean_signal_correlation(sigs)
    after = og.mean_signal_correlation(out)
    gram = []
    for t in out[names[0]].dropna(how="all").index[:: max(len(ctx.returns) // 40, 1)]:
        M = np.column_stack([out[k].loc[t].to_numpy() for k in names])
        ok = np.isfinite(M).all(axis=1)
        if ok.sum() > len(names) + 2:
            gram.append(np.abs(M[ok].T @ M[ok] / ok.sum() - np.eye(len(names))).max())
    rows = []
    for k in names:
        a = icm.ic_series(sigs[k], ctx.forward, "spearman", 5).dropna()
        b = icm.ic_series(out[k], ctx.forward, "spearman", 5).dropna()
        ha, hb = se.hac_mean(a.to_numpy(), p["horizon"] - 1), se.hac_mean(b.to_numpy(), p["horizon"] - 1)
        rows.append([k, ha["mean"], ha["t"], hb["mean"], hb["t"]])
    blocks = [df_heatmap("Mean cross-sectional correlation BEFORE", before.round(3)), df_heatmap("... and AFTER orthogonalisation", after.round(3)),
              table("Rank IC before and after (each signal's IC is what is left of it)", ["signal", "IC before", "t before", "IC after", "t after"], rows,
                    "Sequential: the first signal is kept and each later one is what the earlier ones do not explain, so ORDER MATTERS. Symmetric (Loewdin): the closest orthonormal set to the originals; order does not matter."),
              kv("Check", {"max_abs_deviation_of_Gram_matrix_from_identity": float(max(gram)) if gram else float("nan"), "dates_checked": len(gram)})]
    return Result(blocks, ctx.source, ctx.description, f"{p['method']} orthogonalisation of {', '.join(names)}: correlations go to 0 on every date; a signal that was mostly the others' information loses its IC.")


def _contaminated(app, p):
    """A simulated world in which signal_0 is contaminated by an asset exposure ``beta`` that also drives returns through a common shock."""
    ctx = make_ctx(app, p)
    if not ctx.sim:
        return ctx, None, None
    rng = np.random.default_rng(p["seed"] + 77)
    n = ctx.returns.shape[1]
    beta = pd.DataFrame(np.tile(rng.standard_normal(n), (len(ctx.returns), 1)), index=ctx.returns.index, columns=ctx.returns.columns)
    shock = pd.Series(p["market_vol"] * rng.standard_normal(len(ctx.returns)), index=ctx.returns.index)
    ctx.returns = ctx.returns + 0.01 * beta.mul(shock, axis=0)
    from .alpha_ml_common import compound_forward

    ctx.forward = compound_forward(ctx.returns, int(p["horizon"]))
    return ctx, beta, ctx.signals["signal_0"] + p["contamination"] * beta


def run_neutralise(app, p) -> Result:
    ctx, beta, dirty = _contaminated(app, p)
    if ctx.sim:
        controls, sig, name = {"beta": beta}, dirty, "signal_0 + contamination x beta"
        true_ic = icm.ic_series(ctx.signals["signal_0"], ctx.forward, "pearson", 5).dropna()
    else:
        pool = _controls(ctx)
        chosen = [c for c in (t.strip() for t in p["controls"].split(",")) if c]
        bad = [c for c in chosen if c not in pool]
        if bad or not chosen:
            raise ApiError(f"controls must be a list of {list(pool)}")
        controls = {c: pool[c] for c in chosen}
        name, sig = ctx.pick(p["signal"])
        true_ic = None
    clean = og.neutralise(sig, controls, min_assets=min(8, max(4, ctx.returns.shape[1] // 2)))
    meth = "pearson"
    before, after = icm.ic_series(sig, ctx.forward, meth, 5).dropna(), icm.ic_series(clean, ctx.forward, meth, 5).dropna()
    t0 = clean.dropna(how="all").index[len(clean.dropna(how="all")) // 2]
    resid = clean.loc[t0].dropna()
    orth = {c: float(abs((resid * controls[c].loc[t0].reindex(resid.index)).sum())) for c in controls}
    d = {"before": {"mean_ic": float(before.mean()), "sd_ic": float(before.std())}, "after": {"mean_ic": float(after.mean()), "sd_ic": float(after.std())}, "share_of_ic_kept": float(after.mean() / before.mean()) if before.mean() else float("nan"),
         "residual_dot_exposure_on_one_date": orth}
    if true_ic is not None:
        d["truth: IC of the uncontaminated signal_0"] = {"mean_ic": float(true_ic.mean()), "sd_ic": float(true_ic.std())}
    blocks = [kv("IC before and after neutralising (Pearson IC)", d, "A contaminating exposure that also drives returns adds a date-by-date swing to the IC (larger sd) that neutralising removes."),
              line("Rolling 63-day mean IC", before.index, {"before": before.rolling(63, min_periods=30).mean().to_numpy(), "after": after.reindex(before.index).rolling(63, min_periods=30).mean().to_numpy()}, "date")]
    return Result(blocks, ctx.source, ctx.description, f"{name}: IC {before.mean():.4f} -> {after.mean():.4f} after removing {', '.join(controls)}; IC sd {before.std():.3f} -> {after.std():.3f}.",
                  notes=["Neutralising removes LINEAR cross-sectional dependence on the controls date by date, using each date's cross-section only."])


def run_marginal(app, p) -> Result:
    ctx = make_ctx(app, p)
    nname, new = ctx.pick(p["new"])
    existing = ctx.pick_many(p["existing"], 1, 5)
    existing = {k: v for k, v in existing.items() if k != nname}
    if not existing:
        raise ApiError("the existing set must contain a signal other than the new one")
    bk = {k: _book(ctx, k, v)["gross"] for k, v in existing.items()}
    nb = _book(ctx, nname, new)["gross"]
    E = pd.DataFrame(bk).dropna()
    ms = og.marginal_sharpe(E, nb, p["hac_lags"])
    inc = og.incremental_ic(new, existing, ctx.forward, min(8, max(4, ctx.returns.shape[1] // 2)), p["horizon"])
    all_books = pd.concat([E, nb.rename(nname)], axis=1).dropna()
    loo = og.leave_one_out(all_books)
    blocks = [kv(f"Marginal squared Sharpe of {nname} against {', '.join(existing)} (exact identity: gain = (alpha / sigma_eps)^2)", {k: v for k, v in ms.items() if k != "betas"}, "Per-period quantities; multiply a squared Sharpe by 252 to annualise."),
              kv("Betas of the new book on the existing books", ms["betas"]),
              kv("Incremental IC: the new signal's IC after the existing signals are removed", inc),
              df_table("Leave-one-out: what each book adds to the best combination of all of them", loo.round(6), "book")]
    return Result(blocks, ctx.source, ctx.description, f"{nname} adds {ms['gain_sr2'] * ANN:.3f} to the best combination's annualised squared Sharpe (t {ms['t']:.2f}); {100 * ms['mean_explained_by_existing']:.0f}% of its mean return is explained by exposure to the existing books; it keeps {100 * inc['share_kept']:.0f}% of its IC after removing them.")


def run_redundancy(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 2, 8)
    rep = og.redundancy_report(sigs, p["threshold"], p["method"])
    blocks = [df_heatmap("Mean cross-sectional correlation", rep["corr"].round(3)), bars("Variance inflation factor (1 / (1 - R^2) of each signal on the others)", rep["vif"].index, np.minimum(rep["vif"].to_numpy(), 100)),
              kv("Clusters and effective number", {"clusters": "; ".join(", ".join(g) for g in rep["clusters"]), "redundant (not the first of a multi-signal cluster)": ", ".join(rep["redundant"]) or "none", "effective_number_of_signals": rep["effective_number"],
                                                  "participation_ratio": rep["participation_ratio"], "n_signals": rep["n_signals"]})]
    return Result(blocks, ctx.source, ctx.description, f"{rep['n_signals']} signals are about {rep['effective_number']:.2f} distinct ones; redundant: {', '.join(rep['redundant']) or 'none'}.")


def run_interactions(app, p) -> Result:
    ctx = make_ctx(app, p)
    an, a = ctx.pick(p["signal_a"])
    bn, b = ctx.pick(p["signal_b"])
    if an == bn:
        raise ApiError("choose two different signals")
    if ctx.sim and p["interaction"] > 0:
        za, zb = it._rank_z(a), it._rank_z(b)
        ctx.returns = ctx.returns + 0.01 * p["interaction"] * (za * zb).shift(1)
        from .alpha_ml_common import compound_forward

        ctx.forward = compound_forward(ctx.returns, int(p["horizon"]))
    n = ctx.returns.shape[1]
    nb = int(min(p["n_bins"], int(np.sqrt(n / 2.0))))                                            # a dependent double sort needs about 2 n_bins^2 assets per date
    if nb < 2:
        raise ApiError(f"{n} assets are too few for a double sort (at least 8 are needed)")
    warns = [f"only {n} assets: the double sort uses {nb} bins instead of {p['n_bins']}"] if nb < p["n_bins"] else []
    r = it.interaction_study(a, b, ctx.forward, nb, max(2 * nb + 3, min(20, int(0.6 * n))), p["horizon"])
    fm = r["fama_macbeth"]
    ds = r["double_sort"]
    blocks = [table("Fama-MacBeth: forward return rank on a, b and a x b (rank-normalised, date by date)", ["term", "mean coefficient", "HAC t", "n"], [[k, v["mean"], v["t"], v["n"]] for k, v in fm.items()]),
              table("Dependent double sort: a's spread inside the top and bottom bins of b", ["quantity", "mean", "HAC t"], [["spread of a when b is high", ds["spread_a_when_b_high"]["mean"], ds["spread_a_when_b_high"]["t"]],
                    ["spread of a when b is low", ds["spread_a_when_b_low"]["mean"], ds["spread_a_when_b_low"]["t"]], ["interaction contrast (high - low)", ds["contrast"]["mean"], ds["contrast"]["t"]]]),
              kv("Agreement", {"fama_macbeth_and_double_sort_agree_on_the_sign": r["agree"], "ic_of_a_when_b_high": ds["ic_a_when_b_high"], "ic_of_a_when_b_low": ds["ic_a_when_b_low"], "n_dates": r["n_dates"]})]
    if p["friedman"]:
        from sklearn.ensemble import GradientBoostingRegressor

        X = pd.concat([it._rank_z(s).stack().rename(k) for k, s in (("a", a), ("b", b), ("c", ctx.signals[[k for k in ctx.signals if k not in (an, bn)][0]]))], axis=1)
        y = it._rank_z(ctx.forward).stack().rename("y")
        D = pd.concat([X, y], axis=1).dropna()
        D = D.iloc[np.random.default_rng(p["seed"]).permutation(len(D))[:15000]]
        gb = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=p["seed"]).fit(D[["a", "b", "c"]].to_numpy(), D["y"].to_numpy())
        pairs = {"a,b": (0, 1), "a,c": (0, 2), "b,c": (1, 2)}
        h = {k: it.friedman_h2(gb.predict, D[["a", "b", "c"]].to_numpy(), i, j, 60, p["seed"])["h2"] for k, (i, j) in pairs.items()}
        blocks.append(kv("Friedman H^2 of a gradient-boosting model (a, b and a third signal c): 0 = additive, 1 = pure interaction", h, "Estimated on 60 rows of a model fitted on a pooled panel; it describes the FITTED model, and a boosting model fits noise interactions too."))
    return Result(blocks, ctx.source, ctx.description, f"Interaction coefficient t {fm['a_x_b']['t']:.2f}; double-sort contrast t {ds['contrast']['t']:.2f}; they {'agree' if r['agree'] else 'disagree'} in sign. Believe an interaction only when both measures agree and it survives the multiple-testing correction (the number of pairs tried counts).", warnings=warns)


def run_timing(app, p) -> Result:
    if p["source"] == "simulated":
        rng = np.random.default_rng(p["seed"])
        n = int(p["n_days"])
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + np.sqrt(1 - 0.49) * rng.standard_normal()
        r = np.zeros(n)
        r[1:] = 0.01 * (p["predictability"] * x[:-1] + rng.standard_normal(n - 1))
        idx = pd.bdate_range("2010-01-04", periods=n)
        factor, state = pd.Series(r, index=idx), pd.Series(x, index=idx, name="state")
        pop = p["predictability"] ** 2 / (p["predictability"] ** 2 + 1)
        desc = f"SIMULATED factor return with a planted predictable component: r(t+1) = 0.01 (b x(t) + e), b = {p['predictability']}; population R^2 = {pop:.4f}."
        src, exp_sign = "simulated", {"state": 1}
    else:
        ctx = make_ctx(app, {**p, "source": "platform"})
        name, sig = ctx.pick(p["signal"])
        factor = _book(ctx, name, sig)["gross"]
        st = p["state_var"]
        if st == "factor_momentum":
            state = factor.rolling(63, min_periods=40).mean().rename("factor_momentum")
        elif st == "factor_vol":
            state = factor.rolling(63, min_periods=40).std().rename("factor_vol")
        else:
            state = ctx.returns.mean(axis=1).rolling(63, min_periods=40).mean().rename("market_trend")
        desc, src, exp_sign = ctx.description + f" Factor: the dollar-neutral book of {name}; state: {st}.", "platform", None
        state = state.reindex(factor.index)
    es = exp_sign if (p["sign_restriction"] and exp_sign) else None
    r = it.factor_timing(factor, state, p["min_train"], p["refit_every"], es, p["cost_bps"])
    f = r["forecasts"]
    blocks = [kv("Out-of-sample forecasting of the factor's next return (walk-forward, expanding window)", {"oos_r2_vs_expanding_mean": r["oos_r2"], "clark_west": {k: r["clark_west"].get(k) for k in ("statistic", "p_value")}, "n_oos": r["n_oos"],
                                                                                                          "forecast_realised_correlation": r["mean_forecast_corr"], "last_coefficients": r["coefficients_last"]}, "OOS R^2 > 0 means the model beat the historical mean; Clark-West tests it for nested models."),
              kv("Timing strategy against the static factor (net of costs)", {"timing": r["timing"], "static_sharpe": r["static"]["sharpe"]}),
              line("Cumulative net return: timed versus static", f.index, {"timed (net)": _cum(r["net_returns"]), "static factor": _cum(factor)}, "date")]
    return Result(blocks, src, desc, f"OOS R^2 {r['oos_r2']:.4f}, Clark-West p {r['clark_west'].get('p_value', float('nan')):.3f}; timed Sharpe (net) {r['timing']['sharpe_net']:.2f} versus static {r['static']['sharpe']:.2f}. Most factor timing fails out of sample: read the OOS R^2 and the test, not the backtest line.",
                  notes=["Factor timing here is walk-forward and point in time; the forecast regression only uses returns that had already been realised."])


def _crowded_world(p):
    rng = np.random.default_rng(p["seed"])
    T, N, g = int(p["n_days"]), 60, 18
    f = rng.standard_normal(T)
    lam = np.where(np.arange(T) >= T // 2, p["crowding"], 0.0)
    R = 0.01 * rng.standard_normal((T, N))
    R[:, :g] += 0.01 * lam[:, None] * f[:, None]
    idx = pd.bdate_range("2014-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = pd.DataFrame(np.tile(np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)], (T, 1)), index=idx, columns=cols)
    return pd.DataFrame(R, index=idx, columns=cols), sig


def run_crowding(app, p) -> Result:
    if p["source"] == "simulated":
        R, sig = _crowded_world(p)
        desc = f"SIMULATED: 60 assets, 18 of them (the winners of the signal) share a common factor with loading {p['crowding']} from day {p['n_days'] // 2} on; before that none."
        src = "simulated"
    else:
        ctx = make_ctx(app, {**p, "source": "platform"})
        _, sig = ctx.pick(p["signal"])
        R, desc, src = ctx.returns, ctx.description, "platform"
    out = cr.comomentum(R.fillna(0.0) if src == "simulated" else R, sig, p["window"], p["share"], p["step"], 3 if src == "platform" else 4)
    blocks = [line("Comomentum: average pairwise correlation of market-adjusted returns within the winners, the losers and everything", out.index, {"winners": out["winner"].to_numpy(), "losers": out["loser"].to_numpy(), "all assets": out["all"].to_numpy()}, "date"),
              line("Expanding-window percentile of today's comomentum among its own past (point in time)", out.index, {"winners": out["percentile_winner"].to_numpy(), "losers": out["percentile_loser"].to_numpy()}, "date"),
              kv("Latest values", {"winner": float(out["winner"].iloc[-1]), "loser": float(out["loser"].iloc[-1]), "all": float(out["all"].iloc[-1]), "excess_winner": float(out["excess_winner"].iloc[-1]), "excess_loser": float(out["excess_loser"].iloc[-1]), "n_dates": int(len(out))})]
    return Result(blocks, src, desc, "Comomentum measures co-movement among the assets a signal holds. It is the IDEA of Lou and Polk applied to this universe, NOT a replication, and co-movement cannot tell crowding from a common exposure.",
                  notes=["With a small universe the extreme groups hold a handful of assets: the measure is noisy (see the interval of the latest values by varying the window)."])


def run_bets(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 2, 8)
    R = pd.DataFrame({k: _book(ctx, k, v)["gross"] for k, v in sigs.items()}).dropna()
    r = cr.alpha_bets(R)
    blocks = [df_heatmap("Correlation of the alpha books' returns", r["corr"].round(3)),
              kv("Independent bets", {"streams": r["n_streams"], "n_effective_equal_risk (K^2 / sum C)": r["n_effective"], "participation_ratio": r["participation_ratio"], "meucci_enb_equal_risk": r["enb_equal_risk"],
                                      "ir_equal_risk_combination": r["ir_equal_risk"], "ir_best_in_sample": r["ir_best_in_sample"], "mean_stand_alone_ir": r["mean_ir"], "n_implied_by_ir": r["n_implied_by_ir"]}, "The IR columns are annualised; n_implied_by_ir equals n_effective when every stream has the same IR."),
              bars("Stand-alone annualised IR of each book", r["ir_each"].index, r["ir_each"].to_numpy())]
    return Result(blocks, ctx.source, ctx.description, f"{r['n_streams']} alpha books are {r['n_effective']:.2f} independent bets (equal-risk diversification); the best in-sample combination has IR {r['ir_best_in_sample']:.2f} (optimistic: in-sample).")


# ===================================================================================================================== economics
def run_turnover(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    r = ec.turnover_report(sig, ctx.returns, p["lag"], p["scheme"])
    blocks = [kv("Turnover of the dollar-neutral, gross-1 book", {"one_way_turnover_per_period": r["turnover_per_period"], "per_year": r["turnover_per_year"], "traded_notional_per_year (purchases + sales, twice the one-way)": r["traded_per_year"], "implied_ar1_coefficient": r["implied_ar1_coefficient"], "rank_autocorrelation": {f"lag {k}": v for k, v in r["rank_autocorrelation"].items()},
                                                                  "position_half_life_periods": r["position_half_life"], "ar1_implied_turnover_sqrt((1-rho)/2)": r["ar1_implied_turnover"]},
                 "For a standardised AR(1) signal the one-way turnover of the gross-1 book is sqrt((1 - phi) / 2) per period (checked by simulation in the tests)."),
              line("Turnover per period (63-day mean)", r["series"].index, {"turnover": r["series"].rolling(63, min_periods=20).mean().to_numpy()}, "date"),
              bars("Turnover per year, by calendar year", r["by_year"].index, r["by_year"].to_numpy())]
    return Result(blocks, ctx.source, ctx.description, f"{name}: one-way turnover {r['turnover_per_year']:.1f} x capital per year; a position's half-life is {r['position_half_life']:.1f} periods.")


def run_breakeven(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    b = _book(ctx, name, sig, p["lag"])
    r = ec.breakeven_cost(b["gross"], b["turnover"], ANN, p["t_target"], 1, p["n_boot"], p["seed"])
    blocks = [kv("Break-even proportional cost (per unit of notional traded: every purchase and every sale pays it)", {"breakeven_bps": r["breakeven_bps"], "ci95_block_bootstrap_bps": r["ci95_bootstrap_bps"], f"largest_cost_with_net_t_at_least_{p['t_target']:g}_bps": r["cost_for_t_bps"],
                                                                                         "gross_ann_return": r["gross_ann_return"], "traded_notional_per_year (purchases + sales)": r["traded_per_year"], "n": r["n"]},
                 "Zero net return at c* = mean(gross) / mean(traded notional), the notional being purchases plus sales (sum of absolute weight changes, twice the one-way turnover); a round trip pays the cost twice. The t-target cost is the cost at which the net mean is still significant."),
              df_table("Net performance at a grid of costs", r["grid"].round(4), "cost bp"), line("Net annualised return against cost", list(r["grid"].index), {"net return": r["grid"]["ann_return"].to_numpy()}, "cost (bp)")]
    return Result(blocks, ctx.source, ctx.description, f"{name}: break-even cost {r['breakeven_bps']:.1f} bp (95% interval {r['ci95_bootstrap_bps'][0]:.1f} to {r['ci95_bootstrap_bps'][1]:.1f}); a usable alpha needs it comfortably above the cost it will really pay.")


def run_capacity(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    b = _book(ctx, name, sig, 1)
    sigma = float(ctx.returns.std().mean())
    c = p["linear_cost_bps"] * 1e-4
    try:
        cb = ec.capacity_for_book(b["gross"], b["turnover"], sigma, p["adv"], p["impact_coefficient"], c, p["floor_share"], ANN)        # T = TRADED notional (purchases + sales)
    except ValueError as e:
        return Result([text(f"{name}: {e}.", "warn")], ctx.source, ctx.description, "No capacity to compute.")
    g_ann, T, kappa, cf = cb["gross_alpha_per_year"], cb["traded_per_year"], cb["kappa"], cb["closed_form"]
    if cf is None:
        return Result([text(f"The gross annual return of {name}'s book is {g_ann:.4f} (not positive): there is no alpha to run, so no capacity to compute.", "warn")], ctx.source, ctx.description, "No positive gross alpha.")
    blocks = [kv("Inputs", {"gross_alpha_per_year": g_ann, "traded_notional_per_year (purchases + sales)": T, "linear_cost": c, "daily_volatility": sigma, "adv_aggregate": p["adv"], "impact_coefficient_k": p["impact_coefficient"], "kappa": kappa}, "ADV, k and the linear cost are ASSUMPTIONS (the platform holds no market-impact data)."),
              kv("Capacity (closed form: net(A) = g - T (c + kappa sqrt(A)))", cf)]
    if cf.get("A0"):
        A = np.logspace(np.log10(max(cf["A0"] * 1e-4, 1.0)), np.log10(cf["A0"] * 1.2), 60)
        net = g_ann - T * (c + kappa * np.sqrt(A))
        blocks.append(line("Net return and profit against capital (log grid)", list(A), {"net return": net, "profit / capital scale": A * net / A.max()}, "capital"))
    return Result(blocks, ctx.source, ctx.description, "Capacity is exact for the stated cost model and only as good as its assumptions; it is a HYPOTHETICAL figure." if cf.get("A0") else "The linear cost alone exceeds the alpha.",
                  notes=["The impact coefficient and ADV are hypotheses: change them and the capacity changes with their square."])


# ===================================================================================================================== registry
def _kinds() -> dict:
    sg = signal_field()
    return {
        "ic": [
            Kind("cross_section", "Rank IC, Pearson IC and IC information ratio", ("S13.0.01", "S13.0.02", "S13.0.03"), DATA + [sg, HORIZON, Fld("winsor", "Winsorise returns at (share)", "number", 0.01, 0.0, 0.1)], run_cross_section,
                 lambda p: 0.3 + 0.5 * wc(p), "Cross-sectional IC with HAC inference; Spearman versus Pearson; IC IR with an interval."),
            Kind("time_series", "Time-series IC", ("S13.0.01",), DATA + [sg, HORIZON, Fld("method", "Correlation", "select", "pearson", options=["pearson", "spearman"]), Fld("n_boot", "Block-bootstrap resamples", "int", 100, 20, 300)], run_time_series,
                 lambda p: 0.8 + 6e-8 * p["n_boot"] * (p["n_assets"] * p["n_days"] if p["source"] == "simulated" else 2e4), "Per-asset correlation over time (timing skill) with a date-block bootstrap."),
            Kind("conditional", "Conditional IC (point-in-time state bins)", ("S13.0.04",), DATA + [sg, HORIZON, Fld("state", "State variable", "select", "market_vol", options=["market_vol", "market_trend", "obs"], help="obs: the noisy regime observable of a simulated world with regime_flip"),
                 Fld("n_bins", "Bins", "int", 3, 2, 5), Fld("lag", "Lag of the state (periods)", "int", 1, 1, 21), Fld("regime_flip", "Simulated world: signal_0's sign flips with a hidden regime", "check", False, show=("source", ["simulated"]))], run_conditional,
                 lambda p: 0.3 + 0.7 * wc(p), "The IC by bins of a state known at the time; the regression of IC on the standardised state."),
            Kind("decay", "IC decay curve and half-life", ("S13.0.05", "S13.0.06"), DATA + [sg, Fld("lags", "Lags k (periods)", "nums", [1, 2, 3, 5, 8, 12, 21], 1, 126, n_min=3, n_max=10), Fld("n_boot", "Block-bootstrap resamples", "int", 60, 10, 300),
                 Fld("tau", "Simulated world: decay time constant of signal_0's effect (0 = one period)", "number", 5.0, 0.0, 60.0, show=("source", ["simulated"]))], run_decay,
                 lambda p: 0.5 + 3.5e-9 * p["n_boot"] * len(p["lags"]) * (p["n_assets"] * p["n_days"] if p["source"] == "simulated" else 2e4), "Lagged-IC curve, exponential fit, half-life with a bootstrap interval."),
        ],
        "factors": [
            Kind("orthogonalise", "Orthogonalise signals", ("S13.0.07",), DATA + [signals_field(), HORIZON, Fld("method", "Method", "select", "symmetric", options=["sequential", "symmetric"])], run_orthogonalise,
                 lambda p: 0.5 + 2.5 * wc(p), "Cross-sectional Gram-Schmidt or Loewdin orthogonalisation, date by date."),
            Kind("neutralise", "Neutralise against exposures", ("S13.0.08",), DATA + [sg, HORIZON, Fld("contamination", "Simulated: signal_0 + c x beta (c)", "number", 1.5, 0.0, 5.0, show=("source", ["simulated"])),
                 Fld("market_vol", "Simulated: size of the market shock that loads on beta", "number", 2.0, 0.0, 10.0, show=("source", ["simulated"])), Fld("controls", "Platform: controls (beta, momentum, volatility)", "text", "beta", hi=60, show=("source", ["platform"]))], run_neutralise,
                 lambda p: 0.5 + 1.5 * wc(p), "Weighted least squares residual of a signal on exposures, per date."),
            Kind("marginal", "Marginal alpha contribution", ("S13.0.09",), DATA + [signal_field("New signal", "new"), signals_field("existing", "auto", "Existing signals (names)"), HORIZON, Fld("hac_lags", "HAC lags for the intercept t", "int", 0, 0, 40)], run_marginal,
                 lambda p: 0.5 + 2.5 * wc(p), "Exact in-sample squared-Sharpe gain from adding a book, the intercept t and the incremental IC."),
            Kind("redundancy", "Alpha redundancy", ("S13.0.10",), DATA + [signals_field(), Fld("threshold", "Cluster at correlation", "number", 0.6, 0.2, 0.95), Fld("method", "Correlation", "select", "spearman", options=["spearman", "pearson"])], run_redundancy,
                 lambda p: 0.3 + 0.8 * wc(p), "Signal correlation, VIF, clusters and the effective number of distinct signals."),
            Kind("interactions", "Nonlinear factor interactions", ("S13.0.11",), DATA + [signal_field("Signal a", "signal_a"), signal_field("Signal b", "signal_b", "auto2"), HORIZON, Fld("n_bins", "Bins", "int", 3, 2, 5),
                 Fld("interaction", "Simulated: strength of a planted product term a x b in returns", "number", 0.3, 0.0, 2.0, show=("source", ["simulated"])), Fld("friedman", "Also fit gradient boosting and report Friedman H^2 (a job)", "check", False)], run_interactions,
                 lambda p: 1.0 + 2.0 * wc(p) + (5.0 if p["friedman"] else 0.0), "Fama-MacBeth product term, dependent double sort, and optionally the Friedman H statistic."),
            Kind("timing", "Factor timing", ("S13.0.12",), [SOURCE, signal_field(), Fld("state_var", "Platform: state variable", "select", "factor_momentum", options=["factor_momentum", "factor_vol", "market_trend"]),
                 Fld("n_days", "Simulated: days", "int", 2500, 500, 4000, show=("source", ["simulated"])), Fld("predictability", "Simulated: planted slope b (population R^2 = b^2/(1+b^2))", "number", 0.15, 0.0, 0.5, show=("source", ["simulated"])),
                 Fld("sign_restriction", "Campbell-Thompson sign restriction (simulated: slope must be positive)", "check", False), Fld("min_train", "Initial training days", "int", 250, 100, 1000), Fld("refit_every", "Refit every (days)", "int", 21, 5, 126),
                 Fld("cost_bps", "Cost per unit of position change (bp)", "number", 2.0, 0.0, 50.0), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)] , run_timing, lambda p: 0.5 + (p["n_days"] / 4000.0 if p["source"] == "simulated" else 1.0), "Walk-forward forecast of a factor's next return from a lagged state; OOS R^2 and Clark-West."),
            Kind("crowding", "Factor crowding (comomentum)", ("S13.0.13",), [SOURCE, signal_field(), Fld("n_days", "Simulated: days", "int", 900, 400, 3000, show=("source", ["simulated"])), Fld("crowding", "Simulated: loading of the winners' common factor from mid-sample on", "number", 1.0, 0.0, 3.0, show=("source", ["simulated"])),
                 Fld("window", "Window (days)", "int", 126, 40, 504), Fld("share", "Share of assets in each extreme group", "number", 0.3, 0.1, 0.5), Fld("step", "Every k-th date", "int", 10, 1, 63), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_crowding,
                 lambda p: 0.5 + (3000 / max(p["step"], 1)) * 0.0005, "Average pairwise correlation within the winners and losers of a signal, over time."),
            Kind("bets", "Effective independent bets", ("S13.0.14", "S13.0.15"), DATA + [signals_field()], run_bets, lambda p: 0.3 + 0.5 * wc(p), "How many independent bets the alpha books are, and the IR they imply."),
        ],
        "economics": [
            Kind("turnover", "Alpha turnover", ("S13.0.18",), DATA + [sg, Fld("lag", "Execution lag (periods)", "int", 1, 1, 10), Fld("scheme", "Weights", "select", "zscore", options=["zscore", "rank"])], run_turnover,
                 lambda p: 0.3 + 0.6 * wc(p), "One-way turnover, rank autocorrelation and the half-life of a position."),
            Kind("breakeven", "Break-even transaction costs", ("S13.0.17",), DATA + [sg, Fld("lag", "Execution lag", "int", 1, 1, 10), Fld("t_target", "Net t statistic to keep", "number", 2.0, 0.0, 6.0), Fld("n_boot", "Bootstrap resamples", "int", 200, 50, 400)], run_breakeven,
                 lambda p: 0.3 + 0.6 * wc(p), "The cost that zeroes the alpha, with an interval, and the net Sharpe ratio on a cost grid."),
            Kind("capacity", "Alpha capacity (hypothetical impact model)", ("S13.0.16",), DATA + [sg, Fld("adv", "Aggregate average daily volume of the universe (currency)", "number", 5e9, 1e6, 1e13), Fld("impact_coefficient", "Square-root-law coefficient k", "number", 1.0, 0.1, 5.0),
                 Fld("linear_cost_bps", "Linear cost (bp per unit traded)", "number", 2.0, 0.0, 100.0), Fld("floor_share", "Capacity = capital at which net is this share of gross", "number", 0.5, 0.05, 0.95)], run_capacity,
                 lambda p: 0.3 + 0.5 * wc(p), "Closed-form capacity under a linear-plus-square-root cost model: break-even, net-share and profit-maximising capital."),
        ],
    }


KINDS_A = _kinds
