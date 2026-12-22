"""ML Lab expansion, tabs ``ablation``, ``transfer`` and ``evaluation`` (MASTER_SPEC 14.0.01-14, 14.0.27 benchmarks): request declarations and result builders over ``src/mllab``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ml import transfer as tr
from ..mllab import ablate as ab
from ..mllab import core as cm
from ..mllab import economics as ec
from ..mllab import frontier as fr
from ..mllab import shift as sh
from ..mllab import uncertainty as un
from .alpha_ml_common import Fld, Kind, bars, df_table, histogram, kv, line, table, text
from .api import ApiError
from .ml_kinds_data import DATA, SOURCE, make_panel, manifest, model_field, models_field, names_of, panel_cost, parse_groups, parse_models, r10k, result, wf_cost
from src.utils.timeparse import as_timestamp


def _cum(x) -> np.ndarray:
    return np.cumsum(pd.Series(x).fillna(0.0).to_numpy())


def _first_test(panel: cm.Panel) -> int:
    return max(int(0.4 * len(panel.dates)), 120)


# ===================================================================================================================== ablation
def run_feature_ablation(app, p):
    panel = make_panel(app, p)
    groups = parse_groups(p["groups"], panel)
    r = ab.feature_ablation(panel, groups, p["model"], None, _first_test(panel), 42, p["n_boot"], p["seed"], p["permutation"])
    g = r["groups"]
    cols = ["delta_ic", "t", "ci95", "ic_without"] + (["perm_delta_ic", "perm_t", "perm_ci95"] if p["permutation"] else [])
    blocks = [kv("Full model (walk-forward, purged)", r["full"]), df_table("Value of each feature group (full model minus the model without it, same out-of-sample dates)", g[cols].astype(object), "group",
                                                                         "delta_ic: loss of daily rank IC when the group is REMOVED and the model refitted; perm_delta_ic: loss when the group is SHUFFLED within each test date in the fitted models. Duplicated features share credit: read both columns."),
              bars("Loss of IC when the group is removed (refit)", g.index, g["delta_ic"].astype(float).to_numpy())]
    truth = f" Truth: informative features are {panel.truth.get('informative')}." if panel.source == "simulated" else ""
    return result(blocks, panel, "feature_ablation", p, f"Full model IC {r['full']['ic']:.4f} (t {r['full']['ic_t']:.2f}). " + "; ".join(f"{k}: {v['delta_ic']:+.4f} (t {v['t']:.1f})" for k, v in g.iterrows()) + "." + truth)


def run_model_ablation(app, p):
    panel = make_panel(app, p)
    v, base = ab.component_variants(p["preset"], p["seed"])
    r = ab.model_ablation(panel, v, base, _first_test(panel), 42, 0, p["seed"])
    t = r["table"]
    blocks = [df_table(f"Variants that each remove one component of '{base}' (paired HAC test on the daily IC difference)", t, "variant", "loss_vs_baseline > 0: removing the component costs rank IC. A rank IC is blind to the SCALE of the forecast; oos_r2 is not."),
              bars("Loss of IC versus the full model", t.index, t["loss_vs_baseline"].astype(float).to_numpy())]
    return result(blocks, panel, "model_ablation", p, f"Baseline {base}: IC {t.loc[base, 'ic']:.4f}. Largest loss from removing a component: {t['loss_vs_baseline'].astype(float).idxmax()} ({t['loss_vs_baseline'].astype(float).max():.4f}).")


def run_ladder(app, p):
    target = p.get("target", "excess_ret")
    if target != "excess_ret" and p.get("source", "simulated") != "platform":
        raise ApiError(f"the {target} target families run on the platform data only (a ladder on a simulated panel says nothing about the platform's data): choose source platform")
    panel = make_panel(app, p)
    models = tuple(parse_models(p["models"], 2, 6))
    first_test = _first_test(panel)
    r = ab.benchmark_ladder(panel, models, first_test, 42, p["alpha"], None, p["seed"])
    t = r["table"]
    cols = ["ic", "ic_t", "oos_r2", "compared_with", "ic_gain", "t", "p_holm", "earns_complexity"]
    blocks = [df_table("Benchmark ladder: each model against the best simpler one", t[[c for c in cols if c in t.columns]], "model", "earns_complexity: the paired test (Holm over the rungs, one-sided) says it beats the best simpler model AND its own IC is positive. A model that does not earn it should not be used instead of its simpler rival."),
              line("Cumulative daily rank IC", r["preds"][models[0]].index.get_level_values(0).unique(), {m: _cum(cm.daily_ic(r["preds"][m], panel.y).reindex(r["preds"][models[0]].index.get_level_values(0).unique())) for m in models}, "date")]
    tmetrics = None
    if target != "excess_ret":
        from ..mllab import targets_eval as te

        tmetrics = {m: {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in te.target_metrics(target, r["preds"][m], panel).items()} for m in models}
        mt = pd.DataFrame({m: {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} for m, d in tmetrics.items()}).T
        note = {"rank": "rank IC / ICIR, the spread of REALISED forward returns between the top and bottom fifth by score, and day-to-day stability of the scores",
                "riskadj": "association with the volatility-scaled label, the spread and information ratio of that label, and the score's correlation with trailing volatility (a volatility ranking is not a risk-adjusted-return forecast)",
                "resid_ret": "residual IC, factor neutrality (correlation of the score with the benchmark loading and the loading of the long-short portfolio it defines) and the residual spread; ONE factor only (the benchmark): the platform has no point-in-time size, value or momentum factors",
                "sector_ret": "within-group ranking IC, sector-relative IC and the group-neutral spread; the platform's group map is STATIC (asset classes of the bundle), not point in time: the record carries classification_pit false"}[target]
        blocks.append(df_table(f"Target-family metrics: {target} ({panel.target_info.get('unit', '')})", mt.round(5), "model", note))
    earned = [m for m in models if bool(t.loc[m, "earns_complexity"])]
    if panel.source == "platform":                                              # the record the neural-training gate looks for (src/mllab/gate.py): a ladder on the platform's data at this horizon
        from ..mllab import gate as bench_gate
        from .ml_kinds_data import manifest as _mf

        mf = _mf("ladder", p, panel)
        extra = {}
        if target == "sector_ret":
            extra = {"groups_hash": bench_gate.groups_hash(panel.aux["groups"]), "classification_pit": False, "classification": "static group map of the bundle (not point in time)"}
        if target == "resid_ret":
            extra = {"benchmark": "equal_weight", "beta_window": 252, "factors": ["benchmark return (single factor)"]}
        bench_gate.record_ladder(app.root, int(p.get("horizon", 1)), models, r["best"], earned, mf["request_hash"], dataset=bench_gate.ladder_dataset(panel.prices, int(p.get("horizon", 1)), mf["data_hash"], target, extra),
                                 target_metrics=tmetrics, partition={"first_test": int(first_test), "step": 42, "purge": int(panel.horizon), "embargo": 0, "label_lag": 0, "n_dates": int(len(panel.dates))})
    return result(blocks, panel, "ladder", p, f"Best model by IC ({target}): {r['best']}. Models that earn their complexity over the best simpler rung: {', '.join(earned) or 'none'}.",
                  notes=["The gate is what S14.27 asks for: a complex architecture needs a meaningful benchmark and must beat it."] + ([f"Recorded for the {target} family at horizon {p.get('horizon', 1)}: it unlocks only a {target} target on this data."] if panel.source == "platform" and target != "excess_ret" else []))


def run_frontier(app, p):
    panel = make_panel(app, p)
    f = fr.complexity_frontier(panel, p["family"], None, _first_test(panel), 63, p["seed"])
    t = f["table"]
    blocks = [df_table("In-sample and out-of-sample rank IC along the complexity path", t.round(5), t.index.name or "complexity",
                       f"Best out of sample at {f['best']}; one-standard-error rule picks {f['one_se']} (the simplest within one standard error of the best)."),
              line("In-sample versus out-of-sample IC", list(t["complexity"]), {"in-sample": t["ic_in_sample"].to_numpy(), "out-of-sample": t["ic_out_of_sample"].to_numpy()}, "complexity"),
              line("Out-of-sample R^2 against the zero forecast (a rank IC is blind to the scale shrinkage controls)", list(t["complexity"]), {"OOS R^2": t["oos_r2"].to_numpy()}, "complexity")]
    return result(blocks, panel, "frontier", p, f"{p['family']}: out-of-sample IC peaks at {f['best']}; the one-SE choice is {f['one_se']}. The gap between the curves is the overfit.")


# ===================================================================================================================== transfer
def run_cross_market(app, p):
    if p["source"] == "simulated":
        w = sh.simulate_two_markets(p["similarity"], 20, p["n_days"], 5, p["strength"], seed=p["seed"])
        desc, src = f"SIMULATED two markets whose true coefficient vectors have correlation {w['coef_correlation']:.2f}.", "simulated"
        panel = None
        out = sh.cross_market(w, 0.5, 0.6, 1, p["alpha"], p["representation"], p["history_frac"])
    else:
        panel = make_panel(app, {**p, "horizon": 1})
        d = panel.dates
        assets = sorted(panel.assets)
        half = len(assets) // 2
        a_src, a_tgt = assets[:half], assets[half:]
        out = tr.run(panel.X, panel.y, d, a_src, a_tgt, source_end=d[int(0.5 * len(d))], eval_start=d[int(0.6 * len(d))], target_history_end=d[int(p["history_frac"] * len(d))], lag=0, horizon=1, representation=p["representation"], alpha=p["alpha"], min_assets=min(4, len(a_tgt)))
        desc, src = panel.features_info["description"] + f" Source: {a_src}; target: {a_tgt} (the two halves of the sorted tickers).", "platform"
    if out.get("eligibility") != "applied":
        raise ApiError(out.get("reason", "the transfer experiment is not eligible"))
    ic = out["ic"]
    blocks = [kv("Verdict", {"verdict": out["verdict"], "reason": out["reason"], "transfer_ic": out.get("transfer_ic"), "scratch_ic": out.get("scratch_ic"), "difference": out.get("difference", {}).get("value"), "difference_interval": out.get("difference", {}).get("interval")}),
              kv("Rank IC on the target domain (Newey-West)", {k: {"ic": v.get("value"), "interval": v.get("interval")} for k, v in ic.items()}), kv("Protocol", {"rows": out["rows"], "source_end": out["source_end"], "eval_start": out["eval_start"], "label_rule": out["label_rule"]}),
              text("Negative transfer is a result, not an error: a model learned in one market can hurt in another.")]
    from .alpha_ml_common import Result

    return Result(blocks, src, desc, f"{out['verdict']}: {out['reason']}", [], ["Disjoint source and target assets; the source model is fitted on rows whose labels had ended by the cutoff; the target is scored only afterwards."], {"manifest": manifest("cross_market", p, panel)})


def run_temporal(app, p):
    panel = make_panel(app, {**p}, concept_shift=bool(p["concept_shift"]) if p["source"] == "simulated" else False, shift_at=p["shift_at"]) if p["source"] == "simulated" else make_panel(app, p)
    r = sh.temporal_transfer(panel, p["model"], None, p["train_frac"], p["window"], p["seed"], p["refit_window"])
    t = r["table"]
    blocks = [df_table("Rank IC in each window after the fit: the frozen model against a model refitted on the last dates", t, "window"),
              line("IC by window", list(t["start"]), {"frozen since the first fit": t["ic_frozen"].to_numpy(), "refitted (rolling)": t["ic_refit"].to_numpy()}, "window start"),
              kv("Summary", {k: v for k, v in r.items() if k != "table"})]
    return result(blocks, panel, "temporal", p, f"Frozen model: IC {r['frozen_first_half']:.3f} in the first half of the later windows and {r['frozen_second_half']:.3f} in the second; refitted: {r['refit_mean']:.3f} on average.")


def run_domain_adaptation(app, p):
    if p["source"] == "simulated":
        w = sh.covariate_shift_world(4000, p["delta"], p["target_sd"], seed=p["seed"])
        r = sh.adapt_compare(w)
        rows = [["unadapted (fitted on the source)", r["mse_unadapted"]], ["importance-weighted", r["mse_importance"]], ["CORAL (second-order alignment)", r["mse_coral"]], ["oracle (fitted on target labels: not available in practice)", r["mse_oracle"]]]
        blocks = [table("Target-domain mean squared error of a linear model", ["method", "MSE on the target"], rows, f"Effective sample share of the importance weights: {r['ess_share']:.2f}."),
                  text("SIMULATED: y = sin(1.5 x) + noise, x ~ N(0,1) in the source and N(delta, sd^2) in the target. With delta = 0 and sd = 1 there is no shift and no method should help.")]
        from .alpha_ml_common import Result

        return Result(blocks, "simulated", f"SIMULATED covariate-shift regression (delta {p['delta']}, target sd {p['target_sd']}).", f"Target MSE: unadapted {r['mse_unadapted']:.4f}, importance-weighted {r['mse_importance']:.4f}, CORAL {r['mse_coral']:.4f}, oracle {r['mse_oracle']:.4f}.", [], [],
                      {"manifest": manifest("domain_adaptation", p, None)})
    panel = make_panel(app, p)
    d = panel.dates
    di = pd.Series(np.arange(len(d)), index=d).reindex(panel.X.index.get_level_values(0)).to_numpy()
    cut = int(0.6 * len(d))
    src_m = (di < cut - panel.horizon) & panel.y.notna().to_numpy()
    tgt_m = di >= cut
    Xs, ys, Xt = panel.X.to_numpy(float)[src_m], panel.y.to_numpy(float)[src_m], panel.X.to_numpy(float)[tgt_m]
    iw = sh.importance_weights(Xs, Xt)
    from sklearn.linear_model import Ridge

    base = Ridge(alpha=100.0).fit(Xs, ys)
    wm = Ridge(alpha=100.0).fit(Xs, ys, sample_weight=iw["weights"])
    cor = Ridge(alpha=100.0).fit(sh.coral(Xs, Xt, 1.0), ys)
    idx = panel.X.index[tgt_m]
    ic = {n: cm.score(pd.Series(m.predict(Xt), index=idx), panel.y[tgt_m], panel.horizon) for n, m in (("unadapted", base), ("importance-weighted", wm), ("CORAL", cor))}
    blocks = [table("Rank IC on the target era (labels used ONLY for this scoring)", ["method", "IC", "t", "OOS R2"], [[k, v["ic"], v["ic_t"], v["oos_r2"]] for k, v in ic.items()],
                    f"Source: the first 60% of dates (labels ended by the cutoff); target: the rest; effective sample share of the weights {iw['ess_share']:.2f}."),
              text("Unlabelled target features are the only target information the adapted models use.")]
    return result(blocks, panel, "domain_adaptation", p, "Importance weighting and CORAL change the fit only when the feature distribution shifted AND the model is misspecified; on real data the honest outcome is often no gain.")


def run_shift_detection(app, p):
    panel = make_panel(app, p, covariate_shift=p["covariate_shift"], shift_at=p["split_frac"]) if p["source"] == "simulated" else make_panel(app, p)
    r = sh.detect_shift(panel, p["split_frac"], p["n_perm"], p["seed"])
    f, pl = r["features"], r["block_plan"]
    blocks = [df_table(f"Per feature: reference before {r['cut']} against the rest (KS with effective sample sizes, BH across features)", f.astype(object).round(4), "feature"),
              kv("Joint tests on all features", {"c2st_logistic": {"auc": r["c2st"]["auc"], "p": r["c2st"]["p_value"]}, "c2st_gbm": {"auc": r["c2st_gbm"]["auc"], "p": r["c2st_gbm"]["p_value"]}, "mmd": {"mmd2": r["mmd"]["mmd2"], "p": r["mmd"]["p_value"], "bandwidth": r["mmd"]["bandwidth"]},
                                                  "rows": {"reference": r["n_ref"], "recent": r["n_new"]}}, "AUC 0.5 = indistinguishable; the permutation is over BLOCKS of consecutive dates (rows of neighbouring dates are dependent). No labels are used."),
              kv("Block permutation of the joint tests", {"feature_persistence_phi": pl["phi"], "block_length_dates": pl["block"], "block_length_needed_dates": pl["block_needed"], "blocks_reference": pl["n_blocks_reference"], "blocks_recent": pl["n_blocks_recent"],
                                                          "distinct_block_arrangements": r["c2st"]["distinct_arrangements"], "size_controlled": pl["size_controlled"]},
                 "Measured size of the joint tests by persistence is in docs/alpha_ml_lab.md; with very persistent features and a short history they are not size-controlled."),
              bars("PSI of each feature", f.index, f["psi"].astype(float).to_numpy())]
    warn = [pl["warning"]] if pl.get("warning") else []
    reading = f"C2ST AUC {r['c2st']['auc']:.3f} (p {r['c2st']['p_value']:.3f}); MMD p {r['mmd']['p_value']:.3f}; {int(f['bh_reject'].sum())} of {len(f)} features flagged."
    if warn:
        reading = "NOT SIZE-CONTROLLED (persistent features): read only the per-feature KS. " + reading
    return result(blocks, panel, "shift_detection", p, reading, warn)


# ===================================================================================================================== evaluation
def _state(panel: cm.Panel) -> pd.Series:
    """A causal market state: the trailing 21-date mean of the cross-sectional dispersion of REALISED labels, using only labels whose window had ended (shifted by the horizon)."""
    return panel.y.groupby(level=0).std().shift(int(panel.horizon)).rolling(21, min_periods=15).mean()


def run_regime(app, p):
    panel = make_panel(app, p, concept_shift=bool(p["concept_shift"]), shift_at=0.6) if p["source"] == "simulated" else make_panel(app, p)
    pred = cm.walk_forward(panel, lambda: cm.make_model(p["model"], None, p["seed"]), None, _first_test(panel), 42)
    st = _state(panel)
    r = ec.regime_ic(pred, panel.y, st, p["n_bins"], panel.horizon)
    ics = cm.daily_ic(pred, panel.y)
    blocks = [df_table("Out-of-sample IC by bin of a causal state (expanding quantiles of its own past)", r["bins"].round(5), "bin"), kv("Top minus bottom and the regression on the standardised state", {"top_minus_bottom": r["top_minus_bottom"], "regression": r["regression"]}),
              line("Cumulative daily IC", ics.index, {"IC": _cum(ics)}, "date")]
    return result(blocks, panel, "regime", p, f"Top bin minus bottom bin IC {r['top_minus_bottom']['difference']:.4f} (t {r['top_minus_bottom']['t']:.2f}). State: trailing 21-date mean of the cross-sectional dispersion of realised labels (only labels whose window had ended).",
                  notes=["A regime is a description of the past; an IC difference between regimes is an association, not a cause."])


def run_economic(app, p):
    panel = make_panel(app, p)
    names = parse_models(p["models"], 1, 5)
    ft = _first_test(panel)
    preds = {m: cm.walk_forward(panel, (lambda m=m: cm.make_model(m, None, p["seed"])), None, ft, 42) for m in names}
    rows = []
    for m, pr in preds.items():
        s = ec.economic_scores(pr, panel.y, p["gamma"], p["cost_bps"], p["cap"], panel.horizon)
        rows.append([m, s["mse"], s["mae"], s["directional"], s["utility"], s["gross_return"], s["turnover"], s["sharpe"], cm.score(pr, panel.y)["ic"]])
    blocks = [table("One set of out-of-sample forecasts under several losses", ["model", "MSE", "MAE", "directional loss", "net utility", "gross return", "turnover", "Sharpe", "rank IC"], rows,
                    "Lower is better for the first three columns; higher for the rest. The ranking by squared error can differ from the ranking by net utility.")]
    if p["train_utility"]:
        u = ec.utility_comparison(panel, p["gamma"], p["cost_bps"], p["cap"], ft, 42, p["seed"])
        blocks.append(table("Linear forecaster trained for squared error versus trained for NET utility (same position map, same windows)", ["training", "net utility", "turnover", "Sharpe", "MSE"],
                            [["squared error (OLS)", u["mse_trained"]["utility"], u["mse_trained"]["turnover"], u["mse_trained"]["sharpe"], u["mse_trained"]["mse"]], ["net utility", u["utility_trained"]["utility"], u["utility_trained"]["turnover"], u["utility_trained"]["sharpe"], u["utility_trained"]["mse"]]],
                            "Without costs or a binding cap the two trainings give the same forecast up to scale (exact identity); they differ only through costs and the cap."))
    return result(blocks, panel, "economic", p, "Economic losses re-rank models when position size and trading costs matter; utility training matters only through costs and caps.")


def _pit_values(pred, y, sigma) -> np.ndarray:
    """The probability integral transform of the outcomes under N(pred, sigma^2) (the values ``un.pit_uniformity`` summarises)."""
    from scipy import stats
    ok = pred.notna() & y.notna()
    return stats.norm.cdf((y[ok] - pred[ok]).to_numpy() / sigma)


def run_calibration(app, p):
    panel = make_panel(app, p, concept_shift=False, covariate_shift=0.0)
    pred = cm.walk_forward(panel, lambda: cm.make_model(p["model"], None, p["seed"]), None, _first_test(panel), 42)
    if p["vol_shock"] > 1.0 and p["source"] == "simulated":
        d = pred.index.get_level_values(0)
        cut = as_timestamp(panel.dates[int(0.5 * (len(panel.dates) + _first_test(panel)))])
        y = panel.y.copy()
        rng = np.random.default_rng(p["seed"] + 5)
        y = y + (d >= cut) * np.sqrt(p["vol_shock"] ** 2 - 1.0) * rng.standard_normal(len(y)) * float(panel.y.std())          # independent noise of sd sqrt(x^2 - 1) sd(y): the labels' total sd becomes x times its old value
        note = f" A volatility shock was added to the labels from {cut.date()}: independent noise sized so that their standard deviation is x{p['vol_shock']:g} what it was, to show what it does to coverage."
    else:
        y, note = panel.y, ""
    r = un.interval_report(pred, y, panel.horizon, p["level"], p["window"])
    sig = r["sigma_static"]
    pit = un.pit_uniformity(pred, y, sig)
    blocks = [table("Coverage of the claimed interval, by consecutive blocks of dates", ["interval", "overall", "Wilson low", "Wilson high"] + [f"block {i + 1}" for i in range(len(r["gaussian"]["by_block"]))],
                    [["static Gaussian"] + [r["gaussian"]["coverage"], r["gaussian"]["wilson"][0], r["gaussian"]["wilson"][1]] + r["gaussian"]["by_block"], ["rolling conformal"] + [r["conformal"]["coverage"], r["conformal"]["wilson"][0], r["conformal"]["wilson"][1]] + r["conformal"]["by_block"]], r["note"]),
              line("Coverage by date (63-date mean)", r["coverage_series"].index, {"static Gaussian": r["coverage_series"]["gaussian"].rolling(63, min_periods=20).mean().to_numpy(), "rolling conformal": r["coverage_series"]["conformal"].rolling(63, min_periods=20).mean().to_numpy()}, "date"),
              kv("Probability integral transform under N(pred, sigma^2)", pit, "uniform for a calibrated Gaussian forecaster"),
              histogram("Distribution of the probability integral transform (10 bins)", _pit_values(pred, y, sig), bins=10, xlabel="PIT value",
                        note="Flat means calibrated; a U shape means the intervals are too narrow, a hump in the middle too wide. The values are treated as independent, which is optimistic.")]
    return result(blocks, panel, "calibration", p, f"Claimed {p['level']:.0%}: static Gaussian covers {r['gaussian']['coverage']:.1%}, rolling conformal {r['conformal']['coverage']:.1%}." + note)


def run_ensemble(app, p):
    panel = make_panel(app, p)
    names = parse_models(p["models"], 2, 5)
    ft = _first_test(panel)
    preds = {m: cm.walk_forward(panel, (lambda m=m: cm.make_model(m, None, p["seed"])), None, ft, 42) for m in names}
    div = un.ensemble_diversity(preds, panel.y)
    dis = un.disagreement(preds, panel.y)
    blocks = [kv("Ambiguity decomposition (exact for equal weights)", {k: div[k] for k in ("ensemble_mse", "mean_member_mse", "ambiguity", "identity_gap", "mean_error_correlation", "mean_forecast_correlation", "variance_reduction", "ic_ensemble")}, "ensemble MSE = mean member MSE - ambiguity, exactly (identity_gap is rounding). Errors share the label noise, so their correlation is high even for diverse forecasts: the forecast correlation is the diversity."),
              table("Members", ["model", "MSE", "rank IC"], [[m, div["member_mse"][m], div["ic_members"][m]] for m in names]),
              kv("Disagreement", {"spearman_of_spread_with_abs_error": dis["corr_with_error"], "ensemble_ic_by_disagreement_tercile (0 = models agree)": dis["ic_by_tercile"], "pairwise_ic_correlation": dis["pairwise_ic_corr"]},
                 "If disagreement is informative the ensemble ranks better where the models agree.")]
    return result(blocks, panel, "ensemble", p, f"Ensemble MSE {div['ensemble_mse']:.4f} against members' mean {div['mean_member_mse']:.4f}; mean error correlation {div['mean_error_correlation']:.2f}; disagreement-error correlation {dis['corr_with_error']:.2f}.")


def _kinds() -> dict:
    D = DATA
    mdl = model_field()
    nb = lambda p: panel_cost(p)                                                                       # noqa: E731
    return {
        "ablation": [
            Kind("feature_ablation", "Feature ablation", ("S14.0.01",), D + [mdl, Fld("groups", "Feature groups (name: f0 | f1 ; other: f3)", "text", "auto", hi=200, help="auto: simulated, informative vs noise; platform, returns / volatility / trend"),
                 Fld("permutation", "Also permutation importance", "check", True), Fld("n_boot", "Bootstrap resamples", "int", 100, 20, 300)], run_feature_ablation,
                 lambda p: 1.0 + 1.3 * r10k(p) * wf_cost(p["model"]) * 4 + (0.5 * r10k(p) * wf_cost(p["model"]) if p["permutation"] else 0.0), "Refit and permutation ablation of feature groups, with intervals."),
            Kind("model_ablation", "Model ablation", ("S14.0.02",), D + [Fld("preset", "Components to remove", "select", "gbm", options=["gbm", "ridge"])], run_model_ablation, lambda p: 1.0 + 1.3 * r10k(p) * (1.4 if p["preset"] == "gbm" else 0.4), "Variants that each drop one component, paired against the full model."),
            Kind("ladder", "Linear versus nonlinear benchmarks (the gate)", ("S14.0.04", "S14.0.27"), D + [models_field("naive, ridge, forest, gbm"), Fld("alpha", "Level for the gate (Holm)", "number", 0.05, 0.001, 0.2),
                 Fld("target", "Target family (platform only)", "select", "excess_ret", options=["excess_ret", "rank", "riskadj", "resid_ret", "sector_ret"], help="excess_ret: the demeaned forward return; rank, riskadj, resid_ret, sector_ret: the approved forward-return-derived families, each with its own metrics. A ladder unlocks only its own family.")], run_ladder,
                 lambda p: 1.0 + 1.3 * r10k(p) * sum(wf_cost(m.strip()) for m in names_of(p["models"])), "Each model against the best simpler one; complex models must earn their complexity."),
            Kind("frontier", "Complexity frontier", ("S14.0.03",), D + [Fld("family", "Model family", "select", "ridge", options=list(fr.FAMILIES))], run_frontier, lambda p: 1.0 + 1.5 * r10k(p) * 6 * wf_cost(p["family"]), "In-sample versus out-of-sample IC along a complexity path; the one-standard-error rule."),
        ],
        "transfer": [
            Kind("cross_market", "Cross-market transfer", ("S14.0.05",), [SOURCE, Fld("similarity", "Simulated: correlation of the two markets' true coefficients", "number", 0.9, -1.0, 1.0, show=("source", ["simulated"])),
                 Fld("strength", "Simulated: signal-to-noise", "number", 0.35, 0.05, 1.0, show=("source", ["simulated"])), Fld("n_days", "Simulated: dates", "int", 600, 300, 1500, show=("source", ["simulated"])), Fld("alpha", "Ridge penalty", "number", 10.0, 0.01, 1e4),
                 Fld("representation", "Representation", "select", "model", options=["model", "pca"]), Fld("history_frac", "Target history available to the from-scratch model (share of the dates; short = the case transfer is for)", "number", 0.15, 0.05, 0.5),
                 Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_cross_market, lambda p: 1.5, "Source model fitted on one set of assets, scored on disjoint target assets after a cutoff, against a from-scratch model."),
            Kind("temporal", "Temporal transfer", ("S14.0.06",), D + [mdl, Fld("train_frac", "Fit on the first share of the dates", "number", 0.4, 0.2, 0.7), Fld("window", "Window (dates)", "int", 63, 21, 126), Fld("refit_window", "Refit model's rolling window (dates)", "int", 150, 60, 500),
                 Fld("concept_shift", "Simulated: flip the signal's sign at shift_at", "check", True, show=("source", ["simulated"])), Fld("shift_at", "Simulated: shift position (share)", "number", 0.7, 0.4, 0.9, show=("source", ["simulated"]))], run_temporal,
                 lambda p: 1.0 + 1.6 * r10k(p) * wf_cost(p["model"]), "A model fitted early, applied frozen to later windows, against refits."),
            Kind("domain_adaptation", "Domain adaptation", ("S14.0.07",), [SOURCE, Fld("delta", "Simulated: target mean shift", "number", 1.5, -3.0, 3.0, show=("source", ["simulated"])), Fld("target_sd", "Simulated: target sd", "number", 0.5, 0.2, 2.0, show=("source", ["simulated"])),
                 Fld("horizon", "Platform: label horizon", "int", 5, 1, 21, show=("source", ["platform"])), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_domain_adaptation, lambda p: 2.0, "Importance weighting and CORAL under covariate shift, with the no-shift control."),
            Kind("shift_detection", "Distribution shift detection", ("S14.0.08",), D + [Fld("split_frac", "Reference = dates before this share", "number", 0.6, 0.3, 0.8), Fld("n_perm", "Permutations", "int", 60, 20, 200),
                 Fld("covariate_shift", "Simulated: shift of every feature's mean after the split", "number", 1.0, 0.0, 3.0, show=("source", ["simulated"]))], run_shift_detection, lambda p: 2.0 + 0.22 * p["n_perm"], "PSI, KS (BH), classifier two-sample test and MMD on the features."),
        ],
        "evaluation": [
            Kind("regime", "Regime-conditioned evaluation", ("S14.0.09",), D + [mdl, Fld("n_bins", "Bins", "int", 3, 2, 5), Fld("concept_shift", "Simulated: flip the signal's sign at 60% of the sample", "check", False, show=("source", ["simulated"]))], run_regime,
                 lambda p: 1.0 + 1.3 * r10k(p) * wf_cost(p["model"]), "Out-of-sample IC by causal state bin with HAC tests."),
            Kind("economic", "Economic loss functions and utility-aware training", ("S14.0.10", "S14.0.11"), D + [models_field("naive, ridge, gbm"), Fld("gamma", "Risk aversion", "number", 5.0, 0.5, 50.0), Fld("cost_bps", "Cost (bp per unit of position change)", "number", 10.0, 0.0, 200.0),
                 Fld("cap", "Position cap", "number", 1.0, 0.1, 10.0), Fld("train_utility", "Also train a linear model for net utility", "check", True)], run_economic, lambda p: 1.0 + 1.3 * r10k(p) * (sum(wf_cost(m.strip()) for m in names_of(p["models"])) + (3.0 if p["train_utility"] else 0.0)), "MSE, MAE, directional loss and net mean-variance utility side by side; utility training."),
            Kind("calibration", "Uncertainty calibration", ("S14.0.12",), D + [mdl, Fld("level", "Interval level", "number", 0.9, 0.5, 0.99), Fld("window", "Conformal window (dates)", "int", 126, 40, 400), Fld("vol_shock", "Simulated: label volatility multiplied by x from mid-test on", "number", 2.0, 1.0, 5.0, show=("source", ["simulated"]))],
                 run_calibration, lambda p: 1.5 + 1.3 * r10k(p) * wf_cost(p["model"]) + 0.002 * p["n_days"], "Coverage with Wilson intervals of static Gaussian and rolling conformal intervals; PIT."),
            Kind("ensemble", "Model disagreement and ensemble diversity", ("S14.0.13", "S14.0.14"), D + [models_field("ridge, forest, gbm")], run_ensemble, lambda p: 1.0 + 1.4 * r10k(p) * sum(wf_cost(m.strip()) for m in names_of(p["models"])), "Exact ambiguity decomposition, error correlation, disagreement versus error."),
        ],
    }


KINDS_MA = _kinds
