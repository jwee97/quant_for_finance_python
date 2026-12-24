"""ML Lab expansion, tabs ``stability`` and ``training`` (MASTER_SPEC 14.0.15-26): request declarations and result builders over ``src/mllab`` (and the platform's HPO study, prospective ledger and sequential evidence)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..alphalab import lifecycle as lc
from ..ml import prospective as pr
from ..mllab import core as cm
from ..mllab import leakage as lk
from ..mllab import online as on
from ..mllab import stability as sb
from ..ops import hpo
from . import labauth as LA
from .alpha_ml_common import Fld, Kind, Result, bars, df_table, kv, line, table, text
from .api import ApiError
from .ml_kinds_data import DATA, make_panel, manifest, model_field, models_field, panel_cost, parse_groups, parse_models, r10k, result, wf_cost


def _cum(x) -> np.ndarray:
    return np.cumsum(pd.Series(x).fillna(0.0).to_numpy())


def _ft(panel: cm.Panel) -> int:
    return max(int(0.4 * len(panel.dates)), 120)


# ===================================================================================================================== stability
def run_features(app, p):
    panel = make_panel(app, p, concept_shift=bool(p["concept_shift"])) if p["source"] == "simulated" else make_panel(app, p)
    r = sb.feature_stability(panel, p["n_blocks"])["table"]
    show = r.drop(columns=["ic_by_block"]).astype(float)
    blocks = [df_table(f"Each feature over {p['n_blocks']} consecutive blocks of dates", show.round(4), "feature", "max_psi_vs_first: PSI of the worst later block against the first (above 0.25 is a large shift); ic_sign_consistency: share of blocks in which the feature's own IC has the overall sign."),
              table("The feature's own daily rank IC with the label, by block", ["feature"] + [f"block {i + 1}" for i in range(p["n_blocks"])], [[f] + list(r.loc[f, "ic_by_block"]) for f in r.index])]
    return result(blocks, panel, "features", p, "A feature whose relation to the label changes sign between blocks is unstable even when its distribution is not.")


def run_importance(app, p):
    panel = make_panel(app, p)
    r = sb.importance_stability(panel, p["model"], None, p["n_blocks"], p["top_k"], p["seed"])
    s = sb.stability_selection(panel, p["lasso_alpha"], p["n_subsamples"], 0.5, p["threshold"], p["seed"])
    blocks = [df_table(f"Importance of each feature in models fitted on {r['n_blocks']} disjoint blocks of dates ({r['method']})", r["importance"].round(4), "block"),
              kv("Agreement across blocks", {"kendall_w (1 = identical rankings; about 1/blocks if unrelated)": r["kendall_w"], "mean_pairwise_spearman": r["mean_pairwise_spearman"], "mean_top_k_jaccard": r["mean_top_k_jaccard"]}),
              bars("Mean importance", r["mean_importance"].index, r["mean_importance"].to_numpy()),
              bars(f"Stability selection: lasso selection frequency over {p['n_subsamples']} random halves of the dates", s["frequency"].index, s["frequency"].to_numpy()),
              kv("Stability selection summary", {"stable_features": ", ".join(s["stable"]) or "none", "mean_selected_q": s["mean_selected_q"], "mb_bound_expected_false_stable": s["mb_bound"], "threshold": s["threshold"]},
                 "The Meinshausen-Buhlmann bound q^2 / ((2 pi - 1) p) holds under their assumptions (exchangeability, a selector no worse than random): NOT checked here.")]
    return result(blocks, panel, "importance", p, f"Kendall W {r['kendall_w']:.2f} across blocks; stable features at {p['threshold']}: {', '.join(s['stable']) or 'none'}.")


def run_sensitivity(app, p):
    panel = make_panel(app, p)
    ft = _ft(panel)
    est, models = cm.walk_forward(panel, lambda: cm.make_model(p["model"], None, p["seed"]), None, ft, 63, return_models=True)
    sp, m = models[0]
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    X = panel.X.to_numpy(float)[np.isin(pos, sp.train)]
    t = sb.input_sensitivity(lambda A: m.predict(A), X, 0.25, 20, 3000, p["seed"])
    t.index = list(panel.X.columns)
    blocks = [df_table("Response of the fitted model's forecast to each input (training rows of the first fit)", t.round(5), "feature", "mean_abs_derivative: forecast change per standard deviation of the input; first_order_share: variance of the forecast explained by the input alone."),
              bars("First-order variance share", t.index, t["first_order_share"].to_numpy())]
    return result(blocks, panel, "sensitivity", p, "A pure interaction has first-order share near 0 and a large derivative: the share alone understates it.")


def run_robustness(app, p):
    panel = make_panel(app, p)
    r = sb.robustness_curve(panel, p["model"], None, tuple(p["eps"]), _ft(panel), p["seed"])
    t = r["table"]
    blocks = [df_table("Rank IC of the forecasts under an l_inf attack and under random noise of the same size (eps in standard deviations of the features)", t.round(5), "eps"),
              line("IC against perturbation size", list(t.index), {"clean": t["ic_clean"].to_numpy(), "attacked": t["ic_attacked"].to_numpy(), "random noise": t["ic_random"].to_numpy()}, "eps")]
    if r["coef_l1"] is not None:
        blocks.append(kv("Linear model closed form", {"max forecast change at eps = eps x |w|_1": r["coef_l1"], "note": "for a linear forecaster the worst case within the l_inf ball changes the forecast by exactly eps |w|_1 (checked in the tests)"}))
    return result(blocks, panel, "robustness", p, "Perturbations are on standardised features. An attack is the worst case; random noise of the same size is the typical case: the gap is the model's adversarial fragility.")


# ===================================================================================================================== training
def run_hpo(app, p):
    panel = make_panel(app, {**p, "horizon": 1}) if p["source"] == "simulated" else make_panel(app, p)
    n = len(panel.dates)
    search_n = int(p["search_frac"] * n)
    sub = cm.Panel(panel.X[panel.X.index.get_level_values(0) < panel.dates[search_n]], panel.y[panel.y.index.get_level_values(0) < panel.dates[search_n]], panel.horizon, panel.dates[:search_n], panel.assets, panel.truth, panel.source)
    lo, hi = {"ridge": (1e-2, 1e5), "gbm": (1, 6), "tree": (1, 8), "mlp": (2, 48)}[p["model"]]
    space = {"c": hpo.LogFloat(lo, hi) if p["model"] == "ridge" else hpo.Int(int(lo), int(hi))}
    ft = max(int(0.4 * search_n), 100)

    def book(pred):
        d = pred.dropna()
        w = d.groupby(level=0).transform(lambda s: (s - s.mean()) / max(s.abs().sum(), 1e-12))
        return (w * sub.y.reindex(w.index)).groupby(level=0).sum() / max(panel.horizon, 1)

    def objective(params):
        c = params["c"]
        pred = cm.walk_forward(sub, lambda: cm.make_model(p["model"], c, p["seed"]), None, ft, 60)
        return cm.score(pred, sub.y, panel.horizon)["ic"], book(pred)

    st = hpo.Study(space, "maximize", p["seed"])
    st.optimize(objective, p["n_trials"], p["method"])
    tab = st.to_frame()
    best = st.best
    rep = None
    try:
        rep = st.selection_report(n_boot=200)
    except ValueError as e:
        rep = {"note": str(e)}
    # the chosen setting against the median setting on the dates the search never saw
    tail = cm.Panel(panel.X, panel.y, panel.horizon, panel.dates, panel.assets, panel.truth, panel.source)
    final_first = search_n + panel.horizon
    ic_best = cm.score(cm.walk_forward(tail, lambda: cm.make_model(p["model"], best.params["c"], p["seed"]), None, final_first, 60), panel.y, panel.horizon)
    med = float(np.median([t.params["c"] for t in st.trials if t.error is None]))
    ic_med = cm.score(cm.walk_forward(tail, lambda: cm.make_model(p["model"], med, p["seed"]), None, final_first, 60), panel.y, panel.horizon)
    blocks = [df_table(f"Trials ({st.n_trials}; every look counts), search window = first {int(100 * p['search_frac'])}% of the dates", tab.round(5), "trial"),
              kv("Selection report: how much of the winner is selection?", rep or {}, "deflated Sharpe, PBO and Romano-Wolf from the trials' own return streams (book Sharpe on the search window)."),
              kv("The chosen setting on the dates the search never saw", {"chosen": best.params["c"], "ic_chosen_final": ic_best["ic"], "t_chosen_final": ic_best["ic_t"], "median_setting": med, "ic_median_setting_final": ic_med["ic"], "ic_chosen_in_search": best.value},
                 "A search window score is biased upward by selection; the final-window score of the chosen setting is the honest number.")]
    return result(blocks, panel, "hpo", p, f"Best in search: {best.params['c']:.4g} (IC {best.value:.4f}); on the later dates {ic_best['ic']:.4f} against {ic_med['ic']:.4f} for the median setting.", notes=["The final window is later PLATFORM TRAIN/VALIDATION data, not the protected test or forward segments."])


def run_nested(app, p):
    panel = make_panel(app, p)
    groups = parse_groups(p["groups"], panel)
    if len(groups) < 2:
        raise ApiError("nested selection needs at least two candidate feature groups")
    ft = _ft(panel)
    r = lk.nested_tuned_walk_forward(panel, groups, ft, 42, p["inner_frac"])
    oos = {n: cm.walk_forward(panel, lambda: cm.make_model("ridge"), fs, ft, 42) for n, fs in groups.items()}
    sc = {n: cm.score(v, panel.y, panel.horizon) for n, v in oos.items()}
    best = max(sc, key=lambda n: sc[n]["ic"])
    nested = cm.score(r["pred"], panel.y, panel.horizon)
    ch = pd.Series(r["chosen"]).value_counts()
    blocks = [table("Out-of-sample IC", ["pipeline", "IC", "t"], [["nested temporal validation (choice made on an inner window of each training block)", nested["ic"], nested["ic_t"]]] + [[f"candidate '{n}' alone", v["ic"], v["ic_t"]] for n, v in sc.items()] + [[f"best candidate picked on these test scores ('{best}')", sc[best]["ic"], sc[best]["ic_t"]]],
                    "The last row is the leaky way of choosing: it picks the winner by the very scores it reports."),
              bars("How often each candidate was chosen by the nested procedure", ch.index, ch.to_numpy())]
    return result(blocks, panel, "nested", p, f"Nested IC {nested['ic']:.4f}; picking the best candidate on the test scores would have reported {sc[best]['ic']:.4f}.", notes=["Nested temporal validation: the outer test block takes no part in the choice (tested by rewriting the test labels)."])


def run_repro(app, p):
    panel = make_panel(app, p)
    a = cm.score(cm.walk_forward(panel, lambda: cm.make_model(p["model"], None, p["seed"]), None, _ft(panel), 42), panel.y, panel.horizon)
    panel2 = make_panel(app, p)
    b = cm.score(cm.walk_forward(panel2, lambda: cm.make_model(p["model"], None, p["seed"]), None, _ft(panel2), 42), panel2.y, panel2.horizon)
    ma, mb = manifest("repro", p, panel), manifest("repro", p, panel2)
    same = a == b and ma["data_hash"] == mb["data_hash"]
    blocks = [kv("Run manifest", ma), table("Two independent runs of the same request", ["run", "IC", "t", "OOS R2", "data hash"], [["first", a["ic"], a["ic_t"], a["oos_r2"], ma["data_hash"]], ["second", b["ic"], b["ic_t"], b["oos_r2"], mb["data_hash"]]]),
              text(("The two runs agree exactly: same data hash and identical scores." if same else "The runs DIFFER: something in the pipeline is not deterministic."), "note" if same else "warn")]
    return result(blocks, panel, "repro", p, "Identical" if same else "NOT reproducible", [] if same else ["the two runs of the same request differ"])


def run_champion(app, p):
    panel = make_panel(app, p)
    ft = _ft(panel)
    a = cm.walk_forward(panel, lambda: cm.make_model(p["champion"], None, p["seed"]), None, ft, 42)
    b = cm.walk_forward(panel, lambda: cm.make_model(p["challenger"], None, p["seed"]), None, ft, 42)
    r = on.champion_challenger(a, b, panel.y, panel.horizon, p["alpha"])
    blocks = [kv("Anytime-valid comparison of daily rank ICs (loss = (1 - IC)/2, bound 1 declared in advance)", {"verdict": r["verdict"], "n_dates_used": r["n"], "mean_ic_champion": r["mean_ic_champion"], "mean_ic_challenger": r["mean_ic_challenger"],
                                                                                                           "champion_better_first_index": r["a_better_first_index"], "challenger_better_first_index": r["b_better_first_index"]}),
              line("log10 e-value: evidence that the champion / the challenger is better", range(len(r["log10_e_champion_better"])), {"champion better": r["log10_e_champion_better"], "challenger better": r["log10_e_challenger_better"]}, "date index (every horizon-th date)")]
    return result(blocks, panel, "champion", p, f"Verdict: {r['verdict']} (A = champion {p['champion']}, B = challenger {p['challenger']}). The e-processes may be watched as they accumulate.", notes=["Group-sequential alpha spending on a predeclared schedule exists in src/ml/champion.py (registry based); this comparison is the anytime-valid alternative."])


def run_online(app, p):
    panel = make_panel(app, p, concept_shift=bool(p["concept_shift"]), shift_at=0.55) if p["source"] == "simulated" else make_panel(app, p)
    ft = _ft(panel)
    rows, curves = [], {}
    for lam in p["lams"]:
        pred = on.online_ridge(panel, lam, p["alpha"], ft)
        ic = cm.daily_ic(pred, panel.y)
        late = ic[ic.index >= panel.dates[int(0.7 * len(panel.dates))]]
        rows.append([f"online ridge, forgetting {lam:g}", float(ic.mean()), float(late.mean())])
        curves[f"lambda {lam:g}"] = _cum(ic)
        idx = ic.index
    preds = {m: cm.walk_forward(panel, (lambda m=m: cm.make_model(m, None, p["seed"])), None, ft, 42) for m in ("naive", "ridge")}
    eg = on.expert_aggregation({**preds, "online": on.online_ridge(panel, p["lams"][0], p["alpha"], ft)}, panel.y, panel.horizon)
    blocks = [table("Mean daily rank IC: all dates after the start, and the last 30% of the dates", ["learner", "IC", "IC late"], rows), line("Cumulative IC", idx, curves, "date"),
              kv("Hedge over experts (naive, walk-forward ridge, online ridge)", {"learner_loss": eg["learner_loss"], "best_expert_loss": eg["best_model_loss"], "regret": eg["regret"], "regret_bound_sqrt(T ln N / 2)": eg["bound_no_delay"], "mean_ic_aggregate": eg["mean_ic_aggregate"]},
                 "The regret bound holds for ANY loss sequence (losses (1 - IC)/2 in [0, 1]); with a label horizon above 1 the feedback is delayed and the bound is a guide.")]
    return result(blocks, panel, "online", p, "Forgetting helps after a drift and costs a little in a stable world; both are shown by the late-window column.")


def run_decay(app, p):
    panel = make_panel(app, p, concept_shift=bool(p["concept_shift"]), shift_at=p["shift_at"]) if p["source"] == "simulated" else make_panel(app, p)
    pred = cm.walk_forward(panel, lambda: cm.make_model(p["model"], None, p["seed"]), None, _ft(panel), 126, "rolling", rolling=2000)
    r = on.model_decay(pred, panel.y, p["burn_in"], p["delta_sigma"], p["arl0"], panel.horizon, p["seed"])
    c, e = r["cusum"], r["e_detector"]
    blocks = [kv("Alarms", {"reference_mean_ic": r["reference"]["mean"], "monitored_mean_ic": r["monitored_mean_ic"], "cusum": {"alarm_date": c["alarm_date"], "estimated_change_date": c["estimated_change_date"], "h": c["h"]},
                            "e_detector": {"alarm_date": e["alarm_date"], "estimated_change_date": e["estimated_change_date"], "guarantee": e["guarantee"]}}, "Reference from the first burn-in ICs only; estimated, so run-length guarantees are approximate."),
              line("CUSUM statistic for a decrease of the model's IC", c["path"].index, {"S": c["path"].to_numpy(), "h": np.full(len(c["path"]), c["h"])}, "date"), line("Monitored IC (63-date mean)", r["ics"].index, {"IC": r["ics"].rolling(min(63, max(len(r["ics"]) // 5, 5)), min_periods=5).mean().to_numpy()}, "date")]
    sh = panel.truth.get("shift_date") if panel.source == "simulated" else None
    return result(blocks, panel, "decay", p, f"CUSUM alarm {c['alarm_date']}; e-detector alarm {e['alarm_date']}" + (f"; the simulated concept shift is at {sh}." if sh else "."))


def run_continual(app, p):
    rng = np.random.default_rng(p["seed"])
    F = p["n_features"]
    thetas = [np.eye(F)[k % F] * (1.0 if k % 2 == 0 else -1.0) for k in range(p["n_tasks"])]
    tasks = []
    for th in thetas:
        X = rng.standard_normal((p["n"], F))
        tasks.append((X, X @ th + p["noise"] * rng.standard_normal(p["n"])))
    rows, mats = [], {}
    for s in ("finetune", "replay", "ewc", "joint"):
        r = on.continual_linear(tasks, s, p["lam"], p["replay_frac"], seed=p["seed"])
        rows.append([s, r["mean_forgetting"]] + [r["mse"][-1, j] for j in range(len(tasks))])
        mats[s] = r["mse"]
    blocks = [table("Forgetting (loss on earlier tasks after the last, minus right after learning them) and final loss on each task", ["strategy", "mean forgetting"] + [f"final MSE task {j + 1}" for j in range(len(tasks))], rows,
                    "SIMULATED sequential linear tasks, each relevant to a different feature. joint = all tasks at once (a compromise, no forgetting by order); ewc uses the exact quadratic penalty."),
              df_table("Fine-tuning: MSE on every task (columns) after learning each task in turn (rows)", pd.DataFrame(mats["finetune"], columns=[f"task {j + 1}" for j in range(len(tasks))], index=[f"after task {k + 1}" for k in range(len(tasks))]).round(4), "")]
    return Result(blocks, "simulated", f"SIMULATED continual-learning problem: {p['n_tasks']} linear tasks, {F} features.", "Fine-tuning forgets; replay and elastic weight consolidation limit it at the cost of fit on the newest task.", [], [], {"manifest": manifest("continual", p, None)})


def run_prospective(app, p):
    prov = getattr(app, "alpha_ml_registry_provider", None)
    if prov is None:
        raise ApiError("the prospective ledger is not available in this build")
    reg = prov()
    panel = make_panel(app, {**p, "source": "platform"})
    name = p["name"].strip()
    if not name:
        raise ApiError("name the model")
    sv = f"model:{name}@{p['version'].strip()}"
    if p["action"] == "commit":
        ft = len(panel.dates) - 1
        est = cm.make_model(p["model"], None, 0)
        di = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
        tr_m = (di < ft - panel.horizon) & panel.y.notna().to_numpy()
        est.fit(panel.X.to_numpy(float)[tr_m], panel.y.to_numpy(float)[tr_m])
        last = panel.dates[-1]
        rows = panel.X[panel.X.index.get_level_values(0) == last]
        f = pd.Series(est.predict(rows.to_numpy(float)), index=rows.index.get_level_values(1))
        with LA.privileged(app, "ml.prospective.commit", ["ledger:" + sv], f"decision {last.date()} horizon {panel.horizon}", "ml_lab_ui") as auth:                  # an authenticated operator (policy 'operator', the default) or the labelled local-dev path
            res = pr.commit(reg, strategy_version=sv, decision_ts=last, universe_version="platform-default", horizon=panel.horizon, forecasts={str(k): float(v) for k, v in f.items()}, data_cutoff=last, fit_cutoff=panel.dates[ft - panel.horizon], model_created=None, actor=auth.actor)
            res = {**res, **auth.label()}
        blocks = [kv("Commitment written to the platform's immutable ledger", res), text("A commitment counts as prospective only if it was made before its outcome could be observed AND the model artifact existed before it. A model fitted now on bundled history for a past date is a replay and never counts.", "warn")]
        return result(blocks, panel, "prospective", p, f"Committed {sv} for {last.date()}: {res.get('classification', res.get('status'))}.", source="platform")
    if p["action"] == "settle_due":
        n_ok = n_wait = 0
        with LA.privileged(app, "ml.prospective.settle", ["ledger:" + sv], "settle due commitments", "ml_lab_ui") as auth:
            for r in pr._rows(reg, sv):
                if pr._settlements(reg, [r["commitment_id"]])[r["commitment_id"]]:
                    continue
                try:
                    px = app.builder.default_bundle().prices
                    lc.settle_from_prices(reg, r["commitment_id"], r["decision_ts"], int(r["horizon"]), px, actor=auth.actor)
                    n_ok += 1
                except ValueError:
                    n_wait += 1
        return result([kv("Settlement", {"settled_now": n_ok, "still_waiting": n_wait}), text("An incomplete forward window is not an outcome and is never settled.")], panel, "prospective", p, f"{n_ok} settled, {n_wait} waiting.", source="platform")
    out = pr.counts(reg, sv)
    ev = pr.evaluate(reg, sv)
    return result([kv("Ledger counts (replays are listed apart and never count)", out), kv("Forecast skill on settled PROSPECTIVE commitments", {"n_settled": ev["n_settled"], "mean_ic_first_observed": ev["ic_first_observed"]["mean"]})], panel, "prospective", p,
                  f"{out['prospective']['settled']} settled prospective decision(s).", source="platform")


def run_leakage(app, p):
    r = lk.run_audit(p["audit"], p["reps"], p["n_assets"], p["n_days"], p["n_features"], 3, 12, p["horizon"], p["seed"])
    rows = [[k, r[k]["mean_ic"], r[k]["share_significant"], r[k]["wilson"][0], r[k]["wilson"][1], r[k]["mean_t"]] for k in ("honest", "leaky")]
    blocks = [table(f"Audit: {r['what']} on {r['reps']} panels whose label is PURE NOISE (skill is an artefact)", ["pipeline", "mean IC", "share with t > 1.96", "Wilson low", "Wilson high", "mean t"], rows,
                    "An honest pipeline stays near the nominal 5%; a leaky one does not. The platform's own walk-forward harness is the honest pipeline."),
              kv("Inflation", {"leaky_minus_honest_mean_IC": r["inflation_ic"]}), df_table("Per panel", r["table"].round(4), "panel")]
    return Result(blocks, "simulated", f"SIMULATED null panels ({r['reps']} of them); the audit demonstrates and measures the mistake.", f"{p['audit']}: leaky pipeline reports a significant skill on {r['leaky']['share_significant']:.0%} of pure-noise panels, honest {r['honest']['share_significant']:.0%}.", [], [], {"manifest": manifest("leakage", p, None)})


def _kinds() -> dict:
    D, mdl = DATA, model_field()
    return {
        "stability": [
            Kind("features", "Feature stability", ("S14.0.15",), D + [Fld("n_blocks", "Blocks of dates", "int", 5, 3, 8), Fld("concept_shift", "Simulated: flip the signal's sign at 60%", "check", True, show=("source", ["simulated"]))], run_features, lambda p: 1.0 + 0.6 * r10k(p) + 0.01 * p["n_blocks"] * p["n_features"], "PSI, mean shift, persistence and IC sign consistency of each feature by block."),
            Kind("importance", "Feature importance stability", ("S14.0.16",), D + [mdl, Fld("n_blocks", "Disjoint blocks of dates", "int", 5, 3, 8), Fld("top_k", "Top-k for the overlap", "int", 3, 1, 6), Fld("n_subsamples", "Stability-selection subsamples", "int", 40, 10, 100),
                 Fld("lasso_alpha", "Lasso penalty (standardised)", "number", 0.03, 1e-4, 1.0), Fld("threshold", "Selection threshold", "number", 0.7, 0.55, 0.99)], run_importance, lambda p: 1.0 + 1.2 * r10k(p) * wf_cost(p["model"]) * (1.0 if p["model"] in ("ridge", "lasso", "enet") else 3.0) + 0.04 * r10k(p) * p["n_subsamples"], "Kendall W and Jaccard of importance across blocks, and stability selection."),
            Kind("sensitivity", "Sensitivity analysis", ("S14.0.18",), D + [mdl], run_sensitivity, lambda p: 1.0 + 1.3 * r10k(p) * wf_cost(p["model"]) + 0.5, "Average derivative and first-order variance share of each input."),
            Kind("robustness", "Adversarial robustness", ("S14.0.17",), D + [mdl, Fld("eps", "Perturbation sizes (standard deviations)", "nums", [0.0, 0.1, 0.25, 0.5, 1.0], 0.0, 5.0, n_min=2, n_max=8)], run_robustness, lambda p: 1.0 + 1.3 * r10k(p) * wf_cost(p["model"]) + 0.4 * len(p["eps"]) * r10k(p), "IC under worst-case and random perturbations; closed form for linear models."),
        ],
        "training": [
            Kind("hpo", "Hyperparameter optimisation with selection report", ("S14.0.19",), D + [Fld("model", "Model", "select", "ridge", options=["ridge", "gbm", "tree", "mlp"]), Fld("method", "Search", "select", "random", options=["random", "tpe", "grid"]),
                 Fld("n_trials", "Trials", "int", 12, 4, 40), Fld("search_frac", "Search window (share of dates)", "number", 0.6, 0.4, 0.8)], run_hpo, lambda p: 2.0 + 1.2 * (p["n_trials"] + 2) * r10k(p) * wf_cost(p["model"]), "Search on an early window with every trial counted, a selection report, and the chosen setting scored on later dates."),
            Kind("nested", "Nested temporal validation", ("S14.0.20",), D + [Fld("groups", "Candidate feature groups (name: f0 | f1 ; other: f3)", "text", "auto", hi=200), Fld("inner_frac", "Inner validation share of each training block", "number", 0.3, 0.15, 0.5)], run_nested,
                 lambda p: 1.0 + 0.8 * r10k(p), "Choice among candidates made on an inner window; the outer test block takes no part."),
            Kind("repro", "Reproducible experiment tracking (manifest and re-run)", ("S14.0.21",), D + [mdl], run_repro, lambda p: 1.0 + 2.6 * r10k(p) * wf_cost(p["model"]), "Request and data hashes, and an independent re-run that must agree exactly."),
            Kind("champion", "Champion versus challenger", ("S14.0.22",), D + [model_field("champion", "ridge", "Champion"), model_field("challenger", "gbm", "Challenger"), Fld("alpha", "Level", "number", 0.05, 0.001, 0.2)], run_champion,
                 lambda p: 1.5 + 1.3 * r10k(p) * (wf_cost(p["champion"]) + wf_cost(p["challenger"])), "Anytime-valid sequential comparison of two models' daily ICs."),
            Kind("online", "Online learning", ("S14.0.23",), D + [Fld("lams", "Forgetting factors (1 = remember everything)", "nums", [1.0, 0.98, 0.95], 0.5, 1.0, n_min=1, n_max=5), Fld("alpha", "Ridge penalty", "number", 100.0, 0.1, 1e4),
                 Fld("concept_shift", "Simulated: flip the signal's sign at 55%", "check", True, show=("source", ["simulated"]))], run_online, lambda p: 1.0 + 0.0012 * p["n_days"] * (len(p["lams"]) + 1) + 0.5 * r10k(p), "Online ridge with forgetting, and Hedge over experts with its regret bound."),
            Kind("decay", "Model decay detection", ("S14.0.24",), D + [mdl, Fld("burn_in", "Reference period (ICs)", "int", 120, 60, 400), Fld("delta_sigma", "Drop to detect (sd of the IC)", "number", 1.0, 0.3, 3.0), Fld("arl0", "In-control run length", "number", 1000.0, 50.0, 1000.0),
                 Fld("concept_shift", "Simulated: flip the signal's sign", "check", True, show=("source", ["simulated"])), Fld("shift_at", "Simulated: shift position (share)", "number", 0.65, 0.4, 0.9, show=("source", ["simulated"]))], run_decay,
                 lambda p: 1.0 + 1.3 * r10k(p) * wf_cost(p["model"]) + p["arl0"] / 800.0, "CUSUM and e-detector on the model's out-of-sample IC."),
            Kind("continual", "Continual learning", ("S14.0.25",), [Fld("n_tasks", "Tasks", "int", 3, 2, 6), Fld("n_features", "Features", "int", 4, 2, 10), Fld("n", "Rows per task", "int", 400, 100, 2000), Fld("noise", "Noise sd", "number", 0.2, 0.01, 2.0),
                 Fld("lam", "EWC strength", "number", 200.0, 0.0, 1e5), Fld("replay_frac", "Replay share of earlier rows", "number", 0.3, 0.0, 1.0), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_continual, lambda p: 0.5, "Fine-tuning, replay and exact elastic weight consolidation on sequential tasks."),
            Kind("prospective", "Prospective model evaluation (ledger)", ("S14.0.26",), [Fld("horizon", "Label horizon", "int", 5, 1, 21), Fld("action", "Action", "select", "status", options=["commit", "settle_due", "status"]), model_field(), Fld("name", "Model name", "text", "my_model", hi=40), Fld("version", "Version", "text", "1", hi=20)],
                 run_prospective, lambda p: 3.0, "Commit a model's forecasts to the platform's immutable ledger; settle only when windows are complete."),
            Kind("leakage", "Leakage audits", ("S14.0.27",), [Fld("audit", "Leak", "select", "selection", options=list(lk.KINDS)), Fld("reps", "Null panels", "int", 16, 8, 40), Fld("n_assets", "Assets", "int", 20, 10, 40), Fld("n_days", "Dates", "int", 300, 200, 500),
                 Fld("n_features", "Features (selection audit)", "int", 40, 10, 80), Fld("horizon", "Label horizon (overlap audit)", "int", 10, 2, 21), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_leakage,
                 lambda p: 1.0 + p["reps"] * {"selection": 0.1, "tuning": 1.2, "overlap": 0.2, "graph": 0.02, "scaling": 0.1}[p["audit"]] * (p["n_assets"] * p["n_days"] / 6000.0), "Scaling, tuning, feature selection, graph construction and overlapping-label leaks on pure-noise data."),
        ],
    }


KINDS_MB = _kinds
