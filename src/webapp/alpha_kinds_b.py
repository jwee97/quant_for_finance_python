"""Alpha Lab expansion, tabs ``combine``, ``evidence`` and ``dashboard`` (MASTER_SPEC 13.0.19-26): request declarations and result builders over the tested modules in ``src/alphalab``."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..alphalab import combine as cb
from ..alphalab import dashboard as dbd
from ..alphalab import discover as dv
from ..alphalab import economics as ec
from ..alphalab import ic as icm
from ..alphalab import lifecycle as lc
from ..alphalab import monitor as mo
from ..alphalab import orthogonal as og
from ..alphalab import signal_eval as se
from ..alphalab.world import hmm_filter
from ..ml import prospective as pr
from .integration_inputs import PATH_KINDS, align_regime_path, parse_regime_path
from ..models.regression import cross_sectional_ic
from .alpha_kinds_data import HORIZON, SOURCE, WORLD, make_ctx, signal_field, signals_field, wc
from . import labauth as LA
from .alpha_ml_common import Fld, Kind, Result, bars, compound_forward, df_table, kv, line, table, text
from .api import ApiError
from src.utils.timeparse import as_datetime_index

DATA = [SOURCE] + WORLD
ANN = 252.0


def _cum(x) -> np.ndarray:
    return np.cumsum(pd.Series(x).fillna(0.0).to_numpy())


def _mincols(ctx) -> int:
    return min(8, max(4, ctx.returns.shape[1] // 2))


# ===================================================================================================================== combine
METHODS = ("equal", "ic", "icir", "optimal", "bayes")


def run_combination(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 2, 8)
    chosen = tuple(m for m in (t.strip() for t in p["methods"].split(",")) if m)
    if not chosen or any(m not in METHODS for m in chosen):
        raise ApiError(f"methods must be a list drawn from {list(METHODS)}")
    if "bayes" in chosen and len(sigs) < 3:
        raise ApiError("the bayes method needs at least 3 signals")
    wf = cb.walk_forward_combination(sigs, ctx.forward, p["horizon"], chosen, p["min_history"], p["refit_every"], p["ridge"], None, "pearson", _mincols(ctx))
    s = wf["summary"]
    cols = ["kind", "mean_ic", "t", "ir", "n"]
    rows = [[k] + [s.loc[k, c] for c in cols] for k in s.index]
    ic = wf["ic_oos"]
    idx = ic[chosen[0]].index
    blocks = [table("Out-of-sample IC of each combination and of each signal alone (from the first refit on)", ["name"] + cols, rows, "Weights at a refit date use only ICs whose forward windows were complete by then (horizon lag); they are held until the next refit."),
              line("Cumulative out-of-sample IC", idx, {k: _cum(ic[k].reindex(idx)) for k in list(chosen) + list(sigs)}, "date")]
    last = {m: wf["weights"][m].dropna().iloc[-1] for m in chosen if wf["weights"][m].dropna().shape[0]}
    if last:
        blocks.append(df_table("Weights at the last refit", pd.DataFrame(last).round(4).T, "method"))
    return Result(blocks, ctx.source, ctx.description, "Optimal weights C^-1 rho beat IC weighting when signals are correlated (IC weighting double-counts a duplicated signal); with an estimation error of weights they can still lose: read the out-of-sample table.",
                  notes=["Optimal weights are the regression-coefficient-like solution; the ridge shrinks the signal correlation matrix towards the identity."])


def run_bayes(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 3, 10)
    ic = pd.DataFrame({k: cross_sectional_ic(v, ctx.forward, "pearson", _mincols(ctx)) for k, v in sigs.items()}).dropna()
    r = cb.bayes_ic(ic, p["horizon"], 4000, p["seed"])
    t = r["table"]
    tab = t.reset_index().rename(columns={"index": "signal"})
    nm, _ = ctx.pick(p["dynamic_signal"])
    series = ic[nm] if nm in ic else cross_sectional_ic(ctx.signals[nm], ctx.forward, "pearson", _mincols(ctx)).dropna()
    run = cb.local_level_filter(series, state_var=0.0)
    ll = cb.local_level_filter(series, state_var=p["drift"] ** 2)                # observation variance: expanding, point in time; the drift is the USER's absolute sd per period (IC units), never estimated from the series (which would let later data move earlier values)
    # Bayesian WEIGHTS from the posterior means (same ridge-on-signal-correlation recipe as the optimal weights), shown for the whole sample and evaluated out of sample against the other methods
    zs = {k: cb.zscore_rows(v) for k, v in sigs.items()}
    C = cb.signal_corr_known(zs, len(next(iter(zs.values()))) - 1)
    wts = pd.DataFrame({"raw mean IC (proportional)": cb.bayes_weights(t["estimate"].to_numpy(), None), "posterior mean IC (proportional)": cb.bayes_weights(t["posterior_mean"].to_numpy(), None),
                        "posterior mean IC, ridge on C (Bayesian weights)": cb.bayes_weights(t["posterior_mean"].to_numpy(), C, 0.1)}, index=t.index)
    oos, oos_note = None, ""
    try:
        wf = cb.walk_forward_combination(sigs, ctx.forward, p["horizon"], ("equal", "ic", "optimal", "bayes"), p["min_history"], 21, 0.1, None, "pearson", _mincols(ctx))
        oos = wf["summary"]
    except ValueError as e:
        oos_note = str(e)
    blocks = [table("Posterior mean IC of each signal (empirical Bayes: normal-normal)", list(tab.columns), tab.to_numpy().tolist(), r["note"]),
              kv("Hyper-parameters", {"grand_mean_mu0": r["mu0"], "tau (sd of the true mean ICs)": r["tau"], "mean_squared_standard_error": r["mean_se2"], "n_signals": r["n_signals"]}),
              bars("Shrinkage B (1 = pooled to the grand mean, 0 = raw estimate)", t.index, t["shrinkage"].to_numpy()),
              bars("Probability that the signal is the best", t.index, t["p_best"].to_numpy()),
              df_table("Weights from the whole sample (sum |w| = 1)", wts.round(4), "signal")]
    if oos is not None:
        blocks.append(table("Out-of-sample IC of the weightings (refit every 21 dates from ICs known then; point in time)", ["name", "kind", "mean_ic", "t", "ir", "n"], [[k] + [oos.loc[k, c] for c in ("kind", "mean_ic", "t", "ir", "n")] for k in oos.index],
                            "The Bayesian row uses posterior mean ICs at each refit date; it is compared with the raw-IC and optimal weights on the same dates. No ranking of methods is implied by one sample."))
    else:
        blocks.append(text(f"Out-of-sample evaluation of the Bayesian weights not possible here: {oos_note}", "warn"))
    blocks += [line(f"{nm}: running mean IC versus the local-level (random-walk) filter, both filtered only", ll.index, {"running mean": run["mean"].to_numpy(), "local level": ll["mean"].to_numpy()}, "date")]
    return Result(blocks, ctx.source, ctx.description, f"True mean ICs are estimated to have a spread tau = {r['tau']:.4f} against a standard error of about {np.sqrt(r['mean_se2']):.4f}; the best-looking signal's raw mean is pulled towards the grand mean by its shrinkage factor.",
                  notes=["Intervals ignore the uncertainty of the hyper-parameters: measured coverage of the nominal 95% interval is about 91.5% with 15 signals (see docs/alpha_ml_lab.md)."])


def run_regime(app, p) -> Result:
    if p["source"] == "simulated":
        if str(p.get("regime_path_text", "")).strip():
            raise ApiError("an external regime path is accepted only on the platform's book: the simulated world has its own hidden regime and observable")
        b = p["strength"]
        ctx = make_ctx(app, p, {"betas": (b, 0.0, 0.0, 0.0), "regime_betas": {0: (b, -b)}, "regime_stay": (0.97, 0.97), "regime_obs_noise": p["obs_noise"]})
        obs = ctx.world["obs"].to_numpy()
        ll = np.column_stack([-(obs - s) ** 2 / (2 * p["obs_noise"] ** 2) for s in (0, 1)])
        probs = pd.DataFrame(hmm_filter(ll, (0.97, 0.97)), index=ctx.returns.index, columns=["regime_0", "regime_1"])
        desc = ctx.description + f" Hidden two-state regime: signal_0's loading is +{b} in state 0 and -{b} in state 1; the regime is observed with noise sd {p['obs_noise']} and FILTERED (never smoothed) with the world's TRUE parameters (an oracle filter; an estimated one does worse)."
        sigs = {k: ctx.signals[k] for k in ("signal_0", "signal_1", "signal_2")}
    else:
        ctx = make_ctx(app, p)
        if str(p.get("regime_path_text", "")).strip():
            path = parse_regime_path(p["regime_path_text"], p["regime_path_kind"])
            path, path_notes = align_regime_path(path, as_datetime_index(ctx.returns.index))
            probs = path.reindex(ctx.returns.index).ffill()                                    # a filtered probability stays the latest known one until the next path row; before the first row: no information
            probs = probs.fillna(1.0 / probs.shape[1])
            desc = ctx.description + (f" Regimes: the EXTERNAL filtered path of {len(path)} rows ({path.index[0].date()} to {path.index[-1].date()}{', ' + p['regime_path_ref'] if p.get('regime_path_ref') else ''}) handed over from the regime lab, "
                                      "carried forward between rows and uninformative (equal probabilities) before the first row; no regime model was fitted here. " + " ".join(path_notes))
        else:
            mvol = ctx.returns.mean(axis=1).rolling(21, min_periods=15).std()
            probs = cb.pit_state_labels(mvol.shift(1), 2, 120).fillna(0.5)
            desc = ctx.description + " Regimes: two states from expanding quantiles of the market's trailing 21-day volatility (point in time, no model)."
        sigs = ctx.pick_many(p["signals"], 2, 6)
    ics = pd.DataFrame({k: cross_sectional_ic(v, ctx.forward, "pearson", _mincols(ctx)) for k, v in sigs.items()})
    rw = cb.regime_weights(ics, probs.reindex(ics.index), p["horizon"], p["min_history"])
    reg = cross_sectional_ic(cb.apply_weights(sigs, rw["weights"]), ctx.forward, "pearson", _mincols(ctx)).dropna()
    base = cross_sectional_ic(cb.apply_weights(sigs, rw["base"]), ctx.forward, "pearson", _mincols(ctx)).dropna()
    both = pd.concat([reg, base], axis=1, keys=["regime", "base"]).dropna()
    d = both["regime"] - both["base"]
    h = se.hac_mean(d.to_numpy(), max(p["horizon"] - 1, 0))
    th = rw["theta_last"]
    blocks = [kv("Out-of-sample IC of the combined signal", {"regime_conditioned": {"mean_ic": float(both["regime"].mean()), "n": int(len(both))}, "unconditional_weights": {"mean_ic": float(both["base"].mean())},
                                                              "difference": {"mean": h["mean"], "hac_t": h["t"]}}, "Same signals, same dates; only the weights differ. Weights at t use ICs of dates <= t - horizon and the regime probabilities FILTERED at each date."),
              df_table("Regime-specific mean IC of each signal, at the last date (weights of past ICs by filtered probability)", th.round(4), "regime") if th is not None else text("no regime-specific estimate yet"),
              line("Cumulative out-of-sample IC", both.index, {"regime-conditioned": _cum(both["regime"]), "unconditional": _cum(both["base"])}, "date")]
    return Result(blocks, ctx.source, desc, f"Regime-conditioned weights {'beat' if h['mean'] > 0 else 'did not beat'} unconditional weights by {h['mean']:.4f} IC (HAC t {h['t']:.2f}). This is an association learned from the past: if the regime does not drive the IC, it adds noise (see the negative control in the studies).")


# ===================================================================================================================== evidence
def run_monitor(app, p) -> Result:
    ctx = make_ctx(app, p)
    name, sig = ctx.pick(p["signal"])
    if ctx.sim and p["decay_to"] < 1.0:
        T0 = int(p["break_at"] * len(ctx.returns))
        b1 = p["strength"]
        ctx.returns = ctx.returns.copy()
        ctx.returns.iloc[T0:] += (b1 * p["decay_to"] - b1) * 0.01 * ctx.signals["signal_0"].shift(1).iloc[T0:]
        ctx.forward = compound_forward(ctx.returns, int(p["horizon"]))
        desc = ctx.description + f" At day {T0} the loading of signal_0 falls to {p['decay_to']:.2f} of its value."
    else:
        T0, desc = None, ctx.description
    ic = icm.ic_series(sig, ctx.forward, "spearman", _mincols(ctx)).dropna()
    r = mo.monitor_ic(ic, p["burn_in"], p["delta_sigma"], p["arl0"], p["horizon"], p["bound"], p["alpha"], None, None, 400, p["seed"])
    c, e = r["cusum"], r["e_detector"]
    blocks = [kv("Reference (burn-in only) and alarms", {"reference_mean_ic": r["reference"]["mean"], "reference_sd": r["reference"]["sd"], "monitored_mean_ic": r["monitored_mean_ic"], "cusum": {"k": c["k"], "h": c["h"], "alarm_date": c["alarm_date"], "estimated_change_date": c["estimated_change_date"]},
                                                              "cusum_calibration": {"target_arl0": c["calibration"].get("target"), "simulated_arl0": c["calibration"].get("arl0_simulated"), "siegmund_approx_arl0": c["calibration"].get("siegmund_arl0")},
                                                              "e_detector": {"alarm_date": e["alarm_date"], "estimated_change_date": e["estimated_change_date"], "alpha": e["alpha"], "delta": e["delta"], "n_clipped": e["n_clipped"], "guarantee": e["guarantee"]}},
                 "The reference mean and sd are from the burn-in alone and are estimated, so the run-length guarantees are approximate to that extent."),
              line("CUSUM statistic for a decrease of the mean IC (alarm above h)", c["path"].index, {"S": c["path"].to_numpy(), "h": np.full(len(c["path"]), c["h"])}, "date"),
              line("e-detector statistic (log10; alarm above the threshold)", e["statistic"].index, {"log10 R": np.log10(np.maximum(e["statistic"].to_numpy(), 1e-300)), "log10 threshold": np.full(len(e["statistic"]), np.log10(e["threshold"]))}, "date"),
              line("Monitored IC (63-day mean)", r["ics"].index, {"IC": r["ics"].rolling(min(63, max(len(r['ics']) // 5, 5)), min_periods=5).mean().to_numpy()}, "date")]
    return Result(blocks, ctx.source, desc, f"CUSUM alarm: {c['alarm_date']}; e-detector alarm: {e['alarm_date']}. An alarm says the IC's mean is lower than in the reference period, not why.",
                  notes=[f"IC horizon {p['horizon']}: overlapping windows are dependent, so every {p['horizon']}-th IC is monitored (thin = horizon)."] if p["horizon"] > 1 else [])


def _family(app, p):
    if p["source"] == "simulated":
        n_assets, n_days = p["n_assets"], p["n_days"]
        if p["n_signals"] * n_assets * n_days > 1e7:
            raise ApiError("n_signals x n_assets x n_days exceeds 10,000,000")
        sig, fwd = dv.null_family(p["n_signals"], n_assets, n_days, p["true_ic"], min(p["n_true"], p["n_signals"]), p["seed"])
        desc = f"SIMULATED family: {p['n_signals']} iid signals, {min(p['n_true'], p['n_signals'])} of them with population IC about {p['true_ic']}, {n_assets} assets, {n_days} dates (truth: sig_000 ... are the true ones)."
        return sig, fwd, desc, "simulated", 1
    ctx = make_ctx(app, {**p, "source": "platform"})
    return ctx.signals, ctx.forward, ctx.description + f" Family: the whole library ({len(ctx.signals)} signals): the correction must use all of it.", "platform", ctx.horizon


def run_discovery(app, p) -> Result:
    sig, fwd, desc, src, h = _family(app, p)
    d = dv.discover(sig, fwd, p["horizon"] if src == "platform" else 1, p["alpha"], "spearman", 5, 0.5, True, p["n_boot"], p["seed"])
    t = d["table"].head(25)
    cols = ["mean_ic", "t", "p_two_sided", "p_holm", "q_bh", "q_by", "p_sidak_meff", "e_value", "p_anytime_valid", "rejected_holm", "rejected_bh", "rejected_ebh", "unadjusted_significant"]
    blocks = [df_table("Candidates, best first (rank IC, HAC t)", t[cols].round(5), "signal", f"{d['n_signals']} signals tried; effective number of tests {d['effective_tests']:.2f}."),
              kv("Counts of discoveries by procedure", d["counts"], "unadjusted_significant is what a naive search would report."),
              kv("Reality Check and the best candidate", {"white_reality_check": d.get("reality_check"), "best": d["best"], "expected_max_abs_t_if_all_null": d["expected_max_abs_t_if_all_null"], "e_bh": d["e_bh"]})]
    return Result(blocks, src, desc, f"{d['counts']['unadjusted_significant']} signals are significant unadjusted, {d['counts']['rejected_holm']} after Holm, {d['counts']['rejected_bh']} after BH, {d['counts']['rejected_ebh']} by e-BH. The corrections cover the family tried here, not other families or earlier looks at the same data.",
                  [f"{d['n_clipped_for_e']} IC values were clipped to +/-0.5 for the e-process." if d["n_clipped_for_e"] else "No IC was clipped for the e-process."])


def run_error_rates(app, p) -> Result:
    r = dv.simulate_discovery(p["n_signals"], min(p["n_true"], p["n_signals"]), p["true_ic"], p["n_assets"], p["n_dates"], p["reps"], p["alpha"], p["seed"])
    rows = [[k.replace("rejected_", "").replace("_significant", ""), v["fwer"], v["fwer_ci95"][0], v["fwer_ci95"][1], v["mean_fdp"], v["power"]] for k, v in r["procedures"].items()]
    blocks = [table(f"Error rates over {r['reps']} simulated families (Wilson 95% intervals for the family-wise error rate)", ["procedure", "family-wise error rate", "ci low", "ci high", "mean false discovery proportion", "power"], rows,
                    f"Unadjusted family-wise error rate in theory: 1 - (1 - alpha)^(K - true) = {r['unadjusted_fwer_theory']:.3f}."), text(r["label"])]
    return Result(blocks, "simulated", r["label"], "These are properties of the PROCEDURES on iid synthetic signals, not of any market; correlated signals and fat tails change them.")


def _ledger_demo(p) -> Result:
    from ..alphalab.world import simulate_alpha_world
    from ..ml import registry as rg

    w = simulate_alpha_world(n_assets=40, n_days=p["n_decisions"] + p["n_late"] + 40, betas=(p["strength"],), phi=(0.3,), seed=p["seed"])
    sig, px = w["signals"]["signal_0"], w["prices"]
    with tempfile.TemporaryDirectory() as d:
        reg = rg.Registry(Path(d) / "ml")
        for i in range(10, 10 + p["n_decisions"]):
            dts = sig.index[i]
            c = lc.commit_signal(reg, "demo", "1", dts, sig.loc[dts], 1, fit_cutoff=dts - pd.Timedelta(days=5), model_created=dts - pd.Timedelta(days=5), now=(dts + pd.Timedelta(hours=20)).timestamp())
            lc.settle_from_prices(reg, c["commitment_id"], dts, 1, px)
        for i in range(10 + p["n_decisions"], 10 + p["n_decisions"] + p["n_late"]):
            dts = sig.index[i]
            c = lc.commit_signal(reg, "demo", "1", dts, sig.loc[dts], 1, fit_cutoff=dts - pd.Timedelta(days=5), model_created=dts - pd.Timedelta(days=5), now=(sig.index[-1] + pd.Timedelta(days=3)).timestamp())
            lc.settle_from_prices(reg, c["commitment_id"], dts, 1, px)
        out = lc.prospective_evidence(reg, "demo", "1", 1)
    summ = lc.evidence_summary(out)
    mix = out["evidence"].get("analysis", {}).get("mixture", {})
    blocks = [kv("Ledger counts (the late commitments are replays and never count)", out["counts"]), kv("Evidence on the PROSPECTIVE settled decisions only", {"eligibility": out["evidence"]["eligibility"], "n_used": out["evidence"].get("n_used"), "e_value_final": mix.get("final_e"),
              "mean_settled_ic": summ["mean_settled_ic"], "reading": out["evidence"].get("analysis", {}).get("reading", out["evidence"].get("reason"))}),
              text("This is a SIMULATION of the ledger's mechanics on a simulated clock: it shows how commitments written before the outcome count and how later ones do not. It is not prospective evidence about anything.", "warn")]
    return Result(blocks, "simulated", "SIMULATED ledger in a temporary registry (discarded after the request), with a simulated clock.", f"{summ['prospective_decisions']} prospective decisions counted, {out['counts']['replay']['settled']} replays set aside.")


def _ledger_guard(app, strategy_version: str, actor: str, detail: str):
    """The signed-authorisation route's exclusive lock on this strategy version's ledger (so a route execution that revalidated the ledger is serialised with this commit) and an audit entry; a no-op when the app has no route."""
    import contextlib

    route = getattr(app, "signalroute", None)
    return route.ledger_write(strategy_version, actor, detail) if route is not None else contextlib.nullcontext()


def run_prospective(app, p) -> Result:
    if p["action"] == "demo":
        return _ledger_demo(p)
    prov = getattr(app, "alpha_ml_registry_provider", None)
    if prov is None:
        raise ApiError("the prospective ledger is not available in this build")
    reg = prov()
    ctx = make_ctx(app, {**p, "source": "platform", "horizon": p["horizon"]})
    name = p["name"].strip()
    if not name:
        raise ApiError("name the alpha")
    sg = lc.strategy_version(name, p["version"])
    if p["action"] == "commit":
        _, sig = ctx.pick(p["signal"])
        last = sig.dropna(how="all").index[-1]
        with LA.privileged(app, "alpha.prospective.commit", ["ledger:" + sg], f"decision {last.date()} horizon {p['horizon']}", "alpha_lab_ui") as auth:             # an authenticated operator (policy 'operator', the default) or the labelled local-dev path
            res = lc.commit_signal(reg, name, p["version"], last, sig.loc[last], p["horizon"], "platform-default", data_cutoff=last, fit_cutoff=last, model_created=None, actor=auth.actor)
            res = {**res, **auth.label()}
        blocks = [kv("Commitment written to the platform's immutable ledger", res), text("A commitment is prospective only if it was made before the outcome could be observed AND a model artifact existed before it. Committing a signal built from bundled history is classified a replay: it will never count as prospective evidence.", "warn")]
        return Result(blocks, "platform", ctx.description, f"Committed {sg} for decision date {last.date()}: classified {res.get('classification', res.get('status'))}.")
    if p["action"] == "settle_due":
        n_ok, n_wait = 0, 0
        with LA.privileged(app, "alpha.prospective.settle", ["ledger:" + sg], "settle due commitments", "alpha_lab_ui") as auth:
            for r in pr._rows(reg, sg):
                if pr._settlements(reg, [r["commitment_id"]])[r["commitment_id"]]:
                    continue
                try:
                    lc.settle_from_prices(reg, r["commitment_id"], r["decision_ts"], int(r["horizon"]), ctx.prices, actor=auth.actor)
                    n_ok += 1
                except ValueError:
                    n_wait += 1
        blocks = [kv("Settlement of commitments whose forward window is complete in the platform's prices", {"settled_now": n_ok, "still_waiting": n_wait}), text("Windows that are not complete are not settled: an incomplete window is not an outcome.")]
        return Result(blocks, "platform", ctx.description, f"{n_ok} settled, {n_wait} waiting for prices.")
    out = lc.prospective_evidence(reg, name, p["version"], p["horizon"])
    ev = out["evidence"]
    blocks = [kv("Ledger counts", out["counts"]), kv("Sequential evidence on settled PROSPECTIVE decisions", {"eligibility": ev["eligibility"], "n_settled": ev["n_settled"], "n_used": ev["n_used"], "reason": ev.get("reason"),
                                                                                                                "e_value_final": ev.get("analysis", {}).get("mixture", {}).get("final_e")}, ev["note"])]
    return Result(blocks, "platform", f"Prospective ledger of {sg} (the platform's registry).", f"{out['counts']['prospective']['settled']} settled prospective decision(s); eligibility: {ev['eligibility']}.")


def _opt(text_: str, key: str, as_int: bool = False):
    s = str(text_).strip()
    if s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        raise ApiError(f"{key} must be a number or empty") from None
    if not np.isfinite(v):
        raise ApiError(f"{key} must be finite")
    if as_int and v != int(v):
        raise ApiError(f"{key} must be a whole number")
    return int(v) if as_int else v


def run_lifecycle(app, p) -> Result:
    pol = lc.Policy(min_abs_t=p["policy_min_t"], cost_margin=p["policy_cost_margin"])
    planned = _opt(p["planned_capital"], "planned_capital")
    if p["mode"] == "manual":
        ev = {"n_dates": _opt(p["n_dates"], "n_dates", True), "t_hac": _opt(p["t_hac"], "t_hac"), "ic_stability": _opt(p["ic_stability"], "ic_stability"), "incremental_share": _opt(p["incremental_share"], "incremental_share"),
              "marginal_t": _opt(p["marginal_t"], "marginal_t"), "breakeven_bps": _opt(p["breakeven_bps"], "breakeven_bps"), "turnover_per_year": _opt(p["turnover_per_year"], "turnover_per_year"), "capacity": _opt(p["capacity"], "capacity"),
              "prospective_decisions": _opt(p["prospective_decisions"], "prospective_decisions", True), "prospective_e": _opt(p["prospective_e"], "prospective_e"), "decay_alarms": _opt(p["decay_alarms"], "decay_alarms", True)}
        for k, f in (("adjusted_pass", p["adjusted_pass"]), ("owner_signoff", p["owner_signoff"])):
            ev[k] = None if f == "missing" else (f == "yes")
        ev = {k: v for k, v in ev.items() if v is not None}
        src, desc = "user_file", "The evidence you typed (an empty field is MISSING evidence and fails its criterion)."
    else:
        ctx = make_ctx(app, p)
        name, sig = ctx.pick(p["signal"])
        d = dv.discover(ctx.signals, ctx.forward, p["horizon"], 0.05, "spearman", 5, reality_check=False)
        row = d["table"].loc[name]
        ic = icm.ic_series(sig, ctx.forward, "spearman", 5).dropna()
        sm = icm.ic_summary(ic, p["horizon"])
        others = {k: v for k, v in ctx.signals.items() if k != name}
        books = {k: ec.signal_book(v, ctx.returns)["gross"] for k, v in list(others.items())[:5]}
        E = pd.DataFrame(books).dropna()
        ms = og.marginal_sharpe(E, ec.signal_book(sig, ctx.returns)["gross"], 0)
        inc = og.incremental_ic(sig, dict(list(others.items())[:5]), ctx.forward, _mincols(ctx), p["horizon"])
        b = ec.signal_book(sig, ctx.returns)
        be = ec.breakeven_cost(b["gross"], b["turnover"], ANN, 2.0, 1, 50)
        ev = {"n_dates": int(len(ic)), "t_hac": float(sm["t"]), "adjusted_pass": bool(row["rejected_holm"] or row["rejected_ebh"]), "ic_stability": float(sm["stability"]), "incremental_share": float(inc["share_kept"]), "marginal_t": float(ms["t"]),
              "breakeven_bps": float(be["breakeven_bps"]), "turnover_per_year": float(0.5 * be["traded_per_year"])}
        src, desc = ctx.source, ctx.description + f" Evidence computed for {name} against the other {len(others)} signals of the family; there is no prospective evidence in an automatic run, so only the research stage can be evaluated."
        if p["stage"] != "research":
            raise ApiError("automatic evidence covers the research stage only: later stages need prospective ledger evidence (use mode manual)")
    try:
        out = lc.evaluate_stage(p["stage"], ev, pol, p["assumed_cost_bps"], planned)
    except ValueError as e:
        raise ApiError(str(e)) from e
    blocks = [kv("Decision", {"stage": out["stage"], "decision": out["decision"].upper(), "to_stage": out["to_stage"], "record_hash": out["hash"], "assumed_cost_bps": out["assumed_cost_bps"]}),
              table("Criteria for the next stage (missing evidence fails)", ["criterion", "needed for", "value", "threshold", "status", "meaning"], [[c["criterion"], c["required_for"], c["value"], c["threshold"], c["status"], c["why"]] for c in out["checks"]]),
              table("Retirement triggers", ["trigger", "fired", "value", "meaning"], [[t["trigger"], t["fired"], t["value"], t["why"]] for t in out["triggers"]]) if out["triggers"] else text("Retirement triggers apply from the candidate stage on."),
              kv("Evidence used", ev), text("Reasons: " + "; ".join(out["reasons"]))]
    return Result(blocks, src, desc, f"{out['decision'].upper()}: " + "; ".join(out["reasons"][:3]),
                  notes=["Thresholds are declared conventions (default HAC t >= 3 follows the multiple-testing literature's rule of thumb), not theorems: change them deliberately and keep the record hash."])


# ===================================================================================================================== dashboard
def run_compare(app, p) -> Result:
    ctx = make_ctx(app, p)
    sigs = ctx.pick_many(p["signals"], 2, 10)
    r = dbd.compare_signals(sigs, ctx.returns, p["horizon"], p["assumed_cost_bps"], min_assets=5, include_combinations=p["combinations"], cov_lookback=504)
    t = r["table"]
    cols = ["kind", "mean_ic", "t_hac", "ic_ir_annual", "ic_stability", "half_life", "turnover_per_year", "traded_per_year", "gross_ann_return", "breakeven_bps", "net_sharpe_at_cost", "cluster", "vif", "marginal_sr2", "p_holm", "e_value", "ebh_reject", "monitor",
            "ir_unconstrained", "ir_long_only", "transfer_coefficient"]
    cols = [c for c in cols if c in t.columns]
    blocks = [df_table(f"Signals side by side (one sample, cost assumption {p['assumed_cost_bps']:g} bp)", t[cols], "signal"),
              kv("Family-level statistics", {"effective_tests": r["family"]["effective_tests"], "discoveries": r["family"]["counts"], "clusters": "; ".join(", ".join(g) for g in r["clusters"]), "sum_of_marginal_sr2": r["sum_marginal_sr2"], "sr2_of_the_best_combination_of_all": r["sr2_all"]},
                 r["note"]),
              bars("Mean rank IC", t.index, t["mean_ic"].astype(float).to_numpy()), bars("Break-even cost (bp)", t.index[t["kind"] == "signal"], t.loc[t["kind"] == "signal", "breakeven_bps"].astype(float).to_numpy())]
    return Result(blocks, ctx.source, ctx.description, "A description of one sample: the best of any column is a candidate, and the family-wise columns (p_holm, e_value, ebh_reject) say how much to believe it. The portfolio columns apply the basic forecasting formula on the last date.")


def _kinds() -> dict:
    sg = signal_field()
    mn = Fld("min_history", "Initial history before the first weights (dates)", "int", 250, 100, 1500)
    return {
        "combine": [
            Kind("combination", "Alpha combination (walk-forward)", ("S13.0.19",), DATA + [signals_field(), HORIZON, Fld("methods", "Methods (equal, ic, icir, optimal, bayes; bayes needs 3+ signals)", "text", "equal, ic, icir, optimal", hi=60), mn, Fld("refit_every", "Refit every (dates)", "int", 21, 5, 126),
                 Fld("ridge", "Ridge on the signal correlation matrix (optimal)", "number", 0.1, 0.0, 5.0)], run_combination, lambda p: 1.3 * (1.0 + 9.0 * wc(p)), "Equal, IC, IC-IR and optimal (C^-1 rho) weights, out of sample, point in time."),
            Kind("bayes", "Bayesian alpha weighting", ("S13.0.20",), DATA + [signals_field(), HORIZON, signal_field("Signal for the local-level filter", "dynamic_signal"), Fld("drift", "Local level: sd of the per-period drift of the true IC (IC units; your assumption, not estimated)", "number", 0.003, 0.0, 0.2), mn], run_bayes,
                 lambda p: 1.3 * (1.5 + 9.0 * wc(p)), "Empirical-Bayes shrinkage of mean ICs, probability of being best, and a Kalman local-level filter of the IC."),
            Kind("regime", "Regime-conditioned alpha weighting", ("S13.0.21",), DATA + [signals_field(), HORIZON, mn, Fld("obs_noise", "Simulated: noise sd of the regime observable", "number", 0.6, 0.2, 2.0, show=("source", ["simulated"])),
                 Fld("regime_path_text", "External regime path 'YYYY-MM-DD:p1|p2;...' filtered probabilities (platform only; blank = the volatility rule)", "text", "", hi=40000, show=("source", ["platform"])),
                 Fld("regime_path_kind", "What the path is", "select", "filtered_realtime", options=list(PATH_KINDS), show=("source", ["platform"])),
                 Fld("regime_path_ref", "Reference of the regime study (optional label)", "text", "", hi=60, show=("source", ["platform"]))], run_regime,
                 lambda p: 0.5 + 1.0 * wc(p), "Weights from regime-specific ICs and filtered regime probabilities, against unconditional weights."),
        ],
        "evidence": [
            Kind("monitor", "Signal deterioration monitoring", ("S13.0.22",), DATA + [sg, HORIZON, Fld("burn_in", "Reference period (ICs)", "int", 250, 60, 1000), Fld("delta_sigma", "Drop to detect (sd of the IC)", "number", 1.0, 0.3, 3.0), Fld("arl0", "In-control average run length (CUSUM)", "number", 500.0, 50.0, 1000.0),
                 Fld("alpha", "e-detector level (run length >= 1/alpha)", "number", 0.002, 1e-4, 0.1), Fld("bound", "IC clip for the e-detector (+/-)", "number", 0.5, 0.1, 1.0),
                 Fld("decay_to", "Simulated: loading after the break as a share of before (1 = no break)", "number", 0.0, 0.0, 1.0, show=("source", ["simulated"])), Fld("break_at", "Simulated: break at this share of the sample", "number", 0.6, 0.3, 0.9, show=("source", ["simulated"]))], run_monitor,
                 lambda p: 0.5 + p["arl0"] / 1000.0 + 0.5 * wc(p), "Page CUSUM (threshold calibrated by simulation) and an e-detector on the IC after a burn-in."),
            Kind("discovery", "Multiple-testing-adjusted discovery", ("S13.0.23",), [SOURCE, HORIZON, Fld("n_signals", "Simulated: signals in the family", "int", 30, 5, 60, show=("source", ["simulated"])), Fld("n_true", "Simulated: how many are real", "int", 4, 0, 20, show=("source", ["simulated"])),
                 Fld("true_ic", "Simulated: population IC of the real ones", "number", 0.04, 0.0, 0.2, show=("source", ["simulated"])), Fld("n_assets", "Simulated: assets", "int", 50, 20, 150, show=("source", ["simulated"])), Fld("n_days", "Simulated: dates", "int", 250, 100, 1000, show=("source", ["simulated"])),
                 Fld("alpha", "Level", "number", 0.05, 0.001, 0.2), Fld("n_boot", "Reality Check bootstrap draws", "int", 500, 200, 2000), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_discovery,
                 lambda p: 1.0 + (p["n_signals"] * p["n_assets"] * p["n_days"] / 6e6 if p["source"] == "simulated" else 1.0) + p["n_boot"] / 4000.0, "Bonferroni, Holm, BH, BY, effective-test Sidak, Reality Check and e-BH on a whole family of signals."),
            Kind("error_rates", "Error rates of the procedures (simulation)", ("S13.0.23",), [Fld("n_signals", "Signals in the family", "int", 30, 5, 60), Fld("n_true", "Real signals", "int", 0, 0, 20), Fld("true_ic", "Population IC of the real ones", "number", 0.04, 0.0, 0.2), Fld("n_assets", "Assets", "int", 50, 20, 100),
                 Fld("n_dates", "Dates", "int", 250, 100, 600), Fld("reps", "Simulated families", "int", 40, 10, 80), Fld("alpha", "Level", "number", 0.05, 0.01, 0.2), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_error_rates,
                 lambda p: 0.5 + p["reps"] * 0.075 * (p["n_signals"] / 30.0) * (p["n_dates"] * p["n_assets"] / 12500.0), "Family-wise error, false discovery proportion and power of each procedure, with Wilson intervals."),
            Kind("prospective", "Prospective alpha validation (ledger)", ("S13.0.24",), [SOURCE, signal_field(), HORIZON, Fld("action", "Action", "select", "demo", options=["demo", "commit", "settle_due", "status"], help="demo: a simulated ledger on a simulated clock; commit / settle_due / status act on the platform's real ledger"),
                 Fld("name", "Alpha name", "text", "my_alpha", hi=40), Fld("version", "Version", "text", "1", hi=20), Fld("n_decisions", "Demo: decisions committed on time", "int", 60, 20, 200, show=("action", ["demo"])), Fld("n_late", "Demo: decisions committed after the fact", "int", 10, 0, 50, show=("action", ["demo"])),
                 Fld("strength", "Demo: loading of the simulated signal", "number", 0.25, 0.0, 0.5, show=("action", ["demo"])), Fld("seed", "Seed", "int", 0, 0, 10 ** 6)], run_prospective, lambda p: 4.0 if p["action"] == "demo" else 2.5, "Commit signals to the immutable ledger, settle when windows complete, and test the prospective decisions only."),
            Kind("lifecycle", "Alpha promotion and retirement criteria", ("S13.0.25",), [SOURCE] + WORLD + [sg, HORIZON, Fld("mode", "Evidence", "select", "auto", options=["auto", "manual"]), Fld("stage", "Current stage", "select", "research", options=["research", "candidate", "paper", "live", "retired"]),
                 Fld("assumed_cost_bps", "Assumed cost (bp per unit traded)", "number", 5.0, 0.0, 200.0), Fld("planned_capital", "Planned capital (empty = none)", "text", "", hi=20), Fld("policy_min_t", "Policy: minimum |t|", "number", 3.0, 0.0, 10.0), Fld("policy_cost_margin", "Policy: break-even must be this multiple of the cost", "number", 2.0, 0.0, 20.0),
                 Fld("n_dates", "Manual: dates", "text", "", hi=12, show=("mode", ["manual"])), Fld("t_hac", "Manual: HAC t", "text", "", hi=12, show=("mode", ["manual"])), Fld("adjusted_pass", "Manual: survives multiple-testing correction", "select", "missing", options=["missing", "yes", "no"], show=("mode", ["manual"])),
                 Fld("ic_stability", "Manual: IC stability", "text", "", hi=12, show=("mode", ["manual"])), Fld("incremental_share", "Manual: incremental IC share", "text", "", hi=12, show=("mode", ["manual"])), Fld("marginal_t", "Manual: marginal t", "text", "", hi=12, show=("mode", ["manual"])),
                 Fld("breakeven_bps", "Manual: break-even cost (bp)", "text", "", hi=12, show=("mode", ["manual"])), Fld("turnover_per_year", "Manual: turnover per year", "text", "", hi=12, show=("mode", ["manual"])), Fld("capacity", "Manual: capacity", "text", "", hi=20, show=("mode", ["manual"])),
                 Fld("prospective_decisions", "Manual: settled prospective decisions", "text", "", hi=12, show=("mode", ["manual"])), Fld("prospective_e", "Manual: prospective e-value", "text", "", hi=12, show=("mode", ["manual"])),
                 Fld("decay_alarms", "Manual: deterioration alarms", "text", "", hi=12, show=("mode", ["manual"])), Fld("owner_signoff", "Manual: owner sign-off", "select", "missing", options=["missing", "yes", "no"], show=("mode", ["manual"]))], run_lifecycle,
                 lambda p: 1.0 + 3.0 * wc(p), "A declared rule set maps evidence to promote, hold or retire; missing evidence fails; the record is hashed."),
        ],
        "dashboard": [
            Kind("compare", "Comparative research dashboard", ("S13.0.26",), DATA + [signals_field(default="auto", label="Signals (2 to 10 names)"), HORIZON, Fld("assumed_cost_bps", "Assumed cost (bp per unit traded)", "number", 5.0, 0.0, 200.0), Fld("combinations", "Add the equal-weight and optimal combinations", "check", True)], run_compare,
                 lambda p: 2.0 + 16.0 * wc(p), "Signal quality, economics, redundancy, statistical evidence and portfolio construction side by side."),
        ],
    }


KINDS_B = _kinds
