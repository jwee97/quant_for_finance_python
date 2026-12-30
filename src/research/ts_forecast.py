"""P29.1.03: the forecast-comparison report over a loss matrix from the fair protocol (``evaluate.evaluate_fair``).

Pre-declared inference, all from the Wave 3 modules (``validation.dm_tests``, ``validation.model_confidence_set``, ``forecast.scoring.holm_adjust``): nothing is re-implemented here.

* Diebold-Mariano with the Harvey-Leybourne-Newbold correction of each model against the benchmark, one-sided (H1: the model has the LOWER loss), HAC lag from the overlap of the forecast targets
  (``ceil(horizon / step)`` origins share a target, so the DM ``horizon`` argument is that number). The p-values of the ``m`` model-versus-benchmark tests are Holm-adjusted (multiplicity accounted for).
* Giacomini-White conditional predictive ability against the benchmark with the instruments (1, lagged loss differential known at the origin), as an additional, reported-not-gated test.
* Hansen-Lunde-Nason model confidence set over ALL models.
The report states the number of models compared and the search size (``search_size``: the number of hypotheses tried by whoever produced the models; default and MINIMUM = the number of non-benchmark models this report DM-tests, baselines included) and refuses an under-declared search; a Bonferroni-over-search p-value is reported next to the Holm one.
Rows with a failed fit in any model are dropped from the comparison (the count is reported); a model that never produced a forecast is listed, not hidden. Evidence class: retrospective or synthetic.
"""

from __future__ import annotations

import math

import numpy as np

from ..validation import dm_tests as dm
from ..validation import model_confidence_set as mcs
from ..validation import inference_report as ir
from ..forecast import scoring as S


def _skill(model_loss: float, bench_loss: float) -> float:
    """Relative improvement over the benchmark, sign-correct for losses of either sign: (L_b - L_m) / |L_b|."""
    d = float(bench_loss) - float(model_loss)
    return float(d / abs(float(bench_loss))) if float(bench_loss) != 0.0 else float("nan")


def comparison_report(fair: dict, benchmark: str = "random_walk", step: int | None = None, alpha: float = 0.10, n_boot: int = 499, seed: int = 7, search_size: int | None = None) -> dict:
    names = list(fair["models"])
    if benchmark not in names:
        raise dm.InferenceError(f"the benchmark {benchmark!r} is not among the models")
    L = np.asarray(fair["loss"], float)
    dead = [n for a, n in enumerate(names) if not np.isfinite(L[:, a]).any()]
    live = [n for n in names if n not in dead]
    cols = [names.index(n) for n in live]
    keep = np.isfinite(L[:, cols]).all(axis=1)
    X = L[keep][:, cols]
    n = len(X)
    if n < 20:
        raise dm.InferenceError(f"{n} complete origins are too few for a comparison (need 20)")
    n_cand = len(fair["candidates"])
    n_tested = sum(1 for nm in live if nm != benchmark)                       # EVERY non-benchmark model is DM-tested and Holm-adjusted: baselines included
    if search_size is not None and (isinstance(search_size, bool) or not isinstance(search_size, (int, np.integer))):
        raise dm.InferenceError(f"search_size {search_size!r} is refused: it must be an integer (never coerced from a string, float, inf, nan, bool or None) and not smaller than the {n_tested} hypotheses this report tests")
    search = n_tested if search_size is None else int(search_size)
    if search < n_tested:
        raise dm.InferenceError(f"search_size {search} is smaller than the {n_tested} hypotheses this report actually tests (candidates AND baselines): refused; declare the full search (all assets, metrics, models tried)")
    true_step = fair.get("step")
    if step is None:
        step = true_step if true_step is not None else 10
    elif true_step is not None and int(step) > int(true_step):
        raise dm.InferenceError(f"step {step} is larger than the run's actual origin spacing {true_step}: the overlap lag would be understated (anti-conservative); refused")
    h_eff = int(math.ceil(fair["horizon"] / max(1, int(step))))
    b = live.index(benchmark)
    rows, ps = [], []
    for k, name in enumerate(live):
        if name == benchmark:
            continue
        d = dm.diebold_mariano(X[:, k], X[:, b], horizon=h_eff, hln=True, alternative="less")
        diff = X[:, k] - X[:, b]
        z = np.column_stack([np.ones(n - 1), diff[:-1]])                     # instruments known at the origin: a constant and the previous loss differential
        gw = dm.giacomini_white(X[1:, k], X[1:, b], z, horizon=h_eff)
        rows.append({"model": name, "mean_loss": float(X[:, k].mean()), "mean_loss_benchmark": float(X[:, b].mean()), "skill": _skill(X[:, k].mean(), X[:, b].mean()), "loss_difference": float(X[:, b].mean() - X[:, k].mean()),
                     "dm_statistic": d["statistic"], "dm_p_one_sided": d["p_value"], "hln_factor": d["hln_factor"], "gw_statistic": gw.get("statistic"), "gw_p": gw.get("p_value"),
                     "is_candidate": name in fair["candidates"],
                     "inference": ir.inference_stamp("diebold_mariano", lag=int(d["lag"]), assumptions="stationary weakly dependent loss differential; HLN small-sample correction once; one-sided alternative 'less'")})
        ps.append(d["p_value"])
    adj = S.holm_adjust(ps) if ps else np.array([])
    for r, a in zip(rows, adj):
        r["dm_p_holm"] = float(a)
        r["dm_p_search_adjusted"] = float(min(1.0, r["dm_p_one_sided"] * search))              # Bonferroni over the declared search
        r["beats_benchmark_holm_5pct"] = bool(a < 0.05 and r["loss_difference"] > 0)
        r["beats_benchmark_search_adjusted_5pct"] = bool(r["dm_p_search_adjusted"] < 0.05 and r["loss_difference"] > 0)
    mc = mcs.model_confidence_set(X, alpha=alpha, n_boot=n_boot, seed=seed, names=live)
    # a comparison result cannot leave this producer without a valid inference stamp: the report builder refuses it (PHASE II P26.00.04)
    stamped = ir.build_report("ts_forecast.comparison_report", [{"name": r["model"], "estimate": r["loss_difference"], "inference": r["inference"]} for r in rows]
                              + [{"name": "model_confidence_set", "estimate": float(mc["mcs_pvalues"][benchmark]), "inference": ir.inference_stamp("stationary_bootstrap", block=float(mc["mean_block"]), assumptions="stationary weakly dependent loss differentials")}]) if rows else None
    return {"benchmark": benchmark, "horizon": fair["horizon"], "n_origins_used": int(n), "n_origins_dropped": int((~keep).sum()), "models_compared": len(live), "models_without_forecasts": dead,
            "candidates_compared": n_cand, "hypotheses_tested": n_tested, "search_size": search, "step": int(step),
            "skill_definition": "skill = (L_benchmark - L_model) / |L_benchmark|: positive when the model has the LOWER loss, for positive and for negative-valued losses (QLIKE drops a constant and is negative at return scale); for signed losses skill is not invariant to an additive constant, so loss_difference (benchmark minus model, invariant) is also reported and drives the flags", "multiplicity": "Holm over the model-versus-benchmark DM p-values; MCS controls its own family-wise level; search_size is reported, not corrected beyond the Holm family",
            "dm_effective_horizon": h_eff, "comparisons": rows, "inference_report": stamped, "model_confidence_set": {"inference": ir.inference_stamp("stationary_bootstrap", block=float(mc["mean_block"])), "members": mc["members"], "alpha": alpha, "p_values": mc["mcs_pvalues"], "n_boot": mc["n_boot"], "mean_block": mc["mean_block"]},
            "evidence_hash": fair["identity"]["hash"], "status": fair["status"], "evidence_class": fair["evidence_class"],
            "negative_results": "every model is listed whether or not it beats the benchmark; no model was removed", "assumptions": "stationary weakly dependent loss differentials; origins overlap handled by the HAC lag"}


def evaluate_fair(history, candidates: dict, **kw) -> dict:
    """:func:`forecast.evaluate.evaluate_fair` with the layer-5 benchmark registry injected as the evidence-identity provider (``benchmarks.policy``): the one entry point the interface layer and the
    scripts use. The forecast package itself holds no import of ``validation`` or ``benchmarks`` (layer rule); the hashes are identical to the package default (pinned by a test)."""
    from ..benchmarks import policy as bp          # noqa: PLC0415  (layer 6 -> 5 is a downward edge, deferral is only for import cost)
    from ..forecast import evaluate as ev

    return ev.evaluate_fair(history, candidates, evidence=bp, **kw)
