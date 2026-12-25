"""Wave 4c: D5 baseline identity, D6 evidence identity, D7 search size, D8 sign-correct skill, tuning budget, overlap labelling, common refit schedule."""
import numpy as np
import pandas as pd
import pytest

from src.forecast import evaluate as ev
from src.forecast.base import Forecast, ForecastError, Forecaster, History
from src.forecast.registry import METHODS
from src.forecast.ts_baselines import ARBic, DriftMean
from src.research.ts_forecast import _skill, comparison_report, evaluate_fair
from src.validation import dm_tests as dm


def hist(n=900, seed=0, shift=0):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    return History(100 * np.exp(np.cumsum(r)), pd.bdate_range("2018-01-01", periods=n) + pd.Timedelta(days=shift))


def run(h=None, cands=None, **kw):
    kw.setdefault("horizon", 5)
    kw.setdefault("n_origins", 25)
    kw.setdefault("n_paths", 100)
    kw.setdefault("baselines", ev.default_baselines())
    return evaluate_fair(h or hist(), cands or {"riskmetrics": METHODS["riskmetrics"]}, **kw)


def fair_from(L, step=None, horizon=1):
    m = L.shape[1]
    names = ["random_walk"] + [f"c{i}" for i in range(m - 1)]
    d = {"models": names, "candidates": names[1:], "loss": L, "horizon": horizon, "identity": {"hash": "x"}, "status": {"tier": "formal"}, "evidence_class": "synthetic"}
    if step is not None:
        d["step"] = step
    return d


# ------------------------------------------------------------------------------------------- D8
def test_skill_sign_for_positive_and_negative_losses():
    assert _skill(0.8, 1.0) == pytest.approx(0.2) and _skill(1.2, 1.0) == pytest.approx(-0.2)
    assert _skill(-7.5, -7.0) == pytest.approx(0.5 / 7.0) and _skill(-6.5, -7.0) == pytest.approx(-0.5 / 7.0)
    assert np.isnan(_skill(1.0, 0.0))


def test_flag_and_skill_for_a_better_model_under_negative_losses():
    rng = np.random.default_rng(0)
    base = -7.0 + 0.3 * rng.standard_normal(200)
    better = np.column_stack([base, base - 0.5 + 0.1 * rng.standard_normal(200)])
    worse = np.column_stack([base, base + 0.5 + 0.1 * rng.standard_normal(200)])
    for shift in (0.0, 20.0, -20.0):
        c = comparison_report(fair_from(better + shift), step=1, n_boot=19)["comparisons"][0]
        assert c["loss_difference"] > 0 and c["dm_p_holm"] < 0.01 and c["beats_benchmark_holm_5pct"] is True
        w = comparison_report(fair_from(worse + shift), step=1, n_boot=19)["comparisons"][0]
        assert w["loss_difference"] < 0 and w["beats_benchmark_holm_5pct"] is False
    pos = comparison_report(fair_from(better + 20.0), step=1, n_boot=19)["comparisons"][0]
    neg = comparison_report(fair_from(better - 20.0), step=1, n_boot=19)["comparisons"][0]
    assert pos["skill"] > 0 and neg["skill"] > 0 and pos["dm_p_one_sided"] == pytest.approx(neg["dm_p_one_sided"], rel=1e-9)      # p-values unchanged, skill sign-correct for both


def test_qlike_run_reports_positive_skill_when_the_model_has_lower_qlike():
    f = run(primary_metric="qlike", cands={"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]})
    rep = comparison_report(f, n_boot=19, search_size=10)
    for c in rep["comparisons"]:
        assert (c["skill"] > 0) == (c["mean_loss"] < c["mean_loss_benchmark"])


# ------------------------------------------------------------------------------------------- D7
def test_search_size_defaults_to_hypotheses_tested_and_cannot_understate_them():
    f = run(cands={"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]})
    rep = comparison_report(f, n_boot=49)
    assert rep["hypotheses_tested"] == len(rep["comparisons"]) == 5 and rep["search_size"] == 5 and rep["candidates_compared"] == 2
    with pytest.raises(dm.InferenceError):
        comparison_report(f, n_boot=49, search_size=2)
    big = comparison_report(f, n_boot=49, search_size=50)
    assert big["search_size"] == 50
    for c in big["comparisons"]:
        assert c["dm_p_search_adjusted"] == pytest.approx(min(1.0, c["dm_p_one_sided"] * 50))


# ------------------------------------------------------------------------------------------- overlap / step
def test_overlap_is_labelled_and_the_report_takes_the_runs_step():
    f = run(horizon=21, step=10, n_origins=25)
    assert f["overlapping_targets"] is True and f["step"] == 10 and "OVERLAP" in f["overlap_note"]
    assert comparison_report(f, n_boot=19)["dm_effective_horizon"] == 3
    g = run(horizon=5, step=10, n_origins=25)
    assert g["overlapping_targets"] is False
    with pytest.raises(dm.InferenceError):
        comparison_report(f, step=21, n_boot=19)                      # a step larger than the true spacing would understate the overlap lag


# ------------------------------------------------------------------------------------------- D5 / D6
def test_baseline_slot_must_hold_the_baseline_class():
    b = ev.default_baselines()
    b["random_walk"] = METHODS["garch"]
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)
    b = ev.default_baselines()
    b["drift"], b["ar_bic"] = b["ar_bic"], b["drift"]
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)
    b = ev.default_baselines()
    b["drift"] = DriftMean(days=120)                                   # same class, different setting: allowed (and recorded)
    assert run(baselines=b)["status"]["tier"] == "formal"


@pytest.mark.parametrize("field", ["drift_days", "ar_max_p", "dates", "values", "n_paths", "seed", "horizon", "refit_days", "step", "candidate_setting", "metric", "origins"])
def test_identity_hash_changes_with_every_declared_field(field):
    base = run()["identity"]["hash"]
    kw, h, b = {}, hist(), ev.default_baselines()
    if field == "drift_days":
        b["drift"] = DriftMean(days=120)
    elif field == "ar_max_p":
        b["ar_bic"] = ARBic(max_p=2)
    elif field == "dates":
        h = hist(shift=1)
    elif field == "values":
        h = History(h.close * np.where(np.arange(h.n) == 5, 1.001, 1.0), h.index)
    elif field == "n_paths":
        kw["n_paths"] = 120
    elif field == "seed":
        kw["seed"] = 3
    elif field == "horizon":
        kw["horizon"] = 6
    elif field == "refit_days":
        kw["refit_days"] = 30
    elif field == "step":
        kw["step"] = 7
    elif field == "metric":
        kw["primary_metric"] = "pinball"
    elif field == "origins":
        kw["n_origins"] = 24
    elif field == "candidate_setting":
        class Tweaked(type(METHODS["riskmetrics"])):
            pass
        t = Tweaked()
        t.lam = 0.9 if getattr(t, "lam", None) != 0.9 else 0.8
        assert run(h=h, baselines=b, cands={"riskmetrics": t})["identity"]["hash"] != base
        return
    assert run(h=h, baselines=b, **kw)["identity"]["hash"] != base


def test_identity_hash_stable_for_identical_runs():
    assert run()["identity"]["hash"] == run()["identity"]["hash"]


# ------------------------------------------------------------------------------------------- D4 and tuning budget
def _mk(tag, fail_fit_at=None, fail_predict_at=None, fits=None):
    class M(Forecaster):
        name, min_history = tag, 100
        fit_n = 0
        pred_n = 0

        def fit(self, h, horizons):
            M.fit_n += 1
            fits.setdefault(tag, []).append(h.index[-1])
            if fail_fit_at and M.fit_n == fail_fit_at:
                raise ForecastError("fit boom")
            return {}

        def predict(self, state, h, horizons, n, rng):
            M.pred_n += 1
            if fail_predict_at and M.pred_n == fail_predict_at:
                raise ForecastError("predict boom")
            return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))
    return M()


@pytest.mark.parametrize("kind", ["fit", "predict"])
def test_refit_schedule_identical_after_a_failure(kind):
    fits = {}
    f = run(cands={"ok": _mk("ok", fits=fits), "flaky": _mk("flaky", fail_fit_at=2 if kind == "fit" else None, fail_predict_at=3 if kind == "predict" else None, fits=fits)}, n_origins=30, refit_days=63)
    assert fits["ok"] == fits["flaky"] and f["fit_calls"]["ok"] == f["fit_calls"]["flaky"]
    assert f["failures"]["flaky"] == 1 and f["failures"]["ok"] == 0
    if kind == "fit":
        assert f["stale_state_reused"]["flaky"] == 1                  # the last good fit is reused and SAID so


def test_failed_first_fit_means_no_forecast_until_the_next_scheduled_refit():
    fits = {}
    f = run(cands={"ok": _mk("ok", fits=fits), "late": _mk("late", fail_fit_at=1, fits=fits)}, n_origins=30, refit_days=63)
    col = f["models"].index("late")
    assert np.isnan(f["loss"][:, col][:7]).all() and np.isfinite(f["loss"][:, col][7:]).all() and f["stale_state_reused"]["late"] == 0


def test_declared_tuning_budget_is_enforced_where_observable():
    class Greedy(Forecaster):
        name, min_history, tuning_budget, tuning_trials_used = "greedy", 100, 0, 0

        def fit(self, h, horizons):
            self.tuning_trials_used = 5
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    # equal declared budgets (0) but the model reports 5 trials used: refused
    with pytest.raises(ev.ProtocolError):
        run(cands={"greedy": Greedy()})
