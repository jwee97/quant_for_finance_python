"""Wave 4c re-verification (independent) of P29.1.02 / P29.1.03 fixes: D4 common refit schedule, D5 class-checked baselines, D6 identity hash, tuning budget, overlap labelling, D7 search size, D8 skill/flags.
SYNTHETIC data only. Strict xfail pins state DESIRED behaviour not delivered by the tip (residuals R1, R2)."""
from __future__ import annotations

import copy
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src.forecast import evaluate as ev
from src.forecast import protocol as pr
from src.forecast.base import Forecast, ForecastError, Forecaster, History
from src.forecast.registry import METHODS
from src.forecast.ts_baselines import ARBic, DriftMean, RidgeAR
from src.research.ts_forecast import comparison_report, evaluate_fair
from src.validation import dm_tests as dm
from src.webapp.tsresearch_api import simulate

warnings.filterwarnings("ignore")


def run(h=None, cands=None, **kw):
    base = dict(horizon=5, n_origins=25, step=10, refit_days=63, n_paths=100, seed=0, tier="formal", baselines=ev.default_baselines())
    base.update(kw)
    return ev.evaluate_fair(h or simulate("random_walk", 1400, 3), cands or {"riskmetrics": METHODS["riskmetrics"]}, **base)


class Rec(Forecaster):
    min_history = 100
    log: dict = {}

    def __init__(self, tag, fail_fit=(), fail_pred=()):
        self.name, self.tag, self.ff, self.fp, self.calls_f, self.calls_p = tag, tag, set(fail_fit), set(fail_pred), 0, 0

    def fit(self, h, horizons):
        self.calls_f += 1
        Rec.log.setdefault(self.tag, []).append(h.index[-1])
        if self.calls_f in self.ff:
            raise ForecastError("boom")
        return {}

    def predict(self, state, h, horizons, n, rng):
        self.calls_p += 1
        if self.calls_p in self.fp:
            raise ForecastError("boom")
        return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))


# ----------------------------------------------------------------------------------------------------------------------------------- D4
def test_d4_one_common_refit_schedule_with_failed_first_fit_failed_later_fit_and_failed_predict():
    Rec.log = {}
    r = run(cands={"ok": Rec("ok"), "f1": Rec("f1", fail_fit={1}), "f2": Rec("f2", fail_fit={2}), "fp": Rec("fp", fail_pred={3, 4})}, n_origins=30)
    assert Rec.log["ok"] == Rec.log["f1"] == Rec.log["f2"] == Rec.log["fp"]                      # identical fit dates for all models
    assert len(set(r["fit_calls"].values())) == 1
    L = r["loss"][:, [r["models"].index(k) for k in ("ok", "f1", "f2", "fp")]]
    assert int(np.isfinite(L[:, 0]).sum()) == 30
    assert 0 < int(np.isfinite(L[:, 1]).sum()) < 30 and r["stale_state_reused"]["f1"] == 0         # first fit failed: NaN until the next scheduled refit, never an off-schedule retry
    assert int(np.isfinite(L[:, 2]).sum()) == 30 and r["stale_state_reused"]["f2"] == 1             # a later failed refit reuses the last good state, and says so
    assert int(np.isfinite(L[:, 3]).sum()) == 28 and r["failures"]["fp"] == 2                       # failed predicts cost only those origins
    assert r["failures"]["f1"] == 1 and r["failures"]["f2"] == 1


def test_d4_stale_state_reuse_is_visible_in_the_payload_and_in_the_complete_origin_count():
    Rec.log = {}
    r = run(cands={"f2": Rec("f2", fail_fit={2})}, n_origins=30)
    assert r["stale_state_reused"] == {**{k: 0 for k in r["models"]}, "f2": 1} and r["n_complete_origins"] == 30
    rep = comparison_report(r, n_boot=19)
    assert rep["n_origins_used"] == 30


# ----------------------------------------------------------------------------------------------------------------------------------- D5
@pytest.mark.parametrize("slot,sub", [("random_walk", type(METHODS["random_walk"])), ("drift", DriftMean), ("ar_bic", ARBic)])
def test_d5_subclass_or_other_model_in_a_required_slot_is_refused(slot, sub):
    b = ev.default_baselines()
    b[slot] = type("Sub", (sub,), {})()
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)
    b[slot] = METHODS["garch"]
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)


def test_d5_optional_ridge_slot_is_not_class_checked_characterisation_and_settings_are_in_the_hash():
    b = ev.default_baselines()
    b["ridge_ar"] = METHODS["garch"]                                                             # the recommended (not required) rung can hold anything: accepted
    assert run(baselines=b)["status"]["validation_status"] == "protocol_complete_no_policy_verdict"
    b = ev.default_baselines()
    b["random_walk"] = type(METHODS["random_walk"])(days=20)                                    # the right class with other settings is allowed but changes the identity
    assert run(baselines=b)["identity"]["hash"] != run()["identity"]["hash"]


def test_d5_instance_level_patching_defeats_the_class_check_characterisation():
    rw = copy.copy(METHODS["random_walk"])
    rw.predict = lambda state, h, hz, n, rng: METHODS["garch"].predict(METHODS["garch"].fit(h, hz), h, hz, n, rng)
    b = ev.default_baselines()
    b["random_walk"] = rw
    assert run(baselines=b)["status"]["promotion_eligible"] is False                             # accepted (type is unchanged); never promotion-eligible regardless


# ----------------------------------------------------------------------------------------------------------------------------------- D6
BASE_KW = dict(horizon=5, n_origins=25, step=10, refit_days=63, n_paths=100, seed=0, primary_metric="crps")


@pytest.mark.parametrize("kw", [dict(horizon=6), dict(n_origins=26), dict(step=11), dict(refit_days=64), dict(n_paths=101), dict(seed=1), dict(primary_metric="qlike"), dict(primary_metric="pinball"), dict(tier="exploratory", baselines=None)])
def test_d6_every_protocol_field_changes_the_hash(kw):
    assert run(**kw)["identity"]["hash"] != run()["identity"]["hash"]


def test_d6_every_spec_field_is_present_and_data_dates_hl_and_models_change_the_hash():
    h = simulate("random_walk", 1400, 3)
    base = run(h)
    spec = base["identity"]["spec"]
    assert {"horizon", "horizons", "origins", "refit_days", "n_paths", "seed", "primary_metric", "models", "baselines", "tuning_budget", "data", "tier", "step", "model_identity", "dates", "origin_dates", "high_low"} <= set(spec)
    assert run(History(h.close, h.index + pd.Timedelta(days=1)))["identity"]["hash"] != base["identity"]["hash"]
    hl = History(h.close, h.index, h.close * 1.01, h.close * 0.99)
    assert run(hl)["identity"]["hash"] != base["identity"]["hash"]
    assert run(simulate("random_walk", 1400, 4))["identity"]["hash"] != base["identity"]["hash"]
    for k, v in (("drift", DriftMean(days=120)), ("ar_bic", ARBic(max_p=2)), ("ridge_ar", RidgeAR(lags=3))):
        b = ev.default_baselines()
        b[k] = v
        assert run(h, baselines=b)["identity"]["hash"] != base["identity"]["hash"], k


def test_d6_hash_is_stable_across_reruns_with_reused_model_instances_and_ignores_progress():
    c = {"riskmetrics": METHODS["riskmetrics"], "har": METHODS["har"], "garch": METHODS["garch"]}
    a, b = run(cands=c)["identity"]["hash"], run(cands=c, progress=lambda m: None)["identity"]["hash"]
    assert a == b


@pytest.mark.xfail(strict=True, reason="RESIDUAL R1: model_identity() records only SIMPLE public attributes. NetForecaster's factory (hidden size/epochs of the deep net), the VAR-family options dict (p, lam, rank) and the "
                                       "panel contents are invisible, so deep_net(hidden=8) and deep_net(hidden=16), VAR(p=1) and VAR(p=3), or two different panels carry the same evidence identity.")
def test_r1_identity_must_distinguish_adapter_and_net_settings():
    torch = pytest.importorskip("torch")
    from src.research import ts_deep
    a, b = ts_deep.deep_net_forecaster("lstm", 6, hidden=8), ts_deep.deep_net_forecaster("lstm", 6, hidden=16)
    h = simulate("random_walk", 1400, 3)
    panel = pd.DataFrame(np.random.default_rng(0).standard_normal((h.n, 2)) * 0.01, index=h.index, columns=["a", "b"])
    v1, v2, v3 = pr.VARForecaster(panel, p=1), pr.VARForecaster(panel, p=3), pr.VARForecaster(panel * 2, p=1)
    assert ev.model_identity(a) != ev.model_identity(b) and ev.model_identity(v1) != ev.model_identity(v2) and ev.model_identity(v1) != ev.model_identity(v3)


# ----------------------------------------------------------------------------------------------------------------------------------- tuning budget
def test_tuning_budget_declared_unequal_refused_and_reported_trials_above_budget_refused():
    class Big(Rec):
        tuning_budget = 50
    with pytest.raises(ev.ProtocolError):
        run(cands={"big": Big("big")})

    class Tr(Rec):
        tuning_budget = 0
        tuning_trials_used = 0

        def fit(self, h, horizons):
            self.tuning_trials_used = 7
            return super().fit(h, horizons)
    with pytest.raises(ev.ProtocolError, match="tuning trials"):
        run(cands={"tr": Tr("tr")})


def test_tuning_effort_that_is_not_reported_is_not_detected_characterisation():
    """Enforcement applies where a model REPORTS ``tuning_trials_used``; a model that tunes silently, or lies, is accepted. Row P29.1.02's text lists origins, horizons, information sets, refit schedule, loss, primary
    metric (not tuning effort), so this is a limitation, not an unmet literal criterion; the docstring's 'declared equal tuning budget' is exactly what is enforced."""
    class Silent(Rec):
        def fit(self, h, horizons):
            for _ in range(50):
                pass
            return super().fit(h, horizons)
    assert "silent" in run(cands={"silent": Silent("silent")})["models"]


# ----------------------------------------------------------------------------------------------------------------------------------- overlap labelling
def test_overlap_is_accepted_labelled_and_the_report_lag_follows_the_run_step_not_a_caller_claim():
    f = run(horizon=21, step=10)
    assert f["overlapping_targets"] is True and f["step"] == 10 and "OVERLAP" in f["overlap_note"] and f["identity"]["spec"]["step"] == 10
    assert comparison_report(f, n_boot=19)["dm_effective_horizon"] == 3 and comparison_report(f, n_boot=19)["step"] == 10
    assert comparison_report(f, step=5, n_boot=19)["dm_effective_horizon"] == 5                  # a smaller claimed step is conservative (longer lag): allowed
    with pytest.raises(dm.InferenceError, match="anti-conservative"):
        comparison_report(f, step=21, n_boot=19)                                                 # claiming no overlap on an overlapping run is refused
    g = run(horizon=5, step=10)
    assert g["overlapping_targets"] is False and "do not overlap" in g["overlap_note"] and comparison_report(g, n_boot=19)["dm_effective_horizon"] == 1


def test_overlap_lag_equals_ceil_horizon_over_step_for_a_grid():
    for hz, st, want in [(21, 10, 3), (21, 7, 3), (21, 21, 1), (10, 3, 4), (5, 10, 1), (21, 5, 5)]:
        L = np.abs(np.random.default_rng(0).standard_normal((60, 2))) + 1
        fair = {"models": ["random_walk", "a"], "candidates": ["a"], "loss": L, "horizon": hz, "step": st, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
        assert comparison_report(fair, n_boot=19)["dm_effective_horizon"] == want


def test_bad_counts_are_refused_before_any_work():
    for kw in (dict(step=0), dict(horizon=0), dict(n_paths=True), dict(n_origins=-1), dict(n_paths=2.5)):
        with pytest.raises((ValueError, ev.ProtocolError)):
            run(**kw)


# ----------------------------------------------------------------------------------------------------------------------------------- D7
def _fair2():
    return run(cands={"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]})


def test_d7_search_size_defaults_to_and_is_refused_below_the_hypotheses_tested():
    f = _fair2()
    r = comparison_report(f, n_boot=19)
    assert r["hypotheses_tested"] == 5 == r["search_size"] == len(r["comparisons"]) and r["candidates_compared"] == 2
    assert all(c["dm_p_search_adjusted"] == pytest.approx(min(1.0, c["dm_p_one_sided"] * 5)) for c in r["comparisons"])
    for bad in (4, 3, 2, 1, 0, -1, -10 ** 9, True, False, 2.5, 4.99):
        with pytest.raises(dm.InferenceError, match="smaller than"):
            comparison_report(f, search_size=bad, n_boot=19)
    huge = comparison_report(f, search_size=10 ** 9, n_boot=19)
    assert huge["search_size"] == 10 ** 9 and all(c["dm_p_search_adjusted"] == 1.0 or c["dm_p_search_adjusted"] >= c["dm_p_holm"] for c in huge["comparisons"])


def test_d7_search_adjusted_flag_requires_both_adjusted_p_and_a_lower_loss():
    rng = np.random.default_rng(0)
    base = np.abs(rng.standard_normal(300)) + 1
    L = np.column_stack([base, base * 0.93 + 0.2 * rng.standard_normal(300), base * 1.2 + 0.2 * rng.standard_normal(300)])
    fair = {"models": ["random_walk", "good", "bad"], "candidates": ["good", "bad"], "loss": L, "horizon": 1, "step": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
    c = {x["model"]: x for x in comparison_report(fair, n_boot=19)["comparisons"]}
    assert c["good"]["beats_benchmark_holm_5pct"] and c["good"]["beats_benchmark_search_adjusted_5pct"] and not c["bad"]["beats_benchmark_holm_5pct"] and not c["bad"]["beats_benchmark_search_adjusted_5pct"]
    pg = c["good"]["dm_p_one_sided"]
    assert 0 < pg < 0.01
    big = {x["model"]: x for x in comparison_report(fair, n_boot=19, search_size=int(0.2 / pg) + 1)["comparisons"]}
    assert big["good"]["beats_benchmark_holm_5pct"] and not big["good"]["beats_benchmark_search_adjusted_5pct"]


@pytest.mark.xfail(strict=True, reason="RESIDUAL R2: search_size=inf raises a raw OverflowError and nan a raw ValueError (not InferenceError), and the string '6' is silently coerced to 6 by int(); only ints should be accepted.")
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "6", None.__class__])
def test_r2_search_size_of_unusable_type_raises_inference_error(bad):
    with pytest.raises(dm.InferenceError):
        comparison_report(_fair2(), search_size=bad, n_boot=19)


# ----------------------------------------------------------------------------------------------------------------------------------- D8
def _rep(Lb, Lm, n=300, seed=0, sd=0.2):
    r = np.random.default_rng(seed)
    L = np.column_stack([Lb + sd * r.standard_normal(n), Lm + sd * r.standard_normal(n), Lb + sd * r.standard_normal(n)])
    fair = {"models": ["random_walk", "a", "b"], "candidates": ["a", "b"], "loss": L, "horizon": 1, "step": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
    return {c["model"]: c for c in comparison_report(fair, n_boot=19)["comparisons"]}


@pytest.mark.parametrize("Lb,Lm", [(1.0, 0.5), (-7.0, -7.5), (0.5, -0.5), (-0.001, -0.5), (3.0, 2.9)])
def test_d8_better_model_has_positive_skill_and_beat_flag_whatever_the_sign_of_the_losses(Lb, Lm):
    c = _rep(Lb, Lm)["a"]
    assert c["skill"] > 0 and c["loss_difference"] > 0 and c["mean_loss"] < c["mean_loss_benchmark"]
    assert c["skill"] == pytest.approx((c["mean_loss_benchmark"] - c["mean_loss"]) / abs(c["mean_loss_benchmark"]), rel=1e-12)
    if Lb - Lm >= 0.1:
        assert c["beats_benchmark_holm_5pct"] is True


@pytest.mark.parametrize("Lb,Lm", [(1.0, 1.5), (-7.0, -6.5), (-0.5, 0.5)])
def test_d8_worse_model_has_negative_skill_and_no_flag(Lb, Lm):
    c = _rep(Lb, Lm)["a"]
    assert c["skill"] < 0 and c["loss_difference"] < 0 and c["beats_benchmark_holm_5pct"] is False and c["beats_benchmark_search_adjusted_5pct"] is False


def test_d8_zero_benchmark_loss_gives_nan_skill_but_flags_use_the_loss_difference_and_ties_do_not_beat():
    rng = np.random.default_rng(1)
    z = np.zeros(100)
    L = np.column_stack([z, -0.5 + 0.01 * rng.standard_normal(100)])
    fair = {"models": ["random_walk", "a"], "candidates": ["a"], "loss": L, "horizon": 1, "step": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
    c = comparison_report(fair, n_boot=19)["comparisons"][0]
    assert math.isnan(c["skill"]) and c["loss_difference"] == pytest.approx(0.5, abs=0.01) and c["beats_benchmark_holm_5pct"] is True
    same = np.column_stack([np.abs(rng.standard_normal(100)) + 1] * 2)
    tie = {**fair, "loss": same}
    ct = comparison_report(tie, n_boot=19)["comparisons"][0]
    assert ct["skill"] == 0.0 and ct["loss_difference"] == 0.0 and ct["beats_benchmark_holm_5pct"] is False and ct["beats_benchmark_search_adjusted_5pct"] is False


def test_d8_skill_near_zero_benchmark_is_unbounded_but_loss_difference_is_invariant_to_an_additive_constant():
    a = _rep(-0.001, -0.5)["a"]
    b = _rep(19.999, 19.5)["a"]
    assert abs(a["skill"]) > 10 and b["skill"] < 0.1                                           # documented in skill_definition: not invariant, hence loss_difference
    assert a["loss_difference"] == pytest.approx(b["loss_difference"], abs=1e-9) and a["dm_p_one_sided"] == pytest.approx(b["dm_p_one_sided"], rel=1e-9)


def test_d8_qlike_end_to_end_a_variance_aware_model_gets_positive_skill_and_the_payload_is_json_clean():
    import json
    h = simulate("regimes", 1400, 1)
    fair = evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "garch": METHODS["garch"]}, horizon=5, n_origins=40, step=10, n_paths=100, seed=1, baselines=ev.default_baselines(), primary_metric="qlike")
    rep = comparison_report(fair, n_boot=19)
    for c in rep["comparisons"]:
        assert (c["skill"] > 0) == (c["loss_difference"] > 0) and (c["mean_loss"] < c["mean_loss_benchmark"]) == (c["loss_difference"] > 0)
    assert "skill_definition" in rep and "(L_benchmark - L_model)" in rep["skill_definition"]
    json.dumps({k: v for k, v in rep.items() if k != "model_confidence_set"}, default=float, allow_nan=False) if not any(math.isnan(c["skill"]) for c in rep["comparisons"]) else None
