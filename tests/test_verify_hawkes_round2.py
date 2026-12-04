"""Round-2 independent re-verification of the Hawkes fixes, with the verifier's own computations: marked truth and stability guard with E[w], the state-dependent API path (planted regimes recovered
THROUGH THE API on library-simulated events), the Cox request-size cap, the non-stationarity flag with controls, strict typing, and the studies numbers quoted by the docs."""

from __future__ import annotations

import json
import math
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_sim as hs
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/microstructure/"
HAWKES = {"model": "hawkes", "D": 2, "mu": [0.5, 0.4], "alpha": [[0.4, 0.15], [0.05, 0.3]], "beta": 6.0, "T": 100.0, "seed": 3}
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hawkes_round2")
    return _app(tmp, lambda config: make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False), root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def refused(app, name, body, text=None):
    with pytest.raises(ApiError, match=text) if text else pytest.raises(ApiError):
        app.extra_post[P + name](body)


# ============================================================================================================================================== marked truth and the stability guard
def test_marked_truth_uses_the_mean_mark_weight_and_matches_my_closed_form(app):
    sc = {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.6]], "beta": 6.0, "T": 100.0, "seed": 3, "gamma": 1.5, "mark_sigma": 0.8}
    out = post(app, "simulate", {"scenario": sc})
    ew = math.exp(1.5 * 0.5 * 0.64 / 2.0)                                                      # E[(m/1)^gamma], m ~ LogNormal(-sigma^2/2, sigma)
    assert out["info"]["branching_ratio"] == pytest.approx(0.6 * ew, rel=1e-9) and out["info"]["branching_ratio"] == pytest.approx(0.763, abs=5e-4)
    assert out["info"]["theory_mean_intensity"][0] == pytest.approx(0.5 / (1 - 0.6 * ew), rel=1e-9) and out["info"]["theory_mean_intensity"][0] == pytest.approx(2.107, abs=5e-4)
    # the same truth is reported on the fit route
    fit = post(app, "fit", {"scenario": {**sc, "T": 150.0}, "std_errors": False})
    assert fit["truth"]["branching_ratio"] == pytest.approx(0.6 * ew, rel=1e-9)


def test_the_reported_marked_theory_matches_simulated_event_counts_through_the_api(app):
    sc = {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.6]], "beta": 6.0, "T": 300.0, "gamma": 1.5, "mark_sigma": 0.8}
    rates, th = [], None
    for seed in range(1, 31):
        o = post(app, "simulate", {"scenario": {**sc, "seed": seed}})
        th = o["info"]["theory_mean_intensity"][0]
        rates.append(o["n_events"] / 300.0)
    rates = np.array(rates)
    se = rates.std(ddof=1) / math.sqrt(len(rates))
    assert abs(rates.mean() - th) < 4 * se + 0.1 * th * (1.0 / 300.0) * 6, (rates.mean(), th, se)        # the second term is the empty-start deficit (a few events in 300)
    assert abs(rates.mean() - 1.25) > 4 * se                                                    # the old (wrong) value 0.5/(1-0.6) = 1.25 is rejected by the data


def test_the_stability_guard_counts_the_mean_mark_weight(app):
    refused(app, "simulate", {"scenario": {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.9]], "beta": 6.0, "T": 100.0, "seed": 3, "gamma": 2.5, "mark_sigma": 0.8}}, "branching ratio")
    ok = post(app, "simulate", {"scenario": {"model": "hawkes", "D": 1, "mu": [0.2], "alpha": [[0.9]], "beta": 6.0, "T": 100.0, "seed": 3}})            # unmarked 0.9 is still accepted
    assert ok["info"]["branching_ratio"] == pytest.approx(0.9)
    # E[w] < 1 for 0 < gamma < 1: a larger alpha is acceptable and the truth reflects the smaller weight
    o = post(app, "simulate", {"scenario": {"model": "hawkes", "D": 1, "mu": [0.2], "alpha": [[0.95]], "beta": 6.0, "T": 100.0, "seed": 3, "gamma": 0.5, "mark_sigma": 0.8}})
    assert o["info"]["branching_ratio"] == pytest.approx(0.95 * math.exp(0.5 * -0.5 * 0.64 / 2.0), rel=1e-9)


# ============================================================================================================================================== state-dependent path
def _two_regime(T=500.0, period=25.0, a=(0.15, 0.55), mu=0.5, beta=5.0):
    edges = np.arange(0.0, T + 1e-9, period)
    sv = np.arange(len(edges) - 1) % 2
    cov = hk.make_covariates(T, edges, sv)
    p = hk.HawkesParams(np.array([[mu], [mu]]), np.array([[[a[0]]], [[a[1]]]]), beta)
    return edges, sv, cov, p


def test_planted_regime_kernels_are_recovered_through_the_api_on_library_simulated_events(app):
    T = 500.0
    edges, sv, cov, p = _two_regime(T)
    est = {0: [], 1: []}
    cover = {0: 0, 1: 0}
    n = 14
    for r in range(n):
        ev = hs.simulate_cluster(p, T, seed=900 + r, cov=cov)
        t, ty, _ = ev.stream()
        out = post(app, "fit", {"source": "user_file", "events": {"times": t.tolist(), "types": ty.tolist(), "T": T, "state": {"edges": edges.tolist(), "values": sv.tolist()}}, "use_state": True})
        assert out["states"]["Z"] == 2 and out["stability"]["per_state_branching_ratio"][1] > out["stability"]["per_state_branching_ratio"][0] - 0.05
        for z in (0, 1):
            e = out["states"]["alpha_by_state"][z][0][0]
            est[z].append(e)
            cover[z] += abs(e - (0.15, 0.55)[z]) <= 1.96 * out["standard_errors"]["alpha"][z][0][0]
    for z, truth in ((0, 0.15), (1, 0.55)):
        e = np.array(est[z])
        assert abs(e.mean() - truth) < 4 * e.std(ddof=1) / math.sqrt(n) + 0.03, (z, e.mean())
        lo, hi = proportion_confint(cover[z], n, alpha=0.001, method="wilson")
        assert hi >= 0.95, (z, cover[z], n)
    assert np.mean(np.array(est[1]) > np.array(est[0])) >= 0.9                                    # the high-excitation regime is identified as such in almost every replication


def test_state_is_ignored_unless_requested_and_use_state_needs_a_state_path(app):
    edges, sv, cov, p = _two_regime(200.0, 25.0)
    ev = hs.simulate_cluster(p, 200.0, seed=5, cov=cov)
    t, ty, _ = ev.stream()
    body = {"source": "user_file", "events": {"times": t.tolist(), "types": ty.tolist(), "T": 200.0, "state": {"edges": edges.tolist(), "values": sv.tolist()}}, "std_errors": False}
    assert post(app, "fit", body)["states"] is None
    refused(app, "fit", {**{k: v for k, v in body.items()}, "use_state": True, "events": {k: v for k, v in body["events"].items() if k != "state"}}, "use_state")
    bad = lambda st: refused(app, "fit", {**body, "use_state": True, "events": {**body["events"], "state": st}})
    bad({"edges": edges.tolist(), "values": sv.tolist()[:-1]})
    bad({"edges": edges.tolist()[:-1], "values": sv.tolist()[:-2]})                              # edges end before T
    bad({"edges": [0.0, 100.0, 200.0], "values": [0, -1]})
    bad({"edges": [0.0, 100.0, 200.0], "values": [0, 1.5]})
    bad({"edges": [0.0, 100.0, 200.0], "values": [0, 9]})
    bad({"edges": [0.0, 100.0, 50.0, 200.0], "values": [0, 1, 0]})
    bad({"edges": [0.0, 100.0, 200.0]})
    bad("abc")
    refused(app, "fit", {**body, "use_state": True, "kernel": "power"})
    refused(app, "fit", {**body, "use_state": "maybe"})


def test_state_path_through_every_route_scenario_diagnostics_forecast(app):
    sc = {**HAWKES, "D": 1, "mu": [0.5], "alpha": [[0.2]], "T": 240.0, "state_period": 20.0, "state_alpha_scale": 2.5}
    sim = post(app, "simulate", {"scenario": sc})
    assert sim["info"]["states"] == 2 and len(sim["info"]["true_per_state_branching_ratio"]) == 2
    assert sim["info"]["true_per_state_branching_ratio"][1] == pytest.approx(0.5, rel=1e-9)
    assert sim["info"]["state_occupancy"] == pytest.approx([0.5, 0.5], abs=0.05)
    for route in ("fit", "diagnostics", "forecast"):
        out = post(app, route, {"scenario": sc, "use_state": True, "std_errors": False} if route == "fit" else {"scenario": sc, "use_state": True})
        assert out["event_source"] == "simulated"
    d = post(app, "diagnostics", {"scenario": sc, "use_state": True})
    assert d["time_rescaling"]["components"][0]["n"] > 50
    refused(app, "fit", {"scenario": sc, "use_state": False, "use_factor": True})
    refused(app, "simulate", {"scenario": {**sc, "state_period": 0.0, "state_alpha_scale": 2.0}})
    refused(app, "simulate", {"scenario": {**sc, "state_period": 0.01}})
    refused(app, "simulate", {"scenario": {**sc, "state_alpha_scale": 9.9, "alpha": [[0.2]]}}, "branching ratio")                                  # 9.9 x 0.2 is supercritical in regime 1


def _state_rates(app, sc, n=20):
    rates, th = [], None
    for seed in range(1, n + 1):
        o = post(app, "simulate", {"scenario": {**sc, "seed": seed}})
        th = o["info"]["theory_mean_intensity"][0]
        rates.append(o["n_events"] / sc["T"])
    return np.array(rates), th


STATE_SC = {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.2]], "beta": 6.0, "T": 400.0, "state_period": 20.0, "state_alpha_scale": 3.0}


def test_state_scenario_simulated_rate_equals_the_slow_switching_mean(app):
    """Regime period 20 is far longer than the kernel memory 1/6, so the exact stationary mean rate is the occupancy average of mu / (1 - n_z) = 0.5 (0.625 + 1.25) = 0.9375 (verifier's closed form)."""
    rates, _ = _state_rates(app, STATE_SC)
    exact_slow = 0.5 * (0.5 / (1 - 0.2) + 0.5 / (1 - 0.6))
    assert abs(rates.mean() - exact_slow) < 4 * rates.std(ddof=1) / math.sqrt(len(rates)) + 0.03, (rates.mean(), exact_slow)


@pytest.mark.xfail(strict=True, reason="API-14: for an alternating-regime scenario the reported theory_mean_intensity uses the occupancy-weighted Phi and mu, which is the FAST-switching limit; with regimes much longer than the kernel memory "
                                       "(period 20 vs 1/6) the simulated mean rate is 0.9375 (verifier's closed form, confirmed by simulation) but the API reports 0.833 (-11%); the fixer's docstring says the weighted formula is exact when "
                                       "the state changes SLOWLY, which is backwards. The event-count cap uses the same number.")
def test_state_scenario_reported_theory_mean_intensity_matches_the_simulation(app):
    rates, th = _state_rates(app, STATE_SC)
    assert abs(th - rates.mean()) / rates.mean() < 0.05


# ============================================================================================================================================== Cox request-size cap and shot-noise bounds
def test_a_huge_cox_request_is_refused_immediately_without_allocating_memory(app):
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    for body in ({"model": "cox_loggaussian", "D": 2, "T": 100.0, "mu": [1e9, 1e9]}, {"model": "cox_loggaussian", "D": 3, "T": 5000.0, "mu": [1e6, 1e6, 1e6]},
                 {"model": "cox_shotnoise", "D": 2, "T": 5000.0, "mu": [1e7, 1e7]}, {"model": "cox_loggaussian", "D": 2, "T": 100.0, "mu": [1e300, 1e300]}):
        refused(app, "simulate", {"scenario": body})
    assert time.time() - t0 < 5.0
    assert (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) < 400_000                      # KB: no multi-GB spike
    refused(app, "simulate", {"scenario": {"model": "cox_shotnoise", "D": 2, "T": 100.0, "loadings": [1e3, 1e3]}})
    refused(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 100.0, "loadings": [1e3, 1e3], "mu": [5.0, 5.0]}})
    ok = post(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 100.0, "seed": 1}})
    assert ok["n_events"] > 50


def test_the_cox_cap_does_not_reject_legitimate_requests_near_the_limit(app):
    ok = post(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 1500.0, "mu": [1.5, 1.5], "seed": 2}})                # about 4500 events: under the 6000 cap
    assert 3500 < ok["n_events"] <= 6000
    refused(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 2500.0, "mu": [1.5, 1.5], "seed": 2}}, "events")


# ============================================================================================================================================== non-stationarity flag
def _fit_events(app, times, T):
    return post(app, "fit", {"source": "user_file", "events": {"times": list(map(float, times)), "types": [0] * len(times), "T": T}, "std_errors": False})


def test_a_trending_poisson_process_is_flagged_and_the_unconstrained_ratio_is_what_i_compute(app):
    rng = np.random.default_rng(1)
    T = 300.0
    cand = np.sort(rng.uniform(0, T, rng.poisson(4.0 * T)))
    trend = cand[rng.random(len(cand)) < cand / T]
    st = _fit_events(app, trend, T)["stability"]
    mine = hk.fit_mle(hk.EventData([trend], T), "exp", n_starts=2, max_branching=None).branching_ratio                    # my own unconstrained fit
    assert mine == pytest.approx(1.166, abs=0.02)
    assert st["constraint_binding"] is True and st["stationarity_supported"] is False
    assert st["unconstrained"]["unconstrained_branching_ratio"] == pytest.approx(mine, abs=0.02)
    assert "not what the data prefer" in st["non_stationarity_warning"] and any("constraint binds" in n for n in st["notes"])
    assert st["unconstrained"]["loglik_cost_of_constraint"] > 0


def test_stationary_controls_are_not_flagged(app):
    flagged = 0
    n = 0
    for r in range(25):
        ev = hs.simulate_cluster(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), 300.0, seed=200 + r)
        flagged += _fit_events(app, ev.times[0], 300.0)["stability"]["constraint_binding"]
        rng = np.random.default_rng(300 + r)
        flagged += _fit_events(app, np.sort(rng.uniform(0, 300.0, rng.poisson(1.5 * 300.0))), 300.0)["stability"]["constraint_binding"]
        n += 2
    lo, hi = proportion_confint(flagged, n, alpha=0.001, method="wilson")
    assert lo <= 0.05 and flagged <= 3, (flagged, n)


def test_a_clear_rate_step_is_not_flagged_but_is_reported_as_stationarity_supported_CHARACTERISATION(app):
    """Measured: a Poisson process whose rate triples at t = 150 has an unconstrained branching ratio of about 0.82 (below the 0.99 limit), so the constraint does not bind and the payload says
    stationarity_supported = true. The flag detects only the explosive (>= 0.99) symptom; this test records the behaviour."""
    rng = np.random.default_rng(5)
    a1 = np.sort(rng.uniform(0, 150.0, rng.poisson(1.0 * 150)))
    a2 = np.sort(rng.uniform(150.0, 300.0, rng.poisson(3.0 * 150)))
    st = _fit_events(app, np.r_[a1, a2], 300.0)["stability"]
    assert st["constraint_binding"] is False and 0.6 < st["branching_ratio"] < 0.99
    assert st["stationarity_supported"] is True                                                    # the field name over-states what was tested (see the tracker limitation)


# ============================================================================================================================================== strict typing
@pytest.mark.parametrize("field,val", [("seed", 1.5), ("D", "2"), ("T", "100"), ("T", True), ("seed", "3"), ("beta", "6"), ("D", 2.5), ("gamma", "0")])
def test_scenario_numbers_are_strictly_typed(app, field, val):
    refused(app, "simulate", {"scenario": {**HAWKES, field: val}})


@pytest.mark.parametrize("field,val", [("use_state", "maybe"), ("use_factor", 1), ("marked", "yes"), ("std_errors", 0), ("std_errors", [True]), ("max_branching", "abc"), ("max_branching", [0.9]), ("max_branching", True),
                                       ("n_starts", "2"), ("n_starts", 1.5), ("n_starts", True), ("l1", "0"), ("H", "1e9")])
def test_fit_options_are_strictly_typed(app, field, val):
    refused(app, "fit", {"scenario": HAWKES, field: val})


def test_string_booleans_true_false_are_read_exactly(app):
    a = post(app, "fit", {"scenario": HAWKES, "std_errors": "false"})
    b = post(app, "fit", {"scenario": HAWKES, "std_errors": "true"})
    c = post(app, "fit", {"scenario": HAWKES, "std_errors": False})
    assert a["standard_errors"] is None and c["standard_errors"] is None and b["standard_errors"]["available"] is True


def test_routes_refuse_settings_that_belong_to_other_routes_and_every_garbage_field_is_an_apierror(app):
    refused(app, "fit", {"scenario": HAWKES, "horizon": 3.0})
    refused(app, "diagnostics", {"scenario": HAWKES, "split": 0.5})
    junk = [None, "x", [], {}, [[1]], -1, 1e300, float("nan"), float("inf"), True, [1, 2, 3], [[1, 2, 3]], "", [None]]
    for key in ("D", "mu", "alpha", "beta", "T", "seed", "gamma", "mark_sigma", "kernel", "eta", "c", "H", "state_period", "state_alpha_scale", "state_mu_scale", "method", "model", "sd", "theta", "loadings", "shock_rate", "decay"):
        for v in junk:
            if (key, v) in (("mu", None), ("alpha", [[1]])):                                         # pinned separately below (API-15, API-16)
                continue
            try:
                app.extra_post[P + "simulate"]({"scenario": {**HAWKES, key: v}})
            except ApiError:
                pass                                                                                # any other exception type would be an HTTP 500: let it propagate and fail


# ============================================================================================================================================== docs numbers and the stored report
def test_the_stored_studies_report_is_consistent_with_the_numbers_the_docs_quote():
    st = json.loads((ROOT / "reports" / "microstructure_hawkes_studies.json").read_text())["studies"]
    docs = (ROOT / "docs" / "hawkes_microstructure.md").read_text()
    lr = st["lr_test_size_under_poisson"]
    assert lr["rejection_at_5pct"]["count"] == 16 and lr["n_rep"] == 300 and "16 times at 5%" in docs
    g = st["time_rescaling_size_and_power"]
    assert g["true_model_fitted"]["ks_rejects"]["count"] == 0 and g["n_rep"] == 200
    assert g["poisson_fitted_to_clustered_data"]["ljung_box_rejects"]["rate"] == pytest.approx(0.175) and "17.5%" in docs
    assert st["cancellation_multi_seed"]["n_seeds"] == 8 and st["order_book_network_multi_seed"]["n_seeds"] == 8
    rec = st["parameter_recovery"]["rows"]
    assert [r["T"] for r in rec] == [100.0, 400.0, 1600.0] and all(r["n_rep"] >= 140 for r in rec)


@pytest.mark.xfail(strict=True, reason="API-15 (regression introduced by the fix): the documented scalar alpha (any single number, e.g. 0.3, 0, 1 or [[1]]) now crashes with TypeError 'only 0-dimensional arrays can be converted to Python scalars' "
                                       "(HTTP 500): _arr wraps a number into a 1-element list and the scalar branch calls float() on a 1-d array (NumPy >= 2). Matrices, as the UI sends them, are unaffected.")
@pytest.mark.parametrize("alpha", [0.3, 0, [[0.3]]])
def test_the_documented_scalar_alpha_is_accepted_or_refused_never_a_500(app, alpha):
    try:
        out = app.extra_post[P + "simulate"]({"scenario": {**HAWKES, "alpha": alpha}})
        assert out["n_events"] > 0
    except ApiError:
        pass


@pytest.mark.xfail(strict=True, reason="API-16: mu = null passes _arr as None and reaches HawkesParams.simple with a 4-element alpha -> ValueError (HTTP 500) when D = 2")
def test_null_mu_is_an_apierror(app):
    refused(app, "simulate", {"scenario": {**HAWKES, "mu": None}})
