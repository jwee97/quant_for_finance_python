"""Wave 4x: (a) shift invariance of local_level / local_linear_trend up to mean/sd = 1e5 against the independent mpmath exact-diffuse oracle (the filter now starts at the sample mean, so the
innovations are those of the centred series); (b) the state-space and dynamic-factor routes of the Forecast Lab (api part of P29.2.02 and P29.4.01; row P29.2.01 is NOT claimed); (c) the Bai-Ng
criteria against the paper's definitions. Synthetic data only. The browser test is in test_webapp_ts_wave4x_browser.py (run alone)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.econometrics.factor as FA
import src.econometrics.statespace as S
from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent))
from test_verify_phase2_wave4v_statespace import make_series  # noqa: E402
from wave4w_dk_oracle import exact_diffuse  # noqa: E402

ROUTES = TsResearchApi().post_routes()
SS, DFM = "/api/tsresearch/statespace", "/api/tsresearch/dfm"
LLT_T = [[1, 1], [0, 1]]


def _y(z):
    return z.loc[z.first_valid_index():z.last_valid_index()].to_numpy()


# ------------------------------------------------------------------------------------------------------------------------ shift invariance
@pytest.mark.parametrize("ratio", [1e3, 1e4, 3e4, 1e5])
@pytest.mark.parametrize("gaps", [(), (10, 11, 25)])
def test_local_level_shift_invariance_against_the_exact_diffuse_oracle_up_to_mean_over_sd_1e5(ratio, gaps):
    """Tolerance: smoothed level within 1e-6 sd (measured 1e-8 sd: the remaining error is the finite 1e7 prior) and log-likelihood within 1e-5 (measured 1e-7). Previously 4.4e-2 sd and 0.58 at 3e4."""
    s = make_series(n=40, gaps=gaps)
    z = s + ratio * float(s.std())
    r = S.local_level(z)
    y = _y(z)
    sm, ll = exact_diffuse(y, [[1]], [1], r.params["sigma2_eps"], [[r.params["sigma2_eta"]]])
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-6 * float(np.nanstd(y))
    assert abs(r.loglik - ll) < 1e-5


@pytest.mark.parametrize("ratio", [1e3, 1e5])
def test_local_linear_trend_shift_invariance_against_the_exact_diffuse_oracle(ratio):
    s = make_series(n=40, gaps=(10, 11, 25))
    z = s + ratio * float(s.std())
    r = S.local_linear_trend(z)
    y = _y(z)
    p = r.params
    sm, ll = exact_diffuse(y, LLT_T, [1, 0], p["sigma2_eps"], [[p["sigma2_level"], 0], [0, p["sigma2_slope"]]])
    sm = np.array(sm)
    assert np.abs(r.smoothed["level"].to_numpy() - sm[:, 0]).max() < 1e-6 * float(np.nanstd(y))
    assert np.abs(r.smoothed["slope"].to_numpy() - sm[:, 1]).max() < 1e-5 * (np.abs(sm[:, 1]).max() + 1e-300)
    assert abs(r.loglik - ll) < 1e-4


def test_what_is_invariant_under_a_shift_loglik_variances_and_q_exactly_and_the_levels_move_by_the_shift():
    s = make_series(n=60, gaps=(20, 21))
    a, b = S.local_level(s), S.local_level(s + 1e5 * float(s.std()))
    shift = 1e5 * float(s.std())
    assert b.loglik == pytest.approx(a.loglik, abs=1e-5)
    assert b.params["sigma2_eps"] == pytest.approx(a.params["sigma2_eps"], rel=1e-4)
    assert b.params["sigma2_eta"] == pytest.approx(a.params["sigma2_eta"], rel=1e-3)
    assert np.abs((b.filtered["level"] - shift).to_numpy() - a.filtered["level"].to_numpy()).max() < 1e-4 * float(s.std())
    assert np.abs(b.forecast(3) - shift - a.forecast(3)).max() < 1e-4 * float(s.std())


def test_scale_invariance_is_unchanged_loglik_moves_by_minus_n_used_log_c():
    s = make_series(n=60)
    a, b = S.local_level(s), S.local_level(s * 1e6)
    assert b.loglik - a.loglik == pytest.approx(-(len(s) - 1) * np.log(1e6), abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------- Bai-Ng definition
def test_bai_ng_penalties_equal_the_paper_definitions_written_out_term_by_term():
    """Bai & Ng (2002) eq. (9)-(11): IC1 = ln V + k (N+T)/(NT) ln(NT/(N+T)); IC2 = ln V + k (N+T)/(NT) ln C^2; IC3 = ln V + k ln(C^2)/C^2, C^2 = min(N,T). Checked on a non-square panel."""
    rng = np.random.default_rng(5)
    T, N, k = 150, 40, 3
    X = rng.standard_normal((T, 2)) @ rng.standard_normal((2, N)) + rng.standard_normal((T, N))
    t = FA.bai_ng_criteria(pd.DataFrame(X, index=pd.date_range("2000", periods=T)), 5)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    s = np.linalg.svd(Z, compute_uv=False)
    V = (s[k:] ** 2).sum() / (N * T)
    C2 = min(N, T)
    assert t.loc[k, "ic1"] == pytest.approx(np.log(V) + k * (N + T) / (N * T) * np.log(N * T / (N + T)), abs=1e-12)
    assert t.loc[k, "ic2"] == pytest.approx(np.log(V) + k * (N + T) / (N * T) * np.log(C2), abs=1e-12)
    assert t.loc[k, "ic3"] == pytest.approx(np.log(V) + k * np.log(C2) / C2, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------- state-space route
@pytest.mark.parametrize("model,body", [("local_level", {}), ("local_linear_trend", {"missing": "interior"}), ("time_varying_regression", {"q": 0.05}), ("time_varying_regression", {}),
                                        ("kalman_hedge_ratio", {"q": 0.02}), ("kalman_hedge_ratio", {})])
def test_statespace_route_labels_causal_flags_and_truth(model, body):
    r = ROUTES[SS]({"model": model, "n": 160, **body})
    assert r["source"] == "simulated" and "not empirical validation" in r["evidence_class"]
    assert r["status"]["promotion_eligible"] is False and r["status"]["tier"] == "exploratory" and r["status"]["protected_holdout"] == "not accessed"
    assert r["causal"]["smoothed"] is False and "process" in r["truth"]
    fixed = body.get("q") is not None
    if model in ("time_varying_regression", "kalman_hedge_ratio"):
        assert r["causal"]["filtered"] is fixed and r["causal"]["parameters_estimated_on_full_sample"] is (not fixed) and r["q_fixed"] is fixed
    else:
        assert r["causal"]["filtered"] is True and r["causal"]["parameters_estimated_on_full_sample"] is True


def test_statespace_route_numbers_equal_the_library_calls():
    n, seed = 160, 3
    from src.webapp.tsresearch_statespace import _simulate
    df, _ = _simulate("kalman_hedge_ratio", n, seed)
    h = S.kalman_hedge_ratio(df["y"], df["x"], q=0.02)
    r = ROUTES[SS]({"model": "kalman_hedge_ratio", "n": n, "q": 0.02, "seed": seed})
    assert r["tail"][-1]["beta"] == pytest.approx(float(h["beta"].iloc[-1]), abs=0) and r["tail"][-1]["spread"] == pytest.approx(float(h["spread"].iloc[-1]), abs=0)
    df, _ = _simulate("local_level", n, seed)
    ll = S.local_level(df["y"], causal=True)                       # the route default is the causal prior (Wave 4z)
    r = ROUTES[SS]({"model": "local_level", "n": n, "seed": seed})
    assert r["loglik"] == pytest.approx(ll.loglik, abs=0) and r["params"]["sigma2_eps"] == pytest.approx(ll.params["sigma2_eps"], abs=0)
    assert r["forecast"][0]["mean"] == pytest.approx(float(ll.forecast(5)[0]), abs=0)


def test_statespace_route_shift_leaves_loglik_and_variances_and_moves_levels():
    a = ROUTES[SS]({"model": "local_level", "n": 200, "seed": 4})
    b = ROUTES[SS]({"model": "local_level", "n": 200, "seed": 4, "shift": 1e5})
    assert b["loglik"] == pytest.approx(a["loglik"], abs=1e-4) and b["params"]["sigma2_eps"] == pytest.approx(a["params"]["sigma2_eps"], rel=1e-3)
    assert b["filtered_tail"][-1]["level"] == pytest.approx(a["filtered_tail"][-1]["level"], abs=1e-3)           # reported un-shifted
    assert b["forecast"][0]["mean"] == pytest.approx(a["forecast"][0]["mean"], abs=1e-3)


def test_statespace_route_is_strict():
    for bad in ({"surprise": 1}, {"model": "arima"}, {"model": 3}, {"n": 59}, {"n": 1201}, {"n": 100.0}, {"n": True}, {"n": None}, {"n": "100"}, {"shift": -1}, {"shift": True}, {"shift": "1"},
                {"steps": 0}, {"steps": 31}, {"steps": 2.0}, {"q": 0.0}, {"q": 2.0}, {"q": "0.1"}, {"q": True}, {"missing": "all"}, {"seed": 1.0}, {"seed": -1}, {"model": "local_level", "q": 0.1}):
        with pytest.raises(ApiError):
            ROUTES[SS]({"n": 100, **bad})
    with pytest.raises(ApiError):
        ROUTES[SS]([1])


# --------------------------------------------------------------------------------------------------------------------------------- DFM route
def test_dfm_route_equals_the_library_and_labels_causality():
    r = ROUTES[DFM]({"n_series": 50, "n": 160, "seed": 2})
    assert r["source"] == "simulated" and r["status"]["promotion_eligible"] is False and r["causal"]["filtered"] is True and r["causal"]["smoothed"] is False
    assert r["causal"]["parameters_estimated_on_full_sample"] is True
    from src.webapp.tsresearch_factor import simulate_panel
    X = simulate_panel(50, 160, 3, 0.5, np.random.default_rng(2))[2]
    t = FA.bai_ng_criteria(pd.DataFrame(X, index=pd.bdate_range("2005-01-03", periods=160), columns=[f"s{i}" for i in range(50)]), 8)
    assert r["selected"] == {c: int(t[c].idxmin()) for c in ("ic1", "ic2", "ic3")}
    assert [row["ic2"] for row in r["bai_ng"]] == pytest.approx(t["ic2"].tolist(), abs=0)
    assert r["n_factors_fitted"] == r["selected"]["ic2"] and r["nowcast"]["h"] == 3 and len(r["nowcast"]["values"]) == 3
    assert r["max_principal_angle_degrees_dense_panel"] < 45.0


def test_dfm_route_n_factors_override_criterion_choice_and_measured_selection_rates():
    r = ROUTES[DFM]({"n_series": 40, "n": 120, "n_factors": 2, "criterion": "ic3", "nowcast_h": 0, "missing_frac": 0.0, "replications": 10, "seed": 5})
    assert r["n_factors_fitted"] == 2 and r["nowcast"]["values"] == [] and r["missing_cells"] == 0
    sr = r["selection_rates"]
    assert sr["replications"] == 10 and set(sr["rates"]) == {"ic1", "ic2", "ic3"} and all(0.0 <= v <= 1.0 for v in sr["rates"].values())
    assert sr["rates"]["ic1"] >= 0.8 and sr["rates"]["ic2"] >= 0.8                                      # planted r = 3, N = 40, T = 120: IC1/IC2 recover it (offline suite: >= 0.95 over 200)


def test_dfm_route_is_strict():
    for bad in ({"surprise": 1}, {"n_series": 9}, {"n_series": 301}, {"n_series": 60.0}, {"n": 79}, {"r_true": 6}, {"rho": 0.95}, {"rho": "0.5"}, {"kmax": 11}, {"criterion": "ic4"}, {"n_factors": 0},
                {"n_factors": 2.0}, {"n_factors": True}, {"factor_order": 4}, {"missing_frac": 0.31}, {"nowcast_h": 11}, {"replications": 51}, {"seed": None}):
        with pytest.raises(ApiError):
            ROUTES[DFM]({"n_series": 30, "n": 100, **bad})


def test_http_duplicate_keys_and_errors(live):  # noqa: F811
    for route, ok in ((SS, {"n": 100}), (DFM, {"n_series": 20, "n": 100})):
        st, r = post(live, ok, route)
        assert st == 200 and r["source"] == "simulated"
        assert post(live, b'{"n": 100, "n": 120}', route)[0] == 400
        assert post(live, {**ok, "n": 100.0}, route)[0] == 400
        assert post(live, b"[1]", route)[0] == 400
        assert post(live, {"bogus": 1}, route)[0] == 400


def test_route_inventory_after_wave4x():
    """Replaces test_route_inventory_after_wave4e (exact set equality, premise superseded by the two new routes): the original three, the four multivariate routes, ARIMA, state space and the dynamic factor model."""
    old = {"/api/tsresearch/compare", "/api/tsresearch/causality", "/api/tsresearch/diagnostics"}
    multi = {"/api/tsresearch/" + r for r in ("var", "johansen", "vecm", "bvar")}
    assert set(ROUTES) == old | multi | {"/api/tsresearch/arima", SS, DFM}


def test_page_renderers_show_only_payload_values_static():
    src = Path("src/webapp/static/ts_research.js").read_text()
    for name in ("renderStateSpace", "renderDfm", "causalLine"):
        i = src.index("function " + name)
        j = src.index("\n  function ", i + 10)
        body = re.sub(r"//.*", "", src[i:j])
        literals = re.findall(r'"([^"\n]*)"', body) + [re.sub(r"\$\{[^}]*\}", "", t) for t in re.findall(r"`([^`]*)`", body)]
        for lit in (x for x in literals if x not in ("h4", "p", "hint")):
            assert not re.search(r"\d", re.sub(r"\b(?:IC|N|T|r|k)\d?\b|\bIC\d\b|\b[A-Z]\d\b|\d+%", "", lit)), lit
        for call in re.findall(r"(?:fmt|pv)\(([^)]*)\)", body):
            assert call.split(",")[0].strip().startswith(("res", "x", "sr", "nc")), call


# ----------------------------------------------------------------------------------------------------------------------- P29.1.02 optional hook
def test_policy_ref_hook_is_recorded_only_never_grants_eligibility_and_is_not_in_the_hash():
    from src.forecast import evaluate as ev
    from src.forecast.base import ForecastError, History
    from src.forecast.registry import METHODS
    rng = np.random.default_rng(1)
    h = History(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(1100))), pd.bdate_range("2014-01-01", periods=1100))
    kw = dict(horizon=5, n_origins=25, n_paths=50, step=10, seed=1, tier="exploratory")
    a = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, **kw)
    b = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, policy_ref="ts.forecast.protocol", **kw)
    assert a["status"]["proposed_policy_ref"] is None and b["status"]["proposed_policy_ref"] == "ts.forecast.protocol"
    assert b["status"]["policy_registered"] is False and b["status"]["promotion_eligible"] is False and b["status"]["promotion_blockers"] == a["status"]["promotion_blockers"]
    assert a["identity"]["hash"] == b["identity"]["hash"]
    for bad in ("", "x" * 81, 5):
        with pytest.raises(ForecastError):
            ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, policy_ref=bad, **kw)
    from src.benchmarks import policy
    assert not any(k.startswith("ts.forecast") for k in policy.POLICIES) if hasattr(policy, "POLICIES") else True      # nothing registered by this stream
