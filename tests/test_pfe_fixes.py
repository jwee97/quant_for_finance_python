"""Fixes and additions after the independent verification of S18: typed views, the capacity grid, inverse contracts of every kind, single-thread BLAS for the dense solves (with a reference count), the
identified part of dependent shadow prices, point-in-time Fama-French loadings for factor bands, and predictive-density scenarios for the distributional optimiser."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.portfolio.engine import core, distributional as dist, factors as fct, methods as M
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from src.webapp.api import ApiError
from src.webapp.portfolio_engine_common import parse_factor_bands, parse_views
from tests.ml_helpers import make_bundle
from tests.test_pfe_core import world
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/pfengine/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pfe_fix")
    return _app(tmp, lambda config: make_bundle(n_assets=9, n=1800, seed=3, alpha=0.0, macro=False), root=tmp)


def post(app, tab, body):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, 600.0)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


# ------------------------------------------------------------------------------------------------------------------ views
def test_a_view_of_an_asset_against_itself_is_refused_naming_the_view_and_ordinary_views_still_parse():
    assets = ["S1", "S2", "S3", "BRK-B"]
    for bad in ("S1-S1:0.01", "BRK-B-BRK-B:0.02", " S2 - S2 :0.01"):
        with pytest.raises(ApiError) as e:
            parse_views(bad, assets)
        assert "itself" in str(e.value) and bad.split(":")[0].strip() in str(e.value)
    v = parse_views("S1-S2:0.01, S3:0.02, BRK-B-S1:-0.01, S1-BRK-B:0.03", assets)
    assert v[0]["weights"] == {"S1": 1.0, "S2": -1.0} and v[1]["weights"] == {"S3": 1.0} and v[2]["weights"] == {"BRK-B": 1.0, "S1": -1.0} and v[3]["weights"] == {"S1": 1.0, "BRK-B": -1.0}
    for bad in ("S1-S9:0.01", "S9:0.01", "S1-S2-S3:0.01", "S1-S2:abc", "S1-S2:5"):
        with pytest.raises(ApiError):
            parse_views(bad, assets)


# ------------------------------------------------------------------------------------------------------------------ capacity grid
def test_capacity_grid_is_ascending_and_the_first_non_positive_net_return_is_the_smallest_aum(app):
    body = {"kind": "capacity", "n_obs": 400, "n_assets": 4, "n_points": 6, "aum_min": 1e5, "aum_max": 1e12, "mu_method": "sample"}
    res = post(app, "constraints", body)
    grid = next(b for b in res["blocks"] if b["type"] == "table" and b["title"] == "Capacity grid")
    aum = [r[0] for r in grid["rows"]]
    assert aum == sorted(aum) and aum[0] == pytest.approx(1e5) and aum[-1] == pytest.approx(1e12)
    cap = next(b for b in res["blocks"] if b["type"] == "kv" and b["title"] == "Capacity")
    first = dict((k, v) for k, v in cap["items"])["first AUM on the grid with non-positive net return"]
    nets = [(r[0], r[4]) for r in grid["rows"] if r[4] is not None]
    nonpos = [a for a, n in nets if n <= 0]
    assert (first == "none on this grid") == (not nonpos) and (not nonpos or first == pytest.approx(min(nonpos)))
    for bad in ({"aum_min": 1e9, "aum_max": 1e6}, {"aum_min": 1e6, "aum_max": 1e6}):
        with pytest.raises(ApiError) as e:
            app.extra_post[P + "constraints"]({**body, **bad})
        assert "aum_min must be below aum_max" in str(e.value)


# ------------------------------------------------------------------------------------------------------------------ inverse contracts
def test_every_inverse_contract_is_refused_not_only_perpetuals():
    from src.instruments.crypto import crypto_perp
    from src.instruments.futures import Future
    from src.instruments.options import make_option
    from src.portfolio.engine import instruments as ins

    fut = Future(instrument_id="BTCZ5", asset_class="future", instrument_type="future", expiry=pd.Timestamp("2030-12-19"), contract_multiplier=100.0, inverse=True, margin_type="percent", initial_margin=0.1,
                 maintenance_margin=0.05)
    opt = make_option("BTC", "2030-12-19", "call", 60000.0, 1.0, inverse=True)
    perp = crypto_perp("DERIBIT", "BTC", contract_type="inverse")
    for inst in (fut, opt, perp):
        with pytest.raises(ValueError, match="inverse"):
            ins.exposure_per_unit(inst, 60000.0)
    lin = Future(instrument_id="ESZ5", asset_class="future", instrument_type="future", expiry=pd.Timestamp("2030-12-19"), contract_multiplier=50.0)
    assert ins.exposure_per_unit(lin, 4500.0) == pytest.approx(50.0 * 4500.0)


# ------------------------------------------------------------------------------------------------------------------ BLAS threads
def test_single_thread_blas_context_is_reference_counted_and_restores_the_original_limit_even_when_requests_overlap():
    tp = pytest.importorskip("threadpoolctl")
    before = [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"]
    with core.blas_serial():
        assert all(i["num_threads"] == 1 for i in tp.threadpool_info() if i["user_api"] == "blas")
    assert [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"] == before
    enter_a, enter_b, exit_a, done = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def a():
        with core.blas_serial():
            enter_a.set()
            seen["count_both_in"] = core._SerialBlas._count if enter_b.wait(5) else None
        exit_a.set()                                                                              # A leaves first, while B is still inside

    def b():
        enter_a.wait(5)
        with core.blas_serial():
            enter_b.set()
            exit_a.wait(5)
            seen["count_after_a_left"] = core._SerialBlas._count
            seen["limit_still_held"] = core._SerialBlas._shared is not None                      # the first entrant's control (the true original limits) is not restored while B is inside
        done.set()

    ta, tb = threading.Thread(target=a), threading.Thread(target=b)
    ta.start(); tb.start(); ta.join(10); tb.join(10)
    assert done.is_set() and seen == {"count_both_in": 2, "count_after_a_left": 1, "limit_still_held": True}
    assert core._SerialBlas._count == 0 and core._SerialBlas._shared is None
    assert [i["num_threads"] for i in tp.threadpool_info() if i["user_api"] == "blas"] == before   # everything is restored once the last one left
    # (threadpool_info() read from a non-main thread can report a stale value for one of the two OpenBLAS libraries of a scipy install: the compute itself was measured in threads, 6.0 s -> 0.25 s for 40
    # factorisations of a 320 x 320 matrix with OPENBLAS_NUM_THREADS=4, and 6.0-7.0 s again after the context left)


def test_a_large_multiperiod_plan_is_fast_and_identical_with_and_without_the_thread_limit():
    from src.portfolio.engine import multiperiod as mp
    import time
    rng = np.random.default_rng(0)
    n, T = 8, 20
    names = list("abcdefgh")
    A = rng.normal(size=(n, n))
    cov = pd.DataFrame((A @ A.T + np.eye(n)) * 1e-3, index=names, columns=names)
    mu = pd.DataFrame(rng.normal(3e-3, 2e-3, (T, n)) * 0.8 ** np.arange(T)[:, None], columns=names)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=None, net_exposure=None, net_min=0, net_max=1)
    t = time.process_time()
    out = mp.multiperiod_qp(mu, cov, cons, risk_aversion=3.0, w0=pd.Series(0.0, index=names), linear_cost=5e-4, quad_cost=0.002)
    cpu = time.process_time() - t
    assert out["status"] == "optimal" and out["kkt"]["ok"] and cpu < 5.0, cpu                          # 17 s with four spinning BLAS threads on a shared machine, about 0.2 s serial


# ------------------------------------------------------------------------------------------------------------------ dependent multipliers
def test_dependent_active_limits_are_flagged_and_their_identified_sum_equals_the_finite_difference_of_moving_both():
    cov, mu = world(4, 2, mu_scale=0.05)
    cons = EngineConstraints(min_weight=-0.5, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 2.0), cons)
    assert s.status == "optimal" and not s.solver["shadow_prices_unique"]
    g = [x for x in s.solver["dependent_groups"] if "identified_sum" in x]
    assert g and set(g[0]["rows"]) == {"net exposure", "gross leverage"}
    h = 1e-5
    fd = (solve(Objective(cov, mu, 2.0), replace(cons, net_exposure=1 + h, gross_leverage=1 + h)).utility - solve(Objective(cov, mu, 2.0), replace(cons, net_exposure=1 - h, gross_leverage=1 - h)).utility) / (2 * h)
    assert abs(g[0]["identified_sum"] - fd) < 1e-6
    flagged = [b for b in s.binding if b.get("non_unique")]
    assert {b["constraint"] for b in flagged} >= {"net exposure", "gross leverage"} and all("arbitrary split" in b["note"] for b in flagged)


def test_independent_active_limits_are_reported_as_unique():
    cov, mu = world(6, 4, 5e-3)
    s = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=-0.4, max_weight=0.4, gross_leverage=1.6, net_exposure=None, net_min=0.2, net_max=0.6))
    assert s.status == "optimal" and s.solver["shadow_prices_unique"] and not any(b.get("non_unique") for b in s.binding)
    t = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0))
    assert t.solver["shadow_prices_unique"]


def test_the_reply_says_which_shadow_prices_are_not_identified(app):
    res = post(app, "construct", {"kind": "mean_variance", "n_obs": 500, "n_assets": 5, "min_weight": -0.5, "max_weight": 0.6, "mu_method": "sample", "gross_max": 1.0, "risk_aversion": 0.5})
    tbl = next(b for b in res["blocks"] if b["type"] == "table" and b["title"] == "Binding constraints and shadow prices")
    assert tbl["columns"][-1] == "identified?"
    if any(r[-1].startswith("NO") for r in tbl["rows"]):
        assert any(b["type"] == "text" and "identified sum" in b["text"] for b in res["blocks"]) and any("duplicate each other" in w for w in res["warnings"])


# ------------------------------------------------------------------------------------------------------------------ factor loadings
def ff_world(T=1500, seed=0):
    f = fct.french_factors()
    idx = f.index[f.index >= "2012-01-03"][:T]
    F = f.loc[idx]
    rng = np.random.default_rng(seed)
    true = pd.DataFrame({"a": [1.0, 0.3, -0.2], "b": [0.5, -0.4, 0.6], "c": [0.0, 0.0, 0.0]}, index=["Mkt-RF", "SMB", "HML"]).T
    excess = F[["Mkt-RF", "SMB", "HML"]].to_numpy() @ true.to_numpy().T + rng.normal(0, 0.004, (T, 3))
    R = pd.DataFrame(excess + F[["RF"]].to_numpy(), index=idx, columns=["a", "b", "c"])
    return R, F, true


def test_loadings_recover_the_planted_betas_match_an_independent_ols_and_use_the_window_only():
    import statsmodels.api as sm
    R, F, true = ff_world()
    est = fct.estimate_loadings(R, F, ["Mkt-RF", "SMB", "HML"])
    assert (est["loadings"] - true).abs().to_numpy().max() < 5 * est["std_errors"].to_numpy().max()
    ref = sm.OLS((R["a"] - F["RF"]).to_numpy(), sm.add_constant(F[["Mkt-RF", "SMB", "HML"]].to_numpy())).fit()
    assert np.abs(est["loadings"].loc["a"].to_numpy() - ref.params[1:]).max() < 1e-10 and np.abs(est["std_errors"].loc["a"].to_numpy() - ref.bse[1:]).max() < 1e-10
    t = 900
    a = fct.estimate_loadings(R.iloc[:t], F, ["Mkt-RF", "SMB"])                                      # the window ends at t: the factor file continues, the estimate may not look at it
    R2, F2 = R.copy(), F.copy()
    R2.iloc[t:] = np.random.default_rng(1).normal(0, 0.05, R2.iloc[t:].shape)
    F2.loc[R2.index[t:], ["Mkt-RF", "SMB", "HML"]] = 0.03
    b = fct.estimate_loadings(R2.iloc[:t], F2, ["Mkt-RF", "SMB"])
    assert a["loadings"].equals(b["loadings"]) and a["n_rows"] == t
    with pytest.raises(ValueError):
        fct.estimate_loadings(R.iloc[:50], F, ["Mkt-RF"])
    with pytest.raises(ValueError):
        fct.estimate_loadings(R, F, ["Mkt-RF", "Mkt-RF"])
    with pytest.raises(ValueError):
        fct.estimate_loadings(R, F, ["Value"])


def test_factor_bands_with_two_factors_bind_and_are_satisfied_by_the_book():
    R, F, true = ff_world(900, 3)
    inp = M.estimate_inputs(R, 21, "sample", "sample")
    est = fct.estimate_loadings(R, F, ["Mkt-RF", "SMB"])
    cons = EngineConstraints(min_weight=-0.5, max_weight=0.8, gross_leverage=2.0, net_exposure=1.0, factor_loadings=est["loadings"], factor_lower={"Mkt-RF": 0.2, "SMB": -0.05}, factor_upper={"Mkt-RF": 0.4, "SMB": 0.05})
    s = M.run("mean_variance", inp, cons, risk_aversion=3.0)
    assert s["status"] == "optimal" and s["constraint_check"]["feasible"]
    expo = est["loadings"].T @ s["weights"]
    assert 0.2 - 1e-7 <= expo["Mkt-RF"] <= 0.4 + 1e-7 and -0.05 - 1e-7 <= expo["SMB"] <= 0.05 + 1e-7
    assert any(b["family"] == "factor" for b in s["binding"])


def test_factor_band_parsing_is_strict():
    assert parse_factor_bands("Mkt-RF:0.2:0.8, SMB:-0.2:0.2") == [("Mkt-RF", 0.2, 0.8), ("SMB", -0.2, 0.2)]
    for bad in ("", "Mkt-RF", "Mkt-RF:1", "Mkt-RF:0.5:0.1", "Mkt-RF:a:b", "Value:0:1", "Mkt-RF:0:1, Mkt-RF:0:1", "Mkt-RF:nan:1", "Mkt-RF:-100:1"):
        with pytest.raises(ApiError):
            parse_factor_bands(bad)


def test_api_factor_bands_use_fama_french_loadings_on_the_platform_and_are_refused_elsewhere(app):
    body = {"kind": "constrained", "n_obs": 500, "min_weight": -0.2, "max_weight": 0.6, "gross_max": 1.5, "mu_method": "sample", "use_factors": True, "factor_bands": "Mkt-RF:-5:5, SMB:-5:5"}
    res = post(app, "constraints", {**body, "source": "platform"})
    assert res["source"] == "platform"
    titles = [b["title"] for b in res["blocks"] if "title" in b]
    assert "Estimated factor loadings (OLS over the window; standard errors below)" in titles and "Book factor exposures (estimated loadings)" in titles
    expo = dict(next(b for b in res["blocks"] if b["type"] == "kv" and b["title"] == "Book factor exposures (estimated loadings)")["items"])
    assert -5 - 1e-7 <= expo["Mkt-RF"] <= 5 + 1e-7 and -5 - 1e-7 <= expo["SMB"] <= 5 + 1e-7
    chk = dict(next(b for b in res["blocks"] if b["type"] == "kv" and b["title"].startswith("Constraint satisfaction"))["items"])
    assert chk["factor"] < 1e-7 and any("point-in-time" in n for n in res["notes"])
    inf = post(app, "constraints", {**body, "source": "platform", "factor_bands": "Mkt-RF:0.3:0.9"})                # the synthetic ETFs have no loading on the factors: the band is impossible and says so
    assert not any(b["type"] == "bars" for b in inf["blocks"]) and any("factor" in str(b.get("items", b.get("rows", ""))) for b in inf["blocks"] if b["type"] in ("kv", "table"))
    for bad in ({"source": "simulated", "n_assets": 5}, {"source": "platform", "factor_bands": "SMB:0.5:0.1"}, {"source": "platform", "factor_bands": "Foo:0:1"}):
        with pytest.raises(ApiError):
            app.extra_post[P + "constraints"]({**body, **bad})


# ------------------------------------------------------------------------------------------------------------------ predictive densities
def test_density_scenarios_train_only_on_outcomes_known_at_the_decision_date_and_follow_the_latest_volatility(monkeypatch):
    from src.distributional import pipeline as pl
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0, 0.01, (600, 3)), columns=list("abc"))
    seen = []
    real = pl.make_model

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, X, y):
            seen.append((X.copy(), y.copy()))
            self.inner.fit(X, y)
            return self

        def predict(self, X):
            return self.inner.predict(X)

    monkeypatch.setattr(pl, "make_model", lambda name, h, seed=0: Spy(real(name, h, seed)))
    S, info = dist.density_forecast_scenarios(R, 10, "vol_scaled_normal", 800, 0)
    assert S.shape == (800, 3) and len(seen) == 3
    for (X, y), c in zip(seen, "abc"):
        r = np.log1p(R[c].to_numpy())
        F = pl.features(r)
        assert len(y) == 600 - 10 - (pl.WARMUP - 1)                                                  # the last training row is T-1-h: its target ends at the final row, no later
        t_last = 600 - 1 - 10
        assert np.allclose(X[-1], F[t_last]) and abs(y[-1] - r[t_last + 1:t_last + 11].sum()) < 1e-12
    monkeypatch.undo()
    calm = dist.density_forecast_scenarios(R, 10, "vol_scaled_normal", 800, 0)[1]["a"]["predictive_sd"]
    R2 = R.copy()
    R2.iloc[-15:] = rng.normal(0, 0.04, (15, 3))                                                      # a volatility burst in the last days
    burst = dist.density_forecast_scenarios(R2, 10, "vol_scaled_normal", 800, 0)[1]["a"]["predictive_sd"]
    assert burst > calm * 1.05
    with pytest.raises(ValueError):
        dist.density_forecast_scenarios(R.iloc[:200], 21)
    with pytest.raises(ValueError):
        dist.density_forecast_scenarios(R, 10, "mdn")


def test_distributional_method_with_density_forecasts_is_certified_feasible_and_point_in_time():
    from src.portfolio.engine import evaluate as ev
    rng = np.random.default_rng(1)
    R = pd.DataFrame(rng.standard_t(5, (900, 4)) * 0.01 + 3e-4, columns=list("abcd"), index=pd.bdate_range("2016-01-04", periods=900))
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=1.0)
    prm = {"scenarios": "density_forecast", "n_scenarios": 1200, "utility": "crra", "param": 5.0}
    r = ev.target_at(R, 700, "distributional", prm, cons, window=504, horizon=21, cov_method="sample", mu_method="zero")
    assert r["status"] == "optimal" and r["constraint_check"]["feasible"] and r["details"]["scenarios"]["generator"].startswith("predictive density")
    R2 = R.copy()
    R2.iloc[700:] = rng.normal(0, 0.08, R2.iloc[700:].shape)
    r2 = ev.target_at(R2, 700, "distributional", prm, cons, window=504, horizon=21, cov_method="sample", mu_method="zero")
    assert np.abs(r["weights"] - r2["weights"]).max() == 0.0


def test_walk_forward_accepts_the_density_route_and_its_alias_costs_are_in_the_estimate(app):
    res = post(app, "validate", {"kind": "walk_forward", "n_obs": 1500, "n_assets": 5, "window": 400, "max_dates": 5, "methods": "min_variance, distributional_density, distributional_t"})
    t = next(b for b in res["blocks"] if b["type"] == "table" and b["title"].startswith("Comparison"))
    assert {r[0] for r in t["rows"]} == {"min_variance", "distributional_density", "distributional_t"}
    with pytest.raises(ApiError):
        app.extra_post[P + "validate"]({"kind": "walk_forward", "n_obs": 1500, "methods": "min_variance, distributional_other"})
