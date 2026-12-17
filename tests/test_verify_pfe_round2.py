"""Round-2 independent verification of the S18 fix round: inverse contracts of every kind, view parsing, the reference-counted single-thread BLAS context (thread safety, no stuck state, measured CPU against the
estimates), the capacity grid, the risk-budget estimate, the per-solve shadow-price flags, point-in-time Fama-French loadings, predictive-density scenarios, and the multiple-testing accounting of the density study."""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from src.instruments.crypto import crypto_perp
from src.instruments.futures import Future
from src.instruments.options import make_option
from src.portfolio.engine import core
from src.portfolio.engine import factors as fct
from src.portfolio.engine import instruments as ins
from src.portfolio.engine import methods as M
from src.portfolio.engine import multiperiod as mp
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from src.webapp.alpha_ml_common import validate
from src.webapp.api import ApiError
from src.webapp.portfolio_engine_api import PortfolioEngineApi
from src.webapp.portfolio_engine_common import parse_views
from tests.ml_helpers import make_bundle
from tests.pfe_verify_util import world
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/pfengine/"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pfe_r2")
    bundle = make_bundle(n_assets=9, n=1800, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, tab, body, timeout=600.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


# ----------------------------------------------------------------------------------------------------------------------------------- D7: inverse contracts
def _future(**kw):
    d = dict(instrument_id="ESZ5", asset_class="future", instrument_type="future", expiry=pd.Timestamp("2030-12-19"), contract_multiplier=50.0, lot_size=1.0, tick_size=0.25, margin_type="fixed",
             initial_margin=12000.0, maintenance_margin=11000.0, currency="USD", settlement_type="cash")
    d.update(kw)
    return Future(**d)


def test_the_inverse_contract_fixtures_are_really_constructible_so_the_refusal_is_the_engines_and_not_the_constructors():
    """Round 1 pinned the defect with a fixture whose constructor itself raised (maintenance margin above initial): the strict xfail passed for the wrong reason. Here the fixtures are built first, outside any
    pytest.raises, and the refusal of exposure_per_unit is what is asserted."""
    inv_future = _future(inverse=True, margin_type="percent", initial_margin=0.1, maintenance_margin=0.05)
    lin_future = _future(inverse=False, margin_type="percent", initial_margin=0.1, maintenance_margin=0.05)
    inv_perp = crypto_perp("DERIBIT", "BTC", contract_type="inverse")
    lin_perp = crypto_perp("BINANCE", "BTC", contract_type="linear")
    opt = make_option("SPY", "2030-01-18", "call", 100.0)
    inv_opt = replace(opt, inverse=True)
    assert inv_future.inverse and not lin_future.inverse and inv_perp.inverse and not lin_perp.inverse and not opt.inverse and inv_opt.inverse
    for bad in (inv_future, inv_perp, inv_opt):
        with pytest.raises(ValueError, match="inverse"):
            ins.exposure_per_unit(bad, 60000.0)
    assert ins.exposure_per_unit(lin_future, 60000.0) == 50.0 * 60000.0
    assert ins.exposure_per_unit(lin_perp, 60000.0) == lin_perp.contract_multiplier * 60000.0
    assert ins.exposure_per_unit(opt, 100.0, delta=0.5) == 100.0 * 100.0 * 0.5
    with pytest.raises(ValueError, match="inverse"):
        ins.contracts_for_weights(pd.Series({"X": 0.1}), 1e6, {"X": inv_future}, {"X": 60000.0})
    with pytest.raises(ValueError, match="inverse"):
        ins.exposure_table({"X": inv_future}, {"X": 60000.0})


# ----------------------------------------------------------------------------------------------------------------------------------- D1: views
ASSETS = ["S1", "S2", "S3", "BRK-B", "A-B", "A", "B"]


def test_view_parsing_self_pair_duplicate_names_with_dashes_and_unknown_legs():
    ok = parse_views("S1-S2:0.01", ASSETS)
    assert ok == [{"weights": {"S1": 1.0, "S2": -1.0}, "q": 0.01}]
    assert parse_views("S3:0.02", ASSETS)[0]["weights"] == {"S3": 1.0}
    assert parse_views("BRK-B-S1:0.01", ASSETS)[0]["weights"] == {"BRK-B": 1.0, "S1": -1.0}              # a name with '-' as the first leg
    assert parse_views("S1-BRK-B:0.01", ASSETS)[0]["weights"] == {"S1": 1.0, "BRK-B": -1.0}              # ... as the second leg
    assert parse_views("BRK-B:0.01", ASSETS)[0]["weights"] == {"BRK-B": 1.0}                              # the whole text is one name
    assert parse_views(" S1 - S2 : 0.01 ", ASSETS)[0]["weights"] == {"S1": 1.0, "S2": -1.0}
    for bad in ("S1-S1:0.01", "BRK-B-BRK-B:0.01", "S1-S9:0.01", "S9:0.01", "S1-S2-S3:0.01", "S1-S2:abc", "S1-S2:nan", "S1-S2:inf", "S1-S2:5", "-S1:0.01", "S1-:0.01", "S1-S2", ":0.01"):
        with pytest.raises(ApiError):
            parse_views(bad, ASSETS)
    two = parse_views("S1-S2:0.01, S1-S2:-0.01", ASSETS)                                                    # contradictory duplicates are the user's affair, but each is parsed correctly
    assert len(two) == 2 and two[0]["weights"] == two[1]["weights"]
    # ambiguity: 'A-B' is both an asset name and the pair (A, B): the engine takes the asset; it must at least be deterministic and documented in the reply (checked below by the absolute weight)
    assert parse_views("A-B:0.01", ASSETS)[0]["weights"] == {"A-B": 1.0}


def test_the_black_litterman_endpoint_refuses_a_self_view_and_a_good_view_moves_the_posterior_in_the_stated_direction(app):
    with pytest.raises(ApiError, match="itself"):
        app.extra_post[P + "construct"]({"kind": "black_litterman", "n_obs": 400, "n_assets": 4, "views_text": "S1-S1:0.01"})
    res = post(app, "construct", {"kind": "black_litterman", "n_obs": 600, "n_assets": 4, "views_text": "S1-S2:0.05", "tau": 0.5, "view_confidence": 5.0})
    tbl = [b for b in res["blocks"] if b["type"] == "table" and b["title"].startswith("Equilibrium and posterior")][0]
    rows = {r[0]: r for r in tbl["rows"]}
    assert (rows["S1"][2] - rows["S1"][1]) > 0 > (rows["S2"][2] - rows["S2"][1])


# ----------------------------------------------------------------------------------------------------------------------------------- D2: BLAS context
def _blas_threads():
    return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}


def test_blas_context_restores_the_original_thread_count_after_exceptions_nesting_and_overlapping_threads():
    original = _blas_threads()
    assert len(original) == 1
    with pytest.raises(RuntimeError):
        with core.blas_serial():
            assert _blas_threads() == {1}
            raise RuntimeError("boom")
    assert _blas_threads() == original
    with core.blas_serial():
        with core.blas_serial():
            assert _blas_threads() == {1}
        assert _blas_threads() == {1}
    assert _blas_threads() == original
    errors = []

    def worker(seed):
        rnd = random.Random(seed)
        for _ in range(30):
            try:
                with core.blas_serial():
                    time.sleep(rnd.random() * 0.01)
                    if rnd.random() < 0.3:
                        raise RuntimeError("boom")
                    with core.blas_serial():
                        time.sleep(rnd.random() * 0.004)
            except RuntimeError:
                pass
            except Exception as e:                                                                          # noqa: BLE001
                errors.append(repr(e))

    ts = [threading.Thread(target=worker, args=(s,)) for s in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and core._SerialBlas._count == 0 and core._SerialBlas._shared is None
    assert _blas_threads() == original, "BLAS was left at the wrong thread count after overlapping contexts"


def test_blas_is_serial_exactly_while_any_context_is_held_and_every_api_request_leaves_it_restored(app):
    original = _blas_threads()
    seen = []
    # The context now wraps a single solve (portfolio.engine.core.solve and equity.qp.solve_qp_ipm), not the whole request handler (WORKSTREAM fix round: a handler-wide wrap
    # slowed other threads' matrix products for the whole request). The spy therefore sits inside the solve.
    orig_solve = core._solve

    def spy(*a, **k):
        seen.append(_blas_threads())
        return orig_solve(*a, **k)

    core._solve = spy
    try:
        post(app, "construct", {"kind": "min_variance", "n_obs": 300, "n_assets": 4})
        with pytest.raises(ApiError):
            app.extra_post[P + "construct"]({"kind": "mean_variance", "n_obs": 300, "n_assets": 4, "max_weight": 0.1})      # infeasible: a normal reply, not an error
            raise ApiError("force the error path")
    finally:
        core._solve = orig_solve
    assert seen and all(s == {1} for s in seen), seen          # inside the solve BLAS is serial (the spy sits inside the context)
    assert _blas_threads() == original


def test_serial_blas_makes_a_dense_plan_far_cheaper_in_cpu_and_the_estimates_bound_the_cpu_within_a_factor_two():
    n, T = 8, 20
    rng = np.random.default_rng(7)
    A = rng.normal(size=(n, n + 3))
    names = [f"S{i + 1}" for i in range(n)]
    cov = pd.DataFrame(A @ A.T / (n + 3) * 0.002, index=names, columns=names)
    mu0 = pd.Series(0.004 * rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.5, n), index=names)
    path = pd.DataFrame([mu0.to_numpy() * 0.8 ** t for t in range(T)], columns=names)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=1.0, net_exposure=None, long_only=True)
    w0 = pd.Series(0.0, index=names)
    c0 = time.process_time()
    r = mp.multiperiod_qp(path, cov, cons, risk_aversion=5.0, w0=w0, linear_cost=5e-4, quad_cost=0.002)
    cpu = time.process_time() - c0
    assert r["status"] == "optimal" and r["kkt"]["ok"]
    # the same problem solved by an independent route (stacked normal equations are unconstrained, so compare the utility with the myopic path instead)
    myo = mp.myopic_path(path, cov, cons, risk_aversion=5.0, w0=w0, linear_cost=5e-4, quad_cost=0.002)
    um = mp.total_utility(myo.to_numpy(), path.to_numpy(), cov.to_numpy(), 5.0, 0.002, 5e-4, w0.to_numpy())
    assert r["utility"] >= um - 1e-12
    est = 0.3 + T * n ** 2 * 3e-4 + 0.2                                                                       # est_multiperiod of the kind, recomputed from its documented formula
    assert cpu < 2.0 * est + 1.0, (cpu, est)


@pytest.mark.parametrize("body", [{"kind": "multiperiod", "n_assets": 8, "periods": 20}, {"kind": "multiperiod", "n_assets": 12, "periods": 30}, {"kind": "risk_budget", "n_assets": 10, "n_obs": 750},
                                  {"kind": "risk_budget", "n_assets": 8, "n_obs": 300}, {"kind": "risk_budget", "n_assets": 15, "n_obs": 1500}])
def test_cpu_time_of_the_dynamic_kinds_is_below_twice_the_estimate_and_requests_over_six_seconds_are_jobs(app, body):
    routes = PortfolioEngineApi(app).routes
    k = routes.index["dynamic"][body["kind"]]
    est = float(k.est(validate(k, body)))
    c0 = time.process_time()
    res = app.extra_post[P + "dynamic"](body)
    is_job = "job" in res and "blocks" not in res
    if is_job:
        wait(app, res, 900)
    cpu = time.process_time() - c0
    assert (est > 6.0) == is_job, (est, is_job)
    assert cpu <= 2.0 * est + 0.5, (body, est, cpu)
    assert est <= 6.0 * max(cpu, 0.3) + 2.0, ("an estimate that over-promises by far makes everything a job", body, est, cpu)


def test_the_risk_budget_estimate_grows_with_the_window():
    routes = PortfolioEngineApi.__init__
    from src.webapp.portfolio_engine_kinds import est_risk_budget
    base = {"n_assets": 10, "cov_method": "lw_constant_correlation"}
    e = [est_risk_budget({**base, "n_obs": n}) for n in (300, 750, 1500, 3000)]
    assert e == sorted(e) and e[-1] > 5 * e[0] and e[0] < 6.0 and e[-1] > 30.0


# ----------------------------------------------------------------------------------------------------------------------------------- D3: capacity
def test_capacity_refuses_equal_or_inverted_aum_limits_and_the_grid_is_ascending_with_the_smallest_nonpositive_aum_reported(app):
    for lo, hi in ((1e9, 1e6), (1e6, 1e6)):
        with pytest.raises(ApiError, match="aum_min"):
            app.extra_post[P + "constraints"]({"kind": "capacity", "n_obs": 400, "n_assets": 4, "n_points": 4, "aum_min": lo, "aum_max": hi})
    res = post(app, "constraints", {"kind": "capacity", "n_obs": 500, "n_assets": 5, "n_points": 8, "aum_min": 1e4, "aum_max": 1e13, "impact_y": 5.0, "mu_method": "sample"})
    t = [b for b in res["blocks"] if b["type"] == "table" and b["title"] == "Capacity grid"][0]
    aum = [r[0] for r in t["rows"]]
    assert aum == sorted(aum) and len(set(aum)) == len(aum)
    nonpos = [r[0] for r in t["rows"] if r[4] is not None and r[4] <= 0]
    kv_ = dict([x for b in res["blocks"] if b["type"] == "kv" and b["title"] == "Capacity" for x in b["items"]])
    key = "first AUM on the grid with non-positive net return"
    assert (kv_[key] == "none on this grid") == (not nonpos)
    if nonpos:
        assert abs(kv_[key] - min(nonpos)) < 1e-6 * min(nonpos)


# ----------------------------------------------------------------------------------------------------------------------------------- shadow-price flags
def _fd_sum(obj, cons, h=1e-5):
    up = solve(obj, replace(cons, net_exposure=cons.net_exposure + h, gross_leverage=cons.gross_leverage + h))
    dn = solve(obj, replace(cons, net_exposure=cons.net_exposure - h, gross_leverage=cons.gross_leverage - h))
    return (up.utility - dn.utility) / (2 * h)


def test_dependent_active_limits_are_flagged_per_solve_and_the_identified_sum_equals_the_finite_difference():
    cov, mu = world(4, 2, mu_scale=0.05)
    cons = EngineConstraints(min_weight=-0.5, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 2.0), cons)
    assert s.status == "optimal" and not s.solver["shadow_prices_unique"]
    groups = s.solver["dependent_groups"]
    assert groups and any(set(g["rows"]) >= {"net exposure", "gross leverage"} for g in groups)
    g = next(g for g in groups if set(g["rows"]) >= {"net exposure", "gross leverage"})
    assert abs(g["identified_sum"] - _fd_sum(Objective(cov, mu, 2.0), cons)) < 1e-6
    by = {b["constraint"]: b for b in s.binding}
    assert by["net exposure"].get("non_unique") and by["gross leverage"].get("non_unique")
    assert abs(by["net exposure"]["multiplier"] + by["gross leverage"]["multiplier"] - g["identified_sum"]) < 1e-9


def test_independent_active_limits_are_reported_unique_and_a_group_row_that_duplicates_the_budget_is_flagged():
    flags = []
    for seed in range(8):
        cov, mu = world(6, 40 + seed, mu_scale=0.03)
        names = list(cov.columns)
        cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=3.0, net_exposure=1.0, group_map={names[0]: "g", names[1]: "g"}, group_limits={"g": 0.35})
        s = solve(Objective(cov, mu, 2.0), cons)
        assert s.status == "optimal"
        flags.append(s.solver["shadow_prices_unique"])
    assert all(flags), "false alarms on problems whose active limits are independent"
    cov, mu = world(4, 3, mu_scale=0.05)
    names = list(cov.columns)
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=3.0, net_exposure=1.0, group_map={n: "all" for n in names}, group_limits={"all": 1.0})     # the group row IS the budget row
    s = solve(Objective(cov, mu, 2.0), cons)
    assert s.status == "optimal" and not s.solver["shadow_prices_unique"]
    assert {"net exposure", "group all"} <= set(s.solver["dependent_active_rows"])
    s2 = solve(Objective(cov, mu, 2.0), replace(cons, group_limits={"all": 2.0}))
    assert s2.solver["shadow_prices_unique"]


def test_the_api_reply_names_the_non_identified_shadow_prices(app):
    res = post(app, "constraints", {"kind": "constrained", "n_obs": 400, "n_assets": 5, "min_weight": -0.5, "max_weight": 0.6, "gross_max": 1.0, "mu_method": "sample", "cost_bps": 0.0})
    tbl = [b for b in res["blocks"] if b["type"] == "table" and b["title"].startswith("Binding constraints")]
    if tbl and any("NO" in str(r[-1]) for r in tbl[0]["rows"]):
        assert any("duplicate" in w for w in res["warnings"])
    else:
        pytest.skip("the simulated world did not bind both rows")


# ----------------------------------------------------------------------------------------------------------------------------------- factor loadings
def _factor_world(T=900, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=T)
    F = pd.DataFrame(rng.normal(0, [0.01, 0.005, 0.005], (T, 3)), index=idx, columns=["Mkt-RF", "SMB", "HML"])
    F["RF"] = 0.0001
    B = np.array([[1.0, 0.4, -0.2], [0.6, -0.3, 0.5], [1.2, 0.0, 0.0], [0.2, 0.8, 0.3]])
    R = pd.DataFrame(F[["Mkt-RF", "SMB", "HML"]].to_numpy() @ B.T + 0.0001 + rng.normal(0, 0.004, (T, 4)) + 0.0002, index=idx, columns=list("abcd"))
    return R, F, B


def test_loadings_are_ols_of_excess_returns_equal_numpy_and_statsmodels_and_recover_the_planted_betas():
    import statsmodels.api as sm
    R, F, B = _factor_world()
    est = fct.estimate_loadings(R, F, ["Mkt-RF", "SMB", "HML"])
    X = np.column_stack([np.ones(len(R)), F[["Mkt-RF", "SMB", "HML"]].to_numpy()])
    for j, a in enumerate(R.columns):
        y = (R[a] - F["RF"]).to_numpy()
        beta = np.linalg.solve(X.T @ X, X.T @ y)
        res = sm.OLS(y, X).fit()
        assert np.abs(est["loadings"].loc[a].to_numpy() - beta[1:]).max() < 1e-12 and np.abs(est["std_errors"].loc[a].to_numpy() - res.bse[1:]).max() < 1e-12
        assert abs(est["r2"][a] - res.rsquared) < 1e-12
    assert (est["loadings"].to_numpy() - B).__abs__().max() < 5 * est["std_errors"].to_numpy().max()
    # factor subsets: dropping a factor changes the others only through omitted-variable bias (here the factors are independent: nearly unchanged)
    sub = fct.estimate_loadings(R, F, ["Mkt-RF"])
    assert np.abs(sub["loadings"]["Mkt-RF"] - est["loadings"]["Mkt-RF"]).max() < 0.15


def test_loadings_use_only_the_window_dates_even_when_the_factor_file_and_later_returns_are_rewritten():
    R, F, B = _factor_world()
    t = 700
    base = fct.estimate_loadings(R.iloc[:t], F, ["Mkt-RF", "SMB", "HML"])
    R2, F2 = R.copy(), F.copy()
    rng = np.random.default_rng(1)
    R2.iloc[t:] = rng.normal(0, 0.2, R2.iloc[t:].shape)
    F2.iloc[t:, :3] = rng.normal(0, 0.2, (len(F2) - t, 3))
    new = fct.estimate_loadings(R2.iloc[:t], F2, ["Mkt-RF", "SMB", "HML"])
    assert base["loadings"].equals(new["loadings"]) and base["std_errors"].equals(new["std_errors"]) and base["n_rows"] == t
    shifted = fct.estimate_loadings(R.iloc[:t], F.shift(1).dropna(), ["Mkt-RF"])             # a misaligned factor file is a different estimate (the alignment is by date, not by position)
    assert shifted["n_rows"] == t - 1 or shifted["n_rows"] == t
    with pytest.raises(ValueError):
        fct.estimate_loadings(R.iloc[:60], F, ["Mkt-RF"])


def test_two_factor_band_binds_has_a_shadow_price_equal_to_the_finite_difference_and_an_impossible_band_is_diagnosed():
    R, F, B = _factor_world(900, 2)
    est = fct.estimate_loadings(R, F, ["Mkt-RF", "SMB"])
    L = est["loadings"]
    inp = M.estimate_inputs(R, 21, "sample", "sample")
    base = EngineConstraints(min_weight=-0.5, max_weight=0.8, gross_leverage=2.5, net_exposure=1.0, factor_loadings=L, factor_lower={"Mkt-RF": 0.2, "SMB": -0.05}, factor_upper={"Mkt-RF": 0.4, "SMB": 0.05})
    obj = Objective(inp.cov, inp.mu, 3.0)
    s = solve(obj, base)
    assert s.status == "optimal"
    expo = L.T @ s.weights
    assert 0.2 - 1e-8 <= expo["Mkt-RF"] <= 0.4 + 1e-8 and -0.05 - 1e-8 <= expo["SMB"] <= 0.05 + 1e-8
    fam = [b for b in s.binding if b["family"] == "factor"]
    if fam:
        b = fam[0]
        f = b["constraint"].split()[-1]
        key = "factor_upper" if b["side"] == "upper" else "factor_lower"
        h = 1e-5
        up = solve(obj, replace(base, **{key: {**getattr(base, key), f: getattr(base, key)[f] + h}}))
        dn = solve(obj, replace(base, **{key: {**getattr(base, key), f: getattr(base, key)[f] - h}}))
        assert abs((up.utility - dn.utility) / (2 * h) - b["multiplier"]) < 1e-5 * max(1.0, abs(b["multiplier"]))
    else:
        pytest.fail("the chosen band was expected to bind")
    imp = solve(obj, replace(base, factor_lower={"Mkt-RF": 5.0, "SMB": -0.05}, factor_upper={"Mkt-RF": 6.0, "SMB": 0.05}, max_weight=0.8))
    assert imp.status == "infeasible" and "factor" in imp.infeasibility["by_family"] or "position" in imp.infeasibility["by_family"]
    assert imp.weights is None


def test_the_api_factor_bands_are_point_in_time_refuse_other_sources_and_loadings_come_from_the_window_only(app, monkeypatch):
    body = {"kind": "constrained", "source": "platform", "n_obs": 500, "min_weight": -0.2, "max_weight": 0.6, "gross_max": 1.5, "use_factors": True, "factor_bands": "Mkt-RF:-5:5, SMB:-5:5, HML:-5:5, RMW:-5:5, CMA:-5:5, Mom:-5:5"}
    a = post(app, "constraints", body)
    assert a["source"] == "platform"
    import src.webapp.portfolio_engine_kinds as pk
    real = pk.french_factors()
    cut = pd.Timestamp("2016-01-01")
    noise = np.random.default_rng(3).normal(0, 0.02, (len(real), 6))
    garbage = real.copy()
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    garbage[cols] = np.where((real.index >= cut)[:, None], noise, real[cols].to_numpy())             # the synthetic bundle runs from 2015: rewrite the factor file from 2016 on
    from src.webapp.alpha_ml_common import platform_prices
    window_end = platform_prices(app, 5, 300)[0].index[-1]
    later = real.copy()
    later[cols] = np.where((real.index > window_end)[:, None], noise, real[cols].to_numpy())          # point in time: rewrite ONLY the factor values after the window's last date ...
    monkeypatch.setattr(pk, "french_factors", lambda: later)
    a2 = post(app, "constraints", body)
    load = lambda r, t: [bl for bl in r["blocks"] if bl["type"] == "table" and bl["title"].startswith(t)]
    assert load(a2, "Estimated factor loadings") == load(a, "Estimated factor loadings") and load(a2, "Standard errors") == load(a, "Standard errors")
    monkeypatch.setattr(pk, "french_factors", lambda: garbage)
    b = post(app, "constraints", body)
    # the window is the most recent n_obs days of the unprotected data, which lie after 2016 for this bundle: the rewritten file DOES reach the window dates, so this run must differ
    est_a = [bl for bl in a["blocks"] if bl["type"] == "table" and bl["title"].startswith("Estimated factor loadings")][0]["rows"]
    est_b = [bl for bl in b["blocks"] if bl["type"] == "table" and bl["title"].startswith("Estimated factor loadings")][0]["rows"]
    assert est_a != est_b
    for bad in ({"source": "simulated", "n_assets": 5}, {"factor_bands": "SMB:0.5:0.1"}, {"factor_bands": "Value:0:1"}, {"factor_bands": "Mkt-RF:0:1, Mkt-RF:0:1"}, {"factor_bands": ""}):
        with pytest.raises(ApiError):
            app.extra_post[P + "constraints"]({**body, **bad})
    with pytest.raises(ApiError):
        app.extra_post[P + "constraints"]({**body, "source": "user_file", "returns_text": ";".join(",".join("0.001" for _ in range(3)) for _ in range(130))})


# ----------------------------------------------------------------------------------------------------------------------------------- predictive density
def _returns(T=520, n=3, seed=2):
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(0.5 * np.cumsum(rng.normal(0, 0.05, (T, n)), axis=0) * 0.2)
    return pd.DataFrame(rng.normal(0, 1, (T, n)) * vol + 0.0003, columns=list("ABC"), index=pd.bdate_range("2014-01-01", periods=T))


def test_density_training_rows_use_only_outcomes_known_at_the_decision_and_features_only_past_returns(monkeypatch):
    from src.distributional import pipeline as pl
    from src.portfolio.engine import distributional as dist
    X = _returns()
    h = 21
    captured = []
    real = pl.make_model

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, F, y):
            captured.append((F.copy(), y.copy()))
            self.inner.fit(F, y)
            return self

        def predict(self, F):
            return self.inner.predict(F)

    monkeypatch.setattr(pl, "make_model", lambda name, hh, seed=0: Spy(real(name, hh, seed)))
    dist.density_forecast_scenarios(X, h, "vol_scaled_normal", 600, 0)
    assert len(captured) == X.shape[1]
    T = len(X)
    for c, (F, y) in zip(X.columns, captured):
        r = np.log1p(X[c].to_numpy())
        # independent reconstruction: the training pairs are exactly the (row t, sum r[t+1..t+h]) with t + h <= T - 1 and t >= WARMUP - 1
        ts = np.arange(pl.WARMUP - 1, T - h)
        assert len(y) == len(ts)
        ref = np.array([r[t + 1:t + h + 1].sum() for t in ts])
        assert np.abs(np.sort(y) - np.sort(ref)).max() < 1e-12
        assert np.abs(y - ref).max() < 1e-12                                                  # same order: rows are time-ordered
        # the features of row t depend on r[:t + 1] only: garble everything after t and row t is unchanged
        t = 300
        r2 = r.copy()
        r2[t + 1:] = np.random.default_rng(0).normal(0, 0.1, len(r) - t - 1)
        assert np.array_equal(pl.features(r)[t], pl.features(r2)[t])
        assert np.array_equal(pl.features(r)[:t + 1], pl.features(r2)[:t + 1], equal_nan=True)


def test_density_scenarios_have_the_window_correlation_by_a_gaussian_copula_and_the_models_predictive_scale():
    from src.portfolio.engine import distributional as dist
    X = _returns(520, 3, 4)
    rng = np.random.default_rng(1)
    common = rng.normal(0, 0.006, len(X))
    X = X + common[:, None]                                                                # a strong common component: correlation well above zero
    S, info = dist.density_forecast_scenarios(X, 21, "vol_scaled_normal", 8000, 0)
    assert S.shape == (8000, 3) and np.isfinite(S).all()
    corr_w = np.corrcoef(X.to_numpy(), rowvar=False)
    corr_s = np.corrcoef(np.log1p(S), rowvar=False)
    assert np.abs(corr_w - corr_s).max() < 0.05                                             # Gaussian copula with the window correlation (margins normal: the rank correlation carries over)
    for c in X.columns:
        j = list(X.columns).index(c)
        assert abs(np.log1p(S[:, j]).std() - info[c]["predictive_sd"]) / info[c]["predictive_sd"] < 0.05
        assert info[c]["training_rows"] == len(X) - 21 - 62


def test_the_density_route_is_point_in_time_in_the_walk_forward_bit_identical_when_the_future_is_rewritten():
    from src.portfolio.engine import evaluate as ev
    X = _returns(560, 3, 6)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0)
    specs = {"equal_weight": ("equal_weight", {}), "density": ("distributional", {"scenarios": "density_forecast", "density_model": "vol_scaled_normal", "n_scenarios": 800, "utility": "crra", "param": 5.0})}
    kw = dict(window=400, step=42, n_boot=5, mu_method="zero", cost_bps=5.0)
    base = ev.walk_forward(X, specs, cons, **kw)
    rows = base["decision_rows"]
    assert len(rows) >= 3
    cut = rows[1]
    X2 = X.copy()
    X2.iloc[cut:] = np.random.default_rng(9).normal(0.01, 0.05, X2.iloc[cut:].shape)
    new = ev.walk_forward(X2, specs, cons, **kw)
    assert base["books"]["density"].iloc[:2].equals(new["books"]["density"].iloc[:2])
    assert base["table"]["density"]["failed_decisions"] == 0 and base["table"]["density"]["total_cost_bps"] > 0


# ----------------------------------------------------------------------------------------------------------------------------------- multiple-testing accounting of the density study
DATA = json.loads((ROOT / "reports" / "portfolio_studies.json").read_text())
DOC = (ROOT / "docs" / "portfolio_engine.md").read_text()


def _holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def test_pooled_family_adjustment_is_recomputed_independently_and_is_bounded_below_by_the_floor_of_the_bootstrap_p():
    s = DATA["studies"]
    old = s["walk_forward_historical"]["results"]["zero"]["comparisons"]
    new = s["density_walk_forward"]["comparisons"]
    keys = list(old) + [k for k in new if k not in old]
    assert len(keys) == 10
    raw = [old[k]["p_bootstrap"] if k in old else new[k]["p_bootstrap"] for k in keys]
    pooled = dict(zip(keys, _holm(raw)))
    assert abs(pooled["distributional_density_vol_scaled_normal"] - 0.0249) < 5e-4
    assert "0.0249" in DOC.replace("0.02494", "0.0249") or "0.0249" in DOC
    # the raw p of the density book sits at the floor 1/(n_boot+1) of the add-one bootstrap: the true p is smaller, so 10 x floor is a floor of the adjusted value, not an overstatement of significance
    assert abs(new["distributional_density_vol_scaled_normal"]["p_bootstrap"] - 1.0 / 401.0) < 1e-12
    # the same data and the same allocator (min_variance) give raw p 0.047 in one study and 0.022 in the other: the bootstrap's Monte-Carlo error at 400 replicates is of this size
    assert abs(old["min_variance"]["p_bootstrap"] - new["min_variance"]["p_bootstrap"]) > 0.02
    # counting the two further allocators of the Bayes-Stein-mean run on the same sample, and a generous allowance for the choices the document lists, the adjusted p crosses 0.05 at a family of about 20
    p_floor = 1.0 / 401.0
    assert 10 * p_floor < 0.05 < 21 * p_floor


def test_the_document_discloses_what_the_pooled_column_does_not_count_and_claims_no_alpha_and_says_development_data():
    text = " ".join(DOC.split())
    assert "counts only the allocators and not the other choices made on the way" in text
    assert "is **not evidence of alpha**" in text or "not evidence of alpha" in text
    assert "development data" in text and "only a prospective or holdout evaluation could be" in text
    assert "protected" in text
    assert "outperform" not in text.split("Density-fed distributional optimiser")[1].split("Multi-period")[0].replace("outperformance", "")
    # the pooled column is called "less optimistic", not "the honest one" (the verifier found "honest" stronger than the evidence: it counts allocators only)
    assert "less optimistic than the own-family column but still understates the search" in text
    assert "is the honest one" not in text
    # "honest" overstates: the pooled column ignores the other choices (utility, risk aversion, centring, scenario count, cost scaling, density model, window, copula) -> recorded in the report as a limitation
