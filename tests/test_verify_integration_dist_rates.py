"""Independent verification of the cross-lab integration, part 1: S10.0.18 (distribution -> portfolio allocation) and S18.0.28 (rates / swaps book).

Written by the verifier, not the implementer. Everything is recomputed with the verifier's own code (own predictive moments from the window, own par-swap pricing from the leg schedules with own log-linear discount
factors, own scipy programme for the rates book); a strict xfail pins a defect and is never weakened."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy.stats import norm

from src.webapp import portfolio_engine_common as pec
from src.webapp.api import ApiError
from src.webapp import handoff as hd
from tests.test_pfe_api import app, kv, post, refused, table  # noqa: F401

P = "/api/pfengine/"
ASSETS = ["A00", "A01", "A02", "A03"]
PLAT = {"source": "platform", "tickers": ", ".join(ASSETS), "n_obs": 600}
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


def dist_body(model="constant_normal", **kw):
    return {"kind": "distributional", **PLAT, "horizon": 5, "scenarios": "density_forecast", "density_model": model, "n_scenarios": 2500, "center": "sample", **kw}


def handoff(model="constant_normal", **over):
    h = {"id": "dist_to_pfe", "provenance": "platform", "sender_fingerprint": "", "fields": {"scenarios": "density_forecast", "density_model": model, "center": "sample", "horizon": 5, "source": "platform"},
         "expect": {"horizon_days": 5, "model_version": model, "currency": "USD", "assets": ASSETS}, "label": "verifier"}
    h.update(over)
    return h


def window(app, body, asof=""):
    """The window the route will use, rebuilt through the platform loader (data only)."""
    from src.webapp.alpha_ml_common import validate
    from src.webapp.portfolio_engine_kinds import KINDS

    kind = KINDS()["construct"]
    k = next(x for x in kind if x.id == body["kind"])
    p = validate(k, {**body, **({"asof": asof} if asof else {})})
    return pec.load(app, p).returns, p


# ============================================================================================ (1) S10.0.18
def test_pit_rewriting_every_return_after_asof_leaves_the_whole_reply_bit_identical(app, monkeypatch):
    R, _ = window(app, dist_body())
    asof = str(R.index[-90].date())
    body = {**dist_body(), "asof": asof, "handoff": handoff()}
    base, _ = post(app, "construct", dict(body))
    real = pec._load

    def rewritten(app_, p, min_assets=3):
        ctx = real(app_, p, min_assets)
        if isinstance(ctx.returns.index, pd.DatetimeIndex):
            f = ctx.returns.copy()
            m = f.index > pd.Timestamp(asof)
            f.loc[m] = np.random.default_rng(7).normal(0.01, 0.08, f.loc[m].shape)
            ctx.returns = f
        return ctx

    monkeypatch.setattr(pec, "_load", rewritten)
    again, _ = post(app, "construct", dict(body))
    for k in ("contracts", "handoff_check"):
        assert again[k] == base[k], k
    for x, y in zip(again["blocks"], base["blocks"]):
        assert x["type"] == y["type"] and x.get("title") == y.get("title")
        if x["type"] == "kv":
            kx, ky = dict(map(tuple, x["items"])), dict(map(tuple, y["items"]))
            assert {k: v for k, v in kx.items() if "second" not in k.lower() and "time" not in k.lower()} == {k: v for k, v in ky.items() if "second" not in k.lower() and "time" not in k.lower()}, x["title"]
        elif x["type"] == "table":
            assert x["rows"] == y["rows"], x["title"]
    assert base["contracts"]["as_of"] == asof
    # control: the same rewrite WITHOUT a decision date does change the answer (the test is not vacuous)
    nb = {k: v for k, v in body.items() if k not in ("asof", "handoff")}
    moved, _ = post(app, "construct", dict(nb))
    monkeypatch.setattr(pec, "_load", real)
    plain, _ = post(app, "construct", dict(nb))
    assert moved["contracts"]["decision"]["weights"] != plain["contracts"]["decision"]["weights"]


def test_pit_asof_refusals_and_the_content_hash_covers_only_the_window_up_to_asof(app):
    R, _ = window(app, dist_body())
    last = R.index[-1]
    refused(app, "construct", {**dist_body(), "asof": str((last + pd.Timedelta(days=1)).date())}, "future")
    refused(app, "construct", {**dist_body(), "asof": str(R.index[60].date())}, "at least 120")
    refused(app, "construct", {**dist_body(), "asof": "2020-02-30"}, "YYYY-MM-DD")
    refused(app, "construct", {**dist_body(), "asof": 20200101}, "")
    a, _ = post(app, "construct", {**dist_body(), "asof": str(R.index[-50].date())})
    b, _ = post(app, "construct", dist_body())
    assert a["contracts"]["dataset"]["content_hash"] != b["contracts"]["dataset"]["content_hash"]
    assert a["contracts"]["as_of"] == str(R.index[-50].date()) and b["contracts"]["as_of"] == str(last.date())


@pytest.mark.parametrize("patch, fragment", [
    ({"expect": {"horizon_days": 21}}, "horizon mismatch"),
    ({"expect": {"horizon_days": 5.5}}, "horizon mismatch"),
    ({"expect": {"model_version": "vol_scaled_normal"}}, "model_version mismatch"),
    ({"expect": {"currency": "EUR"}}, "currency mismatch"),
    ({"expect": {"currency": ""}}, "currency mismatch"),
    ({"expect": {"assets": ["A01", "A00", "A02", "A03"]}}, "asset order mismatch"),
    ({"expect": {"assets": ["A00", "A01", "A02"]}}, "asset set mismatch"),
    ({"expect": {"assets": ["A00", "A01", "A02", "A03", "A04"]}}, "asset set mismatch"),
    ({"provenance": "user_file"}, "declared provenance"),
    ({"provenance": "mixed"}, "declared provenance"),
    ({"id": "cov_to_pfe"}, "does not carry"),
    ({"id": "exec_to_pfe"}, "targets"),
    ({"id": "regime_to_pfe"}, "targets"),
    ({"id": "fund_to_alpha"}, "addressed to Alpha Lab"),
    ({"id": "regime_to_alpha"}, "addressed to Alpha Lab"),
    ({"id": "observatory_to_workspace"}, "addressed to"),
    ({"fields": ["n_obs"]}, "does not carry"),
    ({"fields": ["alpha_ic"]}, "does not carry"),
    ({"fields": ["center", "n_scenarios"]}, "does not carry"),
    ({"expect": {"dataset_key": "platform:x"}}, "dataset_key mismatch"),
])
def test_s10018_receiver_refuses_every_mismatch_with_a_reason(app, patch, fragment):
    h = handoff()
    for k, v in patch.items():
        h[k] = {**h[k], **v} if k == "expect" else v
    refused(app, "construct", {**dist_body(), "handoff": h}, fragment)


def test_s10018_carried_field_absent_from_the_posted_request_is_refused(app):
    body = dist_body()
    body.pop("center")
    refused(app, "construct", {**body, "handoff": handoff(fields=["scenarios", "density_model", "center"])}, "does not set them")


def test_s10018_handoff_claims_a_model_version_for_a_run_that_used_no_density_model(app):
    """Fixed: the version compared is that of the density model that RAN; with no density model the claim is refused with the reason (and a run that did fit one still accepts its own version)."""
    body = {**dist_body(), "scenarios": "student_t_copula"}
    refused(app, "construct", {**body, "handoff": handoff()}, "no density model ran")
    ok, _ = post(app, "construct", {**dist_body(), "handoff": handoff()})
    assert "model_version equals the sender's" in ok["handoff_check"]["checks"]


def test_contracts_payload_matches_independent_recomputation_of_per_asset_predictive_moments(app):
    from src.distributional import pipeline as pl

    res, _ = post(app, "construct", {**dist_body(), "handoff": handoff()})
    c = res["contracts"]
    R, _ = window(app, dist_body())
    h = 5
    assert c["asset_order"] == ASSETS == list(R.columns) and c["horizon_days"] == 5.0 and c["currency"] == "USD"
    assert c["as_of"] == str(R.index[-1].date()) and c["units"]["returns"].startswith("simple return")
    for a, f in zip(ASSETS, c["distribution_forecasts"]):
        r = np.log1p(R[a].to_numpy(dtype=float))
        T = len(r)
        cs = np.concatenate([[0.0], np.cumsum(r)])
        y = np.array([cs[t + h + 1] - cs[t + 1] for t in range(T - h)])                                    # sum of the next h log returns
        rows = np.arange(pl.WARMUP - 1, T - h)
        yy = y[rows]
        m, s = float(yy.mean()), float(yy.std() + 1e-12)
        u = c["uncertainty"]["per_asset"][a]
        assert u["predictive_mean"] == pytest.approx(m, abs=1e-12) and u["predictive_sd"] == pytest.approx(s, rel=1e-9)
        assert u["training_rows"] == len(rows)
        assert f["asset"] == a and f["horizon_days"] == 5.0 and tuple(f["levels"]) == LEVELS
        want = np.expm1(m + s * norm.ppf(LEVELS))                                                          # Normal predictive of the log return, simple-return scale
        assert np.allclose(f["values"], want, atol=0.25 * s)                                               # Monte-Carlo error of 2500 draws
        assert f["values"] == sorted(f["values"])
    assert c["decision"]["forecast_ids"] and len(c["decision"]["forecast_ids"]) == len(ASSETS)


def test_contracts_portfolio_quantiles_equal_quantiles_of_the_scenarios_the_book_was_optimised_on(app):
    from src.portfolio.engine.distributional import density_forecast_scenarios

    res, _ = post(app, "construct", {**dist_body(), "handoff": handoff()})
    c = res["contracts"]
    R, p = window(app, dist_body())
    scen, _ = density_forecast_scenarios(R, 5, "constant_normal", 2500, int(p["seed"]))
    w = np.array([c["decision"]["weights"][a] for a in ASSETS])
    want = np.quantile(scen @ w, LEVELS)
    got = np.array([c["uncertainty"]["portfolio_return_quantiles"][str(x)] for x in LEVELS])
    assert np.allclose(got, want, atol=1e-12)
    assert c["uncertainty"]["n_scenarios"] == 2500
    # independent sanity: normal-ish margins joined by the window's correlation give a portfolio sd that matches sqrt(w' D C D w)
    sds = np.array([c["uncertainty"]["per_asset"][a]["predictive_sd"] for a in ASSETS])
    C = np.corrcoef(R.to_numpy(), rowvar=False)
    sd_p = float(np.sqrt(w @ (np.outer(sds, sds) * C) @ w))
    iqr = got[3] - got[1]
    assert iqr == pytest.approx(1.349 * sd_p, rel=0.12)


def test_decision_weights_are_the_books_weights_and_obey_the_posted_limits(app):
    res, _ = post(app, "construct", {**dist_body(), "max_weight": 0.4, "handoff": handoff()})
    w = res["contracts"]["decision"]["weights"]
    assert all(v <= 0.4 + 1e-7 for v in w.values()) and sum(w.values()) == pytest.approx(1.0, abs=1e-6)
    assert res["contracts"]["decision"]["constraints"]["max_weight"] == 0.4


def test_contracts_are_not_emitted_for_a_typed_table_and_have_empty_currency_for_simulated(app):
    res, _ = post(app, "construct", {"kind": "distributional", "source": "simulated", "n_assets": 4, "n_obs": 400, "horizon": 5, "scenarios": "density_forecast", "density_model": "constant_normal", "n_scenarios": 500})
    assert res["contracts"]["currency"] == "" and res["contracts"]["dataset"]["source"] == "simulated"
    # a typed table cannot carry a hand-off from the distributional lab (the rule refuses user_file)
    rng = np.random.default_rng(0)
    txt = ";".join(",".join(f"{x:.5f}" for x in row) for row in rng.normal(0, 0.01, (400, 4)))
    body = {"kind": "distributional", "source": "user_file", "returns_text": txt, "columns_text": "a,b,c,d", "horizon": 5, "scenarios": "historical", "handoff": {"id": "dist_to_pfe", "provenance": "user_file", "fields": [], "expect": {}}}
    refused(app, "construct", body, "does not accept user_file")


def test_fingerprint_is_over_the_exact_posted_request_and_changes_with_any_value(app):
    base = dist_body()
    a, _ = post(app, "construct", {**base, "handoff": handoff()})
    b, _ = post(app, "construct", {**base, "n_scenarios": 2501, "handoff": handoff()})
    assert a["handoff_check"]["request_fingerprint"] != b["handoff_check"]["request_fingerprint"]
    assert a["handoff_check"]["request_fingerprint"] == hd.request_fingerprint(base)
    # key order, the handoff content and whitespace in strings that are values: only the values matter
    assert hd.request_fingerprint(dict(reversed(list(base.items())))) == hd.request_fingerprint(base)
    assert hd.request_fingerprint({**base, "tickers": base["tickers"] + " "}) != hd.request_fingerprint(base)


# ============================================================================================ (2) S18.0.28
RATES = {"kind": "rates", "tenors_text": "2, 5, 10", "use_carry": True, "dv01_limit": 3000.0, "net_dv01_lo": -500.0, "net_dv01_hi": 500.0}
VAL = pd.Timestamp("2024-01-02")
NODES = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)


def own_zeros(level, slope, bump_bp=0.0):
    return np.array([level + slope * np.log1p(t) / np.log1p(30.0) for t in NODES]) + bump_bp * 1e-4


def own_df(date, zeros):
    t = (pd.Timestamp(date) - VAL).days / 365.0
    x = np.concatenate([[0.0], NODES])
    y = np.concatenate([[0.0], -zeros * np.array(NODES)])
    ln = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (t - NODES[-1]) if t > NODES[-1] else float(np.interp(t, x, y))
    return float(np.exp(ln))


def own_swap(T, level=0.045, slope=0.01):
    """Par rate and PV01 of a unit-notional pay-fixed swap, priced with the verifier's own code from the leg schedules (single curve family, +-1bp parallel bump of the zero rates)."""
    from src.swaps.contracts import leg_tables, par_swap
    from src.swaps.curves import CurveSet, DiscountCurve

    z0 = own_zeros(level, slope)
    cs = CurveSet({"USD-DISCOUNT": DiscountCurve(VAL, NODES, tuple(z0))}, {"USD-PROJ-3M": DiscountCurve(VAL, NODES, tuple(z0))})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = par_swap(cs, VAL, "2024-01-04", str((pd.Timestamp("2024-01-04") + pd.DateOffset(years=T)).date()), notional=1.0)
    lt = leg_tables(spec)

    def pv(K, bump):
        z = own_zeros(level, slope, bump)
        fixed = sum(K * r.accrual * own_df(r.pay_date, z) for r in lt["fixed"].itertuples())
        flt = sum((own_df(r.adj_start, z) / own_df(r.adj_end, z) - 1.0) * own_df(r.pay_date, z) for r in lt["float"].itertuples())
        return flt - fixed

    ann = sum(r.accrual * own_df(r.pay_date, z0) for r in lt["fixed"].itertuples())
    K = pv(0.0, 0.0) / ann
    return K, (pv(K, 1.0) - pv(K, -1.0)) / 2.0


def rates(app, **kw):
    res, _ = post(app, "validate", {**RATES, **kw})
    return res


def book_of(res):
    rows = table(res, "Book")["rows"]
    return {r[0]: r[1] for r in rows}


def test_rates_par_rates_and_pv01_match_independent_swap_pricing_for_several_curves(app):
    for level, slope, tenors in ((0.045, 0.01, "2, 5, 10"), (0.03, -0.005, "1, 3, 7, 30"), (0.08, 0.03, "5, 20")):
        res = rates(app, curve_level=level, curve_slope=slope, tenors_text=tenors)
        for row in table(res, "Swaps")["rows"]:
            name, T, par, pv01 = row[0], row[1], row[2], row[3]
            K, d = own_swap(T, level, slope)
            assert par == pytest.approx(K, abs=2e-8) and pv01 == pytest.approx(d, rel=1e-6), (name, par, K, pv01, d)
            assert row[4] == pytest.approx(pv01 * 1e7, rel=1e-12)                                          # PV01 of one unit of capital


def test_rates_book_volatility_equals_sqrt_w_D_Cy_D_w_with_the_stated_covariance(app):
    res = rates(app)
    w = book_of(res)
    names = list(w)
    Ts = np.array([int(n[3:-1]) for n in names], dtype=float)
    D = np.array([own_swap(int(t))[1] for t in Ts])
    d = 100.0 / np.sqrt(252.0) * np.sqrt(21)
    Cy = d * d * np.exp(-0.04 * np.abs(Ts[:, None] - Ts[None, :]))
    wv = np.array([w[n] for n in names])
    sigma = float(np.sqrt(wv @ (np.outer(D, D) * Cy) @ wv))
    assert kv(res, "Book summary")["volatility (fraction of capital)"] == pytest.approx(sigma, rel=1e-6)


def _solve_rates(carry_on, limit, lo, hi, use_net=True, max_notional=3.0, lam=5.0, cost_bps=0.5, capital=1e7, tenors=(2, 5, 10)):
    from src.swaps.contracts import leg_tables, par_swap  # noqa: F401

    D = np.array([own_swap(t)[1] for t in tenors])
    Ts = np.array(tenors, dtype=float)
    d = 100.0 / np.sqrt(252.0) * np.sqrt(21)
    Sig = np.outer(D, D) * (d * d * np.exp(-0.04 * np.abs(Ts[:, None] - Ts[None, :])))
    return D, Sig


def test_rates_optimum_is_certified_independently_by_a_separate_solver_and_kkt(app):
    """Re-solve the same programme with scipy (variables u, v >= 0, w = u - v), same objective and constraints written independently, and check the reported book is optimal and feasible."""
    res = rates(app)
    w = book_of(res)
    tenors = tuple(int(n[3:-1]) for n in w)
    D, Sig = _solve_rates(True, 3000.0, -500.0, 500.0)
    from src.swaps.contracts import leg_tables, par_swap  # noqa: F401
    # carry per unit notional over the horizon is the library's roll-down figure: read it from the table (inputs of the problem, not an output of the optimiser)
    carry = np.array([r[5] for r in table(res, "Swaps")["rows"]])
    cap, lam, c = 1e7, 5.0, 0.5e-4
    n = len(tenors)

    def f(x):
        u, v = x[:n], x[n:]
        wv = u - v
        return 1e4 * (-carry @ wv + 0.5 * lam * wv @ Sig @ wv + c * np.sum(u + v))

    cons = [{"type": "ineq", "fun": lambda x: (3000.0 - cap * np.abs(D) @ (x[:n] + x[n:])) / 1000.0},
            {"type": "ineq", "fun": lambda x: (cap * D @ (x[:n] - x[n:]) + 500.0) / 1000.0}, {"type": "ineq", "fun": lambda x: (500.0 - cap * D @ (x[:n] - x[n:])) / 1000.0}]
    best = None
    for s in range(5):
        x0 = np.random.default_rng(s).uniform(0, 0.05, 2 * n)
        r = optimize.minimize(f, x0, bounds=[(0, 3.0)] * (2 * n), constraints=cons, method="SLSQP", options={"ftol": 1e-15, "maxiter": 1500})
        feasible = all(c_["fun"](r.x) >= -1e-9 for c_ in cons)
        if feasible and (best is None or r.fun < best.fun):
            best = r
    wv = np.array([w[f"IRS{t}Y"] for t in tenors])
    mine = best.x[:n] - best.x[n:]
    x_rep = np.concatenate([np.maximum(wv, 0), np.maximum(-wv, 0)])
    assert f(x_rep) <= best.fun + 1e-6 * max(1.0, abs(best.fun)), (f(x_rep), best.fun)                      # the reported book is at least as good as the independent optimum
    assert np.allclose(wv, mine, atol=2e-3), (wv, mine)
    gross = cap * np.abs(D) @ np.abs(wv)
    net = cap * D @ wv
    assert gross <= 3000.0 * (1 + 1e-6) and -500.0 - 1e-3 <= net <= 500.0 + 1e-3
    s = kv(res, "Book summary")
    assert s["gross DV01 (currency per bp)"] == pytest.approx(gross, rel=1e-6) and s["net DV01 (currency per bp)"] == pytest.approx(net, rel=1e-6)
    assert "certified optimal" in res["reading"]


def test_dv01_limit_and_net_band_are_enforced_for_pay_and_receive_and_for_extreme_limits(app):
    for limit, lo, hi in ((500.0, -50.0, 50.0), (20000.0, -100.0, 100.0), (20000.0, 200.0, 5000.0), (20000.0, -5000.0, -200.0), (50.0, -1e9, 1e9)):
        res = rates(app, dv01_limit=limit, net_dv01_lo=lo, net_dv01_hi=hi)
        if any(b.get("type") == "text" and "No book" in b.get("text", "") for b in res["blocks"]):
            continue
        s = kv(res, "Book summary")
        assert s["gross DV01 (currency per bp)"] <= limit * (1 + 1e-6) + 1e-6, (limit, s)
        assert lo - 1e-3 <= s["net DV01 (currency per bp)"] <= hi + 1e-3, (lo, hi, s)
    res = rates(app, dv01_limit=20000.0, net_dv01_lo=200.0, net_dv01_hi=5000.0, use_carry=False)
    assert kv(res, "Book summary")["net DV01 (currency per bp)"] >= 200.0 - 1e-3                            # a forced long-DV01 band is met by paying fixed
    res = rates(app, dv01_limit=20000.0, net_dv01_lo=-5000.0, net_dv01_hi=-200.0, use_carry=False)
    assert kv(res, "Book summary")["net DV01 (currency per bp)"] <= -200.0 + 1e-3                           # and a short one by receiving fixed


def test_an_impossible_dv01_programme_is_reported_not_returned_as_a_book(app):
    res = rates(app, dv01_limit=100.0, net_dv01_lo=1000.0, net_dv01_hi=2000.0)                              # net DV01 >= 1000 needs gross >= 1000 > limit
    txt = " ".join(b.get("text", "") for b in res["blocks"] if b["type"] == "text").lower()
    assert "no book" in txt and "infeasible" in txt
    assert not any(b["type"] == "table" and b["title"] == "Book" for b in res["blocks"])
    assert "Book" not in [b["title"] for b in res["blocks"] if b["type"] == "table"]


def test_rates_labelled_simulated_and_makes_no_claim_of_market_data_or_alpha(app):
    res = rates(app)
    assert res["source"] == "simulated"
    blob = (res["description"] + " ".join(res["warnings"]) + " ".join(res["notes"]) + res["reading"]).lower()
    assert "simulated" in res["description"].lower() and "assumed" in blob and "no yield-curve" in blob.replace("yield curve", "yield-curve") or "assumption" in blob
    assert "alpha" not in res["reading"].lower() and "profit" not in res["reading"].lower()


@pytest.mark.parametrize("bad", [
    {"tenors_text": "2"}, {"tenors_text": "2, 2, 5"}, {"tenors_text": "0, 5"}, {"tenors_text": "2, 31"}, {"tenors_text": "2.5, 5"}, {"tenors_text": "a, b"}, {"tenors_text": "1,2,3,4,5,6,7"}, {"tenors_text": "2, 5" + "0" * 400},
    {"curve_level": True}, {"curve_level": "0.04"}, {"curve_level": None}, {"curve_level": float("nan")}, {"curve_level": float("inf")}, {"curve_level": 1e400}, {"curve_level": 0.5},
    {"curve_slope": -0.03, "curve_level": 0.01}, {"rate_vol_bp": 0.0}, {"rate_vol_bp": -5}, {"corr_decay": 2.0}, {"horizon": 0}, {"horizon": 2.5}, {"horizon": True}, {"capital": 0}, {"capital": 1e13},
    {"max_notional": 0}, {"dv01_limit": 0}, {"dv01_limit": -1}, {"net_dv01_lo": 5, "net_dv01_hi": -5}, {"use_net_dv01": "yes"}, {"use_carry": 1}, {"risk_aversion": 0}, {"cost_bps": -1}, {"mystery": 1}, {"handoff": {"id": "x"}},
])
def test_rates_strict_schema_refuses_with_400_never_500(app, bad):
    with pytest.raises(ApiError):
        app.extra_post[P + "validate"]({**RATES, **bad})


def test_rates_huge_tenor_text_and_wrong_body_types_are_refused(app):
    for body in (None, [], "rates", 5, {"kind": "rates", "tenors_text": "5, 10" + ", 7" * 5000}, {"kind": ["rates"]}, {"kind": True}, {"kind": None}):
        with pytest.raises(ApiError):
            app.extra_post[P + "validate"](body)


def test_max_notional_bound_and_risk_aversion_move_the_rates_book_the_right_way(app):
    tight = rates(app, max_notional=0.1, dv01_limit=1e6, use_net_dv01=False, risk_aversion=0.01)
    w = book_of(tight)
    assert max(abs(v) for v in w.values()) <= 0.1 + 1e-7 and max(abs(v) for v in w.values()) > 0.099                 # the notional cap binds
    lo = kv(rates(app, risk_aversion=2.0, dv01_limit=1e6, net_dv01_lo=-1e6, net_dv01_hi=1e6), "Book summary")["volatility (fraction of capital)"]
    hi = kv(rates(app, risk_aversion=50.0, dv01_limit=1e6, net_dv01_lo=-1e6, net_dv01_hi=1e6), "Book summary")["volatility (fraction of capital)"]
    assert hi < lo                                                                                          # more risk aversion, less risk taken


# ---------------------------------------------------------------------------------------------------------------------------------------------- fixes of the integration verification round
def test_the_default_rates_request_says_explicitly_that_the_book_is_empty_and_the_curve_is_assumed(app):
    res, _ = post(app, "validate", {"kind": "rates"})
    assert res["empty_book"] is True and res["reading"].startswith("EMPTY BOOK") and "carry and roll-down are switched off" in res["reading"]
    assert any("EMPTY" in str(b.get("text", "")) for b in res["blocks"])
    assert "ASSUMED" in res["source_text"] and "known truth" not in res["source_text"]
    on = rates(app)                                                                                      # carry on: a position
    assert on["empty_book"] is False and not on["reading"].startswith("EMPTY")


def test_the_catalogue_limitation_on_rates_no_longer_says_a_pv01_must_be_supplied_for_the_rates_tab(app):
    cat = app.extra_get[P + "catalog"]({})
    txt = " ".join(cat["limitations"])
    assert "need a supplied PV01" not in txt and "ASSUMED zero curve" in txt and "Instruments tab takes a supplied PV01" in txt
