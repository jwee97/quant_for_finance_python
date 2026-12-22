"""Cross-lab hand-offs (MASTER_SPEC S10.0.18, S18.0.28, S13/S15 hand-off, S12 -> S18, regime path) with the receiving API enforcing the hand-off table and each research output consumed by its downstream
workflow end to end: a distributional forecast drives a portfolio allocation (horizon, asset order, currency, model version and uncertainty preserved), a rates and swaps book honours PV01 limits, an external
signal panel is scored point in time on the sealed platform book and never reaches a ledger, a filtered regime path conditions an allocation, systemic caps bind as hard bounds."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.portfolio.engine import methods as M
from src.portfolio.engine import regime as rg
from src.research import contracts as C
from src.webapp import handoff as hd
from src.webapp import integration_inputs as ii
from src.webapp.api import ApiError
from src.webapp.portfolio_engine_common import load
from src.webapp.portfolio_engine_integration import apply_asof, rates_book, systemic_caps_from_measure
from tests.fundlab_panel_util import sealed_book, signed_panel
from tests.test_pfe_api import app, kv, post, refused, table  # noqa: F401

P = "/api/pfengine/"
A = "/api/alphaexp/"
PLAT = {"source": "platform", "tickers": "A00, A01, A02, A03", "n_obs": 600}
ASSETS = ["A00", "A01", "A02", "A03"]


def apost(app, tab, body):
    res = app.extra_post[A + tab](body)
    if "job" in res and "blocks" not in res:
        from tests.test_webapp_assets_ml import wait
        job = wait(app, res, 600.0)
        assert job["status"] == "done", job.get("error")
        return job["result"]
    return res


def arefused(app, tab, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[A + tab](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


# ------------------------------------------------------------------------------------------------------------------------------------ S10.0.18 distribution -> allocation
def _best_density_model(app):
    from tests.test_webapp_assets_ml import _safe, wait
    r = app.extra_post["/api/distribution/walkforward"]({"source": "platform", "rows": 1400, "horizon": 5, "models": ["constant_normal", "vol_scaled_normal"], "min_train": 600, "refit_every": 100})
    if "job" in r and "models" not in r:
        job = wait(app, r, 600.0)
        assert job["status"] == "done", job
        r = job["result"]
    r = _safe(r)
    usable = {m: v["crps"] for m, v in r["models"].items() if isinstance(v.get("crps"), float)}
    assert usable, r["models"]
    return min(usable, key=usable.get), r


def _dist_body(model, **kw):
    return {"kind": "distributional", **PLAT, "horizon": 5, "scenarios": "density_forecast", "density_model": model, "n_scenarios": 800, "center": "sample", **kw}


def _handoff(model, request, **expect):
    return {"id": "dist_to_pfe", "provenance": "platform", "sender_fingerprint": hd.request_fingerprint(request),
            "fields": {"scenarios": "density_forecast", "density_model": model, "center": "sample", "horizon": 5, "source": "platform"},
            "expect": {"horizon_days": 5, "model_version": model, "currency": "USD", "assets": ASSETS, **expect}, "label": "walk-forward density"}


@pytest.fixture(scope="module")
def dist_run(app):
    model, wf = _best_density_model(app)
    body = _dist_body(model)
    body["handoff"] = _handoff(model, {"walkforward": "platform", "model": model})
    res, _ = post(app, "construct", body)
    return model, wf, body, res


def test_a_distributional_forecast_drives_the_portfolio_engine_and_the_contracts_preserve_what_matters(app, dist_run):
    model, wf, body, res = dist_run
    assert res["source"] == "platform" and res["view"] == "distributional"
    c = res["contracts"]
    assert c["asset_order"] == ASSETS and c["horizon_days"] == 5.0 and c["currency"] == "USD" and c["model_version"].startswith(model + "-")
    assert c["units"]["returns"].startswith("simple return") and c["dataset"]["source"] == "platform" and len(c["dataset"]["content_hash"]) == 16
    # the research contracts re-validate: one distribution per asset, in the book's order, quantiles increasing, horizon in days, provenance with the window's last day
    fcs = [C.DistributionForecast(**{k: (tuple(v) if k in ("levels", "values", "assumptions") else v) for k, v in f.items() if k != "samples"} | {"provenance": C.Provenance(**{**f["provenance"], "lineage": tuple(f["provenance"]["lineage"])}), "samples": ()}) for f in c["distribution_forecasts"]]
    assert [f.asset for f in fcs] == ASSETS and all(f.horizon_days == 5.0 and f.model_version == c["model_version"] for f in fcs)
    assert all(np.all(np.diff(f.values) >= 0) and f.levels == (0.05, 0.25, 0.5, 0.75, 0.95) for f in fcs)
    # the decision is the book: the same weights, in the same assets, solver status optimal, referencing exactly these forecasts
    w_tab = {r[0]: r[1] for r in table(res, "Weights: detail")["rows"]}
    dec = c["decision"]
    assert list(dec["weights"]) == ASSETS and all(abs(dec["weights"][a] - w_tab[a]) < 1e-9 for a in ASSETS) and dec["solver_status"] == "optimal"
    assert dec["forecast_ids"] == [f"{a}@{c['model_version']}" for a in ASSETS] and abs(sum(dec["weights"].values()) - 1.0) < 1e-6
    # uncertainty travels with the decision: a predictive sd per asset and the spread of the portfolio's scenario return, not a point estimate
    q = c["uncertainty"]["portfolio_return_quantiles"]
    assert q["0.05"] < q["0.5"] < q["0.95"] and c["uncertainty"]["n_scenarios"] == 800
    assert set(c["uncertainty"]["per_asset"]) == set(ASSETS) and all(v["predictive_sd"] > 0 for v in c["uncertainty"]["per_asset"].values())
    # the as-of date is the window's last day: nothing after it was observed
    from src.webapp.alpha_ml_common import platform_prices
    px, _ = platform_prices(app, 3, 300)
    assert pd.Timestamp(c["as_of"]) <= px.index[-1] and c["dataset"]["observed_through"] == c["as_of"]


def test_the_receiving_api_records_the_hand_off_with_the_fingerprint_of_the_exact_posted_request(app, dist_run):
    model, wf, body, res = dist_run
    rec = res["handoff_check"]
    posted = {k: v for k, v in body.items() if k != "handoff"}
    assert rec["accepted"] and rec["id"] == "dist_to_pfe" and rec["provenance"] == "platform" and rec["request_fingerprint"] == hd.request_fingerprint(posted)
    assert rec["sender_fingerprint"] == body["handoff"]["sender_fingerprint"] and rec["fields_modified_after_hand_off"] == []
    assert any("horizon 5 days equals the sender's" in x for x in rec["checks"]) and any("asset order of 4 assets" in x for x in rec["checks"]) and any("currency 'USD'" in x for x in rec["checks"])
    assert rec["contract_provenance"]["source"] == "platform" and rec["contract_provenance"]["content_hash"] == res["contracts"]["dataset"]["content_hash"]
    # any change to the posted request changes the fingerprint; the handoff key itself is not part of it
    assert hd.request_fingerprint({**posted, "n_scenarios": 801}) != rec["request_fingerprint"] and hd.request_fingerprint({**posted, "handoff": {"id": "x"}}) == rec["request_fingerprint"]


def test_a_value_changed_after_the_hand_off_is_listed_not_hidden(app, dist_run):
    model = dist_run[0]
    body = _dist_body(model, n_scenarios=700, horizon=5)
    h = _handoff(model, {"x": 1})
    h["fields"] = {**h["fields"], "density_model": "constant_normal" if model != "constant_normal" else "vol_scaled_normal"}      # the sender claimed another model than the one now posted
    body["handoff"] = h
    res, _ = post(app, "construct", body)
    assert res["handoff_check"]["fields_modified_after_hand_off"] == ["density_model"]


@pytest.mark.parametrize("patch, fragment", [
    ({"horizon": 10}, "horizon mismatch"),
    ({"expect": {"model_version": "linear_qr"}}, "model_version mismatch"),
    ({"expect": {"currency": "EUR"}}, "currency mismatch"),
    ({"expect": {"assets": ["A01", "A00", "A02", "A03"]}}, "asset order mismatch"),
    ({"expect": {"assets": ["A00", "A01", "A02", "A09"]}}, "asset set mismatch"),
    ({"provenance": "simulated"}, "declared provenance 'simulated'"),
    ({"id": "fund_to_alpha"}, "is addressed to Alpha Lab, not to Portfolio Construction Lab"),
    ({"id": "alpha_to_pfe"}, "targets construct/mean_variance"),
    ({"id": "nonsense_rule"}, "unknown hand-off"),
    ({"fields": ["alpha_ic"]}, "does not carry"),
    ({"fields": ["center", "n_scenarios", "n_obs"]}, "does not carry"),
])
def test_the_receiving_api_refuses_a_mismatched_hand_off_with_the_reason(app, dist_run, patch, fragment):
    model = dist_run[0]
    body = _dist_body(model)
    h = _handoff(model, {"x": 1})
    for k, v in patch.items():
        if k == "expect":
            h["expect"] = {**h["expect"], **v}
        elif k == "horizon":
            body["horizon"] = v
            h["expect"] = {**h["expect"]}
        else:
            h[k] = v
    body["handoff"] = h
    refused(app, "construct", body, fragment)


def test_a_hand_off_to_the_wrong_analysis_the_wrong_source_or_with_unknown_keys_is_refused(app, dist_run):
    model = dist_run[0]
    h = _handoff(model, {"x": 1})
    refused(app, "construct", {**_dist_body(model), "kind": "mean_variance", "handoff": h}, "has no setting")          # the strict schema of the analysis comes first: mean_variance has no 'scenarios'
    body = {"kind": "mean_variance", **PLAT, "handoff": {**h, "fields": []}}
    refused(app, "construct", body, "targets construct/distributional")
    refused(app, "construct", {**_dist_body(model), "handoff": {**h, "surprise": 1}}, "handoff has no key")
    refused(app, "construct", {**_dist_body(model), "handoff": "yes"}, "handoff must be an object")
    refused(app, "construct", {**_dist_body(model), "handoff": {**h, "sender_fingerprint": "not hex!"}}, "hexadecimal")
    refused(app, "construct", {**_dist_body(model), "handoff": {**h, "expect": {"horizon_days": True}}}, "horizon_days")
    refused(app, "construct", {**_dist_body(model), "handoff": {**h, "expect": {"unknown": 1}}}, "handoff.expect takes only")
    # typed numbers are not accepted by this rule even when the sender is honest about it
    sim = {**_dist_body(model), "source": "simulated", "n_assets": 4, "n_obs": 400, "handoff": {**h, "provenance": "simulated", "expect": {"horizon_days": 5}}}
    sim.pop("tickers", None)
    res, _ = post(app, "construct", sim)
    assert res["handoff_check"]["provenance"] == "simulated" and res["contracts"]["currency"] == ""


def test_a_receiver_that_is_not_one_refuses_a_hand_off(app):
    with pytest.raises(ApiError) as e:
        hd.enforce({"id": "dist_to_pfe", "provenance": "platform", "fields": [], "expect": {}, "label": "", "sender_fingerprint": ""}, "mllab", "ic", "x", {"source": "platform"}, {})
    assert "not a receiver" in str(e.value)


def test_the_decision_date_is_point_in_time_a_future_date_is_refused_and_rewriting_the_future_changes_nothing(app):
    res, _ = post(app, "construct", {"kind": "distributional", "source": "simulated", "n_assets": 4, "n_obs": 500, "horizon": 5, "scenarios": "density_forecast", "density_model": "vol_scaled_normal", "n_scenarios": 600, "asof": "2016-06-01"})
    assert res["contracts"]["as_of"] == "2016-06-01" and "Decision date 2016-06-01" in res["description"]
    refused(app, "construct", {"kind": "distributional", "source": "simulated", "n_assets": 4, "n_obs": 500, "asof": "2099-01-01"}, "information from the future")
    refused(app, "construct", {"kind": "distributional", "source": "simulated", "n_assets": 4, "n_obs": 500, "asof": "2015-02-01"}, "at least 120")
    refused(app, "construct", {"kind": "distributional", "source": "simulated", "n_assets": 4, "n_obs": 500, "asof": "yesterday"}, "YYYY-MM-DD")
    # rewrite the future: two worlds that agree up to the decision date and differ after it give the same scenarios, book, model version and window hash
    p = {"source": "simulated", "n_assets": 4, "n_obs": 500, "n_factors": 2, "tails": "gaussian", "mean_daily": 0.0003, "mean_dispersion": 0.0003, "seed": 3, "asof": "2016-06-01", "horizon": 5, "cov_method": "sample", "mu_method": "zero",
         "start_book": "cash", "tickers": "", "returns_text": "", "columns_text": ""}
    base = load(app, {**p, "asof": ""})
    future = base.returns.copy()
    d = pd.Timestamp("2016-06-01")
    future.loc[future.index > d] = np.random.default_rng(1).normal(0, 0.05, future.loc[future.index > d].shape)
    out = []
    for frame in (base.returns, future):
        ctx = load(app, {**p, "asof": ""})
        ctx.returns = frame
        ctx = apply_asof(ctx, p)
        scen, _ = __import__("src.portfolio.engine.distributional", fromlist=["x"]).density_forecast_scenarios(ctx.returns, 5, "vol_scaled_normal", 600, 0)
        out.append((scen, ctx.returns.index[-1]))
    assert out[0][1] == out[1][1] == d and np.array_equal(out[0][0], out[1][0])


# ------------------------------------------------------------------------------------------------------------------------------------ S18.0.28 rates and swaps
RATES = {"kind": "rates", "tenors_text": "2, 5, 10", "use_carry": True, "dv01_limit": 3000.0, "net_dv01_lo": -500.0, "net_dv01_hi": 500.0}


def test_rates_pv01_is_a_full_repricing_and_equals_an_independent_central_difference():
    from src.swaps.contracts import par_swap
    from src.swaps.curves import CurveSet, DiscountCurve
    from src.swaps.pricing import price
    p = {**{f.key: f.default for f in __import__("src.webapp.portfolio_engine_integration", fromlist=["x"]).RATES_FIELDS}, "tenors_text": "2, 5, 10"}
    b = rates_book(p)
    val = pd.Timestamp("2024-01-02")
    nodes, zeros = b["curve"]["tenors"], np.array(b["curve"]["zeros"])
    def curves(shift):
        z = tuple(zeros + shift)
        return CurveSet({"USD-DISCOUNT": DiscountCurve(val, nodes, z, name="USD-DISCOUNT")}, {"USD-PROJ-3M": DiscountCurve(val, nodes, z, name="USD-PROJ-3M")})
    for t in b["tenors"]:
        spec = par_swap(curves(0.0), val, "2024-01-04", str((pd.Timestamp("2024-01-04") + pd.DateOffset(years=t)).date()), notional=1.0)
        fd = (price(spec, curves(1e-4), val).pv - price(spec, curves(-1e-4), val).pv) / 2.0
        assert b["pv01"][f"IRS{t}Y"] == pytest.approx(fd, rel=1e-6) and fd > 0                              # a pay-fixed swap gains when rates rise
        assert abs(price(spec, curves(0.0), val).pv) < 1e-6                                                  # par: zero value
    assert b["pv01"].is_monotonic_increasing                                                                 # a longer swap has more rate risk
    D = b["pv01"].to_numpy()
    assert np.allclose(b["cov"].to_numpy(), np.outer(D, D) * b["cov_y_bp2"])                               # return covariance = D C_y D


def test_the_rates_book_respects_the_dv01_limit_and_the_net_band_and_is_certified(app):
    res, _ = post(app, "validate", RATES)
    assert res["source"] == "simulated" and "SIMULATED" in res["description"].upper() and res["rows"] == ["S18.0.28"]
    s = kv(res, "Book summary")
    assert s["gross DV01 (currency per bp)"] <= 3000.0 + 1e-6 and -500.0 - 1e-6 <= s["net DV01 (currency per bp)"] <= 500.0 + 1e-6
    book = table(res, "Book")["rows"]
    pv = {r[0]: r[3] for r in table(res, "Swaps")["rows"]}
    cap = RATES.get("capital", 1e7)
    dv = {r[0]: r[1] * cap * pv[r[0]] for r in book}
    assert sum(abs(v) for v in dv.values()) == pytest.approx(s["gross DV01 (currency per bp)"], rel=1e-9) and sum(dv.values()) == pytest.approx(s["net DV01 (currency per bp)"], rel=1e-9)
    assert "certified optimal" in res["reading"]
    # carry pays a receive-fixed position here (the curve slopes up: pay-fixed carries negatively), so the book is not empty and holds the net band at its edge
    assert abs(s["net DV01 (currency per bp)"]) > 100 and s["expected return (carry)"] > 0
    assert any(b["type"] == "table" and "Binding" in b["title"] for b in res["blocks"])


def test_a_tighter_dv01_limit_shrinks_the_book_and_an_impossible_band_is_refused(app):
    big, _ = post(app, "validate", {**RATES, "dv01_limit": 6000.0, "use_net_dv01": False})
    small, _ = post(app, "validate", {**RATES, "dv01_limit": 1000.0, "use_net_dv01": False})
    gb, gs = kv(big, "Book summary")["gross DV01 (currency per bp)"], kv(small, "Book summary")["gross DV01 (currency per bp)"]
    assert gs == pytest.approx(1000.0, rel=1e-6) and gb > gs                                                 # the limit binds and a looser one allows more risk
    refused(app, "validate", {**RATES, "net_dv01_lo": 10.0, "net_dv01_hi": -10.0}, "lower bound exceeds")
    refused(app, "validate", {"kind": "rates", "tenors_text": "5"}, "2 to 6 distinct tenors")
    refused(app, "validate", {"kind": "rates", "tenors_text": "5, 5, 10"}, "distinct")
    refused(app, "validate", {"kind": "rates", "tenors_text": "0.5, 5"}, "whole years")
    refused(app, "validate", {"kind": "rates", "curve_level": True}, "curve_level must be a number")
    refused(app, "validate", {"kind": "rates", "curve_level": 0.01, "curve_slope": -0.03}, "positive at every tenor")
    refused(app, "validate", {"kind": "rates", "mystery": 1}, "no setting")


def test_the_rates_kind_sits_next_to_assets_in_the_validate_tab_and_the_catalogue_covers_the_row(app):
    cat = app.extra_get[P + "catalog"]({})
    ids = [k["id"] for k in cat["tabs"]["validate"]]
    assert ids.index("rates") == ids.index("assets") + 1
    assert any("S18.0.28" in k["rows"] for k in cat["tabs"]["validate"] if k["id"] == "rates")


# ------------------------------------------------------------------------------------------------------------------------------------ regime path -> allocation
def _truth_world(T=2500, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    s = np.zeros(T, dtype=int)
    for t in range(1, T):
        s[t] = int(rng.random() < A[s[t - 1], 1])
    sd = np.where(s == 0, 0.006, 0.02)
    r = rng.normal(0, 1, T) * sd
    # exact filter with the TRUE parameters: causal probabilities
    p = np.zeros((T, 2))
    prev = np.array([0.6, 0.4])
    for t in range(T):
        pred = prev @ A
        lik = np.exp(-0.5 * (r[t] / np.array([0.006, 0.02])) ** 2) / np.array([0.006, 0.02])
        post = pred * lik
        prev = post / post.sum()
        p[t] = prev
    return r, p, A


def test_the_transition_matrix_is_the_soft_count_formula_and_is_persistent_but_biased_toward_switching_on_a_filtered_path():
    r, p, A = _truth_world()
    idx = pd.bdate_range("2012-01-02", periods=len(r))
    R = pd.DataFrame({"a": r, "b": 0.6 * r + np.random.default_rng(4).normal(0, 0.004, len(r)), "c": np.random.default_rng(5).normal(0, 0.01, len(r))}, index=idx)
    reg = rg.path_regimes(R, pd.DataFrame(p, index=idx), horizon=1)
    # soft counts over FILTERED probabilities overstate switching (a filtered probability lags and smears a change), so the estimate is persistent and ordered like the truth but not equal to it: stated, not hidden
    T_ = reg["transition"]
    assert np.all(np.diag(T_) > 0.75) and np.allclose(T_.sum(axis=1), 1.0) and np.all(T_ >= A.min() - 1e-9) and T_[0, 1] > A[0, 1] and T_[1, 0] > A[1, 0] and abs(reg["q"].sum() - 1) < 1e-12
    num = sum(np.outer(p[t], p[t + 1]) for t in range(len(p) - 1))
    den = sum(p[t] for t in range(len(p) - 1))
    assert np.allclose(T_, num / den[:, None], atol=1e-10)                                                    # exactly the documented estimator
    assert reg["state_vol"][1] > 2.0 * reg["state_vol"][0]                                                     # the stressed state is the high-volatility one
    # one step ahead from the last path row is that row times the estimated matrix
    assert np.allclose(reg["q"], p[-1] @ reg["transition"] / (p[-1] @ reg["transition"]).sum())


def test_the_regime_path_parser_refuses_smoothed_insample_malformed_and_future_dated_paths():
    idx = pd.bdate_range("2020-01-01", periods=300)
    P_ = pd.DataFrame({"a": np.linspace(0.1, 0.9, 300), "b": 1 - np.linspace(0.1, 0.9, 300)}, index=idx)
    text = ii.regime_path_to_text(P_.iloc[100:200])
    path = ii.parse_regime_path(text, "filtered_realtime", 2)
    assert path.shape == (100, 2) and np.allclose(path.to_numpy(), P_.iloc[100:200].to_numpy(), atol=1e-6)
    with pytest.raises(ApiError, match="smoothed probabilities use the whole sample"):
        ii.parse_regime_path(text, "smoothed")
    with pytest.raises(ApiError, match="parameter look-ahead"):
        ii.parse_regime_path(text, "filtered_insample")
    with pytest.raises(ApiError, match="n_states is 3"):
        ii.parse_regime_path(text, "filtered_realtime", 3)
    rows = text.split(";")
    with pytest.raises(ApiError, match="probability vector"):
        ii.parse_regime_path(";".join([rows[0].split(":")[0] + ":0.9|0.9"] + rows[1:]), "filtered_realtime")
    with pytest.raises(ApiError, match="strictly increase"):
        ii.parse_regime_path(";".join(reversed(text.split(";"))), "filtered_realtime")
    with pytest.raises(ApiError, match="needs 60"):
        ii.parse_regime_path(";".join(text.split(";")[:10]), "filtered_realtime")
    with pytest.raises(ApiError, match="after the last day of the data window"):
        ii.align_regime_path(path, idx[:150])
    with pytest.raises(ApiError, match="not days of the data window"):
        ii.align_regime_path(path, pd.DatetimeIndex(idx.shift(1, "D")))
    with pytest.raises(ApiError, match="stale"):
        ii.align_regime_path(path, idx[:250])


def test_a_filtered_regime_path_conditions_the_portfolio_allocation_point_in_time(app):
    ctx = load(app, {"source": "simulated", "n_assets": 4, "n_obs": 900, "n_factors": 2, "tails": "gaussian", "mean_daily": 0.0003, "mean_dispersion": 0.0003, "seed": 2, "horizon": 21, "tickers": "", "returns_text": "", "columns_text": ""})
    R = ctx.returns
    reg = rg.filtered_regimes(R, 2, horizon=1)                                                                  # the engine's own filtered probabilities, used here as the 'handed over' path
    path = pd.DataFrame(reg["probs"], index=R.index).iloc[-300:]
    txt = ii.regime_path_to_text(path)
    body = {"kind": "regime", "source": "simulated", "n_assets": 4, "n_obs": 900, "seed": 2, "regime_path_text": txt, "regime_path_kind": "filtered_realtime", "regime_path_ref": "regime lab hmm", "n_states": 2}
    h = {"id": "regime_to_pfe", "provenance": "simulated", "fields": ["regime_path_text", "regime_path_kind", "regime_path_ref", "n_states", "source"], "expect": {"assets": ["S1", "S2", "S3", "S4"]}, "label": "path"}
    res, _ = post(app, "construct", {**body, "handoff": h})
    assert res["view"] == "regime" and any("EXTERNAL REGIME PATH (300 filtered rows" in n for n in res["notes"]) and res["handoff_check"]["accepted"]
    own, _ = post(app, "construct", {**body, "regime_path_text": "", "regime_path_kind": "filtered_realtime"})
    assert not any("EXTERNAL REGIME PATH" in n for n in own["notes"])                                         # without the path the engine fits its own filter
    w = {r[0]: r[1] for r in table(res, "Weights: detail")["rows"]}
    assert abs(sum(w.values()) - 1.0) < 1e-6 and all(v >= -1e-9 for v in w.values())
    # a smoothed path, a path dated after the decision date and a path with another number of states are refused with the reason, and nothing is computed
    refused(app, "construct", {**body, "regime_path_kind": "smoothed"}, "smoothed probabilities use the whole sample")
    refused(app, "construct", {**body, "regime_path_kind": "filtered_insample"}, "parameter look-ahead")
    refused(app, "construct", {**body, "asof": str(R.index[-100].date())}, "after the last day of the data window")
    refused(app, "construct", {**body, "n_states": 3}, "path decides the number of states")
    # the decision at a date depends on the path up to that date only: cut the window and the path at the same date and rewrite everything after it
    cut = R.index[-120]
    path_cut = path.loc[:cut]
    outs = []
    for future_noise in (None, 0.04):
        frame = R.copy()
        if future_noise:
            frame.loc[frame.index > cut] = np.random.default_rng(9).normal(0, future_noise, frame.loc[frame.index > cut].shape)
        cx = load(app, {"source": "simulated", "n_assets": 4, "n_obs": 900, "n_factors": 2, "tails": "gaussian", "mean_daily": 0.0003, "mean_dispersion": 0.0003, "seed": 2, "horizon": 21, "tickers": "", "returns_text": "", "columns_text": ""})
        cx.returns = frame
        cx = apply_asof(cx, {"asof": str(cut.date())})
        inp = M.estimate_inputs(cx.returns, 21, "sample", "zero")
        cons = __import__("src.webapp.portfolio_engine_common", fromlist=["x"]).make_constraints(cx, inp, {"min_weight": 0.0, "max_weight": 1.0, "gross_max": 1.0, "net_mode": "equal", "net_target": 1.0})
        pa, _ = ii.align_regime_path(path_cut, cx.returns.index)
        outs.append(M.run("regime", inp, cons, mode="mixture", n_states=2, external_path=pa)["weights"])
    assert np.allclose(outs[0].to_numpy(), outs[1].to_numpy(), atol=1e-12)


# ------------------------------------------------------------------------------------------------------------------------------------ systemic -> portfolio constraints
def test_the_systemic_cap_rule_is_the_stated_formula_and_larger_exposure_gets_a_smaller_cap():
    caps = systemic_caps_from_measure(["a", "b", "c"], [0.04, 0.02, 0.0], base_cap=0.3, strength=0.5, floor_cap=0.05)
    assert caps == {"a": pytest.approx(0.15), "b": pytest.approx(0.225), "c": pytest.approx(0.3)}
    assert systemic_caps_from_measure(["a", "b"], [0.1, 0.1], 0.3, 1.0, 0.1) == {"a": 0.1, "b": 0.1}             # floor
    assert systemic_caps_from_measure(["a", "b"], [0.0, 0.0], 0.3, 1.0, 0.1) == {"a": 0.3, "b": 0.3}           # no loading anywhere: no cap below the base
    for bad in ([-0.1, 0.1], [float("nan"), 0.1]):
        with pytest.raises(ApiError):
            systemic_caps_from_measure(["a", "b"], bad, 0.3, 0.5)
    with pytest.raises(ApiError):
        systemic_caps_from_measure(["a", "b"], [0.1, 0.1], 0.3, 0.5, floor_cap=0.4)


SIM6 = {"source": "simulated", "n_assets": 6, "n_obs": 800, "seed": 1}


def test_systemic_caps_computed_from_mes_become_hard_bounds_of_the_allocation_end_to_end(app):
    from src.systemic import measures as ms
    caps = app.extra_post["/api/integration/systemic_caps"]({**SIM6, "measure": "mes", "q": 0.05, "base_cap": 0.5, "strength": 0.9, "floor_cap": 0.03})
    ctx = load(app, {**SIM6, "tickers": "", "returns_text": "", "columns_text": "", "horizon": 21, "n_factors": 3, "tails": "gaussian", "mean_daily": 0.0003, "mean_dispersion": 0.0003})
    R = ctx.returns
    mkt = R.mean(axis=1).to_numpy()
    for a in R.columns:                                                                                      # the measure is the systemic module's MES of each asset against the equal-weighted market
        assert caps["measure"][a] == pytest.approx(ms.mes_empirical(mkt, R[a].to_numpy(), 0.05)["mes"], rel=1e-12)
    cmax = caps["caps"]
    assert sum(cmax.values()) >= 1.0 and max(cmax.values()) <= 0.5 + 1e-12 and min(cmax.values()) >= 0.03 - 1e-12 and len(set(round(v, 6) for v in cmax.values())) > 1
    top = max(caps["measure"], key=caps["measure"].get)
    assert cmax[top] == pytest.approx(max(0.03, 0.5 * (1 - 0.9)))                                           # the asset with the largest MES gets the smallest cap
    assert caps["caps_text"].count(":") == 6 and "association" in " ".join(caps["notes"])
    base = {"kind": "constrained", **SIM6, "max_weight": 0.6, "mu_method": "sample", "risk_aversion": 0.5}
    h = {"id": "systemic_to_pfe", "provenance": "simulated", "fields": ["source", "n_assets", "use_systemic", "systemic_caps_text", "systemic_origin", "systemic_ref"], "expect": {"assets": caps["assets"]}, "label": "MES caps"}
    free, _ = post(app, "constraints", base)
    capped, _ = post(app, "constraints", {**base, "use_systemic": True, "systemic_caps_text": caps["caps_text"], "systemic_origin": "mes", "systemic_ref": "mes test", "handoff": h})
    wf = {r[0]: r[1] for r in table(free, "Weights: detail")["rows"]}
    wc = {r[0]: r[1] for r in table(capped, "Weights: detail")["rows"]}
    for a, c in cmax.items():
        assert abs(wc[a]) <= round(c, 4) + 1e-6, (a, wc[a], c)                                              # the caps (printed to 4 places) are respected by every weight
    assert sum(1 for a in wf if wf[a] > cmax[a] + 1e-6) >= 1                                                  # the cap actually changed the book (the unconstrained book breached at least one)
    tab = table(capped, "Systemic exposure caps")["rows"]
    assert {r[0] for r in tab} == set(cmax) and any(r[5] == "binding" for r in tab) and capped["handoff_check"]["accepted"]
    assert any("SYSTEMIC CAPS (mes, mes test)" in n for n in capped["notes"])


def test_systemic_caps_are_validated_by_the_receiving_backend(app):
    base = {"kind": "constrained", **SIM6, "use_systemic": True}
    refused(app, "constraints", {**base, "systemic_caps_text": "S1:0.1, NOPE:0.2"}, "not in the book")
    refused(app, "constraints", {**base, "systemic_caps_text": "S1:0.1, S1:0.2"}, "twice")
    refused(app, "constraints", {**base, "systemic_caps_text": "S1:1.5"}, "within 0 to 1")
    refused(app, "constraints", {**base, "systemic_caps_text": ""}, "is empty")
    refused(app, "constraints", {**base, "systemic_caps_text": "S1:abc"}, "not a number")
    # caps that leave no room for the net exposure are diagnosed, not answered with a corner
    res, _ = post(app, "constraints", {**base, "systemic_caps_text": ", ".join(f"S{i}:0.05" for i in range(1, 7))})
    assert "No book" in " ".join(b.get("text", "") for b in res["blocks"] if b["type"] == "text")
    # a short is limited by the same cap
    res, _ = post(app, "constraints", {**base, "min_weight": -0.4, "net_mode": "free", "mu_method": "sample", "systemic_caps_text": "S1:0.05, S2:0.05, S3:0.05, S4:0.05, S5:0.05, S6:0.05"})
    assert all(abs(r[1]) <= 0.05 + 1e-6 for r in table(res, "Weights: detail")["rows"])
    # the route's own strict schema
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({**SIM6, "measure": "values", "values_text": "S1:0.1"})
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({**SIM6, "base_cap": True})
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({**SIM6, "strength": 2.0})
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({**SIM6, "floor_cap": 0.9, "base_cap": 0.3})
    ok = app.extra_post["/api/integration/systemic_caps"]({**SIM6, "measure": "values", "values_text": "S1:0.1, S2:0.0, S3:0.2, S4:0.3, S5:0.05, S6:0.0"})
    assert ok["caps"]["S4"] == pytest.approx(max(0.02, 0.3 * (1 - 0.7)))


# ------------------------------------------------------------------------------------------------------------------------------------ external signal -> Alpha Lab
def _book_dates(app, n=80):
    from src.webapp.alpha_ml_common import platform_prices
    px, _ = platform_prices(app, 5, 300)
    return px, list(px.index[-n - 10:-10])


def _panel(app, rng, n=80, **kw):
    px, dates = _book_dates(app, n)
    cols = list(px.columns)
    df = pd.DataFrame(rng.normal(size=(len(dates), len(cols))), index=dates, columns=cols)
    return px, df


def test_an_external_signal_panel_is_scored_by_the_alpha_lab_point_in_time_on_the_sealed_book(app):
    from scipy.stats import spearmanr
    px, df = _panel(app, np.random.default_rng(0))
    text, token = signed_panel(df)
    body = {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": "historical", "ext_signal_token": token, "ext_signal_ref": "fundamentals test", "horizon": 1}
    res = apost(app, "ic", body)
    assert res["source"] == "platform" and "EXTERNAL SIGNAL (historical, fundamentals test; origin VERIFIED" in res["description"] and "never committed to the prospective ledger" in res["description"]
    got = next(b for b in res["blocks"] if b["type"] == "kv" and b["title"].startswith("Rank (Spearman)"))
    mean_rank = float({k: v for k, v in got["items"]}["rank ic / mean"])
    fwd = px.pct_change().shift(-1)                                                                          # the return after the signal date
    ics = [spearmanr(df.loc[d], fwd.loc[d]).statistic for d in df.index if fwd.loc[d].notna().sum() >= 5]
    assert mean_rank == pytest.approx(float(np.mean(ics)), abs=1e-6)                                         # an independent computation of the same rank IC
    assert res["handoff"]["signal"] == "external" and res["handoff"]["source"] == "platform"                  # historical origin: the latest cross-section may travel on to the portfolio lab
    # nothing about the last days leaks: a panel whose last date is the book's last day is refused only if it is AFTER it
    last = px.index[-1]
    late = df.iloc[:2].copy()
    late.index = [last + pd.Timedelta(days=3), last + pd.Timedelta(days=4)]
    late_text, late_token = signed_panel(late)
    arefused(app, "ic", {**body, "ext_signal_text": late_text, "ext_signal_token": late_token}, "information from the future")


def test_an_external_signal_is_refused_for_foreign_assets_simulated_worlds_and_the_ledger(app):
    px, df = _panel(app, np.random.default_rng(1))
    text = ii.panel_to_text(df)
    base = {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "horizon": 1}
    foreign = df.copy()
    foreign["ZZZZ"] = 1.0
    arefused(app, "ic", {**base, "ext_signal_text": ii.panel_to_text(foreign)}, "names assets the platform book does not hold")
    arefused(app, "ic", {**base, "source": "simulated"}, "only on the platform's sealed book")
    arefused(app, "ic", {**base, "ext_signal_text": ""}, "needs ext_signal_text")
    arefused(app, "ic", {**base, "ext_signal_text": "2020-01-02|A00:1,A01:2"}, "needs at least 5")
    arefused(app, "ic", {**base, "ext_signal_text": "2020-13-45|A00:1"}, "not a date")
    arefused(app, "ic", {**base, "ext_signal_text": text + ";" + text.split(";")[0]}, "appears twice")
    arefused(app, "ic", {**base, "ext_signal_origin": "imaginary"}, "ext_signal_origin must be one of")
    # the prospective ledger and the lifecycle gate neither offer the signal 'external' nor take a panel
    arefused(app, "evidence", {"kind": "prospective", "source": "platform", "signal": "external", "action": "commit", "name": "x"}, "signal must be one of")
    arefused(app, "evidence", {"kind": "prospective", "source": "platform", "action": "commit", "name": "x", "ext_signal_text": text}, "no setting")
    arefused(app, "evidence", {"kind": "lifecycle", "source": "platform", "signal": "external"}, "signal must be one of")
    # typed and simulated panels may be scored (labelled) but the result says so
    typed = apost(app, "ic", {**base, "ext_signal_origin": "typed"})
    assert "EXTERNAL SIGNAL (typed" in typed["description"] and typed["handoff"] is None                    # a typed signal is never passed on to the portfolio


def test_a_signal_dated_on_a_non_trading_day_is_moved_to_the_next_trading_day_never_earlier(app):
    px, df = _panel(app, np.random.default_rng(2), n=40)
    sat = pd.Timestamp(df.index[10]) + pd.Timedelta(days=1)
    while sat.dayofweek != 5:
        sat += pd.Timedelta(days=1)
    nxt = px.index[px.index.searchsorted(sat)]
    row = df.iloc[10]
    moved = pd.concat([df.drop([df.index[10]] + ([nxt] if nxt in df.index else [])), pd.DataFrame([row.to_numpy()], index=[sat], columns=df.columns)]).sort_index()
    aligned, rec = ii.align_signal_panel(moved, pd.DatetimeIndex(px.index), list(px.columns), 1)
    assert rec["n_moved"] == 1 and rec["moved_to_next_trading_day"][0] == (str(sat.date()), str(nxt.date()))
    assert aligned.loc[nxt].notna().all() and np.allclose(aligned.loc[nxt].to_numpy(), row.to_numpy())
    assert aligned.loc[px.index[px.index.searchsorted(sat) - 1]].isna().all() or px.index[px.index.searchsorted(sat) - 1] in moved.index         # nothing was placed on an earlier session


def test_the_fundamentals_hand_off_view_offers_a_point_in_time_panel_and_the_table_refuses_simulated_provenance(app):
    h = {"id": "fund_to_alpha", "provenance": "simulated", "fields": ["source", "signal", "ext_signal_text", "ext_signal_origin", "horizon"], "expect": {}, "label": "x"}
    px, df = _panel(app, np.random.default_rng(3), n=30)
    text, token = signed_panel(df)
    body = {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": "simulated", "horizon": 1}
    arefused(app, "ic", {**body, "handoff": h}, "declared provenance 'simulated' but the request runs on 'platform'")
    ok = apost(app, "ic", {**body, "ext_signal_origin": "historical", "ext_signal_token": token, "handoff": {**h, "provenance": "platform"}})
    assert ok["handoff_check"]["id"] == "fund_to_alpha" and ok["handoff_check"]["request_fingerprint"]
    arefused(app, "ic", {**body, "kind": "time_series", "handoff": {**h, "provenance": "platform"}}, "targets ic/cross_section")
    arefused(app, "ic", {**body, "handoff": {**h, "provenance": "platform", "fields": ["horizon", "alpha_ic"]}}, "does not carry")
    # the fundamentals lab's own panel builder: dated, at least five assets per row, never offered with a point-in-time violation
    from src.webapp.fundlab_api import FundLabApi
    pan = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 8)), index=pd.date_range("2018-01-31", periods=30, freq="ME"), columns=[f"T{i}" for i in range(8)])
    sp = FundLabApi._signal_panel(pan, "platform", "roe", {"violations": 0}, book=sealed_book("platform"))
    assert sp["available"] and sp["origin"] == "historical" and sp["dates"] == 24 and ii.parse_signal_panel(sp["text"]).shape == (24, 8) and sp["token"]
    assert FundLabApi._signal_panel(pan, "platform", "roe", {"violations": 3}, book=sealed_book("platform"))["available"] is False
    assert FundLabApi._signal_panel(pan, "simulated", "roe", {"violations": 0}, book=sealed_book("simulated"))["origin"] == "simulated"
    no_book = FundLabApi._signal_panel(pan, "platform", "roe", {"violations": 0})                          # no book, no proof: a label alone is typed and carries no token
    assert no_book["origin"] == "typed" and no_book["token"] == ""


def test_a_filtered_regime_path_conditions_the_alpha_lab_regime_weighting_and_a_smoothed_one_is_refused(app):
    from src.webapp.alpha_ml_common import platform_prices
    px, _ = platform_prices(app, 5, 300)
    R = px.pct_change().dropna(how="all")
    reg = rg.filtered_regimes(R.dropna(how="any").iloc[:, :4], 2)
    idx = R.dropna(how="any").index
    path = pd.DataFrame(reg["probs"], index=idx).iloc[-500:]
    body = {"kind": "regime", "source": "platform", "horizon": 5, "regime_path_text": ii.regime_path_to_text(path), "regime_path_kind": "filtered_realtime", "regime_path_ref": "hmm test"}
    res = apost(app, "combine", body)
    assert "EXTERNAL filtered path of 500 rows" in res["description"] and res["source"] == "platform"
    arefused(app, "combine", {**body, "regime_path_kind": "smoothed"}, "smoothed probabilities use the whole sample")
    late = path.copy()
    late.index = late.index + pd.Timedelta(days=400)
    arefused(app, "combine", {**body, "regime_path_text": ii.regime_path_to_text(late)}, "after the last day")
    arefused(app, "combine", {**body, "source": "simulated"}, "only on the platform's book")
    h = {"id": "regime_to_alpha", "provenance": "platform", "fields": ["source", "regime_path_text", "regime_path_kind", "regime_path_ref"], "expect": {}, "label": "regime"}
    ok = apost(app, "combine", {**body, "handoff": h})
    assert ok["handoff_check"]["accepted"]


# ------------------------------------------------------------------------------------------------------------------------------------ the table, the regime lab's path and static wiring
def test_the_hand_off_table_describes_what_the_receivers_enforce():
    from src.webapp import workspaces_api as wa
    ids = {x["id"]: x for x in wa.HANDOFFS}
    assert {"fund_to_alpha", "systemic_to_pfe"} <= set(ids)
    assert "regime_path_text" in ids["regime_to_pfe"]["fields"] and "regime_path_text" in ids["regime_to_alpha"]["fields"]
    assert ids["fund_to_alpha"]["accepts"] == ["platform"] and {"simulated", "user_file"} <= set(ids["fund_to_alpha"]["refuses"])
    assert "NOT passed" not in ids["regime_to_pfe"]["carries"] and "never committed" in ids["fund_to_alpha"]["carries"]
    for x in ids.values():
        assert not set(x["accepts"]) & set(x["refuses"])


def test_the_regime_labs_hand_off_path_is_offered_only_for_real_time_rows_of_a_platform_series():
    from src.webapp.regimes_api import RegimesApi as R_
    dates = [str(d.date()) for d in pd.bdate_range("2020-01-01", periods=400)]
    filt = np.column_stack([np.linspace(0.1, 0.9, 400), 1 - np.linspace(0.1, 0.9, 400)])
    ok = R_._handoff_path(filt, dates, "platform", 0.6, 240, 2)
    assert ok["available"] and ok["kind"] == "filtered_realtime" and ok["rows"] == 160 and ok["first"] == dates[240] and ok["last"] == dates[-1]
    parsed = ii.parse_regime_path(ok["text"], ok["kind"], 2)
    assert np.allclose(parsed.to_numpy(), filt[240:], atol=1e-6) and [str(d.date()) for d in parsed.index] == dates[240:]
    assert not R_._handoff_path(filt, dates, "platform", 1.0, 400, 2)["available"] and "parameter" in R_._handoff_path(filt, dates, "platform", 1.0, 400, 2)["reason"]
    assert not R_._handoff_path(filt, None, "user_file", 0.6, 240, 2)["available"]
    assert not R_._handoff_path(filt[:260], dates[:260], "platform", 0.6, 240, 2)["available"]                 # fewer than 60 real-time rows


def test_every_hand_off_request_schema_is_strict_and_the_handoff_key_is_only_accepted_where_a_receiver_exists(app):
    big = {"id": "dist_to_pfe", "provenance": "platform", "fields": {"k": "v"}, "expect": {"assets": ["A"] * 300}}
    refused(app, "construct", {"kind": "mean_variance", "handoff": big}, "1 to 200 asset names")
    refused(app, "construct", {"kind": "mean_variance", "handoff": {"id": "dist_to_pfe", "provenance": "platform", "fields": {f"k{i}": 1 for i in range(40)}}}, "at most 30 keys")
    refused(app, "construct", {"kind": "mean_variance", "handoff": {"id": "dist_to_pfe", "provenance": "weird"}}, "provenance must be one of")
    assert json.dumps(hd.canonical({"b": 1, "a": [1, 2]})) == json.dumps('{"a":[1,2],"b":1}')


def test_a_long_text_field_is_compared_by_its_content_hash_and_an_edited_one_is_listed(app):
    import hashlib
    px, df = _panel(app, np.random.default_rng(5), n=30)
    text, token = signed_panel(df)
    body = {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": "historical", "ext_signal_token": token, "horizon": 1}
    marker = f"#sha256:{hashlib.sha256(text.encode()).hexdigest()}:{len(text)}"
    h = {"id": "fund_to_alpha", "provenance": "platform", "fields": {"ext_signal_text": marker, "horizon": 1}, "expect": {}, "label": "hash marker"}
    assert apost(app, "ic", {**body, "handoff": h})["handoff_check"]["fields_modified_after_hand_off"] == []
    edited, token2 = signed_panel(df, text=text + " ")
    rec = apost(app, "ic", {**body, "ext_signal_text": edited, "ext_signal_token": token2, "handoff": h})["handoff_check"]
    assert rec["fields_modified_after_hand_off"] == ["ext_signal_text"]


def test_the_legacy_length_marker_is_compared_by_length_and_a_same_length_text_is_listed_as_unverifiable(app):
    px, df = _panel(app, np.random.default_rng(5), n=30)
    text, token = signed_panel(df)
    body = {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": "historical", "ext_signal_token": token, "horizon": 1}
    h = {"id": "fund_to_alpha", "provenance": "platform", "fields": {"ext_signal_text": f"#len:{len(text)}", "horizon": 1}, "expect": {}, "label": "len marker"}
    rec = apost(app, "ic", {**body, "handoff": h})["handoff_check"]
    assert rec["fields_modified_after_hand_off"] == [] and rec["fields_unverifiable_length_only"] == ["ext_signal_text"]
    edited, token2 = signed_panel(df, text=text + " ")
    rec = apost(app, "ic", {**body, "ext_signal_text": edited, "ext_signal_token": token2, "handoff": h})["handoff_check"]
    assert rec["fields_modified_after_hand_off"] == ["ext_signal_text"]


def test_the_liquidation_model_lives_in_a_lower_layer_and_the_old_import_path_is_the_same_object():
    from src.algo import liquidation as old
    from src.cashflow import liquidation_model as new
    assert old.liquidation_profile is new.liquidation_profile and old.liquidation_horizon is new.liquidation_horizon
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path("src/cashflow/redemption.py").read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 1}
    assert "liquidation_model" in mods and "algo.liquidation" not in mods                                    # the cash-flow layer no longer imports upward into the execution-algorithm layer
    v = np.array([1e6, 5e5])
    prof = new.liquidation_profile(v, np.array([2e6, 1e6]), np.array([0.01, 0.02]))
    assert len(prof) > 0 and np.isfinite(prof.to_numpy(dtype=float)).all()
