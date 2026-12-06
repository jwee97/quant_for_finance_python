"""The /api/execsim endpoints: strict typing (no bool/str/None/fraction as numbers), caps before work, no 500 on garbage, labelled sources, no NaN in JSON, jobs for long requests, results that come from the computation."""

from __future__ import annotations

import json
import time

import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe

P = "/api/execsim/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("execsim_api")
    bundle = make_bundle(n_assets=6, n=400, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def no_nan(x):
    json.dumps(x, allow_nan=False)


def test_catalog_lists_every_row_the_conventions_references_and_limits(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert c["source"] == "platform" and [r["id"] for r in c["rows"]] == [f"S19.0.{i:02d}" for i in range(1, 26)]
    assert {x["id"] for x in c["conventions"]} >= {"same_close_assumed", "next_open", "next_close", "vwap_window", "arrival_price"}
    assert c["references"]["almgren_chriss"]["status"].startswith("verified") and c["references"]["zero_intelligence"]["status"].startswith("verified") and c["references"]["sqrt_law"]["status"].startswith("NOT verified")
    assert set(c["scenarios"]) == {"engine_equivalence", "partial_fills", "borrow_availability", "short_carry", "margin_liquidation", "perp_funding", "futures_roll", "option_expiry", "corporate_actions", "multi_currency"}
    assert c["settlement_cycles"]["us_equity"]["cycle"][-1] == ["2024-05-28", 1] and c["limitations"]
    no_nan(c)


def test_audit_refuses_a_same_close_study_as_realistic_and_names_every_assumption(app):
    r = post(app, "audit", {"source": "vectorized", "signal_lag": 0, "cost_bps": 10})
    assert r["source"] == "platform" and r["claim_level"] == "optimistic" and r["refused_as_realistic"] is True and "OPTIMISTIC" in r["label"]
    assert r["plan_preview"]["fill_convention"] == "same_close_assumed" and any("same-close" in s for s in r["plan_preview"]["simulated_assumptions"])
    ok = post(app, "audit", {"source": "vectorized", "signal_lag": 1, "cost_bps": 10})
    assert ok["claim_level"] == "simplified" and ok["refused_as_realistic"] is True and "participation_or_volume" in ok["missing_required"]
    ad = post(app, "audit", {"source": "adapter"})
    assert ad["claim_level"] == "modelled" and ad["refused_as_realistic"] is False and ad["plan_preview"]["fill_convention"] == "next_close"
    assert post(app, "audit", {"source": "adapter", "convention": "same_close_auction"})["claim_level"] == "optimistic"
    ev = post(app, "audit", {"source": "event_engine", "max_participation_engine": 0.1, "commission_bps": 1.0})
    assert ev["fill"]["effective"] == "next_close"
    no_nan(r)


def test_audit_of_a_declared_study_checks_evidence_and_context(app):
    comps = [{"component": c, "status": "assumed", "value": 1} for c in ("spread", "fees", "slippage", "participation")]
    r = post(app, "audit", {"fill_convention": "next_open", "lag_sessions": 1, "components": comps, "context": {"has_shorts": True}})
    assert r["source"] == "user_file" and "borrow" in r["missing_required"] and r["claim_level"] == "simplified"
    bad = post(app, "audit", {"fill_convention": "next_open", "components": [{"component": "impact", "status": "calibrated", "evidence": {"sample": "x"}}]})
    assert any("evidence lacks" in w for w in bad["warnings"])


@pytest.mark.parametrize("body", [{"source": "vectorized", "signal_lag": True}, {"source": "vectorized", "signal_lag": "1"}, {"source": "vectorized", "signal_lag": None}, {"source": "vectorized", "signal_lag": 0.5},
                                  {"source": "vectorized", "cost_bps": float("nan")}, {"source": "nope"}, {"fill_convention": "close"}, {"extra": 1}, {"components": "x"}, {"components": [{"component": "spread", "status": "maybe"}]},
                                  {"components": [{"component": "nope", "status": "assumed"}]}, {"context": {"has_shorts": 1}}, {"context": {"bogus": True}}, {"source": "adapter", "delay": 99},
                                  {"source": "adapter", "max_participation": 0}, {"source": "adapter", "has_volume": "yes"}, {"lag_sessions": -1}])
def test_audit_garbage_is_a_clean_error_never_a_500(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "audit"](body)


def test_a_non_object_body_is_refused_everywhere(app):
    for name in ("audit", "scenario", "book", "impact", "shortfall", "rules", "settlement", "participation"):
        with pytest.raises(ApiError):
            app.extra_post[P + name]([1, 2])
        with pytest.raises(ApiError):
            app.extra_post[P + name]("x")


def test_scenarios_return_checks_and_every_default_scenario_passes(app):
    for name in ("engine_equivalence", "partial_fills", "borrow_availability", "short_carry", "margin_liquidation", "perp_funding", "futures_roll", "option_expiry", "corporate_actions", "multi_currency"):
        t = time.time()
        r = post(app, "scenario", {"name": name})
        assert r["ok"] is True and r["source"] == "simulated" and r["checks"] and time.time() - t < 8, name
        no_nan(r)
    r = post(app, "scenario", {"name": "short_carry", "params": {"borrow_fee": 0.05, "days": 30}})
    assert r["borrow_total"] > 0


@pytest.mark.parametrize("body", [{"name": "nope"}, {"name": "short_carry", "params": {"days": 10 ** 6}}, {"name": "short_carry", "params": {"days": 2.5}}, {"name": "short_carry", "params": {"days": True}},
                                  {"name": "short_carry", "params": {"bogus": 1}}, {"name": "short_carry", "params": {"borrow_fee": None}}, {"name": "short_carry", "params": {"borrow_fee": "0.1"}}, {"name": "short_carry", "params": []},
                                  {"name": "engine_equivalence", "params": {"kind": "x"}}, {"name": "engine_equivalence", "params": {"n": 5}}, {"name": "partial_fills", "params": {"side": 2}}, {"extra": 1}])
def test_scenario_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "scenario"](body)


def test_book_studies_answer_with_intervals_labels_and_seeds_and_are_reproducible(app):
    a = post(app, "book", {"study": "passive", "n_rep": 40, "seed": 2})
    b = post(app, "book", {"study": "passive", "n_rep": 40, "seed": 2})
    assert a["result"] == b["result"] and a["source"] == "simulated" and "SIMULATED" in a["result"]["label"] and a["result"]["fill_probability"]["lower"] <= a["result"]["fill_probability"]["p"] <= a["result"]["fill_probability"]["upper"]
    assert any("adverse selection" in w for w in a["warnings"])
    m = post(app, "book", {"study": "market", "n_rep": 40, "size": 3, "latency_submit": 3.0, "latency_data": 3.0})
    assert m["latency"]["submit"] == 3.0 and m["result"]["share_not_fully_filled"] >= 0
    q = post(app, "book", {"study": "queue", "n_rep": 40})
    assert set(q["result"]["bias_estimate_minus_truth"]) == {"pro_rata", "all_ahead", "all_behind"}
    lat = post(app, "book", {"study": "latency", "n_rep": 20, "latencies": [0, 10]})
    assert len(lat["result"]["sweep"]) == 2
    par = post(app, "book", {"study": "parent", "n_rep": 10, "quantity": 30, "n_slices": 3})
    assert par["result"]["max_identity_gap"] < 1e-9 and set(par["result"]["parts_ticks"]) == {"delay", "market_move", "execution", "opportunity", "fees"}
    no_nan(a), no_nan(q), no_nan(par)


def test_a_long_book_study_is_a_job_and_an_excessive_one_is_refused_before_any_work(app, monkeypatch):
    submitted = []
    monkeypatch.setattr(app, "submit_task", lambda label, work: submitted.append(label) or {"job": "j1"})
    r = app.extra_post[P + "book"]({"study": "passive", "n_rep": 2000, "warmup": 200, "horizon": 200})
    assert r == {"job": "j1"} and "execsim: book (~" in submitted[0]                      # about 2000 x 400 x 2.5e-4 = 200 s estimated: a job, answered by /api/job/<id>
    assert app.extra_post[P + "book"]({"study": "passive", "n_rep": 20}).get("job") is None     # a short one is answered at once
    with pytest.raises(ApiError, match="would take about"):
        app.extra_post[P + "book"]({"study": "latency", "n_rep": 2000, "warmup": 200, "latencies": [100.0] * 8})
    t = time.time()
    with pytest.raises(ApiError):
        app.extra_post[P + "book"]({"study": "passive", "n_rep": 10 ** 9})
    assert time.time() - t < 1.0


@pytest.mark.parametrize("body", [{"study": "nope"}, {"n_rep": 2}, {"n_rep": True}, {"n_rep": "40"}, {"n_rep": None}, {"n_rep": 40.5}, {"latency_submit": -1}, {"latency_submit": float("inf")}, {"mu": 0}, {"side": 0}, {"size": 0},
                                  {"study": "latency", "latencies": []}, {"study": "latency", "latencies": [True]}, {"study": "latency", "latencies": "x"}, {"study": "parent", "quantity": 2, "n_slices": 5}, {"bogus": 1}, {"seed": -1}])
def test_book_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "book"](body)


def test_impact_ac_reproduces_the_exact_cost_and_the_closed_form_matches_the_linear_solve(app):
    r = post(app, "impact", {"model": "ac", "n_paths": 20000, "seed": 3})
    opt, tw = r["schedules"]["optimal"], r["schedules"]["twap"]
    assert abs(opt["z"]) < 4 and abs(tw["z"]) < 4 and r["closed_form_vs_linear_solve_max_gap"] < 1e-9
    assert opt["exact"]["objective"] < tw["exact"]["objective"] and opt["pathwise_identity_gap"] < 1e-5
    assert opt["exact"]["permanent"] + opt["exact"]["temporary_fixed"] + opt["exact"]["temporary_linear"] == pytest.approx(opt["exact"]["expected_cost"], rel=1e-12)
    ow = post(app, "impact", {"model": "ow", "n": 100})
    assert ow["cost"] < ow["cost_even_slices"] < ow["cost_single_block"] and ow["cost"] == pytest.approx(ow["continuous"]["cost"], rel=1e-2)
    ky = post(app, "impact", {"model": "kyle", "n": 200000, "seed": 1})
    assert abs(ky["slope"] - ky["lambda"]) < 4 * ky["se"]
    assert post(app, "impact", {"model": "sqrt", "quantity": 100, "adv": 10000, "sigma_daily": 0.02, "Y": 0.5})["impact_bps"] == pytest.approx(1e4 * 0.5 * 0.02 * 0.1)
    no_nan(r)


@pytest.mark.parametrize("body", [{"model": "x"}, {"model": "ac", "N": 1}, {"model": "ac", "N": 10 ** 6}, {"model": "ac", "X": -1}, {"model": "ac", "eta": 0}, {"model": "ac", "gamma": True}, {"model": "ac", "n_paths": 10 ** 9},
                                  {"model": "ac", "gamma": 10.0, "eta": 1e-6}, {"model": "ow", "n": 10 ** 5}, {"model": "ow", "rho": None}, {"model": "kyle", "sigma_v": 0}, {"model": "sqrt", "adv": 0}, {"bogus": 1}])
def test_impact_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "impact"](body)


def test_shortfall_of_supplied_fills_sums_exactly_and_the_simulated_one_is_labelled(app):
    body = {"side": 1, "quantity": 100, "decision_price": 100.0, "arrival_price": 100.10, "end_price": 101.0, "fees": 2.0, "fills": [{"size": 40, "price": 100.30, "mid": 100.25}, {"size": 30, "price": 100.60, "mid": 100.50}]}
    r = post(app, "shortfall", body)
    assert r["total"] == pytest.approx(62.0) and abs(r["gap"]) < 1e-9 and r["parts"]["opportunity"] == pytest.approx(30.0) and r["source"] == "user_file"
    s = post(app, "shortfall", {"mode": "simulate", "n_rep": 10, "quantity": 30, "n_slices": 3})
    assert s["kind"] == "execsim_shortfall" and s["source"] == "simulated" and s["result"]["max_identity_gap"] < 1e-9


@pytest.mark.parametrize("body", [{"fills": [{"size": -1, "price": 1, "mid": 1}]}, {"fills": [{"size": 1, "price": "1", "mid": 1}]}, {"fills": [{"size": 1, "price": 1}]}, {"fills": [{"size": 1, "price": 1, "mid": 1, "x": 1}]},
                                  {"fills": [{"size": 500, "price": 1, "mid": 1}], "quantity": 100}, {"fills": "x"}, {"fills": [{"size": True, "price": 1, "mid": 1}]}, {"side": 3, "fills": []}, {"mode": "x"}, {"quantity": 0, "fills": []},
                                  {"fills": [{"size": 1, "price": 1, "mid": float("nan")}]}])
def test_shortfall_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "shortfall"](body)


def test_rules_validate_orders_round_prices_and_find_impossible_fills(app):
    r = post(app, "rules", {"template": "us_equity_base", "round": {"price": 10.234, "direction": "down"}, "order": {"side": 1, "quantity": 10, "price": 10.234, "ref_price": 10.0, "ts": "2024-07-04 15:00"},
                            "fills": [{"ts": "2024-07-05 15:00", "quantity": 10, "price": 10.005, "ref_price": 10.0}, {"ts": "2024-07-05 15:00", "quantity": 10, "price": 10.01, "ref_price": 10.0}]})
    assert r["round"]["rounded"] == 10.23 and not r["order"]["ok"] and {x["code"] for x in r["order"]["rejections"]} == {"TICK", "SESSION"}
    assert [v["code"] for v in r["fills"]["violations"]] == ["TICK"] and r["fills"]["checked"] == 2
    custom = post(app, "rules", {"rules": {"tick_table": [[0, 0.05]], "lot_size": 100, "short_sale": "banned"}, "order": {"side": -1, "quantity": 100, "price": 10.0}})
    assert [x["code"] for x in custom["order"]["rejections"]] == ["SHORT_SALE"] and custom["rules"]["tick_table"] == [[0.0, 0.05]]


@pytest.mark.parametrize("body", [{"template": "nope"}, {"round": {"price": -1}}, {"round": {"price": True}}, {"order": {"side": 0}}, {"order": {"quantity": 0}}, {"order": {"ts": "garbage"}}, {"order": {"ts": 5}}, {"order": {"bogus": 1}},
                                  {"rules": {"tick_table": []}}, {"rules": {"tick_table": [[1, 0.01]]}}, {"rules": {"tick_table": [[0, 0.01]], "lot_size": 0}}, {"rules": {"tick_table": [[0, 0.01]], "band_pct": 2}},
                                  {"rules": {"tick_table": "x"}}, {"fills": [{"ts": "2024-07-05", "quantity": 1}]}, {"fills": [1]}, {"fills": [{"ts": "x", "quantity": 1, "price": 1}]}, {"bogus": 1}])
def test_rules_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "rules"](body)


def test_settlement_endpoint_dates_cycles_and_cash(app):
    r = post(app, "settlement", {"asset_class": "us_equity", "trade_date": "2024-07-03"})
    assert r["settlement_date"] == "2024-07-05" and r["cycle_in_force"] == 1 and "verified" in r["cycle_source"]
    old = post(app, "settlement", {"asset_class": "us_equity", "trade_date": "2024-05-24"})
    assert old["cycle_in_force"] == 2 and old["settlement_date"] == "2024-05-29"
    c = post(app, "settlement", {"trade_date": "2024-07-03", "on": "2024-07-03", "trades": [{"date": "2024-07-03", "amount": 50000, "currency": "USD"}, {"date": "2024-07-03", "amount": -20000, "currency": "USD"}]})
    assert c["report"]["identity_gap"] < 1e-9 and c["report"]["by_currency"]["USD"]["unsettled"] == 30000 and c["cash_account"]["unsettled_sale_proceeds_not_spendable"] == 50000


@pytest.mark.parametrize("body", [{"asset_class": "x"}, {"trade_date": "x"}, {"trade_date": 5}, {"calendar": "MARS"}, {"lag": -1}, {"lag": True}, {"lag": 2.5}, {"trades": [{"date": "2024-01-02", "amount": "5"}]}, {"trades": "x"},
                                  {"trades": [{"date": "2024-01-02", "amount": 1, "lag": 99}]}, {"on": "nope", "trades": []}, {"bogus": 1}])
def test_settlement_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "settlement"](body)


def test_participation_endpoint(app):
    r = post(app, "participation", {"quantity": 1000, "volumes": [500, 800, 1200, 300], "rate": 0.1, "lot": 10})
    assert r["children"] == [50, 80, 130, 30] and r["unfilled"] == 710 and r["fill_rate"] == pytest.approx(0.29)
    lim = post(app, "participation", {"quantity": 10000, "volumes": [10000] * 4, "rate": 0.5, "share": "others", "max_adv_share": 0.05, "adv": 40000})
    assert sum(lim["children"]) == 2000 and "volume_limit" in lim["binding"]
    no_nan(r)


@pytest.mark.parametrize("body", [{"volumes": []}, {"volumes": [1, -1]}, {"volumes": [1, "2"]}, {"volumes": [1] * 10 ** 4}, {"volumes": [1], "rate": 1.0}, {"volumes": [1], "rate": 0}, {"volumes": [1], "max_adv_share": 0.1},
                                  {"volumes": [1], "quantity": 0}, {"volumes": [1], "share": "x"}, {"volumes": [1], "lot": 0}, {"volumes": [float("nan")]}, {"volumes": [1], "adv": None, "max_adv_share": None, "basis": "future"}])
def test_participation_garbage_is_a_clean_error(app, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "participation"](body)
