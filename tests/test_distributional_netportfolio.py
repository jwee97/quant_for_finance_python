"""Net-of-cost portfolio evaluation of distributional forecasts (S10.0.17 part b): the building blocks against independent computations, the wiring into the authoritative backtest against a hand calculation, the
point-in-time audit with a negative control that must fail, a planted-volatility panel where the answer is known, the multiple-testing family, and the API / UI path."""

from __future__ import annotations

import json
import math
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from src.distributional import netportfolio as npf
from src.distributional import sim
from src.distributional.predictive import Normal, StudentT
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/distribution/"


def _panel(n=1500, k=4, seed=0, garch=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n + 1)
    if garch:
        cols = {f"S{j}": sim.ar_garch_returns(n, seed=100 + 7 * seed + j, omega=0.02, alpha=0.2, beta=0.78, nu=8.0)["returns"] * 0.01 for j in range(k)}
        r = pd.DataFrame(cols).to_numpy()
    else:
        common = 0.004 * rng.standard_normal(n)
        r = 0.0003 + common[:, None] * 0.8 + 0.01 * rng.standard_normal((n, k))
    px = np.vstack([np.full((1, k), 100.0), 100.0 * np.exp(np.cumsum(r, axis=0))])
    return pd.DataFrame(px, index=idx, columns=[f"S{j}" for j in range(k)])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ building blocks
@pytest.mark.parametrize("cap", [0.25, 0.4, 0.6])
def test_the_cap_gives_a_fully_invested_book_with_no_weight_above_the_cap_and_keeps_the_order(cap):
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = npf._cap(rng.random(5) ** 3 + 1e-6, cap)
        assert abs(w.sum() - 1.0) < 1e-12 and w.max() <= cap + 1e-12 and w.min() >= 0
    raw = np.array([5.0, 3.0, 1.0, 0.5, 0.1])
    c = npf._cap(raw, cap)
    assert np.all(np.diff(c) <= 1e-12)                                                                  # capping never reverses the ranking
    with pytest.raises(ValueError):
        npf._cap(np.ones(3), 0.2)                                                                       # 3 x 0.2 < 1: no fully invested book exists


@pytest.mark.parametrize("mu,s", [(0.01, 0.05), (-0.02, 0.1), (0.0, 0.03)])
def test_simple_return_moments_match_the_lognormal_closed_forms(mu, s):
    m, sd = npf._simple_moments(Normal([mu], [s]))
    exact_mean = math.exp(mu + s * s / 2) - 1.0
    exact_sd = math.sqrt((math.exp(s * s) - 1.0) * math.exp(2 * mu + s * s))
    assert m == pytest.approx(exact_mean, abs=2e-4) and sd == pytest.approx(exact_sd, rel=0.01)
    t_m, t_sd = npf._simple_moments(StudentT([mu], [s], 5.0))
    assert np.isfinite(t_m) and t_sd > 0


def test_the_estimate_grows_with_assets_and_models():
    a = npf.estimate_seconds(4, 2400, ["constant_normal"], ["mv"], 21, 750, 8, 1000)
    b = npf.estimate_seconds(10, 2400, ["constant_normal", "dboost_normal"], ["mv", "cvar"], 21, 750, 8, 3000)
    assert b > a > 0


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the authoritative backtest
def test_a_decision_is_held_from_the_next_close_drifts_and_pays_costs_on_the_traded_notional():
    """One decision of 50/50 at day 10, none after: the engine holds it from the close of day 11 (signal_lag = 1) and lets it drift. The gross daily return is computed by hand."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=60)
    ret = pd.DataFrame(0.01 * rng.standard_normal((60, 2)), index=idx, columns=["a", "b"])
    w = pd.DataFrame(np.nan, index=idx, columns=["a", "b"])
    w.iloc[10] = [0.5, 0.5]
    res = npf.run_backtest(w, ret, 10.0, "x")
    held_day = 11
    value = np.array([0.5, 0.5])
    expected = {}
    for t in range(held_day + 1, 60):
        new = value * (1.0 + ret.iloc[t].to_numpy())
        expected[idx[t]] = new.sum() / value.sum() - 1.0
        value = new
    got = res.gross_returns
    for d, e in expected.items():
        assert got.loc[d] == pytest.approx(e, abs=1e-12)
    assert res.turnover.sum() == pytest.approx(1.0, abs=1e-12)                                          # one trade: from nothing into a fully invested book
    assert res.costs.sum() == pytest.approx(10.0 * 1e-4 * 1.0, abs=1e-12)                              # 10 bps of the traded notional
    zero = npf.run_backtest(w, ret, 0.0, "x")
    assert zero.net_returns.equals(zero.gross_returns.reindex(zero.net_returns.index)) or np.allclose(zero.net_returns, zero.gross_returns.reindex(zero.net_returns.index))


def test_a_second_identical_decision_trades_only_the_drift_back_to_the_target():
    idx = pd.bdate_range("2020-01-01", periods=80)
    rng = np.random.default_rng(2)
    ret = pd.DataFrame(0.01 * rng.standard_normal((80, 2)), index=idx, columns=["a", "b"])
    w = pd.DataFrame(np.nan, index=idx, columns=["a", "b"])
    w.iloc[10] = [0.5, 0.5]
    w.iloc[40] = [0.5, 0.5]
    res = npf.run_backtest(w, ret, 5.0, "x")
    assert res.turnover.sum() > 1.0                                                                    # the entry plus the rebalance
    assert res.turnover.sum() < 1.0 + 0.4                                                              # the rebalance trades the drift of 30 days of ~1% noise, not the whole book
    assert (res.turnover[res.turnover > 1e-12].index > idx[10]).all()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the whole evaluation
@pytest.fixture(scope="module")
def small():
    return npf.evaluate(_panel(1700, 4, 5), None, horizon=21, models=("constant_normal", "vol_scaled_normal"), rules=("mv", "cvar", "invvol"), min_train=600, refit_every=6, cost_bps=5.0,
                        n_scenarios=800, n_boot=100, n_sharpe_boot=150, seed=3)


def test_every_book_is_long_only_fully_invested_and_capped_and_no_decision_fell_back(small):
    fc_names = set(small["rows"])
    assert fc_names == set(npf.candidate_names(small["models"], small["rules"]))
    assert all(r["decision_fallbacks"] == 0 for r in small["rows"].values())
    prices = _panel(1700, 4, 5)
    lr = np.log(prices).diff().dropna()
    fc = npf.decision_forecasts(lr, 21, ["constant_normal", "vol_scaled_normal"], 600, 6, 3)
    bw = npf.build_weights(lr, fc, ["constant_normal", "vol_scaled_normal"], ["mv", "cvar", "invvol"], 5.0, 0.35, 800, 3)
    for n, f in bw["weights"].items():
        w = f.dropna(how="all")
        assert len(w) == len(fc["positions"])
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6) and (w.min().min() >= -1e-9) and (w.max().max() <= 0.35 + 1e-6), n


def test_costs_only_reduce_net_sharpe_and_the_reference_has_no_excess(small):
    for n, r in small["rows"].items():
        s = r["net_sharpe_by_cost_bps"]
        assert s["0"] >= s["5"] >= s["25"] >= s["50"], (n, s)
    assert small["rows"]["equal_weight"]["excess_vs_equal_weight_ann"] == 0.0 and "evidence" not in small["rows"]["equal_weight"]
    assert small["n_candidates_tested"] == len(small["rows"]) - 1 == small["evidence"]["n_candidates"]


def test_the_sharpe_family_is_holm_adjusted_and_names_its_size(small):
    st = small["sharpe_tests"]
    assert st["family_size"] == len(st["pairs"]) > len(small["rows"]) - 1                              # the candidates against equal weight plus the contrasts
    for k, v in st["pairs"].items():
        assert v["holm_p"] >= v["p_value"] - 1e-12 and 0 < v["p_value"] <= 1
    assert any(" vs mv:" in k for k in st["pairs"]) and any("vs mv_sample" in k for k in st["pairs"]) and any("vs cvar_hist" in k for k in st["pairs"]) and any("vs invvol:constant_normal" in k for k in st["pairs"])
    s = small["summary"]
    assert s["sharpe_family_size"] == st["family_size"] and s["n_candidates_tested"] == small["n_candidates_tested"]
    assert "Holm" in s["reading"] and "not evidence of an edge" in s["reading"]


def test_the_evaluation_is_reproducible(small):
    again = npf.evaluate(_panel(1700, 4, 5), None, horizon=21, models=("constant_normal", "vol_scaled_normal"), rules=("mv", "cvar", "invvol"), min_train=600, refit_every=6, cost_bps=5.0,
                         n_scenarios=800, n_boot=100, n_sharpe_boot=150, seed=3)
    for n, r in small["rows"].items():
        assert again["rows"][n]["net_sharpe"] == r["net_sharpe"] and again["rows"][n]["annual_turnover"] == r["annual_turnover"]


def test_bad_arguments_are_refused():
    px = _panel(1700, 4, 5)
    with pytest.raises(ValueError):
        npf.evaluate(px, None, models=("linear_qr",))
    with pytest.raises(ValueError):
        npf.evaluate(px, None, rules=("kelly",))
    with pytest.raises(ValueError):
        npf.evaluate(px, None, max_weight=0.1)                                                          # 4 x 0.1 < 1
    with pytest.raises(ValueError):
        npf.evaluate(px.iloc[:400], None, min_train=600)
    with pytest.raises(ValueError):
        npf.evaluate(px[["S0"]], None)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ point in time
def test_the_audit_passes_when_everything_after_the_cut_is_replaced_by_noise():
    px = _panel(1400, 3, 7)
    a = npf.audit(px, cut=1000, models=("constant_normal", "vol_scaled_normal"), horizon=21, min_train=500, refit_every=4, n_scenarios=600)
    assert a["passed"] and a["decisions_compared"] >= 3 * 5 and a["max_abs_weight_difference"] == 0.0


def test_the_audit_catches_a_book_that_reads_the_future_correlation(monkeypatch):
    """Negative control: a correlation estimated on the WHOLE sample leaks the future into every earlier decision; the audit must fail."""
    holder = {}
    real = npf.decision_forecasts

    def spy(frame, *a, **k):
        holder["R"] = frame.to_numpy()
        return real(frame, *a, **k)

    monkeypatch.setattr(npf, "decision_forecasts", spy)
    monkeypatch.setattr(npf, "_corr", lambda window: npf.pf.nearest_correlation(np.corrcoef(holder["R"], rowvar=False)))
    px = _panel(1400, 3, 8)
    a = npf.audit(px, cut=1000, models=("constant_normal",), rules=("mv", "cvar"), horizon=21, min_train=500, refit_every=4, n_scenarios=600)
    assert not a["passed"] and a["max_abs_weight_difference"] > 0


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ a planted answer
@pytest.mark.parametrize("seed", [0, 1])
def test_inverse_forecast_volatility_lowers_realised_risk_when_volatility_clusters(seed):
    """Four independent GARCH assets with equal unconditional scale: the book sized by the volatility-scaled forecast must be less volatile out of sample than equal weight and than the same rule with the
    unconditional forecast (the planted structure is volatility clustering, which the volatility-scaled model sees and the unconditional one cannot)."""
    out = npf.evaluate(_panel(1900, 4, seed, garch=True), None, horizon=21, models=("constant_normal", "vol_scaled_normal"), rules=("invvol",), min_train=700, refit_every=6, cost_bps=5.0, n_boot=60, n_sharpe_boot=100, seed=1)
    v = {n: r["net_ann_vol"] for n, r in out["rows"].items()}
    assert v["invvol:vol_scaled_normal"] < 0.97 * v["equal_weight"] and v["invvol:vol_scaled_normal"] < v["invvol:constant_normal"]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dist_net")
    bundle = make_bundle(n_assets=5, n=1700, seed=4, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def run_net(app, body):
    r = _safe(app.extra_post[P + "portfolio"](body))
    if "job" in r:
        job = wait(app, r)
        assert job["status"] == "done", job
        r = _safe(job["result"])
    return r


def test_the_api_runs_the_net_evaluation_and_labels_it_historical(app):
    r = run_net(app, {"kind": "net", "tickers": ["A00", "A01", "A02", "A03"], "models": ["constant_normal", "vol_scaled_normal"], "rules": ["mv", "invvol"], "rows": 1600, "min_train": 600, "refit_every": 6, "n_scenarios": 500,
                      "cost_bps": 10.0})
    assert r["method_kind"] == "net" and r["data_kind"] == "historical" and "HISTORICAL" in r["source_description"] and r["cost_bps"] == 10.0
    assert "equal_weight" in r["rows"] and "mv:vol_scaled_normal" in r["rows"] and "cvar:vol_scaled_normal" not in r["rows"]
    assert r["sharpe_tests"]["family_size"] > 0 and any("not evidence of an edge" in x for x in r["reading"]) and any("not prospective" in n for n in r["notes"])
    json.dumps(r, allow_nan=False)                                                                      # strict JSON: no NaN or infinity anywhere


@pytest.mark.parametrize("body", [{"kind": "net", "tickers": ["A00"]}, {"kind": "net", "tickers": ["A00", "ZZZ"]}, {"kind": "net", "tickers": [["A00"], ["A01"]]}, {"kind": "net", "models": ["linear_qr"]},
                                  {"kind": "net", "rules": []}, {"kind": "net", "cost_bps": -1}, {"kind": "net", "max_weight": 0.1, "tickers": ["A00", "A01", "A02"]}, {"kind": "net", "horizon": 2},
                                  {"kind": "net", "rows": 10}, {"kind": "net", "models": [["constant_normal"]]}])
def test_bad_net_requests_are_400s_before_any_computation(app, body):
    t0 = time.time()
    with pytest.raises(ApiError):
        app.extra_post[P + "portfolio"](body)
    assert time.time() - t0 < 3.0


def test_a_request_that_would_take_too_long_is_refused_before_it_runs(app):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + "portfolio"]({"kind": "net", "tickers": ["A00", "A01", "A02", "A03", "A04"], "models": ["constant_normal", "vol_scaled_normal", "bayes_linear", "dboost_normal", "dboost_t"], "rows": 8000,
                                         "min_train": 300, "refit_every": 1, "n_scenarios": 6000})
    assert "limit" in str(e.value)
