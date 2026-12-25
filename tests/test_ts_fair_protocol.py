"""P29.1.02 / P29.1.03: the fair benchmark protocol and the comparison report."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.forecast import evaluate as ev
from src.forecast.base import ForecastError, History
# RETIRED path: src.forecast.compare_report moved to src.research.ts_forecast (layer rule: forecast may not import validation); the tests below are unchanged.
from src.research.ts_forecast import comparison_report
from src.forecast.registry import METHODS
from src.forecast.ts_baselines import ARBic, DriftMean, RidgeAR
from src.validation import dm_tests as dm


def hist(n=1500, seed=0, phi=0.0, vol=0.01):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    e = rng.standard_normal(n) * vol
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return History(100 * np.exp(np.cumsum(r)), pd.bdate_range("2014-01-01", periods=n))


def wilson(k, n, z=3.0):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - w, c + w


def test_baselines_are_correct():
    h = hist(1500, 1, phi=0.5, vol=0.01)
    st = ARBic().fit(h, (1,))
    assert st["p"] >= 1 and abs(st["phi"][0] - 0.5) < 0.08
    h0 = hist(1500, 2, phi=0.0)
    assert ARBic().fit(h0, (1,))["p"] <= 1
    d = DriftMean().fit(h0.tail(300), (1,))
    assert d["mu"] == pytest.approx(h0.r[-252:].mean()) and d["sd"] == pytest.approx(h0.r[-252:].std(ddof=1))
    rd = RidgeAR(lags=3, penalty=1e-8).fit(h, (1,))
    assert abs(rd["phi"][0] - 0.5) < 0.08
    big = RidgeAR(lags=3, penalty=1e6).fit(h, (1,))
    assert np.abs(big["phi"]).max() < 1e-3                                   # shrinks to zero as the penalty grows


def test_ar_forecast_matches_recursion_analytically():
    from src.forecast.base import Forecast
    h = hist(1000, 3, phi=0.4)
    m = ARBic()
    st = m.fit(h, (3,))
    fc = m.predict(st, h, (3,), 40000, np.random.default_rng(0))
    last = h.r[-st["p"]:][::-1] if st["p"] else []
    mu = []
    hist_r = list(h.r[-5:])
    for s in range(3):
        y = st["const"] + sum(st["phi"][j] * hist_r[-1 - j] for j in range(st["p"]))
        mu.append(y)
        hist_r.append(y)
    assert abs(fc.samples[:, 2].mean() - np.sum(mu)) < 0.002


def test_formal_tier_fails_closed_without_baselines_and_unequal_budgets_and_overlap():
    h = hist()
    cand = {"riskmetrics": METHODS["riskmetrics"]}
    with pytest.raises(ev.ProtocolError, match="formal tier requires"):
        ev.evaluate_fair(h, cand)
    partial = {k: v for k, v in ev.default_baselines().items() if k != "ar_bic"}
    with pytest.raises(ev.ProtocolError):
        ev.evaluate_fair(h, cand, baselines=partial)
    with pytest.raises(ev.ProtocolError, match="both candidate and baseline"):
        ev.evaluate_fair(h, {"drift": DriftMean()}, baselines=ev.default_baselines())
    d2 = DriftMean(); d2.tuning_budget = 5
    with pytest.raises(ev.ProtocolError, match="tuning budgets"):
        ev.evaluate_fair(h, {"x": d2}, baselines=ev.default_baselines())
    with pytest.raises(ev.ProtocolError):
        ev.evaluate_fair(h, cand, baselines=ev.default_baselines(), tier="gold")
    with pytest.raises(ev.ProtocolError, match="too short"):
        ev.evaluate_fair(hist(500), cand, baselines=ev.default_baselines())


def test_exploratory_runs_without_baselines_and_is_stamped_unvalidated():
    out = ev.evaluate_fair(hist(), {"riskmetrics": METHODS["riskmetrics"]}, horizon=5, n_origins=30, n_paths=200, tier="exploratory")
    assert out["status"]["validation_status"] == "unvalidated" and out["status"]["promotion_eligible"] is False
    assert out["models"] == ["riskmetrics"]


def test_identical_origins_information_set_and_negative_results_retained():
    h = hist(1500, 4)
    out = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "hull_white": METHODS["hull_white"]}, horizon=5, n_origins=40, n_paths=200, baselines=ev.default_baselines())
    L = out["loss"]
    assert L.shape == (40, 6) and np.isfinite(L).all()                      # one column per model, same origins for all
    assert out["origins"] == sorted(out["origins"]) and len(set(np.diff(out["origins"]))) == 1
    assert set(out["mean_crps"]) == set(out["models"]) and out["negative_results"].startswith("retained")
    assert out["status"]["promotion_eligible"] is False and out["status"]["validation_status"] != "benchmark_passed"
    again = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "hull_white": METHODS["hull_white"]}, horizon=5, n_origins=40, n_paths=200, baselines=ev.default_baselines())
    assert np.array_equal(L, again["loss"]) and out["identity"]["hash"] == again["identity"]["hash"]
    other = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"]}, horizon=5, n_origins=40, n_paths=200, baselines=ev.default_baselines(), seed=1)
    assert other["identity"]["hash"] != out["identity"]["hash"]


def test_protocol_does_not_let_a_model_see_the_future():
    """Rewrite everything after the last origin: no loss of an earlier origin changes except through the realised outcome (the same for all models), and the forecasts themselves are unchanged."""
    h = hist(1500, 5)
    cand = {"riskmetrics": METHODS["riskmetrics"]}
    a = ev.evaluate_fair(h, cand, horizon=5, n_origins=30, n_paths=200, baselines=ev.default_baselines(), seed=2)
    c = h.close.copy()
    last = a["origins"][-1]
    c[last + 6:] = c[last + 5] * 3.0                                         # beyond the last realised target
    b = ev.evaluate_fair(History(c, h.index), cand, horizon=5, n_origins=30, n_paths=200, baselines=ev.default_baselines(), seed=2)
    assert a["origins"] == b["origins"] and np.array_equal(a["loss"], b["loss"])


def test_report_sign_multiplicity_and_search_declaration():
    rng = np.random.default_rng(1)
    n = 300
    base = np.abs(rng.standard_normal(n)) + 1
    L = np.column_stack([base, base * 0.7 + 0.02 * rng.standard_normal(n), base + 0.05 * rng.standard_normal(n)])
    fair = {"models": ["random_walk", "better", "same"], "candidates": ["better", "same"], "loss": L, "horizon": 1, "identity": {"hash": "h"}, "status": {"x": 1}, "evidence_class": "synthetic"}
    r = comparison_report(fair, step=1, n_boot=199)
    by = {c["model"]: c for c in r["comparisons"]}
    assert by["better"]["dm_statistic"] < 0 and by["better"]["beats_benchmark_holm_5pct"] and not by["same"]["beats_benchmark_holm_5pct"]
    assert by["better"]["dm_p_holm"] >= by["better"]["dm_p_one_sided"]
    assert r["models_compared"] == 3 and r["search_size"] == 2 and r["evidence_hash"] == "h" and "better" in r["model_confidence_set"]["members"]
    assert "random_walk" not in r["model_confidence_set"]["members"]
    assert comparison_report(fair, step=1, n_boot=99, search_size=50)["search_size"] == 50
    with pytest.raises(dm.InferenceError):
        comparison_report(fair, step=1, search_size=1)
    with pytest.raises(dm.InferenceError):
        comparison_report(fair, benchmark="nope")


def test_report_handles_dead_models_and_dropped_rows():
    n = 100
    base = np.abs(np.random.default_rng(0).standard_normal(n)) + 1
    L = np.column_stack([base, base + 0.01, np.full(n, np.nan)])
    L[3, 1] = np.nan
    fair = {"models": ["random_walk", "a", "dead"], "candidates": ["a", "dead"], "loss": L, "horizon": 1, "identity": {"hash": "h"}, "status": {}, "evidence_class": "synthetic"}
    r = comparison_report(fair, step=1, n_boot=99)
    assert r["models_without_forecasts"] == ["dead"] and r["n_origins_dropped"] == 1 and r["models_compared"] == 2


def test_null_experiment_nominal_rejection_rate():
    """All models equal in expectation (iid positive losses): the family-wise rate of any Holm-adjusted rejection at 5 percent stays near or below nominal (Wilson 99.7 percent band), 300 replications."""
    R, rej = 300, 0
    for s in range(R):
        r = np.random.default_rng(s)
        base = np.abs(r.standard_normal(200)) + 1
        L = np.column_stack([base + 0.1 * r.standard_normal(200) for _ in range(4)])
        fair = {"models": ["random_walk", "a", "b", "c"], "candidates": ["a", "b", "c"], "loss": L, "horizon": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "synthetic"}
        rep = comparison_report(fair, step=1, n_boot=49)
        rej += any(c["dm_p_holm"] < 0.05 for c in rep["comparisons"])
    lo, hi = wilson(rej, R)
    assert lo <= 0.05 and hi < 0.15, (rej, lo, hi)


def test_power_when_a_model_is_truly_better():
    R, rej = 100, 0
    for s in range(R):
        r = np.random.default_rng(1000 + s)
        base = np.abs(r.standard_normal(200)) + 1
        L = np.column_stack([base, base * 0.9 + 0.1 * r.standard_normal(200)])
        fair = {"models": ["random_walk", "a"], "candidates": ["a"], "loss": L, "horizon": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "synthetic"}
        rej += comparison_report(fair, step=1, n_boot=49)["comparisons"][0]["beats_benchmark_holm_5pct"]
    assert rej / R > 0.8


def test_end_to_end_protocol_then_report():
    h = hist(1500, 8)
    fair = ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "garch": METHODS["garch"]}, horizon=5, n_origins=40, step=10, n_paths=200, baselines=ev.default_baselines())
    r = comparison_report(fair, step=10, n_boot=99)
    assert r["models_compared"] == 7 - 1 + 0 or r["models_compared"] >= 6
    assert all(np.isfinite(c["dm_p_one_sided"]) for c in r["comparisons"])
