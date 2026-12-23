"""Selection-leakage test (P28.8.04, P0), simulation harness (P28.8.03) and the programme adapter (P26.00.04)."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation import inference_adapter as ia
from src.validation import inference_studies as stud
from src.validation import selection_leakage as sl
from src.validation import simulation_harness as sh
from src.validation.dm_tests import InferenceError


def _data(seed=0, n=240, p=8):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, 0.4 * X[:, 0] + rng.standard_normal(n)


@pytest.mark.parametrize("seed", range(5))
def test_clean_pipelines_pass_and_planted_leaks_are_detected(seed):
    X, y = _data(seed)
    for name, expect in (("clean_screen", "passed"), ("clean_tuning", "passed"), ("leaky_screen", "leak_detected"), ("leaky_tuning", "leak_detected")):
        r = sl.selection_leakage_test(sl.CONTROLS[name], X, y, 160, seed=seed)
        assert r["status"] == expect, (name, r)
        assert r["passed"] == (expect == "passed")


def test_the_scramble_changes_only_rows_after_the_training_end_and_really_moves_them():
    X, y = _data(1)
    X2, y2 = sl.scramble_rows(X, y, 160, 0)
    assert np.array_equal(X[:160], X2[:160]) and np.array_equal(y[:160], y2[:160])
    assert not np.allclose(X[160:], X2[160:]) and not np.allclose(y[160:], y2[160:])


def test_a_pipeline_that_ignores_its_data_or_is_random_is_inconclusive_not_a_pass():
    X, y = _data(2)
    assert sl.selection_leakage_test(lambda X, y, n: {"selected": [0]}, X, y, 160)["status"] == "inconclusive"
    rng = np.random.default_rng()
    assert sl.selection_leakage_test(lambda X, y, n: {"selected": [int(rng.integers(0, 1000))]}, X, y, 160)["status"] == "inconclusive"


def test_future_labels_alone_leak_is_detected():
    X, y = _data(3)
    r = sl.selection_leakage_test(lambda X, y, n: {"selected": [int(np.argmax(np.abs(X.T @ y)))], "settings": {"m": float(y.mean())}}, X, y, 160)     # whole-sample label mean
    assert r["status"] == "leak_detected"


def test_leakage_refusals():
    X, y = _data(4)
    for kw in (dict(n_train=3), dict(n_train=238), dict(n_train=True), dict(n_train=-1), dict(n_train=1.5), dict(n_scrambles=0), dict(n_scrambles=True), dict(seed=-1)):
        with pytest.raises(ValueError):
            sl.selection_leakage_test(sl.clean_screen, X, y, **{"n_train": 160, **kw})
    with pytest.raises(InferenceError):
        sl.selection_leakage_test(sl.clean_screen, np.full((50, 2), np.nan), np.zeros(50), 30)
    with pytest.raises(InferenceError):
        sl.selection_leakage_test(sl.clean_screen, X, y[:-1], 160)


# ---------------------------------------------------------------------------------------------------------- harness
def _toy(rng, p):
    x = rng.standard_normal(30)
    return {"hit": bool(x.mean() > p), "value": float(x.std()), "none": None}


def test_harness_is_deterministic_and_independent_of_the_number_of_workers():
    a = sh.run_study("t", _toy, 60, seed=5, n_jobs=1, params={"p": 0.0})
    b = sh.run_study("t", _toy, 60, seed=5, n_jobs=2, params={"p": 0.0})
    for k in ("results", "n_reps", "seed"):
        assert a[k] == b[k]
    assert a["results"] == sh.run_study("t", _toy, 60, seed=5, params={"p": 0.0})["results"]
    assert a["results"] != sh.run_study("t", _toy, 60, seed=6, params={"p": 0.0})["results"]


def test_harness_reports_monte_carlo_error_wilson_and_missing():
    r = sh.run_study("t", _toy, 200, seed=1, params={"p": 0.0})["results"]
    h = r["hit"]
    assert h["kind"] == "rate" and h["mc_se"] == pytest.approx(np.sqrt(h["rate"] * (1 - h["rate"]) / 200)) and h["wilson95"][0] < h["rate"] < h["wilson95"][1]
    assert r["value"]["kind"] == "mean" and r["value"]["mc_se"] > 0 and "none" not in r
    assert "synthetic" in sh.LABEL


def test_harness_refusals():
    for kw in (dict(n_reps=0), dict(n_reps=True), dict(n_reps=-1), dict(n_reps=2.5), dict(n_reps=float("nan")), dict(n_reps=10, n_jobs=0), dict(n_reps=10, n_jobs=99), dict(n_reps=10, n_jobs=True), dict(n_reps=10, seed=-1)):
        with pytest.raises(ValueError):
            sh.run_study("t", _toy, params={"p": 0}, **kw)


def test_studies_run_and_leave_the_expected_sign_at_tiny_scale():
    r = sh.run_study("dm", stud.dm_size_task, 50, 1, params={"h": 4, "n": 100})["results"]
    assert 0.0 <= r["reject_dm_hln"]["rate"] <= 0.3
    g = sh.run_study("gw", stud.gw_task, 60, 1, params={"n": 250, "delta": 0.4})["results"]
    assert g["reject_gw_conditional"]["rate"] > 0.9 and g["reject_dm"]["rate"] < 0.3


# ---------------------------------------------------------------------------------------------------------- adapter (P26.00.04)
def _ar1(n, rho, seed):
    e = np.random.default_rng(seed).standard_normal(n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


def test_adapter_hac_interval_widens_over_the_naive_one_on_ar1_and_refuses_iid_there():
    x = _ar1(500, 0.5, 1)
    r = ia.series_interval(x, "mean", "hac")
    naive = 2 * 1.96 * x.std(ddof=1) / np.sqrt(500)
    assert r["upper"] - r["lower"] > naive and r["lag"] >= 1
    with pytest.raises(InferenceError):
        ia.series_interval(x, "mean", "iid")
    with pytest.raises(InferenceError):
        ia.series_interval(x, "sharpe", "hac")
    with pytest.raises(InferenceError):
        ia.series_interval(np.ones(50), "mean", "hac")


def test_adapter_forecast_comparison_requires_a_stated_horizon():
    a, b = np.random.default_rng(0).standard_normal((2, 60)) ** 2
    with pytest.raises(TypeError):
        ia.forecast_comparison(a, b)
    for bad in (True, 1.5, "3"):
        with pytest.raises((InferenceError, ValueError)):
            ia.forecast_comparison(a, b, bad)
    assert ia.forecast_comparison(a, b, 3)["horizon"] == 3


def test_ar1_phi_half_iid_interval_undercovers_and_hac_is_closer(tmp_path):
    """The P26.00.04 criterion in miniature (the full table is in the report): iid t interval undercovers at phi = 0.5, HAC covers closer to nominal."""
    r = sh.run_study("m", stud.mean_interval_task, 300, 3, params={"n": 250, "rho": 0.5, "n_boot": 99})["results"]
    assert r["iid_t.covered"]["rate"] < 0.93 and r["hac.covered"]["rate"] > r["iid_t.covered"]["rate"]


# ---------------------------------------------------------------------------------------------------------- the report and the docs
def test_docs_tables_are_rendered_from_the_saved_report_not_typed():
    import json
    from pathlib import Path

    from scripts import run_inference_simulations as rsim

    root = Path(__file__).resolve().parents[1]
    rep = json.loads((root / "reports" / "phase2_inference_simulations.json").read_text(encoding="utf-8"))
    text = rsim.DOC.read_text(encoding="utf-8")
    a, b = text.index(rsim.BEGIN) + len(rsim.BEGIN), text.index(rsim.END)
    assert text[a:b].strip() == rsim.render_markdown(rep).strip(), "run: python scripts/run_inference_simulations.py --write-docs"
    assert rep["label"].startswith("simulation recovery under assumed generator") and all("runtime_seconds" in s for s in rep["studies"].values())


def test_the_report_carries_monte_carlo_errors_and_the_negative_control_visibly_fails():
    import json
    from pathlib import Path

    rep = json.loads((Path(__file__).resolve().parents[1] / "reports" / "phase2_inference_simulations.json").read_text(encoding="utf-8"))
    cells = rep["studies"]["bootstrap_coverage_ar1"]["cells"]
    hi = next(c for c in cells.values() if c["params"] == {"n": 500, "rho": 0.9})["results"]
    assert all("mc_se" in v for v in hi.values() if v.get("kind") == "rate")
    iid, stat = hi["iid.mean.covered"], hi["stationary.mean.covered"]
    assert iid["rate"] < 0.6 < stat["rate"] and iid["wilson95"][1] < stat["wilson95"][0]         # the i.i.d. bootstrap visibly fails on dependent data; blocks are clearly better (still below nominal)
