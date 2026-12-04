"""INDEPENDENT adversarial verification of the 13 /api/network/* routes: garbage input must end in ApiError (HTTP 400) and never in another exception (HTTP 500); strict validation; caps; JSON without NaN;
provenance labels; protected segments and the NVDA/MU holdout are not read; reproducibility; point-in-time audit endpoint not vacuous; behaviour of time at the caps is measured in ``scratchpad`` and summarised in the report.
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
P = "/api/network/"
ROUTES = ["residuals", "graph", "dynamic", "leadlag", "asynchronous", "cointegration", "signals", "compare", "recovery", "similarity", "gnn", "audit"]
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vnet_api")
    bundle = make_bundle(n_assets=10, n=1500, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    out = app.extra_post[P + name](body)
    json.dumps(out, allow_nan=False)                                                          # the server refuses NaN / Infinity: a payload carrying one would be a 500
    return out


def test_every_route_is_registered_and_catalog_is_a_json_safe_get(app):
    assert set(app.extra_post) >= {P + r for r in ROUTES}
    c = app.extra_get[P + "catalog"]({})
    json.dumps(c, allow_nan=False)
    assert len(c["strategies"]) == 13 and c["limits"]["rows"] == 4000


GARBAGE = [None, [], "x", 3, [1, 2], {"n_obs": "abc"}, {"n_obs": True}, {"n_obs": -5}, {"n_obs": 1e12}, {"n_obs": float("nan")}, {"n_obs": float("inf")}, {"n_obs": [250]}, {"n_obs": {"a": 1}},
           {"source": 5}, {"source": "nope"}, {"source": ["simulated"]}, {"source": "user"}, {"source": "user", "returns": "abc"}, {"source": "user", "returns": [[1, 2], [3]]}, {"source": "user", "returns": [[1.0] * 8] * 100},
           {"source": "user", "returns": [["a"] * 8] * 120}, {"source": "user", "returns": [[None] * 8] * 120}, {"source": "user", "returns": [[float("nan")] * 8] * 120}, {"source": "user", "returns": [[1e308] * 8] * 120},
           {"source": "platform", "tickers": "SPY"}, {"source": "platform", "tickers": [["x"]]}, {"source": "platform", "tickers": [None, 1]}, {"source": "platform", "factor_tickers": "x"}, {"source": "platform", "tickers": ["ZZZZ"] * 10},
           {"type": ["a"]}, {"type": {"a": 1}}, {"as_of": "not a date"}, {"as_of": [1]}, {"as_of": {"x": 1}}, {"as_of": 10 ** 9}, {"as_of": -10 ** 9}, {"seed": -1}, {"seed": 1.5}, {"seed": "7"},
           {"strategies": "all"}, {"strategies": []}, {"strategies": [1]}, {"strategies": ["nope"]}, {"strategies": {"a": 1}}, {"models": "mlp"}, {"models": [None]}, {"kind": 7}, {"kind": "labels", "source": "user", "levels": [1]},
           {"kind": "labels", "source": "user", "levels": {"a": 5}}, {"kind": "labels", "source": "user", "levels": {"a": {"x": [1]}}}, {"kind": "fundamental", "source": "user", "table": {"a": 5}}, {"kind": "fundamental", "source": "user", "table": {"a": {"m": "x"}}},
           {"kind": "supply_chain", "relations": "x"}, {"kind": "supply_chain", "relations": [1, 2]}, {"kind": "supply_chain", "relations": [{"source": "a"}]}, {"kind": "supply_chain", "relations": [{"source": "a", "target": "b", "disclosed_at": "garbage"}]},
           {"kind": "supply_chain", "relations": {}}, {"construction": 5}, {"cut": "x"}, {"cut": 0.99}, {"residual_model": "ts", "ts_window": 10 ** 6}, {"residual_model": "pca", "pca_k": [3]}, {"residual_model": "pca", "pca_k": "x"},
           {"residual_model": "ts", "estimator": 7}, {"audit": "maybe"}, {"audit": 1}, {"q": "x"}, {"q": 5}, {"fdr": "x"}, {"theta": "x"}, {"rho": 2}, {"n_ticks": 1e9}, {"window": 5}, {"max_lag": 100}, {"p": 0}, {"method": "x"}, {"johansen": "x"},
           {"include_gbm": "x"}, {"signal_lag": 9}, {"cost_bps": -1}, {"network_residuals": "x"}, {"unknown_key": 1}]


@pytest.mark.parametrize("route", ROUTES)
def test_garbage_bodies_never_cause_a_server_error_only_a_validation_error(app, route):
    """Each of ~90 hostile bodies must either succeed with strictly-JSON output or raise ApiError; any other exception is a 500."""
    bad = []
    for body in GARBAGE:
        try:
            out = app.extra_post[P + route](body)
            json.dumps(out, allow_nan=False)
        except ApiError:
            pass
        except Exception as error:                                                            # noqa: BLE001
            bad.append((repr(body)[:90], f"{type(error).__name__}: {str(error)[:80]}"))
    assert not bad, bad


NULL_ROUTES = ["residuals", "graph", "dynamic", "leadlag", "cointegration", "signals", "compare", "recovery", "audit"]


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): an explicit JSON null for a numeric setting ({\"n_obs\": null}) makes _num return None, which the route then compares with an int: TypeError, i.e. HTTP 500, on residuals, graph, dynamic, leadlag, cointegration, signals, compare, recovery, audit")
@pytest.mark.parametrize("route", NULL_ROUTES)
def test_null_for_a_numeric_setting_is_a_validation_error_not_a_server_error(app, route):
    try:
        app.extra_post[P + route]({"n_obs": None})
    except ApiError:
        return
    except Exception as error:                                                                # noqa: BLE001
        pytest.fail(f"{type(error).__name__}: {error}")


@pytest.mark.xfail(strict=True, reason="DEFECT (low): /api/network/signals with a list or object for 'asset' raises TypeError (unhashable) -> HTTP 500 instead of a validation error")
@pytest.mark.parametrize("asset", [[], {"a": 1}])
def test_signals_asset_of_unhashable_type_is_a_validation_error(app, asset):
    try:
        app.extra_post[P + "signals"]({"source": "simulated", "n_obs": 500, "n_assets": 8, "ts_window": 120, "asset": asset})
    except ApiError:
        return
    except Exception as error:                                                                # noqa: BLE001
        pytest.fail(f"{type(error).__name__}: {error}")


def test_unknown_settings_are_refused_with_the_names_the_route_accepts(app):
    for r in ROUTES:
        with pytest.raises(ApiError, match="no setting"):
            app.extra_post[P + r]({"definitely_not_a_setting": 1})


def test_caps_are_enforced_before_any_heavy_work_is_done(app):
    import time

    t = time.time()
    for r, b in [("residuals", {"n_obs": 4001}), ("residuals", {"n_assets": 31}), ("graph", {"window": 1501}), ("dynamic", {"step": 0}), ("compare", {"n_obs": 4000, "n_assets": 20, "n_boot": 1001}),
                 ("compare", {"n_obs": 4000, "n_assets": 20}), ("gnn", {"epochs": 151}), ("gnn", {"n_dates": 901}), ("recovery", {"n_rep": 26}), ("asynchronous", {"n_fine": 40001}), ("cointegration", {"n_assets": 21, "source": "simulated"}),
                 ("similarity", {"kind": "fundamental", "n_assets": 61}), ("leadlag", {"n_assets": 21, "source": "simulated"})]:
        with pytest.raises(ApiError):
            app.extra_post[P + r](b)
    assert time.time() - t < 5.0


def test_dynamic_graph_count_cap_is_enforced(app):
    with pytest.raises(ApiError, match="graphs requested"):
        post(app, "dynamic", {"source": "simulated", "n_obs": 4000, "n_assets": 8, "type": "partial_ols", "window": 40, "step": 5})


@pytest.mark.xfail(strict=True, reason="DEFECT (low): integer settings given as non-integer numbers are silently truncated (n_assets 12.9 -> 12, seed 1.5 -> 1) instead of refused; numeric strings are accepted too (as in the reference sequential API)")
def test_non_integer_values_for_integer_settings_are_refused(app):
    with pytest.raises(ApiError):
        post(app, "residuals", {"source": "simulated", "n_obs": 400, "n_assets": 12.9, "ts_window": 100})


def test_boolean_is_not_a_number_and_booleans_are_strict(app):
    with pytest.raises(ApiError):
        post(app, "residuals", {"source": "simulated", "n_obs": True})
    with pytest.raises(ApiError):
        post(app, "residuals", {"source": "simulated", "audit": 1})
    with pytest.raises(ApiError):
        post(app, "residuals", {"source": "simulated", "audit": "maybe"})


def test_provenance_labels_and_sources_are_correct_on_every_data_route(app):
    sim = post(app, "residuals", {"source": "simulated", "n_obs": 500, "n_assets": 8, "ts_window": 120})
    assert sim["source"] == "simulated" and sim["data_kind"] == "synthetic" and "SIMULATED" in sim["source_description"]
    plat = post(app, "graph", {"source": "platform", "tickers": [f"A{i:02d}" for i in range(8)], "rows": 600, "window": 120, "ts_window": 150})
    assert plat["source"] == "platform" and plat["data_kind"] == "historical"
    rows = np.random.default_rng(0).normal(0, 0.01, (300, 8)).tolist()
    usr = post(app, "graph", {"source": "user", "returns": rows, "window": 120, "ts_window": 120})
    assert usr["source"] == "user_file" and usr["data_kind"] == "user-supplied" and "placeholders" in usr["source_description"]
    for r, b in (("recovery", {"n_rep": 3, "n_obs": 300, "n_assets": 6}), ("gnn", {"n_dates": 200, "epochs": 10, "models": ["mlp"]}), ("asynchronous", {"n_rep": 1, "n_ticks": 300, "n_fine": 5000})):
        o = post(app, r, b)
        assert o["source"] == "simulated" and o["data_kind"] == "synthetic"
        assert any("ynthetic" in w or "SIMULATED" in w for w in o["warnings"] + o["notes"])


def test_supply_chain_is_reported_blocked_with_the_data_requirement_and_nothing_is_fabricated(app):
    out = post(app, "similarity", {"kind": "supply_chain"})
    assert out["blocked"] is True and "customer-supplier" in out["requirement"] and "edges" not in out
    ok = post(app, "similarity", {"kind": "supply_chain", "relations": [{"source": "A", "target": "B", "disclosed_at": "2021-01-05"}, {"source": "B", "target": "C", "disclosed_at": "2022-01-05"}]})
    assert ok["blocked"] is False and ok["n_edges"] == 2                                       # evaluated at the latest disclosure date: both relations known
    fund = post(app, "similarity", {"kind": "fundamental", "source": "simulated", "n_assets": 30, "clusters": 3, "k": 4})
    assert "SIMULATED" in fund["source_description"] and fund["planted_cluster_precision"] > 0.9


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium): supply-chain relations where only SOME rows carry the optional 'weight' get NaN weights (missing values are not defaulted to 1), which then fails inside the centrality eigen-solver and is reported as an ApiError 'Eigenvalues did not converge'")
def test_supply_chain_relations_with_the_optional_weight_missing_on_some_rows(app):
    out = post(app, "similarity", {"kind": "supply_chain", "relations": [{"source": "A", "target": "B", "disclosed_at": "2021-01-05", "weight": 2.0}, {"source": "B", "target": "C", "disclosed_at": "2022-01-05"}]})
    assert out["n_edges"] == 2


def test_the_audit_endpoint_passes_a_sound_construction_and_the_other_endpoints_are_point_in_time(app):
    for c in ("residuals", "correlation_graph", "partial_graph", "relative_value", "ou_scores"):
        out = post(app, "audit", {"source": "simulated", "n_obs": 700, "n_assets": 8, "construction": c, "window": 80, "ts_window": 120})
        assert out["audit"]["passed"] is True and out["audit"]["rewrite_effective"] is True and out["audit"]["n_compared"] > 100, (c, out["audit"])


def test_signals_as_of_does_not_use_later_rows_a_response_at_t_equals_the_response_on_truncated_data(app):
    """The numbers reported for as_of = d must be the same whether the rows after d exist or not (here: n_obs differs, same seed prefix is NOT guaranteed, so use user-supplied returns)."""
    rng = np.random.default_rng(4)
    base = rng.normal(0, 0.01, (700, 8))
    base[:, 1] += 0.5 * base[:, 0]
    day = str(__import__("pandas").bdate_range("2000-01-03", periods=700)[449].date())
    full = post(app, "signals", {"source": "user", "returns": base.tolist(), "residual_model": "ts", "ts_window": 120, "window": 100, "as_of": day, "history": 60})
    trunc = post(app, "signals", {"source": "user", "returns": base[:450].tolist(), "residual_model": "ts", "ts_window": 120, "window": 100, "history": 60})
    assert full["table"] == trunc["table"] and full["as_of"] == trunc["as_of"]


def test_residual_endpoint_reports_the_first_valid_date_and_never_a_residual_before_the_window(app):
    out = post(app, "residuals", {"source": "simulated", "n_obs": 600, "n_assets": 8, "ts_window": 150})
    assert out["n_residual_rows"] == 600 - 150


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium): /api/network/gnn with a fixed seed is not reproducible (test R^2 0.495 vs 0.491 for two identical requests): the model is built before the seed is applied, so the initial weights depend on the global torch state")
def test_gnn_endpoint_with_a_fixed_seed_is_reproducible(app):
    import torch

    body = {"n_dates": 250, "n_assets": 8, "epochs": 12, "models": ["gcn"], "seed": 3}
    torch.manual_seed(1)
    a = post(app, "gnn", body)
    torch.manual_seed(2)
    b = post(app, "gnn", body)
    assert a["rows"][0]["test_r2"] == b["rows"][0]["test_r2"]


# ---------------------------------------------------------------------------------------------------------------------------- protected segments / holdout
def test_the_network_code_never_reads_saved_experiments_or_protected_segments_or_the_holdout():
    files = [*(ROOT / "src" / "network").glob("*.py"), ROOT / "src" / "webapp" / "network_api.py", ROOT / "src" / "webapp" / "static" / "network_lab.js", ROOT / "scripts" / "run_network_illustration.py"]
    pattern = re.compile(r"(?i:holdout_plan|evaluation_plan|forward_segment|protected|read_test|experiment_store|open_test|\.test_segment)|NVDA|\bMU\b")
    hits = []
    for f in files:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if pattern.search(line):
                hits.append((f.name, n, line.strip()[:110]))
    # mentions in docstrings that DISCLAIM reading are allowed; any code use is not
    code_hits = [h for h in hits if not any(w in h[2].lower() for w in ("never", "not read", "not touched", "are not", "untouched", "no holdout", "protected test", "nvda/mu holdout", "holdout is not"))]
    assert not code_hits, code_hits


def test_platform_source_reads_only_the_bundled_prices_not_experiment_state(app):
    import src.webapp.network_api as na

    src = Path(na.__file__).read_text()
    allowed = {"default_bundle", "prices", "volume", "group", "asset_class", "assets"}
    used = set(re.findall(r"self\.app\.(\w+)", src)) | set(re.findall(r"self\._bundle\(\)\.(\w+)", src))
    assert used <= {"builder", "prices"}, used                                                  # the application object is touched only through its universe builder (bundled prices / volumes / labels)
    # the platform data seen by the route are exactly the bundle's prices (no holdout filter needed because experiments are not read)
    out = post(app, "graph", {"source": "platform", "tickers": [f"A{i:02d}" for i in range(8)], "rows": 500, "window": 100, "ts_window": 150})
    assert out["window_end"] == str(app.builder.default_bundle().prices.index[-1].date())


def test_the_bundled_universe_does_not_contain_the_holdout_names_and_the_catalog_lists_only_bundle_tickers(app):
    from src.utils.config import load_config

    c = app.extra_get[P + "catalog"]({})
    assert not ({"NVDA", "MU"} & set(c["platform_tickers"]))
    real = {a["ticker"] for a in load_config().universe["assets"]}                                # the platform's own configured universe (15 ETFs), which the platform source reads from
    assert len(real) == 15 and not ({"NVDA", "MU"} & real)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): an integer as_of means a different row on different routes: on /graph it indexes the residual frame, on /signals it indexes the frame AFTER the leading all-NaN residual rows were dropped (so as_of=449 is date index[449 + ts_window] there); dates are unambiguous")
def test_integer_as_of_denotes_the_same_row_on_graph_and_signals(app):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.01, (700, 8)).tolist()
    common = {"source": "user", "returns": x, "residual_model": "ts", "ts_window": 120, "window": 100}
    g = post(app, "graph", {**common, "type": "correlation", "as_of": 449})
    s = post(app, "signals", {**common, "as_of": 449, "history": 60})
    assert g["window_end"] == s["as_of"]


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): requests inside the documented caps are answered synchronously but take far longer than a few seconds (measured alone on 1 CPU: residuals 4000x30 with the audit 14 s; ts or cross-sectional residuals with step 1 76-79 s; filtered TVGL at 80 blocks 78 s; strategy_scores audit at 4000x30 > 90 s; compare at the row budget 15-32 s; recovery glasso_stable 10-18 s). The brief: anything longer must be a job")
def test_a_request_at_the_documented_caps_answers_in_seconds_or_is_a_job(app):
    import time

    t = time.time()
    out = app.extra_post[P + "residuals"]({"source": "simulated", "n_obs": 4000, "n_assets": 30, "residual_model": "ts", "audit": True})
    assert "job" in out or time.time() - t < 8.0, time.time() - t
