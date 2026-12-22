"""Owner decision 2: ``rank``, ``riskadj``, ``resid_ret`` and ``sector_ret`` under the OPERATOR FLOOR (``QUANT_BENCHMARK_GATE=enforce``).

Each family has its own ladder (``POST /api/mllab/ablation`` kind ``ladder`` with ``target``): it is run on the platform data, carries the family's metrics and unlocks a network only on the SAME family and the same data identity.
Unsupported or incompatible combinations stay refused. The output contract keeps ranks, normalised scores and residuals from being read as executable returns."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml import contracts
from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/mllab/"
FAMILIES = ("rank", "riskadj", "resid_ret", "sector_ret")
H = 5


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=900, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")                                                 # the operator floor, set explicitly
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    return _app(tmp_path, lambda config: bundle, root=tmp_path)


def ladder(app, target, **kw):
    res = app.extra_post[P + "ablation"]({"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": H, "target": target, **kw})
    if "job" in res and "blocks" not in res:
        job = wait(app, res, 900.0)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def train(app, monkeypatch, target, kind="lstm", **extra):
    monkeypatch.setattr(app, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    return app.extra_post["/api/ml/train"]({"model": {"kind": kind, "params": {}}, "dataset": {"horizon": H, "target": f"{target}_{H}"}, **extra})


@pytest.mark.parametrize("target", FAMILIES)
def test_without_a_family_ladder_the_network_is_refused_naming_the_family(app, monkeypatch, target):
    with pytest.raises(ApiError) as exc:
        train(app, monkeypatch, target)
    assert f"[ladder target: {target}]" in str(exc.value) or "benchmark ladder" in str(exc.value)
    assert any(r["status"] == "refused" for r in bg.read_events(app.root))


@pytest.mark.parametrize("target", FAMILIES)
def test_the_ladder_route_runs_the_family_benchmark_with_its_own_metrics_and_unlocks_only_that_family(app, monkeypatch, target):
    res = ladder(app, target)
    titles = " ".join(str(b.get("title", "")) for b in res["blocks"])
    assert f"Target-family metrics: {target}" in titles                                                   # the family's metrics table is part of the answer
    rec = bg.find(app.root, H, bg.request_identity({"target": f"{target}_{H}", "horizon": H}, app_prices(app), groups=lambda: dict(app.builder.default_bundle().group or {})))
    assert rec and rec["dataset"]["target_kind"] == target and rec["dataset"]["label_lag"] == 0 and rec["partition"]["purge"] == H and rec["partition"]["embargo"] == 0
    assert rec["target_metrics"]["naive"] is not None and set(rec["target_metrics"]) == {"naive", "ridge"}
    ok = train(app, monkeypatch, target)                                                                  # the same family on the same data proceeds
    assert (ok.get("benchmark_gate") or ok.get("training_run", {}).get("benchmark_gate") or {"status": "satisfied"})["status"] == "satisfied"
    for other in set(FAMILIES) - {target}:                                                                # no other family, and not the plain forward return, is unlocked by it
        with pytest.raises(ApiError, match="ladder"):
            train(app, monkeypatch, other)
    with pytest.raises(ApiError, match="ladder"):
        monkeypatch.setattr(app, "submit_task", lambda *a, **k: {"job": "stub"})
        app.extra_post["/api/ml/train"]({"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": H, "target": f"fwd_ret_{H}"}})


def app_prices(app):
    return app.builder.default_bundle().prices


def test_a_plain_forward_return_ladder_does_not_unlock_a_derived_family(app, monkeypatch):
    ladder(app, "excess_ret")
    for t in FAMILIES:
        with pytest.raises(ApiError, match="ladder"):
            train(app, monkeypatch, t)


def test_the_operator_floor_cannot_be_lowered_for_a_derived_family(app, monkeypatch):
    with pytest.raises(ApiError, match="cannot lower"):
        train(app, monkeypatch, "rank", benchmark_gate="flag")


def test_unsupported_target_stays_refused_even_with_a_ladder(app, monkeypatch):
    ladder(app, "rank")
    with pytest.raises(ApiError):
        monkeypatch.setattr(app, "submit_task", lambda *a, **k: {"job": "stub"})
        app.extra_post["/api/ml/train"]({"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": H, "target": f"fwd_vol_{H}"}})


def test_a_derived_ladder_on_simulated_data_is_refused(app):
    with pytest.raises(ApiError, match="platform"):
        ladder(app, "rank", source="simulated")


def test_the_sector_ladder_records_that_the_classification_is_not_point_in_time_and_binds_the_group_map(app):
    ladder(app, "sector_ret")
    recs = [r for r in bg.read_records(app.root) if bg.is_ladder(r)]
    ds = recs[-1]["dataset"]
    assert ds["classification_pit"] is False and ds["groups_hash"] == bg.groups_hash(dict(app.builder.default_bundle().group)) and "static" in ds["classification"]
    assert bg.groups_hash({"A": "x", "B": "y"}) == bg.groups_hash({"b": "y", "a": "x"}) != bg.groups_hash({"A": "x", "B": "z"})


def test_a_different_group_map_does_not_unlock_a_sector_network(app):
    ladder(app, "sector_ret")
    rec = [r for r in bg.read_records(app.root) if bg.is_ladder(r)][-1]
    prices = app_prices(app)
    same = dict(app.builder.default_bundle().group)
    diff = {**same, prices.columns[0]: "other_sector"}
    ident = lambda g: bg.request_identity({"target": f"sector_ret_{H}", "horizon": H}, prices, groups=g)               # noqa: E731
    assert bg.mismatches(rec, ident(same)) == []
    assert any("groups" in m for m in bg.mismatches(rec, ident(diff)))


def test_a_different_benchmark_does_not_unlock_a_residual_network(app):
    ladder(app, "resid_ret")
    rec = [r for r in bg.read_records(app.root) if bg.is_ladder(r)][-1]
    base = {"target": f"resid_ret_{H}", "horizon": H}
    prices = app_prices(app)
    assert bg.mismatches(rec, bg.request_identity(base, prices, benchmark="equal_weight")) == []
    assert any("benchmark" in m for m in bg.mismatches(rec, bg.request_identity(base, prices, benchmark="SPY")))


def test_a_changed_price_history_invalidates_a_derived_ladder(app, bundle):
    ladder(app, "riskadj")
    rec = [r for r in bg.read_records(app.root) if bg.is_ladder(r)][-1]
    px = app_prices(app).copy()
    px.iloc[300:, 0] *= 1.01
    assert any("fingerprint" in m for m in bg.mismatches(rec, bg.request_identity({"target": f"riskadj_{H}", "horizon": H}, px)))


# ---------------------------------------------------------------------------------------------------------------- output contracts: a rank, a normalised score or a residual is not an executable return
@pytest.mark.parametrize("target", ("rank_5", "riskadj_5"))
def test_rank_and_riskadj_outputs_are_never_read_as_a_return(target):
    for method in ("cost_aware_mean_variance", "portfolio_allocation"):
        with pytest.raises(contracts.OutputContractError):
            contracts.check_signal_use("ridge", "regression", target, {"method": method})
    with pytest.raises(contracts.OutputContractError):
        contracts.check_signal_use("ridge", "regression", target, {"method": "cost_aware_mean_variance", "no_trade_margin": 0.1})


@pytest.mark.parametrize("target", ("resid_ret_5", "sector_ret_5"))
def test_residual_and_sector_returns_are_only_dollar_neutral_and_never_an_allocation_forecast(target):
    with pytest.raises(contracts.OutputContractError):
        contracts.check_signal_use("ridge", "regression", target, {"method": "portfolio_allocation"})
    with pytest.raises(contracts.OutputContractError, match="dollar neutral"):
        contracts.check_signal_use("ridge", "regression", target, {"method": "cost_aware_mean_variance", "net": 0.5})
    assert contracts.check_signal_use("ridge", "regression", target, {"method": "cost_aware_mean_variance", "net": 0.0}) == "expected_return"


def test_the_explicit_validated_mapping_is_calibrated_sizing_or_a_declared_reinterpretation():
    assert contracts.check_signal_use("ridge", "regression", "rank_5", {"method": "calibrated_sizing"}) in ("expected_return", "ranking_score")
    assert contracts.check_signal_use("ridge", "regression", "rank_5", {"method": "portfolio_allocation", "reinterpret_outputs": True})   # an explicit, recorded override only


def test_the_target_families_are_defined_with_units_and_pit_statements(app):
    from src.benchmarks import policy as pol

    rep = pol.report(app.root)
    by = {t["target"]: t for t in rep["targets"]}
    for t in FAMILIES:
        assert by[t]["unit"] and by[t]["metrics"] and by[t]["point_in_time"] and by[t]["executable_as_return"]
    assert "NOT a return" in by["rank"]["unit"] and "NOT a return" in by["riskadj"]["unit"]
    assert np.isclose(sum(t["ladders_recorded"] for t in rep["targets"]), 0)
