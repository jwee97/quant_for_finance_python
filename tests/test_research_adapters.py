"""The adapters from real platform objects to the research contracts: each is built from an object the platform produced (an ML dataset, point-in-time rows, a prediction panel, a portfolio solve, an execution result,
a registered experiment), validated, round-trips through the API's builder, and uses nothing after ``as_of`` (rewrite-the-future: the hash is bit-identical)."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest

from src.ml import config as mc, datasets as ds, execution as ex, realism as rz
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from src.research import adapters as ad
from src.research import contracts as C
from src.research import integrity as it
from src.webapp.datacontracts_api import build_contract
from tests.ml_helpers import make_bundle

warnings.filterwarnings("ignore")


def round_trip(obj):
    d = C.to_dict(obj)
    again = build_contract(type(obj).__name__, d)
    assert C.to_dict(again) == d, type(obj).__name__
    return again


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(6, 520)


@pytest.fixture(scope="module")
def dataset(bundle):
    cfg = mc.experiment_config({"dataset": {"feature_groups": ["price", "momentum", "volatility", "macro"], "target": "fwd_ret_5", "horizon": 5}}, defaults=mc.DEFAULTS)
    return ds.build_dataset(bundle, cfg["dataset"], "adapt", ["fwd_ret_1"], {"source": "simulated"}), cfg


def test_dataset_snapshot_and_feature_set_are_valid_and_round_trip(dataset):
    d, _ = dataset
    t = d.dates[320]
    snap, fs = ad.dataset_contracts(d, t, source="simulated")
    assert snap.provenance.observed_through == t and snap.provenance.available_through == t and set(snap.universe) == set(d.assets) and set(snap.fields) == set(d.features)
    assert all(pd.Timestamp(v) <= t for v in fs.known_at.values()) and fs.snapshot_id == snap.snapshot_id and fs.leakage_checked is False
    assert snap.quality["labels_excluded_as_not_yet_available"] == (d.lag + d.horizon) * len(d.assets)          # the labels of the last lag+horizon days are not available yet
    round_trip(snap)
    round_trip(fs)


def test_rewriting_the_future_leaves_the_snapshot_hash_bit_identical(dataset):
    d, _ = dataset
    t = d.dates[320]
    base, _ = ad.dataset_contracts(d, t, source="simulated")
    mutated = copy.deepcopy(d)
    lvl = mutated.X.index.get_level_values(0)
    mutated.X.loc[lvl > t] = mutated.X.loc[lvl > t] * 7.0 + 1.0
    mutated.Y.loc[mutated.Y.index.get_level_values(0) > t] = 123.0
    mutated.prices.loc[mutated.prices.index > t] = 1.0
    mutated.returns.loc[mutated.returns.index > t] = 0.5
    again, _ = ad.dataset_contracts(mutated, t, source="simulated")
    assert again.provenance.content_hash == base.provenance.content_hash
    past = copy.deepcopy(d)
    past.prices.iloc[100, 0] *= 1.0000001                                                                       # one past price moved by 1e-7
    assert ad.dataset_contracts(past, t, source="simulated")[0].provenance.content_hash != base.provenance.content_hash
    later, _ = ad.dataset_contracts(d, d.dates[400], source="simulated")                                         # a later as-of has a different snapshot
    assert later.provenance.content_hash != base.provenance.content_hash


def test_a_label_enters_the_snapshot_only_once_its_end_day_has_closed(dataset):
    d, _ = dataset
    t = d.dates[320]
    li = d.label_intervals()
    ok = li.index[(li["label_available_at"].notna()) & (li["label_available_at"] <= t)]
    assert ok.max() == d.dates[320 - d.lag - d.horizon]
    with pytest.raises(ad.AdapterError):
        ad.dataset_contracts(d, d.dates[0] - pd.Timedelta(days=30))


def test_the_real_dataset_builder_passes_the_truncation_test_on_its_features(bundle, dataset):
    """Features built from the bundle cut at t equal the features at t built from the full bundle (the platform's own builder, real code): the adapter may then set leakage_checked."""
    d, cfg = dataset
    cut = d.dates[330]
    from src.ml.datasets import _slice_bundle

    short = ds.build_dataset(_slice_bundle(bundle, slice(None, cut)), cfg["dataset"], "cut", ["fwd_ret_1"], {"source": "simulated"})
    lvl = d.X.index.get_level_values(0)
    full = d.X[lvl <= cut]
    part = short.X[short.X.index.get_level_values(0) <= cut]
    assert part.index.equals(full.index) or len(part) == len(full)
    a, b = part.to_numpy(float), full.to_numpy(float)
    same = (np.isnan(a) & np.isnan(b)) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= 1e-9 * (1 + np.abs(np.nan_to_num(b))))
    assert same.all()
    _, fs = ad.dataset_contracts(d, cut, leakage_checked=bool(same.all()), source="simulated")
    assert fs.leakage_checked is True


def test_pit_frame_snapshot_drops_future_rows_and_refuses_rows_without_availability():
    f = pd.DataFrame({"security_id": [1, 1, 2], "metric_code": ["eps"] * 3, "value": [1.0, 2.0, 3.0], "period_end": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-03-31"]),
                      "available_at": pd.to_datetime(["2020-05-01", "2020-08-01", "2020-05-20"])})
    snap, rep = ad.pit_frame_snapshot(f, "2020-06-15", "eps", entity_col="security_id", observed_col="period_end", value_cols=("value",))
    assert rep["dropped_future_rows"] == 1 and rep["rows"] == 2 and snap.provenance.available_through == pd.Timestamp("2020-05-20") and snap.provenance.observed_through <= snap.provenance.available_through
    round_trip(snap)
    g = f.copy()
    g.loc[1, "value"] = -99.0                                                                                     # rewrite a value that becomes public after as_of
    assert ad.pit_frame_snapshot(g, "2020-06-15", "eps", entity_col="security_id", observed_col="period_end", value_cols=("value",))[1]["sha256"] == rep["sha256"]
    with pytest.raises(ad.AdapterError, match="availab"):
        ad.pit_frame_snapshot(f.drop(columns="available_at"), "2020-06-15", "eps")
    h = f.copy()
    h.loc[0, "available_at"] = pd.NaT
    with pytest.raises(ad.AdapterError, match="availability"):
        ad.pit_frame_snapshot(h, "2020-06-15", "eps")
    with pytest.raises(ad.AdapterError, match="public"):
        ad.pit_frame_snapshot(f, "2019-01-01", "eps")


def test_the_fundamentals_point_in_time_store_output_becomes_a_snapshot(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from src.fundamentals import pitstore as ps

    rows = pd.DataFrame({c: [None] * 3 for c in ps.COLUMNS})
    rows["security_id"], rows["ticker"], rows["fiscal_year"], rows["fiscal_period"] = [1, 1, 1], ["X"] * 3, [2019, 2019, 2020], ["FY", "FY", "FY"]
    rows["provider"], rows["vintage"], rows["metric_code"], rows["value"] = ["p"] * 3, [0, 1, 0], ["EPS"] * 3, [1.0, 1.2, 2.0]
    rows["period_end"] = pd.to_datetime(["2019-12-31", "2019-12-31", "2020-12-31"])
    rows["available_at"] = pd.to_datetime(["2020-02-20", "2020-09-01", "2021-02-20"])
    rows["country"] = "US"
    fy = rows[rows["metric_code"] == "EPS"]
    snap, rep = ad.pit_frame_snapshot(fy, "2020-06-01", "fundamentals", entity_col="security_id", observed_col="period_end", value_cols=("value",))
    assert rep["rows"] == 1 and rep["dropped_future_rows"] == 2                                                   # the 2019 restatement (Sept 2020) and FY2020 are not public in June 2020
    round_trip(snap)


def test_macro_vintages_show_the_value_public_at_the_time_and_hide_later_revisions():
    rec = pd.DataFrame({"reference_date": pd.to_datetime(["2020-03-31", "2020-03-31", "2020-06-30"]), "value": [2.0, 2.6, 3.0], "available_at": pd.to_datetime(["2020-04-30", "2020-06-25", "2020-07-30"]), "vintage": [0, 1, 0]})
    s1, u1 = ad.vintage_snapshot(rec, "2020-05-15", "gdp")
    s2, u2 = ad.vintage_snapshot(rec, "2020-07-01", "gdp")
    s3, u3 = ad.vintage_snapshot(rec, "2020-08-15", "gdp")
    assert u1["value"].tolist() == [2.0] and u2["value"].tolist() == [2.6] and u3["value"].tolist() == [2.6, 3.0]
    assert len({s1.provenance.content_hash, s2.provenance.content_hash, s3.provenance.content_hash}) == 3
    round_trip(s2)
    with pytest.raises(ad.AdapterError):
        ad.vintage_snapshot(rec.drop(columns="available_at"), "2020-05-15", "gdp")


NOTES = ("test fixture: score of a random panel",)


# RETIRED (S14.0.27 round 8): it passes a zone-less clock time as as_of, which the round-19 clock gate refuses; replacement in tests/test_s14027_forward_clock_order.py
@pytest.mark.skip(reason="RETIRED: it passes a zone-less clock time as as_of, which the round-19 clock gate refuses; see tests/test_s14027_forward_clock_order.py")
def test_signals_become_forecasts_with_horizon_provenance_and_uncertainty_status(dataset):
    d, _ = dataset
    panel = pd.DataFrame(np.random.default_rng(0).standard_normal((50, 4)), index=pd.bdate_range("2021-01-04", periods=50), columns=list("ABCD"))
    panel.iloc[-1, 2] = np.nan
    prov = C.Provenance(source="simulated", label="signal")
    fc = ad.forecasts_from_panel(panel, panel.index[-1], 5, "sig-v1", prov, unit="rank_score", assumptions=NOTES)
    assert {f.asset for f in fc} == {"A", "B", "D"} and all(f.uncertainty_status == "not_estimated" and f.horizon_days == 5 for f in fc)      # no score: no forecast, not a zero
    for f in fc:
        round_trip(f)
    sd = panel.abs() * 0 + 0.02
    fc2 = ad.forecasts_from_panel(panel, panel.index[-1], 5, "sig-v1", prov, unit="simple_return", std=sd, assumptions=NOTES)
    assert all(f.uncertainty_status == "estimated" and f.uncertainty_sd == 0.02 for f in fc2)
    early = ad.forecasts_from_panel(panel, panel.index[10] + pd.Timedelta(hours=5), 5, "sig-v1", prov, assumptions=NOTES)               # a row after as_of is never used
    assert all(f.value == panel.iloc[10][f.asset] for f in early)
    stale = ad.forecasts_from_panel(panel, panel.index[-1] + pd.Timedelta(days=30), 5, "sig-v1", prov, assumptions=NOTES)
    assert any("STALE" in a for a in stale[0].assumptions)
    with pytest.raises(ad.AdapterError):
        ad.forecasts_from_panel(panel, "2020-01-01", 5, "sig-v1", prov, assumptions=NOTES)
    for bad in ((), ("",), ("  ",), "text"):                                                                       # the adapter does not invent assumptions
        with pytest.raises(ad.AdapterError, match="assumptions"):
            ad.forecasts_from_panel(panel, panel.index[-1], 5, "sig-v1", prov, assumptions=bad)


def test_a_portfolio_solution_becomes_a_decision_and_an_infeasible_one_is_refused():
    idx = list("ABCD")
    cov = pd.DataFrame(np.diag([0.04, 0.05, 0.06, 0.07]) * 0.01, index=idx, columns=idx)
    mu = pd.Series([0.002, 0.001, 0.0015, 0.0005], index=idx)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0)
    sol = solve(Objective(cov, mu, 4.0), cons)
    dec = ad.decision_from_solution(sol, "2030-03-01", "mean_variance", {"long_only": True, "max_weight": 0.6, "max_gross": 1.0}, forecast_ids=("f1",), currency="USD", notional=1e6)
    assert dec.solver_status == "optimal" and abs(sum(dec.weights.values()) - sum(sol.weights)) < 1e-12 and dec.currency == "USD"
    round_trip(dec)
    bad = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=0.0, max_weight=0.1, gross_leverage=1.0))               # 4 assets x 0.1 cannot reach full investment
    assert bad.status != "optimal"
    with pytest.raises(ad.AdapterError, match="no decision"):
        ad.decision_from_solution(bad, "2030-03-01", "mean_variance")
    tight = {"long_only": True, "max_weight": 0.1}
    with pytest.raises(C.ContractError, match="maximum-weight"):
        ad.decision_from_solution(sol, "2030-03-01", "mean_variance", tight)                                                    # a decision that breaks the constraints it states is invalid


def test_an_execution_result_becomes_a_plan_with_an_explicit_fill_convention():
    D = pd.bdate_range("2023-01-02", periods=60)
    rng = np.random.default_rng(1)
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, (60, 3)), axis=0), index=D, columns=list("ABC"))
    w = pd.DataFrame(np.nan, index=D, columns=px.columns)
    w.iloc[5] = [0.4, 0.3, 0.3]
    w.iloc[30] = [0.2, 0.4, 0.4]
    res = ex.execute_weights(w, px, ex.ExecutionSpec(capital=1e6, delay=1, sizing="decision_close", max_participation=None, impact=rz.ImpactSpec(coefficient=0.0)))
    plan = ad.plan_from_execution(res, "d1", D[5], currency="USD")
    assert plan.fill_convention == "next_close" and plan.first_fill_time > pd.Timestamp(D[5]) and len(plan.orders) >= 3 and plan.currency == "USD"
    round_trip(plan)
    with pytest.raises(ad.AdapterError, match="no fills"):
        ad.plan_from_execution(ex.execute_weights(pd.DataFrame(np.nan, index=D, columns=px.columns), px, ex.ExecutionSpec(capital=1e6, delay=1, max_participation=None, impact=rz.ImpactSpec(coefficient=0.0))), "d2", D[5])
    with pytest.raises(C.ContractError):
        C.ExecutionPlan(plan_id="p", decision_id="d", decision_time=D[5], first_fill_time=D[5], fill_convention="next_close", orders=())      # a next-close fill at the decision instant is a contradiction


def test_a_registered_experiment_becomes_a_manifest_and_a_model_artifact(tmp_path_factory):
    from tests.test_ml_portfolio_allocation_api import BASE
    from tests.test_webapp_assets_ml import _app, finished

    tmp = tmp_path_factory.mktemp("adapt_exp")
    b = make_bundle(n_assets=3, n=900, seed=3, alpha=1.0, macro=False)
    app = _app(tmp, lambda config: b, root=tmp)
    exp = finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "adapt run", "mode": "development"}))
    art = ad.artifact_from_report(exp["report"])
    man = ad.manifest_from_experiment(exp["report"])
    assert art.artifact_id == exp["id"] and art.fit_cutoff is not None and art.config_hash == exp["report"]["config_hash"] and man.config_hash == art.config_hash
    round_trip(art)
    round_trip(man)
    fc = C.AlphaForecast(asset="A0", as_of=pd.Timestamp(art.fit_cutoff) + pd.Timedelta(days=1), horizon_days=5, value=0.0, unit="simple_return", model_version=art.version, provenance=C.Provenance(source="simulated"), uncertainty_status="not_estimated", assumptions=("test fixture",))
    art.check_can_forecast(fc)
    early = C.AlphaForecast(asset="A0", as_of=pd.Timestamp(art.fit_cutoff), horizon_days=5, value=0.0, unit="simple_return", model_version=art.version, provenance=C.Provenance(source="simulated"), uncertainty_status="not_estimated", assumptions=("test fixture",))
    with pytest.raises(C.ContractError, match="fit used data"):
        art.check_can_forecast(early)                                                                                        # a model cannot forecast a date its own fit already used
    r = app.extra_post["/api/datacontracts/adapt"]({"source": "experiment", "id": exp["id"]})              # the route registered on the real app, reading the real registry
    assert r["manifest"]["experiment_id"] == exp["id"] and r["artifact"]["fit_cutoff"] and r["source"] == "platform"
    assert app.extra_get["/api/datacontracts/catalog"]({})["contracts"]
    with pytest.raises(Exception, match="xx"):
        app.extra_post["/api/datacontracts/adapt"]({"source": "experiment", "id": "xx"})
    bad = dict(exp["report"])
    bad["folds"] = {"last": {}}
    with pytest.raises(ad.AdapterError, match="fit_cutoff"):
        ad.artifact_from_report(bad)


def test_integrity_controls_are_all_caught_as_designed():
    rows = it.controls()
    bad = [r["control"] for r in rows if not r["caught_as_designed"]]
    assert not bad, bad
    assert sum(1 for r in rows if not r["expect_pass"]) >= 14 and sum(1 for r in rows if r["expect_pass"]) >= 12
    assert rows == it.controls()                                                                                           # deterministic
