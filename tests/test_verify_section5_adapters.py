"""Independent verification of the section 5 adapters (S5.1.01/.03/.05/.13, S5.2.*): snapshot hashes under future rewrite and 1e-12 past changes, lineage, real ML dataset / PIT frame / vintages / Solution / ExecutionResult."""
from __future__ import annotations

import copy
import random
import warnings

import numpy as np
import pandas as pd
import pytest

from src.ml import config as mc, datasets as ds, execution as ex, realism as rz
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from src.research import adapters as ad
from src.research import contracts as C
from src.webapp.datacontracts_api import build_contract
from tests.ml_helpers import make_bundle

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def dataset():
    bundle = make_bundle(6, 520)
    cfg = mc.experiment_config({"dataset": {"feature_groups": ["price", "momentum", "volatility", "macro"], "target": "fwd_ret_5", "horizon": 5}}, defaults=mc.DEFAULTS)
    return ds.build_dataset(bundle, cfg["dataset"], "ver5", ["fwd_ret_1"], {"source": "simulated"})


def _h(d, t):
    return ad.dataset_contracts(d, t, source="simulated")[0].provenance.content_hash


def test_future_rewrite_including_not_yet_available_labels_keeps_hash_bit_identical(dataset):
    d = dataset
    t = d.dates[320]
    base = _h(d, t)
    li = d.label_intervals()
    ok_max = li.index[(li["label_available_at"].notna()) & (li["label_available_at"] <= t)].max()
    m = copy.deepcopy(d)
    ylv = m.Y.index.get_level_values(0)
    m.Y.loc[ylv > ok_max] = -9.9                      # labels at dates <= t whose end day is after t: unavailable at t
    assert _h(m, t) == base
    # all-at-once rewriting of everything after t, also NaN-ing it
    m2 = copy.deepcopy(d)
    lvl = m2.X.index.get_level_values(0)
    m2.X.loc[lvl > t] = np.nan
    m2.prices.loc[m2.prices.index > t] = np.nan
    m2.returns.loc[m2.returns.index > t] = 1e9
    assert _h(m2, t) == base
    # truncating the dataset at t gives the same snapshot hash (what a researcher at t could have held), except labels need their window
    for k in range(5):
        tt = d.dates[250 + 10 * k]
        m3 = copy.deepcopy(d)
        l3 = m3.X.index.get_level_values(0)
        m3.X.loc[l3 > tt] = float(k) + 0.5
        m3.Y.loc[m3.Y.index.get_level_values(0) > tt] = 3.0
        assert _h(m3, tt) == _h(d, tt)


@pytest.mark.parametrize("which", ["X", "Y", "prices", "returns"])
def test_hash_changes_for_the_smallest_representable_past_change(dataset, which):
    d = dataset
    t = d.dates[320]
    base = _h(d, t)
    m = copy.deepcopy(d)
    obj = getattr(m, which)
    if which in ("prices", "returns"):
        r, c = 150, 1
        obj.iloc[r, c] = obj.iloc[r, c] * (1 + 1e-12) if which == "prices" else obj.iloc[r, c] + 1e-12
    elif which == "X":
        r = int(np.flatnonzero(np.isfinite(obj.iloc[:, 0].to_numpy()) & (obj.iloc[:, 0].to_numpy() != 0))[150])
        obj.iloc[r, 0] = np.nextafter(obj.iloc[r, 0], np.inf)                    # X is float32: one ulp is the smallest representable change (1e-12 relative is below float32 resolution)
    else:
        arr = obj.to_numpy(float).reshape(len(obj), -1)[:, 0]
        r = int(np.flatnonzero(np.isfinite(arr) & (arr != 0))[150])
        if isinstance(obj, pd.DataFrame):
            obj.iloc[r, 0] = np.nextafter(obj.iloc[r, 0], np.inf)
        else:
            obj.iloc[r] = np.nextafter(obj.iloc[r], np.inf)
    assert _h(m, t) != base, f"a 1e-12 change in {which} did not change the snapshot hash"


def test_lineage_is_complete_and_policies_change_the_hash(dataset):
    d = dataset
    snap, fs = ad.dataset_contracts(d, d.dates[300], source="simulated")
    assert {x.split(":")[0] for x in snap.provenance.lineage} == {"X", "Y", "prices", "returns"}
    assert fs.snapshot_id == snap.snapshot_id and fs.as_of == snap.as_of and snap.provenance.content_hash and len(snap.provenance.content_hash) >= 32
    again = build_contract("DataSnapshot", C.to_dict(snap))
    assert C.to_dict(again) == C.to_dict(snap)


def test_as_of_at_a_non_trading_instant_uses_last_trading_day_and_pre_start_is_refused(dataset):
    d = dataset
    a = ad.dataset_contracts(d, d.dates[300] + pd.Timedelta(hours=7), source="simulated")[0]
    b = ad.dataset_contracts(d, d.dates[300], source="simulated")[0]
    assert a.provenance.content_hash == b.provenance.content_hash and a.provenance.observed_through == d.dates[300]
    with pytest.raises(ad.AdapterError):
        ad.dataset_contracts(d, d.dates[0] - pd.Timedelta(days=1))


def frame():
    return pd.DataFrame({"security_id": [1, 1, 2, 2, 3], "metric": ["eps", "rev", "eps", "rev", "eps"], "value": [1.0, 5.0, 3.0, 9.0, 4.0],
                         "period_end": pd.to_datetime(["2020-03-31"] * 5), "available_at": pd.to_datetime(["2020-05-01", "2020-05-01", "2020-05-20", "2020-05-20", "2020-08-01"])})


def test_pit_frame_future_rewrite_and_boundary_inclusion():
    f = frame()
    s0, r0 = ad.pit_frame_snapshot(f, "2020-06-01", "fund", entity_col="security_id", observed_col="period_end", value_cols=("value",))
    g = f.copy()
    g.loc[4, ["value", "metric"]] = [-1.0, "zzz"]
    g.loc[len(g)] = [9, "eps", 1.0, pd.Timestamp("2020-03-31"), pd.Timestamp("2020-06-02")]
    assert ad.pit_frame_snapshot(g, "2020-06-01", "fund", entity_col="security_id", observed_col="period_end", value_cols=("value",))[1]["sha256"] == r0["sha256"]
    s_eq, r_eq = ad.pit_frame_snapshot(f, "2020-08-01", "fund", entity_col="security_id", observed_col="period_end", value_cols=("value",))
    assert r_eq["rows"] == 5 and r_eq["dropped_future_rows"] == 0                                    # available_at == as_of is included
    tz = f.copy()
    tz["available_at"] = tz["available_at"].dt.tz_localize("UTC")
    assert ad.pit_frame_snapshot(tz, "2020-06-01", "fund", entity_col="security_id", observed_col="period_end", value_cols=("value",))[1]["sha256"] == r0["sha256"]
    h = f.copy()
    h.loc[0, "value"] += 1e-12
    assert ad.pit_frame_snapshot(h, "2020-06-01", "fund", entity_col="security_id", observed_col="period_end", value_cols=("value",))[1]["sha256"] != r0["sha256"]


@pytest.mark.xfail(strict=True, reason="DEFECT: pit_frame_snapshot sorts only by [entity, available_at]; rows tied on both keep input order, so the same content in another row order gets a different content hash (not reproducible)")
def test_pit_frame_hash_does_not_depend_on_row_order_of_tied_rows():
    f = frame()
    kw = dict(entity_col="security_id", observed_col="period_end", value_cols=("value",))
    a = ad.pit_frame_snapshot(f, "2020-06-01", "fund", **kw)[1]["sha256"]
    b = ad.pit_frame_snapshot(f.iloc[::-1].reset_index(drop=True), "2020-06-01", "fund", **kw)[1]["sha256"]
    assert a == b


def test_vintages_random_future_rewrite_and_independent_reference():
    rng = random.Random(5)
    for trial in range(20):
        rows = []
        for ref in pd.date_range("2019-03-31", periods=8, freq="QE"):
            av = ref + pd.Timedelta(days=30)
            for v in range(rng.randint(1, 3)):
                rows.append({"reference_date": ref, "value": rng.uniform(0, 5), "available_at": av + pd.Timedelta(days=60 * v), "vintage": v})
        rec = pd.DataFrame(rows)
        as_of = pd.Timestamp("2019-04-01") + pd.Timedelta(days=rng.randint(30, 700))
        try:
            snap, used = ad.vintage_snapshot(rec, as_of, "gdp")
        except ad.AdapterError:
            assert (rec["available_at"] > as_of).all()
            continue
        ref = {}
        for r in rows:
            if r["available_at"] <= as_of and (r["reference_date"] not in ref or r["vintage"] > ref[r["reference_date"]][0]):
                ref[r["reference_date"]] = (r["vintage"], r["value"])
        assert {r.reference_date: r.value for r in used.itertuples()} == {k: v[1] for k, v in ref.items()}
        future = rec.copy()
        late = future["available_at"] > as_of
        future.loc[late, "value"] = 1e6
        extra = pd.DataFrame([{"reference_date": pd.Timestamp("2018-12-31"), "value": 1e6, "available_at": as_of + pd.Timedelta(days=1), "vintage": 0}])
        assert ad.vintage_snapshot(pd.concat([future, extra]), as_of, "gdp")[0].provenance.content_hash == snap.provenance.content_hash


def test_forecasts_future_rewrite():
    idx = pd.bdate_range("2021-01-04", periods=30)
    panel = pd.DataFrame(np.random.default_rng(2).standard_normal((30, 3)), index=idx, columns=list("ABC"))
    prov = C.Provenance(source="simulated")
    a = ad.forecasts_from_panel(panel, idx[10], 5, "m", prov)
    p2 = panel.copy()
    p2.iloc[11:] = 99.0
    b = ad.forecasts_from_panel(p2, idx[10], 5, "m", prov)
    assert [f.value for f in a] == [f.value for f in b]


@pytest.mark.xfail(strict=True, reason="DEFECT: forecasts_from_panel with a duplicated date raises a bare TypeError (panel.loc[d] is a DataFrame) instead of AdapterError")
def test_forecasts_duplicate_dates_refused_cleanly():
    idx = pd.bdate_range("2021-01-04", periods=30)
    panel = pd.DataFrame(np.random.default_rng(2).standard_normal((30, 3)), index=idx, columns=list("ABC"))
    prov = C.Provenance(source="simulated")
    dup = pd.concat([panel.iloc[:11], panel.iloc[[10]] * 2, panel.iloc[11:]])
    with pytest.raises(ad.AdapterError):
        ad.forecasts_from_panel(dup, idx[10], 5, "m", prov)


def test_inf_scores_and_all_nan_row_are_not_forecasts():
    idx = pd.bdate_range("2021-01-04", periods=5)
    panel = pd.DataFrame(np.ones((5, 3)), index=idx, columns=list("ABC"))
    panel.iloc[-1] = [np.inf, np.nan, 1.0]
    out = ad.forecasts_from_panel(panel, idx[-1], 5, "m", C.Provenance(source="simulated"))
    assert [f.asset for f in out] == ["C"]
    panel.iloc[-1] = np.nan
    with pytest.raises(ad.AdapterError):
        ad.forecasts_from_panel(panel, idx[-1], 5, "m", C.Provenance(source="simulated"))


def test_solution_adapter_weights_equal_solution_and_status_gating():
    idx = list("ABCD")
    cov = pd.DataFrame(np.diag([0.04, 0.05, 0.06, 0.07]) * 0.01, index=idx, columns=idx)
    mu = pd.Series([0.002, 0.001, 0.0015, 0.0005], index=idx)
    sol = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0))
    dec = ad.decision_from_solution(sol, "2030-03-01", "mv", {"long_only": True, "max_weight": 0.6})
    assert dec.weights == {str(k): float(v) for k, v in sol.weights.items()}
    # a decision whose weights break its stated long_only constraint is refused
    s2 = copy.copy(sol)
    s2.weights = sol.weights.copy()
    s2.weights.iloc[0] = -0.1
    with pytest.raises(C.ContractError):
        ad.decision_from_solution(s2, "2030-03-01", "mv", {"long_only": True})
    s3 = copy.copy(sol)
    s3.weights = sol.weights.copy()
    s3.weights.iloc[0] = np.nan
    with pytest.raises((C.ContractError, ValueError)):
        ad.decision_from_solution(s3, "2030-03-01", "mv")


def test_execution_result_first_fill_after_decision_and_same_close_labelled():
    D = pd.bdate_range("2023-01-02", periods=40)
    px = pd.DataFrame(100 * np.cumprod(1 + np.random.default_rng(4).normal(0, 0.01, (40, 2)), axis=0), index=D, columns=list("AB"))
    w = pd.DataFrame(np.nan, index=D, columns=px.columns)
    w.iloc[5] = [0.5, 0.5]
    res = ex.execute_weights(w, px, ex.ExecutionSpec(capital=1e6, delay=1, max_participation=None, impact=rz.ImpactSpec(coefficient=0.0)))
    plan = ad.plan_from_execution(res, "d", D[5])
    assert plan.first_fill_time == pd.to_datetime(res.fills["ts"]).min() and plan.first_fill_time > D[5]
    assert plan.simulated_assumptions
