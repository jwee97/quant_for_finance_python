"""Wave 3 round-3: report builder, panel intervals, registry row coverage, Romano-Wolf over HTTP, the MCS block rule."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.validation import assumption_registry as reg
from src.validation import dm_tests as dm
from src.validation import inference_report as ir
from src.validation import model_confidence_set as mc
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def _panel(seed=0, N=20, T=15, ent=1.0, tim=1.0):
    r = np.random.default_rng(seed)
    X = r.standard_normal(N)[None, :] * ent + r.standard_normal(T)[:, None] * tim + r.standard_normal((T, N))
    return X.ravel(), np.tile(np.arange(N), T), np.repeat(np.arange(T), N)


def test_entity_cluster_interval_equals_statsmodels_cluster_robust_mean():
    import statsmodels.api as sm
    x, e, t = _panel(1)
    r = ir.panel_interval(x, e, t, "entity")
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": e}, use_t=True)
    assert r["se"] == pytest.approx(float(fit.bse[0]), rel=1e-9) and r["estimate"] == pytest.approx(float(fit.params[0]))
    rt = ir.panel_interval(x, e, t, "time")
    fit_t = sm.OLS(x, np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": t}, use_t=True)
    assert rt["se"] == pytest.approx(float(fit_t.bse[0]), rel=1e-9)


def test_one_observation_per_cluster_reduces_to_white_and_two_way_is_the_sum_identity():
    r = np.random.default_rng(2)
    x = r.standard_normal(40)
    w = ir.panel_interval(x, np.arange(40), np.zeros(40, int), "none")
    c = ir.panel_interval(x, np.arange(40), np.arange(40), "entity")
    assert w["se"] == pytest.approx(c["se"])
    X, e, t = _panel(3)
    v = lambda c_: ir.panel_interval(X, e, t, c_)["se"] ** 2
    assert v("two_way") == pytest.approx(v("entity") + v("time") - v("none"), rel=1e-9)


def test_iid_interval_is_too_narrow_for_clustered_data_and_stamps_are_attached():
    X, e, t = _panel(4, ent=1.5, tim=1.0)
    w, c = ir.panel_interval(X, e, t, "none"), ir.panel_interval(X, e, t, "two_way")
    assert (c["upper"] - c["lower"]) > 1.5 * (w["upper"] - w["lower"])
    assert c["inference"]["method"] == "cluster" and c["inference"]["cluster"] == "two_way" and w["inference"]["method"] == "iid" and w["inference"]["reason"]


@pytest.mark.parametrize("bad", [dict(values=[1.0] * 5), dict(cluster="x"), dict(level=1.0), dict(level=True)])
def test_panel_interval_refuses_bad_inputs(bad):
    X, e, t = _panel(5)
    kw = dict(values=X, entity=e, time=t, cluster="two_way", level=0.95)
    kw.update(bad)
    with pytest.raises(dm.InferenceError):
        ir.panel_interval(kw["values"], kw["entity"] if len(kw["values"]) == len(X) else e[:5], kw["time"] if len(kw["values"]) == len(X) else t[:5], kw["cluster"], kw["level"])


def test_few_clusters_nan_duplicate_pairs_and_label_length_are_refused():
    X, e, t = _panel(6, N=3, T=20)
    with pytest.raises(dm.InferenceError):
        ir.panel_interval(X, e, t, "entity")
    Xb, eb, tb = _panel(6)
    with pytest.raises(dm.InferenceError):
        ir.panel_interval(np.r_[Xb[:-1], np.nan], eb, tb)
    with pytest.raises(dm.InferenceError):
        ir.panel_interval(Xb, np.r_[eb[:-1], eb[0]], np.r_[tb[:-1], tb[0]])
    with pytest.raises(dm.InferenceError):
        ir.panel_interval(Xb, eb[:-1], tb)


def test_report_builder_refuses_results_without_a_complete_inference_stamp():
    ok = {"name": "a", "estimate": 0.1, "lower": 0.0, "upper": 0.2, "inference": ir.inference_stamp("hac", lag=4, assumptions="stationary")}
    rep = ir.build_report("P4", [ok, {"name": "b", "estimate": 1.0, "inference": ir.inference_stamp("stationary_bootstrap", block=8.0)}])
    assert rep["n_results"] == 2 and "hac, lag 4" in rep["results"][0]["inference_line"] and "block 8.0" in rep["results"][1]["inference_line"]
    for bad in ({"name": "c", "estimate": 1.0}, {"name": "c", "estimate": 1.0, "inference": {}}, {"name": "c", "estimate": 1.0, "inference": {"method": "hac"}},
                {"name": "c", "estimate": 1.0, "inference": {"method": "stationary_bootstrap", "block": None}}, {"name": "c", "estimate": 1.0, "inference": {"method": "iid"}},
                {"name": "c", "estimate": 1.0, "inference": {"method": "bogus", "lag": 1}}, {"estimate": 1.0, "inference": ok["inference"]}, {"name": "c", "inference": ok["inference"]}):
        with pytest.raises(dm.InferenceError):
            ir.build_report("P4", [ok, bad])
    for bad in ([], "x", None):
        with pytest.raises(dm.InferenceError):
            ir.build_report("P4", bad)


def test_stamp_validation_and_the_iid_guard():
    for kw in (dict(method="hac"), dict(method="hac", lag=-1), dict(method="hac", lag=True), dict(method="hac", lag=2, block=3.0), dict(method="stationary_bootstrap", block=0.5), dict(method="cluster", cluster="x"),
               dict(method="iid"), dict(method="nope"), dict(method="hac", lag=2, level=1.2)):
        with pytest.raises(dm.InferenceError):
            ir.inference_stamp(**kw)
    x = np.random.default_rng(0).standard_normal(300)
    ar = np.zeros(300)
    for i in range(1, 300):
        ar[i] = 0.7 * ar[i - 1] + x[i]
    assert ir.inference_stamp("iid", reason="white noise by construction", series=x)["method"] == "iid"
    with pytest.raises(dm.InferenceError):
        ir.inference_stamp("iid", reason="claimed", series=ar)


def test_registry_covers_every_implemented_row_and_a_new_implemented_row_without_an_entry_fails():
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "tracking" / "phase_ii_requirements.csv", encoding="utf-8"))}
    for rid, ids in reg.ROW_COVERAGE.items():
        assert rid in rows and ids and all(i in reg.REGISTRY for i in ids), rid
    implemented = {k for k, r in rows.items() if k.startswith(("P28.", "P26.00.04")) and r["status"] in ("Implemented — unverified", "Verified")}
    assert implemented <= set(reg.ROW_COVERAGE), f"implemented S28 rows without a registry entry: {sorted(implemented - set(reg.ROW_COVERAGE))}"


def test_http_panel_report_and_romano_wolf_routes(app):  # noqa: F811
    X, e, t = _panel(7)
    r = post(app, "panel_interval", {"values": X.tolist(), "entity": e.tolist(), "period": t.tolist(), "cluster": "entity"})
    assert r["inference"]["method"] == "cluster" and r["registry_id"] == "panel_interval" and r["evidence_class"].startswith("theorem")
    rep = post(app, "report", {"programme": "P4", "results": [{"name": "a", "estimate": 0.1, "inference": {"method": "hac", "lag": 3, "block": None, "cluster": None, "level": 0.95}}]})
    assert rep["n_results"] == 1
    from src.webapp.api import ApiError
    for body in ({"programme": "P4", "results": [{"name": "a", "estimate": 0.1}]}, {"programme": "", "results": [{}]}):
        with pytest.raises(ApiError):
            post(app, "report", body)
    for body in ({"values": X.tolist(), "entity": e.tolist()[:-1], "period": t.tolist()}, {"values": X.tolist(), "entity": e.tolist(), "period": t.tolist(), "foo": 1}):
        with pytest.raises(ApiError):
            post(app, "panel_interval", body)
    R = np.random.default_rng(1).standard_normal((120, 4))
    R[:, 0] += 0.4
    rw = post(app, "multiple_testing", {"method": "romano_wolf", "returns": R.tolist(), "n_boot": 99, "seed": 3})
    assert rw["evidence_class"].startswith("simulation") and rw["rejected"][0] is True
    assert post(app, "multiple_testing", {"method": "romano_wolf", "returns": R.tolist(), "n_boot": 99, "seed": 3}) == rw
    with pytest.raises(ApiError):
        post(app, "multiple_testing", {"method": "romano_wolf", "returns": R.tolist()})


def test_mcs_block_rule_median_is_default_max_is_available_and_both_are_deterministic():
    L = np.random.default_rng(0).standard_normal((250, 5)) ** 2
    a, b = mc.automatic_block(L), mc.automatic_block(L, "max")
    assert 1.0 <= a <= b
    assert mc.model_confidence_set(L, n_boot=99, seed=1)["mean_block"] == a and mc.model_confidence_set(L, n_boot=99, seed=1, block_rule="max")["mean_block"] == b
    with pytest.raises(dm.InferenceError):
        mc.model_confidence_set(L, n_boot=99, seed=1, block_rule="mean")
