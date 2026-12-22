"""The /api/pfengine endpoints (S18): every analysis runs on both sources and says which; strict typing (no bool/str/None/NaN/inf as numbers, unknown keys refused), caps before allocation, invalid settings of
job-sized requests refused at submission, no 500 on garbage, estimates that are not under-promises, no NaN in JSON, protected segments unread, and numbers that agree with the modules they are built on."""

from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pandas as pd
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait
from tests.timing import cpu_clock  # noqa: E402

P = "/api/pfengine/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pfe_api")
    bundle = make_bundle(n_assets=9, n=1800, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def catalog(app):
    return _safe(app.extra_get[P + "catalog"]({}))


def post(app, tab, body, timeout=600.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"]), True
    return _safe(res), False


def refused(app, tab, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + tab](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


def kv(res, part):
    for b in res["blocks"]:
        if b["type"] == "kv" and part in b["title"]:
            return {k: v for k, v in b["items"]}
    raise AssertionError(f"no kv block {part!r}: {[b.get('title') for b in res['blocks']]}")


def table(res, part):
    for b in res["blocks"]:
        if b["type"] == "table" and part in b["title"]:
            return b
    raise AssertionError(f"no table {part!r}: {[b.get('title') for b in res['blocks']]}")


SMALL = {"n_obs": 500, "n_assets": 6}


def all_kinds(catalog):
    return [(tab, k) for tab, kinds in catalog["tabs"].items() for k in kinds]


def test_catalog_lists_all_29_rows_each_covered_with_references_and_limitations(catalog):
    assert [r["id"] for r in catalog["rows"]] == [f"S18.0.{i:02d}" for i in range(1, 30)]
    covered = {r for _, k in all_kinds(catalog) for r in k["rows"]}
    assert covered == {r["id"] for r in catalog["rows"]}
    assert set(catalog["tabs"]) == {"construct", "constraints", "dynamic", "analytics", "alpha", "validate"}
    assert all("verified" in r["status"] or "not read" in r["status"] or "not re-verified" in r["status"] for r in catalog["references"].values())
    assert len(catalog["limitations"]) >= 10 and any("no alpha is claimed" in x for x in catalog["limitations"])
    for _, k in all_kinds(catalog):
        assert k["fields"] and all({"key", "label", "type", "default"} <= set(f) for f in k["fields"])


def test_every_analysis_runs_on_the_simulated_world_and_labels_its_source(app, catalog):
    for tab, k in all_kinds(catalog):
        body = {"kind": k["id"]}
        keys = {f["key"] for f in k["fields"]}
        if "n_assets" in keys:
            body["n_assets"] = 6
        if "n_obs" in keys and tab != "alpha":
            body["n_obs"] = 1500 if k["id"] == "walk_forward" else 500
        if k["id"] == "walk_forward":
            body.update(max_dates=6, window=250, methods="min_variance, risk_parity")
        if k["id"] == "capacity":
            body["n_points"] = 4
        if k["id"] == "combine":
            body.update(n_assets=8, n_obs=800)
        res, _ = post(app, tab, body)
        assert res["kind"] == f"pfengine_{tab}" and res["view"] == k["id"] and res["blocks"] and res["rows"] == k["rows"]
        if k["id"] != "assets":
            assert res["source"] == "simulated" and "SIMULATED" in res["description"].upper()
        json.dumps(res, allow_nan=False)                                                          # no NaN or infinity anywhere in the reply


def test_platform_source_is_historical_and_never_reads_the_protected_segments(app, catalog):
    res, _ = post(app, "construct", {"kind": "mean_variance", "source": "platform", "n_obs": 400})
    assert res["source"] == "platform" and "HISTORICAL" in res["description"] and "not read" in res["description"]
    from src.webapp.alpha_ml_common import platform_prices
    px, info = platform_prices(app, 5, 300)
    assert str(pd.Timestamp(info["last"]).date()) in res["description"] and pd.Timestamp(info["last"]) < pd.Timestamp(info["protected_segments_start"])
    wf, _ = post(app, "validate", {"kind": "walk_forward", "source": "platform", "n_obs": 1500, "window": 252, "max_dates": 5, "methods": "min_variance, hrp"})
    assert str(pd.Timestamp(info["last"]).date()) in wf["description"]


def test_mean_variance_reply_is_certified_matches_the_engine_and_reports_the_truth_of_the_simulated_world(app):
    res, _ = post(app, "construct", {"kind": "mean_variance", "mu_method": "sample", **SMALL})
    cert = kv(res, "Optimality certificate")
    assert cert["ok"] is True or cert["ok"] == "yes"
    w = table(res, "Weights: detail")
    wsum = sum(r[1] for r in w["rows"])
    assert wsum == pytest.approx(1.0, abs=1e-9)
    truth = kv(res, "Against the TRUTH")
    assert truth["estimation loss"] >= -1e-12 and truth["oracle utility"] >= truth["true utility"] - 1e-12                 # the oracle cannot do worse than the estimate under the truth
    assert any(b["type"] == "bars" for b in res["blocks"])


def test_infeasible_constraints_return_a_diagnosis_not_a_book(app):
    res, _ = post(app, "construct", {"kind": "mean_variance", "max_weight": 0.1, **SMALL})
    assert not any(b["type"] == "bars" for b in res["blocks"])
    d = kv(res, "Diagnosis")
    assert d["total violation to repair"] == pytest.approx(0.4, abs=1e-9)
    assert any("infeasible" in w for w in res["warnings"])


def test_heuristic_books_are_checked_against_the_limits_and_breaches_are_reported_not_repaired(app):
    res, _ = post(app, "construct", {"kind": "hrp", "max_weight": 0.17, "n_obs": 800, "n_assets": 8})
    chk = kv(res, "Constraint satisfaction")
    assert res["warnings"] == [] or any("breaches the limits" in w for w in res["warnings"])
    if chk["feasible"] in (False, "no"):
        assert any("breaches" in w for w in res["warnings"]) and chk["position"] > 0


def test_each_constraint_family_in_the_pack_binds_and_is_satisfied(app):
    base = {"kind": "constrained", "min_weight": -0.3, "max_weight": 0.4, "gross_max": 1.5, "net_mode": "free", "mu_method": "sample", **SMALL}
    for extra, fam in (({"use_turnover": True, "max_turnover": 0.3}, "turnover"), ({"use_liquidity": True, "max_adv_share": 0.0002, "capital": 1e6}, "liquidity"),
                       ({"use_borrow": True, "short_available": 0.05, "max_short_total": 0.1}, "borrow"), ({"use_beta": True, "beta_lo": 0.4, "beta_hi": 0.5}, "factor"),
                       ({"use_margin": True, "margin_rate": 0.5, "margin_budget": 0.3}, "margin")):
        res, _ = post(app, "constraints", {**base, **extra})
        chk = kv(res, "Constraint satisfaction")
        assert chk["feasible"] in (True, "yes") and chk[fam] < 1e-7, (fam, chk)
    nolap = refused(app, "constraints", {**base, "use_liquidity": True, "source": "user_file", "returns_text": ";".join(",".join("0.001" for _ in range(3)) for _ in range(130))})
    assert "volume" in nolap


def test_capacity_curve_net_return_falls_with_aum_and_the_cost_model_is_the_existing_allocator(app):
    res, _ = post(app, "constraints", {"kind": "capacity", "n_points": 5, "aum_min": 1e5, "aum_max": 1e10, "mu_method": "sample", **SMALL})
    t = table(res, "Capacity grid")
    nets = [r[4] for r in t["rows"] if r[4] is not None]
    assert len(nets) >= 3 and nets[0] >= nets[-1] - 1e-12 and kv(res, "Capacity")["AUM with the largest expected profit"] > 0


def test_multiperiod_plan_beats_myopic_and_is_certified(app):
    res, _ = post(app, "dynamic", {"kind": "multiperiod", "n_assets": 4, "periods": 6, "quad_cost": 0.005})
    v = kv(res, "Plan value")
    assert v["multi-period plan"] >= v["one-period-at-a-time (myopic)"] - 1e-12 and v["KKT certificate ok"] in (True, "yes") and v["largest constraint violation"] < 1e-8


def test_contributions_replies_satisfy_euler(app):
    res, _ = post(app, "analytics", {"kind": "contributions", "book": "risk_parity", **SMALL})
    e = kv(res, "Euler identities")
    assert e["Euler gap (volatility)"] < 1e-12 and e["Euler gap (CVaR)"] < 1e-12 and e["sum of risk contributions"] == pytest.approx(e["portfolio volatility"], abs=1e-12)


def test_walk_forward_reports_holm_adjusted_comparisons_and_audit_counts(app):
    res, _ = post(app, "validate", {"kind": "walk_forward", "n_obs": 1500, "n_assets": 6, "window": 250, "max_dates": 6, "methods": "min_variance, risk_parity, hrp"})
    t = table(res, "Comparison with 1/N")
    assert len(t["rows"]) == 3 and all(r[6] >= r[5] - 1e-12 and r[8] >= r[7] - 1e-12 for r in t["rows"]) and "Holm" in t["note"]
    assert any("development data" in w for w in res["warnings"])


def test_audit_shows_the_impossible_set_refused(app):
    res, _ = post(app, "validate", {"kind": "audit", "n_assets": 6, "n_obs": 500})
    rows = table(res, "Feasibility")["rows"]
    imp = [r for r in rows if r[0].startswith("impossible")]
    assert imp and all(r[2] == "infeasible" for r in imp if r[1] in ("mean_variance", "min_variance", "robust", "cvar"))
    assert all(r[3] in (False, "no") for r in imp if r[1] in ("risk_parity", "hrp"))                      # a heuristic book is produced and its breach is reported
    assert any(r[2] == "optimal" for r in rows if r[0] == "as requested") and all(r[2] == "optimal" for r in rows if r[0].startswith("tight"))


# ------------------------------------------------------------------------------------------------------------------ strictness
def test_strict_typing_unknown_keys_and_ranges_are_refused_with_400_never_500(app):
    ok = {"kind": "mean_variance", **SMALL}
    for key, bad in (("risk_aversion", True), ("risk_aversion", "5"), ("risk_aversion", None), ("risk_aversion", float("nan")), ("risk_aversion", float("inf")), ("risk_aversion", -1.0), ("risk_aversion", 1e6),
                     ("n_assets", 6.5), ("n_assets", 1), ("n_assets", 10 ** 6), ("source", "other"), ("source", ["simulated"]), ("max_weight", 2.0), ("use_turnover", "true"), ("use_turnover", 1), ("seed", -1),
                     ("tails", None), ("net_mode", True)):
        refused(app, "construct", {**ok, key: bad})
    refused(app, "construct", {**ok, "bogus": 1}, "no setting")
    refused(app, "construct", {"kind": "nope"}, "kind must be one of")
    refused(app, "construct", {"kind": True})
    refused(app, "construct", [1, 2])
    refused(app, "construct", {})
    refused(app, "construct", {**ok, "min_weight": 0.5, "max_weight": 0.2}, "minimum weight")


def test_caps_are_checked_before_anything_is_allocated(app):
    refused(app, "construct", {"kind": "mean_variance", "n_assets": 30, "n_obs": 3000, "source": "simulated"}, "exceeds")
    refused(app, "constraints", {"kind": "capacity", "n_points": 99}, "between")
    refused(app, "validate", {"kind": "walk_forward", "methods": ",".join(["min_variance"] * 9)}, "methods")
    refused(app, "dynamic", {"kind": "multiperiod", "periods": 500}, "between")


def test_invalid_settings_of_job_sized_requests_are_refused_at_submission_not_inside_the_job(app):
    big = {"source": "simulated", "n_assets": 20, "n_obs": 3000}
    refused(app, "construct", {"kind": "regime", **big, "source": "platform", "tickers": "NOPE, SPY, QQQ"}, "no bundled price series")
    refused(app, "construct", {"kind": "black_litterman", "views_text": "ZZZ:0.01", **SMALL}, "not in the universe")
    refused(app, "construct", {"kind": "risk_parity", "budget_text": "S1:abc", **SMALL}, "not a number")
    refused(app, "validate", {"kind": "walk_forward", "methods": "min_variance, nonsense", "n_obs": 2500, "n_assets": 20}, "methods")
    refused(app, "validate", {"kind": "walk_forward", "n_obs": 500, "window": 480, "methods": "min_variance, hrp"}, "decision dates")
    refused(app, "constraints", {"kind": "constrained", "use_groups": True, **SMALL}, "asset classes")
    refused(app, "construct", {"kind": "regime", "source": "user_file", "returns_text": "1,2,3;4,5,6"}, "120")


def test_user_file_source_is_validated_and_used(app):
    rng = np.random.default_rng(0)
    rows = ";".join(",".join(f"{v:.6f}" for v in r) for r in rng.normal(0, 0.01, (200, 4)))
    res, _ = post(app, "construct", {"kind": "min_variance", "source": "user_file", "returns_text": rows, "columns_text": "AAA, BBB, CCC, DDD", "max_weight": 0.5})
    assert res["source"] == "user_file" and {r[0] for r in table(res, "Weights: detail")["rows"]} == {"AAA", "BBB", "CCC", "DDD"}
    refused(app, "construct", {"kind": "min_variance", "source": "user_file", "returns_text": rows.replace("0.0", "nan", 1)}, "numbers")
    refused(app, "construct", {"kind": "min_variance", "source": "user_file", "returns_text": rows, "columns_text": "A, A, B, C"}, "column names")
    refused(app, "construct", {"kind": "min_variance", "source": "user_file", "returns_text": ";".join(",".join("5" for _ in range(4)) for _ in range(200))}, "100%")


def test_garbage_fuzz_never_crashes_the_endpoint(app, catalog):
    rnd = random.Random(0)
    junk = [None, True, False, -1, 0, 1e308, -1e308, float("nan"), float("inf"), "", "x" * 500, "1;2", [], [[1]], {}, {"a": 1}, 2 ** 70]
    kinds = all_kinds(catalog)
    for _ in range(250):
        tab, k = rnd.choice(kinds)
        body = {"kind": k["id"]}
        for f in rnd.sample(k["fields"], min(len(k["fields"]), rnd.randint(0, 5))):
            body[f["key"]] = rnd.choice(junk)
        try:
            res = app.extra_post[P + tab](body)
            assert isinstance(res, dict)
        except ApiError:
            pass


def test_estimates_are_not_under_promises(app):
    cases = [("construct", {"kind": "mean_variance", "n_assets": 12, "n_obs": 800}), ("construct", {"kind": "cvar", "n_assets": 10, "n_obs": 1200}), ("construct", {"kind": "cdar", "n_assets": 8, "n_obs": 800}),
             ("construct", {"kind": "dro_cvar", "n_assets": 8, "n_obs": 1000}), ("construct", {"kind": "bayesian", "n_assets": 10, "n_obs": 800}), ("construct", {"kind": "distributional", "n_assets": 8, "n_obs": 800}),
             ("construct", {"kind": "regime", "n_assets": 8, "n_obs": 900}), ("construct", {"kind": "model_uncertainty", "n_assets": 8, "n_obs": 600}), ("analytics", {"kind": "sensitivity", "n_assets": 8, "n_obs": 600}),
             ("validate", {"kind": "walk_forward", "n_assets": 8, "n_obs": 1500, "window": 252, "max_dates": 10, "methods": "min_variance, hrp, mean_variance"}), ("validate", {"kind": "audit", "n_assets": 8, "n_obs": 600})]
    cat = _safe(app.extra_get[P + "catalog"]({}))
    for tab, body in cases:
        kind = next(k for k in cat["tabs"][tab] if k["id"] == body["kind"])
        from src.webapp.alpha_ml_common import validate as _validate
        from src.webapp.portfolio_engine_api import PortfolioEngineApi
        routes = PortfolioEngineApi(app).routes
        k = routes.index[tab][body["kind"]]
        est = float(k.est(_validate(k, body)))
        t0 = cpu_clock()
        res = app.extra_post[P + tab](body)
        if "job" in res and "blocks" not in res:
            wait(app, res, 300.0)
        actual = cpu_clock() - t0
        assert actual <= est + 0.5, f"{body['kind']}: actual {actual:.2f}s above the estimate {est:.2f}s"
