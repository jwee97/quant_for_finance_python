"""The /api/alphaexp endpoints (S13): every analysis runs on both sources and says which; strict typing (no bool/str/None/NaN/inf as numbers, unknown keys refused), caps before allocation, no 500 on garbage, jobs for
slow requests, no NaN in JSON, protected segments unread, numbers that agree with the closed forms the backend is tested against, and a catalog that lists every row with verified-or-not references."""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import pytest

from src.alphalab import signal_eval as se
from src.webapp.alpha_ml_common import Fld, Kind, LabRoutes, Result, check_value, validate
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait
from tests.timing import cpu_clock  # noqa: E402

P = "/api/alphaexp/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("alphaexp_api")
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def catalog(app):
    return _safe(app.extra_get[P + "catalog"]({}))


def post(app, tab, body, timeout=600.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def refused(app, tab, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + tab](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


def kv(res, title_part):
    for b in res["blocks"]:
        if b["type"] == "kv" and title_part in b["title"]:
            return {k: v for k, v in b["items"]}
    raise AssertionError(f"no kv block with {title_part!r}: {[b['title'] for b in res['blocks'] if 'title' in b]}")


# -------------------------------------------------------------------------------------------------------------------- catalog
def test_catalog_lists_all_26_rows_each_covered_by_an_analysis_with_references_and_limits(catalog):
    assert [r["id"] for r in catalog["rows"]] == [f"S13.0.{i:02d}" for i in range(1, 27)]
    covered = {r for kinds in catalog["tabs"].values() for k in kinds for r in k["rows"]}
    assert covered == {r["id"] for r in catalog["rows"]}
    assert all(("verified" in r["status"]) or ("not" in r["status"].lower()) for r in catalog["references"].values())
    assert "RFS, not the Review of Asset Pricing Studies" in catalog["references"]["lou_polk_2022"]["status"] and "NOT a replication" in catalog["references"]["lou_polk_2022"]["status"].replace("not a replication", "NOT a replication")
    assert len(catalog["limitations"]) >= 10 and any("No empirical alpha" in x for x in catalog["limitations"])
    assert set(catalog["tabs"]) == {"ic", "factors", "economics", "combine", "evidence", "dashboard"}
    for kinds in catalog["tabs"].values():
        for k in kinds:
            assert k["fields"] and all({"key", "label", "type", "default"} <= set(f) for f in k["fields"])


# -------------------------------------------------------------------------------------------------------------------- every analysis, both sources
def _all_kinds(catalog):
    return [(t, k["id"], [f["key"] for f in k["fields"]]) for t, ks in catalog["tabs"].items() for k in ks]


def test_every_analysis_runs_on_each_source_with_defaults_and_labels_its_source(app, catalog):
    n = 0
    for tab, kid, keys in _all_kinds(catalog):
        for src in ("simulated", "platform"):
            body = {"kind": kid}
            if "source" in keys:
                body["source"] = src
            elif src == "platform":
                continue
            try:
                r = post(app, tab, body)
            except ApiError as e:
                pytest.fail(f"{tab}.{kid} on {src}: {e}")
            expected = src if "source" in keys else None
            assert r["view"] == kid and r["blocks"] and r["reading"] is not None
            assert r["source"] in ("simulated", "platform", "user_file")
            if expected and not (kid == "prospective"):
                assert r["source"] == expected, (tab, kid, r["source"])
            assert r["source_text"]
            for b in r["blocks"]:
                assert b["type"] in ("kv", "table", "line", "bars", "text", "heatmap", "scatter", "histogram", "ranges")      # heatmap, scatter, histogram and ranges added with blocks.js (section 22)
            n += 1
    assert n >= 40


def test_platform_results_read_only_train_and_validation(app):
    r = post(app, "ic", {"kind": "cross_section", "source": "platform"})
    d = r["description"]
    assert "HISTORICAL" in d and "protected test segment starts" in d
    last = pd.Timestamp(d.split(" to ")[1].split(" ")[0])
    start = pd.Timestamp(d.split("protected test segment starts ")[1].split(" ")[0])
    assert last < start


def test_platform_source_refuses_when_the_history_cannot_leave_the_protected_segments(tmp_path):
    bundle = make_bundle(n_assets=9, n=500, seed=1, alpha=0.0, macro=False)
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    msg = refused(a, "ic", {"kind": "cross_section", "source": "platform"})
    assert "too short" in msg or "protected" in msg
    ok = post(a, "ic", {"kind": "cross_section", "source": "simulated"})
    assert ok["source"] == "simulated"


# -------------------------------------------------------------------------------------------------------------------- numbers against the closed forms
def test_cross_section_ic_agrees_with_the_closed_form_of_the_world(app):
    r = post(app, "ic", {"kind": "cross_section", "source": "simulated", "strength": 0.06, "n_assets": 80, "n_days": 1500, "phi": 0.5, "seed": 5})
    items = kv(r, "Rank (Spearman)")
    mean = items["rank ic / mean"]
    se_ = items["rank ic / se"]
    rho = 0.06 / np.sqrt(0.06 ** 2 + (0.75 * 0.06) ** 2 + 1.0)
    assert abs(mean - se.spearman_from_pearson(rho)) < 3.5 * se_
    assert abs(kv(r, "IC information ratio")["ir annualised"] - kv(r, "IC information ratio")["ir per period"] * math.sqrt(252)) < 1e-9


def test_decay_half_life_recovers_the_simulated_truth(app):
    r = post(app, "ic", {"kind": "decay", "source": "simulated", "strength": 0.15, "n_assets": 100, "n_days": 2500, "tau": 5.0, "lags": [1, 2, 3, 5, 8, 12, 21], "n_boot": 40, "seed": 3})
    f = kv(r, "Exponential decay")
    assert abs(f["half life"] - 5 * math.log(2)) < 0.8 and f["significant"] == "yes"


def test_marginal_and_redundancy_find_the_planted_duplicate(app):
    r = post(app, "factors", {"kind": "redundancy", "source": "simulated", "threshold": 0.6, "seed": 2})
    cl = kv(r, "Clusters")
    assert "signal_3" in cl["redundant (not the first of a multi-signal cluster)"] and "signal_0" in cl["clusters"]
    m = post(app, "factors", {"kind": "marginal", "source": "simulated", "new": "signal_3", "existing": "signal_0, signal_2", "strength": 0.08, "n_days": 1200})
    assert any(b["type"] == "kv" and "Incremental IC" in b["title"] for b in m["blocks"])
    inc = kv(m, "Incremental IC")
    assert inc["share kept"] < 0.5                                           # signal_3 is a noisy copy of signal_0: little of its IC survives removing signal_0


def test_breakeven_and_capacity_use_the_closed_forms(app):
    b = post(app, "economics", {"kind": "breakeven", "source": "simulated", "strength": 0.08, "n_days": 1500, "seed": 4})
    k = kv(b, "Break-even proportional cost")
    assert k["breakeven bps"] > 0 and k["ci95 block bootstrap bps"] is not None
    c = post(app, "economics", {"kind": "capacity", "source": "simulated", "strength": 0.08, "n_days": 1500, "adv": 5e9, "impact_coefficient": 1.0, "linear_cost_bps": 1.0, "seed": 4})
    cf = kv(c, "Capacity (closed form")
    inp = kv(c, "Inputs")
    g, T, kappa, lin = inp["gross alpha per year"], inp["traded notional per year (purchases + sales)"], inp["kappa"], inp["linear cost"]
    A0 = ((g / T - lin) / kappa) ** 2
    assert abs(cf["A0"] / A0 - 1) < 1e-9 and cf["A star"] < cf["A0"]


def test_reproducible_and_seed_sensitive(app):
    body = {"kind": "cross_section", "source": "simulated", "seed": 9}
    a, b = post(app, "ic", body), post(app, "ic", body)
    assert a["blocks"] == b["blocks"]
    c = post(app, "ic", {**body, "seed": 10})
    assert c["blocks"] != a["blocks"]


def test_lifecycle_manual_missing_evidence_blocks_and_retirement_overrides(app):
    base = {"kind": "lifecycle", "mode": "manual", "stage": "research", "n_dates": "900", "t_hac": "4.2", "adjusted_pass": "yes", "ic_stability": "0.8", "incremental_share": "0.8", "marginal_t": "3.1", "breakeven_bps": "25", "turnover_per_year": "20"}
    ok = post(app, "evidence", base)
    assert kv(ok, "Decision")["decision"] == "PROMOTE"
    miss = post(app, "evidence", {**base, "t_hac": ""})
    assert kv(miss, "Decision")["decision"] == "HOLD" and any("missing" in str(r) for b in miss["blocks"] if b["type"] == "table" for r in b["rows"])
    ret = post(app, "evidence", {**base, "stage": "candidate", "decay_alarms": "1", "prospective_decisions": "40", "prospective_e": "50"})
    assert kv(ret, "Decision")["decision"] == "RETIRE"
    refused(app, "evidence", {**base, "t_hac": "abc"}, "number or empty")
    refused(app, "evidence", {"kind": "lifecycle", "stage": "candidate"}, "research stage only")


def test_prospective_demo_counts_only_on_time_commitments_and_real_ledger_labels_replays(app):
    d = post(app, "evidence", {"kind": "prospective", "action": "demo", "n_decisions": 40, "n_late": 8})
    counts = kv(d, "Ledger counts")
    assert counts["prospective / settled"] == 40 and counts["replay / settled"] == 8
    assert any("SIMULATION" in b.get("text", "") for b in d["blocks"] if b["type"] == "text")
    c1 = post(app, "evidence", {"kind": "prospective", "action": "commit", "name": "t_alpha", "version": "1", "signal": "mom_126"})
    assert "replay" in c1["reading"]                                                           # bundled history is never prospective
    s = post(app, "evidence", {"kind": "prospective", "action": "status", "name": "t_alpha", "version": "1"})
    assert kv(s, "Ledger counts")["replay / committed"] == 1 and kv(s, "Ledger counts")["prospective / committed"] == 0
    again = post(app, "evidence", {"kind": "prospective", "action": "commit", "name": "t_alpha", "version": "1", "signal": "mom_126"})
    assert "unchanged" in again["blocks"][0]["items"][1][1] or any(v == "unchanged" for _, v in again["blocks"][0]["items"])


# -------------------------------------------------------------------------------------------------------------------- validation
BAD = [True, False, "1", None, float("nan"), float("inf"), -float("inf"), [1], {"a": 1}, 1e300, -1e300]


def _numeric_fields(catalog):
    out = []
    for tab, ks in catalog["tabs"].items():
        for k in ks:
            for f in k["fields"]:
                if f["type"] in ("number", "int"):
                    out.append((tab, k["id"], f))
    return out


def test_every_numeric_field_refuses_bool_string_null_nan_inf_and_out_of_range(app, catalog):
    n = 0
    for tab, kid, f in _numeric_fields(catalog):
        for bad in BAD:
            with pytest.raises(ApiError):
                app.extra_post[P + tab]({"kind": kid, f["key"]: bad})
            n += 1
        if f["type"] == "int":
            with pytest.raises(ApiError):
                app.extra_post[P + tab]({"kind": kid, f["key"]: f["lo"] + 0.5})
    assert n > 600


def test_selects_checks_text_and_lists_are_strict(app, catalog):
    for tab, ks in catalog["tabs"].items():
        for k in ks:
            for f in k["fields"]:
                if f["type"] == "select":
                    for bad in (True, 5, None, "nonsense", ["x"]):
                        with pytest.raises(ApiError):
                            app.extra_post[P + tab]({"kind": k["id"], f["key"]: bad})
                elif f["type"] == "check":
                    for bad in (1, "true", None, "yes"):
                        with pytest.raises(ApiError):
                            app.extra_post[P + tab]({"kind": k["id"], f["key"]: bad})
                elif f["type"] == "text":
                    cap = int(f.get("hi") or 200)
                    for bad in (5, None, True, "x" * (cap + 1), *(["x" * 500] if cap < 500 else []), "a'DROP", "<script>", "a\nb"):      # one over the field's own cap (200 when it has none); 500 characters wherever the cap is below that
                        with pytest.raises(ApiError):
                            app.extra_post[P + tab]({"kind": k["id"], f["key"]: bad})
                elif f["type"] == "nums":
                    for bad in ("1,2", None, [], [True, 2, 3], [float("nan")] * 3, [1] * 99, [1e99] * 3, 5):
                        with pytest.raises(ApiError):
                            app.extra_post[P + tab]({"kind": k["id"], f["key"]: bad})
    for tab in ("ic", "factors", "economics", "combine", "evidence", "dashboard"):
        for body in ([], "x", 5, None, {"kind": None}, {"kind": True}, {"kind": "nope"}, {}, {"kind": ["ic"]}):
            with pytest.raises(ApiError):
                app.extra_post[P + tab](body)
        refused(app, tab, {"kind": app.extra_get[P + "catalog"]({})["tabs"][tab][0]["id"], "no_such_setting": 1}, "no setting")


def test_garbage_fuzz_never_crashes_with_anything_but_a_clean_refusal(app, catalog):
    rng = random.Random(0)
    junk = [0, 1, -1, 2 ** 40, 0.5, 1e-9, "", "abc", "signal_1", "simulated", "platform", True, None, [], [1, 2, 3], {"x": 1}, float("nan")]
    kinds = _all_kinds(catalog)
    ran = 0
    for _ in range(300):
        tab, kid, keys = rng.choice(kinds)
        body = {"kind": kid}
        for key in rng.sample(keys, k=min(len(keys), rng.randint(1, 3))):
            body[key] = rng.choice(junk)
        try:
            res = app.extra_post[P + tab](body)
        except ApiError:
            continue
        ran += 1
        if "job" in res and "blocks" not in res:
            wait(app, res, 600)
    assert ran < 300


def test_caps_are_checked_before_anything_is_allocated(app):

    t0 = cpu_clock()
    for tab, body in (("ic", {"kind": "cross_section", "n_assets": 201}), ("ic", {"kind": "cross_section", "n_days": 10 ** 7}), ("ic", {"kind": "time_series", "n_boot": 10 ** 6}),
                      ("evidence", {"kind": "discovery", "source": "simulated", "n_signals": 61}), ("evidence", {"kind": "error_rates", "reps": 10 ** 6}), ("factors", {"kind": "timing", "n_days": 10 ** 8}),
                      ("evidence", {"kind": "monitor", "arl0": 1e9})):
        refused(app, tab, body)
    assert cpu_clock() - t0 < 5.0                                                              # refusals do no work: nothing was allocated for a request above its cap


def test_slow_requests_run_as_jobs_and_absurd_ones_are_refused_with_the_estimate(app):
    res = app.extra_post[P + "evidence"]({"kind": "error_rates", "reps": 40, "n_signals": 30, "n_assets": 50, "n_dates": 250})
    if "job" in res:
        job = wait(app, res, 600)
        assert job["status"] == "done"
        _safe(job["result"])
    big = app.extra_post[P + "evidence"]({"kind": "error_rates", "reps": 80, "n_signals": 60, "n_assets": 100, "n_dates": 600})
    assert "job" in big                                                                        # estimated above the synchronous limit: a background job, not a blocked request
    wait(app, big, 900)
    dummy = Kind("slow", "slow", ("X",), [Fld("a", "a", "int", 1, 1, 5)], lambda app_, p: Result([]), lambda p: 1000.0)
    lab = LabRoutes(app, "dummy", "d", {"t": [dummy]}, [], {}, [], {})
    with pytest.raises(ApiError) as e:
        lab.post_routes()["/api/dummy/t"]({"kind": "slow"})
    assert "1000 s" in str(e.value)


def test_validation_helpers_directly():
    f = Fld("x", "x", "int", 3, 1, 10)
    assert check_value(f, 5) == 5 and check_value(f, 5.0) == 5
    for bad in (True, "5", None, 5.5, 11, 0, float("nan")):
        with pytest.raises(ApiError):
            check_value(f, bad)
    k = Kind("k", "k", (), [f], lambda a, p: Result([]))
    assert validate(k, {"kind": "k"}) == {"x": 3}
    with pytest.raises(ApiError):
        validate(k, {"kind": "k", "y": 1})


def test_no_nan_or_infinity_ever_reaches_the_payload(app, catalog):
    for tab, kid, keys in _all_kinds(catalog):
        body = {"kind": kid}
        if "source" in keys:
            body["source"] = "platform"
        try:
            r = post(app, tab, body)
        except ApiError:
            continue
        _safe(r)


def test_cost_estimates_are_honest_actual_time_never_exceeds_twice_the_estimate_plus_a_second(app, catalog):

    from src.webapp.alpha_lab_api import alpha_routes
    from src.webapp.alpha_ml_common import validate

    lab = alpha_routes(app)
    checked = 0
    for tab, kid, keys in _all_kinds(catalog):
        kind = lab.index[tab][kid]
        body = {"kind": kid}
        if kid == "prospective":
            body["action"] = "status"
        params = validate(kind, body)
        est = kind.est(params)
        t0 = cpu_clock()
        lab._reply(tab, kind, params)
        actual = cpu_clock() - t0
        assert actual <= 2 * est + 1.0, (tab, kid, actual, est)
        checked += 1
    assert checked == 24


def test_the_cross_section_result_carries_the_latest_standardised_signal_for_the_portfolio_lab(app):
    r = post(app, "ic", {"kind": "cross_section", "source": "platform"})
    h = r["handoff"]
    assert r["source"] == "platform" and h["source"] == "platform" and h["signal"] and len(h["z"]) >= 5
    z = np.array(list(h["z"].values()))
    assert abs(z.mean()) < 1e-9 and abs(z.std(ddof=1) - 1) < 1e-6 or np.abs(z).max() == 8.0           # standardised on that date alone
    s = post(app, "ic", {"kind": "cross_section", "source": "simulated"})
    assert s["handoff"]["source"] == "simulated"                                                      # the receiver refuses it; the label travels with it
