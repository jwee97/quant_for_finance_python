"""Round-2 verification of the S12 fixes through the API and the page: the scenario override path (a typed number is never labelled with the platform's evidence), the evidence record structure, n_boot semantics, request cost of the
overlap view, the static-LRMES values through SRISK against an independent high-precision value, and the page showing the override."""

from __future__ import annotations

import math
import time

import pytest

from src.systemic import measures as ms
from src.webapp.api import ApiError
from src.webapp.systemic_api import SystemicApi
from tests.test_verify_systemic_api import app, call  # noqa: F401  (module fixture)
from tests.test_verify_systemic_browser import CARD, _open, _run, _tab, live  # noqa: F401
from tests.test_webapp_assets_ml import _safe, wait
from tests.test_webapp_browser import browser  # noqa: F401


def row(r, name):
    return next(p for p in r["parameters"] if p["name"] == name)


# ------------------------------------------------------------------------------------------------------------------------------------ scenario override path
def test_a_typed_number_is_never_labelled_with_the_platforms_evidence_but_the_platforms_own_estimate_is(app):  # noqa: F811
    base = _safe(call(app, "scenario", {"calibrate_from_platform": True, "include_engine": False}))
    cal = base["calibration"]["vol_daily"]
    assert row(base, "vol_daily")["status"] == "calibrated" and row(base, "correlation")["status"] == "calibrated" and base["calibration"]["overridden_by_user"] == []
    for v in (0.1, 0.0115, round(cal, 4), round(cal, 6), cal * 1.001, 0.02):
        r = _safe(call(app, "scenario", {"values": {"vol_daily": v}, "calibrate_from_platform": True, "include_engine": False}))
        assert row(r, "vol_daily")["status"] == "hypothetical" and row(r, "vol_daily")["evidence"] is None and row(r, "vol_daily")["value"] == v, v
        assert r["calibration"]["overridden_by_user"] == ["vol_daily"] and any("stays HYPOTHETICAL" in c for c in r["caveats"])
        assert row(r, "correlation")["status"] == "calibrated"                                      # the other estimate is still the platform's own
    # the platform's own number typed back in full precision (or to 9 digits) is the platform's estimate: still calibrated
    for v in (cal, round(cal, 9)):
        r = _safe(call(app, "scenario", {"values": {"vol_daily": v}, "calibrate_from_platform": True, "include_engine": False}))
        assert row(r, "vol_daily")["status"] == "calibrated" and r["calibration"]["overridden_by_user"] == []
    # both overridden: nothing is calibrated, the claim level stays hypothetical
    r = _safe(call(app, "scenario", {"values": {"vol_daily": 0.05, "correlation": 0.5}, "calibrate_from_platform": True, "include_engine": False}))
    assert r["calibration"]["overridden_by_user"] == ["vol_daily", "correlation"] and not any(p["status"] == "calibrated" for p in r["parameters"]) and r["presentation"]["claim_level"] == "hypothetical"
    # the platform estimate is unaffected by what the user typed
    assert r["calibration"]["vol_daily"] == pytest.approx(cal)


def test_the_users_own_evidence_still_works_and_remains_the_users_responsibility(app):  # noqa: F811
    ev = {"vol_daily": {"source": "my tick file", "data_window": "2020-2024", "method": "sample sd", "error": 0.0004}}
    r = _safe(call(app, "scenario", {"values": {"vol_daily": 0.02}, "evidence": ev, "calibrate_from_platform": True, "include_engine": False}))
    assert row(r, "vol_daily")["status"] == "calibrated" and row(r, "vol_daily")["evidence"]["source"] == "my tick file" and row(r, "vol_daily")["value"] == 0.02
    r2 = _safe(call(app, "scenario", {"values": {"vol_daily": 0.02}, "calibrate_from_platform": True, "include_engine": False}))
    assert row(r2, "vol_daily")["status"] == "hypothetical"


@pytest.mark.parametrize("bad", [{"source": True, "data_window": "w", "method": "m", "error": "e"}, {"source": "s", "data_window": 5, "method": "m", "error": "e"}, {"source": "s", "data_window": "w", "method": ["m"], "error": "e"},
                                 {"source": "s", "data_window": "w", "method": "m", "error": True}, {"source": "s", "data_window": "w", "method": "m", "error": -0.1}, {"source": "s", "data_window": "w", "method": "m", "error": ""},
                                 {"source": "  ", "data_window": "w", "method": "m", "error": 1}, {"source": "s", "data_window": "w", "method": "m"}, {"source": "s", "data_window": "w", "error": 1}, {"source": None, "data_window": "w", "method": "m", "error": 1}])
def test_malformed_evidence_is_downgraded_with_the_reason(app, bad):  # noqa: F811
    r = _safe(call(app, "scenario", {"evidence": {"depth_total": bad}, "include_engine": False}))
    p = row(r, "depth_total")
    assert p["status"] == "hypothetical" and "DOWNGRADED" in p["note"] and r["presentation"]["claim_level"] == "hypothetical"


@pytest.mark.parametrize("good", [{"source": "s", "data_window": "w", "method": "m", "error": "se 3%"}, {"source": "s", "data_window": "w", "method": "m", "error": 0.03}, {"source": "s", "data_window": "w", "method": "m", "error": 0}])
def test_well_formed_evidence_is_accepted_and_marked_self_reported_in_the_docs(app, good):  # noqa: F811
    r = _safe(call(app, "scenario", {"evidence": {"depth_total": good}, "include_engine": False}))
    assert row(r, "depth_total")["status"] == "calibrated"
    assert r["presentation"]["claim_level"] == "hypothetical" and r["presentation"]["is_prediction"] is False


# ------------------------------------------------------------------------------------------------------------------------------------ n_boot and cost
def test_n_boot_is_zero_or_at_least_two_in_every_route(app):  # noqa: F811
    for body in ({"kind": "covar", "method": "empirical_band"}, {"kind": "covar", "method": "quantreg"}, {"kind": "mes"}):
        base = {"n_obs": 300, "seed": 1, **body}
        zero = call(app, "measure", {**base, "n_boot": 0})
        assert "bootstrap" not in zero.get("estimates", {}) and "bootstrap_se" not in zero.get("result", {})
        with pytest.raises(ApiError) as e:
            call(app, "measure", {**base, "n_boot": 1})
        assert "at least 2" in str(e.value)
        for nb in (2, 3, 9, 10):
            r = _safe(call(app, "measure", {**base, "n_boot": nb}))
            blob = r["estimates"]["bootstrap"] if body["kind"] == "covar" else r["result"]
            assert blob
            if body["kind"] == "mes":
                assert math.isfinite(r["result"]["bootstrap_se"])
            else:
                assert all(math.isfinite(v) for b in blob.values() for v in (b["covar_se"], b["delta_covar_se"]))
        for bad in (-1, 2.5, True, "3", None, float("nan"), 201):
            with pytest.raises(ApiError):
                call(app, "measure", {**base, "n_boot": bad})


def test_overlap_at_the_caps_is_answered_in_seconds_and_the_estimate_is_honest(app):  # noqa: F811
    body = {"kind": "overlap", "system": {"n_agents": 2000, "n_assets": 20}}
    est = SystemicApi(app)._est_firesale(body)
    t0 = time.time()
    r = call(app, "firesale", body)
    sync = not (isinstance(r, dict) and "job" in r)
    if not sync:
        r = wait(app, r)["result"]
    wall = time.time() - t0
    assert _safe(r)["view"] == "overlap"
    assert est <= 6.0 and sync and wall < 6.0, (est, sync, wall)                    # declared synchronous: it must answer well inside the synchronous limit
    assert wall < 4 * est + 1.0                                                      # the estimate is within a small factor of the measured time (it was 0.05 s against 6.3 s)
    for bad in ({"n_agents": 1}, {"n_agents": 5000}, {"n_agents": True}, {"n_agents": "40"}, {"n_agents": 2.5}, {"n_assets": 21}, {"n_agents": None}):
        with pytest.raises(ApiError):
            call(app, "firesale", {"kind": "overlap", "system": bad})


# ------------------------------------------------------------------------------------------------------------------------------------ LRMES through SRISK
def test_srisk_static_lrmes_equals_the_independent_high_precision_value_where_it_is_below_the_cap(app):  # noqa: F811
    import mpmath as mp
    mp.mp.dps = 50
    for sm, si, rho, h, C in [(0.01, 0.02, 0.7, 1, 0.4), (0.0005, 0.001, 0.5, 1, 0.4), (0.015, 0.02, 0.7, 126, 0.4), (0.01, 0.02, 0.5, 3, 0.3)]:
        c = mp.log(1 - C) / mp.sqrt(h)
        z = c / sm
        ref = float(mp.sqrt(h) * (rho * si / sm) * sm * mp.npdf(z) / mp.ncdf(z))
        r = _safe(call(app, "measure", {"kind": "srisk", "lrmes_method": "static_normal", "sd_m": sm, "h": h, "decline": C, "firms": [{"name": "C", "equity": 50, "debt": 800, "sd_i": si, "rho": rho}]}))
        lr = r["result"]["rows"][0]["lrmes"]
        assert 0 <= ref <= 1.0 and lr == pytest.approx(ref, rel=1e-9), (sm, si, rho, h, C)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): when the static approximation (4), an expected LOG loss, exceeds 1 (e.g. sd_i 3%, rho 0.9, h 1: 1.38; sd_i 8%, h 126: 2.12) the SRISK route silently caps LRMES at 1 with no warning or note; "
                                       "the value shown is not the formula's, and the cap is an undisclosed choice (a loss above 100% is impossible for an arithmetic return, but the reply must say so)")
def test_a_capped_static_lrmes_is_disclosed(app):  # noqa: F811
    r = _safe(call(app, "measure", {"kind": "srisk", "lrmes_method": "static_normal", "sd_m": 0.01, "h": 1, "decline": 0.4, "firms": [{"name": "C", "equity": 50, "debt": 800, "sd_i": 0.03, "rho": 0.9}]}))
    assert ms.lrmes_static_normal(0.01, 0.03, 0.9, 1, 0.4) > 1.0 and r["result"]["rows"][0]["lrmes"] == 1.0
    text = str(r["warnings"]) + str(r["notes"]) + str(r.get("inputs_status", ""))
    import re
    assert re.search(r"\bcap(ped|s)?\b", text.lower()) or "exceeds 1" in text.lower()


# ------------------------------------------------------------------------------------------------------------------------------------ the page
def test_the_page_shows_a_typed_volatility_as_hypothetical_next_to_the_platform_estimate(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "scenario")
    pg.locator(f"{CARD} [data-key=calibrate]").check()
    pg.locator(f"{CARD} [data-key=p_vol_daily]").fill("0.1")
    text, err, _ = _run(pg)
    assert err is None
    assert pg.locator("[data-role=sys-status-badge][data-status=calibrated]").count() >= 1                  # correlation keeps the platform's evidence
    assert "stays HYPOTHETICAL" in pg.locator(CARD).text_content() or "HYPOTHETICAL" in text
    assert pg.locator("[data-role=sys-claim]").get_attribute("data-level") == "hypothetical"
    pg.locator(f"{CARD} [data-key=p_vol_daily]").fill("")
    _run(pg)
    vol = pg.locator("[data-role=sys-param-table]").text_content()
    assert "daily returns" in vol and not pg.problems, pg.problems
    pg.close()
