"""Verifier's garbage fuzz over every new or changed integration route: bool / str / null / NaN / inf / 400-digit / list / dict / unknown field must give an ApiError (HTTP 400), never another exception (HTTP 500)
and never a success where the value is not valid for the declared field."""

from __future__ import annotations

import pytest

from src.webapp.api import ApiError
from tests.test_pfe_api import app  # noqa: F401

NAN, INF = float("nan"), float("inf")
BAD = {
    "number": [True, False, "1", "abc", None, NAN, INF, -INF, 10 ** 400, "9" * 400, [1], {"a": 1}, 1e999],
    "int": [True, False, "1", None, NAN, INF, 2.5, 10 ** 400, "9" * 400, [1], {"a": 1}],
    "check": [1, 0, "yes", "true", None, [], {}, 2.5],
    "select": [True, 1, None, ["a"], {}, "zz_not_an_option", "x" * 400, ""],
    "text": [True, 1, 2.5, None, [], {}, "x" * 200_001],
}
TARGETS = {
    "/api/pfengine/": {"construct": ["mean_variance", "max_sharpe", "robust", "distributional", "regime"], "constraints": ["constrained"], "validate": ["rates", "assets"]},
    "/api/alphaexp/": {"ic": ["cross_section", "time_series", "conditional", "decay"], "economics": ["turnover", "breakeven"], "combine": ["regime"]},
}
NEW_KEYS = {"asof", "regime_path_text", "regime_path_kind", "regime_path_ref", "use_systemic", "systemic_caps_text", "systemic_origin", "systemic_ref", "ext_signal_text", "ext_signal_origin", "ext_signal_ref", "signal",
            "tenors_text", "curve_level", "curve_slope", "rate_vol_bp", "corr_decay", "horizon", "capital", "max_notional", "dv01_limit", "use_net_dv01", "net_dv01_lo", "net_dv01_hi", "use_carry", "mu_method", "alpha_text",
            "alpha_asof", "alpha_ic", "alpha_origin", "alpha_ref", "scenarios", "density_model", "center", "n_scenarios"}


def cases(app):
    out = []
    for prefix, tabs in TARGETS.items():
        cat = app.extra_get[prefix + "catalog"]({})
        for tab, kids in tabs.items():
            for k in cat["tabs"][tab]:
                if k["id"] not in kids:
                    continue
                for f in k["fields"]:
                    if f["key"] in NEW_KEYS:
                        out.append((prefix, tab, k["id"], f["key"], f["type"]))
    return out


def test_every_new_field_of_every_changed_analysis_refuses_garbage_with_an_api_error(app):
    n_checked, accepted = 0, []
    for prefix, tab, kid, key, typ in cases(app):
        for v in BAD.get(typ, BAD["text"]):
            body = {"kind": kid, key: v}
            try:
                app.extra_post[prefix + tab](body)
            except ApiError:
                n_checked += 1
                continue
            accepted.append((prefix + tab, kid, key, typ, repr(v)[:30]))
    assert n_checked > 700, n_checked
    assert not accepted, accepted[:15]


def test_unknown_and_malformed_bodies_are_refused_on_every_integration_route(app):
    routes = ["/api/pfengine/construct", "/api/pfengine/constraints", "/api/pfengine/validate", "/api/alphaexp/ic", "/api/alphaexp/combine", "/api/integration/systemic_caps"]
    for r in routes:
        for body in ([], "kind", 5, True, [{"kind": "x"}], {"kind": None}, {"kind": True}, {"kind": ["mean_variance"]}, {"kind": "mean_variance", "zzz": 1}, {"kind": "mean_variance", "handoff": None},
                     {"kind": "mean_variance", "handoff": []}, {"kind": "mean_variance", "handoff": {}}, {"kind": "mean_variance", "handoff": {"id": None}}, {"": 1}, {"kind": "mean_variance", "kind2": 1}):
            if r.endswith("systemic_caps") and isinstance(body, dict) and "kind" in body and body["kind"] != "mean_variance":
                continue                                                                                    # pinned separately below
            try:
                out = app.extra_post[r](body)
            except ApiError:
                continue
            raise AssertionError((r, body, "accepted", str(out)[:100]))


@pytest.mark.parametrize("key, bad", [("measure", "x"), ("measure", True), ("origin", 1), ("values_text", 5), ("q", NAN), ("q", INF), ("q", 0.0), ("q", 0.9), ("q", "0.05"), ("base_cap", 0), ("base_cap", 1.5),
                                    ("strength", -0.1), ("strength", None), ("floor_cap", -1), ("asof", "x"), ("asof", 5), ("source", "user_file"), ("n_assets", 1000), ("n_obs", "100"), ("tickers", 5), ("zzz", 1)])
def test_systemic_caps_route_garbage(app, key, bad):
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({"source": "simulated", "n_assets": 5, "n_obs": 300, key: bad})


def test_systemic_caps_values_mode_garbage(app):
    base = {"source": "simulated", "n_assets": 5, "n_obs": 300, "measure": "values"}
    for txt in ("", "S1", "S1:", ":1", "S1:nan", "S1:inf", "S1:-1", "S1:1e999", "S1:1,S1:2,S2:1,S3:1,S4:1,S5:1", "S1:1,S2:1,S3:1,S4:1", "S1:1,S2:1,S3:1,S4:1,S5:1,S6:1", "S1:" + "9" * 400, ",,,", "S1:0,S2:0,S3:0,S4:0,S5:abc"):
        with pytest.raises(ApiError):
            app.extra_post["/api/integration/systemic_caps"]({**base, "values_text": txt})
    ok = app.extra_post["/api/integration/systemic_caps"]({**base, "values_text": "S1:0,S2:0,S3:0,S4:0,S5:0"})                      # all-zero loadings: nobody is capped below the base
    assert set(ok["caps"].values()) == {0.3}


@pytest.mark.xfail(strict=True, reason="DEFECT (S21.0.15): /api/integration/systemic_caps does not catch OverflowError, so an integer of 400 digits for any number field escapes validate() as an uncaught exception (HTTP 500) while the pfengine and alphaexp routes answer 400")
@pytest.mark.parametrize("key", ["base_cap", "strength", "floor_cap", "q"])
def test_systemic_caps_route_400_digit_integer_is_a_400_not_a_500(app, key):
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({"source": "simulated", "n_assets": 5, "n_obs": 300, key: 10 ** 400})


@pytest.mark.xfail(strict=True, reason="DEFECT (S21.0.15, low): a JSON null body is turned into an empty request by /api/integration/systemic_caps and answered with a computed default result; every other integration route refuses it")
def test_systemic_caps_route_null_body_is_refused(app):
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"](None)


@pytest.mark.xfail(strict=True, reason="DEFECT (S21.0.15, low): /api/integration/systemic_caps drops any 'kind' key whatever its value (True, None, a list, 'x'): the strict-schema rule 'unknown or mistyped keys are refused' is not applied to it")
@pytest.mark.parametrize("bad", [True, None, ["x"], "nonsense", 5])
def test_systemic_caps_route_refuses_a_mistyped_kind(app, bad):
    with pytest.raises(ApiError):
        app.extra_post["/api/integration/systemic_caps"]({"source": "simulated", "n_assets": 5, "n_obs": 300, "kind": bad})
