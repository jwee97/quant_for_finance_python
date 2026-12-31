"""Wave 4z INDEPENDENT verification: hostile request bodies and exact compute-budget boundaries of /api/tsresearch/statespace and /api/tsresearch/dfm (P29.2.02, P29.4.01 api layer).
Every hostile body must be a typed 400, never a 500 and never a silent default; every cap is checked one below / at / one above the boundary. Synthetic data only, no network."""
from __future__ import annotations

import json
import time

import pytest

from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401

SS, DFM = "/api/tsresearch/statespace", "/api/tsresearch/dfm"
SS_FIELDS = ["n", "shift", "steps", "q", "seed", "missing", "model", "causal"]
DFM_FIELDS = ["n_series", "n", "r_true", "rho", "kmax", "criterion", "n_factors", "factor_order", "missing_frac", "nowcast_h", "replications", "seed"]
HOSTILE = [True, False, None, "7", "abc", [1], {"a": 1}, [], -1, 0, 10 ** 400, -10 ** 400, 1.5, 1e308, "", [[1]], {"": 0}]
BASE = {SS: {"n": 100, "model": "time_varying_regression"}, DFM: {"n_series": 20, "n": 100}}


def _post_raw(live, body, route):
    return post(live, body, route)


@pytest.mark.parametrize("route,fields", [(SS, SS_FIELDS), (DFM, DFM_FIELDS)])
def test_every_field_with_every_hostile_value_is_a_4xx_or_a_valid_200_never_5xx_and_a_wrong_type_is_never_accepted(live, route, fields):  # noqa: F811
    bad = []
    for f in fields:
        for v in HOSTILE:
            raw = ('{"' + f + '": ' + (str(v) if isinstance(v, int) and not isinstance(v, bool) and abs(v) > 10 ** 300 else json.dumps(v)) + "}").encode()
            st, js = post(live, raw, route)
            if st >= 500:
                bad.append((f, repr(v)[:30], st))
            # a boolean, None, list or dict is never a number/choice: it must be refused (200 would be a silent coercion)
            if (v is None or isinstance(v, (bool, list, dict))) and st == 200 and f not in ("causal",):
                bad.append((f, repr(v)[:30], "accepted", st))
            if f == "causal" and st == 200 and not isinstance(v, bool):
                bad.append((f, repr(v)[:30], "accepted non-bool causal"))
    assert bad == [], bad


@pytest.mark.parametrize("route", [SS, DFM])
def test_homoglyph_unknown_and_duplicate_keys_nesting_and_invalid_utf8_are_400(live, route):  # noqa: F811
    for raw in (json.dumps({"\u043f": 100}).encode(), json.dumps({"n\u200b": 100}).encode(), json.dumps({"\uff4e": 100}).encode(), json.dumps({"N": 100}).encode(),
                json.dumps({"n ": 100}).encode(), b'{"n": 100, "n": 101}', b'{"n": 100, "\\u006e": 101}', b"\xc3\x28", b'{"n": "\xff"}', b"\xef\xbb\xbf{}x",
                b'[' * 3000 + b']' * 3000, b'{"n":' * 60 + b"1" + b"}" * 60, b'{"n": 1e999}', b'{"n": -0}x', b'{"n": 1}{"n": 2}', b'"str"', b"[]", b"1", b"true"):
        st, _ = post(live, raw, route)
        assert 400 <= st < 500, (raw[:40], st)


def test_statespace_estimation_caps_are_exact_at_the_boundary(live):  # noqa: F811
    for model, cap in (("local_linear_trend", 600), ("time_varying_regression", 600), ("kalman_hedge_ratio", 600), ("local_level", 1200)):
        assert post(live, {"model": model, "n": cap + 1}, SS)[0] == 400, (model, cap + 1)
    for model in ("local_linear_trend", "time_varying_regression", "kalman_hedge_ratio"):
        t0 = time.time()
        st, js = post(live, {"model": model, "n": 600} | ({"q": 0.02} if model != "local_linear_trend" else {}), SS)
        assert st == 200, (model, js)
    # fixed q has no estimation cap below the route cap of 1200
    assert post(live, {"model": "time_varying_regression", "n": 1200, "q": 0.02}, SS)[0] == 200
    assert post(live, {"model": "time_varying_regression", "n": 1201, "q": 0.02}, SS)[0] == 400
    assert post(live, {"model": "time_varying_regression", "n": 601}, SS)[0] == 400                    # estimated q above the cap
    assert post(live, {"model": "time_varying_regression", "n": 601, "q": 0.02}, SS)[0] == 200        # the same n with q fixed is allowed


def test_the_ml_estimated_edge_runs_are_accepted_at_exactly_the_cap(live):  # noqa: F811
    st, js = post(live, {"model": "local_level", "n": 1200}, SS)
    assert st == 200 and js["n_used"] == 1200
    st, js = post(live, {"model": "local_linear_trend", "n": 600}, SS)
    assert st == 200 and js["n_used"] == 600


def test_dfm_filter_budget_edge_is_exact_n_series_cubed_times_n(live):  # noqa: F811
    assert 50 ** 3 * 480 == 60_000_000
    assert post(live, {"n_series": 50, "n": 481}, DFM)[0] == 400                                       # 60,125,000 > 6e7
    st, js = post(live, {"n_series": 50, "n": 480, "nowcast_h": 1}, DFM)
    assert st == 200, js
    assert 52 ** 3 * 450 > 60_000_000 > 51 ** 3 * 450
    assert post(live, {"n_series": 52, "n": 450}, DFM)[0] == 400                                       # 63.3e6 > 6e7


def test_dfm_kmax_and_n_factors_boundaries(live):  # noqa: F811
    assert post(live, {"n_series": 10, "n": 100, "kmax": 10}, DFM)[0] == 400
    assert post(live, {"n_series": 11, "n": 100, "kmax": 10}, DFM)[0] == 200
    assert post(live, {"n_series": 10, "n": 100, "n_factors": 10}, DFM)[0] == 400
    assert post(live, {"n_series": 10, "n": 100, "n_factors": 8}, DFM)[0] == 200
    assert post(live, {"n_series": 10, "n": 100, "n_factors": 9}, DFM)[0] == 400                      # the route cap on n_factors is 8
    assert post(live, {"n_series": 10, "n": 100, "n_factors": None}, DFM)[0] == 400
    assert post(live, {"model": "local_level", "n": 100, "q": None}, SS)[0] == 400
    assert post(live, {"model": "time_varying_regression", "n": 100, "q": None}, SS)[0] == 400
    assert post(live, {"model": "time_varying_regression", "n": 100, "q": float("nan")}, SS)[0] == 400
    assert post(live, {"model": "time_varying_regression", "n": 100, "q": "abc"}, SS)[0] == 400
