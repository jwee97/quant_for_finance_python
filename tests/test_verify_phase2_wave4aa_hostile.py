"""Wave 4aa INDEPENDENT verification: hostile bodies on /api/tsresearch/arima, /statespace and /dfm (4xx never 5xx), lone surrogate, huge numbers, duplicate keys, deep nesting, invalid UTF-8, and the exact DFM replication cap
(2e7). Synthetic data only, no network."""
from __future__ import annotations

import json

import pytest

from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401

AR, SS, DFM = "/api/tsresearch/arima", "/api/tsresearch/statespace", "/api/tsresearch/dfm"
FIELDS = {AR: ["dgp", "n", "phi", "theta", "p", "d", "q", "trend", "steps", "alpha", "lags", "missing", "seed"],
          SS: ["n", "shift", "steps", "q", "seed", "missing", "model", "causal"],
          DFM: ["n_series", "n", "r_true", "rho", "kmax", "criterion", "n_factors", "factor_order", "missing_frac", "nowcast_h", "replications", "seed"]}
HOSTILE_RAW = ["1e400", "-1e400", "1e-400", "NaN", "Infinity", "-Infinity", "-0", "0.0", "1" + "0" * 400, '"\\ud800"', '"\\udfff"', '"\\u0000"', '"' + "a" * 100000 + '"', "[" * 5000 + "]" * 5000,
               '{"a":' * 5000 + "1" + "}" * 5000, "true", "null", '"\\u0661"', "1.0e0", "9007199254740993", "-9007199254740993", "2147483648", "1.5", '{"__proto__": 1}']


@pytest.mark.parametrize("route", [AR, SS, DFM])
def test_every_field_with_every_hostile_raw_value_is_4xx_or_a_valid_200_never_5xx(live, route):  # noqa: F811
    bad = []
    for f in FIELDS[route]:
        for v in HOSTILE_RAW:
            st, js = post(live, ('{"' + f + '": ' + v + "}").encode(), route)
            if st >= 500:
                bad.append((f, v[:30], st))
            if v in ("NaN", "Infinity", "-Infinity", "null", "true") and st == 200 and f != "causal":
                bad.append((f, v, "accepted", st))
    assert bad == [], bad


@pytest.mark.parametrize("route", [AR, SS, DFM])
def test_malformed_bodies_duplicate_keys_invalid_utf8_lone_surrogate_in_key_and_top_level_non_objects_are_4xx(live, route):  # noqa: F811
    for raw in (b'{"seed": 1, "seed": 2}', b'{"seed": 1, "\\u0073eed": 2}', b"\xff\xfe{}", b'{"\xed\xa0\x80": 1}', '{"\\ud800": 1}'.encode(), b"{", b"[]", b"null", b'"x"', b"1", b"{}{}", b'{"seed": 1}\x00',
                b"[" * 5000, b'{"a":' * 5000, b'{"seed": 1e999}', b'{"unknown_field": 1}', b'{"SEED": 1}'):
        st, _ = post(live, raw, route)
        assert 400 <= st < 500, (route, raw[:40], st)


def test_dfm_replication_budget_is_exact_at_2e7(live):  # noqa: F811
    assert 40 * 50 * 200 * 50 == 20_000_000 and 41 * 50 * 200 * 50 > 20_000_000
    assert post(live, {"n_series": 50, "n": 200, "replications": 41, "nowcast_h": 0}, DFM)[0] == 400
    st, js = post(live, {"n_series": 50, "n": 200, "replications": 40, "nowcast_h": 0}, DFM)
    assert st == 200 and js["selection_rates"]["replications"] == 40, js


def test_dfm_typed_errors_for_factors_not_smaller_than_the_panel(live):  # noqa: F811
    for body in ({"n_series": 10, "n": 100, "n_factors": 10, "kmax": 5}, {"n_series": 10, "n": 100, "kmax": 10}, {"n_series": 10, "n": 100, "n_factors": 0}):
        st, js = post(live, body, DFM)
        assert st == 400, (body, st)
    st, js = post(live, {"n_series": 10, "n": 100, "n_factors": 8, "kmax": 5}, DFM)
    assert st == 200, js                                  # 8 < 10 is allowed


def test_arima_route_range_edges_and_numbers_equal_the_library(live):  # noqa: F811
    import numpy as np
    import pandas as pd
    from src.econometrics.arima import fit_arima
    from src.webapp.tsresearch_arima import simulate_arma
    assert post(live, {"n": 99}, AR)[0] == 400 and post(live, {"n": 1501}, AR)[0] == 400 and post(live, {"p": 4}, AR)[0] == 400 and post(live, {"d": 3}, AR)[0] == 400
    st, js = post(live, {"n": 300, "p": 1, "d": 0, "q": 1, "seed": 88_400_001, "steps": 5}, AR)
    assert st == 200
    y, _ = simulate_arma("arma", 300, 0.6, 0.3, 88_400_001)
    r = fit_arima(y, (1, 0, 1), "c")
    assert js["loglik"] == pytest.approx(r.loglik, rel=1e-12) and js["ar"][0] == pytest.approx(float(r.ar[0]), rel=1e-12)
    assert len(js["forecast"]) == 5
