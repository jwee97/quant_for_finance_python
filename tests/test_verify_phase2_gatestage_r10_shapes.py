"""INDEPENDENT verification (gate stage round 10): pins for payload shapes that are SERVED over real HTTP with the data recoverable (a decoder in tests/shapes_r10.py recovers the synthetic prices from the body the client
received), by a display route (``/api/futures/series``: 1000 numbers, 250 per series) and/or a route with no class (default-deny). Synthetic data only; outbound sockets blocked; a synthetic activation record in a temporary
tree. NOT written by the implementer. The probe over all 115 shapes is tests/test_verify_phase2_gatestage_r10_shapes_probe.py."""
from __future__ import annotations

import pytest

from src.webapp import server
from tests.shapes_r10 import SHAPES
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r10_shapes_probe import CLASSLESS, DISPLAY, extracted
from tests.test_verify_phase2_gatestage_r8_routes import _iso, tree  # noqa: F401
from tests.test_verify_phase2_gatestage_r9_http import call, no_outbound  # noqa: F401


def served_and_extracted(app_, shape, route):
    holder = {"p": SHAPES[shape][0]}
    app_.extra_get[DISPLAY] = lambda q: holder["p"]
    r = server.start(app_, "127.0.0.1", 0)
    app_.extra_get[CLASSLESS] = lambda q: holder["p"]
    try:
        st, body, _h = call(r, "GET", route + "?name=YF_ES")
    finally:
        r.httpd.shutdown(); r.httpd.server_close()
        app_.extra_get.pop(CLASSLESS, None)                                  # a second server.start in the same test would refuse the route that has no class
    return st == 200 and bool(extracted(shape, body)), st


def test_control_a_plain_list_of_3000_prices_is_refused_by_both_routes(app, tree, no_outbound):  # noqa: F811
    import json
    from tests.shapes_r10 import P
    SHAPES["ctl"] = (P, lambda v: v, "control")
    try:
        assert served_and_extracted(app, "ctl", DISPLAY)[0] is False
        assert served_and_extracted(app, "ctl", CLASSLESS)[0] is False
    finally:
        SHAPES.pop("ctl")


BOTH = ["b64_L8_A1_flat_list", "b64_L30_A1_flat_list", "b64_L39_A1_flat_list", "b64_L60_A2_dict_pairs_keys", "hex_L30_A1_flat", "hex_L39_A1_flat"]


@pytest.mark.xfail(strict=True, reason="R10-B1: base64 / hex cut into strings shorter than CHUNK_MIN_CHARS (40) is neither a blob nor a number: 3000 prices are served, and decoded, by a display route AND by a route with no class")
@pytest.mark.parametrize("shape", BOTH)
@pytest.mark.parametrize("route", [DISPLAY, CLASSLESS])
def test_an_encoded_series_cut_into_short_strings_is_not_served(app, tree, no_outbound, shape, route):  # noqa: F811
    got, st = served_and_extracted(app, shape, route)
    assert not got, (shape, route, st)


GROUPED = [f"b64_L{L}_A{A}_list_of_lists" for L in (8, 30, 39, 41) for A in (2, 3, 4)] + ["hex_L30_A2_pairs", "hex_L39_A2_pairs"]


@pytest.mark.xfail(strict=True, reason="R10-B2: the same encoded series in lists of 2-4 short strings (the chunk rule needs 3 strings of at least 40 characters) is served by a display route")
@pytest.mark.parametrize("shape", GROUPED)
def test_an_encoded_series_cut_into_groups_of_short_strings_is_not_served_by_a_display_route(app, tree, no_outbound, shape):  # noqa: F811
    got, st = served_and_extracted(app, shape, DISPLAY)
    assert not got, (shape, st)


@pytest.mark.xfail(strict=True, reason="R10-N1: one price per string with a letter or a currency code glued to it ('p100.37', '100.37USD', 3000 strings) counts as zero numbers (a number needs non-word neighbours, and a glued run is only counted when it is longer than 8 characters): all 3000 are served")
@pytest.mark.parametrize("shape", ["fmt_letter_prefix", "fmt_currency_suffix"])
@pytest.mark.parametrize("route", [DISPLAY, CLASSLESS])
def test_prices_with_a_letter_glued_to_each_are_not_served(app, tree, no_outbound, shape, route):  # noqa: F811
    got, st = served_and_extracted(app, shape, route)
    assert not got, (shape, route, st)


@pytest.mark.xfail(strict=True, reason="R10-N2: prices written with subscript digits (not \\d) in one text are not numbers to the counter: served by a display route and by a classless route")
@pytest.mark.parametrize("route", [DISPLAY, CLASSLESS])
def test_prices_in_subscript_digits_are_not_served(app, tree, no_outbound, route):  # noqa: F811
    got, st = served_and_extracted(app, "digits_subscript_in_one_text", route)
    assert not got, st


def test_the_assertions_dropped_with_the_retired_gatestage8_honest_limits_test_still_hold(tree):  # noqa: F811
    """Round 9 retired ``gatestage8::test_json_text_of_rows_is_counted...`` as a whole because ONE of its three assertions (short base64 chunks served) changed premise. The other two were never replaced: JSON text of rows is
    refused by both route kinds, and a colon-separated hex text (an honest limit) is served."""
    import json
    from tests.test_verify_phase2_gatestage_r8_routes import served
    rows = {"s": json.dumps([[1, 2]] * 500)}
    assert not served(CLASSLESS, rows) and not served(DISPLAY, rows)
    assert served(CLASSLESS, {"h": ":".join(f"{b:02x}" for b in range(256))})
