"""INDEPENDENT verification (gate stage round 10): FRESH payload shapes sent over REAL HTTP to a display route (``/api/futures/series``: 1000 numbers in total, 250 per series) and to a route with no class
(default-deny, 1000 numbers), under a synthetic activation record in a temporary tree, outbound sockets blocked. Each shape carries the synthetic prices and has a decoder (tests/shapes_r10.py): 'served' means HTTP 200
AND the decoder recovers the data from the body the client received. NOT written by the implementer; synthetic data only. This module is the PROBE (records outcomes, asserts the controls); the pins are in
tests/test_verify_phase2_gatestage_r10_shapes.py."""
from __future__ import annotations

import json
import os
import socket

import pytest

from src.webapp import server
from tests.shapes_r10 import CONTROLS, P, SHAPES
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r8_routes import _iso, tree  # noqa: F401
from tests.test_verify_phase2_gatestage_r9_http import call, no_outbound  # noqa: F401

DISPLAY, CLASSLESS = "/api/futures/series", "/api/zz/late"
LOSSY = ("digitrun", "bits", "alphabet")


def extracted(name, body):
    payload, dec, fam = SHAPES[name]
    try:
        d = dec(json.loads(body)) if dec else None
    except Exception:
        return False
    if d is None:
        return None
    return (d == P[:len(d)] and len(d) >= 250) or set(d) == set(P) or (fam in LOSSY + ("alphabet",) and len(d) >= 250) or (name.startswith("digits_subscript") and len(d) >= 250)


def probe(app_, tree_, no_outbound_):
    holder = {}
    app_.extra_get[DISPLAY] = lambda q: holder["p"]
    r = server.start(app_, "127.0.0.1", 0)
    app_.extra_get[CLASSLESS] = lambda q: holder["p"]
    out = {}
    try:
        items = [(k, v[0]) for k, v in SHAPES.items()] + [(k, v[0]) for k, v in CONTROLS.items()]
        for name, payload in items:
            holder["p"] = payload
            row = {}
            for kind, route in (("display", DISPLAY), ("classless", CLASSLESS)):
                st, body, _h = call(r, "GET", route + "?name=YF_ES")
                row[kind] = {"status": st, "bytes": len(body), "extracted": extracted(name, body) if st == 200 and name in SHAPES else None}
            out[name] = row
    finally:
        r.httpd.shutdown(); r.httpd.server_close()
    return out


def test_probe_records_every_shape(app, tree, no_outbound):  # noqa: F811
    out = probe(app, tree, no_outbound)
    path = os.environ.get("R10_SHAPES_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    for name, (payload, verdict) in CONTROLS.items():
        for kind in ("display", "classless"):
            st = out[name][kind]["status"]
            if kind == "classless" and name in ("ctl_251_in_one_series", "ctl_250_in_one_series", "ctl_exactly_1000_numbers_in_4_series_of_250"):
                continue                                                    # the 250 run limit is the display route's; a classless route is held to 1000 in total and refuses a list of lists as tabular
            assert (st == 200) == (verdict == "serve"), (name, kind, st)
