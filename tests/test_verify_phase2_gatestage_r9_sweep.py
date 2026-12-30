"""INDEPENDENT verification (gate stage round 9): the schema-guided hostile route sweep run ONCE at the tip under a synthetic activation record with outbound sockets blocked from the first request (the r8 sweep
function and fixtures are reused; the 10-minute run is the only heavy test of round 9). It reports exercised / unexercised counts, measures what every 200 answer really returns against its route class, and checks the
r8 application defect ``/api/futures/margin`` (non-object position). NOT written by the implementer; synthetic data only."""
from __future__ import annotations

import json

import pytest

from src.dataplatform import gate
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r8_routes import _hit, _iso, _numeric_leaves, no_outbound, refused, sweep2, tree  # noqa: F401


def test_sweep_counts_and_nothing_bulk_is_served_from_a_display_or_classless_route(app, tree, no_outbound):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        res = sweep2(app, r)
        host, port = r.httpd.server_address
        margin = {}
        for body in ({"position": 5}, {"position": "x"}, {"position": [1, 2]}, {"position": None}):
            margin[json.dumps(body)] = _hit(host, port, r.token, "POST", "/api/futures/margin", body, 60)[0]
    finally:
        r.stop()
    answered = {p: v[1] for p, v in res.items() if v[0] == "answered"}
    ok = {p for p, (st, _b) in answered.items() if st == 200}
    ref = {p for p, (st, b) in answered.items() if refused(st, b)}
    stop = {p for p, (st, _b) in answered.items() if st == 400}
    gone = {p for p, (st, _b) in answered.items() if st == -1}
    skipped = {p for p, v in res.items() if v[0] == "skipped"}
    other = {p: st for p, (st, _b) in answered.items() if st not in (200, 400, -1) and p not in ref}
    print(f"R9_SWEEP routes={len(res)} exercised={len(ok) + len(ref)} answered_200={len(ok)} licence_refused={len(ref)} stopped_at_400={len(stop)} timeout={len(gone)} skipped={len(skipped)} other={other}")
    print("R9_SWEEP_UNEXERCISED", json.dumps({"skipped": sorted(skipped), "timeout": sorted(gone)}, sort_keys=True))
    print("R9_MARGIN", json.dumps(margin))
    bulk = {}
    for p in sorted(ok):
        try:
            payload = json.loads(answered[p][1])
        except ValueError:
            continue
        n, lg = _numeric_leaves(payload), gate.longest_series(payload)
        if n > gate.DISPLAY_MAX_POINTS or lg > gate.DISPLAY_MAX_POINTS:
            bulk[p] = (gate.route_class(p), n, lg)
    print("R9_SWEEP_BULK", json.dumps(bulk, sort_keys=True))
    assert len(res) >= 540
    for p in ok:
        if gate.route_class(p) == "display":
            lim = gate.display_limit(p)
            assert _numeric_leaves(json.loads(answered[p][1])) <= lim[0], p
        if gate.route_class(p) is None:
            assert _numeric_leaves(json.loads(answered[p][1])) <= gate.DISPLAY_TOTAL_POINTS, p
    assert all(v < 500 for v in margin.values()), margin
