"""INDEPENDENT verification (gate stage round 10): the hostile route sweep (545 routes) run ONCE under a synthetic activation record WITH the runtime audit hook active and the application root equal to the activated
tree (so ``data/user``, ``reports`` ... are the allowed roots, not a system temporary directory). Counts exercised / unexercised, checks every 200 answer against the display limits, and lists every refusal the audit hook
raised during the sweep (a refusal of a legitimate application write is a defect of the guard). The activated tree lives under the user's home (not /tmp, which the guard allows) and the working directory is the tree.
Outbound sockets are blocked from the first request. NOT written by the implementer; synthetic data only; nothing is written to config/ of the repository."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_testing
from src.webapp import server
from src.utils.config import load_config
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.test_webapp import _default, _fetch
from tests.app_roots import isolated_root
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r8_routes import _hit, _iso, _numeric_leaves, no_outbound, refused, sweep2  # noqa: F401


@pytest.fixture()
def home_tree():
    base = Path.home() / ".gate10_scratch"
    base.mkdir(exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=base))
    make_activated_tree(d)
    _ROOT["root"] = isolated_root(d, load_config())                        # built BEFORE the record is in force (the application root IS the activated tree)
    old = os.getcwd()
    os.chdir(d)
    try:
        with gate_testing.use_root(d):
            yield d
    finally:
        os.chdir(old)
        AG.refresh()
        shutil.rmtree(d, ignore_errors=True)


_CACHE: dict = {}
_ROOT: dict = {}


def _run_sweep(home_tree):
    if _CACHE:
        return _CACHE
    from collections import Counter

    config = load_config()
    root = _ROOT["root"]
    appx = App(config, builder=UniverseBuilder(config, TickerStore(home_tree / "prices", fetch=_fetch), default_loader=_default), root=root)
    AG.install(); AG.refresh(); AG.LOG.clear(); AG.COUNTS["refused"] = 0
    r = server.start(appx, "127.0.0.1", 0)
    try:
        res = sweep2(appx, r)
    finally:
        r.stop()
    answered = {p: v[1] for p, v in res.items() if v[0] == "answered"}
    ok = {p for p, (st, _b) in answered.items() if st == 200}
    ref = {p for p, (st, b) in answered.items() if refused(st, b)}
    stop = {p for p, (st, _b) in answered.items() if st == 400}
    gone = {p for p, (st, _b) in answered.items() if st == -1}
    skipped = {p for p, v in res.items() if v[0] == "skipped"}
    other = {p: st for p, (st, _b) in answered.items() if st not in (200, 400, -1) and p not in ref}
    print(f"R10_SWEEP routes={len(res)} exercised={len(ok) + len(ref)} answered_200={len(ok)} licence_refused={len(ref)} stopped_at_400={len(stop)} timeout={len(gone)} skipped={len(skipped)} other={other}")
    print("R10_SWEEP_UNEXERCISED", json.dumps({"skipped": sorted(skipped), "timeout": sorted(gone)}, sort_keys=True))
    from collections import Counter
    print("R10_HOOK_REFUSALS", AG.COUNTS["refused"], json.dumps(Counter((e[1], os.path.relpath(os.path.dirname(e[2]), str(home_tree)) if e[2].startswith(str(home_tree)) else e[2][:60]) for e in list(AG.LOG) if e[3].startswith("refused")).most_common(30)))
    print("R10_HOOK_LOGGED", AG.COUNTS["logged"], json.dumps([(e[1], e[2][:60]) for e in list(AG.LOG) if e[3] == "logged"][:20]))
    bulk = {}
    for p in sorted(ok):
        try:
            payload = json.loads(answered[p][1])
        except ValueError:
            continue
        n, lg = _numeric_leaves(payload), gate.longest_series(payload)
        if n > gate.DISPLAY_MAX_POINTS or lg > gate.DISPLAY_MAX_POINTS:
            bulk[p] = (gate.route_class(p), n, lg)
    print("R10_SWEEP_BULK", json.dumps(bulk, sort_keys=True))
    _CACHE.update(res=res, ok=ok, answered=answered, refused_events=[e for e in list(AG.LOG) if e[3].startswith("refused")], n_refused=AG.COUNTS["refused"])
    return _CACHE


def test_sweep_counts_and_every_answer_is_inside_its_display_limit(home_tree, no_outbound):  # noqa: F811
    c = _run_sweep(home_tree)
    res, ok, answered = c["res"], c["ok"], c["answered"]
    assert len(res) >= 540
    for p in ok:
        if gate.route_class(p) == "display":
            lim = gate.display_limit(p)
            assert _numeric_leaves(json.loads(answered[p][1])) <= lim[0], p
        if gate.route_class(p) is None:
            assert _numeric_leaves(json.loads(answered[p][1])) <= gate.DISPLAY_TOTAL_POINTS, p


@pytest.mark.xfail(strict=True, reason="R10-L1/L2: with the application root equal to the activated tree the runtime guard refused 53 legitimate writes of the application during the sweep (51 x creating the ML Lab registry under artifacts/ml, 2 x the benchmark gate ledger under benchmarks/)")
def test_the_runtime_guard_refuses_no_legitimate_application_write_during_the_sweep(home_tree, no_outbound):  # noqa: F811
    c = _run_sweep(home_tree)
    assert c["n_refused"] == 0, [(e[1], e[2][-60:]) for e in c["refused_events"][:5]]
