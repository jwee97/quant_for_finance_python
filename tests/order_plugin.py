"""Deterministic test-order shuffling and outcome recording, for the order-independence smoke (``scripts/test_order_smoke.py``). Load with ``-p tests.order_plugin``.

``--order-seed N`` shuffles the modules, then (inside each module) the classes and the test functions of each, with ``random.Random(N)``. Tests of one module stay together, so module-scoped fixtures are built once as in a
normal run (this is the grouping ``pytest-randomly`` keeps too); parametrised cases of one function stay in their original relative order. ``--order-report FILE`` writes ``{nodeid: outcome}`` (the worst outcome over
setup, call and teardown) as JSON when the session ends. The plugin changes nothing unless one of the options is given.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

_RANK = {"passed": 0, "skipped": 1, "xfailed": 1, "xpassed": 2, "failed": 3, "error": 4}


def pytest_addoption(parser):
    g = parser.getgroup("order")
    g.addoption("--order-seed", type=int, default=None, help="shuffle modules, classes and functions with this seed")
    g.addoption("--order-report", default=None, help="write {nodeid: outcome} as JSON here")


def pytest_collection_modifyitems(config, items):
    seed = config.getoption("--order-seed")
    if seed is None:
        return
    rng = random.Random(seed)
    modules: dict = defaultdict(list)
    for item in items:
        modules[item.module.__name__ if getattr(item, "module", None) else item.nodeid.split("::")[0]].append(item)
    keys = sorted(modules)
    rng.shuffle(keys)
    out = []
    for key in keys:
        groups: dict = defaultdict(lambda: defaultdict(list))                    # class -> function -> cases (in their original order)
        for item in modules[key]:
            cls = item.cls.__name__ if getattr(item, "cls", None) else ""
            groups[cls][getattr(item, "originalname", None) or item.name].append(item)
        classes = sorted(groups)
        rng.shuffle(classes)
        for cls in classes:
            names = sorted(groups[cls])
            rng.shuffle(names)
            for name in names:
                out.extend(groups[cls][name])
    items[:] = out


def pytest_configure(config):
    config._order_outcomes = {}


def pytest_report_teststatus(report, config):
    outcome = report.outcome
    if hasattr(report, "wasxfail"):
        outcome = "xfailed" if report.skipped else "xpassed"
    elif outcome == "failed" and report.when != "call":
        outcome = "error"
    seen = config._order_outcomes
    if report.when == "call" or outcome in ("failed", "error") or (report.when == "setup" and outcome == "skipped"):
        old = seen.get(report.nodeid)
        if old is None or _RANK[outcome] > _RANK[old]:
            seen[report.nodeid] = outcome
    return None


def pytest_sessionfinish(session, exitstatus):
    path = session.config.getoption("--order-report")
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(sorted(session.config._order_outcomes.items())), fh, indent=0)
