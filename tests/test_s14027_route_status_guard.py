"""S14.0.27 (A-001), round 5: ONE central guard over the route tables. Every ML / research / evidence route that could read a saved experiment is classified in ``webapp/status_policy.ROUTES``; a route
without a decision fails this test, a ``refuse`` / ``label`` route must be wrapped, a ``native`` route must reach the status helper in its own source (or in a ``self.`` method it calls)."""
from __future__ import annotations

import inspect
import re
import warnings

import pytest

from src.webapp import status_policy as sp

TOKENS = ("_downstream_label", "downstream_benchmark_status", "refuse_unvalidated", "vs.gate", "statuses_of", "benchmark_status_of", "_status_of", "_exp_status", "validation_status", "acknowledge_unvalidated",
          "promotion_check", "approve_deployment", "combine_experiments", "exploratory_", "benchmark_promotion_block", "unvalidated")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch

    warnings.filterwarnings("ignore")
    config = load_config()
    root = tmp_path_factory.mktemp("guardapp")
    return App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("guardpx"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))


def routes_of(app) -> set:
    return {(m, p) for m, t in (("GET", app.extra_get), ("POST", app.extra_post)) for p in t if p.startswith(sp.PREFIXES) or (m, p) in sp.ROUTES}      # round 6: a classified route outside the prefixes counts too


def unclassified(routes: set, table: dict) -> list:
    return sorted(routes - set(table))


def _source_with_helpers(fn) -> str:
    f = inspect.unwrap(fn)
    src = inspect.getsource(f)
    owner = getattr(f, "__self__", None)
    for name in set(re.findall(r"self\.(_?\w+)\(", src)):
        m = getattr(owner, name, None)
        if m is not None and inspect.ismethod(m):
            try:
                src += inspect.getsource(m)
            except (OSError, TypeError):
                pass
    return src


def test_every_ml_research_evidence_route_is_classified(app):
    assert unclassified(routes_of(app), sp.ROUTES) == []


def test_a_new_route_without_a_decision_fails_the_guard(app):
    fake = routes_of(app) | {("POST", "/api/ml/brand-new-evidence-route")}
    assert unclassified(fake, sp.ROUTES) == [("POST", "/api/ml/brand-new-evidence-route")]


def test_every_classified_route_is_registered(app):
    assert sorted(set(sp.ROUTES) - routes_of(app)) == []


def test_refuse_and_label_routes_are_wrapped_and_native_routes_reach_the_status_helper(app):
    bad = []
    for (method, path), (rule, arg) in sp.ROUTES.items():
        fn = (app.extra_get if method == "GET" else app.extra_post)[path]
        if rule in ("refuse", "label"):
            if getattr(fn, "status_rule", None) != rule:
                bad.append((method, path, "not wrapped"))
        elif rule == "native":
            if ":" in arg and not arg.startswith("a "):                                         # "module:function": the library function that applies the rule must reach the helper
                import importlib

                mod, _, name = arg.partition(":")
                obj = importlib.import_module(mod)
                for part in name.split("."):
                    obj = getattr(obj, part)
                text = inspect.getsource(obj)
            else:
                text = _source_with_helpers(fn)
            if not any(t in text for t in TOKENS):
                bad.append((method, path, "no status helper in the handler source"))
        elif rule == "exempt":
            assert isinstance(arg, str) and len(arg) > 10, (path, "an exemption names its reason")
        else:
            bad.append((method, path, "unknown rule " + rule))
    assert bad == []


def test_the_acknowledge_flag_is_the_json_boolean_on_every_route_that_checks_a_body(app):
    from src.webapp.api import ApiError

    with pytest.raises(ApiError, match="acknowledge_unvalidated must be true or false"):
        app.extra_post["/api/evidence/sequential/series"]({"experiment": "x", "acknowledge_unvalidated": "yes"})
