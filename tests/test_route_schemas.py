"""S21.0.15: the 34 legacy POST routes refuse unknown body keys (``src/webapp/route_schemas.py``) without breaking the keys the pages and the documented clients send."""

from __future__ import annotations

import re
import pathlib

import pytest

from src.webapp import route_schemas as rs
from src.webapp.api import ApiError
from tests.test_pfe_api import app  # noqa: F401

STATIC = pathlib.Path(__file__).resolve().parents[1] / "src" / "webapp" / "static"


def test_the_table_names_34_registered_routes_and_each_handler_carries_its_keys(app):
    keys = rs.post_keys()
    assert len(keys) == 34
    for path, allowed in keys.items():
        assert path in app.extra_post, path
        assert app.extra_post[path].strict_keys == allowed


@pytest.mark.parametrize("path", sorted(rs.post_keys()))
def test_unknown_key_and_garbage_kind_are_refused_before_the_handler_runs(app, path):
    with pytest.raises(ApiError, match="no setting 'zz_unknown'"):
        app.extra_post[path]({"zz_unknown": 1})
    with pytest.raises(ApiError):
        app.extra_post[path]({"kind": ["x"]})
    if path != "/api/storage/cache/clear":                                              # the one route whose own setting is called kind (the cache's name, a text)
        with pytest.raises(ApiError):
            app.extra_post[path]({"kind": "mean_variance"})                            # the others have no kind: a name is an unknown key, not ignored


def test_the_keys_the_pages_add_to_every_request_are_accepted():
    keys = rs.post_keys()
    for path, allowed in keys.items():
        if re.match(r"^/api/(options|futures|crypto)/", path):
            assert "data_mode" in allowed, path                                          # app.js adds it to every body of those tabs
        if path.startswith("/api/fund/"):
            assert "db" in allowed, path                                                 # FD.send adds the Fundamentals tab's database
    for path in ("/api/forecast/run", "/api/scenarios/run", "/api/regime/run"):
        assert {"classes", "start", "source", "refresh", "session"} <= keys[path]       # Q.universeBody()


def test_the_pages_bodies_are_inside_the_tables():
    """The literal bodies the pages post to a few of the routes (read from the scripts) use only table keys."""
    keys = rs.post_keys()
    probes = {"/api/forecast/run": "static/forecast.js", "/api/scenarios/run": "static/scenarios.js", "/api/regime/run": "static/regime.js", "/api/signals/settings": "static/signals.js", "/api/rates/dynamic": "static/rates.js"}
    for path, js in probes.items():
        text = (STATIC.parent / js).read_text(encoding="utf-8")
        assert path in text
    forecast = (STATIC / "forecast.js").read_text(encoding="utf-8")
    body = re.search(r"return \{ classes: u\.classes(.*?)\};", forecast, re.S).group(0)
    used = set(re.findall(r"(\w+): ", body))
    assert used <= keys["/api/forecast/run"], used - keys["/api/forecast/run"]


def test_an_unregistered_route_in_the_table_is_an_error():
    class Stub:
        extra_post: dict = {}

    with pytest.raises(RuntimeError, match="not registered"):
        rs.enforce_post_schemas(Stub())
