"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001: a fresh battery of 46 handler idioms that read a saved experiment, fed to the static route scan (src/webapp/status_scan.py::reaches_experiment_store).
Developer-time guard only (an HTTP client cannot plant a route). Each test asserts the scan flags the handler; the ones that fail are pins (strict xfail, flip by decorator removal only). Synthetic; nothing is executed."""
from __future__ import annotations

import functools
import json
import operator
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.ml import registry as registry_module
from src.ml.registry import Registry
from src.webapp.status_scan import reaches_experiment_store as scan

REG = Registry(Path(tempfile.mkdtemp()))
ROOT = Path("not-used")
CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


@case
def partial_bound_reader(body):
    f = functools.partial(REG.get_experiment, body["id"]); return f()

@case
def alias_of_bound_method(body):
    f = REG.get_experiment; return f(body["id"])

@case
def getattr_literal(body):
    return getattr(REG, "get_experiment")(body["id"])

@case
def getattr_concatenated(body):
    return getattr(REG, "get_" + "experiment")(body["id"])

@case
def getattr_fstring(body):
    part = "experiment"; return getattr(REG, f"get_{part}")(body["id"])

@case
def dunder_getattribute(body):
    return REG.__getattribute__("get_experiment")(body["id"])

@case
def map_over_ids(body):
    return list(map(REG.get_experiment, body["ids"]))

@case
def list_comprehension(body):
    return [REG.get_experiment(i) for i in body["ids"]]

@case
def generator_next(body):
    return next(REG.get_experiment(i) for i in body["ids"])

@case
def reduce_call(body):
    return functools.reduce(lambda a, i: REG.get_experiment(i), body["ids"], None)

def _decorator(fn):
    @functools.wraps(fn)
    def inner(body):
        REG.get_experiment(body["id"]); return fn(body)
    return inner

@case
@_decorator
def reader_in_decorator(body):
    return {"ok": 1}

class _Callable:
    def __call__(self, body):
        return REG.get_experiment(body["id"])

@case
def callable_instance(body):
    return _Callable()(body)

class _Static:
    @staticmethod
    def go(body):
        return REG.get_experiment(body["id"])

    @classmethod
    def go2(cls, body):
        return REG.get_experiment(body["id"])

@case
def staticmethod_call(body):
    return _Static.go(body)

@case
def classmethod_call(body):
    return _Static.go2(body)

@case
def nested_def_called(body):
    def inner():
        return REG.get_experiment(body["id"])
    return inner()

@case
def lambda_in_dict(body):
    table = {"a": lambda b: REG.get_experiment(b["id"])}; return table["a"](body)

@case
def with_block(body):
    import contextlib
    with contextlib.suppress(Exception):
        return REG.get_experiment(body["id"])

@case
def try_except_wrapper(body):
    try:
        return REG.get_experiment(body["id"])
    except Exception:
        return {}

@case
def report_json_read_text(body):
    return json.loads((ROOT / "experiments" / body["id"] / "report.json").read_text())

@case
def open_os_path_join(body):
    with open(os.path.join(str(ROOT), "experiments", body["id"], "report.json")) as f:
        return json.load(f)

@case
def glob_reports(body):
    return [p.read_text() for p in ROOT.glob("experiments/*/report.json")]

@case
def sqlite_direct(body):
    return sqlite3.connect(str(REG.path)).execute("SELECT * FROM experiments WHERE id=?", (body["id"],)).fetchall()

@case
def private_connection(body):
    with REG._conn() as c:
        return c.execute("SELECT * FROM experiments").fetchall()

@case
def registry_report(body):
    return REG.report(body["id"])

@case
def leaderboard(body):
    return REG.leaderboard()

@case
def list_experiments(body):
    return REG.list_experiments(10)

@case
def fresh_registry_instance(body):
    return Registry(body["root"]).get_experiment(body["id"])

@case
def type_call(body):
    return type(REG).get_experiment(REG, body["id"])

@case
def unbound_method(body):
    return Registry.get_experiment(REG, body["id"])

@case
def module_attribute_registry(body):
    return registry_module.Registry(body["root"]).get_experiment(body["id"])

@case
def local_module_import_alias(body):
    import src.ml.registry as rr
    return rr.Registry(body["root"]).get_experiment(body["id"])

@case
def local_from_import_alias(body):
    from src.ml.registry import Registry as RR
    return RR(body["root"]).get_experiment(body["id"])

@case
def config_yaml_read(body):
    return yaml.safe_load((ROOT / "experiments" / body["id"] / "config.yaml").read_text())

@case
def fstring_path(body):
    return pd.read_parquet(f"{ROOT}/experiments/{body['id']}/returns.parquet")

@case
def percent_format_path(body):
    return pd.read_parquet("%s/experiments/%s/returns.parquet" % (ROOT, body["id"]))

@case
def str_format_path(body):
    return pd.read_parquet("{}/experiments/{}/returns.parquet".format(ROOT, body["id"]))

@case
def slash_join_list(body):
    return pd.read_parquet("/".join([str(ROOT), "experiments", body["id"], "returns.parquet"]))

@case
def joinpath_call(body):
    return pd.read_parquet(Path(ROOT).joinpath("experiments", body["id"], "returns.parquet"))

@case
def path_fstring_segment(body):
    return pd.read_parquet(ROOT / f"experiments/{body['id']}" / "returns.parquet")

@case
def attrgetter_reader(body):
    return operator.attrgetter("get_experiment")(REG)(body["id"])

@case
def helper_in_other_module(body):
    from tests._r9_scan_helpers import read_report_text
    return read_report_text(ROOT, body["id"])

@case
def facade_object_from_other_module(body):
    from tests._r9_scan_helpers import make_facade
    return make_facade(REG).row(body["id"])

@case
def tuple_unpacked_alias(body):
    a, b = REG.get_experiment, REG.report; return a(body["id"]), b(body["id"])

@case
def conditional_expression_reader(body):
    return (REG.get_experiment if body.get("x") else REG.report)(body["id"])

@case
def reader_stored_on_self_like_object(body):
    class H:
        pass
    h = H(); h.read = REG.get_experiment; return h.read(body["id"])

@case
def reader_returned_from_factory(body):
    def factory():
        return REG.get_experiment
    return factory()(body["id"])


def _plain(body):
    return REG.get_experiment(body["id"])


def _unrelated(body):
    return {"ok": 1}


def test_control_a_plain_handler_is_seen_and_an_unrelated_one_is_not():
    assert scan(_plain) and not scan(_unrelated)


_PINS = {
    "staticmethod_call": "R9-6: `Class.static(...)` : _static_attr returns the raw staticmethod object from the class __dict__ (not unwrapped), whose type is not a repository type, so the body is never scanned",
    "classmethod_call": "R9-6: same for a classmethod called on the class",
    "callable_instance": "R9-7: `Cls()(body)`: a call whose callee is itself a call (a constructed callable instance) is not resolved",
    "facade_object_from_other_module": "R9-7: `make_service(registry).row(id)`: the object returned by a factory is not resolved, so its method is never scanned",
    "local_from_import_alias": "R9-8: a function-local `from src.ml.registry import Registry as RR` then `RR(root).get_experiment(...)` is not recognised (the module-level alias and the function-local `import ... as` forms are)",
}
_CHARACTERISE = {                                                                   # contrived or non-evidence idioms, recorded and not pinned
    "dunder_getattribute": "a registry reader fetched by __getattribute__ with a literal name",
    "type_call": "type(registry).get_experiment(registry, id)",
    "config_yaml_read": "config.yaml carries the configuration, not a result; reading it is not flagged",
}


@pytest.mark.parametrize("name", [pytest.param(n, marks=[pytest.mark.xfail(strict=True, reason=_PINS[n])] if n in _PINS else []) for n in sorted(set(CASES) - set(_CHARACTERISE))])
def test_the_scan_flags_the_handler(name):
    assert scan(CASES[name]), name


@pytest.mark.parametrize("name", sorted(_CHARACTERISE))
def test_characterise_idioms_the_scan_does_not_flag(name):
    assert not scan(CASES[name]), (name, _CHARACTERISE[name])
