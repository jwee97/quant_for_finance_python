"""INDEPENDENT re-verification (round 10) of S14.0.27 vs amended A-001: 64 NEW handler idioms (not in the round 8 / 9 batteries) that read a saved experiment's status or result, fed to the static route scan
(src/webapp/status_scan.py::reaches_experiment_store). Developer-time tripwire only; nothing is executed. Each case asserts the scan flags the handler; cases the scan misses that a reviewer could write in good faith are
pins (strict xfail, flip by decorator removal only); contrived ones are characterised. Synthetic; no network."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib
import itertools
import operator
import tempfile
from pathlib import Path

import pytest

from src.ml import registry as registry_module
from src.ml.registry import Registry
from src.webapp.status_scan import reaches_experiment_store as scan

REG = Registry(Path(tempfile.mkdtemp()))
CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


# ---- decorators, partials, lambdas
def _deco_factory(tag):
    def deco(fn):
        @functools.wraps(fn)
        def inner(body):
            REG.get_experiment(body["id"]); return fn(body)
        return inner
    return deco

@case
@_deco_factory("x")
def decorator_with_argument(body):
    return {}

@case
def partial_of_method_with_kwargs(body):
    return functools.partial(REG.get_experiment, exp_id=body["id"])()

@case
def partialmethod_like_lambda_default(body):
    f = lambda i, r=REG: r.get_experiment(i); return f(body["id"])

@case
def lambda_immediately_invoked(body):
    return (lambda i: REG.get_experiment(i))(body["id"])

@case
def lambda_in_sorted_key(body):
    return sorted(body["ids"], key=lambda i: REG.get_experiment(i)["created"])

@case
def filter_with_reader(body):
    return list(filter(lambda i: REG.get_experiment(i), body["ids"]))

@case
def itertools_starmap(body):
    return list(itertools.starmap(REG.get_experiment, [(i,) for i in body["ids"]]))

@case
def methodcaller(body):
    return operator.methodcaller("get_experiment", body["id"])(REG)

@case
def dict_dispatch_table(body):
    table = {"row": REG.get_experiment}; return table[body["op"]](body["id"])

@case
def list_of_callables(body):
    fns = [REG.get_experiment]; return fns[0](body["id"])

@case
def tuple_of_callables_loop(body):
    for fn in (REG.get_experiment,):
        return fn(body["id"])

@case
def star_args_call(body):
    args = (body["id"],); return REG.get_experiment(*args)

@case
def kwargs_call(body):
    return REG.get_experiment(**{"exp_id": body["id"]})

# ---- getattr / dynamic
@case
def getattr_with_default(body):
    return getattr(REG, "get_experiment", None)(body["id"])

@case
def getattr_variable_name_from_constant(body):
    name = "get_experiment"; return getattr(REG, name)(body["id"])

@case
def getattr_format_name(body):
    return getattr(REG, "get_{}".format("experiment"))(body["id"])

@case
def getattr_join_name(body):
    return getattr(REG, "_".join(["get", "experiment"]))(body["id"])

@case
def vars_lookup(body):
    return vars(type(REG))["get_experiment"](REG, body["id"])

@case
def importlib_module_registry(body):
    m = importlib.import_module("src.ml.registry"); return m.Registry(body["root"]).get_experiment(body["id"])

@case
def importlib_getattr_class(body):
    cls = getattr(importlib.import_module("src.ml.registry"), "Registry"); return cls(body["root"]).get_experiment(body["id"])

@case
def dunder_import(body):
    m = __import__("src.ml.registry", fromlist=["Registry"]); return m.Registry(body["root"]).get_experiment(body["id"])

@case
def module_level_function_alias(body):
    fn = registry_module.Registry.get_experiment; return fn(REG, body["id"])

@case
def class_attribute_alias(body):
    R = registry_module.Registry; return R(body["root"]).benchmark_status_of(body["row"])

@case
def instance_copy_via_copy_module(body):
    import copy; return copy.copy(REG).get_experiment(body["id"])

# ---- context managers / async / classes
@case
def contextmanager_wrapped(body):
    with contextlib.ExitStack() as st:
        return REG.get_experiment(body["id"])

@case
def with_nested_suppress_else(body):
    with contextlib.suppress(KeyError):
        row = REG.get_experiment(body["id"])
    return row

@case
async def async_handler(body):
    return REG.get_experiment(body["id"])

@case
def asyncio_run_inner(body):
    async def inner():
        return REG.get_experiment(body["id"])
    return asyncio.run(inner())

@case
def to_thread_style(body):
    def work():
        return REG.get_experiment(body["id"])
    return functools.partial(work)()

class _View:
    def __init__(self, registry=None):
        self.registry = registry or REG

    def get(self, body):
        return self.registry.get_experiment(body["id"])

    def __call__(self, body):
        return self.get(body)

    @property
    def store(self):
        return REG

    @functools.cached_property
    def cached_store(self):
        return REG

@case
def class_based_view_method(body):
    return _View().get(body)

@case
def class_based_view_call(body):
    return _View()(body)

@case
def property_returning_registry(body):
    return _View().store.get_experiment(body["id"])

@case
def cached_property_returning_registry(body):
    return _View().cached_store.get_experiment(body["id"])

@case
def inherited_view(body):
    class Sub(_View):
        pass
    return Sub().get(body)

@case
def registry_subclass_instance(body):
    class R2(Registry):
        pass
    return R2(body["root"]).get_experiment(body["id"])

@case
def registry_in_dataclass_field(body):
    import dataclasses
    @dataclasses.dataclass
    class Box:
        reg: Registry
    return Box(REG).reg.get_experiment(body["id"])

@case
def registry_in_dict_of_services(body):
    services = {"reg": REG}; return services["reg"].get_experiment(body["id"])

@case
def registry_via_app_state(body):
    class App:
        pass
    app = App(); app.registry = REG; return app.registry.get_experiment(body["id"])

@case
def registry_via_closure(body):
    def make():
        r = REG
        def get(i):
            return r.get_experiment(i)
        return get
    return make()(body["id"])

@case
def registry_via_global_statement(body):
    global _G
    _G = REG; return _G.get_experiment(body["id"])

@case
def chained_method_on_result(body):
    return REG.get_experiment(body["id"]).get("status")

@case
def list_experiments_keyword(body):
    return REG.list_experiments(limit=5)

@case
def registry_leaderboard_call(body):
    return REG.leaderboard()

# ---- raw file / sqlite / pandas reads of experiment artefacts
@case
def pathlib_rglob(body):
    return list((Path(body["root"]) / "experiments").rglob("benchmark_status.json"))

@case
def read_bytes_report(body):
    return (Path(body["root"]) / "experiments" / body["id"] / "report.json").read_bytes()

@case
def open_with_format(body):
    with open("{}/experiments/{}/report.json".format(body["root"], body["id"])) as f:
        return f.read()

@case
def os_walk_experiments(body):
    import os
    return [f for _, _, fs in os.walk(str(Path(body["root"]) / "experiments")) for f in fs]

@case
def json_load_open_status(body):
    import json
    return json.load(open(Path(body["root"]) / "experiments" / body["id"] / "benchmark_status.json"))

@case
def pandas_read_parquet_preds(body):
    import pandas as pd
    return pd.read_parquet(Path(body["root"]) / "experiments" / body["id"] / "predictions.parquet")

@case
def pandas_read_csv_returns(body):
    import pandas as pd
    return pd.read_csv(Path(body["root"]) / "experiments" / body["id"] / "returns.csv")

@case
def sqlite_connect_registry_db(body):
    import sqlite3
    return sqlite3.connect(Path(body["root"]) / "registry.db").execute("SELECT * FROM experiments").fetchall()

@case
def sqlite_uri_readonly(body):
    import sqlite3
    return sqlite3.connect("file:%s/registry.db?mode=ro" % body["root"], uri=True).execute("SELECT status FROM status_facts").fetchall()

@case
def pandas_read_sql(body):
    import sqlite3, pandas as pd
    return pd.read_sql("SELECT * FROM experiments", sqlite3.connect(Path(body["root"]) / "registry.db"))

@case
def shutil_copy_report(body):
    import shutil
    return shutil.copy(Path(body["root"]) / "experiments" / body["id"] / "report.json", "/dev/null")

@case
def pathlib_iterdir_experiments(body):
    return [p.name for p in (Path(body["root"]) / "experiments").iterdir()]

@case
def glob_module(body):
    import glob
    return glob.glob(str(Path(body["root"]) / "experiments" / "*" / "report.json"))

@case
def yaml_safe_load_config(body):
    import yaml
    return yaml.safe_load((Path(body["root"]) / "experiments" / body["id"] / "config.yaml").read_text())

@case
def np_load_artifact(body):
    import numpy as np
    return np.load(Path(body["root"]) / "experiments" / body["id"] / "artifacts" / "w.npy")

# ---- helpers from modules
@case
def helper_module_import_inside(body):
    from tests._r9_scan_helpers import read_report_text
    return read_report_text(body["root"], body["id"])

@case
def helper_via_import_as(body):
    import tests._r9_scan_helpers as h
    return h.read_report_text(body["root"], body["id"])

@case
def helper_facade_two_levels(body):
    from tests._r9_scan_helpers import make_facade
    return make_facade(REG).row(body["id"])

@case
def helper_wrapped_in_lambda_list(body):
    from tests._r9_scan_helpers import read_report_text
    return [(lambda r, i: read_report_text(r, i))(body["root"], body["id"])]

@case
def reader_passed_as_argument(body):
    def apply(fn, i):
        return fn(i)
    return apply(REG.get_experiment, body["id"])

@case
def reader_passed_through_two_levels(body):
    def a(fn, i):
        return b(fn, i)
    def b(fn, i):
        return fn(i)
    return a(REG.get_experiment, body["id"])

@case
def reader_in_default_argument(body, _f=REG.get_experiment):
    return _f(body["id"])

@case
def reader_in_generator_expression_sum(body):
    return sum(1 for i in body["ids"] if REG.get_experiment(i))

@case
def reader_in_dict_comprehension(body):
    return {i: REG.get_experiment(i) for i in body["ids"]}

@case
def reader_in_walrus(body):
    if (row := REG.get_experiment(body["id"])):
        return row

@case
def reader_in_match_statement(body):
    match body["op"]:
        case "row":
            return REG.get_experiment(body["id"])

@case
def reader_in_finally_block(body):
    try:
        pass
    finally:
        return REG.get_experiment(body["id"])

@case
def reader_in_lambda_default_dict_get(body):
    return {}.get("x", lambda: REG.get_experiment(body["id"]))()

def _plain(body):
    return REG.get_experiment(body["id"])

def _unrelated(body):
    return {"n": len(body)}


# Measured: 17 of the 72 idioms are not flagged (55 flagged). The ones a reviewer would write in good faith (services held in a dict / dataclass / instance attribute, a callable view class, a property or cached_property that
# returns the registry, a Registry subclass, a result read with read_csv / np.load / a sqlite URI, a lambda default argument, importlib getattr) are strict pins; contrived ones are characterised.
_R10 = "R10-3: the scan does not follow this shape, a good-faith way of reaching the experiment store"
_PINS: dict = {n: _R10 for n in ("registry_in_dict_of_services", "registry_in_dataclass_field", "class_based_view_call", "property_returning_registry", "cached_property_returning_registry", "registry_subclass_instance",
                                 "inherited_view", "pandas_read_csv_returns", "np_load_artifact", "sqlite_uri_readonly", "partialmethod_like_lambda_default", "importlib_getattr_class")}
_CHARACTERISE: dict = {n: "contrived or not a result read (directory listing, vars(), copy.copy, yaml config)" for n in ("vars_lookup", "instance_copy_via_copy_module", "os_walk_experiments", "pathlib_iterdir_experiments", "yaml_safe_load_config")}


def test_control_a_plain_handler_is_seen_and_an_unrelated_one_is_not():
    assert scan(_plain) and not scan(_unrelated)


def test_battery_has_at_least_sixty_new_idioms():
    assert len(CASES) >= 60


@pytest.mark.parametrize("name", [pytest.param(n, marks=[pytest.mark.xfail(strict=True, reason=_PINS[n])] if n in _PINS else []) for n in sorted(set(CASES) - set(_CHARACTERISE))])
def test_the_scan_flags_the_handler(name):
    assert scan(CASES[name]), name


@pytest.mark.parametrize("name", sorted(_CHARACTERISE))
def test_characterise_idioms_the_scan_does_not_flag(name):
    assert not scan(CASES[name]), (name, _CHARACTERISE[name])
