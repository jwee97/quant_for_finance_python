"""INDEPENDENT re-verification (round 8) of S14.0.27 vs amended A-001: the AST route scan (src/webapp/status_scan.py) and the runtime backstop attacked with NEW handler shapes, and the ops classifier with unicode / alias
spellings. These are DEVELOPER-TIME gaps of the guard (an HTTP client cannot plant a route); the runtime consequence would be a route that reads an experiment with no refusal and no label. Controls pass today; pins are strict
xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only. Characterisations (passing) record what the scan / backstop do not see. Synthetic data only; nothing is trained."""
from __future__ import annotations

import operator
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.ml.registry import Registry
from tests.test_s14027_fixer_round6 import reaches_experiment_store as scan

REG = Registry(Path(tempfile.mkdtemp()))
ROOT = Path("not-used")


# ------------------------------------------------------------------------------------------------------------------ controls
def test_control_plain_shapes_are_seen():
    assert scan(lambda body: REG.get_experiment(body["id"]))
    assert scan(lambda body: pd.read_parquet(ROOT / "experiments" / body["id"] / "returns.parquet"))
    assert not scan(lambda body: {"ok": True})


# ------------------------------------------------------------------------------------------------------------------ pins
def _lazy_plain(body):
    from tests._r8_scan_helpers import read_returns_plain                      # a function-local import, the style this repository uses everywhere

    return read_returns_plain(ROOT, body["id"])


@pytest.mark.xfail(strict=True, reason="R8-4: a function-local import is not resolved by the scan (env.lookup knows only closure and globals)")
def test_pin_a_function_local_import_of_a_helper_that_reads_the_store_is_seen():
    assert scan(_lazy_plain)


def _lazy_row(body):
    from tests._r8_scan_helpers import read_experiment_row

    return read_experiment_row(REG, body["id"])


@pytest.mark.xfail(strict=True, reason="R8-4: same, for a helper that calls a Registry reader")
def test_pin_a_function_local_import_of_a_helper_that_calls_a_registry_reader_is_seen():
    assert scan(_lazy_row)


def _concat_filename(body):
    return pd.read_parquet(ROOT / "experiments" / body["id"] / ("returns" + ".parquet"))     # the store file name assembled from two constants


@pytest.mark.xfail(strict=True, reason="R8-5: store strings are matched per constant, a file name built by + is not folded")
def test_pin_a_store_file_name_assembled_by_concatenation_is_seen():
    assert scan(_concat_filename)


class _Svc:
    @property
    def store(self):
        return REG


class _Facade:
    svc = _Svc()

    def handler(self, body):
        return self.svc.store.get_experiment(body["id"])                           # the registry reached through a property of another object


@pytest.mark.xfail(strict=True, reason="R8-6: properties are not followed (_static_attr returns None for a property)")
def test_pin_a_registry_reached_through_a_property_chain_is_seen():
    assert scan(_Facade().handler)


def _methodcaller(body):
    return operator.methodcaller("get_experiment", body["id"])(REG)               # the reader named by a string literal


@pytest.mark.xfail(strict=True, reason="R8-7: reader names are matched only as attributes, not as string literals")
def test_pin_a_reader_named_by_a_string_literal_through_methodcaller_is_seen():
    assert scan(_methodcaller)


# ------------------------------------------------------------------------------------------------------------------ characterisations: what the scan documents or does not see (passing tests, not pins)
_BIG = {f"k{i}": (lambda b: {"ok": 1}) for i in range(30)}
_BIG["k7"] = lambda b: REG.get_experiment(b["id"])


def _big_dispatch(body):
    return _BIG[body["kind"]](body)


def _d8(b):
    return REG.get_experiment(b["id"])


def _d7(b):
    return _d8(b)


def _d6(b):
    return _d7(b)


def _d5(b):
    return _d6(b)


def _d4(b):
    return _d5(b)


def _d3(b):
    return _d4(b)


def _d2(b):
    return _d3(b)


def _d1(b):
    return _d2(b)


def _deep_chain(body):
    return _d1(body)


class _Proxy:
    def __getattr__(self, name):
        return getattr(REG, name)


_PROXY = _Proxy()


def _via_getattr_proxy(body):
    return _PROXY.get_experiment(body["id"])


def _via_vars(body):
    return vars(Registry)["get_experiment"](REG, body["id"])


def _sql_in_lower_case(body):
    import sqlite3

    q = "select * from " + "experiments" + " where id=?"
    return sqlite3.connect(str(ROOT / "registry.db")).execute(q, (body["id"],)).fetchall()


@pytest.mark.parametrize("handler,why", [(_big_dispatch, "a dispatch container of more than 25 handlers is skipped (documented MAX_CONTAINER)"), (_deep_chain, "a helper chain longer than the depth bound of 7"),
                                         (_via_getattr_proxy, "a reader resolved through __getattr__ on a non-Registry object"), (_via_vars, "vars(Registry)[name]"), (_sql_in_lower_case, "SQL built from parts, lower-case table")])
def test_characterise_these_reader_shapes_are_not_seen_by_the_static_scan(handler, why):
    assert not scan(handler), why


# ------------------------------------------------------------------------------------------------------------------ the runtime backstop does not see reads that bypass its patched entry points
def test_characterise_the_backstop_does_not_see_a_raw_open_or_pyarrow_read_of_the_experiment_files(tmp_path, monkeypatch):
    from tests.test_s14027_route_runtime_backstop import X, _install, _Trace

    d = tmp_path / "experiments" / X
    d.mkdir(parents=True)
    pd.DataFrame({"net": [0.1, 0.2]}).to_parquet(d / "returns.parquet")
    trace = _Trace()
    _install(monkeypatch, trace)

    def handler(body):
        import pyarrow.parquet as pq

        raw = open(d / "returns.parquet", "rb").read()                           # neither patched: Registry readers, pandas.read_parquet, Path.read_text / read_bytes
        return {"bytes": len(raw), "rows": pq.read_table(str(d / "returns.parquet")).num_rows}

    out = handler({"id": X})
    assert out["rows"] == 2 and trace.reads == []                                # a route like this would read the experiment, return, and the backstop would record nothing
