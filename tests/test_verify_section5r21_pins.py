"""Section 5 round 21 (independent verifier): strict-xfail pins of defects confirmed by a fresh blind attack (frame_hash v3 / DatasetVersions, the strict-time-gate guard, the parse guard, the lab readers).
Each pin body asserts the CORRECT behaviour and fails today for the stated reason under ``--runxfail``. Controls (not xfail) show the legitimate path works."""
from __future__ import annotations

import ast
import decimal
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _xf(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


def _H(df):
    from src.ml.provenance import frame_hash
    return frame_hash(df)["sha256"]


# ------------------------------------------------------------------ controls
def test_control_v3_separates_int64_above_2_53_and_separator_text():
    assert _H(pd.DataFrame({"a": np.array([2**53, 2**53], dtype="int64")})) != _H(pd.DataFrame({"a": np.array([2**53, 2**53 + 1], dtype="int64")}))
    assert _H(pd.DataFrame({"a": ["a\x1fb", "c"]})) != _H(pd.DataFrame({"a": ["a", "b\x1fc"]}))


def test_control_a_plain_frame_commits_verifies_loads_and_recommits_to_the_same_version():
    from src.research.datalayer import DatasetVersions
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2, tz="UTC"))
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        m = v.commit("d", df, known_at="2020-01-05T00:00:00Z")
        assert v.verify("d", m["version"])["ok"] and v.commit("d", df, known_at="2020-01-05T00:00:00Z")["version"] == m["version"]


def test_control_the_universe_final_mode_accepts_a_calendar_date_and_refuses_the_decision_mode_clock_text():
    from src.research.universe_pit import PitUniverse, UniverseHistoryError
    u = PitUniverse("u")
    u.record("A", "add", "2020-01-01T00:00:00Z")
    assert bool(u.eligible(["2020-06-01"], ["A"])[0].iloc[0]["A"])
    with pytest.raises(UniverseHistoryError):
        u.eligible(["2020-06-01 13:00"], ["A"], as_known="decision")


# ------------------------------------------------------------------ frame_hash v3 identity
@_xf("IDENTITY-COLLISION: an object cell holding a large numpy array is hashed through repr(), which numpy summarises ('...') above 1000 elements: two frames whose arrays differ in the middle hash alike, although the documentation says v3 collides 'only when equal by value and type'.")
def test_pin_object_cells_holding_large_arrays_that_differ_hash_differently():
    a = np.arange(3000.0)
    b = a.copy()
    b[1500] = -1.0
    assert _H(pd.DataFrame({"x": pd.Series([a], dtype=object)})) != _H(pd.DataFrame({"x": pd.Series([b], dtype=object)}))


@pytest.mark.parametrize("cats_a,ord_a,cats_b,ord_b", [(["a", "b"], False, ["a", "b", "c"], False), (["a", "b"], False, ["a", "b"], True), (["a", "b"], False, ["b", "a"], False)])
@_xf("IDENTITY-COLLISION: the dtype text of a categorical column is just 'category' (categories and the ordered flag are not hashed) and cells are hashed by value, so frames with different categories / order / ordered flag hash alike.")
def test_pin_categoricals_with_different_categories_or_ordering_hash_differently(cats_a, ord_a, cats_b, ord_b):
    mk = lambda c, o: pd.DataFrame({"x": pd.Categorical(["a", "b"], categories=c, ordered=o)})  # noqa: E731
    assert _H(mk(cats_a, ord_a)) != _H(mk(cats_b, ord_b))


@pytest.mark.parametrize("which", ["index_name", "categories", "ordered"])
@_xf("SILENT-WRONG-DATA: DatasetVersions.commit of a frame that differs only by its index NAME / its categorical categories / its ordered flag returns the FIRST version (equal hash, and _same_content ignores those), and load() then hands back the other frame (index name, categories lost).")
def test_pin_commit_never_returns_a_version_whose_loaded_frame_differs_from_the_committed_frame(which):
    from src.research.datalayer import DataLayerError, DatasetVersions
    if which == "index_name":
        a, b = pd.DataFrame({"a": [1]}, index=pd.Index([5], name="id")), pd.DataFrame({"a": [1]}, index=[5])
    else:
        mk = lambda c, o: pd.DataFrame({"x": pd.Categorical(["a", "b"], categories=c, ordered=o)})  # noqa: E731
        a, b = (mk(["a", "b"], False), mk(["a", "b", "c"], False)) if which == "categories" else (mk(["a", "b"], False), mk(["a", "b"], True))
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        v.commit("x", a)
        try:
            m = v.commit("x", b)
        except DataLayerError:
            return                                                                              # a typed refusal is acceptable
        g = v.load("x", m["version"])
        assert list(g.index.names) == list(b.index.names) and all(g[c].dtype == b[c].dtype for c in b.columns)


@_xf("RAW-ERROR: committing (or hashing) a frame with duplicate column names raises a bare numpy/pandas ValueError ('Data must be 1-dimensional'), not a typed DataLayerError.")
def test_pin_a_duplicate_column_frame_is_refused_with_a_typed_error():
    from src.research.datalayer import DataLayerError, DatasetVersions
    with tempfile.TemporaryDirectory() as t:
        with pytest.raises(DataLayerError):
            DatasetVersions(t).commit("d", pd.DataFrame([[1, 2]], columns=["a", "a"]))


@_xf("NON-ATOMIC COMMIT: a frame parquet cannot write (a mixed int/str object column) raises a raw ArrowInvalid AFTER the version directory was created, so versions() lists a phantom version with no manifest and a retry raises 'no version'.")
def test_pin_a_failed_commit_leaves_no_phantom_version():
    from src.research.datalayer import DatasetVersions
    bad = pd.DataFrame({"a": pd.Series([1, "a"], dtype=object)})
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        try:
            v.commit("d", bad)
        except Exception:                                                                       # noqa: BLE001  (any refusal is fine; the leftover is the defect)
            pass
        for ver in v.versions("d"):
            v.manifest("d", ver)                                                                # every listed version has a manifest


@pytest.mark.parametrize("frame_id", ["tuples", "decimal", "zero_columns"])
@_xf("COMMIT-THEN-UNLOADABLE: a frame whose parquet round trip is not value-preserving (tuple cells come back as arrays, Decimal('1.10') loses its scale, a zero-column frame loses its rows) commits silently, then verify() reports 'content hash differs' and load() raises: a dataset that can never be read.")
def test_pin_a_committed_version_always_verifies_or_the_commit_is_refused(frame_id):
    from src.research.datalayer import DataLayerError, DatasetVersions
    frames = {"tuples": pd.DataFrame({"a": pd.Series([(1, 2), (3,)], dtype=object)}), "decimal": pd.DataFrame({"a": pd.Series([decimal.Decimal("1.10"), decimal.Decimal("2")], dtype=object)}),
              "zero_columns": pd.DataFrame(index=pd.RangeIndex(3))}
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        try:
            m = v.commit("d", frames[frame_id])
        except DataLayerError:
            return
        assert v.verify("d", m["version"])["ok"]


# ------------------------------------------------------------------ readers outside the strict scope that are genuine PIT readers
@pytest.mark.parametrize("day", ["2023-02-10T00:30:00+05:00"])
@_xf("LOOK-AHEAD: StatementBook.as_of reads `day` through lab.book.ts(), which DROPS the zone without converting (tz_localize(None)); 2023-02-10T00:30:00+05:00 is the instant 2023-02-09T19:30Z yet reads as 2023-02-10 00:30 and shows a filing that is public only from 2023-02-10 00:00. (The exempt-list reason 'reads day as UTC' is not what the code does.)")
def test_pin_statement_book_as_of_converts_an_offset_instant_to_the_utc_clock(day):
    from src.fundamentals.lab.book import StatementBook
    b = StatementBook.from_records([{"ticker": "X", "period_end": "2022-12-31", "metric": "revenue", "value": 1.0, "filed": "2023-02-09"}])
    assert len(b.as_of("2023-02-09T19:30:00Z")) == 0
    try:
        n = len(b.as_of(day))
    except Exception:                                                                           # noqa: BLE001  (a refusal is also correct)
        return
    assert n == 0


@_xf("LOOK-AHEAD (API): the fund-lab route parser _date() strips the zone without converting, so `day`='2023-02-10T00:30:00+05:00' becomes 2023-02-10 00:30 (an instant 5 h later than the one stated).")
def test_pin_the_fundlab_api_date_parser_does_not_shift_an_offset_instant_forward():
    from src.webapp.fundlab_api import ApiError, _date
    try:
        t = _date({"day": "2023-02-10T00:30:00+05:00"}, "day")
    except ApiError:
        return
    assert t <= pd.Timestamp("2023-02-09 19:30")


# ------------------------------------------------------------------ strict-time-gate guard evasions
G = "refuse_naive_clock_time(as_of, 'a', ValueError)"
GUARD_EVASIONS = {
    "ifexp": f"def f(as_of, k):\n    x = ({G} if k else None)\n    return parse(as_of)\n",
    "boolop_and": f"def f(as_of, k):\n    k and {G}\n    return parse(as_of)\n",
    "boolop_or": f"def f(as_of, k):\n    k or {G}\n    return parse(as_of)\n",
    "finally_after_use": f"def f(as_of):\n    try:\n        x = parse(as_of)\n    finally:\n        {G}\n    return x\n",
    "handler_raise_in_nested_def": f"def f(as_of):\n    try:\n        {G}\n    except ValueError:\n        def g():\n            raise\n    return parse(as_of)\n",
    "handler_raise_in_dead_branch": f"def f(as_of):\n    try:\n        {G}\n    except ValueError:\n        if False:\n            raise\n    return parse(as_of)\n",
    "forward_literal_utc_policy": "def f(as_of, naive_clock='refuse'):\n    return parse(as_of, naive_clock='utc')\n",
    "rebound_policy": f"def f(as_of, naive_clock='refuse'):\n    naive_clock = 'utc'\n    if naive_clock == 'refuse':\n        {G}\n    return parse(as_of)\n",
    "unconsumed_genexp": f"def f(as_of):\n    g = ({G} for _ in [1])\n    return parse(as_of)\n",
    "gate_name_shadowed_locally": f"def f(as_of):\n    def refuse_naive_clock_time(*a, **k): pass\n    {G}\n    return parse(as_of)\n",
    "any_refuse_prefixed_name": "def f(as_of):\n    refuse_nothing(as_of)\n    return parse(as_of)\n",
    "decorator_by_name_only": "@_strict_fake\ndef f(as_of):\n    return parse(as_of)\n",
}


@pytest.mark.parametrize("name", sorted(GUARD_EVASIONS))
@_xf("GUARD-EVASION: the rebuilt strict-time-gate guard accepts this idiom although no gate dominates the use of the parameter (it matches names, not behaviour, or treats the construct as a gate).")
def test_pin_the_strict_gate_guard_rejects_this_non_dominating_idiom(name):
    from tests.strict_gate_guard import is_gated, time_params
    fn = next(n for n in ast.walk(ast.parse(GUARD_EVASIONS[name])) if isinstance(n, ast.FunctionDef) and n.name == "f")
    assert not is_gated(fn, time_params(fn))


@_xf("GUARD-BLIND-SPOT: a time parameter that is not named by the pattern (t, horizon_ts, when_known) nor annotated with a time type (t: str) is invisible to the guard, so an ungated reader of it is never listed; *args/**kwargs time inputs are not examined either.")
def test_pin_the_strict_gate_guard_sees_a_differently_named_time_parameter():
    from tests.strict_gate_guard import time_params
    fn = ast.parse("def f(t):\n    return parse(t)\n").body[0]
    assert time_params(fn)


# ------------------------------------------------------------------ parse guard evasions
PARSE_EVASIONS = {
    "duckdb_cast_in_sql_text": "import duckdb\ndef f(x):\n    return duckdb.sql(f\"select cast('{x}' as timestamp)\").df()\n",
    "sqlite_datetime": "def f(c, x):\n    return c.execute(\"select datetime(?)\", (x,)).fetchall()\n",
    "sqlite_strftime": "def f(c, x):\n    return c.execute(\"select strftime('%s', ?)\", (x,)).fetchall()\n",
    "polars_str_to_datetime": "import polars as pl\ndef f(df):\n    return df.with_columns(pl.col('a').str.to_datetime())\n",
    "arrow_get": "import arrow\ndef f(x):\n    return arrow.get(x)\n",
    "pendulum_parse": "import pendulum\ndef f(x):\n    return pendulum.parse(x)\n",
}


@pytest.mark.parametrize("name", sorted(PARSE_EVASIONS))
@_xf("GUARD-EVASION (parse guard): text is turned into an instant by SQL / polars / arrow / pendulum, none of which the parse guard knows (polars and duckdb are approved dependencies; pitstore already uses duckdb).")
def test_pin_the_parse_guard_flags_this_text_to_time_conversion(name):
    from tests.test_time_parse_guard import _hits
    assert _hits(PARSE_EVASIONS[name])
