"""Section 5 round 16 (independent verifier): faithful replacements for the older tests whose PREMISE a round-15 change legitimately altered (the old bodies are skipped with RETIRED comments, assertions untouched).

Premise changes judged legitimate (owner directive: reject ambiguous input at strict research boundaries):
* an AMBIGUOUS slash date ('01/02/2020': both fields 12 or less and different) is refused by the strict parser instead of being read month-first;
* src/marketdata/store.py was edited once, in two hunks, to replace an `assert` and to add a NaT check;
* src/research/temporal_bridge.py holds a deliberate writer (`strict_append`, commit df3296f, red since before round 15) while the read-only adapters still write nothing."""
from __future__ import annotations

import ast
import datetime as dt
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

ROOT = Path(__file__).resolve().parents[1]
AMBIG = "01/02/2020"
SLASH_FORMS = ["%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y", "%d/%m/%y", "%m/%d/%Y %H:%M:%S"]


def _ambiguous_slash(s: str) -> bool:
    a, b = s.split(" ")[0].split("/")[:2]
    return int(a) <= 12 and int(b) <= 12 and a != b


# ---------------------------------------------------------------------------------------------------------------- replaces round8 / round9 generated-date tests
# RETIRED in round 16 fix: asserted that ONLY a single-"/" date may be refused; the round-16 pins require every ambiguous numeric separator style (-, ., blanks, tabs, commas) to be refused too. Replacement: tests/test_section5_round16_replacements.py.
@pytest.mark.skip(reason="RETIRED round 16: premise changed, see tests/test_section5_round16_replacements.py")
@pytest.mark.parametrize("seed", [8, 9])
def test_generated_dates_over_every_old_format_read_as_pandas_and_only_ambiguous_slash_dates_are_refused(seed):
    import tests.test_verify_section5_round8_time as r8
    rng = random.Random(seed)
    n = refused = 0
    for f in r8._FORMATS * (10 if seed == 8 else 12):
        d = dt.datetime(rng.randint(1990, 2060), rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59))
        s = d.strftime(f)
        try:
            ref = pd.Timestamp(s)
        except Exception:                                                                    # noqa: BLE001
            continue
        n += 1
        try:
            got = tp.parse_time(s)
        except ValueError:
            assert "/" in s and _ambiguous_slash(s), f"only an ambiguous slash date may be refused, not {s!r}"
            refused += 1
            continue
        assert got == (ref if ref.tzinfo is None else ref.tz_convert("UTC").tz_localize(None)), s
    assert n >= 300 and refused > 0, (n, refused)


def test_the_two_digit_year_slash_form_1_2_30_is_refused_and_an_unambiguous_one_is_read():
    with pytest.raises(ValueError):
        tp.parse_time("1/2/30")
    assert tp.parse_time("13/2/30") == pd.Timestamp("2030-02-13") and tp.parse_time("2/28/30") == pd.Timestamp("2030-02-28")


# ---------------------------------------------------------------------------------------------------------------- replaces the equivalence file's '01/02/2020' cases
@pytest.mark.parametrize("fn", [tp.as_timestamp, tp.as_datetime, tp.parse_time, lambda s: tp.as_datetime64(s, "D"), lambda s: tp.as_datetime_index([s]), lambda s: tp.as_datetime(pd.Series([s]))],
                         ids=["as_timestamp", "as_datetime", "parse_time", "as_datetime64", "as_datetime_index", "as_datetime_series"])
def test_the_ambiguous_slash_date_is_refused_by_every_entry_point_where_pandas_read_it_month_first(fn):
    assert pd.Timestamp(AMBIG) == pd.Timestamp("2020-01-02")                                  # what the old drop-in read
    with pytest.raises(ValueError):
        fn(AMBIG)


@pytest.mark.parametrize("kw", [{}, {"errors": "coerce"}, {"utc": True}, {"format": "mixed"}], ids=str)
def test_as_datetime_with_any_option_still_refuses_the_ambiguous_date_rather_than_guess(kw):
    with pytest.raises(ValueError):
        tp.as_datetime(AMBIG, **kw)


def test_the_explicit_format_route_reads_the_ambiguous_date_exactly_as_pandas_does():
    assert tp.as_datetime(AMBIG, format="%d/%m/%Y") == pd.to_datetime(AMBIG, format="%d/%m/%Y") == pd.Timestamp("2020-02-01")
    assert tp.as_datetime(AMBIG, format="%m/%d/%Y") == pd.Timestamp("2020-01-02")


def test_numpy_reads_a_yyyymmdd_string_as_a_year_and_the_drop_in_as_a_date_and_refuses_the_ambiguous_slash_form():
    assert str(np.datetime64("20200102", "D")).startswith("20200102-")
    assert str(tp.as_datetime64("20200102", "D")) == "2020-01-02"
    assert str(tp.as_datetime64("13/02/2020", "D")) == "2020-02-13"
    with pytest.raises(ValueError):
        tp.as_datetime64(AMBIG, "D")


# ---------------------------------------------------------------------------------------------------------------- replaces the wave-1b MarketStore "unchanged" pin
def test_marketstore_source_changed_only_by_the_two_documented_hunks_since_the_base_commit():
    num = subprocess.run(["git", "diff", "--numstat", "16d55c5", "HEAD", "--", "src/marketdata/storage.py", "src/marketdata/store.py"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert num == ["5", "1", "src/marketdata/store.py"], num                                  # storage.py untouched, store.py exactly +5 -1
    diff = subprocess.run(["git", "diff", "-U0", "16d55c5", "HEAD", "--", "src/marketdata/store.py"], cwd=ROOT, capture_output=True, text=True).stdout
    changed = [ln[1:].strip() for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    assert "-assert (order == np.arange(len(avail))).all()"[1:] in changed
    assert any("raise ValueError" in c and "sorted by availability" in c for c in changed)
    assert any("is missing (NaT)" in c for c in changed) and len(changed) == 6


# ---------------------------------------------------------------------------------------------------------------- replaces the wave-1b "bridges are read-only" source scan
def test_the_read_only_bridge_functions_write_nothing_and_the_only_writer_is_strict_append(tmp_path):
    from src.research import temporal_bridge as B
    from src.research.datalayer import BitemporalStore
    db = tmp_path / "bt.sqlite"
    s = BitemporalStore(db)
    s.append("S", "E", "2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z", 1.0)
    s.append("S", "E", "2020-01-01T00:00:00Z", "2020-01-06T00:00:00Z", 2.0)
    before = db.read_bytes()
    recs = B.bitemporal_records(s, "S", "E", "2020-02-01T00:00:00Z")
    B.to_bitemporal_row(recs[0])
    assert db.read_bytes() == before and len(s.all_revisions("S", "E", "2020-02-02T00:00:00Z")) == 2
    tree = ast.parse((ROOT / "src/research/temporal_bridge.py").read_text(encoding="utf-8"))
    writers = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
               and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in ("append", "put", "execute", "write_text", "to_csv") for c in ast.walk(fn))}
    assert writers == {"strict_append", "put"}, writers                                      # `put` is the delegating no-receipt view of the raw store, called only from strict_append
    for needle in ("INSERT", "UPDATE", "DELETE"):
        assert needle not in (ROOT / "src/research/temporal_bridge.py").read_text(encoding="utf-8").replace("`", "")
