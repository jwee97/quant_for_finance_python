"""Round-16 replacements for tests whose premise the round-16 fix changed, and the mechanism-level tests of the strict scalar-time gate.

Premise changes: (1) an ambiguous numeric date is refused in EVERY separator style, not only '/'; (2) a naive clock time is refused as a knowledge time in any representation (text, Timestamp, datetime,
numpy datetime64), the PipelineRun recorded_at and the prospective ledger's decision_ts / data_cutoff, unless the explicit legacy policy is passed; (3) an explicit format / dayfirst states the order."""
from __future__ import annotations

import datetime as dt
import random
import re

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

FORMS = ["%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%d.%m.%Y", "%d.%m.%Y %H:%M", "%m/%d/%Y", "%d/%m/%Y", "%b %d %Y", "%d %b %Y", "%B %d, %Y", "%m/%d/%y", "%d-%m-%Y", "%m-%d-%Y",
         "%Y%m%d", "%Y.%m.%d", "%d %m %Y", "%Y-%m", "%Y", "%B %Y"]


@pytest.mark.parametrize("seed", [8, 9, 16])
def test_generated_dates_read_as_pandas_reads_them_and_only_ambiguous_numeric_dates_are_refused(seed):
    rng = random.Random(seed)
    n = refused = 0
    for i in range(600):
        d = dt.datetime(rng.randint(1990, 2060), rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))
        s = d.strftime(FORMS[i % len(FORMS)])
        try:
            ref = pd.Timestamp(s)
        except Exception:                                                                    # noqa: BLE001
            continue
        n += 1
        try:
            got = tp.parse_time(s)
        except ValueError as e:
            m = re.match(r"^\s*(\d{1,2})\D+(\d{1,2})\D+\d{2,4}", s)
            assert "ambiguous" in str(e) and m and int(m.group(1)) <= 12 and int(m.group(2)) <= 12 and m.group(1) != m.group(2), f"only an ambiguous numeric date may be refused, not {s!r}: {e}"
            refused += 1
            continue
        assert got == (ref if ref.tzinfo is None else ref.tz_convert("UTC").tz_localize(None)), s
    assert n >= 500 and refused > 0


def test_the_explicit_order_is_the_unambiguous_route_at_every_entry_point():
    assert tp.as_timestamp("01/02/2020", format="%d/%m/%Y") == pd.Timestamp("2020-02-01")
    assert tp.as_timestamp("03.04.2020", format="%d.%m.%Y") == pd.Timestamp("2020-04-03")
    assert tp.as_datetime_index(["01/02/2020", "03/04/2020"], format="%m/%d/%Y").tolist() == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-03-04")]
    assert tp.as_datetime("01/02/2020", dayfirst=True) == pd.Timestamp("2020-02-01")


# ------------------------------------------------------------------------------------------------------------------------------ the mechanism-level test
# Every public function or method of the strict-boundary packages that takes a parameter named like a knowledge / availability / as-of / recording time must either pass it through the strict scalar-time gate
# (refuse_zoneless_known / refuse_naive_clock_time / the stores' append) or be listed with a reason. The list may only SHRINK (the frozen count below is the number it had when the test was written).
TIME_PARAMS = re.compile(r"^(known_at|known_time|known|as_of|asof|recorded_at|available_at|decision_ts|data_cutoff|effective|start|end|knowledge_time|publication_time|received_at)$")
PACKAGES = ["src/research", "src/dataplatform", "src/marketdata", "src/ml/prospective.py", "src/fundamentals/pit.py"]
GATE_NAMES = ("refuse_zoneless_known", "refuse_naive_clock_time", "_tk(", "store.append", ".append(self.series", "_stamp(", "time_fields", "strict_")
EXEMPT_FROZEN_COUNT = 0                                                                     # set below from the generated file
EXEMPT_FILE = "tests/strict_time_gate_exempt.txt"


def _functions():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    files = []
    for p in PACKAGES:
        q = root / p
        files += sorted(q.rglob("*.py")) if q.is_dir() else [q]
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        src = f.read_text(encoding="utf-8").splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                names = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs if TIME_PARAMS.match(a.arg)]
                if names:
                    body = "\n".join(src[node.lineno - 1:node.end_lineno])
                    yield f"{f.relative_to(root).as_posix()}:{node.name}", names, any(g in body for g in GATE_NAMES)


def test_every_scalar_time_parameter_is_on_the_strict_gate_path_or_listed_with_a_reason():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    listed = {}
    for ln in (root / EXEMPT_FILE).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            key, reason = ln.split(" | ", 1)
            assert len(reason) >= 20, key
            listed[key] = reason
    found = {k: (names, gated) for k, names, gated in _functions()}
    ungated = {k for k, (n, g) in found.items() if not g}
    assert ungated <= set(listed), f"a public function takes a time-named parameter without passing the strict gate and is not listed in {EXEMPT_FILE}: {sorted(ungated - set(listed))[:15]}"
    assert set(listed) <= ungated, f"listed but gated (or gone) now, remove from {EXEMPT_FILE} so the list shrinks: {sorted(set(listed) - ungated)[:15]}"
    assert len(listed) <= FROZEN_EXEMPT_COUNT, "the exempt list may only shrink"


FROZEN_EXEMPT_COUNT = 45
