"""Round-18 replacements (NEW file; older tests untouched). Round 18 extends the strict clock-time gate to READS (``as_of`` / ``all_revisions`` / ``revisions``), to ``align_asof`` (availability column and
decision times) and to the vector and route stamps of the contracts API. Each wrapper runs the OLDER test body UNCHANGED under an EXPLICIT policy: ``legacy_naive_clock`` + ``align_asof(naive_clock='utc')``
for the library, and ``utc_route_text`` (a zone-less clock string in a request body is sent with an explicit ``Z``: the statement a client must make now) for the routes. Fixtures are test-only.
Also: the weekday of a dated text must agree with its date; 18 Oct 2031 is a Saturday, so the round-17 pin text 'Sunday 18 OCTOBER 2031 ...' (a contradictory weekday, now refused) is replaced by the Saturday form."""
from __future__ import annotations

import importlib
import inspect
import re

import pandas as pd
import pytest

from src.research import datalayer as dl
from src.webapp import datacontracts_api as dca
from src.webapp import datalayer_api as dla
from tests.test_section5_round16_legacy_policy import legacy_naive_clock  # noqa: F401  (fixture)

_CLOCK = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def _zone(v):
    if isinstance(v, str) and _CLOCK.match(v):
        return v + "Z"
    if isinstance(v, list):
        return [_zone(x) for x in v]
    if isinstance(v, dict):
        return {k: _zone(x) for k, x in v.items()}
    return v


@pytest.fixture
def legacy_align(legacy_naive_clock, monkeypatch):  # noqa: F811
    orig = dl.align_asof
    monkeypatch.setattr(dl, "align_asof", lambda *a, **k: orig(*a, **{"naive_clock": "utc", **k}))


@pytest.fixture
def utc_route_text(monkeypatch):
    # the route functions are exposed as attributes of the test modules' ``A``: patch where they are resolved
    from src.webapp import api as _api  # noqa: F401
    import tests.test_datacontracts_api as tdc
    import tests.test_datalayer_api as tdl
    import tests.test_verify_section5_round2_api as tr2
    for holder, names in ((tdc.A, ("fx", "integrity")), (tdl.A, ("align",)), (tr2.DL, ("align",))):
        for n in names:
            o = getattr(holder, n)
            monkeypatch.setattr(holder, n, lambda body, __o=o: __o(_zone(body)))


def _wrap(module: str, name: str, fixtures: tuple[str, ...]):
    old = getattr(importlib.import_module(f"tests.{module}"), name)
    names = list(inspect.signature(old).parameters)
    ns = {"old": old}
    exec(f"def t({', '.join([*fixtures, *names])}):\n    old({', '.join(names)})\n", ns)
    t = ns["t"]
    for m in getattr(old, "pytestmark", []):
        if m.name != "skip":
            t = pytest.MarkDecorator(m)(t)
    return t


CASES = [
    ("test_datalayer", "test_nothing_known_before_first_release", ("legacy_align",)),
    ("test_datalayer", "test_align_asof_uses_availability_not_calendar_day", ("legacy_align",)),
    ("test_datalayer_api", "test_align_and_quality", ("utc_route_text",)),
    ("test_datacontracts_api", "test_fx_route_values_reconciles_and_flags_stale", ("utc_route_text",)),
    ("test_datacontracts_api", "test_fx_route_refuses_future_rates_stale_under_refuse_and_unknown_currencies", ("utc_route_text",)),
    ("test_datacontracts_api", "test_integrity_route_catches_planted_defects_and_passes_clean_ones", ("utc_route_text",)),
]
for _m, _n, _f in CASES:
    globals()[f"test_legacy18_{_m}__{_n}"] = _wrap(_m, _n, _f)


@pytest.mark.parametrize("text", ["OCTOBER 12, 2023 10:30+01:00", "28th oct 2017 10:30+01:00", "Saturday 18 OCTOBER 2031 10:30+01:00"])
def test_every_parse_entry_point_reads_the_same_text_as_the_same_instant_with_a_consistent_weekday(text):
    from tests.test_verify_phase2_section5r17_pins import ENTRY

    def utc(v):
        v = pd.Timestamp(v)
        return v.tz_convert("UTC").tz_localize(None) if v.tzinfo is not None else v
    got = {k: utc(f(text)) for k, f in ENTRY.items()}
    assert len(set(got.values())) == 1, got


def test_the_contradictory_weekday_form_of_the_retired_pin_text_is_refused_everywhere():
    from tests.test_verify_phase2_section5r17_pins import ENTRY
    for k, f in ENTRY.items():
        with pytest.raises(ValueError):
            f("Sunday 18 OCTOBER 2031 10:30+01:00")


def test_legacy18_garbage_fuzz_the_align_route_stays_inside_the_400_contract(legacy_naive_clock, utc_route_text):  # noqa: F811
    """The older body (tests/test_verify_section5_round2_api.py) run unchanged on the align route; the good body's zone-less clock strings carry an explicit Z (the statement the route now requires)."""
    import tests.test_verify_section5_round2_api as tr2
    tr2.test_garbage_fuzz_every_route_stays_inside_the_400_contract(tr2.DL, "align")
