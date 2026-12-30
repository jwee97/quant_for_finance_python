"""Round-20 replacements (NEW file; older tests untouched). Round 20 (a) makes content hash version 3 the default of ``ml.provenance.frame_hash`` (v2 collided distinct frames), (b) extends the strict clock-time gate
to RevisionStore reads, ReplayStream windows, the remaining PointInTimeStore readers and the ml.pit vintage readers. Each wrapper runs the OLDER test body UNCHANGED under an EXPLICIT test-only policy: ``legacy_hash_v2``
(frame_hash defaults to the labelled legacy version 2, as the recorded baselines were produced) or ``naive_clock='utc'`` on the reader that now refuses a zone-less clock time."""
from __future__ import annotations

import importlib
import inspect

import pytest

from tests.test_section5_round16_legacy_policy import legacy_naive_clock  # noqa: F401  (fixture)
from tests.test_section5_round18_legacy_replacements import legacy_align  # noqa: F401  (fixture)
from tests.test_section5_round18_legacy_replacements import legacy_fit_order  # noqa: F401  (fixture)
from tests.test_section5_round19_legacy_replacements import legacy_contract_as_of  # noqa: F401  (fixture)
from tests.test_research_adapters import bundle, dataset  # noqa: F401  (fixtures used by a wrapped test)


@pytest.fixture
def legacy_hash_v2(monkeypatch):
    from src.ml import provenance as pv
    monkeypatch.setattr(pv.frame_hash, "__defaults__", (2,))


def _wrap_methods(monkeypatch, cls, names):
    for meth in names:
        orig = getattr(cls, meth)
        monkeypatch.setattr(cls, meth, lambda self, *a, __o=orig, **k: __o(self, *a, **{"naive_clock": "utc", **k}))


@pytest.fixture
def legacy_revisions(monkeypatch):
    from src.dataplatform.revisions import RevisionStore
    _wrap_methods(monkeypatch, RevisionStore, ("as_of", "first_release", "history"))


@pytest.fixture
def legacy_replay(monkeypatch):
    from src.marketdata import loaders
    orig = loaders.ReplayStream.__init__
    monkeypatch.setattr(loaders.ReplayStream, "__init__", lambda self, *a, __o=orig, **k: __o(self, *a, **{"naive_clock": "utc", **k}))


@pytest.fixture
def legacy_pit_all(monkeypatch):
    from src.marketdata import store
    _wrap_methods(monkeypatch, store.PointInTimeStore, ("latest", "history", "price", "curve", "funding", "fixing", "wide", "slice"))


@pytest.fixture
def legacy_ml_pit(monkeypatch):
    from src.ml import pit
    for name in ("vintage_asof", "known_value", "join_on_reference"):
        f = getattr(pit, name)
        target = getattr(f, "__wrapped__", f)
        monkeypatch.setattr(target, "__defaults__", tuple("utc" if d == "refuse" else d for d in target.__defaults__))
        if target is not f:
            monkeypatch.setattr(f, "__defaults__", tuple("utc" if d == "refuse" else d for d in (f.__defaults__ or ())))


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
    ("test_dataplatform_identity", "test_partition_agrees_with_ml_provenance_prototype_on_overlapping_cases", ("legacy_hash_v2",)),
    ("test_dataplatform_revisions", "test_as_of_equals_latest_vintage_at_every_known_time", ("legacy_revisions",)),
    ("test_dataplatform_revisions", "test_a_revision_is_invisible_before_its_own_known_time", ("legacy_revisions",)),
    ("test_dataplatform_revisions", "test_delayed_publication_value_invisible_between_event_and_known_time", ("legacy_revisions",)),
    ("test_marketdata", "test_replay_stream_delivers_in_availability_order", ("legacy_replay",)),
    ("test_marketdata", "test_max_age_makes_stale_data_unavailable", ("legacy_pit_all",)),
    ("test_ml_pit_sessions", "test_a_later_restatement_is_public_only_from_its_own_release", ("legacy_ml_pit",)),
    ("test_verify_section5_integrity", "test_vintage_same_day_before_release_hour_is_caught_and_after_is_clean", ("legacy_ml_pit",)),
    ("test_provenance_calendar_audit", "test_cross_market_decision_times_are_ordered_by_the_real_session_close", ("legacy_align",)),
    ("test_research_adapters", "test_signals_become_forecasts_with_horizon_provenance_and_uncertainty_status", ("legacy_contract_as_of",)),
    ("test_section5_round12_fixes", "test_the_differential_battery_matches_the_tree_before_the_round", ("legacy_naive_clock", "legacy_fit_order", "legacy_hash_v2")),
    ("test_verify_phase2_section5r14_criteria", "test_seventy_four_legitimate_and_default_argument_calls_give_the_results_they_gave_at_ed7136e", ("legacy_hash_v2",)),
]
for _m, _n, _f in CASES:
    globals()[f"test_legacy20_{_m}__{_n}"] = _wrap(_m, _n, _f)


def test_the_marketstore_and_pointintime_store_source_changed_only_by_the_documented_hunks_since_the_base_commit():
    """Replacement for the round-16 hunk test (its premise: storage.py untouched, store.py +5 -1) after rounds 19 and 20 documented more hunks. Pinned exactly: storage.py +10 -2 (read_bars: naive_clock policy and the
    intraday text-bound gate) and store.py +20 -4 (round 16: the sorted-by-availability check and the NaT refusal; rounds 19-20: the text-only gate and a naive_clock policy on latest, history, wide, price, curve, funding,
    fixing and slice)."""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    num = subprocess.run(["git", "diff", "--numstat", "16d55c5", "HEAD", "--", "src/marketdata/storage.py", "src/marketdata/store.py"], cwd=root, capture_output=True, text=True).stdout.split()
    assert num == ["10", "2", "src/marketdata/storage.py", "20", "4", "src/marketdata/store.py"], num
    diff = subprocess.run(["git", "diff", "-U0", "16d55c5", "HEAD", "--", "src/marketdata/store.py", "src/marketdata/storage.py"], cwd=root, capture_output=True, text=True).stdout
    added = "\n".join(ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    removed = "\n".join(ln[1:] for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
    for needle in ("sorted by availability", "is missing (NaT)", "_gate_text_clock", "naive_clock", "refuse_naive_clock_time"):
        assert needle in added, needle
    assert "assert (order == np.arange(len(avail))).all()" in removed
