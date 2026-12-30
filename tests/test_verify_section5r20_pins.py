"""Section 5 round 20 (independent verifier): strict-xfail pins of defects confirmed by a blind harness. Each body asserts the CORRECT behaviour and fails today for the stated reason under ``--runxfail``.
Controls (not xfail) show the legitimate path works."""
from __future__ import annotations

import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _xf(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


# ------------------------------------------------------------------ controls
def test_control_frame_hash_separates_small_ints_and_plain_text():
    from src.ml.provenance import frame_hash as fh
    assert fh(pd.DataFrame({"a": [1, 2]}))["sha256"] != fh(pd.DataFrame({"a": [1, 3]}))["sha256"]
    assert fh(pd.DataFrame({"t": ["a", "bc"]}))["sha256"] != fh(pd.DataFrame({"t": ["ab", "c"]}))["sha256"]


def test_control_the_point_in_time_store_refuses_zone_less_text_in_latest():
    from tests.test_verify_phase2_section5r19_pins import _events
    from src.marketdata.store import PointInTimeStore
    with pytest.raises(ValueError):
        PointInTimeStore(_events()).latest("A", "bar", "2024-01-02 11:00")


# ------------------------------------------------------------------ identity collisions (silent data substitution)
def test_pin_distinct_int64_values_above_2_53_get_distinct_hashes_and_versions():
    from src.ml.provenance import frame_hash
    from src.research.datalayer import DatasetVersions
    a = pd.DataFrame({"id": np.array([2**53, 2**53], dtype="int64")})
    b = pd.DataFrame({"id": np.array([2**53, 2**53 + 1], dtype="int64")})
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"]
    with tempfile.TemporaryDirectory() as d:
        v = DatasetVersions(d)
        m1, m2 = v.commit("ids", a), v.commit("ids", b)
        assert m1["version"] != m2["version"] and v.load("ids", m2["version"])["id"].tolist() == b["id"].tolist()


def test_pin_text_columns_that_differ_only_by_the_separator_or_by_missing_vs_empty_get_distinct_hashes():
    from src.ml.provenance import frame_hash
    for a, b in ((["a\x1fb", "c"], ["a", "b\x1fc"]), ([None, "x"], ["", "x"])):
        assert frame_hash(pd.DataFrame({"t": a}))["sha256"] != frame_hash(pd.DataFrame({"t": b}))["sha256"]


def test_pin_a_naive_index_and_a_utc_aware_index_are_different_datasets():
    from src.research.datalayer import DatasetVersions
    ix = pd.date_range("2024-01-01", periods=3, freq="h")
    a = pd.DataFrame({"a": [1.0, 2, 3]}, index=ix)
    b = pd.DataFrame({"a": [1.0, 2, 3]}, index=ix.tz_localize("UTC"))
    with tempfile.TemporaryDirectory() as d:
        v = DatasetVersions(d)
        m1, m2 = v.commit("n", a), v.commit("n", b)
        assert m1["version"] != m2["version"]
        assert v.load("n", m2["version"]).index.tz is not None


def test_pin_integer_and_text_column_labels_are_distinct():
    from src.ml.provenance import frame_hash
    assert frame_hash(pd.DataFrame({1: [1.0]}))["sha256"] != frame_hash(pd.DataFrame({"1": [1.0]}))["sha256"]


def test_pin_equal_durations_in_different_units_hash_alike():
    from src.ml.provenance import frame_hash
    t = pd.to_timedelta(["1h", "2h"])
    assert frame_hash(pd.DataFrame({"a": t.as_unit("ns")}))["sha256"] == frame_hash(pd.DataFrame({"a": t.as_unit("us")}))["sha256"]


def test_pin_frame_hash_accepts_a_microsecond_datetime_column_outside_the_nanosecond_range():
    from src.ml.provenance import frame_hash
    f = pd.DataFrame({"t": pd.Series(pd.to_datetime(["9999-12-31"]).as_unit("us"))})
    g = pd.DataFrame({"t": pd.Series(pd.to_datetime(["9998-12-31"]).as_unit("us"))})
    assert frame_hash(f)["sha256"] != frame_hash(g)["sha256"]


# ------------------------------------------------------------------ read gates still open
def test_pin_point_in_time_price_refuses_a_zone_less_clock_text():
    from tests.test_verify_phase2_section5r19_pins import _events
    from src.marketdata.store import PointInTimeStore
    with pytest.raises(ValueError):
        PointInTimeStore(_events()).price("A", "2024-01-02 11:00")


@pytest.mark.parametrize("which", ["start", "end"])
def test_pin_point_in_time_slice_refuses_a_zone_less_clock_text(which):
    from tests.test_verify_phase2_section5r19_pins import _events
    from src.marketdata.store import PointInTimeStore
    st = PointInTimeStore(_events())
    with pytest.raises(ValueError):
        st.slice(**{which: "2024-01-02 11:00"})


@pytest.mark.parametrize("call", ["as_of", "first_release", "history"])
def test_pin_revision_store_reads_refuse_a_zone_less_clock_text(call, tmp_path):
    from src.dataplatform.revisions import RevisionStore
    from tests.test_dataplatform_revisions import SIM
    r = RevisionStore(tmp_path / "r", *SIM)
    r.append("x", "2024-01-01T00:00:00Z", "2024-01-01T12:00:00Z", 1.0)
    with pytest.raises(ValueError):
        {"as_of": lambda: r.as_of("2024-01-02 10:00", "x"), "first_release": lambda: r.first_release("x", "2024-01-02 10:00"), "history": lambda: r.history("x", "2024-01-02 10:00")}[call]()


# ------------------------------------------------------------------ count sink
def test_pin_compare_calibration_refuses_a_zero_or_negative_step_with_a_domain_error():
    from src.ml import allocator_compare as ac
    from tests.test_portfolio_allocation_v2 import alloc_sig, informative, panel
    r = panel(vols=(0.01, 0.012, 0.009, 0.011), seed=73, n=1400)
    s = informative(r, 73, strength=0.5)
    labels = pd.Series(np.where(np.arange(len(r)) < 1000, "validation", "test"), index=r.index)
    for step in (0, -5):
        with pytest.raises(ValueError):
            ac.compare_calibration(s, r, alloc_sig(calib_asset_min_eff=15), 1, labels, None, variants={"pooled_sqrt_horizon": {}}, step=step)


# ------------------------------------------------------------------ enforcement guards (evasions found by 66 fresh idioms: parse guard 37/42 detected, strict-gate guard 8/24 detected)
def _strict_gate_says_gated(src: str) -> bool:
    import ast
    from tests.test_section5_round16_replacements import TIME_PARAMS, _is_gated
    fn = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)][0]
    return _is_gated(fn, [a.arg for a in fn.args.args if TIME_PARAMS.match(a.arg)])


_G = "from src.utils.timeparse import refuse_naive_clock_time\n"


@pytest.mark.parametrize("body", [
    "def f(as_of):\n    if False:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of, check=False):\n    if check:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError:\n        pass\n    return as_of\n",
    "def f(as_of):\n    def inner():\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    refuse_naive_clock_time(len(as_of), 'a', ValueError)\n    return as_of\n",
])
def test_pin_the_strict_gate_guard_does_not_accept_a_gate_that_cannot_run(body):
    assert not _strict_gate_says_gated(_G + body)


def test_pin_the_strict_gate_guard_covers_ts_at_since_and_decision_times():
    from tests.test_section5_round16_replacements import TIME_PARAMS
    for n in ("ts", "at", "since", "decision_times", "start_time", "end_time"):
        assert TIME_PARAMS.match(n), n


@pytest.mark.parametrize("src", [
    "import pandas as pd\ndef f(x):\n    return globals()['pd'].Timestamp(x)\n",
    "import pandas as pd\ng = lambda: pd.Timestamp\ndef f(x):\n    return g()(x)\n",
])
def test_pin_the_parse_guard_flags_a_globals_lookup_and_a_lambda_returned_class(src):
    from tests.test_time_parse_guard import _hits
    assert _hits(src)
