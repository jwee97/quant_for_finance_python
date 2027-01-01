"""Section 5 round 22 (independent verifier): strict-xfail pins of defects found by a fresh blind attack at the round-21 tip (20921e4).

Each pin body asserts the CORRECT behaviour and fails today for the stated reason under ``--runxfail``. Controls (not xfail) show the legitimate path works. Synthetic data only; no network; no protected holdout,
no freeze, no real registry (a synthetic consumed-holdout registry is passed to ``classify_use``)."""
from __future__ import annotations

import ast
import pathlib
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _xf(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


def _H(df, **kw):
    from src.ml.provenance import frame_hash
    return frame_hash(df, **kw)["sha256"]


# ------------------------------------------------------------------ controls
def test_control_direct_large_array_cells_are_hashed_exactly():
    a = np.arange(3000.0)
    b = a.copy()
    b[1500] = -1.0
    assert _H(pd.DataFrame({"x": pd.Series([a], dtype=object)})) != _H(pd.DataFrame({"x": pd.Series([b], dtype=object)}))


def test_control_aware_offset_is_converted_by_the_fixed_fund_lab_reader():
    from src.webapp.fundlab_api import _date
    assert _date({"d": "2023-02-10T00:30:00+05:00"}, "d") == pd.Timestamp("2023-02-09 19:30")


def test_control_universe_final_and_decision_refuse_clock_text():
    from src.research.universe_pit import PitUniverse, UniverseHistoryError
    u = PitUniverse("c")
    u.record("A", "add", "2020-01-01T00:00:00Z")
    for mode in ("final", "decision"):
        with pytest.raises(UniverseHistoryError):
            u.eligible(["2020-06-01 10:00"], ["A"], as_known=mode)


# ------------------------------------------------------------------ frame_hash identity
@_xf("IN-PLACE-REINTERPRETATION: round 21 changed frame_hash version 3 in place (named index, categorical, array cells). A version-3 digest produced at the round-20 tip (0e21d0e) for a frame with a NAMED index no longer reproduces under version=3, so a DatasetVersions manifest or provenance record that carries hash_version 3 stops verifying ('content hash differs'; load() raises). The repository rule is 'old hashes are not reinterpreted': a changed algorithm needs a NEW hash_version (4) and v3 must keep reproducing.")
def test_pin_version_3_digest_of_a_named_index_frame_is_unchanged_since_the_round_20_tip():
    f = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.Index(pd.date_range("2020-01-01", periods=3, tz="UTC"), name="date"))
    assert _H(f, version=3) == "6b84a7481bc6055ddbe8e4e852c3a7ff1245e554a5ebb2b96ce62d3452d6a449"        # computed at 0e21d0e (worktree of that commit)


@_xf("IN-PLACE-REINTERPRETATION: as above for a categorical column (the round-20 v3 digest hashed cells by value and the dtype as 'category').")
def test_pin_version_3_digest_of_a_categorical_frame_is_unchanged_since_the_round_20_tip():
    c = pd.DataFrame({"c": pd.Categorical(["x", "y", "x"])})
    assert _H(c, version=3) == "474dec148dc85a97980664e8bdf5985df35273e0f8fe4eca67ae53f9b5150923"


@_xf("IN-PLACE-REINTERPRETATION (end to end): a DatasetVersions version committed with the round-20 algorithm (hash_version 3, named index) fails verify() at the round-21 tip. Simulated by rewriting the stored manifest's content hash to the round-20 digest.")
def test_pin_a_stored_version_3_manifest_written_at_the_round_20_tip_still_verifies():
    import json
    from src.research.datalayer import DatasetVersions
    f = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.Index(pd.date_range("2020-01-01", periods=3, tz="UTC"), name="date"))
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        m = v.commit("n", f)
        old = "6b84a7481bc6055ddbe8e4e852c3a7ff1245e554a5ebb2b96ce62d3452d6a449"
        # what the round-20 code stored: the same file bytes, hash_version 3 and the round-20 content digest (version id and seal recomputed as the old code would)
        p = pathlib.Path(t) / "n" / m["version"] / "manifest.json"
        man = json.loads(p.read_text())
        man["content"]["sha256"] = old
        man["version"] = v._version_id("n", old, None)
        man["manifest_sha256"] = v._seal(man)
        newdir = pathlib.Path(t) / "n" / man["version"]
        newdir.mkdir()
        for name in ("data.parquet",):
            (newdir / name).write_bytes((p.parent / name).read_bytes())
        (newdir / "manifest.json").write_text(json.dumps(man))
        assert v.verify("n", man["version"])["ok"]


@pytest.mark.parametrize("cell", ["list", "dict", "nested_list", "series"])
@_xf("IDENTITY-COLLISION: a CONTAINER cell (list / dict / nested list / pandas Series) holding a large numpy array is hashed through repr(), which numpy summarises ('...') above 1000 elements: two frames whose arrays differ in the middle share one frame_hash although the documentation says v3 collides only when equal by value and type (the direct array cell was fixed in round 21; containers were not).")
def test_pin_container_cells_with_large_arrays_do_not_collide(cell):
    a = np.arange(3000.0)
    b = a.copy()
    b[1500] = -1.0
    mk = {"list": lambda x: [x], "dict": lambda x: {"a": x}, "nested_list": lambda x: [[x]], "series": lambda x: pd.Series(x)}[cell]

    def fr(v):
        s = pd.Series([None], dtype=object)
        s.iloc[0] = v
        return pd.DataFrame({"x": s})
    assert _H(fr(mk(a))) != _H(fr(mk(b)))


@_xf("SILENT-WRONG-DATA: committing a tz-aware frame whose instants equal an earlier commit but whose ZONE differs (Asia/Tokyo vs UTC) returns the FIRST version (the hash and _same_content ignore the zone name) and load() hands back the UTC frame: the caller committed one wall-clock labelling and reads another (daily bucketing by .dt.date differs). Same class as the index-name / categories gap closed in round 21.")
def test_pin_commit_of_a_frame_differing_only_by_timezone_name_is_not_silently_merged():
    from src.research.datalayer import DataLayerError, DatasetVersions
    i = pd.date_range("2020-01-01", periods=3, tz="UTC")
    a = pd.DataFrame({"x": [1, 2, 3]}, index=i)
    b = pd.DataFrame({"x": [1, 2, 3]}, index=i.tz_convert("Asia/Tokyo"))
    with tempfile.TemporaryDirectory() as t:
        v = DatasetVersions(t)
        ma = v.commit("d", a)
        try:
            mb = v.commit("d", b)
        except DataLayerError:
            return                                                         # refusing is acceptable
        back = v.load("d", mb["version"])
        assert str(back.index.tz) == "Asia/Tokyo" or mb["version"] != ma["version"]


# ------------------------------------------------------------------ route readers that drop or keep the zone
def _app():
    from tests.test_fund_api import make_app
    return make_app(pathlib.Path(tempfile.mkdtemp()))


def _combine_dev_end(text):
    from src.webapp import ml_api
    app = _app()
    got = {}

    def fake(registry, ids, methods, **kw):
        got.update(kw)
        raise ml_api.ApiError("stop")
    real = ml_api.en.combine_experiments
    ml_api.en.combine_experiments = fake
    try:
        try:
            app.extra_post["/api/ml/combine"]({"ids": ["a", "b"], "development_end": text})
        except ml_api.ApiError as exc:
            if str(exc) != "stop":
                return ("refused", str(exc))
    finally:
        ml_api.en.combine_experiments = real
    return ("passed", got.get("development_end"))


def test_control_combine_accepts_a_plain_date():
    assert _combine_dev_end("2023-02-10") == ("passed", "2023-02-10")


@pytest.mark.parametrize("text,utc_day", [("2023-02-10T00:30:00+05:00", "2023-02-09"), ("2023-02-10T23:30:00-05:00", "2023-02-11")])
@_xf("SILENT-DAY-SHIFT (API): POST /api/ml/combine reads development_end with as_timestamp(...).date(), which KEEPS the offset and returns the LOCAL calendar date: 2023-02-10T00:30:00+05:00 (= 2023-02-09 19:30Z) becomes 2023-02-10, a development window one day longer than the stated instant; 23:30-05:00 (= 2023-02-11 04:30Z) becomes 2023-02-10. The round-21 fix converted the fund-lab / ml _date readers but not this one.")
def test_pin_combine_development_end_converts_an_aware_instant_to_utc(text, utc_day):
    assert _combine_dev_end(text) == ("passed", utc_day)


@pytest.mark.parametrize("text", ["2023-02-10 10:00", "2023-02-10T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED (API): POST /api/ml/combine accepts a zone-less clock time for development_end and reads it as a calendar date (the repository's own boundary rule refuses it).")
def test_pin_combine_development_end_refuses_zone_less_clock_text(text):
    assert _combine_dev_end(text)[0] == "refused"


@pytest.mark.parametrize("text,utc_day", [("2023-02-10T00:30:00+05:00", "2023-02-09"), ("2023-02-10T23:30:00-05:00", "2023-02-11")])
@_xf("SILENT-DAY-SHIFT (API): data_api._chain_date reads chain_date through as_timestamp(...).date() and keeps the local calendar date of an offset text (the option chain of the WRONG past day is rebuilt).")
def test_pin_chain_date_converts_an_aware_instant_to_utc(text, utc_day):
    from src.webapp.data_api import DataApi
    assert DataApi._chain_date({"chain_source": "massive_past", "chain_date": text}) == utc_day


@pytest.mark.parametrize("text", ["2023-02-10 10:00", "2023-02-10T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED (API): data_api._chain_date accepts a zone-less clock time as a day.")
def test_pin_chain_date_refuses_zone_less_clock_text(text):
    from src.webapp.data_api import ApiError, DataApi
    with pytest.raises(ApiError):
        DataApi._chain_date({"chain_source": "massive_past", "chain_date": text})


# ------------------------------------------------------------------ research / holdout boundary readers left ungated by round 21 (synthetic registry only; nothing is frozen or evaluated)
_REG = {"holdouts": [{"holdout_id": "SYN", "assets": ["ZZZ"], "covers_from": "2020-01-01", "covers_through": "2020-06-30"}]}


def test_control_classify_use_catches_the_covered_day_given_as_a_date():
    from src.research import prereg as pr
    with pytest.raises(pr.ConsumedHoldoutError):
        pr.classify_use(["ZZZ"], "2020-06-30", "2020-07-31", "confirmatory", registry=_REG)


@pytest.mark.parametrize("start", ["2020-06-30T10:00:00Z", "2020-06-30T23:59:59+00:00"])
@_xf("HOLDOUT-BOUNDARY HOLE: classify_use compares use_start with covers_through parsed as MIDNIGHT, so a confirmatory use that starts at any clock time on the last covered day (2020-06-30T10:00:00Z, an instant inside the consumed window) is classified as NOT overlapping (allowed, consumed_overlap []). A day-valued covers_through is inclusive of that whole day.")
def test_pin_classify_use_treats_covers_through_as_a_whole_day(start):
    from src.research import prereg as pr
    with pytest.raises(pr.ConsumedHoldoutError):
        pr.classify_use(["ZZZ"], start, "2020-07-31", "confirmatory", registry=_REG)


@pytest.mark.parametrize("start", ["2020-06-30 10:00", "2020-06-30T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED AT THE HOLDOUT BOUNDARY: classify_use (reachable from the prereg API route) reads a zone-less clock time as naive UTC; the round-21 fixer left it ungated and listed it as exempt, but it decides whether a confirmatory use overlaps a consumed holdout (the same defect class gated at ts_foundation.check_evaluation_window).")
def test_pin_classify_use_refuses_zone_less_clock_text(start):
    from src.research import prereg as pr
    with pytest.raises(pr.PreregError):
        pr.classify_use(["ZZZ"], start, "2020-07-31", "exploratory", registry=_REG)


@pytest.mark.parametrize("text", ["2020-06-30 23:30", "2020-06-30T23:30:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED: prereg.holdout_start_from_freeze reads a zone-less frozen_at as naive UTC (an aware text is converted correctly, a zone-less one moves the holdout start by the writer's zone offset). The freeze instant fixes the first holdout session.")
def test_pin_holdout_start_from_freeze_refuses_zone_less_clock_text(text):
    from src.research import prereg as pr
    with pytest.raises(pr.PreregError):
        pr.holdout_start_from_freeze(text, 5)


@pytest.mark.parametrize("now", ["2020-01-01 10:00", "2020-01-01T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED: RestPollingAdapter.poll(now) stamps available_at (the AVAILABILITY timestamp of every polled event) with a zone-less clock text read as naive UTC; marketdata/loaders.py already refuses the same text for window edges (line 250) and the engine policy is 'a naive Timestamp object is the engine's own clock, a zone-less TEXT is refused'.")
def test_pin_rest_polling_adapter_refuses_zone_less_clock_text(now):
    from src.marketdata.loaders import RestPollingAdapter
    ad = RestPollingAdapter(lambda cur: [{"timestamp": "2020-01-01T00:00:00Z", "instrument_id": "A", "event_type": "x"}])
    with pytest.raises(ValueError):
        ad.poll(now)


# ------------------------------------------------------------------ the strict-time-gate guard and the parse guard
def _fn(src):
    n = ast.parse(src).body[-1]
    return n


G = "refuse_naive_clock_time"
GUARD_EVASIONS = {
    "scalar_gate_on_a_collection": f"def f(dates):\n    {G}(dates, 'dates', ValueError)\n    return pd.DatetimeIndex(dates)\n",
    "scalar_gate_on_a_tuple_wrapper": f"def f(as_of):\n    {G}((as_of,), 'a', ValueError)\n    return use(as_of)\n",
    "scalar_gate_on_a_list_wrapper": f"def f(as_of):\n    {G}([as_of], 'a', ValueError)\n    return use(as_of)\n",
    "text_gate_on_a_collection": "def f(dates):\n    refuse_naive_clock_text(dates, 'd', ValueError)\n    return use(dates)\n",
    "hard_coded_legacy_utc_policy": "def f(as_of):\n    t = utc_clock_timestamp(as_of, 'a', ValueError, naive_clock='utc')\n    return use(t)\n",
    "legacy_policy_in_a_variable": "def f(as_of):\n    pol = 'utc'\n    t = utc_clock_timestamp(as_of, 'a', ValueError, naive_clock=pol)\n    return use(as_of)\n",
    "gate_then_rebind_from_body": f"def f(as_of, body):\n    {G}(as_of, 'a', ValueError)\n    as_of = body['when']\n    return use(as_of)\n",
    "gate_then_rebind_from_other_param": f"def f(as_of, other):\n    {G}(as_of, 'a', ValueError)\n    as_of = other\n    return use(as_of)\n",
    "gate_then_rebind_by_concatenation": f"def f(as_of):\n    {G}(as_of, 'a', ValueError)\n    as_of = str(as_of) + ' 10:00'\n    return use(as_of)\n",
    "gate_after_use_in_one_statement": f"def f(as_of):\n    return use(as_of), {G}(as_of, 'a', ValueError)\n",
    "gate_after_use_in_a_list_literal": f"def f(as_of):\n    x = [use(as_of), {G}(as_of, 'a', ValueError)]\n    return x\n",
    "gate_inside_a_custom_swallowing_context": f"def f(as_of):\n    with swallow():\n        {G}(as_of, 'a', ValueError)\n    return use(as_of)\n",
}


@pytest.mark.parametrize("name", sorted(GUARD_EVASIONS))
@_xf("GUARD-EVASION: the rebuilt strict-time-gate guard accepts this idiom as 'gated' although the gate cannot refuse the value that is used (wrong-arity gate, hard-coded legacy policy, the parameter rebound after the gate, or the use evaluated before the gate in the same statement).")
def test_pin_the_strict_gate_guard_rejects_this_idiom(name):
    from tests.strict_gate_guard import is_gated, time_params
    fn = _fn(GUARD_EVASIONS[name])
    names = time_params(fn)
    assert names and not is_gated(fn, names)


BLIND = {
    "body_get": "def f(body):\n    d = body.get('day')\n    return pd.Timestamp(d)\n",
    "body_subscript": "def f(body):\n    return pd.Timestamp(body['as_of'])\n",
    "kwargs_subscript": "def f(**kw):\n    return pd.Timestamp(kw['as_of'])\n",
    "getattr_request": "def f(req):\n    return pd.Timestamp(getattr(req, 'as_of'))\n",
    "unpacked_args": "def f(args):\n    as_of, = args\n    return pd.Timestamp(as_of)\n",
}


@pytest.mark.parametrize("name", sorted(BLIND))
@_xf("GUARD-BLIND-SPOT: a time read from a request dict / kwargs / getattr / unpacking (the shape of an API route handler) is not a time PARAMETER, so the guard never lists the function; the round-21 combine.development_end and data_api.chain_date defects live in exactly this shape.")
def test_pin_the_strict_gate_guard_sees_a_time_read_from_a_request_mapping(name):
    from tests.strict_gate_guard import time_params
    assert time_params(_fn(BLIND[name]))


PARSE_EVASIONS = {
    "email_parsedate_to_datetime": "from email.utils import parsedate_to_datetime\ndef f(x):\n    return parsedate_to_datetime(x)\n",
    "email_parsedate_tz": "import email.utils\ndef f(x):\n    return email.utils.parsedate_tz(x)\n",
    "numpy_busday_offset_text": "import numpy as np\ndef f(x):\n    return np.busday_offset(x, 1)\n",
    "numpy_is_busday_text": "import numpy as np\ndef f(x):\n    return np.is_busday(x)\n",
    "numpy_busday_count_text": "import numpy as np\ndef f(x, y):\n    return np.busday_count(x, y)\n",
    "polars_cast_datetime": "import polars as pl\ndef f(df):\n    return df.with_columns(pl.col('a').cast(pl.Datetime))\n",
    "pandas_arrays_datetimearray": "import pandas as pd\ndef f(x):\n    return pd.arrays.DatetimeArray._from_sequence(x)\n",
    "pandas_libs_tslib": "from pandas._libs import tslib\ndef f(x):\n    return tslib.array_to_datetime(x)\n",
}


@pytest.mark.parametrize("name", sorted(PARSE_EVASIONS))
@_xf("GUARD-EVASION (parse guard): this text-to-instant conversion of a non-literal is not flagged by the parse guard (stdlib email.utils, numpy business-day functions on text, polars cast to Datetime, pandas array constructors).")
def test_pin_the_parse_guard_flags_this_text_to_time_conversion(name):
    from tests.test_time_parse_guard import _hits
    assert _hits(PARSE_EVASIONS[name])


# ------------------------------------------------------------------ route sweep findings (round 22 sweep of the extra_get / extra_post table)
def _first(app_route, table, body):
    import json
    import re
    r = table[app_route](body)
    return re.findall(r'"first": "([^"]*)"', json.dumps(r, default=str))[0]


@_xf("SILENT-DAY-SHIFT (API): POST/GET /api/regimes/bayes/illustration reads start with the offset kept and the local date: 2023-02-10T00:30:00+05:00 (= 2023-02-09 19:30Z) starts the series on 2023-02-10 while the equal instant 2023-02-09T19:30:00Z starts it on 2023-02-09.")
def test_pin_bayes_illustration_start_converts_an_aware_instant_to_utc():
    app = _app()
    tbl = app.extra_post if "/api/regimes/bayes/illustration" in app.extra_post else app.extra_get
    a = _first("/api/regimes/bayes/illustration", tbl, {"start": "2023-02-10T00:30:00+05:00"})
    b = _first("/api/regimes/bayes/illustration", tbl, {"start": "2023-02-09T19:30:00Z"})
    assert a == b


@pytest.mark.parametrize("text", ["2023-02-10 10:00", "2023-02-10T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED (API): /api/regimes/bayes/illustration accepts a zone-less clock time for start.")
def test_pin_bayes_illustration_start_refuses_zone_less_clock_text(text):
    app = _app()
    tbl = app.extra_post if "/api/regimes/bayes/illustration" in app.extra_post else app.extra_get
    with pytest.raises(Exception):
        tbl["/api/regimes/bayes/illustration"]({"start": text})


@pytest.mark.parametrize("text", ["2023-02-10 10:00", "2023-02-10T10:00:00"])
@_xf("ZONE-LESS CLOCK TEXT ACCEPTED (API): GET /api/fund/custom (fundamentals store custom_observations, a point-in-time 'as they were known' reader listed as exempt by the round-21 guard) accepts a zone-less as_of clock text and reads it as naive UTC, where every other as_of reader refuses it.")
def test_pin_fund_custom_as_of_refuses_zone_less_clock_text(text):
    app = _app()
    with pytest.raises(Exception):
        app.extra_get["/api/fund/custom"]({"as_of": text})


# ------------------------------------------------------------------ a round-21 regression
@_xf("REGRESSION (round 21, src/research/ts_foundation.py): check_evaluation_window now refuses EVERY naive Timestamp OBJECT that carries a clock time, but its caller _check_origin passes h.index[-1], the last label of a forecasting History (an intraday index is the engine's own naive-UTC clock, which the repository policy leaves unchanged; only zone-less TEXT is refused). The round-21 commit breaks tests/test_webapp_research_pages_browser.py::test_the_evidence_page_lists_every_check_with_its_rule_and_runs_the_control_and_the_feature_study (green at c41d4ad, red at cc482ec; reverting only this file turns it green again).")
def test_pin_check_evaluation_window_accepts_a_naive_timestamp_object_clock_after_the_cutoff():
    import types
    from src.research import ts_foundation as tf
    rec = types.SimpleNamespace(cutoff=pd.Timestamp("2020-01-01"), training_cutoff="2020-01-01", contamination="x")
    tf.check_evaluation_window(rec, pd.Timestamp("2024-01-02 10:00"))                            # must not raise
