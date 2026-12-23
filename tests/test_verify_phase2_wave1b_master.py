"""Independent verification (wave 1b) of src/instruments/master.py (P24.04.01, P24.04.02). Synthetic fixtures; a brute-force reference model written here decides what a lookup must return."""
from __future__ import annotations

import copy
import itertools
import json
import random
import re
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.instruments import master as M
from src.instruments.master import (AmbiguousIdentifier, CoverageError, IdentifierNotFound, InstrumentMaster, InstrumentMasterError, OverlapError)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))


def d(day: int) -> str:
    return (pd.Timestamp("2020-01-01") + pd.Timedelta(days=day)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------------------------------------------- criterion: rename / CUSIP change keep the id; ticker reuse differs by date
def test_rename_and_cusip_change_keep_the_id_and_history_is_queryable():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "ISSUER-A", d(0))
    m.add_identifier(a, "ticker", "old", d(0), exchange="XNAS")
    m.add_identifier(a, "cusip", "037833100", d(0))
    m.change_identifier(a, "ticker", "new", d(100), d(100), exchange="XNAS")
    m.change_identifier(a, "cusip", "037833999", d(100), d(100))
    assert m.resolve("ticker", "OLD", d(50)).instrument_id == a and m.resolve("ticker", "new", d(100)).instrument_id == a
    assert m.resolve("cusip", "037833100", d(99)).instrument_id == a == m.resolve("cusip", "037833999", d(100)).instrument_id
    for gone in (("ticker", "NEW", d(99)), ("ticker", "OLD", d(100)), ("cusip", "037833999", d(99)), ("cusip", "037833100", d(100))):
        with pytest.raises(IdentifierNotFound):
            m.resolve(*gone)
    h = m.history(a, "ticker", exchange="XNAS")
    assert [(x["value"], x["valid_from"][:10], (x["valid_to"] or "")[:10]) for x in h] == [("OLD", d(0), d(100)), ("NEW", d(100), "")]
    assert m.identifiers(a, d(10)) == {("ticker", "XNAS"): "OLD", ("cusip", ""): "037833100"}
    assert any(e.kind == "ticker_change" for e in m._events)


def test_ticker_reused_by_another_issuer_resolves_to_different_ids_on_different_dates_and_same_day_handover():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "ISSUER-A", d(0))
    b = m.add_instrument("equity", "ISSUER-B", d(0))
    m.add_identifier(a, "ticker", "ZZZ", d(0), exchange="X")
    m.delist(a, d(200), terminal_policy="supplied", terminal_return=-0.5, policy_source="fixture")
    m.add_identifier(b, "ticker", "ZZZ", d(200), exchange="X")                     # handed over on the very day
    assert m.resolve("ticker", "ZZZ", d(199)).instrument_id == a
    assert m.resolve("ticker", "ZZZ", d(200)).instrument_id == b
    assert m.resolve("ticker", "ZZZ", d(500)).instrument_id == b
    assert a != b and m.issuer(a) != m.issuer(b)
    # an overlap is refused, both ways
    m2 = InstrumentMaster()
    x, y = m2.add_instrument("equity", "A", d(0)), m2.add_instrument("equity", "B", d(0))
    m2.add_identifier(x, "ticker", "Q", d(0), d(100), exchange="X")
    with pytest.raises(OverlapError):
        m2.add_identifier(y, "ticker", "Q", d(99), exchange="X")
    m2.add_identifier(y, "ticker", "Q", d(100), exchange="X")
    with pytest.raises(OverlapError):
        m2.add_identifier(x, "ticker", "Q", d(50), d(60), exchange="X", known_at=d(60))     # inside the existing interval of itself with another... same key different valid_from
    with pytest.raises(OverlapError):
        m2.add_identifier(x, "ticker", "R", d(10), exchange="X", known_at=d(10))              # two tickers for one instrument/exchange at once
    assert m2.resolve("ticker", "Q", d(99)).instrument_id == x and m2.resolve("ticker", "Q", d(100)).instrument_id == y


def test_ambiguity_across_exchanges_is_explicit_and_exchange_disambiguates_and_never_guesses():
    m = InstrumentMaster()
    a, b = m.add_instrument("equity", "A", d(0)), m.add_instrument("equity", "B", d(0))
    m.add_identifier(a, "ticker", "DUP", d(0), exchange="XNYS")
    m.add_identifier(b, "ticker", "DUP", d(0), exchange="XLON")
    with pytest.raises(AmbiguousIdentifier) as e:
        m.resolve("ticker", "DUP", d(5))
    assert set(e.value.candidates) == {a, b}
    assert m.resolve("ticker", "DUP", d(5), exchange="xnys").instrument_id == a
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "DUP", d(5), exchange="XTKS")
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "NOPE", d(5))
    with pytest.raises(InstrumentMasterError):
        m.resolve("bogus", "DUP", d(5))
    with pytest.raises(InstrumentMasterError):
        m.add_instrument("equity", "  ", d(0))
    with pytest.raises(InstrumentMasterError):
        m.add_instrument("stonks", "A", d(0))
    with pytest.raises(InstrumentMasterError):
        m.add_identifier(a, "isin", "NOT-AN-ISIN", d(0))
    m.add_identifier(a, "isin", "US0378331005", d(0))
    assert m.resolve("isin", "us0378331005", d(1)).instrument_id == a


# ---------------------------------------------------------------------------------------------------------------- two clocks: late announcements and the future-mutation property
def test_late_announced_rename_is_invisible_before_its_known_time_and_hindsight_is_labelled():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "A", d(0))
    m.add_identifier(a, "ticker", "OLD", d(0), exchange="X")
    m.change_identifier(a, "ticker", "NEW", effective=d(100), known_at=d(130), exchange="X")        # effective day 100, announced day 130
    assert m.resolve("ticker", "OLD", d(110)).instrument_id == a                                       # a researcher on day 110 still knew OLD
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "NEW", d(110))
    r = m.resolve("ticker", "NEW", d(110), known_at=d(130))
    assert r.instrument_id == a and r.hindsight is True
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "OLD", d(110), known_at=d(130))
    assert m.resolve("ticker", "OLD", d(110)).hindsight is False
    assert m.resolve("ticker", "NEW", d(135)).hindsight is False
    assert m.identifiers(a, d(110)) == {("ticker", "X"): "OLD"} and m.identifiers(a, d(110), known_at=d(131)) == {("ticker", "X"): "NEW"}


def _random_master(rng: random.Random, n_ops: int):
    m = InstrumentMaster()
    ids = []
    log = []
    for step in range(n_ops):
        k = step * 3 + rng.randint(0, 2)
        op = rng.random()
        try:
            if op < 0.2 or not ids:
                ids.append(m.add_instrument("equity", f"I{rng.randint(0, 5)}", d(k)))
            elif op < 0.55:
                i = rng.choice(ids)
                m.add_identifier(i, "ticker", rng.choice("ABCDE"), d(k + rng.randint(0, 5)), d(k + rng.randint(6, 60)) if rng.random() < 0.5 else None, d(k + rng.randint(0, 8)), exchange=rng.choice(["X", "Y"]))
            elif op < 0.75:
                m.change_identifier(rng.choice(ids), "ticker", rng.choice("ABCDEF"), d(k + rng.randint(1, 20)), d(k + rng.randint(0, 25)), exchange=rng.choice(["X", "Y"]))
            elif op < 0.9:
                m.delist(rng.choice(ids), d(k + rng.randint(1, 20)), d(k + rng.randint(0, 25)), terminal_policy="missing")
            else:
                m.record_event(rng.choice(ids), "listing", d(k + rng.randint(-5, 5)), d(k + rng.randint(0, 6)))
            log.append(step)
        except InstrumentMasterError:
            continue
    return m, ids


def ref_resolve(m: InstrumentMaster, scheme, value, as_of, known_at, exchange=None):
    """Brute force straight from the assertion list: latest assertion per key known at K, then interval membership."""
    A, K = pd.Timestamp(as_of), pd.Timestamp(known_at)
    best = {}
    for a in m._assertions:
        if pd.Timestamp(a.known_at[:-1]) > K:
            continue
        k = (a.instrument_id, a.scheme, a.value, a.exchange, a.valid_from)
        if k not in best or (pd.Timestamp(a.known_at[:-1]), a.seq) >= (pd.Timestamp(best[k].known_at[:-1]), best[k].seq):
            best[k] = a
    hits = {x.instrument_id for x in best.values() if x.scheme == scheme and x.value == value.upper() and (exchange is None or x.exchange == exchange.upper())
            and pd.Timestamp(x.valid_from[:-1]) <= A and (x.valid_to is None or A < pd.Timestamp(x.valid_to[:-1]))
            and pd.Timestamp(m._instruments[x.instrument_id].known_at[:-1]) <= K}
    return sorted(hits)


def test_resolve_equals_brute_force_reference_and_never_returns_two_ids_on_random_histories():
    rng = random.Random(4)
    checked = 0
    for trial in range(25):
        m, ids = _random_master(rng, 70)
        for _ in range(60):
            v, a_, k_ = rng.choice("ABCDEF"), rng.randint(0, 220), rng.randint(0, 260)
            exch = rng.choice([None, "X", "Y"])
            want = ref_resolve(m, "ticker", v, d(a_), d(k_), exch)
            try:
                got = m.resolve("ticker", v, d(a_), exchange=exch, known_at=d(k_)).instrument_id
                assert want == [got]
            except IdentifierNotFound:
                assert want == []
            except AmbiguousIdentifier as e:
                assert exch is None and sorted(e.candidates) == want and len(want) > 1           # only a lookup without an exchange can be ambiguous, and it names exactly the candidates
            checked += 1
    assert checked == 1500


def test_future_mutation_cannot_change_what_was_visible_earlier():
    rng = random.Random(8)
    for trial in range(15):
        m, ids = _random_master(rng, 50)
        cut = d(rng.randint(40, 120))
        grid = [(rng.choice("ABCDEF"), d(rng.randint(0, 200)), rng.choice([None, "X", "Y"])) for _ in range(60)]

        def answers():
            out = []
            for v, a_, ex in grid:
                try:
                    out.append(m.resolve("ticker", v, a_, exchange=ex, known_at=cut).instrument_id)
                except InstrumentMasterError as e:
                    out.append(type(e).__name__)
            cov = [m.coverage("ticker", a_, known_at=cut) for _, a_, _ in grid[:5]]
            uni = []
            for v, a_, ex in grid[:10]:
                try:
                    uni.append(m.universe_on(a_, known_at=cut, allow_incomplete=True).ids)
                except CoverageError:
                    uni.append("cov")
            return out, cov, uni, [m.terminal_policy(i, known_at=cut) for i in ids]
        before = answers()
        n_before = len(m._assertions)
        base_ids = list(ids)
        # many later-known mutations (known strictly after the cut): renames, delistings, new identifiers, coverage changes, even corrections of earlier keys
        for j in range(40):
            kk = d(rng.randint(130, 300))
            try:
                op = rng.random()
                if op < 0.3:
                    i = m.add_instrument("equity", f"L{j}", kk)
                    m.add_identifier(i, "ticker", rng.choice("ABCDEF"), kk, known_at=kk, exchange=rng.choice(["X", "Y"]))
                elif op < 0.6:
                    m.change_identifier(rng.choice(base_ids), "ticker", rng.choice("ABCDEF"), d(rng.randint(10, 250)), kk, exchange=rng.choice(["X", "Y"]))
                elif op < 0.8:
                    m.delist(rng.choice(base_ids), d(rng.randint(10, 250)), kk, terminal_policy="missing")
                else:
                    m.declare_coverage(rng.choice(["ticker", "universe"]), rng.choice(["complete", "incomplete", "unavailable"]), d(rng.randint(0, 250)), kk)
            except InstrumentMasterError:
                continue
        assert answers() == before


@given(st.lists(st.tuples(st.sampled_from("ABC"), st.sampled_from(["X", "Y"]), st.integers(0, 40), st.integers(1, 30), st.integers(0, 50), st.integers(0, 2)), min_size=1, max_size=10))
@PROFILE
def test_property_accepted_writes_never_create_an_ambiguous_view(items):
    m = InstrumentMaster()
    ids = [m.add_instrument("equity", f"I{i}", d(0)) for i in range(3)]
    for tk, ex, vf, ln, dk, who in items:
        try:
            m.add_identifier(ids[who], "ticker", tk, d(vf), d(vf + ln) if ln % 2 else None, d(vf + dk % 7), exchange=ex)
        except InstrumentMasterError:
            continue
    for k in range(0, 100, 7):
        for a_ in range(0, 90, 5):
            for tk, ex in itertools.product("ABC", ("X", "Y")):
                try:
                    m.resolve("ticker", tk, d(a_), exchange=ex, known_at=d(k))
                except IdentifierNotFound:
                    pass
                except AmbiguousIdentifier:
                    pytest.fail("ambiguous view after accepted writes")


# ---------------------------------------------------------------------------------------------------------------- lifecycle, survivorship, terminal policy, coverage
def _universe_master():
    m = InstrumentMaster()
    ids = {n: m.add_instrument("equity", f"I-{n}", d(0)) for n in "ABCD"}
    for n, i in ids.items():
        m.record_event(i, "listing", d(0), d(0))
    m.declare_coverage("universe", "complete", d(0))
    m.delist(ids["A"], d(100), d(100), terminal_policy="supplied", terminal_return=-0.4, policy_source="fixture vendor row 1")
    m.delist(ids["B"], d(300), d(300), terminal_policy="performance_loss", policy_source="assumption: Shumway convention")
    m.delist(ids["C"], d(150), d(150), terminal_policy="missing")
    m.record_event(ids["D"], "merger", d(200), d(180), successor_id=ids["A"], terminal_policy="zero_optimistic", policy_source="assumption")
    return m, ids


def test_survivorship_planted_delistings_are_excluded_after_and_included_before():
    m, ids = _universe_master()
    assert m.universe_on(d(99)).ids == tuple(sorted(ids.values()))
    assert ids["A"] not in m.universe_on(d(100)).ids and ids["A"] in m.universe_on(d(99)).ids
    assert set(m.universe_on(d(160)).ids) == {ids["B"], ids["D"]}
    assert set(m.universe_on(d(250)).ids) == {ids["B"]} and m.universe_on(d(400)).ids == ()
    # asset class filter and no-listing report
    x = m.add_instrument("future", "F", d(0))
    assert x in m.universe_on(d(10)).excluded_no_listing and x not in m.universe_on(d(10)).ids
    assert x not in m.universe_on(d(10), asset_class="equity").excluded_no_listing
    # known time: a delisting announced after the lookup is invisible; hindsight is labelled
    late = InstrumentMaster()
    i = late.add_instrument("equity", "L", d(0))
    late.record_event(i, "listing", d(0))
    late.declare_coverage("universe", "complete", d(0))
    late.delist(i, d(100), d(140), terminal_policy="missing")
    assert i in late.universe_on(d(120)).ids and i not in late.universe_on(d(120), known_at=d(140)).ids and late.universe_on(d(120), known_at=d(140)).hindsight


def test_terminal_policy_is_attached_to_the_instrument_with_source_and_missing_is_flagged_never_zero():
    m, ids = _universe_master()
    pa = m.terminal_policy(ids["A"])
    assert pa["policy"] == "supplied" and pa["terminal_return"] == -0.4 and pa["policy_source"] == "fixture vendor row 1" and pa["missing_return"] is False
    pc = m.terminal_policy(ids["C"])
    assert pc["policy"] == "missing" and pc["terminal_return"] is None and pc["missing_return"] is True
    assert m.terminal_policy(ids["B"])["policy_source"].startswith("assumption")
    assert m.terminal_policy(m.add_instrument("equity", "N", d(0))) is None
    man = m.manifest_entries(ids.values())
    assert {e["instrument_id"] for e in man} == set(ids.values()) and next(e for e in man if e["instrument_id"] == ids["C"])["missing_return"] is True
    # known-at: the policy of a late-announced delisting is not visible earlier
    assert m.terminal_policy(ids["D"], known_at=d(179)) is None and m.terminal_policy(ids["D"], known_at=d(180)) is not None
    # refusals
    for bad in (dict(terminal_policy="supplied"), dict(terminal_policy="supplied", terminal_return=-1.5, policy_source="x"), dict(terminal_policy="supplied", terminal_return=0.1), dict(terminal_policy="zero_optimistic"),
                dict(terminal_policy="missing", terminal_return=0.0), dict(terminal_policy="bogus"), dict(terminal_policy="supplied", terminal_return=float("nan"), policy_source="x")):
        n = m.add_instrument("equity", "T", d(0))
        with pytest.raises(InstrumentMasterError):
            m.record_event(n, "delisting", d(10), **bad)
        assert m.terminal_policy(n) is None
    n = m.add_instrument("equity", "T2", d(0))
    m.record_event(n, "listing", d(5))
    with pytest.raises(InstrumentMasterError):
        m.record_event(n, "delisting", d(5), terminal_policy="missing")                         # not after the listing
    m.record_event(n, "delisting", d(6), terminal_policy="missing")
    with pytest.raises(InstrumentMasterError):
        m.record_event(n, "merger", d(9), successor_id=ids["A"], terminal_policy="missing")        # second terminal event
    with pytest.raises(InstrumentMasterError):
        m.record_event(n, "merger", d(9), terminal_policy="missing")


def test_coverage_labels_default_unavailable_and_gate_the_universe():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "A", d(0))
    m.add_identifier(a, "ticker", "T", d(0))
    m.record_event(a, "listing", d(0))
    assert m.coverage("ticker", d(10)) == "unavailable" and m.resolve("ticker", "T", d(10)).coverage == "unavailable"
    with pytest.raises(CoverageError):
        m.universe_on(d(10))
    m.declare_coverage("universe", "incomplete", d(0))
    with pytest.raises(CoverageError):
        m.universe_on(d(10))
    r = m.universe_on(d(10), allow_incomplete=True)
    assert r.coverage == "incomplete" and r.hindsight is True and r.ids == (a,)                  # labelled
    m.declare_coverage("universe", "complete", d(50), d(60))
    assert m.coverage("universe", d(55)) == "incomplete" and m.coverage("universe", d(55), known_at=d(60)) == "complete" and m.coverage("universe", d(70)) == "complete"
    with pytest.raises(IdentifierNotFound) as e:
        m.resolve("ticker", "MISSING", d(10))
    assert e.value.coverage == "unavailable"
    with pytest.raises(InstrumentMasterError):
        m.declare_coverage("nonsense", "complete", d(0))
    with pytest.raises(InstrumentMasterError):
        m.declare_coverage("ticker", "maybe", d(0))


# ---------------------------------------------------------------------------------------------------------------- time handling
@pytest.mark.parametrize("bad", ["2020-03-08 02:30", "2020-03-08T02:30:00", pd.Timestamp("2020-03-08 02:30"), "10:30", "jan 5", 20200308, "now", None, ""])
def test_naive_clock_times_numbers_and_words_are_refused(bad):
    m = InstrumentMaster()
    with pytest.raises(InstrumentMasterError):
        m.add_instrument("equity", "A", bad)


def test_dst_instants_and_zone_forms_are_exact():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    # ticker valid only for the first of the two 01:30 NY instants on the fall-back night 2020-11-01
    m.add_identifier(a, "ticker", "T", "2020-11-01T01:00:00-04:00", "2020-11-01T01:30:00-05:00", known_at="2020-11-01T01:00:00-04:00", exchange="X")
    # [05:00Z, 06:30Z)
    assert m.resolve("ticker", "T", "2020-11-01T05:59:59Z", exchange="X").instrument_id == a
    assert m.resolve("ticker", "T", "2020-11-01T01:30:00-04:00", exchange="X").instrument_id == a          # 05:30Z inside
    assert m.resolve("ticker", "T", "2020-11-01T06:29:59Z", exchange="X").instrument_id == a
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "T", "2020-11-01T01:30:00-05:00", exchange="X")                                # 06:30Z: half-open end
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "T", "2020-11-01T04:59:59Z", exchange="X")
    assert m.resolve("ticker", "T", pd.Timestamp("2020-11-01 05:30", tz="UTC"), exchange="X").as_of.startswith("2020-11-01T05:30:00")
    assert m.resolve("ticker", "T", "2020-11-01T11:00:00+05:30", exchange="X").as_of.startswith("2020-11-01T05:30:00")       # an offset form of the same instant
    with pytest.raises(InstrumentMasterError):
        m.add_identifier(a, "ticker", "U", "2020-11-02", "2020-11-01", exchange="X")                        # empty interval


# ---------------------------------------------------------------------------------------------------------------- persistence, checksum, replay
def _store(tmp_path):
    m, ids = _universe_master()
    m.add_identifier(ids["B"], "ticker", "BBB", d(0), exchange="X")
    m.change_identifier(ids["B"], "ticker", "BB2", d(50), d(60), exchange="X")
    m.declare_coverage("ticker", "complete", d(0))
    return m, ids


def test_save_load_round_trip_replays_to_the_same_answers_and_digest(tmp_path):
    m, ids = _store(tmp_path)
    p = tmp_path / "m.json"
    dig = m.save(p)
    m2 = InstrumentMaster.load(p)
    assert m2.to_payload() == m.to_payload() and m2.save(tmp_path / "m2.json") == dig
    for a_, k_ in itertools.product((10, 55, 70, 120), (10, 70, 200)):
        for t in ("BBB", "BB2"):
            def r(mm):
                try:
                    return mm.resolve("ticker", t, d(a_), exchange="X", known_at=d(k_)).instrument_id
                except InstrumentMasterError as e:
                    return type(e).__name__
            assert r(m) == r(m2)
    assert m2.universe_on(d(160)).ids == m.universe_on(d(160)).ids


def test_tamper_and_damage_are_detected(tmp_path):
    m, ids = _store(tmp_path)
    p = tmp_path / "m.json"
    m.save(p)
    raw = p.read_text()
    doc = json.loads(raw)
    cases = {}
    t1 = copy.deepcopy(doc); t1["payload"]["assertions"][0]["value"] = "ZZZ"; cases["value edit"] = t1
    t2 = copy.deepcopy(doc); t2["payload"]["events"].pop(); cases["event removed"] = t2
    t3 = copy.deepcopy(doc); t3["sha256"] = "0" * 64; cases["digest replaced"] = t3
    t4 = copy.deepcopy(doc); t4["format"] = "other"; cases["format"] = t4
    t5 = copy.deepcopy(doc); t5["payload"]["instruments"][0]["issuer_id"] = "EVIL"; cases["issuer edit"] = t5
    t6 = copy.deepcopy(doc); t6["payload"]["coverage"][0]["status"] = "unavailable"; cases["coverage edit"] = t6
    for name, bad in cases.items():
        q = tmp_path / f"bad_{name.replace(' ', '_')}.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(InstrumentMasterError):
            InstrumentMaster.load(q)
    (tmp_path / "trunc.json").write_text(raw[: len(raw) // 2])
    with pytest.raises(ValueError):
        InstrumentMaster.load(tmp_path / "trunc.json")
    # a doctored payload WITH a recomputed digest still has to replay to itself: an inconsistent history is refused by the replay
    forged = copy.deepcopy(doc)
    forged["payload"]["assertions"].append(dict(forged["payload"]["assertions"][0], seq=len(forged["payload"]["assertions"]), instrument_id=ids["C"], known_at="2020-01-05T00:00:00Z"))
    forged["sha256"] = M._digest(forged["payload"])
    (tmp_path / "forged.json").write_text(json.dumps(forged))
    with pytest.raises(InstrumentMasterError):
        InstrumentMaster.load(tmp_path / "forged.json")


# ---------------------------------------------------------------------------------------------------------------- symbols
@pytest.mark.parametrize("root,exp,right,strike", [("AAPL", "2026-12-18", "C", 150.0), ("SPY", "2027-01-15", "put", 412.5), ("A", "2030-06-21", "P", 0.001), ("BRKB", "2026-03-20", "C", 99999.999), ("X", "2026-03-20", "call", 5.0)])
def test_occ_symbol_round_trip(root, exp, right, strike):
    s = M.occ_symbol(root, exp, right, strike)
    assert len(s) == 21 and re.fullmatch(r"[A-Z0-9 ]{6}\d{6}[CP]\d{8}", s)
    p = M.parse_occ_symbol(s)
    assert p == {"root": root, "expiry": exp, "right": "C" if right in ("C", "call") else "P", "strike": strike}


@pytest.mark.parametrize("bad", [("TOOLONGROOT", "2026-01-01", "C", 1.0), ("", "2026-01-01", "C", 1.0), ("A", "2026-01-01", "X", 1.0), ("A", "2026-01-01", "C", 0.0), ("A", "2026-01-01", "C", 1.2345), ("A", "2026-01-01", "C", 100000.0),
                                  ("A", "2026-01-01", "C", float("nan")), ("A", "2026-01-01", "C", -5.0), ("A!", "2026-01-01", "C", 5.0)])
def test_occ_symbol_refusals_no_guessing(bad):
    with pytest.raises(InstrumentMasterError):
        M.occ_symbol(*bad)
    with pytest.raises(InstrumentMasterError):
        M.parse_occ_symbol("garbage")


def test_futures_root_and_expiry_round_trip_and_century_is_not_invented():
    for root, y, mth in (("ES", 2026, 3), ("CL", 2031, 12), ("ZN", 2099, 6), ("NQ", 2000, 1)):
        s = M.futures_symbol(root, y, mth)
        p = M.parse_futures_symbol(s)
        assert p == {"root": root, "delivery_month": mth, "year2": y % 100}
    for bad in ("ES", "ESA26", "es26", "ESH2026", "ESH6", "E1H26", ""):
        with pytest.raises(InstrumentMasterError):
            M.parse_futures_symbol(bad)
    for bad in (("ES", 2026, 0), ("ES", 2026, 13), ("E5", 2026, 3), ("", 2026, 3), ("ES", -1, 3)):
        with pytest.raises(InstrumentMasterError):
            M.futures_symbol(*bad)


# ---------------------------------------------------------------------------------------------------------------- adapters: pure, read-only, honest
def test_import_adapter_is_read_only_requires_a_known_time_and_labels_hindsight():
    secs = [{"security_id": 1, "ticker": "AAA", "exchange": "X"}, {"security_id": 2, "ticker": "BBB", "exchange": "X"}]
    aliases = [{"security_id": 1, "ticker": "OLD", "exchange": "X", "valid_from": "2010-01-01", "valid_to": "2014-12-31"}, {"security_id": 1, "ticker": "AAA", "exchange": "X", "valid_from": "2015-01-01", "valid_to": None},
               {"security_id": 2, "ticker": "BBB", "exchange": "X", "valid_from": "2012-01-01", "valid_to": None}]
    links = [{"security_id": 1, "issuer_id": "ISS-1"}]
    before = copy.deepcopy((secs, aliases, links))
    m = InstrumentMaster()
    with pytest.raises(InstrumentMasterError):
        M.import_security_master_rows(m, secs, aliases, links)                                       # no known time: refused, not defaulted
    assert m._instruments == {} and m._assertions == []
    out = M.import_security_master_rows(m, secs, aliases, links, known_at="2020-01-01")
    assert (secs, aliases, links) == before and out["hindsight_import"] is True
    a, b = out["id_map"][1], out["id_map"][2]
    assert m.issuer(a) == "ISS-1" and m.issuer(b) == "fundamentals:2"
    assert m.resolve("ticker", "OLD", "2014-12-31", known_at="2020-01-01").instrument_id == a      # inclusive last day converted to half-open
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "OLD", "2015-01-01", known_at="2020-01-01")
    assert m.resolve("ticker", "AAA", "2015-01-01", known_at="2020-01-01").instrument_id == a
    # without hindsight the importer's blanket known time makes the history invisible before 2020: honest
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "OLD", "2013-01-01")
    per_row = [dict(r, known_at=r["valid_from"]) for r in aliases]
    m2 = InstrumentMaster()
    assert M.import_security_master_rows(m2, secs, per_row, links)["hindsight_import"] is False
    assert m2.resolve("ticker", "OLD", "2013-01-01").instrument_id


def test_universe_events_adapter_feeds_pit_universe_for_same_day_known_events():
    from src.research.universe_pit import PitUniverse
    m = InstrumentMaster()
    a, b = m.add_instrument("equity", "A", d(0)), m.add_instrument("equity", "B", d(0))
    m.record_event(a, "listing", d(0), d(0))
    m.record_event(b, "listing", d(10), d(10))
    m.delist(a, d(100), d(100), terminal_policy="missing")
    ev = M.universe_events(m)
    assert [e[1] for e in ev] == ["add", "add", "delist"] and ev == sorted(ev, key=lambda r: (r[2], r[3], r[0]))
    pit = PitUniverse("t")
    for row in ev:
        pit.record(*row)
    assert pit.store is not None


def test_delisting_policy_adapter_feeds_apply_delisting_and_never_turns_missing_into_zero():
    from src.research.datalayer import DataLayerError, apply_delisting
    m, ids = _universe_master()
    r = pd.Series([0.01] * 5, index=pd.date_range("2020-04-06", periods=5))
    p = M.delisting_policy(m, ids["A"])
    assert apply_delisting(r, p["delist_date"], p["policy"], p["delist_return"]) is not None
    miss = M.delisting_policy(m, ids["C"])
    assert miss["policy"] is None and miss["missing_return"] is True and miss["delist_return"] is None
    with pytest.raises(DataLayerError):
        apply_delisting(r, miss["delist_date"], miss["policy"], miss["delist_return"])            # the caller must choose: it is never read as zero
    ok = M.delisting_policy(m, ids["B"])
    assert ok["policy"] == "performance_loss"
    with pytest.raises(InstrumentMasterError):
        M.delisting_policy(m, m.add_instrument("equity", "never", d(0)))


def test_the_master_is_layer_2_pure_and_the_adapters_do_not_import_other_packages():
    src = (ROOT / "src/instruments/master.py").read_text()
    imports = re.findall(r"^(?:from|import) ([\w\.]+)", src, re.M)
    assert not any(i.startswith(("src.fundamentals", "src.research", "..fundamentals", "..research")) for i in imports), imports
    assert "fundamentals" not in "".join(re.findall(r"^from \.\.\w+", src, re.M)) and "research" not in "".join(re.findall(r"^from \.\.\w+", src, re.M))
    for needle in ("sqlite3", "requests", "urllib", "socket", "open(", ".connect("):
        assert needle not in src.replace("Path(path).write_text", ""), needle


# ---------------------------------------------------------------------------------------------------------------- criterion: "a rename keeps the id (tested on the existing fundamentals master)": differential vs fundamentals.security_master
def test_fundamentals_security_master_differential_rename_keeps_id_and_resolution_agrees(tmp_path):
    from src.fundamentals import security_master as sm
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore
    store = FundamentalsStore(tmp_path / "f.db")
    for t, ex in (("FB", "NASDAQ"), ("AAA", "NYSE"), ("AAA", "LSE"), ("ZED", "NYSE")):
        store.upsert_security(CompanyProfile("manual", f"{ex}:{t}", t, f"{t} Inc", exchange=ex, market="US", country="US", currency="USD"))
    sid = {(r["ticker"], r["exchange"]): int(r["security_id"]) for _, r in store.securities().iterrows()}
    sm.rename_ticker(store, sid[("FB", "NASDAQ")], "META", "2022-06-09")
    sm.rename_ticker(store, sid[("ZED", "NYSE")], "ZED2", "2021-03-01")
    sm.rename_ticker(store, sid[("ZED", "NYSE")], "ZED3", "2023-03-01")
    with store.db.transaction() as c:
        secs = [dict(zip(("security_id", "ticker", "exchange"), r)) for r in c.execute("SELECT security_id, ticker, exchange FROM securities")]
        aliases = [dict(zip(("security_id", "ticker", "exchange", "valid_from", "valid_to"), r)) for r in c.execute("SELECT security_id, ticker, exchange, valid_from, valid_to FROM security_aliases")]
    m = InstrumentMaster()
    out = M.import_security_master_rows(m, secs, aliases, known_at="2024-01-01")
    idmap = out["id_map"]
    assert len(set(idmap.values())) == len(idmap) == 4
    checked = 0
    for ticker in ("FB", "META", "AAA", "ZED", "ZED2", "ZED3", "NOPE"):
        for day in ("2019-01-01", "2021-02-28", "2021-03-01", "2022-06-08", "2022-06-09", "2023-02-28", "2023-03-01", "2025-01-01"):
            want = sm.resolve(store, ticker, as_of=day)
            try:
                got = m.resolve("ticker", ticker, day, known_at="2024-06-01")
                assert want["status"] == "ok" and idmap[want["security_id"]] == got.instrument_id, (ticker, day, want, got)
            except AmbiguousIdentifier:
                assert want["status"] == "ambiguous"
            except IdentifierNotFound:
                assert want["status"] == "not found", (ticker, day, want)
            checked += 1
    assert checked == 56
    # the rename kept the id: FB and META are one instrument
    assert m.resolve("ticker", "FB", "2022-06-08", known_at="2024-06-01").instrument_id == m.resolve("ticker", "META", "2022-06-09", known_at="2024-06-01").instrument_id
