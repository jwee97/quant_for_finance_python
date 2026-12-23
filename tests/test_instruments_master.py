"""Instrument master (P24.04.01, P24.04.02): synthetic fixtures only."""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.instruments import master as im
from src.instruments.master import (AmbiguousIdentifier, CoverageError, IdentifierNotFound, InstrumentMaster, InstrumentMasterError, OverlapError)

PROFILE = settings(max_examples=40, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])


def base() -> InstrumentMaster:
    m = InstrumentMaster()
    for k in ("ticker", "cusip", "universe"):
        m.declare_coverage(k, "complete", "1990-01-01")
    return m


def test_rename_keeps_one_id_and_resolves_as_of():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "fb", "2000-01-01", exchange="nasdaq")
    m.change_identifier(a, "ticker", "META", "2022-06-09", known_at="2022-06-01", exchange="NASDAQ")
    assert m.resolve("ticker", "FB", "2021-01-04").instrument_id == a
    assert m.resolve("ticker", "META", "2022-06-09").instrument_id == a
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "META", "2022-06-08")
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "FB", "2022-06-09")                      # half open: the old value ends at the change instant
    assert [h["value"] for h in m.history(a, "ticker", exchange="NASDAQ")] == ["FB", "META"]


def test_cusip_change_keeps_one_id():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "cusip", "037833100", "2000-01-01")
    m.change_identifier(a, "cusip", "037833AA0", "2015-01-01", known_at="2015-01-01")
    assert m.resolve("cusip", "037833100", "2010-01-01").instrument_id == m.resolve("cusip", "037833AA0", "2016-01-01").instrument_id == a
    with pytest.raises(InstrumentMasterError, match="wrong format"):
        m.add_identifier(a, "cusip", "BAD", "2020-01-01")


def test_ticker_reuse_by_different_issuer_and_delisting():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "XYZ", "2000-01-01", exchange="NYSE")
    m.delist(a, "2010-03-01", terminal_policy="missing")
    b = m.add_instrument("equity", "ISS-B", "2015-01-01")
    m.add_identifier(b, "ticker", "XYZ", "2015-01-01", exchange="NYSE")
    assert a != b and m.issuer(a) != m.issuer(b)
    assert m.resolve("ticker", "XYZ", "2005-01-01").instrument_id == a
    assert m.resolve("ticker", "XYZ", "2016-01-01").instrument_id == b
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "XYZ", "2012-01-01")                     # gap: nobody carried it


def test_overlap_is_refused_and_ambiguity_is_explicit():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    b = m.add_instrument("equity", "ISS-B", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01", "2010-01-01", exchange="NYSE")
    with pytest.raises(OverlapError):
        m.add_identifier(b, "ticker", "AAA", "2009-06-01", exchange="NYSE")
    with pytest.raises(OverlapError):
        m.add_identifier(a, "ticker", "BBB", "2005-01-01", exchange="NYSE")      # two tickers at once
    assert len(m._assertions) == 1                                                   # refused writes leave no trace
    m.add_identifier(b, "ticker", "AAA", "2000-01-01", exchange="LSE")             # same ticker, other exchange: legal
    with pytest.raises(AmbiguousIdentifier) as e:
        m.resolve("ticker", "AAA", "2005-01-01")
    assert e.value.candidates == sorted([a, b])
    assert m.resolve("ticker", "AAA", "2005-01-01", exchange="lse").instrument_id == b
    with pytest.raises(InstrumentMasterError, match="after valid_from"):
        m.add_identifier(a, "isin", "US0378331005", "2010-01-01", "2010-01-01")


def test_overlap_checked_at_later_knowledge_times():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    b = m.add_instrument("equity", "ISS-B", "2000-01-01")
    m.add_identifier(a, "ticker", "Q", "2000-01-01", "2010-01-01", known_at="2000-01-01")
    m.add_identifier(a, "ticker", "Q", "2000-01-01", "2005-01-01", known_at="2011-01-01")   # a later correction shortens it
    m.add_identifier(b, "ticker", "Q", "2006-01-01", known_at="2011-02-01")
    with pytest.raises(OverlapError):
        m.add_identifier(b, "ticker", "Q", "2004-01-01", "2005-06-01", known_at="2011-03-01")
    # before the correction was known the old interval is the belief: 2007 resolves to a (hindsight not used)
    assert m.resolve("ticker", "Q", "2007-01-01", known_at="2008-01-01").instrument_id == a
    assert m.resolve("ticker", "Q", "2007-01-01", known_at="2012-01-01").instrument_id == b


def test_known_time_hides_a_late_announced_rename():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "OLD", "2000-01-01")
    m.change_identifier(a, "ticker", "NEW", "2020-01-02", known_at="2020-01-10")           # announced 8 days after the effective date
    assert m.resolve("ticker", "OLD", "2020-01-05").instrument_id == a                     # what was believed on the 5th
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "NEW", "2020-01-05")
    r = m.resolve("ticker", "NEW", "2020-01-05", known_at="2020-02-01")
    assert r.instrument_id == a and r.hindsight is True
    assert m.resolve("ticker", "NEW", "2020-01-12").hindsight is False


def test_future_mutation_changes_nothing_earlier():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01")
    m.change_identifier(a, "ticker", "BBB", "2010-01-01", known_at="2010-01-01")
    m.delist(a, "2020-01-01", terminal_policy="missing")
    cut = "2012-01-01"
    probes = [("ticker", "AAA", "2005-01-01"), ("ticker", "BBB", "2011-01-01"), ("ticker", "BBB", "2012-01-01")]
    before = [m.resolve(*p).instrument_id for p in probes]
    uni = m.universe_on("2011-01-01")
    # rewrite / extend everything known after the cut
    m.add_identifier(a, "isin", "US0378331005", "2000-01-01", known_at="2013-01-01")
    m.add_identifier(a, "ticker", "CCC", "2000-01-01", "2005-01-01", known_at="2021-01-01", exchange="Z")      # a late, backdated, other-exchange record
    with pytest.raises(IdentifierNotFound):
        m.resolve("isin", "US0378331005", "2005-01-01")                         # invisible with the knowledge of 2005
    assert m.resolve("isin", "US0378331005", "2005-01-01", known_at="2014-01-01").hindsight is True
    m.add_instrument("equity", "ISS-C", "2014-01-01")
    m.declare_coverage("universe", "incomplete", "2000-01-01", known_at="2014-01-01")
    m.record_event(a, "listing", "1999-01-01", known_at="2015-01-01")
    assert [m.resolve(*p).instrument_id for p in probes] == before
    assert m.universe_on("2011-01-01") == uni
    # the known-at-cut view of the history ignores later records
    assert [h["value"] for h in m.history(a, "ticker", known_at=cut)] == ["AAA", "BBB"]


def test_timezone_and_dst():
    m = base()
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01", "2021-03-14T03:00:00-04:00", exchange="X")     # = 07:00Z
    m.add_identifier(a, "ticker", "BBB", "2021-03-14T03:00:00-04:00", exchange="X")
    assert m.resolve("ticker", "AAA", "2021-03-14T06:59:59Z").instrument_id == a
    assert m.resolve("ticker", "AAA", "2021-03-14T01:59:59-05:00").instrument_id == a             # = 06:59:59Z, across the US spring-forward gap
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "AAA", "2021-03-14T07:00:00Z")
    assert m.resolve("ticker", "BBB", "2021-03-14T03:00:00-04:00").instrument_id == a
    for bad in ("2021-03-14T02:30:00", "2021-03-14 02:30", 1_600_000_000, "now", "", None):
        with pytest.raises(InstrumentMasterError):
            m.resolve("ticker", "AAA", bad)


def test_coverage_labels():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "I", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01")
    assert m.resolve("ticker", "AAA", "2001-01-01").coverage == "unavailable"           # no declaration
    with pytest.raises(IdentifierNotFound) as e:
        m.resolve("ticker", "ZZZ", "2001-01-01")
    assert e.value.coverage == "unavailable"
    m.declare_coverage("ticker", "incomplete", "2000-01-01")
    m.declare_coverage("ticker", "complete", "2005-01-01", known_at="2006-01-01")
    assert m.coverage("ticker", "2007-01-01") == "complete" and m.coverage("ticker", "2005-06-01") == "incomplete"   # not yet known on that day
    with pytest.raises(CoverageError):
        m.universe_on("2001-01-01")
    m.declare_coverage("universe", "incomplete", "2000-01-01")
    with pytest.raises(CoverageError):
        m.universe_on("2001-01-01")
    assert m.universe_on("2001-01-01", allow_incomplete=True).hindsight is True


def test_delisting_universe_survivorship_and_terminal_policy():
    m = base()
    ids = {}
    for name, delist in (("DEAD", "2010-06-01"), ("LIVE", None), ("LATE", "2020-01-01")):
        i = m.add_instrument("equity", f"ISS-{name}", "2000-01-01")
        m.add_identifier(i, "ticker", name, "2000-01-01")
        m.record_event(i, "listing", "2000-01-01")
        ids[name] = i
    m.delist(ids["DEAD"], "2010-06-01", known_at="2010-06-02", terminal_policy="supplied", terminal_return=-0.42, policy_source="synthetic vendor file")
    m.delist(ids["LATE"], "2020-01-01", terminal_policy="missing")
    assert m.universe_on("2010-05-31").ids == tuple(sorted(ids.values()))
    assert ids["DEAD"] not in m.universe_on("2012-01-01").ids and ids["DEAD"] not in m.universe_on("2010-06-02").ids
    assert ids["LATE"] in m.universe_on("2019-12-31").ids and ids["LATE"] not in m.universe_on("2020-01-01").ids      # half open: out from the delisting instant
    # the delisting was only known on 06-02: the universe built with 06-01 knowledge still holds the name, the hindsight reading does not
    assert ids["DEAD"] in m.universe_on("2010-06-01").ids
    u = m.universe_on("2010-06-01", known_at="2010-06-03")
    assert ids["DEAD"] not in u.ids and u.hindsight is True
    p = m.terminal_policy(ids["DEAD"])
    assert p["policy"] == "supplied" and p["terminal_return"] == -0.42 and p["policy_source"] and not p["missing_return"]
    q = m.terminal_policy(ids["LATE"])
    assert q["missing_return"] is True and q["terminal_return"] is None                    # flagged, never zero
    assert im.delisting_policy(m, ids["LATE"])["policy"] is None and im.delisting_policy(m, ids["DEAD"])["delist_return"] == -0.42
    man = m.manifest_entries([ids["DEAD"], ids["LIVE"]])
    assert man[0]["policy_source"] == "synthetic vendor file" and man[1]["policy"] is None
    assert m.terminal_policy(ids["DEAD"], known_at="2010-06-01") is None                  # not known yet
    # the delisted instrument's identifier closed: its ticker is free
    with pytest.raises(IdentifierNotFound):
        m.resolve("ticker", "DEAD", "2011-01-01")


def test_terminal_event_validation():
    m = base()
    a = m.add_instrument("equity", "I", "2000-01-01")
    b = m.add_instrument("equity", "J", "2000-01-01")
    for kw in ({"terminal_policy": "supplied"}, {"terminal_policy": "supplied", "terminal_return": -1.0, "policy_source": "s"}, {"terminal_policy": "supplied", "terminal_return": -0.1},
               {"terminal_policy": "performance_loss"}, {"terminal_policy": "missing", "terminal_return": 0.0}, {"terminal_policy": "bogus"}, {}):
        with pytest.raises(InstrumentMasterError):
            m.record_event(a, "delisting", "2010-01-01", **kw)
    with pytest.raises(InstrumentMasterError):
        m.record_event(a, "merger", "2010-01-01", terminal_policy="missing")           # successor required
    m.record_event(a, "merger", "2010-01-01", successor_id=b, terminal_policy="supplied", terminal_return=0.05, policy_source="deal terms (synthetic)")
    with pytest.raises(InstrumentMasterError, match="already"):
        m.record_event(a, "delisting", "2011-01-01", terminal_policy="missing")
    with pytest.raises(InstrumentMasterError):
        m.record_event(b, "listing", "2000-01-01", terminal_policy="missing")


def test_symbols_round_trip():
    s = im.occ_symbol("AAPL", "2026-01-16", "call", 150.5)
    assert s == "AAPL  260116C00150500" and im.parse_occ_symbol(s) == {"root": "AAPL", "expiry": "2026-01-16", "right": "C", "strike": 150.5}
    for bad in ("AAPL", "AAPL  260116X00150500"):
        with pytest.raises(InstrumentMasterError):
            im.parse_occ_symbol(bad)
    with pytest.raises(InstrumentMasterError):
        im.occ_symbol("AAPL", "2026-01-16", "C", 150.5555)
    f = im.futures_symbol("ES", 2026, 3)
    assert f == "ESH26" and im.parse_futures_symbol(f) == {"root": "ES", "delivery_month": 3, "year2": 26}
    m = base()
    o = m.add_instrument("option", "ISS-A", "2025-01-01")
    m.add_identifier(o, "occ_symbol", s, "2025-01-01", "2026-01-17")
    assert m.resolve("occ_symbol", s, "2025-06-01").instrument_id == o
    fu = m.add_instrument("future", "CME", "2025-01-01")
    m.add_identifier(fu, "contract_symbol", f, "2025-01-01", "2026-03-21")
    assert m.resolve("contract_symbol", "esh26", "2025-06-01").instrument_id == fu


def test_persistence_checksum(tmp_path):
    m = base()
    a = m.add_instrument("equity", "I", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01", exchange="N")
    m.change_identifier(a, "ticker", "BBB", "2010-01-01", known_at="2010-01-05", exchange="N")
    m.delist(a, "2015-01-01", terminal_policy="zero_optimistic", policy_source="assumption: none recorded")
    p = tmp_path / "m.json"
    d = m.save(p)
    m2 = InstrumentMaster.load(p)
    assert m2.to_payload() == m.to_payload() and m2.resolve("ticker", "AAA", "2005-01-01").instrument_id == a
    doc = json.loads(p.read_text())
    doc["payload"]["assertions"][0]["value"] = "ZZZ"
    p.write_text(json.dumps(doc))
    with pytest.raises(InstrumentMasterError, match="checksum"):
        InstrumentMaster.load(p)
    assert len(d) == 64


def test_adapter_from_fundamentals_security_master(tmp_path):
    from src.fundamentals import security_master as sm
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore
    s = FundamentalsStore(tmp_path / "f.db")
    s.upsert_security(CompanyProfile("manual", "NASDAQ:FB", "FB", "FB Inc", exchange="NASDAQ", market="US", country="US", currency="USD"))
    sid = int(s.securities().iloc[0]["security_id"])
    sm.rename_ticker(s, sid, "META", "2022-06-09")
    securities = [{"security_id": sid, "ticker": "META", "exchange": "NASDAQ"}]
    with s.db.transaction() as c:
        rows = [dict(zip(("security_id", "ticker", "exchange", "valid_from", "valid_to"), r)) for r in c.execute("SELECT security_id, ticker, exchange, valid_from, valid_to FROM security_aliases").fetchall()]
    m = base()
    with pytest.raises(InstrumentMasterError, match="known time"):
        im.import_security_master_rows(m, securities, rows)
    out = im.import_security_master_rows(m, securities, rows, known_at="2023-01-01")
    iid = out["id_map"][sid]
    assert out["hindsight_import"] is True
    assert m.resolve("ticker", "FB", "2021-01-04", known_at="2023-01-01").instrument_id == iid == m.resolve("ticker", "META", "2023-01-04").instrument_id
    for day in ("2021-01-04", "2022-06-08", "2022-06-09", "2023-01-04"):                     # agrees with the source on every probe
        for t in ("FB", "META"):
            src = sm.resolve(s, t, as_of=day)["security_id"]
            try:
                got = m.resolve("ticker", t, day, known_at="2023-06-01").instrument_id
            except IdentifierNotFound:
                got = None
            assert (got is not None) == (src is not None)


def test_universe_events_feed_pit_universe():
    from src.research.universe_pit import PitUniverse
    m = base()
    a = m.add_instrument("equity", "I", "2000-01-01")
    m.record_event(a, "listing", "2001-01-01")
    m.delist(a, "2010-01-01", terminal_policy="missing")
    u = PitUniverse("t")
    for sec, kind, eff, known in im.universe_events(m):
        u.record(sec, kind, eff, known)
    assert len(m._events) == 2 and len(im.universe_events(m)) == 2


@given(n=st.integers(2, 6), seed=st.integers(0, 10_000))
@PROFILE
def test_property_resolution_is_a_function_of_identifier_and_time(n, seed):
    m = base()
    a = m.add_instrument("equity", "I", "2000-01-01")
    m.add_identifier(a, "ticker", "T0", "2000-01-01")
    for i in range(1, n):
        m.change_identifier(a, "ticker", f"T{i}", f"{2000 + 2 * i}-01-01", known_at=f"{2000 + 2 * i}-01-01")
    for i in range(n):
        mid = f"{2001 + 2 * i}-06-01"
        r1, r2 = m.resolve("ticker", f"T{i}", mid), m.resolve("ticker", f"T{i}", mid)
        assert r1 == r2 and r1.instrument_id == a
        for j in range(n):
            if j != i:
                with pytest.raises(IdentifierNotFound):
                    m.resolve("ticker", f"T{j}", mid)
    # JSON replay is the same master
    assert InstrumentMaster.from_payload(m.to_payload()).to_payload() == m.to_payload()


@given(k=st.integers(1, 8), seed=st.integers(0, 10_000))
@PROFILE
def test_property_random_writes_never_leave_an_ambiguous_view(k, seed):
    import random
    rnd = random.Random(seed)
    m = base()
    ids = [m.add_instrument("equity", f"I{j}", "1999-01-01") for j in range(3)]
    for _ in range(k * 3):
        a = rnd.choice(ids)
        f = rnd.randrange(2000, 2010)
        t = None if rnd.random() < 0.3 else f + rnd.randrange(1, 5)
        try:
            m.add_identifier(a, "ticker", rnd.choice("AB"), f"{f}-01-01", None if t is None else f"{t}-01-01", known_at=f"{f + rnd.randrange(0, 3)}-06-01", exchange="N")
        except InstrumentMasterError:
            pass
    for year in range(2000, 2016):
        for kn in (f"{year}-03-01", "2020-01-01"):
            for v in "AB":
                try:
                    m.resolve("ticker", v, f"{year}-03-01", known_at=kn)
                except IdentifierNotFound:
                    pass                                                  # AmbiguousIdentifier would fail the test
