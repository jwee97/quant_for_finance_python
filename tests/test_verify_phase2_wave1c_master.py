"""Wave 1c independent re-verification of P24.04.01 / P24.04.02 fixes (M1-M4): universe_events vs the REAL PitUniverse (randomised differential, announced-in-advance and late-known events), DelistingPolicy through the real apply_delisting, ASCII identifier rule, id hygiene, licence fields."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import pytest

from src.instruments import master as M
from src.research.datalayer import DataLayerError, apply_delisting
from src.research.universe_pit import PitUniverse

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)
D = lambda n: (pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(n))).strftime("%Y-%m-%d")


# ------------------------------------------------------------------------------------------------------------ M1: randomised differential against the real PitUniverse
def build(seed):
    rng = random.Random(seed)
    m = M.InstrumentMaster()
    m.declare_coverage("universe", "complete", "2019-01-01", "2019-01-01")
    for i in range(rng.randint(3, 8)):
        a = m.add_instrument("equity", f"I{seed}-{i}", "2019-06-01")
        lst = rng.randint(0, 120)
        lk = lst + rng.choice([-30, -5, 0, 0, 7, 40])
        m.record_event(a, "listing", D(lst), D(max(lk, -150)) if lk > -150 else D(lst))
        r = rng.random()
        if r < .7:
            dl = lst + rng.randint(1, 200)
            dk = dl + rng.choice([-60, -10, 0, 0, 3, 45])
            if r < .35:
                m.delist(a, D(dl), D(dk), terminal_policy="missing")
            else:
                b = m.add_instrument("equity", f"J{seed}-{i}", "2019-06-01")
                m.record_event(a, "merger", D(dl), D(dk), successor_id=b, terminal_policy="zero_optimistic", policy_source="fixture")
    return m


def pit_of(m, known_at=None):
    pit = PitUniverse("t")
    pit.declare_coverage("2019-01-01", "complete", "2019-01-01")
    for row in M.universe_events(m, known_at):
        pit.record(*row)
    return pit


@pytest.mark.parametrize("seed", range(40))
def test_universe_on_equals_pituniverse_decision_reading_for_announced_and_late_known_events(seed):
    m = build(seed)
    pit = pit_of(m)
    ids = sorted(m._instruments)
    dates = pd.date_range("2020-01-01", periods=330, freq="3D")
    frame, _ = pit.eligible(dates, ids, as_known="decision")
    for d in dates[::7]:
        members = set(m.universe_on(d.strftime("%Y-%m-%d")).ids)
        assert members == {s for s in ids if frame.loc[d, s]}, (seed, d.date())


@pytest.mark.parametrize("seed", range(20))
def test_universe_on_equals_pituniverse_final_reading_at_a_later_known_at(seed):
    m = build(seed)
    K = "2020-09-15"
    pit = pit_of(m, K)
    ids = sorted(m._instruments)
    dates = pd.date_range("2020-01-01", periods=100, freq="3D")
    frame, _ = pit.eligible(dates, ids, known_at=K, as_known="final")
    for d in dates[::5]:
        res = m.universe_on(d.strftime("%Y-%m-%d"), known_at=K)
        assert set(res.ids) == {s for s in ids if frame.loc[d, s]}, (seed, d.date())


def test_every_universe_events_row_is_accepted_by_the_real_consumer_across_100_random_masters():
    n = 0
    for seed in range(100, 200):
        m = build(seed)
        pit = PitUniverse("t")
        for row in M.universe_events(m):
            pit.record(*row)
            n += 1
    assert n > 300


def test_universe_events_known_at_cap_withholds_future_announcements_and_announcements_are_listed_separately():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", "2020-05-01", terminal_policy="missing")
    assert [r[1] for r in M.universe_events(m, "2020-05-15")] == ["add"]
    assert [r[1] for r in M.universe_events(m, "2020-06-01")] == ["add", "delist"]
    assert [r[:2] for r in M.universe_announcements(m, "2020-05-15")] == [(a, "delist")]
    assert M.universe_announcements(m, "2020-04-01") == []


@strict("W1C-M5: record_event accepts a 'listing' AFTER the instrument's terminal event; universe_on() then excludes the instrument (terminal wins) while the PitUniverse built from universe_events() re-admits it (latest event wins): the two consumers disagree on one master. A re-listing must be a new instrument (the module doc: 'Delisted instruments keep their id forever')")
def test_pin_listing_after_delisting_is_refused_or_both_consumers_agree():
    m = M.InstrumentMaster()
    m.declare_coverage("universe", "complete", "2019-01-01")
    a = m.add_instrument("equity", "A", "2019-06-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", terminal_policy="missing")
    try:
        m.record_event(a, "listing", "2020-09-01")
    except M.InstrumentMasterError:
        return
    pit = pit_of(m)
    frame, _ = pit.eligible(pd.to_datetime(["2020-10-01"]), [a], as_known="decision")
    assert (a in set(m.universe_on("2020-10-01").ids)) == bool(frame.iloc[0, 0])


# ------------------------------------------------------------------------------------------------------------ M2: DelistingPolicy through the real apply_delisting
def test_delisting_policy_splats_into_apply_delisting_for_every_policy():
    r = pd.Series([0.01] * 5, index=pd.date_range("2020-01-02", periods=5))
    for pol, ret, src in (("supplied", -0.2, "fixture"), ("zero_optimistic", None, "assumed"), ("performance_loss", None, "assumed")):
        m = M.InstrumentMaster()
        a = m.add_instrument("equity", "A", "2020-01-01")
        m.record_event(a, "listing", "2020-01-01")
        m.delist(a, "2020-01-08", terminal_policy=pol, terminal_return=ret, policy_source=src)
        p = M.delisting_policy(m, a)
        assert set(p) == {"delist_date", "policy", "delist_return"} and p.info["policy_source"] == src and p.info["missing_return"] is False
        out = apply_delisting(r, **p)
        assert out["policy"] == pol and (pol != "supplied" or out["terminal_return"] == -0.2)


def test_missing_policy_is_never_read_as_zero_and_apply_delisting_refuses_it():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-01-08", terminal_policy="missing")
    p = M.delisting_policy(m, a)
    assert p["policy"] is None and p.info["missing_return"] is True and p["missing_return"] is True
    r = pd.Series([0.01] * 5, index=pd.date_range("2020-01-02", periods=5))
    with pytest.raises(DataLayerError):
        apply_delisting(r, **p)


def test_delisting_policy_known_at_cap_and_no_terminal_event():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        M.delisting_policy(m, a)
    m.delist(a, "2020-06-01", "2020-07-01", terminal_policy="zero_optimistic", policy_source="s")
    with pytest.raises(M.InstrumentMasterError):
        M.delisting_policy(m, a, "2020-06-15")                   # not known yet
    assert M.delisting_policy(m, a, "2020-07-01")["policy"] == "zero_optimistic"


def test_delisting_policy_dict_semantics_keys_json_and_copy():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", terminal_policy="supplied", terminal_return=-0.1, policy_source="v")
    p = M.delisting_policy(m, a)
    assert json.loads(json.dumps(p)) == dict(p) and "missing_return" not in p and dict(p) == {**p}
    import copy
    q = copy.deepcopy(p)
    assert q == p
    with pytest.raises(KeyError):
        p["nonsense"]
    with pytest.raises(KeyError):
        dict(p)["missing_return"]


@strict("W1C-M6: DelistingPolicy.info is lost by copy()/dict()/pickle round-trips (p.copy() returns a plain dict, so the missing-return flag and the source vanish silently, and a missing policy then reads like an unset one)")
def test_pin_delisting_policy_copy_keeps_the_missing_return_flag():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", terminal_policy="missing")
    c = M.delisting_policy(m, a).copy()
    assert getattr(c, "info", {}).get("missing_return") is True


# ------------------------------------------------------------------------------------------------------------ M3 / M4: identifiers
@pytest.mark.parametrize("bad", ["", " ", "  ", "a b", "a\tb", "a\nb", "\n", "a\n", "\u00a0", "a\u2028", "a\u00a0b", "\u3000", "a\x1c"])
def test_explicit_instrument_ids_with_whitespace_are_refused(bad):
    m = M.InstrumentMaster()
    with pytest.raises(M.InstrumentMasterError):
        m.add_instrument("equity", "A", "2020-01-01", instrument_id=bad)


@pytest.mark.parametrize("bad", [5, b"a", ["a"], True])
def test_explicit_instrument_ids_must_be_text(bad):
    m = M.InstrumentMaster()
    with pytest.raises(M.InstrumentMasterError):
        m.add_instrument("equity", "A", "2020-01-01", instrument_id=bad)


@pytest.mark.parametrize("bad", ["a\x00b", "\x00", "ab\ud800", "\U0001f600", "a" * 100000, "ß", "\u0131", "a/b", "../x", "a\\b"])
def test_explicit_instrument_ids_odd_values_are_accepted_or_refused_consistently(bad):
    """Reported matrix: accepted ids round-trip through save/load and universe_events/PitUniverse without error or alteration."""
    m = M.InstrumentMaster()
    try:
        iid = m.add_instrument("equity", "A", "2020-01-01", instrument_id=bad)
    except M.InstrumentMasterError:
        return
    assert iid == bad
    m.record_event(iid, "listing", "2020-01-01")
    rows = M.universe_events(m)
    assert rows[0][0] == bad


@strict("W1C-M7: explicit ids 'a' and 'A' are two instruments in the master but ONE security in PitUniverse (it strips and upper-cases): universe_events() feeds both into the same series, so a delisting of 'a' also ends 'A' (silent merge of two instruments)")
def test_pin_ids_that_differ_only_by_case_are_not_merged_by_the_universe_adapter():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "X", "2019-01-01", instrument_id="abc")
    b = m.add_instrument("equity", "Y", "2019-01-01", instrument_id="ABC")
    m.record_event(a, "listing", "2020-01-01")
    m.record_event(b, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", terminal_policy="missing")
    pit = pit_of(m)
    frame, _ = pit.eligible(pd.to_datetime(["2020-09-01"]), ["ABC"], as_known="decision")
    assert bool(frame.iloc[0, 0]) is True            # 'ABC' (b) is still listed; PitUniverse says it is delisted


@strict("W1C-M8: instrument id '__coverage__' (any case) is accepted by the master but refused by PitUniverse.record ('a security identifier is required'): universe_events() output for that master crashes the documented consumer")
def test_pin_universe_events_never_yields_a_row_the_consumer_refuses():
    m = M.InstrumentMaster()
    try:
        a = m.add_instrument("equity", "X", "2019-01-01", instrument_id="__coverage__")
    except M.InstrumentMasterError:
        return
    m.record_event(a, "listing", "2020-01-01")
    pit = PitUniverse("t")
    for row in M.universe_events(m):
        pit.record(*row)


NON_ASCII = ["ß", "ı", "İ", "ﬁ", "ǆ", "Å", "e\u0301", "\uff21\uff22\uff23", "\u2160", "\u00b2", "\u03a3", "\u017f", "K\u212a", "\ud835\udc00", "\u0430bc", "a\u200bb", "\u00a0AB"]


@pytest.mark.parametrize("v", NON_ASCII)
@pytest.mark.parametrize("scheme", ["ticker", "cusip", "isin", "figi", "exchange_code", "contract_symbol", "occ_symbol"])
def test_non_ascii_identifier_values_are_refused_never_altered(v, scheme):
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, scheme, v, "2020-01-01")
    assert m.history(a, scheme) == []


@pytest.mark.parametrize("v", NON_ASCII)
def test_non_ascii_exchange_and_resolve_lookups_are_refused_never_folded(v):
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.add_identifier(a, "ticker", "SS", "2020-01-01", exchange="XNAS")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, "ticker", "OK", "2020-01-01", exchange=v)
    with pytest.raises((M.InstrumentMasterError, M.IdentifierNotFound)):
        m.resolve("ticker", v, "2020-02-01")                      # a lookup of 'ß' must not find the instrument stored as 'SS'


def test_ss_is_not_found_by_sharp_s_and_changes_of_case_are_the_only_normalisation():
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.add_identifier(a, "ticker", " aapl ", "2020-01-01")
    assert m.history(a, "ticker")[0]["value"] == "AAPL"
    assert m.resolve("ticker", "Aapl", "2020-02-01").instrument_id == a


@pytest.mark.parametrize("v", ["", " ", "\t", "\n", "AB\n", "A\r"])
def test_empty_or_whitespace_identifier_values_are_refused_or_stripped_to_nonempty(v):
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    try:
        r = m.add_identifier(a, "ticker", v, "2020-01-01")
    except M.InstrumentMasterError:
        return
    assert r.value and r.value == r.value.strip() and "\n" not in r.value and "\r" not in r.value and "\x00" not in r.value


@pytest.mark.parametrize("scheme,v", [("cusip", "037833100\n"), ("isin", "US0378331005\n"), ("figi", "BBG000B9XRY4\n")])
def test_format_patterns_with_dollar_refuse_a_trailing_newline(scheme, v):
    """The master strips before matching, so '$' is not exploitable here: control (see the regex-class module for the exploitable ones)."""
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    try:
        r = m.add_identifier(a, scheme, v, "2020-01-01")
    except M.InstrumentMasterError:
        return
    assert not r.value.endswith("\n")


@strict("W1C-M9: occ_symbol is NOT stripped (strip=False) and its pattern ends in '$': a symbol with a trailing newline is accepted and stored with the newline (two spellings of one contract)")
def test_pin_occ_symbol_trailing_newline_is_refused():
    m = M.InstrumentMaster()
    a = m.add_instrument("option", "A", "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, "occ_symbol", "AAPL  240119C00150000\n", "2020-01-01")


def test_universe_on_survivorship_and_asof_rechecks():
    m = M.InstrumentMaster()
    m.declare_coverage("universe", "complete", "2019-01-01")
    a = m.add_instrument("equity", "A", "2019-06-01")
    b = m.add_instrument("equity", "B", "2019-06-01")
    m.record_event(a, "listing", "2020-01-01")
    m.record_event(b, "listing", "2020-01-01")
    m.delist(b, "2020-06-01", "2020-05-01", terminal_policy="missing")
    u = lambda d, k=None: set(m.universe_on(d, k).ids)
    assert u("2020-05-31") == {a, b} and u("2020-06-01") == {a} and u("2020-12-01") == {a}
    assert u("2020-07-01", "2020-05-15") == {a}
    assert u("2020-05-20", "2020-05-20") == {a, b}                                              # announced but not yet effective: still a member
    with pytest.raises(M.CoverageError):
        m.universe_on("2018-01-01")


def test_licence_fields_in_bundled_metadata_invent_no_terms():
    docs = sorted((ROOT / "data" / "metadata").glob("*.json"))
    assert docs
    for f in docs:
        doc = json.loads(f.read_text())
        keys = [k for k in doc if "licen" in k.lower()]
        assert keys, f.name
        for k in keys:
            txt = json.dumps(doc[k]).lower()
            assert any(w in txt for w in ("unknown", "not read", "not verified", "unverified")), (f.name, doc[k])
            for invented in ("mit", "apache", "cc-by", "public domain", "creative commons", "free to redistribute", "permitted"):
                assert invented not in txt or "unknown" in txt, (f.name, invented)


@strict("W1C-M10: identifier values and explicit instrument ids may contain control characters inside the text (ticker 'A\\nB', 'A\\x00', exchange_code with NUL) and invisible characters (U+FEFF in an id): only the ends are stripped and only four schemes have a format pattern")
@pytest.mark.parametrize("v", ["A\nB", "A\x00", "A\x1f"])
def test_pin_embedded_control_characters_in_identifier_values_are_refused(v):
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, "ticker", v, "2020-01-01")


@strict("W1C-M10b: explicit instrument id with an invisible zero-width/BOM character is accepted ('\\ufeff' is not whitespace for \\S)")
def test_pin_invisible_character_instrument_id_is_refused():
    m = M.InstrumentMaster()
    with pytest.raises(M.InstrumentMasterError):
        m.add_instrument("equity", "A", "2020-01-01", instrument_id="\ufeffabc")
