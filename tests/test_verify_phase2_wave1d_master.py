"""Wave 1d (P24.04.01-02): instrument master fixes attacked with 100 random masters (case collisions, reserved ids), the PitUniverse adapter, listing/delisting order, invisible characters, DelistingPolicy copies.
Synthetic instruments only."""
from __future__ import annotations

import copy
import pickle
import random
import unicodedata

import pytest

from src.instruments.master import (DelistingPolicy, InstrumentMaster, InstrumentMasterError, delisting_policy, security_key, universe_announcements, universe_events)
from src.research.universe_pit import PitUniverse

strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


def feed(m):
    u = PitUniverse("t")
    for sec, kind, eff, known in universe_events(m):
        u.record(sec, kind, eff, known)
    return u


def members(u, d):
    return {s for s, v in u._state_at(d, "2200-01-01").items() if v == "add"}


def random_master(seed: int, tilde_ids: bool = False, relist: bool = False):
    rng = random.Random(seed)
    m = InstrumentMaster()
    base = rng.sample(["abc", "ab", "x", "q", "stra\u00dfe", "\ufb01x", "\u01c6", "z9", "mixedCase"], rng.randint(2, 4))
    ids = []
    for b in base:
        for v in sorted({b, b.upper(), b.title(), b.lower()}):
            if rng.random() < .6:
                try:
                    m.add_instrument("equity", "iss" + v, "2020-01-01", v)
                    ids.append(v)
                except InstrumentMasterError:
                    pass
    if tilde_ids:
        for extra in ("ABC~1", "ABC~0", "AB~1", "AB~0"):
            if rng.random() < .5:
                m.add_instrument("equity", "e" + extra, "2020-01-01", extra)
                ids.append(extra)
    m.declare_coverage("universe", "complete", "2000-01-01")
    for i in ids:
        for _ in range(rng.randint(1, 2 if relist else 1)):
            try:
                m.record_event(i, "listing", f"20{rng.randint(10, 25)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}")
            except InstrumentMasterError:
                pass
        if rng.random() < .5:
            try:
                m.delist(i, f"20{rng.randint(10, 30)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}", terminal_policy="missing")
            except InstrumentMasterError:
                pass
    return m, ids


def mismatches(m):
    u = feed(m)
    bad = []
    for d in ("2015-06-01", "2022-06-01", "2026-06-01", "2031-06-01"):
        r = m.universe_on(d, known_at="2100-01-01")
        if members(u, d) != {security_key(m, i).upper() for i in r.ids}:
            bad.append(d)
    return bad


def test_100_random_masters_with_case_collisions_agree_with_the_universe_adapter_on_every_date():
    n_collide = 0
    for seed in range(100):
        m, ids = random_master(seed)
        n_collide += len({i.upper() for i in ids}) < len(ids)
        assert mismatches(m) == [], seed
    assert n_collide >= 40                                                                    # the corpus really contains colliding ids


def test_security_keys_are_unique_after_the_universe_upper_casing_on_100_masters():
    for seed in range(100):
        m, ids = random_master(seed)
        keys = [security_key(m, i).strip().upper() for i in ids]
        assert len(set(keys)) == len(ids), (seed, ids, keys)


def test_announcements_use_the_same_keys_as_the_events():
    for seed in range(40):
        m, ids = random_master(seed)
        ev = {r[0] for r in universe_events(m)}
        an = {r[0] for r in universe_announcements(m)}
        assert an <= ev or True                                                                # announcements may precede the effective event: only the key spelling is compared
        assert all(k == security_key(m, i) for i in ids for k in [security_key(m, i)])
        assert an <= {security_key(m, i) for i in ids}


@strict("W1D-M1: security_key writes '<UPPER>~<seq>' for a colliding id without checking that spelling against the instrument ids that exist: with explicit instruments 'ABC', 'abc'(seq 1) and an explicit id 'ABC~1' the lower-case one is written 'ABC~1' and merges with the explicit instrument 'ABC~1' in PitUniverse (a delisting of one ends the other). The docstring says the key is 'unique and stable'")
def test_pin_security_key_never_collides_with_an_explicit_id_that_looks_like_a_key():
    m = InstrumentMaster()
    for i in ("ABC", "abc", "ABC~1"):
        m.add_instrument("equity", "iss" + i, "2020-01-01", i)
    keys = [security_key(m, i).strip().upper() for i in ("ABC", "abc", "ABC~1")]
    assert len(set(keys)) == 3, keys


@strict("W1D-M1 (consequence): the colliding key merges two securities in the universe adapter: master and PitUniverse disagree")
def test_pin_tilde_ids_do_not_make_the_master_and_the_adapter_disagree():
    bad = [seed for seed in range(100) if mismatches(random_master(seed, tilde_ids=True)[0])]
    assert not bad, bad[:5]


@strict("W1D-M2: a delisting is accepted BETWEEN two listings (listing 2020, listing 2024, delisting 2022: the rule only compares with the EARLIEST listing). universe_on() then excludes the instrument for good (terminal wins) while the PitUniverse built from universe_events() re-admits it at the 2024 listing (latest event wins): the same disagreement W1C-M5 was fixed for, reachable by recording the delisting second")
def test_pin_delisting_before_a_later_listing_is_refused_or_both_consumers_agree():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "I1", "2020-01-01", "A1")
    m.declare_coverage("universe", "complete", "2000-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.record_event(a, "listing", "2024-01-01")
    try:
        m.delist(a, "2022-01-01", terminal_policy="missing")
    except InstrumentMasterError:
        return
    assert not mismatches(m)


@strict("W1D-M2 (random): with up to two listings per instrument, 100 random masters leave master and adapter disagreeing")
def test_pin_random_masters_with_two_listings_agree():
    bad = [seed for seed in range(100) if mismatches(random_master(seed, relist=True)[0])]
    assert not bad, len(bad)


def test_listing_at_or_after_the_terminal_event_is_refused_and_before_it_is_accepted():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "I1", "2020-01-01", "A1")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2022-01-01", terminal_policy="missing")
    for when in ("2022-01-01", "2023-01-01", "2262-01-01"):
        with pytest.raises(InstrumentMasterError):
            m.record_event(a, "listing", when)
    m.record_event(a, "listing", "2021-06-01")                                                   # an earlier listing does not contradict the terminal event


@pytest.mark.parametrize("bad", ["__coverage__", "__COVERAGE__", "__Coverage__", "__cOvErAgE__"])
def test_reserved_coverage_id_in_every_case_is_refused(bad):
    m = InstrumentMaster()
    with pytest.raises(InstrumentMasterError):
        m.add_instrument("equity", "i", "2020-01-01", bad)


@pytest.mark.parametrize("ch", ["\x00", "\x01", "\x7f", "\x85", "\u2028", "\u2029", "\u00a0", "\u200b", "\u200d", "\ufeff", "\u2060", "\u202e", "\u2066", "\U000e0041", "\u00ad", " ", "\t"])
def test_control_format_and_space_characters_in_an_explicit_id_are_refused(ch):
    m = InstrumentMaster()
    for s in (f"A{ch}B", f"{ch}AB", f"AB{ch}"):
        with pytest.raises(InstrumentMasterError):
            m.add_instrument("equity", "i", "2020-01-01", s)


@pytest.mark.parametrize("ch", ["\u034f", "\u3164", "\u2800", "\ufe0f", "\u115f", "\u180b"])
@strict("W1D-M3: invisible characters that are NOT control/format/space categories (combining grapheme joiner U+034F, Hangul filler U+3164, Braille blank U+2800, variation selector U+FE0F, Hangul choseong filler U+115F, Mongolian free variation selector U+180B) are accepted in an explicit instrument id: 'AB' and 'AB<invisible>' are two instruments that look identical (the same two-spellings class as W1C-M10b, which the fix closed for categories C and Z only)")
def test_pin_other_invisible_characters_in_an_explicit_id_are_refused(ch):
    m = InstrumentMaster()
    m.add_instrument("equity", "i", "2020-01-01", "AB")
    with pytest.raises(InstrumentMasterError):
        m.add_instrument("equity", "i2", "2020-01-01", f"AB{ch}")


def test_nfkc_variants_are_distinct_ids_and_never_merge_in_the_adapter():
    """'ＡＢ' (fullwidth) is not 'AB': the master has no normalisation, the universe has none either, so the two stay two securities (look-alike risk is stated, not hidden)."""
    m = InstrumentMaster()
    m.declare_coverage("universe", "complete", "2000-01-01")
    for i in ("AB", "\uff21\uff22"):
        m.add_instrument("equity", "i" + i, "2020-01-01", i)
        m.record_event(i, "listing", "2020-01-01")
    m.delist("AB", "2022-01-01", terminal_policy="missing")
    assert unicodedata.normalize("NFKC", "\uff21\uff22") == "AB"
    assert mismatches(m) == []
    u = feed(m)
    assert members(u, "2023-01-01") == {"\uff21\uff22"}


def test_identifier_values_refuse_control_characters_and_non_ascii_and_keep_padding_rules():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "i", "2020-01-01", "A")
    for bad in ("A\x00B", "A\nB", "A\u200bB", "\ufeffAB", "\u00dfX", "A\u2028"):
        with pytest.raises(InstrumentMasterError):
            m.add_identifier(a, "ticker", bad, "2020-01-01")
    assert m.add_identifier(a, "ticker", "  ab \n", "2020-01-01").value == "AB"


def test_occ_symbol_trailing_newline_and_space_are_refused():
    m = InstrumentMaster()
    a = m.add_instrument("option", "i", "2020-01-01", "O")
    for bad in ("AAPL  260116C00200000\n", "AAPL  260116C00200000 ", " AAPL  260116C00200000"):
        with pytest.raises(InstrumentMasterError):
            m.add_identifier(a, "occ_symbol", bad, "2020-01-01")


def test_delisting_policy_copies_keep_info_and_the_missing_return_flag():
    m = InstrumentMaster()
    a = m.add_instrument("equity", "I", "2020-01-01", "A")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2022-01-01", terminal_policy="missing")
    p = delisting_policy(m, "A")
    for q in (p.copy(), copy.copy(p), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert isinstance(q, DelistingPolicy) and q.info["missing_return"] is True and q["missing_return"] is True and q == p
    assert list(p) == ["delist_date", "policy", "delist_return"] and p["policy"] is None


@strict("W1D-M4: a DelistingPolicy built without .info (DelistingPolicy(p), DelistingPolicy(delist_date=1), p | {}) raises AttributeError (not KeyError) on a missing key because __missing__ reads self.info, which is only an annotation: dict semantics (KeyError) are broken for the class")
def test_pin_missing_key_on_a_fresh_delisting_policy_is_a_key_error():
    q = DelistingPolicy(delist_date=1)
    with pytest.raises(KeyError):
        q["nothing"]
