"""Wave 1e (P24.04.01-02): instrument-master M1-M4 attacked again. (1) security_key termination and uniqueness with explicit ids 'A', 'A~', 'A~~', 'A~1', ...; (2) 400 random masters against the real PitUniverse (listing, delisting,
re-listing refused, announcements ahead of effect, known_at slices); (3) the invisible-character deny-list against the FULL Unicode table (Default_Ignorable_Code_Point from the `regex` package, categories C and Z, blank-rendering
code points outside both); (4) the delisting-between-listings refusal compared with what PitUniverse itself would accept; (5) DelistingPolicy dict semantics. Synthetic instruments only."""
from __future__ import annotations

import copy
import pickle
import random
import re
import unicodedata

import pytest

from src.instruments.master import (INVISIBLE_ID_CHARS, DelistingPolicy, InstrumentMaster, InstrumentMasterError, delisting_policy, security_key, universe_events)
from src.research.universe_pit import PitUniverse

strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)
POOL = ["A", "a", "A~", "a~", "A~~", "a~~", "A~1", "a~1", "A~1~", "a~1~", "A~2", "a~2", "B", "b", "B~1", "ab", "AB", "aB", "A~3", "a~3", "\u00df", "SS", "ss", "\u01c6", "\u01c4"]


def feed(m, known_at=None):
    u = PitUniverse("t")
    for sec, kind, eff, known in universe_events(m, known_at):
        u.record(sec, kind, eff, known)
    return u


def members(u, d):
    return {s for s, v in u._state_at(d, "2200-01-01").items() if v == "add"}


def build(seed: int):
    rng = random.Random(seed)
    m = InstrumentMaster()
    ids = rng.sample(POOL, rng.randint(2, 10))
    for i in ids:
        m.add_instrument("equity", "iss" + i, "2000-01-01", i)
    m.declare_coverage("universe", "complete", "2000-01-01")
    refused = 0
    for i in ids:
        for y in sorted(rng.sample(range(2010, 2024), 2))[: rng.choice([1, 2])]:
            ann = rng.choice([0, 1])
            try:
                m.record_event(i, "listing", f"{y}-03-01", f"{y - ann}-01-01")
            except InstrumentMasterError:
                refused += 1
        if rng.random() < .5:
            y = rng.randint(2010, 2030)
            try:
                m.delist(i, f"{y}-06-01", f"{y - rng.choice([0, 1])}-05-01", terminal_policy="missing")
            except InstrumentMasterError:
                refused += 1
    return m, ids


# ------------------------------------------------------------------------------------------------------------- M1: keys
def test_key_generation_terminates_and_is_unique_after_upper_casing_for_400_masters():
    for seed in range(400):
        m, ids = build(seed)
        keys = [security_key(m, i).strip().upper() for i in ids]
        assert len(set(keys)) == len(ids), (seed, ids, keys)


@pytest.mark.parametrize("ids", [["A", "a", "A~", "A~~", "A~1"], ["a", "A", "A~1", "A~1~", "a~"], ["a", "A~1", "A~1~", "A~1~~"], ["ab", "AB", "aB", "AB~1", "AB~2", "ab~2~"]])
def test_explicit_tilde_ids_never_collide_with_generated_keys(ids):
    m = InstrumentMaster()
    for i in ids:
        m.add_instrument("equity", "iss" + i, "2020-01-01", i)
    keys = [security_key(m, i).strip().upper() for i in ids]
    assert len(set(keys)) == len(ids), keys


def test_a_generated_key_is_not_stable_when_a_later_id_takes_its_spelling():
    """Documented by the fixer ('stable as long as no new id takes its spelling'): adding the explicit id 'ABC~1' AFTER the universe was built changes the key of 'abc'. A persisted PitUniverse keyed by the old spelling no longer matches."""
    m = InstrumentMaster()
    for i in ("ABC", "abc"):
        m.add_instrument("equity", "i" + i, "2020-01-01", i)
    before = security_key(m, "abc")
    m.add_instrument("equity", "iX", "2020-01-01", "ABC~1")
    assert security_key(m, "abc") != before


# ------------------------------------------------------------------------------------------------------------- M2: PitUniverse differential
def test_universe_on_equals_the_pit_universe_for_400_random_masters_at_six_dates():
    bad = []
    for seed in range(400):
        m, ids = build(seed)
        u = feed(m)
        for d in ("2011-06-01", "2016-06-01", "2020-06-01", "2023-06-01", "2026-06-01", "2031-06-01"):
            r = m.universe_on(d, known_at="2100-01-01")
            if members(u, d) != {security_key(m, i).upper() for i in r.ids}:
                bad.append((seed, d))
    assert not bad, bad[:5]


def test_known_at_slices_agree_with_a_pit_universe_built_from_the_same_slice():
    bad = []
    for seed in range(150):
        m, ids = build(seed)
        for ka in ("2013-06-01", "2018-06-01", "2022-06-01"):
            u = feed(m, ka)
            for d in ("2012-06-01", "2017-06-01", "2021-06-01"):
                if d > ka:
                    continue                                                                          # by design: for a date AFTER known_at the master also uses ANNOUNCED future events, which universe_events withholds until they take effect
                r = m.universe_on(d, known_at=ka)
                if members(u, d) != {security_key(m, i).upper() for i in r.ids}:
                    bad.append((seed, ka, d))
    assert not bad, bad[:5]


def test_the_refused_sequences_are_exactly_the_ones_the_pit_universe_would_misread():
    """A delisting between two listings, and a listing at or after a terminal event, are refused. Without the refusal the master (terminal wins) and PitUniverse (latest event wins) would DISAGREE; we build the sequence directly in
    PitUniverse to show that it does, which justifies the refusal as a coherent rule rather than an arbitrary one."""
    u = PitUniverse("t")
    u.record("X", "add", "2020-01-01", "2020-01-01")
    u.record("X", "delist", "2022-01-01", "2022-01-01")
    u.record("X", "add", "2024-01-01", "2024-01-01")
    assert "X" in members(u, "2025-01-01")                                                       # PitUniverse re-admits it
    m = InstrumentMaster()
    m.add_instrument("equity", "i", "2019-01-01", "X")
    m.record_event("X", "listing", "2020-01-01")
    m.record_event("X", "listing", "2024-01-01")
    with pytest.raises(InstrumentMasterError):
        m.delist("X", "2022-01-01", terminal_policy="missing")
    m2 = InstrumentMaster()
    m2.add_instrument("equity", "i", "2019-01-01", "X")
    m2.record_event("X", "listing", "2020-01-01")
    m2.delist("X", "2022-01-01", terminal_policy="missing")
    with pytest.raises(InstrumentMasterError):
        m2.record_event("X", "listing", "2024-01-01")


def test_a_delisting_at_the_same_day_as_a_listing_and_an_earlier_listing_after_a_delisting_behave():
    m = InstrumentMaster()
    m.add_instrument("equity", "i", "2019-01-01", "X")
    m.declare_coverage("universe", "complete", "2000-01-01")
    m.record_event("X", "listing", "2020-01-01")
    with pytest.raises(InstrumentMasterError):
        m.delist("X", "2020-01-01", terminal_policy="missing")                                  # not after the listing
    m.delist("X", "2022-01-01", terminal_policy="missing")
    m.record_event("X", "listing", "2021-01-01")                                                   # a listing BEFORE the terminal event is fine
    assert not [d for d in ("2020-06-01", "2021-06-01", "2023-06-01") if members(feed(m), d) != {security_key(m, i).upper() for i in m.universe_on(d, known_at="2100-01-01").ids}]


# ------------------------------------------------------------------------------------------------------------- M3: invisible characters
def _default_ignorable():
    regex = pytest.importorskip("regex")
    pat = regex.compile(r"\p{Default_Ignorable_Code_Point}")
    return [cp for cp in range(0x110000) if not 0xD800 <= cp < 0xE000 and pat.fullmatch(chr(cp))]


def refused(ch: str) -> bool:
    m = InstrumentMaster()
    try:
        m.add_instrument("equity", "i", "2020-01-01", "AB" + ch)
    except InstrumentMasterError:
        return True
    return False


def test_every_default_ignorable_code_point_is_refused_in_an_explicit_id():
    cps = _default_ignorable()
    assert len(cps) > 350
    holes = [hex(cp) for cp in cps if not refused(chr(cp))]
    assert not holes, holes[:20]


def test_every_category_c_z_and_non_space_whitespace_code_point_is_refused():
    holes = []
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000:
            continue
        c = chr(cp)
        if (unicodedata.category(c)[0] in "CZ" or re.match(r"\s", c)) and not refused(c):
            holes.append(hex(cp))
    assert not holes, holes[:20]


# blank-rendering or invisible-looking code points OUTSIDE Default_Ignorable_Code_Point and outside C/Z. Not covered by the deny-list: measured, minimal repro 'AB' vs 'AB\U0001d159'.
OUTSIDE = {"\U0001d159": "MUSICAL SYMBOL NULL NOTEHEAD (So, renders blank)", "\U00013441": "EGYPTIAN HIEROGLYPH FULL BLANK (Lo)", "\U00013442": "EGYPTIAN HIEROGLYPH HALF BLANK (Lo)",
           "\U00016fe4": "KHITAN SMALL SCRIPT FILLER (Mn)", "\u2d7f": "TIFINAGH CONSONANT JOINER (Mn)", "\u303f": "IDEOGRAPHIC HALF FILL SPACE (So)"}


@pytest.mark.parametrize("ch", sorted(OUTSIDE))
def test_limitation_blank_rendering_code_points_outside_the_deny_list_are_accepted(ch):
    """A deny-list cannot be complete: these render as nothing (or a blank cell) in common fonts and are in neither Default_Ignorable nor category C/Z. 'AB' and 'AB<one of these>' are two instruments that look identical."""
    assert not refused(ch), OUTSIDE[ch]


@pytest.mark.parametrize("a,b", [("AB", "\u0410B"), ("AB", "A\u0412"), ("SPY", "SP\u0423"), ("ABC", "\u0391BC"), ("AB", "\uff21\uff22")], ids=["cyrillic_A", "cyrillic_Ve", "cyrillic_U", "greek_Alpha", "fullwidth"])
def test_limitation_homoglyph_ids_in_other_scripts_are_two_instruments(a, b):
    """The same class as the invisible characters ('looks identical, is another id') but with VISIBLE look-alikes: Cyrillic/Greek capitals and fullwidth forms are accepted (the fixer kept non-ASCII ids on purpose: committed tests
    accept fullwidth and ß). Not a regression of M3; the hole that remains after the fix."""
    m = InstrumentMaster()
    m.add_instrument("equity", "i1", "2020-01-01", a)
    m.add_instrument("equity", "i2", "2020-01-01", b)


def test_the_deny_list_has_the_documented_members_and_nothing_with_a_letter_category():
    assert all(unicodedata.category(c)[0] in "CMSZ" or c in "\u115f\u1160\u3164\uffa0" for c in INVISIBLE_ID_CHARS)
    assert "\u034f" in INVISIBLE_ID_CHARS and "\u2800" in INVISIBLE_ID_CHARS and "\ufe0f" in INVISIBLE_ID_CHARS and "\U000e0100" in INVISIBLE_ID_CHARS


# ------------------------------------------------------------------------------------------------------------- M4: DelistingPolicy
@pytest.mark.parametrize("make", [lambda: DelistingPolicy(delist_date=1), lambda: DelistingPolicy(), lambda: DelistingPolicy({"a": 1}) | {}, lambda: DelistingPolicy(a=1).copy(), lambda: copy.deepcopy(DelistingPolicy(a=1)),
                                  lambda: copy.copy(DelistingPolicy(a=1)), lambda: pickle.loads(pickle.dumps(DelistingPolicy(a=1)))], ids=["kw", "empty", "or", "copy", "deepcopy", "copy_copy", "pickle"])
def test_missing_key_is_a_key_error_for_every_construction_path(make):
    p = make()
    with pytest.raises(KeyError):
        p["missing_return"]
    with pytest.raises(KeyError):
        p["policy_source"]
    assert p.get("missing_return", "d") == "d" and "missing_return" not in p


def test_read_through_to_info_survives_copy_and_is_not_a_key():
    m = InstrumentMaster()
    m.add_instrument("equity", "i", "2019-01-01", "X")
    m.record_event("X", "listing", "2020-01-01")
    m.delist("X", "2022-01-01", terminal_policy="missing")
    p = delisting_policy(m, "X")
    assert p["missing_return"] is True and "missing_return" not in p and list(p) == ["delist_date", "policy", "delist_return"]
    q = p.copy()
    assert q["missing_return"] is True and q.info == p.info and q.info is not p.info
    with pytest.raises(KeyError):
        (p | {})["missing_return"]                                                                  # dict union drops .info: the key is simply missing, not AttributeError
