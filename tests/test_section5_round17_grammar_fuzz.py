"""Round 17: the allowlist time grammar against an INDEPENDENT reference parser, and all entry points agreeing.

The reference below is written fresh here (no import from src.utils.timeparse). The accepted set, the parsed values and the refusals must be equal on a large generated corpus that includes every
shape the round-17 verifier named."""
from __future__ import annotations

import datetime as dt
import random
import re

import pandas as pd
import pytest

from src.utils import timeparse as tp

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _zone(z):
    if z is None:
        return None
    if z == "Z":
        return 0
    sign = 1 if z[0] == "+" else -1
    digits = z[1:].replace(":", "")
    if int(digits[:2]) > 23 or int(digits[2:]) > 59:
        raise ValueError
    return sign * (int(digits[:2]) * 60 + int(digits[2:]))


def reference(text: str):
    """Allowlist grammar, written independently: returns (naive wall clock Timestamp, zone minutes or None, has_clock) or None when the text is not accepted."""
    t = text.strip()
    z = r"(Z|[+-]\d{2}:?\d{2})"
    try:
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?" + z + "?)?", t)
        if m:
            y, mo, d, hh, mi, ss, fr, zz = m.groups()
            base = dt.datetime(int(y), int(mo), int(d), int(hh or 0), int(mi or 0), int(ss or 0))
            return pd.Timestamp(base) + pd.Timedelta(int((fr or "0").ljust(9, "0")), "ns"), _zone(zz), hh is not None
        m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", t)
        if m and 1700 <= int(m.group(1)) <= 2250:
            return pd.Timestamp(dt.datetime(*map(int, m.groups()))), None, False
        names = "|".join(sorted(MONTHS + ABBR + ["sept"], key=len, reverse=True))
        wd = r"(?:(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)[a-z]*,? )?"
        clock = r"(?: (\d{1,2}):(\d{2})(?::(\d{2}))?" + z + "?)?"
        for pat, order in ((wd + r"(\d{1,2})(?:st|nd|rd|th)? (" + names + r")\.?,? (\d{4})" + clock, "dmy"), (wd + r"(" + names + r")\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})" + clock, "mdy")):
            m = re.fullmatch(pat, t, re.I)
            if m:
                w, a, b, y, hh, mi, ss, zz = m.groups()
                day, mon = (a, b) if order == "dmy" else (b, a)
                mon = mon.lower()[:3]
                mo = ABBR.index(mon) + 1
                base = dt.datetime(int(y), mo, int(day), int(hh or 0), int(mi or 0), int(ss or 0))
                if w is not None and ["mon", "tue", "wed", "thu", "fri", "sat", "sun"][base.weekday()] != w.lower()[:3]:
                    return None                                                            # a weekday that contradicts the date (round 18)
                return pd.Timestamp(base), _zone(zz), hh is not None
        m = re.fullmatch(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})", t)
        if m:
            a, _s, b, y = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            if a > 12 >= b:
                return pd.Timestamp(dt.datetime(y, b, a)), None, False
            if b > 12 >= a or a == b:
                return pd.Timestamp(dt.datetime(y, a, b)), None, False
    except ValueError:
        return None
    return None


def as_utc(ref):
    wall, zone, _ = ref
    return wall - pd.Timedelta(minutes=zone or 0)


VERIFIER = ["03-04-2020  10:30", "03.04.2020  10:30Z", "3-4-2020, 10:30", "03-04-2020 at 10:30", "3/4/2020 10pm", "03 04 2020 10pm", "03-04-2020 1030", "12,27,2038", "2022,01,10", "06,17,2014",
            "15.05.14", "202003101030", "20200310103000", "10 Mar 2020 10pm", "2020-03-10 10h", "OCTOBER 12, 2023 10:30+01:00", "28th oct 2017 10:30+01:00", "Saturday 18 OCTOBER 2031 10:30+01:00", "Sunday 18 OCTOBER 2031 10:30+01:00",
            "2030-02-28 16:00", "2030-02-28T16:00:00Z", "10:30", "jan 5", "Mon", "5", "jan", "12:00:00", "2020-03-10", "20200310", "13-02-2020", "03-04-2020", "2030", "2030Q1", "now", "", "nat"]


def _corpus(n=26000, seed=17):
    rng = random.Random(seed)
    out = list(VERIFIER)
    seps = ["-", "/", ".", ",", " ", "--"]
    zones = ["", "Z", "+01:00", "-0530", "+05:30", "+2500", " UTC", "z", "+1", "+01:0"]
    tails = ["", " 10:30", " 10:30:15", "T10:30", " 10pm", " 1030", " at 10:30", ",", " 10h", ".5", " 24:00", " 25:61"]
    while len(out) < n:
        y, mo, d = rng.randint(1699, 2251), rng.randint(0, 13), rng.randint(0, 32)
        kind = rng.randrange(9)
        sep = rng.choice(seps)
        if kind == 0:
            s = f"{y:04d}-{mo:02d}-{d:02d}" + rng.choice(tails) + rng.choice(zones)
        elif kind == 1:
            s = f"{y:04d}{mo:02d}{d:02d}" + rng.choice(["", "", "1030", "103000", "T1030", "Z"])
        elif kind == 2:
            s = f"{d:02d}{sep}{mo:02d}{sep}{y:04d}" + rng.choice(tails) + rng.choice(zones)
        elif kind == 3:
            s = f"{d}{sep}{mo}{sep}{y % 100:02d}" + rng.choice(tails)
        elif kind == 4:
            s = f"{d} {rng.choice(MONTHS + ABBR)} {y}" + rng.choice(["", " 10:30", " 10:30+01:00", " 10pm", " 10:30:05Z"])
        elif kind == 5:
            s = f"{rng.choice(MONTHS + ABBR).title()} {d}{rng.choice(['', 'th', 'st', ','])} {y}" + rng.choice(["", " 10:30", " 10:30Z", ",", " 22:15:01-0500"])
        elif kind == 6:
            s = f"{y:04d}{sep}{mo:02d}{sep}{d:02d}" + rng.choice(tails)
        elif kind == 7:
            s = f"{rng.choice(['Mon', 'Sunday', 'fri,'])} {d} {rng.choice(MONTHS).upper()} {y}" + rng.choice(["", " 10:30+01:00"])
        else:
            s = f"{mo}{sep}{d}{sep}{y}" + rng.choice(tails)
        out.append(s)
    return out


CORPUS = _corpus()


def test_the_corpus_is_large_and_holds_every_verifier_example():
    assert len(CORPUS) >= 25000 and set(VERIFIER) <= set(CORPUS)


def test_the_accepted_set_and_the_parsed_values_equal_the_independent_reference():
    accepted = refused = 0
    for s in CORPUS:
        ref = reference(s)
        try:
            got = tp.canon_time_text(s)
        except ValueError:
            got = None
        if s.strip().lower() in ("", "nat"):                                                # missing-value texts pass through canon_time_text unchanged; the entry points refuse them
            continue
        if ref is None:
            if got is not None:                                                             # a calendar-impossible text shaped like a date is handed back unchanged: pandas must refuse it too
                assert got == s, f"the grammar accepted {s!r} but the reference refuses it: {got}"
                with pytest.raises(Exception):
                    pd.Timestamp(got)
            refused += 1
            continue
        assert got is not None, f"the grammar refused {s!r} but the reference accepts it as {ref}"
        parsed = pd.Timestamp(got)
        assert (parsed.tz_convert("UTC").tz_localize(None) if parsed.tzinfo is not None else parsed) == (as_utc(ref) if ref[1] is not None else ref[0]), s
        accepted += 1
    assert accepted > 2000 and refused > 15000, (accepted, refused)


ENTRY = {"parse_time": lambda s: tp.parse_time(s),
         "as_timestamp": lambda s: tp.as_timestamp(s),
         "as_datetime": lambda s: tp.as_datetime(s),
         "time_index": lambda s: tp.time_index([s])[0],
         "as_datetime_index": lambda s: tp.as_datetime_index([s])[0],
         "time_list": lambda s: tp.time_list([s])[0],
         "time_series": lambda s: tp.time_series(pd.Series([s]))[0]}


def _norm(x):
    x = pd.Timestamp(x)
    return x.tz_convert("UTC").tz_localize(None) if x.tzinfo is not None else x


def test_every_entry_point_reads_every_text_as_the_same_instant_or_refuses_it():
    sample = CORPUS[:5000] + [s for s in CORPUS if reference(s) is not None][:3000]
    for s in sample:
        if s.strip().lower() in ("", "nat"):                                                # a missing-value text is NaT at the pandas-semantics entry points and refused by parse_time: documented, tested elsewhere
            continue
        res = {}
        for name, fn in ENTRY.items():
            try:
                res[name] = _norm(fn(s))
            except ValueError:
                res[name] = None
        vals = set(res.values())
        assert len(vals) == 1, f"entry points disagree on {s!r}: {res}"
        ref = reference(s)
        if ref is not None and s.strip():
            assert res["parse_time"] == (as_utc(ref) if ref[1] is not None else ref[0]), s
        elif s.strip().lower() not in ("nat",):
            assert res["parse_time"] is None or ref is not None, s


def test_an_explicit_format_or_dayfirst_works_at_every_entry_point():
    assert tp.as_timestamp("03/04/2020", format="%d/%m/%Y") == pd.Timestamp("2020-04-03")
    assert tp.as_timestamp("03/04/2020", dayfirst=True) == pd.Timestamp("2020-04-03")
    assert tp.as_datetime_index(["03.04.2020"], format="%d.%m.%Y")[0] == pd.Timestamp("2020-04-03")
    assert tp.as_datetime("15.05.14", format="%d.%m.%y") == pd.Timestamp("2014-05-15")


@pytest.mark.parametrize("text", ["202003101030", "20200310103000", "2020-03-10 10h", "10 Mar 2020 10pm", "2020-03-10 10:30", "2020-03-10T10:30:00", "10 March 2020 10:30"])
def test_the_strict_gate_uses_the_same_grammar_a_clock_text_needs_an_explicit_zone(text):
    with pytest.raises(ValueError):
        tp.refuse_naive_clock_time(text, "t", ValueError)
