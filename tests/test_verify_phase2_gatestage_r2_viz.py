"""INDEPENDENT verification (round 2) of the fixer's edit in src/webapp/viz/spec.py: the anchors '$' -> '\\Z'. The new patterns differ from the old ones ONLY for strings that end in a newline (re '$' also matches before one)."""
from __future__ import annotations

import random
import re

from src.webapp.viz import spec as S

OLD = {"_ID": re.compile(r"^[a-z][a-z0-9_]{0,40}$"), "_HASH": re.compile(r"^[0-9a-f]{64}$"), "_DATE": re.compile(r"^\d{4}-\d{2}-\d{2}$")}


def test_patterns_differ_from_the_old_ones_only_for_strings_ending_in_a_newline():
    rnd = random.Random(7)
    pools = {"_ID": "abz09_AB-\n ", "_HASH": "0189abfgAF\n", "_DATE": "0123456789-\n x"}
    lengths = {"_ID": (1, 12), "_HASH": (62, 66), "_DATE": (8, 12)}
    differing = 0
    for name, old in OLD.items():
        new = getattr(S, name)
        for _ in range(20000):
            n = rnd.randint(*lengths[name])
            s = "".join(rnd.choice(pools[name]) for _ in range(n))
            a, b = bool(old.match(s)), bool(new.match(s))
            if a != b:
                differing += 1
                assert a and not b and s.endswith("\n"), (name, repr(s))
            if b:
                assert a
    assert differing > 0


def test_valid_values_are_unchanged_and_trailing_newline_is_now_refused():
    assert S._ID.match("series_1") and S._ID.match("a") and not S._ID.match("series_1\n") and not S._ID.match("A") and not S._ID.match("a" * 42)
    assert S._HASH.match("a" * 64) and not S._HASH.match("a" * 64 + "\n") and not S._HASH.match("a" * 63)
    assert S._DATE.match("2026-12-24") and not S._DATE.match("2026-12-24\n") and not S._DATE.match("2026-1-24")


def test_unicode_digits_still_pass_the_date_shape_check_pre_existing_observation():
    assert S._DATE.match("\u0662\u0660\u0662\u0666-\u0661\u0662-\u0662\u0664")                        # \d is Unicode: shape only, as before the edit


def test_no_other_dollar_anchor_remains_in_the_spec_module_validators():
    src = open(S.__file__).read()
    assert not re.findall(r're\.compile\(r"[^"]*\$"\)', src)
