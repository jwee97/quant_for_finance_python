"""Section 5 round-4: an independent leaf-by-leaf fuzz of every datacontracts and data-layer route with a garbage set of the verifier's own (bool, numeric strings, '1e400', Infinity, NaN, 400-digit numbers, -0.0, 1e-320,
2**63, 2**64, tz offsets, wall-clock words, NaT, lone surrogates, 5,000-character strings, complex). Two properties: (1) no mutation is an HTTP 500; (2) a numeric leaf never accepts bool / string / NaN / inf / list / dict
(None is legitimate only inside data columns, where it means 'missing'). The adjust-route split/dividend value is a known defect pinned in test_verify_section5_round4_contracts.py and excluded here."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest

from tests.test_verify_section5_round3_api import CLEAN, SEEDS, _call, _get, _leaves, _set

GARBAGE = [True, False, None, "x", "1", "1.5", "0", "nan", "inf", "-inf", "1e400", "Infinity", float("nan"), float("inf"), -float("inf"), 10 ** 400, int("9" * 400), "9" * 400, -1, -1e-300, 0, 0.0, -0.0, 1e308,
           1e-320, 2 ** 63, 2 ** 64, -2 ** 63 - 1, 1e6 + 1, 1e300, [1], {"a": 1}, [[1]], "20300228", "2030-02-30", "2030-02-28T25:00", "2030-02-28 12:00+05:00", "now", "NaT", "0000-00-00", "\ud800", "x" * 5000, 3 + 4j]
NOT_A_NUMBER = (bool, str, complex, list, dict)
KNOWN_ACCEPTED: dict = {}                 # empty since round 5: the adjust action value (split ratio / dividend) is refused for every garbage value, so nothing is exempt from the fuzz any more


def _is_numeric_garbage(g):
    return isinstance(g, NOT_A_NUMBER) or g is None or (isinstance(g, float) and not np.isfinite(g))


@pytest.mark.parametrize("key", list(SEEDS), ids=lambda k: "/".join(k))
def test_independent_fuzz_no_500_and_numeric_leaves_refuse_non_numbers(key):
    body = SEEDS[key]
    n, bad, accepted, slow = 0, [], [], []
    for kind, path in _leaves(body):
        if kind != "LEAF" or not path:
            continue
        seed_value = _get(body, path)
        numeric_leaf = isinstance(seed_value, (int, float)) and not isinstance(seed_value, bool)
        for g in GARBAGE:
            n += 1
            t0 = time.time()
            try:
                _call(key, _set(body, path, g))
                if numeric_leaf and _is_numeric_garbage(g) and not (g is None and ("columns" in path or path[0] in ("records", "claimed", "max_age_hours") or "claimed" in path)) and path not in KNOWN_ACCEPTED.get(key, ()):
                    accepted.append((path, repr(g)[:30]))
            except CLEAN:
                pass
            except BaseException as error:                    # noqa: BLE001
                bad.append((path, repr(g)[:30], type(error).__name__, str(error)[:80]))
            if time.time() - t0 > 3.0:
                slow.append((path, repr(g)[:30]))
    assert n > 0
    assert not bad, f"{len(bad)} of {n} mutations would be HTTP 500: {bad[:5]}"
    assert not accepted, f"numeric leaves that accept a non-number: {accepted[:8]}"
    assert not slow, f"slow (>3 s): {slow[:5]}"


@pytest.mark.parametrize("key", [k for k in SEEDS if k[0] == "dc"], ids=lambda k: "/".join(k))
def test_unknown_fields_at_every_level_are_refused_not_ignored(key):
    body = SEEDS[key]
    for kind, path in _leaves(body):
        if kind != "DICT" or path[-1:] in (("statistic",), ("constraints",), ("weights",)):          # free-form maps keyed by the caller (statistic names, constraint names, asset names)
            continue
        mutated = copy.deepcopy(body)
        _get(mutated, path)["__unknown__"] = 1
        with pytest.raises(CLEAN):
            _call(key, mutated)
