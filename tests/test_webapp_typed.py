"""The shared strict request readers (src/webapp/typed.py): their rules, a differential check against the local copies they replaced, and a ratchet that no API module re-grows an identical copy."""

from __future__ import annotations

import math

import pytest

from scripts import audit_api_consistency as audit
from src.webapp import typed
from src.webapp.api import ApiError

GARBAGE = [None, True, False, 0, 1, -1, 2.5, float("nan"), float("inf"), -float("inf"), "", "x", "true", "1", [], [1], {}, {"a": 1}, (1,), 10**30, 1e308]


def test_num_accepts_exactly_finite_non_boolean_numbers_in_range():
    assert typed.num({"a": 3}, "a", 1, 0, 10) == 3.0 and isinstance(typed.num({"a": 3}, "a", 1, 0, 10), float)
    assert typed.num({}, "a", 4, 0, 10, integer=True) == 4 and isinstance(typed.num({}, "a", 4, 0, 10, integer=True), int)
    assert typed.num({"a": 3.0}, "a", 1, 0, 10, integer=True) == 3
    for bad in (True, False, "3", None, [3], {}, float("nan"), float("inf"), 11, -1):
        with pytest.raises(ApiError):
            typed.num({"a": bad}, "a", 1, 0, 10)
    with pytest.raises(ApiError, match="whole"):
        typed.num({"a": 2.5}, "a", 1, 0, 10, integer=True)
    assert typed.num({"a": None}, "a", 1, 0, 10, nullable=True) is None
    with pytest.raises(ApiError, match="not null"):
        typed.num({"a": None}, "a", 1, 0, 10)


def test_no_garbage_value_ever_raises_anything_but_apierror():
    for g in GARBAGE:
        body = {"k": g}
        for fn in (lambda: typed.num(body, "k", 1, 0, 10), lambda: typed.num(body, "k", 1, 0, 10, integer=True), lambda: typed.boolean(body, "k"), lambda: typed.boolean_text(body, "k"),
                   lambda: typed.choice(body, "k", ("a", "b"), "a"), lambda: typed.choice(body, "k", {"a", "b"}, "a"), lambda: typed.text(body, "k", "d"), lambda: typed.items(body, "k", 5),
                   lambda: typed.numbers(body, "k", 1, 5), lambda: typed.only(g, {"k"}, "/x")):
            try:
                fn()
            except ApiError:
                pass


def test_boolean_is_strict_and_boolean_text_accepts_only_the_two_words():
    assert typed.boolean({"a": True}, "a") is True and typed.boolean({}, "a", True) is True
    for bad in ("false", "true", 0, 1, None, [], "yes"):
        with pytest.raises(ApiError):
            typed.boolean({"a": bad}, "a")
    assert typed.boolean_text({"a": "FALSE"}, "a") is False and typed.boolean_text({"a": "True"}, "a") is True
    for bad in ("yes", "", 1, None):
        with pytest.raises(ApiError):
            typed.boolean_text({"a": bad}, "a")


def test_choice_text_items_numbers_only():
    assert typed.choice({}, "k", ("a", "b"), "b") == "b"
    for bad in ("c", 1, True, None, ["a"], {"a": 1}):
        with pytest.raises(ApiError):
            typed.choice({"k": bad}, "k", ("a", "b"), "a")
    assert typed.text({"k": "ab"}, "k") == "ab" and typed.text({}, "k") is None
    for bad in ("", "x" * 201, 1, ["x"]):
        with pytest.raises(ApiError):
            typed.text({"k": bad}, "k")
    assert typed.items({"k": [1, 2]}, "k", 3, 2) == [1, 2]
    for bad in ([], [1] * 4, "abc", None, {"a": 1}):
        with pytest.raises(ApiError):
            typed.items({"k": bad}, "k", 3)
    assert typed.numbers({"k": [1, 2.5]}, "k", 1, 3) == [1.0, 2.5]
    for bad in ([True], ["1"], [None], [float("nan")], [float("inf")], [0.0], [-1.0]):
        with pytest.raises(ApiError):
            typed.numbers({"k": bad}, "k", 1, 3, positive=True)
    with pytest.raises(ApiError):                                                                   # the cap is checked before anything is converted
        typed.numbers({"k": [1.0] * 1_000_001}, "k", 1, 1000)


def test_only_names_the_first_unknown_key_and_refuses_non_objects():
    typed.only({"a": 1}, {"a", "b"}, "/x")
    with pytest.raises(ApiError, match="no setting 'z'"):
        typed.only({"a": 1, "z": 2}, {"a"}, "/x")
    with pytest.raises(ApiError, match="JSON object"):
        typed.only([], {"a"}, "/x")
    typed.only({"a": 1}, ["a"], "/x")                                                                # a list of allowed names works too (the copies it replaced needed a set)


# -------------------------------------------------- differential: the readers replaced by the shared ones accepted/refused the same values
def _old_num(body, key, default, lo, hi, integer=False, nullable=False):
    raw = body.get(key, default)
    if raw is None:
        if nullable:
            return None
        raise ApiError("null")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError("type")
    v = float(raw)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ApiError("range")
    if integer and v != int(v):
        raise ApiError("whole")
    return int(v) if integer else v


def _old_choice_str(body, key, options, default):                      # distributional_api / network_api
    v = body.get(key, default)
    if not isinstance(v, str) or v not in options:
        raise ApiError("x")
    return v


def _old_bool_text(body, key, default=False):                          # covariance_api / network_api / sequential_api
    v = body.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ApiError("x")


def _outcome(fn):
    try:
        return ("ok", fn())
    except ApiError:
        return ("refused", None)


@pytest.mark.parametrize("g", GARBAGE)
def test_shared_readers_agree_with_the_copies_they_replaced_on_every_garbage_value(g):
    body = {"k": g}
    for integer in (False, True):
        for nullable in (False, True):
            a = _outcome(lambda: typed.num(body, "k", 1, -5, 50, integer=integer, nullable=nullable))
            b = _outcome(lambda: _old_num(body, "k", 1, -5, 50, integer=integer, nullable=nullable))
            assert a == b or (a[0] == b[0] == "ok" and a[1] != a[1] and b[1] != b[1]), (g, integer, nullable, a, b)
    assert _outcome(lambda: typed.choice(body, "k", ("a", "b"), "a")) == _outcome(lambda: _old_choice_str(body, "k", ("a", "b"), "a"))
    assert _outcome(lambda: typed.boolean_text(body, "k")) == _outcome(lambda: _old_bool_text(body, "k"))


# -------------------------------------------------- the ratchet
def test_no_api_module_defines_a_byte_identical_copy_of_a_shared_reader():
    assert audit.scan()["identical_copies_of_shared_readers"] == []


def test_the_modules_that_were_migrated_import_the_shared_readers():
    import src.webapp.execution_api as ex
    import src.webapp.fundlab_api as fl
    import src.webapp.systemic_api as sy
    for mod in (ex, fl, sy):
        assert mod._num is typed.num and mod._only is typed.only and mod._bool is typed.boolean


def test_every_remaining_divergent_local_reader_is_documented_with_a_reason_and_none_is_stale():
    found = audit.scan()
    assert found["undocumented_divergent_readers"] == [], "migrate it to src/webapp/typed.py or add a reason to DIVERGENCE_REASONS in scripts/audit_api_consistency.py"
    assert set(audit.DIVERGENCE_REASONS) == set(found["divergent_local_readers"]), "a documented divergence no longer exists (or is missing): keep the list exact"
    assert all(len(r) > 20 for r in audit.DIVERGENCE_REASONS.values())


def test_a_huge_or_exact_integer_is_never_passed_through_a_float():
    assert typed.num({"k": 2 ** 62 + 1}, "k", 1, 0, 2 ** 63, integer=True) == 2 ** 62 + 1
    for huge in (10 ** 400, -(10 ** 400)):
        for kw in ({}, {"integer": True}, {"nullable": True}):
            with pytest.raises(ApiError):
                typed.num({"k": huge}, "k", 0, -1e308, 1e308, **kw)
    with pytest.raises(ApiError):                                                                    # infinite bounds let a huge integer through the range test; the conversion must still be refused
        typed.num({"k": 10 ** 400}, "k", 0, float("-inf"), float("inf"))
    assert typed.num({"k": 5}, "k", 0, 0, 10) == 5.0 and isinstance(typed.num({"k": 5}, "k", 0, 0, 10), float)


def test_option_accepts_numeric_options_but_never_a_boolean_or_an_unhashable_value():
    assert typed.option({"s": -1}, "s", (1, -1), 1) == -1 and typed.option({}, "s", (1, -1), 1) == 1
    for bad in (True, 0, [1], {"a": 1}, "1", None):
        with pytest.raises(ApiError):
            typed.option({"s": bad}, "s", (1, -1), 1)
    with pytest.raises(ApiError):
        typed.option({"s": [1]}, "s", {1, -1}, 1)                                                    # a list against a set would be a TypeError


def test_num_optional_allows_null_exactly_when_the_default_is_none():
    assert typed.num_optional({"k": None}, "k", None, 0, 1) is None
    with pytest.raises(ApiError):
        typed.num_optional({"k": None}, "k", 0.5, 0, 1)
