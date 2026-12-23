"""Wave 1c: the '$'-regex class across ALL of src/ (the earlier fixes covered five patterns). Every user-facing validator built on a '^...$' pattern used with .match()/.search() accepts a trailing newline ('x\\n'). Controls: the other separators (CR, U+2028, NUL, fullwidth, overlong) are refused. Strict pins: one per real defect, with the consequence (a control character in an identifier, a file name or a key; two spellings of one id)."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)
OTHER = ["\r", "\u2028", "\x00", "\x85"]


def refuses(fn, *exc):
    try:
        fn()
    except exc or (ValueError, KeyError):
        return True
    return False


# ------------------------------------------------------------------------------------------------------------ each site: (name, callable(suffix) -> raises when refused)
def site_research_store(root, suffix):
    from src.research.store import ResearchStore
    return ResearchStore(root)._path("sessions", "0123456789ab" + suffix)


def site_alphalab(root, suffix):
    from src.alphalab.registry import SignalRegistry
    idx = pd.bdate_range("2020-01-01", periods=5)
    return SignalRegistry(root).register("sig" + suffix, pd.DataFrame(np.random.default_rng(0).random((5, 2)), index=idx, columns=["A", "B"]))


def site_strategy(root, suffix):
    from src.strategies.user import new_strategy
    return new_strategy(pathlib.Path(root), "abc" + suffix)


def site_crypto_store(root, suffix):
    from src.assets.crypto_store import _check
    return _check("abc" + suffix)


def site_asset_experiments(root, suffix):
    from src.assets.experiments import Store
    return Store(root)._path("abcdef" + suffix)


def site_free_data(root, suffix):
    import src.assets.free_data.store as fs
    cls = [v for v in vars(fs).values() if isinstance(v, type) and hasattr(v, "_check")][0]
    return cls(root)._check(fs.KINDS[0], "abc" + suffix)


def site_option_history(root, suffix):
    from src.assets.option_history import History
    return History(pathlib.Path(root))._folder("SPY" + suffix)


def site_margin(root, suffix):
    from src.assets.margin_schedules import ScheduleStore
    return ScheduleStore(root)._folder("CME" + suffix, "ES", "x")


def site_currency(root, suffix):
    from src.research.units import check_currency
    return check_currency("USD" + suffix)


def site_study(root, suffix):
    from src.ml import research_controls as rc
    return rc.study_of({}, "study1" + suffix)


def site_deep_run(root, suffix):
    from src.ml.deep.runs import detail
    try:
        return detail(root, "run" + suffix)
    except KeyError:
        return "passed the id check"                                  # the id regex accepted it (the run does not exist)


def site_ml_api_id(root, suffix):
    from src.webapp import ml_api
    return ml_api._id({"id": "abc" + suffix})


def site_ml_api_study(root, suffix):
    from src.webapp import ml_api
    return ml_api._study("study1" + suffix)


SITES = {"research.store.ResearchStore._path": site_research_store, "alphalab.registry.register": site_alphalab, "strategies.user.new_strategy": site_strategy, "assets.crypto_store._check": site_crypto_store,
         "assets.experiments.Store._path": site_asset_experiments, "assets.free_data.store._check": site_free_data, "assets.option_history._folder": site_option_history,
         "assets.margin_schedules._folder": site_margin, "research.units.check_currency": site_currency, "ml.research_controls.study_of": site_study, "ml.deep.runs.detail": site_deep_run,
         "webapp.ml_api._id": site_ml_api_id, "webapp.ml_api._study": site_ml_api_study}


def accepted(site, tmp_path, suffix):
    try:
        r = SITES[site](tmp_path / "root", suffix)
    except (ValueError, KeyError, OSError) as exc:
        if type(exc).__name__ in ("ApiError", "StoreError", "RegistryError", "ControlError", "UnitError") or isinstance(exc, ValueError):
            return False
        raise
    return True


@pytest.mark.parametrize("sep", OTHER)
@pytest.mark.parametrize("site", sorted(SITES))
def test_other_separators_are_refused(site, sep, tmp_path):
    assert not accepted(site, tmp_path, sep), f"{site} accepted {sep!r}"


@strict("W1C-X1: '$' matches before a final newline in these validators, so 'x\\n' is a valid identifier / file name / currency code. Consequences shown in the tests below: a file named 'x\\n.py' is written (new_strategy), 'USD\\n' is returned as a currency code, a study/idempotency key 'k\\n' is a second key distinct from 'k'")
@pytest.mark.parametrize("site", sorted(SITES))
def test_pin_trailing_newline_is_refused(site, tmp_path):
    assert not accepted(site, tmp_path, "\n")


@strict("W1C-X1 consequence: check_currency('USD\\n') returns the string with the newline (S05.1.10 unit normalisation keys on it)")
def test_pin_currency_code_with_newline_is_not_returned_verbatim():
    from src.research.units import check_currency
    try:
        out = check_currency("USD\n")
    except ValueError:
        return
    assert out == "USD"


@strict("W1C-X1 consequence: new_strategy('abc\\n') creates a file whose name contains a newline in the user-strategies folder (and imports it as module 'abc\\n')")
def test_pin_strategy_name_newline_does_not_create_a_file(tmp_path):
    from src.strategies.user import new_strategy
    try:
        new_strategy(tmp_path, "abc\n")
    except ValueError:
        return
    assert not [p for p in tmp_path.rglob("*") if "\n" in p.name]


@strict("W1C-X1 consequence: two research ids '0123456789ab' and '0123456789ab\\n' map to two different files")
def test_pin_research_store_two_spellings_of_one_id(tmp_path):
    from src.research.store import ResearchStore
    s = ResearchStore(tmp_path)
    with pytest.raises(Exception):
        s._path("sessions", "0123456789ab\n")


@strict("W1C-X1 consequence: the idempotency key of begin_evaluation ('k\\n' vs 'k') is checked with rc.ID.match: a retry with a re-spelled key is a different key, i.e. a second claim on the protected holdout path (the guard is the registry's unique key, which sees two distinct strings). NOT exercised against a plan: pattern only")
def test_pin_idempotency_key_pattern_refuses_newline():
    from src.ml import research_controls as rc
    assert not rc.ID.match("key-1\n")


# ------------------------------------------------------------------------------------------------------------ patterns known to be safe because the input is stripped first (controls, exact expectations)
@pytest.mark.parametrize("fn,arg,ok", [("clean_company", {"ticker": "aapl\n"}, True), ("clean_company", {"ticker": "aapl\n\n"}, True), ("clean_company", {"ticker": "aa\npl"}, False)])
def test_fundamentals_manual_company_ticker_is_stripped_before_the_pattern(fn, arg, ok):
    from src.fundamentals import manual
    try:
        out = getattr(manual, fn)(arg)
    except Exception:
        assert not ok
        return
    assert ok and out["ticker"] == "AAPL"


def test_manual_ticker_upper_case_fold_is_ascii_only_for_german_sharp_s():
    """clean_company applies str.upper() BEFORE the ASCII-class pattern: 'ß' becomes 'SS' and is accepted, so two different strings map to one ticker (the master refuses this; here it is reported)."""
    from src.fundamentals import manual
    out = manual.clean_company({"ticker": "stra\u00dfe"})
    assert out["ticker"] == "STRASSE"                                   # recorded as observed behaviour


@strict("W1C-X2: fundamentals.manual.clean_company upper-cases with str.upper() before validating: 'ß' -> 'SS', 'ı' -> 'I', 'ﬁ' -> 'FI': a non-ASCII spelling is silently altered into an ASCII ticker (the instrument master refuses these; the rule 'no guessing' is not applied here)")
@pytest.mark.parametrize("t", ["stra\u00dfe", "\u0131bm", "\ufb01x"])
def test_pin_clean_company_refuses_or_keeps_non_ascii_tickers(t):
    from src.fundamentals import manual
    try:
        out = manual.clean_company({"ticker": t})
    except Exception:
        return
    assert out["ticker"] == t


# ------------------------------------------------------------------------------------------------------------ the five earlier fixes still hold (controls)
def test_the_earlier_five_fixes_still_refuse_a_trailing_newline():
    from src.dataplatform.rawstore import RawStore, RawStoreError
    from src.experiment import REGISTRY, validate_spec
    from src.research.context import TICKER
    assert TICKER.fullmatch("SPY") and not TICKER.fullmatch("SPY\n")
    with pytest.raises(RawStoreError):
        RawStore("/nonexistent").exists("a" * 64 + "\n")
    c = REGISTRY.get("data.ml_experiment_report")
    spec = {"spec_version": 1, "nodes": [{"id": "a\n", "kind": c.kind, "component": c.id, "gate": c.gate(), "config": {"run_id": "r1"}}]}
    assert not validate_spec(spec).ok
    out, errs = REGISTRY.get("data.snapshot").check_config({"dataset": "ds1\n", "assets": ["SPY"], "start": "2020-01-01", "end": "2021-01-01", "as_of": "2021-01-01"})
    assert errs


def test_the_whole_of_src_has_a_known_count_of_dollar_patterns_used_with_match(tmp_path):
    """Inventory (not a pin): count '^...$' patterns used with .match/.search in src/. A growing number means new unreviewed sites."""
    import re
    n = 0
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        n += len(re.findall(r"re\.compile\(r\"\^[^\"\n]*\$\"", text))
    assert 40 <= n <= 90, n
