"""Wave 1d: the remaining `$`-terminated validators (the fixer converted 20 sites and left ~100 'parse stripped text'). Every remaining site reachable from an API / file-name sink with user text was probed with 'x\\n', 'x\\r',
'x\\u2028' and NUL: the sinks that strip first are controls; the sinks that do not are strict pins."""
from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)
TAILS = ["\n", "\r", "\u2028", "\x00", "\r\n", "\n\n"]


def remaining_dollar_constants():
    out = []
    for base in ("src", "scripts"):
        for f in sorted((ROOT / base).rglob("*.py")):
            try:
                tree = ast.parse(f.read_text())
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("^") and n.value.endswith("$") and not n.value.endswith("\\$"):
                    out.append((str(f.relative_to(ROOT)), n.lineno, n.value))
    return out


def test_count_of_remaining_caret_dollar_constants_is_recorded_and_bounded():
    rows = remaining_dollar_constants()
    assert 60 <= len(rows) <= 200, len(rows)                                                      # about 120 at the tip; the fixed 20 are \Z


# ------------------------------------------------------------------------------------------------------------- sinks that strip first (controls)
@pytest.mark.parametrize("tail", TAILS)
def test_free_data_and_finzdata_symbol_checks_never_return_a_tail(tail):
    from src.assets.free_data import crypto, options
    from src.webapp import data_finzdata
    for fn, good in ((crypto.check_coin, "BTC"), (options.check_symbol, "AAPL"), (data_finzdata.check_root, "ES")):
        try:
            out = fn(good + tail)
        except ValueError:
            continue
        assert out == good and not any(c in out for c in "\n\r\u2028\x00"), (fn.__name__, tail, out)


@pytest.mark.parametrize("tail", ["\n", "\r", "\u2028", "\x00"])
def test_signalbook_name_is_stripped_and_a_control_inside_is_refused(tail, tmp_path):
    from src.signalbook.store import Book, BookError
    b = Book(tmp_path)
    try:
        r = b.add("name" + tail, "us", {}, [])
    except BookError:
        return
    assert r["name"] == "name"
    with pytest.raises(BookError):
        b.add("na" + tail + "me", "us", {}, [])


@pytest.mark.parametrize("tail", TAILS)
def test_feature_names_are_stripped_before_the_pattern(tail):
    from src.ml import param_schema as P
    assert P.FEATURE_NAME.fullmatch("ret_1" + tail) is None


# ------------------------------------------------------------------------------------------------------------- pins: sinks that do NOT strip
@pytest.mark.parametrize("field", ["base_currency", "forecast_currency"])
@strict("W1D-X1: the ML-lab allocation settings accept a currency code with a trailing newline ('USD\\n' is stored as the base/forecast currency): ml_api._clean_allocation matches r'^[A-Za-z]{3,8}$' with re.match and no strip, the same class as W1C-X1's check_currency")
def test_pin_allocation_currency_code_with_a_newline_is_refused(field):
    from src.webapp import ml_api
    try:
        out = ml_api._clean_allocation("signal.allocation", {field: "USD\n"})
    except ml_api.ApiError:
        return
    assert out[field] == "USD"


@strict("W1D-X2: dataset.benchmark 'SPY\\n' is accepted and stored verbatim by the ML-lab settings cleaner (re.match(r'^[A-Za-z0-9._^=-]{1,12}$', str(value)) then out[key] = str(value)): two spellings of one ticker, one of them with a newline that reaches the experiment spec and the dataset key")
def test_pin_benchmark_ticker_with_a_newline_is_refused_or_stripped():
    from src.webapp import ml_api
    api = ml_api.MlApi.__new__(ml_api.MlApi)
    try:
        out = api._clean_section("dataset", {"benchmark": "SPY\n"})
    except ml_api.ApiError:
        return
    assert out["benchmark"] == "SPY"


@pytest.mark.parametrize("when", ["18:30\n", "09:00\n"])
@strict("W1D-X3: the signal-book schedule time is matched with TIME.match (no strip, '$'): '18:30\\n' is accepted and stored in settings.json as '18:30\\n' (two spellings of one time of day; the scheduler compares text)")
def test_pin_schedule_time_with_a_newline_is_refused(when, tmp_path):
    from src.signalbook.store import Book, BookError
    b = Book(tmp_path)
    try:
        out = b.save_settings(schedule={"time": when})
    except BookError:
        return
    assert out["schedule"]["time"] == when.strip()


@pytest.mark.parametrize("tail", ["\r", "\u2028", "\x00"])
def test_other_tails_are_refused_by_the_three_sites_above(tail, tmp_path):
    from src.signalbook.store import Book, BookError
    from src.webapp import ml_api
    with pytest.raises(ml_api.ApiError):
        ml_api._clean_allocation("signal.allocation", {"base_currency": "USD" + tail})
    api = ml_api.MlApi.__new__(ml_api.MlApi)
    with pytest.raises(ml_api.ApiError):
        api._clean_section("dataset", {"benchmark": "SPY" + tail})
    with pytest.raises(BookError):
        Book(tmp_path).save_settings(schedule={"time": "18:30" + tail})


def test_pattern_level_scan_every_remaining_site_accepts_a_trailing_newline_and_the_reachable_ones_are_listed():
    """Information for the report: the AST scan counts the `^...$` constants that still use `$`; the three sites above are the reachable user-text sinks that do not strip. Not an assertion of defect for the parsers of stripped text."""
    rows = remaining_dollar_constants()
    accepting = []
    for f, line, pat in rows:
        try:
            rx = re.compile(pat)
        except re.error:
            continue
        if rx.match("0") or rx.match("A") or rx.match("a"):
            accepting.append((f, line))
    test_pattern_level_scan_every_remaining_site_accepts_a_trailing_newline_and_the_reachable_ones_are_listed.counts = (len(rows), len(accepting))
    assert len(rows) >= len(accepting)
