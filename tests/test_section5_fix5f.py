"""Section 5 round-5 fixer tests: the shared drop-in time guards, the finite-number rule, the ledger / corporate-action value rules, the Student-t estimator, and the two checks that could not run against DuckDB here."""
from __future__ import annotations

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import numeric as nm
from src.utils import timeparse as tp

warnings.filterwarnings("ignore")
BAD = [20300228, 20300228.0, True, np.int64(20300228), np.bool_(True), "now", "today", "tomorrow", "yesterday", " NOW "]


# ------------------------------------------------------------------------------------------------------------------------------ drop-in guards
@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_as_timestamp_refuses_numbers_booleans_and_wall_clock_words(bad):
    with pytest.raises(ValueError):
        tp.as_timestamp(bad)


def test_as_timestamp_is_pandas_for_everything_else():
    assert tp.as_timestamp(np.str_("2030-02-28")) == pd.Timestamp("2030-02-28")
    assert tp.as_timestamp(None) is pd.NaT and tp.as_timestamp(pd.NaT) is pd.NaT                        # drop-in: NaT stays NaT (parse_time is the strict one)
    aware = tp.as_timestamp("2030-02-28T23:00:00-05:00")
    assert aware.tzinfo is not None and aware.tz_convert("UTC") == pd.Timestamp("2030-03-01 04:00", tz="UTC")     # a timezone is kept
    assert tp.as_timestamp(2030, 3, 1) == pd.Timestamp(2030, 3, 1) and tp.as_timestamp(year=2030, month=3, day=1) == pd.Timestamp("2030-03-01")


def test_a_number_is_a_timestamp_only_when_the_caller_states_the_unit():
    assert tp.as_timestamp(1_700_000_000_000_000_000, unit="ns") == pd.Timestamp("2023-11-14 22:13:20")
    assert tp.as_datetime([1_700_000_000], unit="s")[0] == pd.Timestamp("2023-11-14 22:13:20")
    for kw in ({"unit": None}, {"format": None}):
        with pytest.raises(ValueError):
            tp.as_datetime([20300228], **kw)


@pytest.mark.parametrize("bad", [[20300228], pd.Series([20300228.0]), pd.Index([True, False]), np.array([20300228]), ["now"], pd.Series(["2030-01-01", "today"]), 20300228, "now"], ids=lambda b: type(b).__name__ + repr(b)[:20])
def test_as_datetime_and_index_refuse_numeric_or_wall_clock_collections(bad):
    with pytest.raises(ValueError):
        tp.as_datetime(bad)
    with pytest.raises(ValueError):
        tp.as_datetime_index(bad)


def test_as_datetime_keeps_missing_text_entries_as_nat_and_np_str_as_text():
    out = tp.as_datetime(pd.Series(["2030-01-01", None, np.str_("2030-01-03")]))
    assert out.iloc[0] == pd.Timestamp("2030-01-01") and pd.isna(out.iloc[1]) and out.iloc[2] == pd.Timestamp("2030-01-03")
    assert list(tp.as_datetime_index([np.str_("2030-01-01")])) == [pd.Timestamp("2030-01-01")]
    with pytest.raises(ValueError):                                                                     # a scalar is not a collection: a clear refusal, not pandas' raw TypeError
        tp.as_datetime_index(np.str_("2030-01-01"))


def test_as_datetime64_scalar_and_array_forms():
    assert tp.as_datetime64("2030-02-28", "D") == np.datetime64("2030-02-28") and tp.as_datetime64(pd.Timestamp("2030-02-28 12:00")) == np.datetime64("2030-02-28T12:00", "ns")
    arr = tp.as_datetime64(pd.DatetimeIndex(["2030-01-01", "2030-01-02"]), "D")
    assert arr.dtype == np.dtype("datetime64[D]") and arr[1] == np.datetime64("2030-01-02")
    assert np.isnat(tp.as_datetime64(None, "D"))
    for bad in (20300228, "now", [20300228], np.array([20300228]), pd.Series([True])):
        with pytest.raises(ValueError):
            tp.as_datetime64(bad)


def test_time_index_treats_none_and_nan_in_a_text_column_as_missing_and_converts_aware_to_naive_utc():
    out = tp.time_index(pd.Series(["2030-01-01", None, float("nan")]))
    assert len(out) == 3 and out.isna().tolist() == [False, True, True]
    aware = pd.DatetimeIndex(["2030-01-01 23:00"], tz="UTC")
    assert tp.time_index(aware).tz is None and tp.time_index(aware)[0] == pd.Timestamp("2030-01-01 23:00")
    with pytest.raises(ValueError):
        tp.time_index(pd.Series(["2030-01-01", 20300101]))                                              # a real number among text is still refused


# ------------------------------------------------------------------------------------------------------------------------------ finite_number
@pytest.mark.parametrize("bad", [True, np.bool_(False), "2", b"2", None, float("nan"), float("inf"), -float("inf"), [2.0], 1e300], ids=repr)
def test_finite_number_refuses_flags_strings_missing_and_non_finite(bad):
    with pytest.raises(ValueError):
        nm.finite_number(bad, high=1e6)


def test_finite_number_bounds_and_accepts_numpy_numbers():
    assert nm.finite_number(np.float32(2), low=0.0, low_open=True) == 2.0 and nm.finite_number(np.int64(3)) == 3.0
    with pytest.raises(ValueError):
        nm.finite_number(0.0, low=0.0, low_open=True)
    assert nm.finite_number(0.0, low=0.0) == 0.0
    with pytest.raises(nm.ValueError if False else ValueError):
        nm.finite_number(-1.0, low=0.0)


# ------------------------------------------------------------------------------------------------------------------------------ ledger
def _led():
    from tests.test_ledger_operations import T0, Fill, make_ledger
    _, led = make_ledger()
    led.apply_fill(T0, Fill(T0, "STK", 100.0, 50.0), mid=50.0)
    return led, T0


@pytest.mark.parametrize("bad", ["2", True, b"2", 1e300, float("nan"), 1e6 + 1], ids=repr)
def test_ledger_split_refuses_bad_ratios_with_a_value_error_and_changes_nothing(bad):
    led, t0 = _led()
    n = len(led.journal)
    with pytest.raises(ValueError):
        led.split(t0, "STK", bad)
    assert led.positions["STK"].quantity == 100.0 and len(led.journal) == n


def test_ledger_split_at_the_boundary_and_with_a_bad_date():
    led, t0 = _led()
    led.split(t0, "STK", 1e6)
    assert led.positions["STK"].quantity == 1e8
    led2, t0 = _led()
    for bad in (20300101, "now"):
        with pytest.raises(ValueError):
            led2.split(bad, "STK", 2.0)
    assert led2.positions["STK"].quantity == 100.0


@pytest.mark.parametrize("amount", ["5", True, 1e300, float("nan"), -1e300, None], ids=repr)
def test_ledger_deposit_refuses_a_non_number_or_absurd_amount_before_changing_cash(amount):
    led, t0 = _led()
    cash, n, transfers = dict(led.cash), len(led.journal), led.transfers
    with pytest.raises(ValueError):
        led.deposit(t0, "USD", amount)
    assert led.cash == cash and len(led.journal) == n and led.transfers == transfers


def test_ledger_deposit_with_a_bad_date_changes_nothing():
    led, _ = _led()
    cash, starting = dict(led.cash), dict(led.starting_cash)
    for bad in (20300101, "now", True):
        with pytest.raises(ValueError):
            led.deposit(bad, "USD", 10.0)
    assert led.cash == cash and led.starting_cash == starting


# ------------------------------------------------------------------------------------------------------------------------------ corporate actions
@pytest.mark.parametrize("kind,payload", [("split", {"ratio": 0.0}), ("split", {"ratio": 1e6 + 1}), ("split", {"ratio": 1e300}), ("split", {}), ("dividend", {"amount": float("nan")}), ("dividend", {"amount": -0.1}),
                                          ("dividend", {"amount": 1e300}), ("dividend", {"amount": True}), ("dividend", {"amount": "0.5"}), ("merger_cash", {"price": float("inf")}), ("delisting", {"recovery": 1.5}),
                                          ("spinoff", {"ratio": 0.1, "value_fraction": 2.0}), ("split", "ratio=2")], ids=repr)
def test_corporate_action_payload_rules(kind, payload):
    from src.ml.realism import CorporateAction
    with pytest.raises(ValueError):
        CorporateAction("A", kind, "2030-01-01", payload)


def test_corporate_action_boundary_values_are_valid():
    from src.ml.realism import CorporateAction
    CorporateAction("A", "split", "2030-01-01", {"ratio": 1e6})
    CorporateAction("A", "split", "2030-01-01", {"ratio": 0.5})
    CorporateAction("A", "dividend", "2030-01-01", {"amount": 0.0})
    CorporateAction("A", "delisting", "2030-01-01", {"recovery": 0.0})
    CorporateAction("X", "rights_issue", "2030-01-01")                                                   # an unsupported kind is still constructible (check_supported reports it)


def test_adjust_prices_bounds_a_dividend():
    from src.research import datalayer as dl
    px = pd.Series(np.linspace(10, 11, 10), index=pd.bdate_range("2030-01-01", periods=10))
    dl.adjust_prices(px, pd.DataFrame({"ex_date": [px.index[5]], "kind": ["dividend"], "value": [1e6]}))
    with pytest.raises(ValueError):
        dl.adjust_prices(px, pd.DataFrame({"ex_date": [px.index[5]], "kind": ["dividend"], "value": [1e6 + 1]}))


# ------------------------------------------------------------------------------------------------------------------------------ the fundamentals screen and the PIT store
from tests.test_fund_api import app, post  # noqa: E402,F401  (the simulated demo world of the fundamentals routes)


@pytest.mark.parametrize("bad", [20110630, 20110630.0, True, 0, False, "now", "today", "1900-01-01"], ids=repr)
def test_post_fund_screen_never_answers_a_bad_as_of_with_the_latest_date(app, bad):
    """Round 5: POST /api/fund/screen passed the JSON value straight through (a number read as 1970 nanoseconds, 'now' the wall clock, a date before the panel fell back to the latest date), and `0` / `false` were read as 'no date'."""
    from src.webapp.api import ApiError
    rules = [{"factor": "earnings_yield", "op": ">", "value": -9.0}]
    latest = post(app, "/api/fund/screen", db="demo", rules=rules)["as_of"]
    try:
        out = post(app, "/api/fund/screen", db="demo", rules=rules, as_of=bad)
    except ApiError:
        return
    assert out["as_of"] != latest, f"as_of={bad!r} answered with the latest date"


def test_post_fund_screen_still_screens_a_valid_historical_date_and_an_empty_one_means_latest(app):
    rules = [{"factor": "earnings_yield", "op": ">", "value": -9.0}]
    latest = post(app, "/api/fund/screen", db="demo", rules=rules)["as_of"]
    assert post(app, "/api/fund/screen", db="demo", rules=rules, as_of="")["as_of"] == latest == post(app, "/api/fund/screen", db="demo", rules=rules, as_of=None)["as_of"]
    older = post(app, "/api/fund/screen", db="demo", rules=rules, as_of="2012-06-30")
    assert older["as_of"] <= "2012-06-30"


def test_screen_history_dates_and_as_of_before_the_panel_are_refused():
    from tests.test_verify_section5_round5_time import RULES, _screen_ctx
    from src.fundamentals import screen
    ctx = _screen_ctx()
    with pytest.raises(ValueError, match="before the first date"):
        screen.run(ctx, RULES, "1999-01-01")
    assert screen.run(ctx, RULES, "2099-01-01")["as_of"] == str(ctx.dates[-1])[:10]                      # after the last date: the latest date IS the last one public (pad)
    assert screen.run(ctx, RULES, None)["as_of"] == str(ctx.dates[-1])[:10] == screen.run(ctx, RULES, "")["as_of"]


def test_pitstore_as_of_parses_the_day_before_it_looks_at_the_store_code_reading():
    """DuckDB is not installed in this environment, so PitStore.as_of cannot run here (``_need()`` raises FundamentalsError). Pinned by reading the code instead: the first statement parses ``day`` with parse_time (which refuses a number,
    'now' and a missing day, and returns naive UTC so the DuckDB session TimeZone cannot matter; round-6 fix), BEFORE the empty-store shortcut, so an empty store cannot hide a bad day. When DuckDB is available the behavioural half runs below."""
    from src.fundamentals import pitstore
    fn = ast.parse(Path(pitstore.__file__).read_text(encoding="utf-8"))
    method = next(m for c in fn.body if isinstance(c, ast.ClassDef) and c.name == "PitStore" for m in c.body if isinstance(m, ast.FunctionDef) and m.name == "as_of")
    body = [s for s in method.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    first = ast.unparse(body[0])
    assert "parse_time(day" in first, first
    assert ast.unparse(body[1]).startswith("if not self.manifest")


def test_pitstore_as_of_behaviour_needs_duckdb():
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import tempfile
    from src.fundamentals.pitstore import PitStore
    d = tempfile.mkdtemp()
    Path(d, "manifest.json").write_text('{"schema": 1, "rows": 0, "securities": 0, "priority": ["simulated"]}')
    store = PitStore(d)
    for bad in (20300228, "now", True):
        with pytest.raises(ValueError):
            store.as_of(bad)


# ------------------------------------------------------------------------------------------------------------------------------ Student t estimator: the bias of the unit-scale fit is gone
@pytest.mark.parametrize("nu", [3, 5, 8])
def test_unit_variance_t_fit_is_unbiased_where_the_unit_scale_fit_is_not(nu):
    """Monte Carlo (20 seeds x 5000 draws of a t with nu degrees of freedom, standardised to unit variance): the old fit_t_scale reads the extra spread as thin tails (nu 3 -> ~8.7, 5 -> ~12, 8 -> ~19), the unit-variance
    fit recovers nu within 10%. A synthetic check of the estimator; no claim about any market."""
    from src.distributional.predictive import fit_t_scale, fit_t_unit_variance
    old, new = [], []
    for seed in range(20):
        x = np.random.default_rng(seed).standard_t(nu, size=5000)
        z = (x - x.mean()) / x.std(ddof=1)
        old.append(fit_t_scale(z))
        new.append(fit_t_unit_variance(z))
    assert abs(np.mean(new) / nu - 1.0) < 0.10 and np.mean(old) > 1.8 * nu


def test_unit_variance_t_fit_respects_its_bounds_and_refuses_short_input():
    from src.distributional.predictive import fit_t_unit_variance
    z = np.random.default_rng(0).standard_normal(5000)
    assert fit_t_unit_variance(z) > 100.0                                                                # gaussian data: the upper end (bounded to 200)
    assert 2.1 <= fit_t_unit_variance(np.random.default_rng(1).standard_t(2.2, size=5000) / 5.0) <= 200.0
    with pytest.raises(ValueError):
        fit_t_unit_variance(z[:10])


def test_student_t_copula_scenarios_reproduce_the_data_tails_and_work_for_one_asset():
    from src.portfolio.engine import distributional as D
    x = 0.0004 + 0.01 * np.random.default_rng(3).standard_t(3, size=(20000, 2))
    S, info = D.student_t_copula_scenarios(pd.DataFrame(x, columns=["a", "b"]), 1, 20000, 0)
    assert 2.4 < info["a"]["nu"] < 4.0                                                                   # was 8.6 before the fix
    assert abs(np.quantile(S[:, 0], 0.01) / np.quantile(x[:, 0], 0.01) - 1.0) < 0.2
    S1, i1 = D.student_t_copula_scenarios(pd.DataFrame(x[:, :1], columns=["a"]), 1, 400, 0)
    assert S1.shape == (400, 1) and "a" in i1


def test_the_student_t_text_discloses_the_correlation_repair_the_bounds_and_the_unit_variance_fit():
    src = (Path(__file__).parent.parent / "src" / "webapp" / "portfolio_engine_integration.py").read_text(encoding="utf-8")
    for needle in ("unit variance", "[2.1, 200]", "nearest positive-definite correlation", "[1e-6, 1 - 1e-6]"):
        assert needle in src, needle


# ------------------------------------------------------------------------------------------------------------------------------ deliberate integer nanoseconds still work where the caller states the unit
def test_integer_nanosecond_call_sites_keep_working():
    from src.engine.events import Event
    ev = Event(1_700_000_000_000_000_000, 0, 0, "bar", {})
    assert ev.ts == pd.Timestamp("2023-11-14 22:13:20")


def test_fundamentals_store_still_treats_an_unreadable_filing_date_string_as_unknown(tmp_path):
    from src.fundamentals.store import CompanyProfile, FundamentalsStore, PeriodStatement
    st = FundamentalsStore(tmp_path / "f.db")
    sid = st.upsert_security(CompanyProfile("simulated", "A", "A", "A", exchange="NYSE"))
    st.store_financials(sid, "simulated", [PeriodStatement("FY", "2029-12-31", dict(revenue=1.0, net_income=1.0, total_assets=1.0), fiscal_year=2029, filing_date="not a date")])
    with st.db.transaction() as c:
        assert c.execute("SELECT filing_date FROM financial_periods").fetchall()[0][0] is None
