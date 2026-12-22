"""Section 5 round-5 independent re-verification (the verifier did not write the round-4 fixes). Hunts the numeric-yyyymmdd / wall-clock / np.str_ defect class OUTSIDE the modules the round-4 guard and sweep cover,
inside the code of the S05 rows themselves (instruments.calendars, assets.provenance, universelab.membership) and in neighbours that feed point-in-time decisions (ml.pit macro vintages, fundamentals screen/store,
network look-ahead audit, ledger, settlement). Strict xfails pin DEFECTS found in round 5 (each names its repro and file:line); never weaken them. Plain tests record behaviour that was checked and is right."""
from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
YMD = 20300228
BAD = [20300228, 20300228.0, True, np.int64(20300228), "now", "today"]


def _refuses(call) -> bool:
    try:
        call()
    except ValueError:
        return True
    except Exception:                                                                       # noqa: BLE001  (a raw TypeError is not a refusal with a reason)
        return False
    return False


# ------------------------------------------------------------------------------------------------------------------------------ S05.1.09 exchange calendars (src/instruments/calendars.py:106-205)
def _us():
    from src.instruments.calendars import get_calendar
    return get_calendar("US")


def test_calendar_control_reads_a_string_date_correctly():
    c = _us()
    assert c.is_business_day("2030-02-28") and not c.is_business_day("2030-07-04")
    assert c.next_business_day("2030-07-04") == pd.Timestamp("2030-07-05")


@pytest.mark.parametrize("bad", BAD, ids=repr)
@pytest.mark.parametrize("name", ["is_business_day", "next_business_day", "previous_business_day", "adjust", "session_bounds", "bounds"])
def test_calendar_refuses_numbers_and_wall_clock_words_as_a_day(name, bad):
    target = _us().session if name == "bounds" else _us()                                  # 'bounds' is a method of Session (TradingCalendar has session_bounds): the verifier's list named it on the calendar, where it does not exist
    assert _refuses(lambda: getattr(target, name)(bad))


@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_calendar_range_functions_refuse_numbers_and_wall_clock_words(bad):
    c = _us()
    assert _refuses(lambda: c.add_business_days(bad, 1)) and _refuses(lambda: c.business_days(bad, "2030-03-10")) and _refuses(lambda: c.business_days_between("2030-01-01", bad))


@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_settlement_refuses_numbers_and_wall_clock_words(bad):
    from src.execution_sim import settlement as st
    assert _refuses(lambda: st.settlement_date(bad, 1)) and _refuses(lambda: st.settlement_lag("us_equity", bad)) and _refuses(lambda: st.SettlementBook().add(bad, "USD", -1.0, 1))


# ------------------------------------------------------------------------------------------------------------------------------ S05.1.05 provenance (src/assets/provenance.py:59-91)
@pytest.mark.parametrize("kw", [{"as_of": YMD}, {"observed_at": YMD}, {"as_of": "now"}, {"as_of": "2030-02-28", "now": YMD}], ids=str)
def test_provenance_block_refuses_a_numeric_or_wall_clock_time(kw):
    from src.assets import provenance as P
    assert _refuses(lambda: P.build({"x": "platform"}, **kw))


# ------------------------------------------------------------------------------------------------------------------------------ S05.1.07 universe membership (src/universelab/membership.py:43-72)
def _table(**cols):
    from src.universelab.membership import from_table
    return from_table(pd.DataFrame(cols))


def test_membership_control_a_string_start_is_not_listed_before_it():
    m = _table(ticker=["A"], start=["2030-06-01"])
    assert not m.listed("A", "2030-01-15") and m.listed("A", "2030-07-01")


@pytest.mark.parametrize("col,bad", [("start", 20300601), ("start", 20300601.0), ("start", "now"), ("start", "today"), ("end", "now"), ("end", "today")], ids=repr)
def test_membership_table_refuses_numeric_or_wall_clock_dates(col, bad):
    # a numeric END is refused only by accident (1970 <= start raises 'end is not after start'), so only the wall-clock words are pinned for end
    base = {"ticker": ["A"], "start": ["2020-01-01"], "end": ["2031-01-01"]}
    base[col] = [bad]
    assert _refuses(lambda: _table(**base))


@pytest.mark.parametrize("bad", [20300115, "now", "today"], ids=repr)
def test_membership_queries_refuse_numeric_or_wall_clock_dates(bad):
    from src.universelab.membership import eligibility
    m = _table(ticker=["A"], start=["2020-01-01"])
    assert _refuses(lambda: m.listed("A", bad)) and _refuses(lambda: eligibility([bad], ["A"], m))


# ------------------------------------------------------------------------------------------------------------------------------ neighbours that feed point-in-time decisions
def _vintage():
    return pd.DataFrame({"reference_date": ["2029-12-31"], "value": [1.0], "available_at": ["2030-03-01"]})


def test_ml_pit_control_a_string_release_is_not_visible_before_it():
    from src.ml import pit
    assert np.isnan(pit.known_value(_vintage(), "2029-12-31", "2030-01-15"))
    assert pit.known_value(_vintage(), "2029-12-31", "2030-03-02") == 1.0


def test_ml_pit_refuses_a_numeric_availability_stamp():
    from src.ml import pit
    rec = _vintage().assign(available_at=[20300301])
    assert _refuses(lambda: pit.known_value(rec, "2029-12-31", "2030-01-15")) and _refuses(lambda: pit.vintage_asof(rec, "au_equity", pd.bdate_range("2030-01-01", periods=10)))


@pytest.mark.parametrize("bad", [20300115, "now"], ids=repr)
def test_ml_pit_refuses_numeric_or_wall_clock_query_times(bad):
    from src.ml import pit
    assert _refuses(lambda: pit.known_value(_vintage(), "2029-12-31", bad)) and _refuses(lambda: pit.known_value(_vintage(), bad, "2030-03-02")) and _refuses(lambda: pit.join_on_reference(_vintage(), [bad]))


def _screen_ctx():
    import tempfile
    from src.fundamentals.research import ResearchContext, UniverseSpec
    from src.fundamentals.service import FundamentalsService
    svc = FundamentalsService(tempfile.mkdtemp())
    svc.load_simulated(n_companies=12, start_year=2010, end_year=2014, seed=4)
    return ResearchContext(svc.store, UniverseSpec())


@pytest.fixture(scope="module")
def screen_ctx():
    return _screen_ctx()


RULES = [{"factor": "earnings_yield", "op": ">", "value": -9.0}]


def test_screen_control_a_string_as_of_screens_that_date(screen_ctx):
    from src.fundamentals import screen
    assert screen.run(screen_ctx, RULES, "2011-06-30")["as_of"] == "2011-06-30"


@pytest.mark.parametrize("bad", [20110630, 20110630.0, "now", "1999-01-01"], ids=repr)
def test_screen_as_of_never_falls_back_to_the_latest_date(screen_ctx, bad):
    from src.fundamentals import screen
    try:
        out = screen.run(screen_ctx, RULES, bad)
    except ValueError:
        return
    assert out["as_of"] != str(screen_ctx.dates[-1])[:10], f"as_of={bad!r} was answered with the latest date {out['as_of']}"


@pytest.mark.parametrize("bad", [20300415, "now"], ids=repr)
def test_fundamentals_store_refuses_a_numeric_or_wall_clock_filing_date(bad, tmp_path):
    from src.fundamentals.store import CompanyProfile, FundamentalsStore, PeriodStatement
    st = FundamentalsStore(tmp_path / "f.db")
    sid = st.upsert_security(CompanyProfile("simulated", "A", "A", "A", exchange="NYSE"))
    try:
        st.store_financials(sid, "simulated", [PeriodStatement("FY", "2029-12-31", dict(revenue=1.0, net_income=1.0, total_assets=1.0), fiscal_year=2029, filing_date=bad)])
    except ValueError:
        return
    with st.db.transaction() as c:
        stored = [tuple(r) for r in c.execute("SELECT filing_date, pit_quality FROM financial_periods").fetchall()]
    assert not any(f in ("1970-01-01", str(pd.Timestamp.today().date())) for f, _ in stored), f"stored {stored}"


def _px():
    return pd.DataFrame(np.random.default_rng(0).standard_normal((10, 2)), index=pd.bdate_range("2030-01-01", periods=10), columns=["a", "b"])


@pytest.mark.parametrize("bad", [20300105, "now", True], ids=repr)
def test_lookahead_audit_cut_refuses_numbers_and_wall_clock(bad):
    from src.network import pit as npit
    df = _px()
    assert _refuses(lambda: npit.rewrite_future(df, bad)) and _refuses(lambda: npit.rewrite_future_check(lambda d: d * 2, df, bad))


def test_lookahead_audit_cut_reads_np_str_like_str_not_a_raw_type_error():
    """The verifier's list put np.str_('2030-01-05') among the refusals: it is a valid date (a str subclass), the defect was the raw TypeError pandas raised for it. It must give the SAME rewrite as the str cut."""
    from src.network import pit as npit
    df = _px()
    pd.testing.assert_frame_equal(npit.rewrite_future(df, np.str_("2030-01-05")), npit.rewrite_future(df, "2030-01-05"))


def test_ledger_control_a_string_start_is_read_as_that_day():
    from src.ledger.ledger import Ledger
    assert Ledger(registry=None, start="2030-01-01").ts == pd.Timestamp("2030-01-01")


@pytest.mark.parametrize("bad", [20300101, "now"], ids=repr)
def test_ledger_refuses_numeric_or_wall_clock_times(bad):
    from src.ledger.ledger import Ledger
    assert _refuses(lambda: Ledger(registry=None, start=bad)) and _refuses(lambda: Ledger(registry=None).deposit(bad, "USD", 1.0))


# ------------------------------------------------------------------------------------------------------------------------------ ml route helper reading the wall clock
@pytest.mark.parametrize("bad", ["now", "today"])
def test_ml_route_date_helper_refuses_wall_clock_words(bad):
    from src.webapp import ml_api
    from src.webapp.api import ApiError
    with pytest.raises((ApiError, ValueError)):
        ml_api._date("development_end", bad)


def test_ml_route_date_helper_reads_yyyymmdd_numbers_as_dates():
    from src.webapp import ml_api
    assert ml_api._date("as_of", 20300228) == "2030-02-28"


# ------------------------------------------------------------------------------------------------------------------------------ the guards behind the claim
def _hits(src: str) -> list[str]:
    from tests.test_time_parse_guard import _Visitor
    v = _Visitor("x.py")
    v.visit(ast.parse(src))
    return v.hits


EVASIONS = {
    "from pandas import to_datetime as td": "from pandas import to_datetime as td\ndef f(x):\n    return td(x)\n",
    "from pandas import Timestamp": "from pandas import Timestamp\ndef f(x):\n    return Timestamp(x)\n",
    "import pandas as pdx": "import pandas as pdx\ndef f(x):\n    return pdx.to_datetime(x)\n",
    "getattr(pd, 'Timestamp')(x)": "import pandas as pd\ndef f(x):\n    return getattr(pd, 'Timestamp')(x)\n",
    "import numpy as npy": "import numpy as npy\ndef f(x):\n    return npy.datetime64(x)\n",
    "from numpy import datetime64": "from numpy import datetime64\ndef f(x):\n    return datetime64(x)\n",
    "map(pd.Timestamp, xs)": "import pandas as pd\ndef f(xs):\n    return list(map(pd.Timestamp, xs))\n",
    "s.apply(pd.Timestamp)": "import pandas as pd\ndef f(s):\n    return s.apply(pd.Timestamp)\n",
    "s.map(pd.to_datetime)": "import pandas as pd\ndef f(s):\n    return s.map(pd.to_datetime)\n",
    "T = pd.Timestamp; T(x)": "import pandas as pd\nT = pd.Timestamp\ndef f(x):\n    return T(x)\n",
    "astype('datetime64[ns]')": "def f(s):\n    return s.astype('datetime64[ns]')\n",
    "pd.to_datetime(x, unit=u) variable unit": "import pandas as pd\ndef f(x, u):\n    return pd.to_datetime(x, unit=u)\n",
    "pd.to_datetime(x, unit=None)": "import pandas as pd\ndef f(x):\n    return pd.to_datetime(x, unit=None)\n",
    "pd.to_datetime(x, format=None)": "import pandas as pd\ndef f(x):\n    return pd.to_datetime(x, format=None)\n",
    "pd.Timestamp(year=y, month=1, day=1)": "import pandas as pd\ndef f(y):\n    return pd.Timestamp(year=y, month=1, day=1)\n",
}


@pytest.mark.parametrize("name", list(EVASIONS))
def test_the_ast_guard_catches_this_evasion(name):
    assert _hits(EVASIONS[name]), f"the guard did not flag: {name}"


@pytest.mark.parametrize("src", ["import pandas as pd\ndef f(x):\n    return pd.Timestamp(x)\n", "import pandas\ndef f(x):\n    return pandas.to_datetime(x)\n", "import pandas as pd\ng = lambda x: pd.Timestamp(x)\n",
                                 "import pandas as pd\ndef f(x):\n    return pd.to_datetime(arg=x)\n", "import pandas as pd\ndef f(kw):\n    return pd.to_datetime(**kw)\n", "import pandas as pd\ndef f(x):\n    return pd.DatetimeIndex([x])\n"])
def test_the_ast_guard_catches_the_plain_forms(src):
    assert _hits(src)


def test_the_guard_covers_every_module_of_src_not_a_package_list():
    """Round 5 found 1003 call sites outside six guarded packages; the guard now walks every src module, so none is left unguarded."""
    from tests.test_time_parse_guard import ROOT, SRC_ROOT, _files, _Visitor
    assert not hasattr(__import__("tests.test_time_parse_guard", fromlist=["x"]), "GUARDED")
    walked = {p.relative_to(ROOT).as_posix() for p in _files()}
    assert walked == {p.relative_to(ROOT).as_posix() for p in (ROOT / SRC_ROOT).rglob("*.py")} and len(walked) > 400
    from tests.test_time_parse_guard import _allowed
    unlisted = [h for p in sorted(walked - {"src/utils/timeparse.py"}) for h in (lambda v: (v.visit(ast.parse((ROOT / p).read_text(encoding="utf-8"))), v.hits)[1])(_Visitor(p)) if h not in _allowed()]
    assert unlisted == []


def test_the_allowlisted_datalayer_reads_see_only_iso_strings_written_by_append():
    """The 3 allowlisted to_datetime calls read back what BitemporalStore.append wrote through _iso(); append is the only INSERT in src (grep) and _iso refuses numbers / 'now' / bad strings before storing."""
    import re
    from pathlib import Path
    from src.research import datalayer as dl
    root = Path(dl.__file__).parent.parent
    inserts = [str(p) for p in root.rglob("*.py") if re.search(r"INSERT INTO obs\b", p.read_text(encoding="utf-8"))]
    assert len(inserts) == 1 and inserts[0].endswith("research/datalayer.py")
    s = dl.BitemporalStore()
    for bad in (20300101, True, "now", np.int64(1)):
        with pytest.raises(dl.DataLayerError):
            s.append("s", "e", bad, "2030-01-02", 1.0)
        with pytest.raises(dl.DataLayerError):
            s.append("s", "e", "2030-01-01", bad, 1.0)
    s.append("s", "e", "2030-01-01", "2030-01-02", 1.0)
    for (t,) in s._db.execute("SELECT valid_time FROM obs UNION ALL SELECT known_time FROM obs").fetchall():
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", t)


def test_the_sweep_discovery_regex_now_finds_cutoff_and_valid_from_names_and_probes_them():
    """Round-5 observation FIXED (the pin recorded that TIME_PARAM had no 'cutoff', 'valid_from', 'valid_to', 'since', 'until', 'filing_date', 'listed', 'delisted' and that ml.prospective.commit(data_cutoff, fit_cutoff), classify,
    ModelArtifact.fit_cutoff and BitemporalStore.as_of(valid_from, valid_to) were therefore not probed). They are discovered and probed now; behaviour was checked and each refuses numbers and wall-clock words."""
    from tests.test_time_parse_sweep import DISCOVERED, PROBES, TIME_PARAM
    names = {p for _, p in DISCOVERED}
    assert names >= {"data_cutoff", "fit_cutoff", "valid_from", "valid_to"} and all(TIME_PARAM.search(x) for x in ("fit_cutoff", "valid_from", "valid_to", "since", "until", "filing_date", "listed", "delisted", "cutoff"))
    keys = {k for k, p in DISCOVERED if p in ("data_cutoff", "fit_cutoff", "valid_from", "valid_to")}
    assert {"src.ml.prospective:commit", "src.ml.prospective:classify", "src.research.contracts:ModelArtifact.__init__", "src.research.datalayer:BitemporalStore.as_of"} <= keys and keys <= set(PROBES)
    from src.research import contracts as C
    from src.research import datalayer as dl
    s = dl.BitemporalStore()
    s.append("s", "e", "2030-01-01", "2030-01-02", 1.0)
    for bad in (20300101, True, "now", np.int64(20300101)):
        with pytest.raises(dl.DataLayerError):
            s.as_of("s", "e", "2030-06-01", valid_from=bad)
        with pytest.raises(dl.DataLayerError):
            s.as_of("s", "e", "2030-06-01", valid_to=bad)
        with pytest.raises(C.ContractError):
            C.ModelArtifact("a", "k", "1", bad, "h").cutoff_exclusive()


# ------------------------------------------------------------------------------------------------------------------------------ S14 parity: ml.prospective reads times exactly as research.contracts and the shared primitive
@pytest.mark.parametrize("value", ["2030-02-28", "2030-02-28T23:00:00-05:00", pd.Timestamp("2030-02-28 23:00", tz="America/New_York"), np.str_("2030-02-28"), pd.Timestamp("2030-02-28 10:00"), "20300228"], ids=repr)
def test_prospective_contracts_and_the_primitive_read_a_time_identically(value):
    from src.ml import prospective as pr
    from src.research import contracts as C
    from src.utils import timeparse as tp
    assert pr._ts(value) == C.ts(value) == tp.parse_time(value) and pr._ts(value).tzinfo is None


@pytest.mark.parametrize("bad", BAD + [np.bool_(True)], ids=repr)
def test_prospective_and_contracts_refuse_the_same_bad_times(bad):
    from src.ml import prospective as pr
    from src.research import contracts as C
    with pytest.raises(pr.LedgerError):
        pr._ts(bad)
    with pytest.raises(C.ContractError):
        C.ts(bad)


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.21 corporate actions (src/ml/realism.py:124-137)
def test_corporate_action_control_a_string_ex_date():
    from src.ml.realism import CorporateAction
    assert CorporateAction("A", "split", "2030-02-28", {"ratio": 2.0}).ex_date == pd.Timestamp("2030-02-28")


@pytest.mark.parametrize("bad", [20300228, 20300228.0, True, "now", "today"], ids=repr)
def test_corporate_action_refuses_numeric_or_wall_clock_ex_dates(bad):
    from src.ml.realism import CorporateAction
    assert _refuses(lambda: CorporateAction("A", "split", bad, {"ratio": 2.0}))


@pytest.mark.parametrize("payload", [{"ratio": float("nan")}, {"ratio": "2"}, {"ratio": True}, {"ratio": -1.0}, {"ratio": 0.0}], ids=repr)
def test_corporate_action_refuses_an_invalid_split_payload(payload):
    from src.ml.realism import CorporateAction
    assert _refuses(lambda: CorporateAction("A", "split", "2030-01-01", payload))
