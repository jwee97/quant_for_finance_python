"""Round-12 fixes: availability not before observation, negative counts at the callables round 11 did not decorate, the prospective ledger horizon, the dataset-version seal and ancestry, a stored
development end for the feature diagnostic, the widened AST guard, and a differential check that legitimate calls give what they gave before the round."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.numeric import checked_counts

HERE = Path(__file__).parent


def test_the_differential_battery_matches_the_tree_before_the_round():
    from tests.time_round12_battery import run
    recorded = json.loads((HERE / "time_round12_tip_battery.json").read_text())
    now = json.loads(json.dumps(run(), default=str, sort_keys=True))
    assert len(now) >= 56
    assert {k: v for k, v in now.items() if v != recorded.get(k)} == {}, "a legitimate call gives a different result than before the round"
    assert not [k for k, v in now.items() if str(v).startswith("ERR")], "a battery call raised"


def test_checked_counts_judges_every_element_of_a_per_row_count():
    @checked_counts(non_negative=("h",), whole=("h",))
    def f(h):
        return h
    assert list(f(np.array([1, 2, 3]))) == [1, 2, 3]
    with pytest.raises(ValueError):
        f(np.array([1, -2, 3]))
    with pytest.raises(ValueError):
        f([1, 2.5])


def test_an_event_available_before_it_happened_is_refused_and_an_equal_time_is_not():
    from src.marketdata.schema import normalise_events
    base = {"timestamp": ["2024-03-05 10:00"], "instrument_id": ["X"], "event_type": ["bar"], "close": [1.0]}
    normalise_events(pd.DataFrame({**base, "available_at": ["2024-03-05 10:00"]}))
    normalise_events(pd.DataFrame({**base, "available_at": ["2024-03-05 10:00:01"]}))
    with pytest.raises(ValueError, match="before their timestamp"):
        normalise_events(pd.DataFrame({**base, "available_at": ["2024-03-05 09:59"]}))


def test_a_period_statement_cannot_be_public_before_its_period_ends_and_pit_treats_such_a_date_as_unknown():
    from src.fundamentals import pit
    from src.fundamentals.store import PeriodStatement
    PeriodStatement("FY", "2023-12-31", {"a": 1}, filing_date="2024-02-20")
    PeriodStatement("FY", "2023-12-31", {"a": 1}, filing_date="not a date")                 # unreadable stays unknown, as before
    for field in ("filing_date", "accepted_date", "publication_date"):
        with pytest.raises(ValueError, match="before the period end"):
            PeriodStatement("FY", "2023-12-31", {"a": 1}, **{field: "2022-01-01"})
    with pytest.raises(ValueError):
        PeriodStatement("FY", "2023-12-31", {"a": 1}, period_start="2024-06-01")
    periods = pd.DataFrame({"period_end": pd.to_datetime(["2023-12-31"]), "filing_date": pd.to_datetime(["2022-01-01"]), "accepted_date": [pd.NaT], "publication_date": pd.to_datetime(["2024-03-01"]),
                            "pit_quality": ["ok"], "fiscal_period": ["FY"]})
    avail, estimated = pit.availability(periods, pit.PitSettings())
    assert avail.iloc[0] >= pd.Timestamp("2024-03-01") and not bool(estimated.iloc[0])      # the bad filing date is ignored; the good publication date is used


def test_a_settlement_must_match_the_committed_horizon_and_decision(tmp_path):
    from src.alphalab import lifecycle as lc
    from src.ml import prospective as pr, registry as rg
    idx = pd.bdate_range("2021-01-04", periods=300)
    px = pd.DataFrame(100 + np.arange(300.0)[:, None] + np.arange(4), idx, list("ABCD"))
    dec = idx[100]
    now = (dec + pd.Timedelta(hours=20)).timestamp()
    reg = rg.Registry(tmp_path / "ml")
    c = pr.commit(reg, strategy_version="sv", decision_ts=dec, universe_version="u", horizon=5, forecasts={k: float(i) for i, k in enumerate("ABCD")}, data_cutoff=dec, fit_cutoff=dec,
                  model_created=dec - pd.Timedelta(days=3), label_start=dec + pd.offsets.BDay(1), actor="t", now=now)
    with pytest.raises(ValueError, match="commitment was written for horizon 5"):
        lc.settle_from_prices(reg, c["commitment_id"], dec, 1, px, now=now)
    with pytest.raises(ValueError, match="decision"):
        lc.settle_from_prices(reg, c["commitment_id"], idx[101], 5, px, now=now)
    assert lc.settle_from_prices(reg, c["commitment_id"], dec, 5, px, now=now)["status"] == "settled"


def test_a_dataset_version_is_sealed_verified_with_its_ancestry_and_not_known_before_its_parent(tmp_path):
    from src.research.datalayer import DatasetVersions
    dv = DatasetVersions(tmp_path / "dv")
    m1 = dv.commit("d", pd.DataFrame({"a": [1.0, 2, 3]}), known_at="2024-03-01")
    m2 = dv.commit("d", pd.DataFrame({"a": [1.0, 2, 3, 4]}), parent=m1["version"], known_at="2024-03-10")
    assert "manifest_sha256" in m2 and dv.verify("d", m2["version"]) == {"ok": True, "problems": []}
    with pytest.raises(Exception, match="before the version it derives from"):
        dv.commit("d", pd.DataFrame({"a": [9.0]}), parent=m2["version"], known_at="2024-03-02")
    # an old manifest (written before the seal) still verifies and says so
    mp = tmp_path / "dv" / "d" / m1["version"] / "manifest.json"
    os.chmod(mp, 0o644)
    old = json.loads(mp.read_text())
    old.pop("manifest_sha256")
    mp.write_text(json.dumps(old))
    assert dv.verify("d", m1["version"])["ok"] and dv.verify("d", m1["version"]).get("unsealed") is True


def test_the_declared_development_end_can_only_move_earlier():
    from src.ml.datasets import declare_development_end

    class Ds:
        meta: dict = {}
    ds = Ds()
    ds.meta = {}
    assert declare_development_end(ds, "2030-06-30") == pd.Timestamp("2030-06-30")
    assert declare_development_end(ds, "2030-09-30") == pd.Timestamp("2030-06-30")        # a later declaration does not widen
    assert declare_development_end(ds, "2030-03-31") == pd.Timestamp("2030-03-31")
    assert ds.meta["development_end"] == "2030-03-31"
    with pytest.raises(ValueError):
        declare_development_end(ds, pd.NaT)


def test_a_pipeline_run_keeps_its_decision_time_and_mode():
    from src.research import pipeline as pl
    run = pl.PipelineRun("r1", pd.Timestamp("2024-03-01"), mode="batch")
    run.add("data", "d1", pd.Timestamp("2024-02-01"), content={"a": 1})
    for attr, value in (("decision_time", pd.Timestamp("2030-01-01")), ("mode", "streaming"), ("run_id", "r2")):
        with pytest.raises(AttributeError):
            setattr(run, attr, value)
    assert run.decision_time == pd.Timestamp("2024-03-01") and "d1" in run.records


def test_a_ticker_or_security_cannot_mean_two_things_on_one_day_and_adjacent_listings_are_fine():
    from src.ml.realism import Listing, Membership
    T = pd.Timestamp
    Membership([Listing("X1", "ZZZ", T("2020-01-01"), T("2021-01-01")), Listing("X2", "ZZZ", T("2021-01-01"))], "complete")           # a reused ticker, no overlap
    Membership([Listing("X1", "ZZZ", T("2020-01-01"), T("2021-01-01")), Listing("X1", "YYY", T("2021-01-01"))], "complete")           # a renamed security
    with pytest.raises(ValueError, match="holds both tickers"):
        Membership([Listing("X1", "ZZZ", T("2020-01-01")), Listing("X1", "YYY", T("2021-01-01"))], "complete")


def test_the_guard_accepts_the_checked_forms_of_each_new_rule():
    from tests.test_time_parse_guard import _hits
    clean = [
        "def f(dates, d):\n    i = int(dates.get_indexer([d], method='pad')[0])\n    if i < 0:\n        raise ValueError('early')\n    return dates[i]\n",
        "import numpy as np\ndef f(dates, d):\n    i = np.searchsorted(dates, d, side='right') - 1\n    i = max(i, 0)\n    return dates[i]\n",
        "def f(x, n):\n    if n < 1:\n        raise ValueError('n')\n    return x.shift(-n)\n",
        "def forward_return(x, n):\n    return x.shift(-n)\n",
        "def f(a, b):\n    return b.reindex(a.index, method='ffill')\n",
        "import pandas as pd\ndef f(a, b):\n    return pd.merge_asof(a, b, on='t', direction='backward')\n",
        "from src.utils.timeparse import parse_time\ndef f(rows):\n    return max(parse_time(r['filing_date']) for r in rows)\n",
    ]
    for src in clean:
        assert not _hits(src), src
