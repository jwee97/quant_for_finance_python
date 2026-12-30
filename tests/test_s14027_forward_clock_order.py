"""RETIRED-premise replacements (S14.0.27 round 8 fixer).
(1) Four forward-equity tests committed a fit cutoff AFTER the model's creation: the round-18 prospective-order rule (commit 8eac5c1) classifies that as a replay. The original bodies run unchanged under a wrapper that sets the
model creation to the fit cutoff when the declared one precedes it; a separate test shows the old shape is a replay.
(2) The research-adapter test passed a zone-less clock time as ``as_of``: the round-19 clock gate (commit 97cac13) refuses it. The body is repeated with an explicit UTC zone, and a test shows the zone-less form is refused.
(3) The round-5 test of an edited sealed record asserted the documented limit that a record whose seal was stripped reads ``not_applicable`` even for a child of an unvalidated parent. R8-2 closed that (the lineage is read from the registry)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as pr
from src.research import adapters as ad, contracts as C
from tests.test_verify_s14027_r5_surfaces import _log, _st, isolated, reg as sreg  # noqa: F401
from tests.test_ml_forward_equity import reg  # noqa: F401


@pytest.fixture
def valid_model_timeline(monkeypatch):
    real = pr.commit

    def commit(*a, fit_cutoff=None, model_created=None, **k):
        if fit_cutoff is not None and model_created is not None and pd.Timestamp(fit_cutoff) > pd.Timestamp(model_created):
            model_created = fit_cutoff
        return real(*a, fit_cutoff=fit_cutoff, model_created=model_created, **k)

    monkeypatch.setattr(pr, "commit", commit)


@pytest.mark.parametrize("name", ["test_the_equity_is_built_from_committed_holdings_and_matches_a_hand_worked_daily_path", "test_staggered_overlapping_forecasts_make_one_book_per_decision_and_not_five_portfolios",
                                  "test_replays_have_a_separate_stream_and_do_not_enter_the_prospective_equity"])
def test_forward_equity_bodies_with_a_valid_model_timeline(name, reg, valid_model_timeline):
    from tests import test_ml_forward_equity as m
    getattr(m, name)(reg)


def test_the_forecast_horizon_does_not_change_the_equity_with_a_valid_model_timeline(reg, tmp_path, valid_model_timeline):
    from tests import test_ml_forward_equity as m
    m.test_the_forecast_horizon_does_not_change_the_equity(reg, tmp_path)


def test_the_old_forward_equity_shape_is_a_replay_under_the_ordering_rule():
    d = pd.Timestamp("2024-03-01")
    assert pr.classify(d + pd.Timedelta(hours=20), d, d + pd.offsets.BDay(1), d, d - pd.Timedelta(days=20), d - pd.Timedelta(days=40))[0] == "replay"


def test_signals_become_forecasts_with_horizon_provenance_and_uncertainty_status_with_an_aware_as_of():
    from tests.test_research_adapters import NOTES, round_trip
    panel = pd.DataFrame(np.random.default_rng(0).standard_normal((50, 4)), index=pd.bdate_range("2021-01-04", periods=50), columns=list("ABCD"))
    prov = C.Provenance(source="simulated", label="signal")
    stamp = lambda t: pd.Timestamp(t).tz_localize("UTC")   # noqa: E731
    early = ad.forecasts_from_panel(panel, stamp(panel.index[10] + pd.Timedelta(hours=5)), 5, "sig-v1", prov, assumptions=NOTES)
    assert all(f.value == panel.iloc[10][f.asset] for f in early)
    for f in early:
        round_trip(f)
    with pytest.raises(C.ContractError):
        ad.forecasts_from_panel(panel, panel.index[10] + pd.Timedelta(hours=5), 5, "sig-v1", prov, assumptions=NOTES)       # the zone-less clock time is refused


def test_a_stripped_seal_on_a_child_of_an_unvalidated_parent_still_reads_unvalidated(sreg, monkeypatch):
    from src.ml.registry import seal_ok

    _log(sreg, "f", "ridge", "enforce", monkeypatch, parent_id="lstm_unval")
    p = Path(sreg.get_experiment("f")["artifact_dir"]) / "benchmark_status.json"
    rec = json.loads(p.read_text())
    assert seal_ok("f", rec) is True and _st(sreg, "f") == "unvalidated"
    forged = {**rec, "validation_status": None, "inherited_status": "benchmark_passed"}
    p.write_text(json.dumps(forged))
    assert seal_ok("f", forged) is False and _st(sreg, "f") == "unvalidated"
    del forged["seal"]
    p.write_text(json.dumps(forged))
    assert seal_ok("f", forged) is None and _st(sreg, "f") == "unvalidated"                    # R8-2: the lineage is in the registry row, not only in the file
