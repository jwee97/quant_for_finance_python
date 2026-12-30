"""P29.1.02: enforced purge / embargo in the fair benchmark protocol (opt-in ``purge_embargo``)."""
import numpy as np
import pandas as pd
import pytest

from src.forecast import evaluate as ev
from src.forecast.base import History
from src.forecast.ts_baselines import ARBic


def hist(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    return History(100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01)), pd.bdate_range("2014-01-01", periods=n))


def run(**kw):
    return ev.evaluate_fair(hist(), {"ar": ARBic()}, baselines=ev.default_baselines(), horizon=5, n_origins=12, n_paths=60, refit_days=63, **kw)


def test_overlapping_step_is_refused_when_purge_is_enforced():
    with pytest.raises(ev.ProtocolError, match="purge/embargo enforced"):
        run(step=3, purge_embargo=0)
    with pytest.raises(ev.ProtocolError, match="purge/embargo enforced"):
        run(step=5, purge_embargo=2)


def test_enforced_spacing_gives_disjoint_target_windows_and_is_in_the_identity():
    a = run(step=7, purge_embargo=2)
    assert a["purge_embargo"] == 2 and a["overlapping_targets"] is False
    o = a["origins"]
    h = a["horizon"]
    assert all(o[i + 1] - o[i] >= h + 2 for i in range(len(o) - 1))
    b = run(step=7)
    assert b["purge_embargo"] is None
    assert a["identity"]["hash"] != b["identity"]["hash"]


def test_default_still_accepts_overlap_and_labels_it():
    r = run(step=2)
    assert r["overlapping_targets"] is True and "OVERLAP" in r["overlap_note"]


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
def test_bad_embargo_values_are_refused(bad):
    with pytest.raises(ev.ProtocolError):
        run(step=7, purge_embargo=bad)
