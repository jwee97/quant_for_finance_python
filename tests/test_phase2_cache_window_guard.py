"""Bad-value probes for the cache ``window`` parameter (count-guard ratchet): refused as CacheRefusal, legitimate pairs unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiment import cache as cc
from tests.test_phase2_temporal_v2_fixes_r2 import LEDGER, WIN, _art, _k

BAD = [True, False, 5, -1, 0, float("nan"), float("inf"), -float("inf"), np.nan, None, "2020-01-01", b"ab", ("2020-01-01",), ("2020-01-01", "2020-02-01", "2020-03-01"), (True, "2020-01-01"),
       (float("nan"), "2020-01-01"), ("2020-01-01", float("inf")), (None, "2020-01-01"), (1, 2), {"a": 1}]


@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_put_refuses_a_bad_window(bad, tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    if bad is None:
        c.put(_k(1), {"w": 1}, _art({"w": 1}), window=bad)                                        # None is the documented 'not given'
        return
    with pytest.raises(cc.CacheRefusal):
        c.put(_k(1), {"w": 1}, _art({"w": 1}), holdout_ledger=LEDGER, assets=["AAPL"], window=bad)
    with pytest.raises(cc.CacheRefusal):
        c.put(_k(2), {"w": 1}, _art({"w": 1}), window=bad)                                        # also without a ledger
    assert len(c) == 0


@pytest.mark.parametrize("bad", [b for b in BAD if b is not None], ids=repr)
def test_get_refuses_a_bad_window(bad, tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    with pytest.raises(cc.CacheRefusal):
        c.get(_k(1), holdout_ledger=LEDGER, assets=["AAPL"], window=bad)


def test_legitimate_windows_are_unchanged(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    for i, w in enumerate((WIN, list(WIN), (pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-12-31", tz="UTC")))):
        c.put(_k(i), {"w": i}, _art({"w": i}), holdout_ledger=LEDGER, assets=["AAPL"], window=w)
        assert c.get(_k(i), holdout_ledger=LEDGER, assets=["AAPL"], window=w) is not None
    with pytest.raises(cc.CacheRefusal, match="consumed"):
        c.get(_k(0), holdout_ledger=LEDGER, assets=["NVDA"], window=WIN)
