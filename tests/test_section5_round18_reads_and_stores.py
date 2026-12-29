"""Round 18: the strict clock-time gate on READS, the DuckDB point-in-time store, conflicting re-commits and the dataset-name validator (new file; nothing older is edited)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl
from tests.test_fund_pitstore import store  # noqa: F401  (fixture)


def test_pitstore_as_of_refuses_a_zone_less_clock_time_and_reads_an_explicit_one(store, tmp_path):
    pytest.importorskip("duckdb")
    from src.fundamentals import pitstore
    pitstore.export(store, tmp_path / "pit")
    pit = pitstore.PitStore(tmp_path / "pit")
    from src.fundamentals.errors import FundamentalsError
    with pytest.raises(FundamentalsError):
        pit.as_of("2023-02-12 10:00")
    with pytest.raises(FundamentalsError):
        pit.as_of(np.datetime64("2023-02", "M"))
    assert len(pit.as_of("2023-02-12T10:00:00Z")) == len(pit.as_of("2023-02-12 10:00", naive_clock="utc")) == len(pit.as_of("2023-02-12"))


def test_dataset_versions_refuses_a_path_like_name(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    df = pd.DataFrame({"a": [1.0]})
    for bad in ("../x", "a/b", ".hidden", "x..y", ""):
        with pytest.raises(dl.DataLayerError):
            v.commit(bad, df)
    with pytest.raises(dl.DataLayerError):
        v.manifest("../x", "0123456789abcdef")


def test_a_recommit_with_the_same_stamp_is_unchanged_and_a_conflicting_one_is_refused(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    df = pd.DataFrame({"a": [1.0, 2.0]})
    first = v.commit("d", df, known_at="2024-01-02T00:00:00Z")
    assert v.commit("d", df, known_at="2024-01-02T00:00:00Z")["version"] == first["version"]
    assert v.commit("d", df, known_at="2024-01-02T00:00:00+00:00")["version"] == first["version"]
    with pytest.raises(dl.DataLayerError):
        v.commit("d", df, known_at="2024-03-01T00:00:00Z")


def test_the_coarse_numpy_unit_is_refused_but_a_tz_aware_series_passes_the_vector_gate():
    from src.utils import timeparse as tp
    for unit in ("Y", "M", "W"):
        with pytest.raises(ValueError):
            tp.refuse_naive_clock_times(np.array(["2020"], dtype=f"datetime64[{unit}]"), "t", ValueError)
    tp.refuse_naive_clock_times(pd.Series(pd.to_datetime(["2020-01-01T10:00:00Z"])), "t", ValueError)
    tp.refuse_naive_clock_times(np.array(["2020-01-01"], dtype="datetime64[D]"), "t", ValueError)


def test_provenance_stamps_with_an_explicit_zone_work_and_a_wrong_order_still_refuses():
    from src.research.contracts import ContractError, Provenance
    p = Provenance(source="simulated", observed_through="2024-01-01T10:00:00Z", available_through="2024-01-01T12:00:00Z")
    assert p.available_through
    with pytest.raises(ContractError):
        Provenance(source="simulated", observed_through="2024-01-01T12:00:00Z", available_through="2024-01-01T10:00:00Z")
    Provenance(source="simulated", observed_through="2024-01-01", available_through="2024-01-02")


def test_concurrent_commits_of_the_same_content_all_succeed_and_agree(tmp_path):
    import threading
    v = dl.DatasetVersions(tmp_path)
    errs, got = [], []

    def work(i):
        try:
            got.append(v.commit("d", pd.DataFrame({"a": [float(i % 3)]}), known_at="2024-01-02T00:00:00Z")["version"])
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(30)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(set(got)) == 3
    assert all(v.verify("d", x)["ok"] for x in set(got))
