"""The time-parse guard allowlist names exactly these eight reviewed call sites. A ninth (or a removal) fails here and needs a reviewed edit of this file."""
from __future__ import annotations

from tests.test_time_parse_guard import ROOT, _allowed

EXACT = {
    "src/data/health.py::_times::pd.Series(out, dtype='datetime64[ns]')",
    "src/fundamentals/providers/simulated.py::SimulatedWorld._calendar::np.empty((n, y, 4), dtype='datetime64[D]')",
    "src/fundamentals/providers/simulated.py::SimulatedWorld._calendar::np.empty((n, y), dtype='datetime64[D]')",
    "src/marketdata/schema.py::_to_ns::out.astype('datetime64[ns]')",
    "src/marketdata/store.py::PointInTimeStore.history::obs.astype('datetime64[ns]')",
}
EXACT_PREFIXES = [
    "src/fundamentals/pit.py::PeriodTables.prior_positions::pd.merge_asof(",
    "src/strategies/factor_timing.py::announcement_events::spike.rolling(",
    "src/forecast/causality.py::LeakyCentredSmoother.predict::col.rolling(",
]


def test_the_allowlist_is_exactly_the_eight_named_entries_each_with_a_reason():
    allowed = _allowed()
    keys = set(allowed)
    assert len(keys) == 8, sorted(keys)
    assert EXACT <= keys, sorted(EXACT - keys)
    rest = sorted(keys - EXACT)
    assert len(rest) == 3 and all(any(k.startswith(p) for p in EXACT_PREFIXES) for k in rest) and all(any(k.startswith(p) for k in rest) for p in EXACT_PREFIXES), rest
    for key, reason in allowed.items():
        assert len(reason) >= 60 and (ROOT / key.split("::")[0]).exists(), key
