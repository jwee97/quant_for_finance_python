"""Count guards of the synthetic generators and study tasks (bad values refused, legitimate calls unchanged)."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation import inference_studies as st

BAD = [True, -1, 0, 1.5, float("nan"), float("inf"), "3", None]
CASES = [(st.ar1, {"n": 50, "rho": 0.5}, ["n"], ["burn"]), (st.garch11, {"n": 50}, ["n"], ["burn"]), (st.arfima0d0, {"n": 50}, ["n", "trunc"], []), (st.regime_switching, {"n": 50}, ["n"], ["burn"]),
         (st.dm_size_task, {"h": 1, "n": 30}, ["h", "n"], []), (st.dm_heavy_tail_task, {"n": 30}, ["n"], []), (st.clark_west_task, {"beta": 0.0}, ["window", "n_forecast"], []),
         (st.gw_task, {"n": 40, "delta": 0.0}, ["n"], []), (st.mcs_task, {"n": 40, "m": 3, "shift": 0.0, "statistic": "T_R", "n_boot": 20}, ["n", "m", "n_boot"], []),
         (st.fdr_task, {}, ["m"], [])]


@pytest.mark.parametrize("fn,base,pos,nonneg", CASES, ids=[c[0].__name__ for c in CASES])
def test_bad_counts_are_refused(fn, base, pos, nonneg):
    for name in pos + nonneg:
        for bad in BAD:
            if name in nonneg and bad == 0:
                continue
            if bad is None:
                continue                                  # None means 'use the default' to the decorator (it only judges GIVEN counts)
            kw = dict(base)
            kw[name] = bad
            with pytest.raises(ValueError):
                fn(np.random.default_rng(0), **kw) if fn.__name__.endswith("_task") else fn(np.random.default_rng(0), **kw)


def test_zero_burn_is_allowed_and_outputs_are_unchanged_for_legitimate_calls():
    x = st.ar1(np.random.default_rng(1), 30, 0.5, burn=0)
    assert len(x) == 30
    a = st.dm_size_task(np.random.default_rng(2), 1, 40)
    b = st.dm_size_task(np.random.default_rng(2), h=1, n=40)
    assert a == b
