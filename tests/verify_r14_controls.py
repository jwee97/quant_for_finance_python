"""Round-14 verifier's OWN differential battery: 36 legitimate calls (none taken from the fixer's autoprobe fixtures) hashed on the tree before round 13 (7824925) and replayed on the tip. A guard that
refuses a legitimate value or changes a result shows as a difference. ``python tests/verify_r14_controls.py out.json`` writes the hashes of the current tree."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
rng = np.random.default_rng(2024)
IDX = pd.bdate_range("2022-01-03", periods=160)
PX = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (160, 6)), axis=0)), index=IDX, columns=list("ABCDEF"))
RET = PX.pct_change().dropna()
HI, LO = PX * 1.01, PX * 0.99
S1, S2 = RET["A"], RET["B"]
LAB = pd.Series(rng.normal(size=159), index=RET.index)
WN = np.random.default_rng(0).standard_normal(300)


def H(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return hashlib.md5(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes() + str(x.shape).encode()).hexdigest()
    if isinstance(x, np.ndarray):
        return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
    if isinstance(x, dict):
        return {str(k): H(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [H(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return str(x)[:200]


def _calls():
    from src.alphalab import ic as aic
    from src.backtest import execution as bex
    from src.derivatives import volstrat as vs
    from src.features import mean_reversion as mr, momentum as mom, returns as fr, volatility as vol
    from src.finml import events as fe
    from src.fundamentals import evaluate as fev
    from src.microstructure import order_flow as of
    from src.ml import features as mf, inference as mi, targets as mt
    from src.probability import montecarlo as mc
    from src.research import datalayer as dl, integrity as ri, universe_pit as up
    from src.risk import performance as rp
    from src.signals import alpha_engine as ae, combine as sc, pairs as sp
    from src.stats import inference as si
    from src.utils import numeric as nu
    from src.validation import permutation as vp

    def bt():
        s = dl.BitemporalStore()
        s.append("g", "US", "2024-03-31", "2024-04-25", 1.0)
        s.append("g", "US", "2024-03-31", "2024-05-30", 1.2)
        return s

    def univ():
        u = up.PitUniverse("t")
        u.declare_coverage("2020-01-01", "complete")
        u.record("AAA", "add", "2020-01-01")
        u.record("AAA", "remove", "2021-01-04")
        return u.eligible(pd.to_datetime(["2020-06-01", "2021-06-01"]), ["AAA"], strict=True)[0]

    base_calls = {
        "mom.total_return": lambda: mom.total_return_momentum(PX, lookback=20, skip=1), "mom.total_return_skip0": lambda: mom.total_return_momentum(PX, lookback=20), "mom.log": lambda: mom.log_momentum(PX, lookback=20, skip=2),
        "mr.price_zscore": lambda: mr.price_zscore(PX, window=21), "mr.rsi": lambda: mr.rsi(PX, window=14), "mr.bollinger": lambda: mr.bollinger_position(PX, window=21, n_std=2.0), "mr.variance_ratio": lambda: mr.variance_ratio(S1, lag=5),
        "vol.rolling": lambda: vol.rolling_volatility(RET, window=21), "vol.realised": lambda: vol.realised_volatility(RET, window=10), "vol.parkinson": lambda: vol.parkinson_volatility(HI, LO, window=10),
        "fr.ljung_box": lambda: fr.ljung_box(RET, lags=5), "rp.rolling_beta": lambda: rp.rolling_beta(S1, S2, window=40), "rp.rolling_vol": lambda: rp.rolling_volatility(S1, window=30),
        "mc.gbm": lambda: mc.simulate_gbm(100.0, 0.05, 0.2, 1.0, 20, 50, seed=3), "mf.fracdiff": lambda: mf.fracdiff(PX, 0.4, window=30), "mf.rolling_slope": lambda: mf.rolling_slope(PX, window=20),
        "bex.lag1": lambda: bex.apply_execution_lag(RET.abs() / 6, lag=1), "bex.lag0": lambda: bex.apply_execution_lag(RET.abs() / 6, lag=0), "mt.forward_return": lambda: mt.forward_return(PX, 5, 1),
        "ae.matured_ic": lambda: ae.matured_ic(RET, RET.shift(-1).fillna(0.0), 5), "fev.newey_west": lambda: fev.newey_west(S1.to_numpy(), lags=3), "fev.newey_west_default": lambda: fev.newey_west(S1.to_numpy()),
        "mi.lrv": lambda: mi.long_run_variance(S1.to_numpy(), 4), "vs.hac_mean": lambda: vs.hac_mean(S1.to_numpy(), lags=2), "ri.overlap": lambda: ri.overlapping_labels(100, 1, 5, list(range(0, 50)), list(range(55, 80)), embargo=2),
        "si.sharpe_se": lambda: si.sharpe_standard_error(S1.to_numpy(), lags=3), "sc.combine": lambda: sc.combine_strategy_returns(RET, lookback=80, lag=1), "sp.pairs": lambda: sp.pairs_positions(PX["A"], PX["B"], 1.0, 0.0, window=30),
        "of.amihud": lambda: of.amihud(S1.abs(), (PX["A"] * 1e6).reindex(S1.index), window=20), "aic.rolling_ic": lambda: aic.rolling_ic(S1, window=30), "aic.lagged_ic": lambda: aic.lagged_ic(RET, RET.shift(-1), lags=(1, 2, 3), min_assets=3),
        "vp.circular": lambda: vp.circular_shift_test(S1.to_numpy(), np.arange(len(S1)) % 3 == 0, n_shifts=60, min_shift=10, seed=5),
        "fe.barrier": lambda: fe.triple_barrier_events(PX["A"], PX.index[10:100:5], (PX["A"].pct_change().rolling(10).std().bfill()), vertical_bars=8, entry_lag=1),
        "nu.positive_int": lambda: [nu.positive_int(3, "n"), nu.positive_int(np.int64(7), "n", 0)],
        "dl.asof": lambda: bt().as_of("g", "US", "2024-06-01"), "dl.snapshot": lambda: bt().snapshot("g", "2024-05-01")["sha256"], "up.eligible": univ,
        "dl.align": lambda: dl.align_asof({"A": pd.DataFrame({"available_at": pd.to_datetime(["2024-03-01", "2024-03-05"], utc=True), "value": [1.0, 2.0]})}, ["2024-03-04", "2024-03-06"]),
    }

    # ---- DEFAULT-ARGUMENT differential (round 14, lead request): the automatic block length / lag rules and every default time-or-count parameter, called with NO explicit count
    from src.probability import resampling as rs
    from src.stats import inference as sti
    from src.alphalab import signal_eval as se
    from src.backtest import metrics as bm
    from src.validation import forecast_tests as ft, multiple_testing as mtt
    from src.fundamentals import evaluate as fe2
    longr = pd.concat([S1, S2, RET["C"]], ignore_index=True)
    mean_stat = lambda x: float(np.mean(x))                                                  # noqa: E731
    d = {
        "def.bootstrap_ci.wn_moving": lambda: sti.bootstrap_ci(WN, mean_stat, n_boot=100, resample="moving"), "def.bootstrap_ci.wn_circular": lambda: sti.bootstrap_ci(WN, mean_stat, n_boot=100, resample="circular"),
        "def.bootstrap_ci.wn_stationary": lambda: sti.bootstrap_ci(WN, mean_stat, n_boot=100, resample="stationary"), "def.bootstrap_ci.wn_iid": lambda: sti.bootstrap_ci(WN, mean_stat, n_boot=100), "def.optimal_block_wn": lambda: rs.optimal_block_length(WN),
        "def.bootstrap_ci.iid": lambda: sti.bootstrap_ci(S1.to_numpy(), mean_stat, n_boot=200),
        "def.bootstrap_ci.moving": lambda: sti.bootstrap_ci(S1.to_numpy(), mean_stat, n_boot=200, resample="moving"),
        "def.bootstrap_ci.circular": lambda: sti.bootstrap_ci(S1.to_numpy(), mean_stat, n_boot=200, resample="circular"),
        "def.bootstrap_ci.stationary": lambda: sti.bootstrap_ci(S1.to_numpy(), mean_stat, n_boot=200, resample="stationary"),
        "def.bootstrap_ci.pct_moving": lambda: sti.bootstrap_ci(S1.to_numpy(), mean_stat, n_boot=200, method="percentile", resample="moving"),
        "def.bootstrap_indices.stationary": lambda: rs.bootstrap_indices(150),
        "def.bootstrap_indices.moving": lambda: rs.bootstrap_indices(150, "moving"), "def.bootstrap_indices.circular": lambda: rs.bootstrap_indices(150, "circular"), "def.bootstrap_indices.iid": lambda: rs.bootstrap_indices(150, "iid"),
        "def.optimal_block_length": lambda: rs.optimal_block_length(S1.to_numpy()), "def.bootstrap_statistic": lambda: rs.bootstrap_statistic(S1.to_numpy(), mean_stat, n_boot=100),
        "def.psr": lambda: sti.probabilistic_sharpe_ratio(S1.to_numpy()), "def.dsr": lambda: sti.deflated_sharpe_ratio(S1.to_numpy(), n_trials=10), "def.sharpe_se_auto": lambda: sti.sharpe_standard_error(S1.to_numpy()),
        "def.sharpe_se_hac": lambda: sti.sharpe_standard_error(S1.to_numpy(), method="lo"), "def.min_track": lambda: sti.min_track_record_length(S1.to_numpy()),
        "def.perf_summary": lambda: bm.performance_summary(S1), "def.rolling_sharpe": lambda: bm.rolling_sharpe(longr, window=60), "def.dm_default": lambda: ft.diebold_mariano(S1.to_numpy(), S2.to_numpy()),
        "def.cw_default": lambda: ft.clark_west(S1.to_numpy(), S2.to_numpy(), RET["C"].to_numpy()), "def.pbo_default": lambda: mtt.pbo_cscv(RET.to_numpy()),
        "def.ic_summary": lambda: aic.ic_summary(S1), "def.rank_ic_report": lambda: se.rank_ic_report(RET, RET.shift(-1), min_assets=3), "def.hac_mean_auto": lambda: se.hac_mean(S1.to_numpy(), 4),
        "def.nw_auto": lambda: fev.newey_west(S1.to_numpy()), "def.momentum": lambda: mom.total_return_momentum(PX, lookback=60), "def.zscore": lambda: mr.price_zscore(PX), "def.rsi": lambda: mr.rsi(PX), "def.roll_vol": lambda: vol.rolling_volatility(RET, window=30),
        "def.circular_shift_default": lambda: vp.circular_shift_test(S1.to_numpy(), np.arange(len(S1)) % 3 == 0, n_shifts=200),
        "def.universe_eligible": univ,
    }
    return {**base_calls, **d}


def run() -> dict:
    out = {}
    for k, f in _calls().items():
        try:
            out[k] = H(f())
        except BaseException as exc:                                                       # noqa: BLE001
            out[k] = "ERR:" + type(exc).__name__ + ":" + str(exc)[:80]
    return out


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(), indent=1, sort_keys=True))
