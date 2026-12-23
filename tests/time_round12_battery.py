"""Differential battery of round 12: 56 legitimate calls of the functions changed in rounds 11-12, recorded on the tree before the round (7824925) in time_round12_tip_battery.json. run() replays them on the current tree; the test compares. Synthetic data only."""
import sys, json, hashlib, numpy as np, pandas as pd, tempfile, warnings


def run() -> dict:
    warnings.filterwarnings("ignore")
    out = {}
    def H(x):
        try:
            if isinstance(x, (pd.DataFrame, pd.Series)): return hashlib.md5(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes()).hexdigest()
            if isinstance(x, np.ndarray): return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
            if isinstance(x, dict): return {str(k): H(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)): return [H(v) for v in x]
        except Exception: pass
        return str(x)[:300]
    def R(name, f):
        try: out[name] = H(f())
        except Exception as e: out[name] = "ERR:" + type(e).__name__
    idx = pd.bdate_range("2021-01-04", periods=400)
    rng = np.random.default_rng(1)
    ret = pd.DataFrame(rng.normal(0, .01, (400, 8)), idx, [f"A{i}" for i in range(8)])
    px = 100 * (1 + ret).cumprod()
    from src.finml import cv
    lab = pd.DataFrame({"pos0": np.arange(120), "pos1": np.arange(120) + 4})
    for e in (0, 1, 3): 
        R(f"purged_folds{e}", lambda: cv.purged_folds(lab, 5, e)); R(f"cpcv{e}", lambda: cv.cpcv_event_splits(lab, 6, 2, e))
    from src.ml.horizon_combo import horizon_weights
    ic = pd.Series(rng.normal(.02, .1, 300), idx[:300])
    for l in (0, 1, 5): R(f"hw{l}", lambda: horizon_weights({1: ic, 5: ic}, l, method="ic", window=20, min_dates=5))
    from src.derivatives.validation import walk_forward
    sets = {"a": ret.iloc[:, 0], "b": ret.iloc[:, 1]}
    for e in (0, 1, 5): R(f"dvwf{e}", lambda: walk_forward(sets, 126, 42, e))
    from src.features.returns import log_returns, simple_returns
    for p in (1, 5): R(f"logret{p}", lambda: log_returns(px, p)); R(f"simple{p}", lambda: simple_returns(px, p))
    R("logret_series", lambda: log_returns(px["A0"]))
    from src.fundamentals.transforms import delta, pct_change
    for p in (1, 12): R(f"delta{p}", lambda: delta(px, p)); R(f"pct{p}", lambda: pct_change(px, p))
    from src.stats.panel import fama_macbeth
    for l in (0, 1, 3): R(f"fm{l}", lambda: fama_macbeth(ret, {"f": ret.rolling(5).mean()}, lag=l).gammas)
    from src.equity.alpha_model import marginal_contributions
    for l in (0, 1): R(f"mc{l}", lambda: marginal_contributions({"f": ret.rolling(5).mean()}, ret, lag=l))
    from src.alphalab.combine import walk_forward_combination
    x = pd.DataFrame(rng.normal(size=(500, 12)), pd.bdate_range("2020-01-01", periods=500), columns=list("abcdefghijkl"))
    sigs = {"a": x.shift(1).fillna(0), "b": x * .5 + pd.DataFrame(rng.normal(size=x.shape), x.index, x.columns)}
    for h in (1, 5): R(f"wfc{h}", lambda: walk_forward_combination(sigs, x.shift(-1), horizon=h, methods=("ic",), min_history=100, refit_every=10, min_assets=5)["weights"])
    R("wfc_window", lambda: walk_forward_combination(sigs, x.shift(-1), horizon=1, methods=("ic",), min_history=100, refit_every=10, min_assets=5, window=60)["weights"])
    from src.webapp.alpha_ml_common import compound_forward
    for h in (1, 5): R(f"cf{h}", lambda: compound_forward(ret, h))
    from src.ml.portfolio_alloc import realised_window_returns
    R("rwr", lambda: realised_window_returns(ret, 3, 1))
    from src.distributional.joint import realised_plane
    R("rp", lambda: realised_plane(ret.to_numpy()[:, :2], 100, 20))
    from src.mllab.economics import pit_sigma2
    y = pd.Series(ret.iloc[:, 0].to_numpy(), index=pd.MultiIndex.from_arrays([ret.index, ["a"] * 400]))
    for h in (1, 3): R(f"pit{h}", lambda: pit_sigma2(y, horizon=h))
    from src.ml.intervals import label_frame, eligible_for_fit
    R("lf", lambda: label_frame(idx, np.arange(100), 2, 2)); R("lf_f", lambda: label_frame(idx, np.arange(100), 2.0, 2.0))
    R("eff", lambda: eligible_for_fit(np.arange(30), 1, 3, 20, 2))
    from src.marketdata.schema import normalise_events
    ev = pd.DataFrame({"timestamp": ["2024-03-05 10:00", "2024-03-06 10:00"], "instrument_id": ["X", "X"], "event_type": ["bar", "bar"], "available_at": ["2024-03-05 10:00", "2024-03-06 11:00"], "close": [1., 2.]})
    R("ne", lambda: normalise_events(ev)); R("ne_lag", lambda: normalise_events(ev.drop(columns="available_at"), lag="1h"))
    from src.marketdata.store import PriceSnapshot
    R("ps", lambda: PriceSnapshot("X", "bar", pd.Timestamp("2024-03-05"), pd.Timestamp("2024-03-05"), 1., 1., 1., 1., 1., pd.Timedelta(0)))
    from src.fundamentals.store import PeriodStatement
    R("pst", lambda: PeriodStatement("FY", "2023-12-31", {"a": 1}, filing_date="2024-02-20").__dict__)
    R("pst_bad_text", lambda: PeriodStatement("FY", "2023-12-31", {"a": 1}, filing_date="not a date").__dict__)
    from src.fundamentals import pit
    periods = pd.DataFrame({"period_end": pd.to_datetime(["2022-12-31", "2023-12-31"]), "filing_date": pd.to_datetime(["2023-02-20", "2024-02-20"]), "accepted_date": pd.to_datetime(["2023-02-21", pd.NaT]), "publication_date": [pd.NaT, pd.NaT], "pit_quality": ["ok", "ok"], "fiscal_period": ["FY", "FY"]})
    R("avail", lambda: pit.availability(periods, pit.PitSettings()))
    from src.research import pipeline as pl
    def prun():
        r = pl.PipelineRun("r1", pd.Timestamp("2024-03-01")); r.add("data", "d1", pd.Timestamp("2024-02-01"), content={"a": 1}); r.add("features", "f1", pd.Timestamp("2024-02-20"), parents=("d1",), content={"f": 1}); return r.problems(), r.digest() if hasattr(r, "digest") else None
    R("pipe", prun)
    from src.research.datalayer import DatasetVersions
    def dv():
        d = DatasetVersions(tempfile.mkdtemp()); m1 = d.commit("d", pd.DataFrame({"a": [1., 2, 3]}), known_at="2024-03-01"); m2 = d.commit("d", pd.DataFrame({"a": [1., 2, 3, 4]}), parent=m1["version"], known_at="2024-03-10")
        return m1["version"], m2["version"], d.verify("d", m2["version"])["ok"], [l["version"] for l in d.lineage("d", m2["version"])], d.load("d", m2["version"])
    R("dv", dv)
    from src.ml.realism import Listing, Membership
    T = pd.Timestamp
    def mem():
        m = Membership([Listing("X1", "ZZZ", T("2020-01-01"), T("2021-01-01")), Listing("X2", "ZZZ", T("2021-01-01")), Listing("X3", "YYY", T("2020-01-01"))], "complete")
        return m.security_of("ZZZ", "2020-06-01"), m.security_of("ZZZ", "2021-06-01"), m.ticker_of("X3", "2022-01-01"), m.member("X3", "2022-01-01")
    R("mem", mem)
    from src.ml.prospective import commit
    from src.ml import registry as rg
    from src.alphalab import lifecycle as lc
    def ledger():
        reg = rg.Registry(tempfile.mkdtemp()); dec = idx[200]; now = (T(dec) + pd.Timedelta(hours=20)).timestamp()
        kw = dict(universe_version="u", forecasts={f"A{i}": float(i) for i in range(8)}, data_cutoff=dec, fit_cutoff=dec, model_created=dec - pd.Timedelta(days=3), label_start=dec + pd.offsets.BDay(1), actor="t", now=now)
        c = commit(reg, strategy_version="sv", decision_ts=dec, horizon=5, **kw)
        return c["classification"] if "classification" in c else sorted(c), lc.settle_from_prices(reg, c["commitment_id"], dec, 5, px.iloc[:260], now=now)["status"]
    R("ledger", ledger)
    from src.ml.sessions import release_instant, decision_instants
    import datetime as dt
    R("ri", lambda: release_instant(idx[:10], dt.time(8, 30), "America/New_York")); R("di", lambda: decision_instants("us_equity", idx[:10]))
    from src.ml.splitters import walk_forward_splits
    R("wfs", lambda: [(s.train.tolist(), s.test.tolist()) for s in walk_forward_splits(300, 150, 30, 5)])
    from src.ml.calibration import walk_forward_calibrate
    p = pd.Series(rng.uniform(.2, .8, 300), idx[:300]); yy = pd.Series((rng.uniform(size=300) > .5).astype(float), idx[:300]); le = pd.Series(idx[np.minimum(np.arange(300) + 5, 299)], idx[:300])
    R("wfcal", lambda: walk_forward_calibrate(p, yy, le, [idx[250], idx[280]], min_calibration=50))
    from src.alphalab.registry import SignalRegistry
    def sreg():
        r = SignalRegistry(tempfile.mkdtemp()); r.register("s", ret.iloc[:60]); return r.as_of("s", "2021-03-01")
    R("sreg", sreg)
    from src.ml.targets import triple_barrier, forward_return
    R("tb", lambda: triple_barrier(px, ret, 5, 1)); R("fr", lambda: forward_return(px, 5, 1))
    from src.derivatives.synthetic import generate_market
    R("gm", lambda: generate_market(n_days=30, every=2).chains if hasattr(generate_market(n_days=3), "chains") else 1)

    return out
