"""Independent verification, S05.1.03 / S05.1.05 / S05.1.07, round 12 (verifier; not the implementer).

Round 11 closed look-ahead through count-like parameters (lag, embargo, horizon, skip, latency) at about 90 callables. This file attacks the callables the round-11 probe did not reach (seeded sample of the
1,042 skipped callables, seed 20261223, plus every callable whose name matches label|target|forward|embargo|purge|lag|shift|horizon|latency|release|vintage|asof|known|available|decision) and the ORDERING of
record fields. The pins are strict xfail: each documents a defect that is open at the tip; a fix turns a pin into XPASS = failure, so the pin has to be removed with the fix. The CONTROLS (unmarked) pass
today and show the attack harness is not trivially failing. Every defect test is written as "refuses the value OR leaks nothing", so a fix by refusal and a fix by correct semantics both pass.
Check the pins with `pytest --runxfail`: each must fail for the reason in its mark and nothing else in the file may fail. Synthetic data only; the protected NVDA/MU segment is never touched.
"""

import numpy as np
import pandas as pd
import pytest

XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
REFUSAL = (ValueError, TypeError)
SEED = 20261223
T = pd.Timestamp


def _data(n=400, k=8, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    ret = pd.DataFrame(rng.normal(0, 0.01, (n, k)), idx, [f"A{i}" for i in range(k)])
    return idx, ret


def _depends_on_later_rows(fn, cut=300, factor=3.0):
    """True when an output row BEFORE ``cut`` changes when the input rows from ``cut`` on are rescaled: the output at an earlier date reads a later date."""
    idx, ret = _data()
    base = fn(ret.copy())
    later = ret.copy()
    later.iloc[cut:] *= factor
    alt = fn(later)
    a, b = base.loc[base.index < idx[cut]], alt.loc[alt.index < idx[cut]]
    return not np.allclose(a.fillna(-9).to_numpy(float), b.fillna(-9).to_numpy(float))


# ============================================================================================ controls (pass today)
def test_control_the_leak_probe_is_quiet_for_a_causal_feature_and_loud_for_a_forward_one():
    from src.features.returns import log_returns
    assert not _depends_on_later_rows(lambda r: log_returns(100 * (1 + r).cumprod(), periods=1))
    assert _depends_on_later_rows(lambda r: r.shift(-1))


def test_control_finml_purge_with_a_zero_embargo_leaves_no_overlap():
    from src.finml import cv
    lab = pd.DataFrame({"pos0": np.arange(120), "pos1": np.arange(120) + 4})
    assert all(cv.leakage_check(lab, tr, te) for tr, te in cv.purged_folds(lab, 5, 0))


def test_control_horizon_weights_with_a_zero_lag_do_not_see_the_future():
    from src.ml.horizon_combo import horizon_weights
    ic = pd.Series(np.r_[np.zeros(150), np.ones(150)], pd.bdate_range("2021-01-04", periods=300))
    w = horizon_weights({1: ic, 5: ic}, 0, method="ic", window=20, min_dates=5)
    assert float(w.loc[ic.index[145], 1]) == 0.0


# ============================================================================================ A. look-ahead through count-like parameters
@pytest.mark.parametrize("fn", ["purged_folds", "cpcv_event_splits"])
def test_finml_cv_refuses_a_negative_embargo_or_still_purges_overlapping_labels(fn):
    from src.finml import cv
    lab = pd.DataFrame({"pos0": np.arange(120), "pos1": np.arange(120) + 4})
    try:
        out = cv.purged_folds(lab, 5, -3) if fn == "purged_folds" else cv.cpcv_event_splits(lab, 6, 2, -3)
    except REFUSAL:
        return
    pairs = [(tr, te) for tr, te in out] if fn == "purged_folds" else [(d["train"], d["test"]) for d in out]
    assert all(cv.leakage_check(lab, tr, te) for tr, te in pairs), "a negative embargo kept training labels that overlap the test labels"


def test_horizon_weights_refuses_a_negative_lag_or_does_not_read_future_ic():
    from src.ml.horizon_combo import horizon_weights
    ic = pd.Series(np.r_[np.zeros(150), np.ones(150)], pd.bdate_range("2021-01-04", periods=300))
    try:
        w = horizon_weights({1: ic, 5: ic}, -10, method="ic", window=20, min_dates=5)
    except REFUSAL:
        return
    assert float(w.loc[ic.index[145], 1]) == 0.0


def test_derivatives_walk_forward_refuses_a_negative_embargo_or_keeps_test_after_train():
    from src.derivatives.validation import walk_forward
    idx, ret = _data()
    sets = {"a": ret.iloc[:, 0], "b": ret.iloc[:, 1]}
    try:
        out = walk_forward(sets, 126, 42, -5)
    except REFUSAL:
        return
    for f in out["folds"]:
        assert pd.Timestamp(f["test"][0]) > pd.Timestamp(f["train"][1]), f"test {f['test']} starts inside train {f['train']}"


@pytest.mark.parametrize("which", ["log_returns", "simple_returns", "delta", "pct_change"])
def test_feature_builders_refuse_a_negative_periods_or_do_not_read_later_rows(which):
    from src.features import returns as fr
    from src.fundamentals import transforms as tr

    def build(r):
        px = 100 * (1 + r).cumprod()
        return {"log_returns": lambda: fr.log_returns(px, periods=-1), "simple_returns": lambda: fr.simple_returns(px, periods=-1),
                "delta": lambda: tr.delta(r, -1), "pct_change": lambda: tr.pct_change(1 + r, -1)}[which]()
    try:
        build(_data()[1])
    except REFUSAL:
        return
    assert not _depends_on_later_rows(build), f"{which}(periods=-1) at an earlier date reads a later date"


@pytest.mark.parametrize("which", ["fama_macbeth", "marginal_contributions"])
def test_fama_macbeth_family_refuses_a_negative_lag_or_does_not_read_later_rows(which):
    from src.equity.alpha_model import marginal_contributions
    from src.stats.panel import fama_macbeth

    idx, ret = _data()
    if which == "fama_macbeth":
        def build(r):
            return fama_macbeth(r, {"f": r.rolling(5).mean()}, lag=-1).gammas
        try:
            build(ret)
        except REFUSAL:
            return
        assert not _depends_on_later_rows(build)
    else:
        try:
            marginal_contributions({"f": ret.rolling(5).mean()}, ret, lag=-3)
        except REFUSAL:
            return
        pytest.fail("marginal_contributions accepted lag=-3: the factor of date t is matched to the returns of dates BEFORE t")


def test_pit_sigma2_refuses_a_negative_horizon_or_is_causal():
    from src.mllab.economics import pit_sigma2
    idx, ret = _data()

    def build(r):
        y = pd.Series(r.iloc[:, 0].to_numpy(), index=pd.MultiIndex.from_arrays([r.index, ["a"] * len(r)]))
        return pit_sigma2(y, horizon=-3).droplevel(1)
    try:
        build(ret)
    except REFUSAL:
        return
    assert not _depends_on_later_rows(build)


def test_walk_forward_combination_refuses_a_negative_horizon_or_uses_only_settled_ic():
    from src.alphalab.combine import walk_forward_combination
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame(rng.normal(size=(500, 12)), pd.bdate_range("2020-01-01", periods=500), columns=list("abcdefghijkl"))
    sigs = {"a": x.shift(1).fillna(0), "b": x * 0.5 + pd.DataFrame(rng.normal(size=x.shape), x.index, x.columns)}
    fwd = x.shift(-1)
    flipped = fwd.copy()
    flipped.iloc[300:] *= -1.0
    kw = dict(horizon=-30, methods=("ic",), min_history=100, refit_every=10, min_assets=5)
    try:
        a = walk_forward_combination(sigs, fwd, **kw)["weights"]
        b = walk_forward_combination(sigs, flipped, **kw)["weights"]
    except REFUSAL:
        return
    a, b = (a["ic"] if isinstance(a, dict) else a), (b["ic"] if isinstance(b, dict) else b)
    early = a.index < x.index[300]
    assert np.allclose(a[early].fillna(0).to_numpy(float), b[early].fillna(0).to_numpy(float)), "weights before row 300 read outcomes after row 300"


@pytest.mark.parametrize("which", ["compound_forward", "realised_window_returns", "realised_plane"])
def test_forward_window_builders_refuse_a_non_positive_horizon(which):
    from src.distributional.joint import realised_plane
    from src.ml.portfolio_alloc import realised_window_returns
    from src.webapp.alpha_ml_common import compound_forward
    idx, ret = _data()
    call = {"compound_forward": lambda: compound_forward(ret, -1), "realised_window_returns": lambda: realised_window_returns(ret, -3, 1),
            "realised_plane": lambda: realised_plane(ret.to_numpy()[:, :2], 100, -1)}[which]
    with pytest.raises(REFUSAL):
        call()


# ============================================================================================ B. the prospective ledger
def _ledger(tmp_path):
    from src.ml import registry as rg
    idx, ret = _data()
    dec = idx[200]
    now = (T(dec) + pd.Timedelta(hours=20)).timestamp()
    f = {f"A{i}": float(i) for i in range(8)}
    kw = dict(universe_version="u", forecasts=f, data_cutoff=dec, fit_cutoff=dec, model_created=dec - pd.Timedelta(days=3), label_start=dec + pd.offsets.BDay(1), actor="t", now=now)
    return rg.Registry(tmp_path / "ml"), dec, now, kw, 100 * (1 + ret).cumprod()


@pytest.mark.parametrize("horizon", [-5, 0, True])
def test_ledger_commit_refuses_a_non_positive_or_boolean_horizon(tmp_path, horizon):
    from src.ml import prospective as pr
    reg, dec, now, kw, px = _ledger(tmp_path)
    with pytest.raises(REFUSAL):
        pr.commit(reg, strategy_version=f"sv-{horizon}", decision_ts=dec, horizon=horizon, **kw)


@pytest.mark.parametrize("horizon", [-1, 0])
def test_settle_from_prices_refuses_a_non_positive_horizon(tmp_path, horizon):
    from src.alphalab import lifecycle as lc
    from src.ml import prospective as pr
    reg, dec, now, kw, px = _ledger(tmp_path)
    ok = pr.commit(reg, strategy_version="sv-ok", decision_ts=dec, horizon=5, **kw)
    with pytest.raises(REFUSAL):
        lc.settle_from_prices(reg, ok["commitment_id"], dec, horizon, px.iloc[:201], now=now)


# ============================================================================================ C. holdout guard
@pytest.fixture(scope="module")
def _dev(tmp_path_factory):
    from src.ml import experiments as xe, registry as rg
    from tests.ml_helpers import make_bundle
    from tests.test_ml_holdout_controls import BASE
    reg = rg.Registry(tmp_path_factory.mktemp("ml12") / "ml")
    return xe.run_experiment(BASE, bundle=make_bundle(6, 1300, seed=21, alpha=1.0), registry=reg, explain=False, robustness=False, stop_after="validation")


def test_feature_ic_refuses_a_cut_inside_the_reserved_segments(_dev):
    from src.ml import explainability as xp, research_controls as rc
    last = _dev.dataset.Y[_dev.dataset.target].unstack("asset").index.max()
    seg = _dev.report["segments"]["plan"]
    assert T(seg["test"]["start"]) < last - pd.Timedelta(days=10), "fixture: the cut must sit inside the reserved segments"
    with pytest.raises(rc.HoldoutAccessError):
        xp.feature_ic(_dev.dataset, until=last - pd.Timedelta(days=10))


# ============================================================================================ D. ordering of record fields (provenance, availability)
def test_normalise_events_refuses_availability_before_observation():
    from src.marketdata.schema import normalise_events
    frame = pd.DataFrame({"timestamp": ["2024-03-05 10:00"], "instrument_id": ["X"], "event_type": ["bar"], "available_at": ["2024-03-01 10:00"], "close": [1.0]})
    try:
        out = normalise_events(frame)
    except REFUSAL:
        return
    assert (out["available_at"] >= out["timestamp"]).all(), "an event is available before it was observed"


def test_price_snapshot_refuses_availability_before_observation():
    from src.marketdata.store import PriceSnapshot
    with pytest.raises(REFUSAL):
        PriceSnapshot("X", "bar", T("2024-03-05"), T("2024-03-01"), 1.0, 1.0, 1.0, 1.0, 1.0, pd.Timedelta(0))


def test_period_statement_refuses_a_filing_date_before_its_period_ends():
    from src.fundamentals.store import PeriodStatement
    with pytest.raises(REFUSAL):
        PeriodStatement("FY", "2023-12-31", {"a": 1}, filing_date="2022-01-01")


def test_pit_availability_is_never_before_the_period_end():
    from src.fundamentals import pit
    periods = pd.DataFrame({"period_end": [T("2023-12-31")], "filing_date": [T("2022-01-01")], "accepted_date": [pd.NaT], "publication_date": [pd.NaT], "pit_quality": ["ok"], "fiscal_period": ["FY"]})
    try:
        avail, _ = pit.availability(periods, pit.PitSettings())
    except REFUSAL:
        return
    assert avail.iloc[0] >= T("2023-12-31")


def test_pipeline_run_does_not_let_a_reassigned_decision_time_hide_look_ahead():
    from src.research import pipeline as pl
    run = pl.PipelineRun("r1", T("2024-03-01"), mode="batch")
    run.add("data", "d1", T("2024-02-01"), content={"a": 1})
    run.add("features", "f1", T("2024-03-05"), parents=("d1",), content={"f": 1})
    assert run.problems()
    try:
        run.decision_time = T("2030-01-01")
    except (AttributeError, *REFUSAL):
        return
    assert run.problems(), "reassigning decision_time erased the look-ahead finding"


def _versions(tmp_path):
    from src.research.datalayer import DatasetVersions
    dv = DatasetVersions(tmp_path / "dv")
    m1 = dv.commit("d", pd.DataFrame({"a": [1.0, 2, 3]}), known_at="2024-03-01")
    m2 = dv.commit("d", pd.DataFrame({"a": [1.0, 2, 3, 4]}), parent=m1["version"], known_at="2024-03-10")
    return dv, m1, m2


def test_dataset_version_verification_covers_the_whole_ancestry(tmp_path):
    import os
    dv, m1, m2 = _versions(tmp_path)
    data = tmp_path / "dv" / "d" / m1["version"] / "data.parquet"
    os.chmod(data, 0o644)
    pd.DataFrame({"a": [9.0, 9, 9]}).to_parquet(data)
    assert not dv.verify("d", m1["version"])["ok"]
    assert not dv.verify("d", m2["version"])["ok"], "a child verifies although its parent was tampered with"


def test_a_rewritten_known_at_in_a_manifest_is_detected(tmp_path):
    import json
    import os
    dv, m1, m2 = _versions(tmp_path)
    mp = tmp_path / "dv" / "d" / m2["version"] / "manifest.json"
    os.chmod(mp, 0o644)
    manifest = json.loads(mp.read_text())
    manifest["known_at"] = "2020-01-01T00:00:00"
    mp.write_text(json.dumps(manifest))
    assert not dv.verify("d", m2["version"])["ok"], "known_at was rewritten and nothing noticed"


def test_a_child_dataset_version_cannot_be_known_before_its_parent(tmp_path):
    from src.research.datalayer import DatasetVersions
    dv = DatasetVersions(tmp_path / "dv2")
    parent = dv.commit("e", pd.DataFrame({"a": [1.0, 2, 3]}), known_at="2024-03-10")
    with pytest.raises(REFUSAL):
        dv.commit("e", pd.DataFrame({"a": [1.0, 2, 3, 4]}), parent=parent["version"], known_at="2024-01-01")


# ============================================================================================ E. universe membership (S05.1.07)
def test_membership_refuses_a_ticker_that_means_two_securities_on_the_same_day():
    from src.ml.realism import Listing, Membership
    with pytest.raises(REFUSAL):
        Membership([Listing("X1", "ZZZ", T("2020-01-01"), T("2023-01-01")), Listing("X2", "ZZZ", T("2021-01-01"))], "complete")


# ============================================================================================ F. regression found by the differential battery
def test_label_frame_accepts_a_whole_valued_float_count_or_refuses_it_by_name():
    from src.ml.intervals import label_frame
    dates = pd.bdate_range("2021-01-04", periods=300)
    pos = np.arange(100)
    want = label_frame(dates, pos, 2, 2)
    try:
        got = label_frame(dates, pos, 2.0, 2.0)
    except REFUSAL:
        return
    assert got.equals(want)


# ============================================================================================ G. the AST guard: evasion forms it does not see
def _hits(src):
    from tests.test_time_parse_guard import _hits
    return _hits(src)


@pytest.mark.parametrize("name,src", [
    ("int()-wrapped pad index", "def f(dates, d):\n    return dates[int(dates.get_indexer([d], method='pad')[0])]\n"),
    ("unrelated '> 0' comparison", "def f(dates, d, n):\n    if n > 0:\n        pass\n    i = dates.get_indexer([d], method='pad')[0]\n    return dates[i]\n"),
    ("tuple unpack", "def f(dates, d):\n    (i,) = dates.get_indexer([d], method='pad')\n    return dates[i]\n"),
], ids=lambda x: x if isinstance(x, str) and len(x) < 40 else None)
def test_the_guard_flags_a_pad_lookup_index_in_every_spelling(name, src):
    assert _hits(src), f"not flagged: {name}"


@pytest.mark.parametrize("src", [
    "import numpy as np\ndef f(dates, d):\n    i = np.searchsorted(dates, d, side='right') - 1\n    return dates[i]\n",
    "def f(s, idx):\n    return s.reindex(idx, method='bfill')\n",
    "import pandas as pd\ndef f(a, b):\n    return pd.merge_asof(a, b, on='t', direction='forward')\n",
    "def f(x, n):\n    return x.shift(-n)\n",
    "def f(rows):\n    return max(r['filing_date'] for r in rows)\n",
], ids=["searchsorted-1", "reindex bfill", "merge_asof forward", "shift(-n)", "text max of dates"])
def test_the_guard_has_a_rule_for_the_other_look_ahead_spellings(src):
    assert _hits(src)
