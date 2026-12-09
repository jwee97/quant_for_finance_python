"""Round-2 independent verification of the S14 fixes (S14.0.08, .10, .11, .21, .27, .26 and the rows whose code was touched: .04, .05, .07, .12). The fixer's own helpers are NOT used to build the expected
side of any comparison: block ids are built here from date positions, variances are recomputed by explicit loops, the gate is exercised through the real /api/ml routes with job submission stubbed (no network
is trained, no protected segment, saved experiment or holdout is read: the app is built on a synthetic bundle in a temporary root)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.alphalab.discover import wilson
from src.ml import prospective as pr
from src.ml import registry as rg
from src.mllab import core as cm
from src.mllab import economics as ec
from src.mllab import shift as sh
from src.webapp import ml_kinds_a, ml_kinds_b
from src.webapp import training_api as ta
from src.webapp.alpha_ml_common import validate
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

ROOT = Path(__file__).resolve().parents[1]
KINDS = {**ml_kinds_a._kinds(), **ml_kinds_b._kinds()}
ALL = [(tab, k) for tab, ks in KINDS.items() for k in ks]


# ------------------------------------------------------------------------------------------------------------------ S14.0.08: block-permutation joint tests
def _my_blocks(P: pd.DataFrame, L: int, offset: int = 0) -> np.ndarray:
    """Block id of every row: consecutive L dates form a block (built from date positions here, not by shift.panel_block_groups)."""
    d = P.index.get_level_values(0)
    pos = pd.Series(np.arange(d.nunique()), index=np.sort(d.unique())).reindex(d).to_numpy()
    return pos // L + offset


def _panel_tests(phi: float, seed: int, L: int, shift: float = 0.0, n_days: int = 300, n_perm: int = 39, rows: int = 500):
    p = cm.simulate_panel(20, n_days, 4, 0, "null", phi_x=phi, covariate_shift=shift, shift_at=(0.6 * n_days + 0.5) / (n_days + 65), seed=seed)      # the simulator's shift starts exactly at the split date
    di = p.X.index.get_level_values(0)
    cut = p.dates[int(0.6 * len(p.dates))]
    ref, new = p.X[di < cut], p.X[di >= cut]
    ga = _my_blocks(ref, L)
    gb = _my_blocks(new, L, int(ga.max()) + 1)
    rng = np.random.default_rng(seed)
    ia = np.sort(rng.choice(len(ref), min(rows, len(ref)), replace=False))
    ib = np.sort(rng.choice(len(new), min(rows, len(new)), replace=False))
    a, b = ref.to_numpy()[ia], new.to_numpy()[ib]
    c = sh.c2st(a, b, "logistic", 4, n_perm, seed=seed, groups=(ga[ia], gb[ib]))["p_value"]
    m = sh.mmd_test(a, b, n_perm, seed=seed, groups=(ga[ia], gb[ib]))["p_value"]
    return c, m


@pytest.mark.parametrize("phi,L", [(0.0, 2), (0.5, 4), (0.9, 20), (0.97, 40)])
def test_block_permutation_with_a_block_length_matched_to_the_persistence_stays_near_its_nominal_size(phi, L):
    """Blocks built here (not by the lab) at the length ceil(2/(1-phi)): measured over 60 panels in exploration, 8-13% at phi 0.9 and 7-8% at 0.97 (nominal 5%): mildly liberal, nothing like the 53%/80% of the row-wise test."""
    reps = 40
    rc = rm = 0
    for s in range(reps):
        c, m = _panel_tests(phi, 4000 + s, L)
        rc += c < 0.05
        rm += m < 0.05
    assert rc <= 9 and rm <= 9, (phi, L, rc, rm)                                  # 22%: P(X > 9 | p = 0.13, n = 40) is about 3%


def test_block_permutation_has_power_and_the_row_wise_default_is_still_available_for_iid_rows():
    hits_c = hits_m = 0
    reps = 20
    for s in range(reps):
        c, m = _panel_tests(0.9, 5000 + s, 20, shift=1.0)
        hits_c += c < 0.05
        hits_m += m < 0.05
    assert hits_c >= 0.9 * reps and hits_m >= 0.9 * reps, (hits_c, hits_m)       # a 1.0 sd mean shift of every feature at the split (measured 20/20 at 0.5 sd and at 1.0 sd)
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((200, 3)), rng.standard_normal((200, 3))
    assert sh.c2st(A, B, "logistic", 4, 39, seed=0)["permutation"] == "rows" and sh.mmd_test(A, B, 39, seed=0)["permutation"] == "rows"
    rej = sum(sh.c2st(rng.standard_normal((150, 3)), rng.standard_normal((150, 3)), "logistic", 4, 39, seed=s)["p_value"] < 0.05 for s in range(30))
    assert rej <= 6                                                              # iid features: the default path is unchanged and calibrated


def test_the_lab_path_detect_shift_keeps_size_on_persistent_null_panels_and_reports_its_blocks():
    rej = {"lg": 0, "gbm": 0, "mmd": 0, "ks": 0}
    reps = 14
    for s in range(reps):
        p = cm.simulate_panel(20, 300, 4, 0, "null", seed=6000 + s)
        r = sh.detect_shift(p, 0.6, 30, s)
        assert r["block"] >= 2 and r["c2st"]["permutation"] == "blocks" and r["mmd"]["permutation"] == "blocks"
        rej["lg"] += r["c2st"]["p_value"] < 0.05
        rej["gbm"] += r["c2st_gbm"]["p_value"] < 0.05
        rej["mmd"] += r["mmd"]["p_value"] < 0.05
        rej["ks"] += bool(r["features"]["bh_reject"].any())
    assert max(rej.values()) <= 4, rej
    q = cm.simulate_panel(20, 300, 4, 0, "null", covariate_shift=1.5, shift_at=0.6, seed=1)
    r = sh.detect_shift(q, 0.6, 39, 1)
    assert r["c2st"]["p_value"] < 0.05 and r["mmd"]["p_value"] < 0.05 and r["features"]["bh_reject"].all()


def _lab_path_null_rejections(phi: float, reps: int):
    rc = rm = 0
    for s in range(reps):
        p = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=phi, seed=7000 + s)
        r = sh.detect_shift(p, 0.6, 30, s)
        rc += r["c2st"]["p_value"] < 0.05
        rm += r["mmd"]["p_value"] < 0.05
    return rc, rm


@pytest.mark.xfail(strict=True, reason="LIMITATION (S14.0.08, found in round 2, not disclosed in the docs): with the lab's automatic block length (ceil(2/(1-phi)) from the lag-1 autocorrelation, phi clipped at 0.95, estimated on a 180-date reference "
                                       "window) the block permutation is still anti-conservative for very persistent features: measured on 30 null panels with NO shift, C2ST / MMD reject at 33% / 27% at phi 0.97 and at 40% / 60% at phi 0.99 "
                                       "(nominal 5%); at phi 0.9 it is 8-13%. The estimated block (30 dates) is shorter than the correlation length.")
def test_the_labs_automatic_block_length_keeps_size_for_very_persistent_features():
    rc, rm = _lab_path_null_rejections(0.97, 30)
    assert rc <= 6 and rm <= 6, (rc, rm)


def test_short_panels_either_run_or_are_refused_with_a_clear_message():
    for n_days in (60, 120, 250):
        p = cm.simulate_panel(15, n_days, 4, 0, "null", seed=3)
        try:
            r = sh.detect_shift(p, 0.6, 20, 0)
            assert 0 < r["c2st"]["p_value"] <= 1 and 0 < r["mmd"]["p_value"] <= 1 and r["block"] >= 1
        except ValueError as e:
            assert "block" in str(e) or "at least" in str(e) or "dates" in str(e), str(e)


def test_block_groups_are_validated():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((50, 2)), rng.standard_normal((50, 2))
    with pytest.raises(ValueError):
        sh.c2st(A, B, groups=(np.arange(10), np.arange(50)))                       # wrong length
    with pytest.raises(ValueError):
        sh.mmd_test(A, B, 10, groups=(np.zeros(50, int), np.ones(50, int)))        # one block per sample: nothing to permute


def test_mmd_block_statistic_equals_the_unbiased_estimate_on_the_true_labelling():
    """The matrix form used for the block permutation equals mmd2_unbiased (brute force verified earlier) when the blocks are the two samples' own."""
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((60, 2)), rng.standard_normal((50, 2)) + 0.5
    ga, gb = np.repeat(np.arange(6), 10), np.repeat(np.arange(6, 11), 10)
    r = sh.mmd_test(A, B, 5, seed=0, groups=(ga, gb), max_rows=1000)
    Z = np.vstack([A, B])
    d = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    s = np.median(d[np.triu_indices(len(Z), 1)])
    assert r["mmd2"] == pytest.approx(sh.mmd2_unbiased(A, B, s), rel=1e-10) and r["bandwidth"] == pytest.approx(s)


# ------------------------------------------------------------------------------------------------------------------ S14.0.10 / .11: point-in-time position scale
def _idx(T, N):
    return pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])


def _pit_independent(y: pd.Series, h: int, burn: int) -> pd.Series:
    """Expanding variance (ddof 1, pooled over assets) of the labels of dates u <= t - h, by explicit loop; NaN until burn dates of labels exist."""
    dates = y.index.get_level_values(0).unique().sort_values()
    out = {}
    for i, d in enumerate(dates):
        known = dates[: max(i - h + 1, 0)]
        out[d] = float(y[y.index.get_level_values(0).isin(known)].var()) if len(known) >= burn else np.nan
    return pd.Series(y.index.get_level_values(0).map(out).to_numpy(float), index=y.index)


@pytest.mark.parametrize("h,burn", [(1, 20), (5, 20), (10, 30)])
def test_pit_sigma2_equals_an_explicit_loop_and_never_uses_labels_after_t_minus_horizon(h, burn):
    rng = np.random.default_rng(h)
    idx = _idx(80, 6)
    y = pd.Series(rng.standard_normal(len(idx)) * np.repeat(np.linspace(1, 3, 80), 6), index=idx)
    got = ec.pit_sigma2(y, h, burn)
    exp = _pit_independent(y, h, burn)
    assert np.allclose(got.to_numpy(), exp.to_numpy(), equal_nan=True, rtol=1e-10)
    # rewrite the future: labels of dates >= date k change nothing at dates < k + h
    k = 50
    y2 = y.copy()
    dd = y.index.get_level_values(0)
    y2[dd >= dd.unique()[k]] = 99.0
    got2 = ec.pit_sigma2(y2, h, burn)
    early = dd < dd.unique()[k + h]
    assert np.array_equal(got[early].to_numpy(), got2[early].to_numpy(), equal_nan=True)
    assert not np.array_equal(got[~early].to_numpy(), got2[~early].to_numpy(), equal_nan=True)


def test_economic_scores_default_uses_the_expanding_variance_and_equals_an_independent_loop():
    rng = np.random.default_rng(3)
    T, N, burn, h = 120, 7, 20, 1
    idx = _idx(T, N)
    y = pd.Series(rng.standard_normal(T * N) * 0.02, index=idx)
    pred = pd.Series(0.2 * y.to_numpy() + rng.standard_normal(T * N) * 0.01, index=idx)
    gamma, bps, cap = 4.0, 8.0, 0.6
    got = ec.economic_scores(pred, y, gamma, bps, cap, h, burn_in=burn)
    s2 = _pit_independent(y, h, burn).to_numpy().reshape(T, N)
    ok = ~np.isnan(s2[:, 0])
    P, Y, S = pred.to_numpy().reshape(T, N)[ok], y.to_numpy().reshape(T, N)[ok], s2[ok]
    W = cap * np.tanh(P / (gamma * S) / cap)
    dW = np.vstack([np.zeros((1, N)), np.abs(np.diff(W, axis=0))])
    U = W * Y - 0.5 * gamma * S * W ** 2 - bps * 1e-4 * dW
    assert got["utility"] == pytest.approx(U.mean(), rel=1e-10) and got["turnover"] == pytest.approx(dW.mean(), rel=1e-10) and got["gross_return"] == pytest.approx((W * Y).mean(), rel=1e-10)
    assert got["n"] == int(ok.sum()) * N and got["sigma2"] == pytest.approx(S[0, 0])


def test_economic_scores_on_a_prefix_of_dates_is_unchanged_when_the_future_is_rewritten():
    """The rows scored before the cut keep their position scale: the scores of the first K dates computed inside a longer, rewritten sample equal those of the same dates computed alone."""
    rng = np.random.default_rng(4)
    T, N, K = 120, 6, 90
    idx = _idx(T, N)
    y = pd.Series(rng.standard_normal(T * N) * 0.02, index=idx)
    pred = pd.Series(0.2 * y.to_numpy() + rng.standard_normal(T * N) * 0.01, index=idx)
    first = pd.Series(ec.pit_sigma2(y, 1, 20).to_numpy(), index=idx)
    y2 = y.copy()
    y2.iloc[K * N:] *= 7.0
    second = ec.pit_sigma2(y2, 1, 20)
    assert np.array_equal(first.iloc[: K * N + N].to_numpy(), second.iloc[: K * N + N].to_numpy(), equal_nan=True)       # date K (index K*N..) only sees labels of dates <= K-1
    a = ec.economic_scores(pred.iloc[: K * N], y.iloc[: K * N], 5.0, 10.0, 1.0)
    b = ec.economic_scores(pred.iloc[: K * N], y2.iloc[: K * N], 5.0, 10.0, 1.0)
    assert a == b


def test_utility_comparison_uses_the_training_window_variance_rewrite_the_test_labels():
    p = cm.simulate_panel(20, 300, 4, 3, "linear", strength=0.3, seed=11)
    first = 250                                                                   # one test block only (step 50): dates 250..299; its training window ends at 249
    base = ec.utility_comparison(p, gamma=5.0, cost_bps=20.0, cap=1.0, first_test=first, step=50)
    pos = pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()
    y2 = p.y.copy()
    y2[pos >= first] = y2[pos >= first] * 3.0                                     # the test labels are rewritten: positions cannot move
    new = ec.utility_comparison(cm.Panel(p.X, y2, p.horizon, p.dates, p.assets, p.truth), gamma=5.0, cost_bps=20.0, cap=1.0, first_test=first, step=50)
    for k in ("mse_trained", "utility_trained"):
        assert new[k]["turnover"] == base[k]["turnover"] and new[k]["sigma2"] == base[k]["sigma2"]
        tr = (pos < first - p.horizon + 1) & p.y.notna().to_numpy()
        assert new[k]["sigma2"] == pytest.approx(float(p.y.to_numpy(float)[tr].var()), rel=1e-12)


def test_utility_trained_position_is_recovered_exactly_by_the_scoring_function():
    """pred = (Z beta)(gamma s2_train) and positions use s2_train: w = cap tanh((Z beta)/cap) exactly (the claim that was false before the fix)."""
    p = cm.simulate_panel(20, 300, 4, 3, "linear", strength=0.3, seed=12)
    first = 250
    r = ec.utility_comparison(p, gamma=5.0, cost_bps=0.0, cap=1e6, first_test=first, step=50)
    a, b = r["mse_trained"], r["utility_trained"]
    assert a["turnover"] == pytest.approx(b["turnover"], rel=1e-9) and a["utility"] == pytest.approx(b["utility"], rel=1e-9, abs=1e-12)
    pos = pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()
    tr = (pos < first - p.horizon + 1) & p.y.notna().to_numpy()
    s2 = float(p.y.to_numpy(float)[tr].var())
    assert a["sigma2"] == pytest.approx(s2, rel=1e-12)


# ------------------------------------------------------------------------------------------------------------------ S14.0.21: a manifest on EVERY kind
@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture(scope="module")
def app(tmp_path_factory, bundle):
    tmp = tmp_path_factory.mktemp("r2_app")
    return _app(tmp, lambda config: bundle, root=tmp)


SMALL = {"n_assets": 15, "n_days": 330, "n_boot": 20, "reps": 8, "n_trials": 4, "n_subsamples": 15, "n_perm": 20, "n_features": 4}


def _body(kind, extra=None):
    b = {"kind": kind.id}
    for f in kind.fields:
        if f.key in SMALL and f.type in ("int", "number"):
            b[f.key] = int(min(max(SMALL[f.key], f.lo), f.hi))
    if kind.id == "leakage":
        b["audit"] = "graph"
    if kind.id == "prospective":
        b["action"] = "status"
    b.update(extra or {})
    return b


def _post(app, tab, body):
    res = app.extra_post["/api/mllab/" + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, 900)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def test_every_one_of_the_25_kinds_returns_a_manifest_with_a_stable_request_hash_and_versions(app):
    hashes = {}
    for tab, kind in ALL:
        body = _body(kind)
        res = _post(app, tab, body)
        m = res["manifest"]
        assert m and re.fullmatch(r"[0-9a-f]{16}", m["request_hash"] or ""), (kind.id, m)
        assert m["versions"].keys() >= {"numpy", "pandas", "scipy", "scikit-learn"} and "seed" in m, (kind.id, m)
        hashes[kind.id] = m["request_hash"]
        if kind.id in ("cross_market", "domain_adaptation", "leakage", "continual"):
            again = _post(app, tab, body)
            assert again["manifest"]["request_hash"] == m["request_hash"]
            assert _post(app, tab, {**body, "seed": 11})["manifest"]["request_hash"] != m["request_hash"]
    assert len(hashes) == 25 and len(set(hashes.values())) == 25                 # the kind is part of the hash: no two kinds collide


def test_the_data_hash_is_present_for_panel_results_and_changes_with_the_data(app):
    a = _post(app, "ablation", _body({k.id: k for k in KINDS["ablation"]}["ladder"], {"models": "naive, ridge"}))
    b = _post(app, "ablation", _body({k.id: k for k in KINDS["ablation"]}["ladder"], {"models": "naive, ridge", "seed": 3}))
    assert a["manifest"]["data_hash"] and a["manifest"]["data_hash"] != b["manifest"]["data_hash"]
    c = _post(app, "transfer", {"kind": "cross_market"})
    assert c["manifest"]["request_hash"] and c["manifest"]["seed"] == 0


# ------------------------------------------------------------------------------------------------------------------ S14.0.27: the benchmark gate
OVER = {"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 5}}


def _stub_jobs(app, monkeypatch):
    monkeypatch.setattr(app, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})


def test_enforce_refuses_a_deep_model_without_a_ladder_at_its_horizon_through_the_real_route(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    body = {"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 5, "target": "fwd_ret_5"}, "benchmark_gate": "enforce"}
    with pytest.raises(ApiError, match="no benchmark ladder"):
        app.extra_post["/api/ml/train"](body)
    # a platform ladder at another horizon, a simulated ladder, and a one-model ladder do not satisfy it
    _post(app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 21})
    _post(app, "ablation", {"kind": "ladder", "source": "simulated", "models": "naive, ridge", "horizon": 5, "n_assets": 15, "n_days": 330})
    with pytest.raises(ApiError, match="no benchmark ladder"):
        app.extra_post["/api/ml/train"](body)
    with pytest.raises(ApiError):                                                    # a ladder needs at least two models
        _post(app, "ablation", {"kind": "ladder", "source": "platform", "models": "ridge", "horizon": 5})
    _post(app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 5})
    res = app.extra_post["/api/ml/train"](body)
    assert res["job"] == "stub" and res["training_run"]["benchmark_gate"]["status"] == "satisfied" and res["training_run"]["benchmark_gate"]["ladder"]["horizon"] == 5
    saved = json.loads((Path(res["training_run"]["dir"]) / "request.json").read_text())
    assert saved["benchmark_gate"]["status"] == "satisfied" and (Path(app.root) / "mllab" / "ladders.jsonl").exists()


def test_the_default_flag_mode_is_visible_on_the_response_and_the_saved_request(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    body = {"model": {"kind": "gru", "params": {}}, "dataset": {"horizon": 63, "target": "fwd_ret_63"}, "run_id": "r2-flag"}
    res = app.extra_post["/api/ml/train"](body)
    g = res["training_run"]["benchmark_gate"]
    assert g["mode"] == "flag" and g["status"] == "missing" and "FLAGGED" in g["warning"]
    assert json.loads((Path(res["training_run"]["dir"]) / "request.json").read_text())["benchmark_gate"]["status"] == "missing"


def test_off_needs_a_recorded_reason_through_the_route(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    base = {"model": {"kind": "tcn", "params": {}}, "dataset": {"horizon": 63, "target": "fwd_ret_63"}, "benchmark_gate": "off"}
    for bad in ({}, {"benchmark_override": ""}, {"benchmark_override": "   "}, {"benchmark_override": 7}):
        with pytest.raises(ApiError):
            app.extra_post["/api/ml/train"]({**base, **bad, "run_id": "r2-off-bad"})
    res = app.extra_post["/api/ml/train"]({**base, "benchmark_override": "reproducing a published architecture", "run_id": "r2-off"})
    assert res["training_run"]["benchmark_gate"]["status"] == "overridden" and res["training_run"]["benchmark_gate"]["override"] == "reproducing a published architecture"
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/train"]({**base, "benchmark_gate": "sometimes", "run_id": "r2-bad-mode"})


def test_a_non_neural_model_is_never_gated_through_the_route(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    res = app.extra_post["/api/ml/train"]({"model": {"kind": "ridge", "params": {}}, "benchmark_gate": "enforce"})
    assert res["job"] == "stub" and not res.get("training_run")


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, bypass 1): training_api.prepare returns None for a deep model when the request says checkpointing=false BEFORE the gate is consulted, so "
                                       "{'model': {'kind': 'lstm'}, 'benchmark_gate': 'enforce', 'checkpointing': false} is accepted and trained with no ladder, no flag and no record.")
def test_enforce_cannot_be_skipped_with_checkpointing_false(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 42, "target": "fwd_ret_42"}, "benchmark_gate": "enforce", "checkpointing": False})


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, bypass 2): the graph networks gcn and gat (listed as DEEP_KINDS in ml.gates, available in the catalogue) are not in training_api's DEEP_KINDS (param_schema), "
                                       "so enforce mode accepts them with no ladder, no flag and no record.")
@pytest.mark.parametrize("kind", ["gcn", "gat"])
def test_enforce_covers_the_graph_networks(app, monkeypatch, kind):
    _stub_jobs(app, monkeypatch)
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": {"kind": kind, "params": {}}, "dataset": {"horizon": 42, "target": "fwd_ret_42"}, "benchmark_gate": "enforce"})


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, bypass 3): the gate sits only in /api/ml/train. /api/ml/tune (and the other routes that call run_experiment: search, features study, model comparison, optimisation, "
                                       "null controls, evaluation-plan candidates) accept a deep model, train it many times and neither refuse, flag nor record anything; a benchmark_gate key sent there is silently ignored.")
def test_the_tune_route_cannot_train_a_deep_model_around_the_gate(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/tune"]({"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 42, "target": "fwd_ret_42"}, "benchmark_gate": "enforce", "n_trials": 4})


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, policy): the environment default QUANT_BENCHMARK_GATE=enforce is overridden by any request that sends benchmark_gate='flag' ('the request wins'), so an operator "
                                       "cannot make the benchmark REQUIRED; the requester decides.")
def test_an_operator_enforced_environment_cannot_be_overridden_by_the_request(app, monkeypatch):
    _stub_jobs(app, monkeypatch)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 42, "target": "fwd_ret_42"}, "benchmark_gate": "flag"})


def test_the_ladder_record_is_written_only_for_platform_runs_under_the_app_root(app):
    path = Path(app.root) / "mllab" / "ladders.jsonl"
    before = path.read_text().count("\n") if path.exists() else 0
    _post(app, "ablation", {"kind": "ladder", "models": "naive, ridge", "n_assets": 15, "n_days": 330})                      # simulated
    assert (path.read_text().count("\n") if path.exists() else 0) == before
    _post(app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 3})
    rec = [json.loads(x) for x in path.read_text().splitlines()][-1]
    assert rec["source"] == "platform" and rec["horizon"] == 3 and rec["models"] == ["naive", "ridge"] and rec["request_hash"]


# ------------------------------------------------------------------------------------------------------------------ S14.0.26: ml.prospective.classify cap
SV = "model:r2@1"
DEC = pd.Timestamp("2024-03-01")                                                   # a Friday
BEFORE = pd.Timestamp("2024-03-01 20:00").timestamp()
MON_AM = pd.Timestamp("2024-03-04 09:00").timestamp()
LATE = pd.Timestamp("2024-03-08 09:00").timestamp()
F = {"A": 0.3, "B": -0.1, "C": 0.2, "D": 0.0}


def _fresh():
    import tempfile
    return rg.Registry(tempfile.mkdtemp() + "/ml")


def _c(**over):
    kw = dict(strategy_version=SV, decision_ts=DEC, universe_version="u", horizon=3, forecasts=F, data_cutoff=DEC, fit_cutoff=DEC - pd.Timedelta(days=20), model_created=pd.Timestamp("2024-02-01"),
              label_start=DEC + pd.offsets.BDay(1), actor="v", now=BEFORE)
    kw.update(over)
    return pr.commit(_fresh(), **kw)


def test_a_declared_future_label_start_no_longer_disguises_a_replay():
    assert _c(now=LATE, label_start=pd.Timestamp("2035-01-01"))["classification"] == "replay"
    assert _c(now=MON_AM + 3600 * 24 * 3, label_start=pd.Timestamp("2099-01-01"))["classification"] == "replay"
    assert _c(now=MON_AM, label_start=pd.Timestamp("2099-01-01"))["classification"] == "replay"              # the first return day (Monday) has begun: with the cap at one business day this is a replay too
    assert pr.MAX_FILL_LAG_BDAYS == 1


def test_legitimate_prospective_commitments_still_count_when_written_before_the_first_return_day():
    assert _c(now=BEFORE)["classification"] == "prospective"                                                 # the evening of the decision day
    assert _c(now=BEFORE, label_start=DEC + pd.offsets.BDay(5))["classification"] == "prospective"            # a lag-5 strategy committing at the decision
    assert _c(now=pd.Timestamp("2024-03-03 12:00").timestamp(), label_start=DEC + pd.offsets.BDay(5))["classification"] == "prospective"      # the Sunday before the first session
    assert _c(now=MON_AM, label_start=DEC + pd.offsets.BDay(5))["classification"] == "replay"                # conservative: the first session has started (a lag-5 strategy that waits is a replay)
    assert _c(now=pd.Timestamp("2024-03-05 12:00").timestamp(), label_start=DEC + pd.offsets.BDay(5))["classification"] == "replay"
    assert _c(now=BEFORE, decision_ts=pd.Timestamp("2099-01-02"), data_cutoff=pd.Timestamp("2099-01-02"), fit_cutoff=pd.Timestamp("2098-12-01"), label_start=None, model_created=pd.Timestamp("2024-02-01"))["classification"] == "prospective"


def test_a_decision_stamped_in_the_future_is_prospective_only_if_its_data_and_model_precede_the_commitment():
    far = pd.Timestamp("2099-01-02")
    assert _c(now=BEFORE, decision_ts=far, data_cutoff=far, fit_cutoff=far - pd.Timedelta(days=30), label_start=None, model_created=None)["classification"] == "replay"
    assert _c(now=BEFORE, decision_ts=far, data_cutoff=far + pd.Timedelta(days=1), fit_cutoff=far, label_start=None, model_created=pd.Timestamp("2024-02-01"))["classification"] == "replay"
    assert _c(now=BEFORE, decision_ts=far, data_cutoff=far, fit_cutoff=far, label_start=None, model_created=pd.Timestamp("2100-01-01"))["classification"] == "replay"


def test_the_other_classification_rules_are_unchanged():
    for over in (dict(now=LATE), dict(model_created=None), dict(model_created=pd.Timestamp("2024-03-02")), dict(data_cutoff=DEC + pd.Timedelta(days=1)), dict(data_cutoff=None), dict(fit_cutoff=None)):
        assert _c(**over)["classification"] == "replay", over


def test_the_ledger_is_still_immutable_and_idempotent_after_the_fix():
    reg = _fresh()
    a = pr.commit(reg, strategy_version=SV, decision_ts=DEC, universe_version="u", horizon=3, forecasts=F, data_cutoff=DEC, fit_cutoff=DEC, model_created=pd.Timestamp("2024-02-01"), actor="v", now=BEFORE)
    assert a["classification"] == "prospective"
    assert pr.commit(reg, strategy_version=SV, decision_ts=DEC, universe_version="u", horizon=3, forecasts=F, data_cutoff=DEC, fit_cutoff=DEC, model_created=pd.Timestamp("2024-02-01"), actor="v", now=LATE)["status"] == "unchanged"
    with pytest.raises(pr.CommitmentConflict):
        pr.commit(reg, strategy_version=SV, decision_ts=DEC, universe_version="u", horizon=3, forecasts={**F, "A": 5.0}, data_cutoff=DEC, fit_cutoff=DEC, model_created=pd.Timestamp("2024-02-01"), actor="v", now=BEFORE)
    assert pr.counts(reg, SV)["prospective"]["committed"] == 1


# ------------------------------------------------------------------------------------------------------------------ S14.0.12: the vol_shock relabel
def test_vol_shock_multiplies_the_label_volatility_by_x_after_mid_test(monkeypatch):
    captured = {}
    real = ml_kinds_a.un.interval_report

    def spy(pred, y, *a, **k):
        captured["y"] = y.copy()
        return real(pred, y, *a, **k)
    monkeypatch.setattr(ml_kinds_a.un, "interval_report", spy)
    kind = {k.id: k for k in KINDS["evaluation"]}["calibration"]
    from types import SimpleNamespace
    for x in (1.0, 2.0, 3.5):
        p = validate(kind, {"kind": "calibration", "n_assets": 40, "n_days": 700, "vol_shock": x, "seed": 2})
        res = kind.run(SimpleNamespace(), p)
        y = captured["y"]
        panel = ml_kinds_a.make_panel(SimpleNamespace(), p, concept_shift=False, covariate_shift=0.0)
        d = y.index.get_level_values(0)
        cut = pd.Timestamp(re.search(r"from (\d{4}-\d{2}-\d{2})", res.reading).group(1)) if x > 1 else None
        if x == 1.0:
            assert np.array_equal(y.to_numpy(), panel.y.to_numpy())
            continue
        ratio = y[d >= cut].std() / panel.y[d >= cut].std()
        assert ratio == pytest.approx(x, rel=0.06), (x, ratio)
        assert y[d < cut].equals(panel.y[d < cut])
    label = {f.key: f for f in kind.fields}["vol_shock"].label
    assert "multiplied" in label.lower() and "extra" not in label.lower()


# ------------------------------------------------------------------------------------------------------------------ rows .18 / .20 / .22: docs now say what is used
def test_docs_and_the_catalog_no_longer_claim_reuse_the_lab_does_not_make():
    from src.webapp.ml_lab_api import ROWS
    text = (ROOT / "docs" / "alpha_ml_lab.md").read_text()
    rows = {r[0]: r[3] for r in ROWS}
    for rid, mod in (("S14.0.18", "ml.sensitivity"), ("S14.0.20", "ml.nested"), ("S14.0.21", "ml.registry"), ("S14.0.22", "ml.champion"), ("S14.0.24", "performance_drift"), ("S14.0.12", "ml.calibration"), ("S14.0.09", "ml.regime_eval")):
        assert "NOT used" in rows[rid] and mod in rows[rid], (rid, rows[rid])
    for line in text.splitlines():
        for row in ("| 14.18 ", "| 14.20 ", "| 14.21 ", "| 14.22 "):
            if line.startswith(row):
                assert "NOT used" in line and "(reused)" not in line, line
    assert "NOT used by the lab" in text
    import tests.test_verify_mllab_gate_and_reuse as g
    used = g._imports()
    assert not ({"ml.sensitivity", "ml.nested", "ml.registry", "ml.champion", "ml.calibration", "ml.regime_eval"} & used), used
