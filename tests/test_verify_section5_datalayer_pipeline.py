"""Independent verification of research.datalayer (bitemporal store, feature store, dataset versions, corporate-action adjustment, delisting, alignment, quality) and research.pipeline (S5.1.02/.04/.06/.08/.11/.12/.13/.14, S5.3.*) against independent references."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl
from src.research import pipeline as pl

T = pd.Timestamp


# ----------------------------------------------------------------------------------------------------------- bitemporal store
# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_bitemporal_as_of_matches_brute_force_over_random_revisions():
    rng = np.random.default_rng(1)
    s = dl.BitemporalStore()
    rows = []
    for i in range(300):
        v = T("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 40)))
        k = v + pd.Timedelta(hours=int(rng.integers(0, 24 * 60)))
        x = float(rng.normal())
        ent = "E" + str(int(rng.integers(0, 3)))
        s.append("x", ent, v, k, x)
        rows.append((ent, v, k, x, i))
    for ka in pd.date_range("2020-01-05", "2020-03-30", periods=12):
        got = s.as_of("x", None, ka)
        ref = {}
        for ent, v, k, x, i in rows:
            if k <= ka and ((ent, v) not in ref or (k, i) >= (ref[(ent, v)][0], ref[(ent, v)][1])):
                ref[(ent, v)] = (k, i, x)
        assert len(got) == len(ref)
        for r in got.itertuples():
            assert r.value == ref[(r.entity, r.valid_time.tz_localize(None))][2]


def test_store_is_append_only_and_refuses_knowledge_before_validity_and_nonfinite():
    s = dl.BitemporalStore()
    s.append("x", "a", "2020-01-02", "2020-01-02", 1.0)
    for bad in (lambda: s.append("x", "a", "2020-01-02", "2020-01-01", 1.0), lambda: s.append("x", "a", "2020-01-02", "2020-01-03", float("nan")), lambda: s.append("x", "a", "2020-01-02", "2020-01-03", float("inf"))):
        with pytest.raises(dl.DataLayerError):
            bad()
    with pytest.raises(Exception):
        s._db.execute("UPDATE obs SET value=2.0")
    with pytest.raises(Exception):
        s._db.execute("DELETE FROM obs")


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_feature_store_never_returns_a_value_known_after_the_decision():
    f = dl.FeatureStore()
    f.put("mom", "v1", "A", "2020-01-02", "2020-01-02 18:00", 1.0)
    f.put("mom", "v1", "A", "2020-01-02", "2020-01-10", 9.0)                       # a late correction of the same observation
    f.put("mom", "v1", "B", "2020-01-03", "2020-01-04", 5.0)
    m, known = f.matrix({"mom": "v1"}, "2020-01-03 12:00")
    assert m.loc["A", "mom"] == 1.0 and "B" not in m.index
    m2, _ = f.matrix({"mom": "v1"}, "2020-01-11")
    assert m2.loc["A", "mom"] == 9.0 and m2.loc["B", "mom"] == 5.0
    m3, _ = f.matrix({"mom": "v2"}, "2020-01-11")
    assert m3.empty


# ----------------------------------------------------------------------------------------------------------- dataset versions
def test_dataset_versions_immutable_tamper_detected_and_lineage(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": np.arange(10.0)}, index=pd.bdate_range("2020-01-01", periods=10))
    m1 = v.commit("d", f)
    assert v.commit("d", f.copy())["version"] == m1["version"]
    g = f.copy()
    g.iloc[3, 0] += 1e-9
    m2 = v.commit("d", g, parent=m1["version"])
    assert m2["version"] != m1["version"] and [x["version"] for x in v.lineage("d", m2["version"])] == [m2["version"], m1["version"]]
    assert v.verify("d", m1["version"])["ok"] and v.load("d", m1["version"]).equals(f)
    import os
    path = tmp_path / "d" / m1["version"] / "data.parquet"
    os.chmod(path, 0o644)
    h = f.copy()
    h.iloc[0, 0] = 99.0
    h.to_parquet(path)
    assert not v.verify("d", m1["version"])["ok"]
    with pytest.raises(dl.DataLayerError):
        v.load("d", m1["version"])
    with pytest.raises(dl.DataLayerError):
        v.commit("../x", f)
    with pytest.raises(dl.DataLayerError):
        v.commit("d", f, parent="deadbeef")


def test_same_content_committed_again_with_other_known_at_returns_first_manifest_documented(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.bdate_range("2020-01-01", periods=2))
    a = v.commit("d", f, known_at="2020-01-03", meta={"k": 1})
    b = v.commit("d", f, known_at="2021-06-01", meta={"k": 2})
    assert b["version"] == a["version"] and b["known_at"] == a["known_at"]          # content addressing: the later claim about when it was known is not recorded


# ----------------------------------------------------------------------------------------------------------- corporate actions
def test_adjustment_total_return_identity_for_splits_and_dividends():
    idx = pd.bdate_range("2020-01-01", periods=10)
    close = pd.Series([100, 101, 102, 103, 52, 53, 54, 50, 51, 52], index=idx, dtype=float)             # 2:1 split on idx[4]
    acts = pd.DataFrame({"ex_date": [idx[4], idx[7]], "kind": ["split", "dividend"], "value": [2.0, 1.5]})
    out = dl.adjust_prices(close, acts)
    assert out["factor"].iloc[-1] == 1.0
    # total return across the split ex-date is the economic return: (52*2)/103 - 1
    assert out["total_return"].iloc[4] == pytest.approx(52 * 2 / 103 - 1)
    # across the dividend ex-date: (P_ex + D) / P_prev - 1
    assert out["total_return"].iloc[7] == pytest.approx((50 + 1.5) / 54 - 1)
    # untouched days equal raw returns
    assert out["total_return"].iloc[1] == pytest.approx(101 / 100 - 1)


def test_adjustment_point_in_time_future_actions_do_not_change_past_known_at_series():
    idx = pd.bdate_range("2020-01-01", periods=20)
    close = pd.Series(np.linspace(100, 120, 20), index=idx)
    acts = pd.DataFrame({"ex_date": [idx[5], idx[15]], "kind": ["split", "split"], "value": [2.0, 3.0]})
    t = idx[10]
    a = dl.adjust_prices(close, acts, known_at=t)
    b = dl.adjust_prices(close, acts.iloc[:1], known_at=t)
    pd.testing.assert_frame_equal(a, b)
    assert a["adjusted"].iloc[-1] == close.loc[t]
    full = dl.adjust_prices(close, acts)
    assert not np.allclose(full["adjusted"].loc[:t].iloc[0], a["adjusted"].iloc[0])        # the later split changes history: the PIT series must not use it
    late = acts.copy()
    late["recorded_at"] = [idx[0], idx[18]]
    c = dl.adjust_prices(close, late.assign(ex_date=[idx[5], idx[8]]), known_at=t)
    assert c["factor"].iloc[0] == pytest.approx(1 / 2.0)                                    # only the action recorded by t counts; the one recorded at idx[18] does not


def test_adjustment_rejects_bad_inputs():
    idx = pd.bdate_range("2020-01-01", periods=5)
    c = pd.Series([1.0, 2, 3, 4, 5], index=idx)
    for acts in (pd.DataFrame({"ex_date": [idx[2]], "kind": ["merger"], "value": [1.0]}), pd.DataFrame({"ex_date": [idx[2]], "kind": ["split"], "value": [0.0]}), pd.DataFrame({"ex_date": [idx[0]], "kind": ["split"], "value": [2.0]})):
        with pytest.raises(dl.DataLayerError):
            dl.adjust_prices(c, acts)
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(c.where(c != 3), None)


# ----------------------------------------------------------------------------------------------------------- delisting
def test_delisting_policies_independent_arithmetic():
    idx = pd.bdate_range("2020-01-01", periods=6)
    r = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03, 0.01], index=idx)
    out = dl.apply_delisting(r, idx[3], "supplied", -0.55)
    assert list(out["returns"].index) == list(idx[:4]) and out["returns"].iloc[-1] == pytest.approx((1 + 0.0) * (1 - 0.55) - 1)
    # delisting on a non-trading date appends a terminal return
    d2 = idx[3] + pd.Timedelta(hours=12)
    out2 = dl.apply_delisting(r, d2, "performance_loss")
    assert out2["returns"].iloc[-1] == -0.30 and len(out2["returns"]) == 5 and "ASSUMPTION" in out2["assumption"]
    assert "OPTIMISTIC" in dl.apply_delisting(r, idx[3], "zero_optimistic")["assumption"]
    for bad in (dict(policy="supplied"), dict(policy="supplied", delist_return=-1.0), dict(policy="guess"), dict(policy="supplied", delist_return=float("nan"))):
        with pytest.raises(dl.DataLayerError):
            dl.apply_delisting(r, idx[3], **bad)
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, "2019-01-01", "zero_optimistic")
    assert (1 + out["returns"]).prod() < (1 + r.iloc[:4]).prod()


# ----------------------------------------------------------------------------------------------------------- alignment and quality
def test_align_asof_matches_brute_force_and_max_age():
    rng = np.random.default_rng(3)
    ser = {n: pd.DataFrame({"available_at": pd.to_datetime("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 24 * 30, 25)), unit="h"), "value": rng.normal(size=25)}) for n in ("a", "b")}
    dec = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 24 * 31, 40), unit="h")
    out = dl.align_asof(ser, list(dec))
    for t in out.index:
        for n, f in ser.items():
            ok = f[f["available_at"].dt.tz_localize("UTC") <= t]
            ref = ok.sort_values("available_at").iloc[-1]["value"] if len(ok) else np.nan
            got = out.loc[t, n]
            assert (np.isnan(ref) and np.isnan(got)) or ref == got
    aged = dl.align_asof(ser, list(dec), max_age=pd.Timedelta(hours=6))
    assert (aged["a_age_hours"].dropna() <= 6).all()


def test_quality_score_is_monotone_in_defects_and_bounded():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    clean = pd.DataFrame({"close": 100 * np.cumprod(1 + 0.01 * rng.standard_normal(200))}, index=idx)
    clean["open"], clean["high"], clean["low"], clean["volume"] = clean["close"], clean["close"] * 1.01, clean["close"] * 0.99, 1000.0
    gappy = clean.drop(clean.index[40:80])
    stale = clean.copy()
    stale.iloc[60:80] = stale.iloc[60].to_numpy()
    q0, q1, q2 = (dl.quality_score(f, "x").score for f in (clean, gappy, stale))
    assert 0 <= q1 < q0 <= 100 and 0 <= q2 < q0


# ----------------------------------------------------------------------------------------------------------- pipeline
def full_run(mode="batch", recorded=None, decision="2020-06-01"):
    r = pl.PipelineRun("r", decision, mode)
    prev = None
    for st in pl.STAGES:
        pars = () if prev is None else (prev,)
        asof = decision if st in pl.PRE_DECISION else pd.Timestamp(decision) + pd.Timedelta(days=5)
        r.add(st, f"{st}-1", asof, pars, content={"s": st}, recorded_at=recorded)
        prev = f"{st}-1"
    return r


def test_complete_chain_validates_and_digest_is_content_only():
    r = full_run()
    assert r.complete and not r.problems()
    r2 = full_run(recorded="2021-01-01")
    assert r.digest() == r2.digest()
    r3 = pl.PipelineRun("r", "2020-06-01", "batch")
    for st in pl.STAGES:
        r3.add(st, f"{st}-1", "2020-06-01" if st in pl.PRE_DECISION else "2020-06-06", () if st == "data" else (f"{pl.STAGES[pl.STAGES.index(st) - 1]}-1",), content={"s": st + ("x" if st == "risk" else "")})
    assert r3.digest() != r.digest()


@pytest.mark.parametrize("stage", ["features", "forecasts", "portfolio", "risk", "execution"])
def test_lookahead_stage_dated_after_decision_is_a_problem(stage):
    r = pl.PipelineRun("r", "2020-06-01")
    r.add("data", "d", "2020-05-31")
    prev = "d"
    for st in pl.STAGES[1:pl.STAGES.index(stage) + 1]:
        r.add(st, st, "2020-06-02" if st == stage else "2020-05-31", (prev,))
        prev = st
    assert any("look-ahead" in p for p in r.problems())
    with pytest.raises(pl.PipelineError):
        r.validate()


def test_outcome_at_or_before_decision_and_retraining_without_monitoring_flagged():
    r = pl.PipelineRun("r", "2020-06-01")
    r.add("data", "d", "2020-05-31")
    r.add("forecasts", "f", "2020-06-01", ("d",))
    r.add("outcomes", "o", "2020-06-01", ("f",))
    assert any("not after the decision" in p for p in r.problems())
    r.add("retraining", "t", "2020-07-01", ("o",))
    assert any("does not follow a monitoring" in p for p in r.problems())


def test_append_only_and_parent_order():
    r = pl.PipelineRun("r", "2020-06-01")
    r.add("data", "d", "2020-05-31")
    with pytest.raises(pl.PipelineError):
        r.add("data", "d", "2020-05-31")
    with pytest.raises(pl.PipelineError):
        r.add("forecasts", "f", "2020-06-01", ("nope",))
    r.add("forecasts", "f", "2020-06-01", ("d",))
    with pytest.raises(pl.PipelineError):
        r.add("features", "x", "2020-06-01", ("f",))                                   # parent after the stage


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_prospective_run_must_be_recorded_before_the_first_outcome():
    r = full_run("prospective", recorded="2020-05-31")
    assert r.complete
    late = full_run("prospective", recorded="2020-06-07")                              # recorded after the outcomes (decision + 5d)
    assert any("historical, not prospective" in p for p in late.problems())
    none = full_run("prospective", recorded=None)
    assert any("no recorded_at" in p for p in none.problems())


def test_prospective_run_recorded_after_the_decision_is_not_prospective():
    r = full_run("prospective", recorded="2020-06-05")                                 # decision 2020-06-01, outcomes 2020-06-06
    assert r.problems()


def test_stream_evaluator_equals_batch_prefixes_and_is_prefix_invariant():
    from src.validation import sequential as sq
    x = (np.random.default_rng(5).uniform(-1, 1, 80) * 0.5 + 0.1).tolist()
    s = pl.StreamEvaluator(-1.0, 1.0)
    for n in range(1, 81):
        e = s.append(x[n - 1])
        if n >= 2 and n % 9 == 0:
            r = sq.sequential_mean_test(np.asarray(x[:n]), 0.0, -1.0, 1.0, alpha=0.05, side="greater", grid=101, every=max(1, n))["mixture"]
            assert e["final_e"] == pytest.approx(r["final_e"], rel=1e-12)
    # prefix invariance: the stream result after 40 outcomes does not depend on what comes later
    a = pl.StreamEvaluator(-1.0, 1.0)
    b = pl.StreamEvaluator(-1.0, 1.0)
    for v in x[:40]:
        ea = a.append(v)
        eb = b.append(v)
    assert ea == eb
    for bad in (2.0, float("nan"), -1.0001):
        with pytest.raises(pl.PipelineError):
            a.append(bad)


# ----------------------------------------------------------------------------------------------------------- reproducible manifests
def test_experiment_manifest_reproducible_sensitive_and_refuses_tampered_data(tmp_path):
    from src.research.contracts import ContractError
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": np.arange(5.0)}, index=pd.bdate_range("2020-01-01", periods=5))
    m = v.commit("d", f, known_at="2020-02-01", source="simulated")
    a = dl.experiment_manifest({"px": ("d", m["version"])}, v, code_hash="c1", seed=1, params={"k": 2})
    assert a == dl.experiment_manifest({"px": ("d", m["version"])}, v, code_hash="c1", seed=1, params={"k": 2})
    for kw in (dict(code_hash="c2", seed=1, params={"k": 2}), dict(code_hash="c1", seed=2, params={"k": 2}), dict(code_hash="c1", seed=1, params={"k": 3})):
        assert dl.experiment_manifest({"px": ("d", m["version"])}, v, **kw)["manifest_id"] != a["manifest_id"]
    with pytest.raises(ContractError):
        dl.snapshot_contract("d", m["version"], v, "2020-01-15", ["A"], ["a"])                       # as_of before the dataset was known
    snap = dl.snapshot_contract("d", m["version"], v, "2020-02-01", ["A"], ["a"])
    assert snap.provenance.content_hash == m["content"]["sha256"] and snap.provenance.lineage == (m["version"],)
    import os
    p = tmp_path / "d" / m["version"] / "data.parquet"
    os.chmod(p, 0o644)
    g = f.copy()
    g.iloc[0, 0] = 5.0
    g.to_parquet(p)
    with pytest.raises(dl.DataLayerError):
        dl.experiment_manifest({"px": ("d", m["version"])}, v)
