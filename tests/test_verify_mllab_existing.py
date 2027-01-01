"""Independent verification of the pre-existing modules that S14.0.05, .08, .19, .20, .22 and .26 integrate: ml.drift (PSI, effective-sample KS, BH/Holm, performance drift), ml.nested (point-in-time model
selection and its audit), ml.champion (alpha spending), ops.hpo (search, trial counting, selection report) and ml.prospective (the ledger: replays never count; a simulated clock). Expected values are
derived here, not read back from the modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.ml import champion as ch
from src.ml import drift as dr
from src.ml import nested as ns
from src.ml import prospective as pr
from src.ml import registry as rg
from src.ops import hpo


# ------------------------------------------------------------------------------------------------------------------ ml.drift
def _psi_independent(ref, new, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0].astype(float)
    a = np.histogram(new, edges)[0].astype(float)
    e, a = np.maximum(e, 0.5) / len(ref), np.maximum(a, 0.5) / len(new)
    return float(np.sum((a - e) * np.log(a / e)))


def test_psi_matches_an_independent_decile_implementation_and_the_gaussian_closed_form_order():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(5000)
    for shift in (0.0, 0.3, 1.0):
        new = rng.standard_normal(5000) + shift
        assert dr.psi(ref, new) == pytest.approx(_psi_independent(ref, new), rel=0.02, abs=2e-3)
    # population PSI of two unit normals shifted by d on deciles is increasing in d
    vals = [dr.psi(ref, rng.standard_normal(5000) + d) for d in (0.0, 0.25, 0.5, 1.0)]
    assert vals == sorted(vals) and vals[0] < 0.02 and vals[-1] > 0.25
    assert dr.psi(np.full(100, 1.0), np.full(40, 1.0)) == 0.0 and dr.psi(np.full(100, 1.0), np.full(40, 2.0)) == float("inf")


def test_effective_n_and_ks_effective_follow_their_formulas_and_size():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4000)
    assert dr.effective_n(x) == pytest.approx(len(x), rel=0.1)
    ar = np.zeros(4000)
    for t in range(1, 4000):
        ar[t] = 0.8 * ar[t - 1] + rng.standard_normal()
    r = np.corrcoef(ar[:-1], ar[1:])[0, 1]
    assert dr.effective_n(ar) == pytest.approx(len(ar) * (1 - r) / (1 + r), rel=1e-12)
    a, b = rng.standard_normal(300), rng.standard_normal(300) + 0.5
    k = dr.ks_effective(a, b, (300, 300))
    d = stats.ks_2samp(a, b).statistic
    en = np.sqrt(300 * 300 / 600)
    assert k["statistic"] == pytest.approx(d) and k["p_value"] == pytest.approx(stats.kstwobign.sf((en + 0.12 + 0.11 / en) * d), rel=1e-9)
    rej = sum(dr.ks_effective(rng.standard_normal(200), rng.standard_normal(200), (200, 200))["p_value"] < 0.05 for _ in range(400))
    assert 5 <= rej <= 45                                                            # nominal 20 of 400: the Stephens correction is slightly conservative


def test_p_value_adjustments_match_independent_bh_and_holm():
    p = [0.001, 0.2, 0.03, None, 0.04, 0.5]
    v = np.array([0.001, 0.2, 0.03, 0.04, 0.5])
    m = len(v)
    order = np.argsort(v)
    bh = np.empty(m)
    run = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        run = min(run, v[i] * m / (rank + 1))
        bh[i] = run
    holm = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * v[i]))
        holm[i] = run
    got_bh, got_holm = dr.adjust(p, "bh"), dr.adjust(p, "holm")
    keep = [0, 1, 2, 4, 5]
    assert np.allclose([got_bh[i] for i in keep], bh) and np.allclose([got_holm[i] for i in keep], holm)
    assert got_bh[3] is None and dr.adjust(p, "none") == p


def test_performance_drift_uses_only_settled_decisions_rewrite_the_future():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2022-01-03", periods=500)
    ic = pd.Series(np.r_[rng.normal(0.08, 0.1, 300), rng.normal(-0.02, 0.1, 200)], index=dates)
    le = pd.Series(dates + pd.offsets.BDay(5), index=dates)
    spec = dr.DriftSpec()
    as_of, fit = dates[420], dates[299]
    base = dr.performance_drift(ic, le, spec, horizon=5, fit_cutoff=fit, as_of=as_of)
    ic2 = ic.copy()
    ic2.iloc[416:] = 5.0                                                              # decisions whose labels end after as_of
    new = dr.performance_drift(ic2, le, spec, horizon=5, fit_cutoff=fit, as_of=as_of)
    assert base["recent_ic"] == new["recent_ic"] and base["state"] == new["state"] and new["unsettled_dates_excluded"] >= 5
    assert base["state"] in ("alert", "watch") and base["recent_ic"] < base["reference_ic"]


# ------------------------------------------------------------------------------------------------------------------ ml.nested
def _selection_world(seed=0, n=700, k=8):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n)
    assets = [f"a{i}" for i in range(k)]
    target = pd.DataFrame(rng.standard_normal((n, k)), index=dates, columns=assets)
    good = target * 0.5 + pd.DataFrame(rng.standard_normal((n, k)), index=dates, columns=assets)
    bad = pd.DataFrame(rng.standard_normal((n, k)), index=dates, columns=assets)
    le = pd.Series(dates + pd.offsets.BDay(3), index=dates)
    return {"bad": bad, "good": good}, target, le, dates


def test_select_as_of_chooses_the_better_candidate_audits_clean_and_is_point_in_time():
    cands, target, le, dates = _selection_world()
    cutoffs = [dates[300], dates[420], dates[540]]
    res = ns.select_as_of(cands, target, le, cutoffs, inner_days=200, min_inner=60)
    assert res["choices"] == ["good", "good", "good"]
    assert ns.audit(res, le)["ok"]
    # rewrite the future: candidates and target after the middle cutoff are replaced; the first two steps and the chain up to the middle cutoff do not move
    c2 = {k: v.copy() for k, v in cands.items()}
    t2 = target.copy()
    rng = np.random.default_rng(9)
    for k in c2:
        c2[k].loc[dates > dates[420]] = rng.standard_normal(c2[k].loc[dates > dates[420]].shape)
    t2.loc[dates > dates[420]] = rng.standard_normal(t2.loc[dates > dates[420]].shape)
    res2 = ns.select_as_of(c2, t2, le, cutoffs, inner_days=200, min_inner=60)
    assert res2["choices"][:2] == res["choices"][:2]
    up_to = dates <= dates[420]
    a, b = res["chain"][up_to].to_numpy(), res2["chain"][up_to].to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    # inner windows only hold dates whose label ended by the cutoff
    for s in res["steps"]:
        assert pd.Timestamp(s["max_inner_label_end"]) <= pd.Timestamp(s["cutoff"])


def test_nested_audit_catches_a_planted_look_ahead_in_the_selection_record():
    cands, target, le, dates = _selection_world(1)
    res = ns.select_as_of(cands, target, le, [dates[300], dates[420]], inner_days=200, min_inner=60)
    assert ns.audit(res, le)["ok"]
    bad = {**res, "steps": [dict(s) for s in res["steps"]]}
    s = bad["steps"][0]
    s["inner_dates"] = s["inner_dates"] + [str(dates[330].date())]            # a date whose label ended after the cutoff
    out = ns.audit(bad, le)
    assert not out["ok"] and out["violations"]
    with pytest.raises(ValueError):
        ns.select_as_of(cands, target, le, [dates[420], dates[300]])
    with pytest.raises(ValueError):
        ns.select_as_of({}, target, le, [dates[300]])


# ------------------------------------------------------------------------------------------------------------------ ml.champion
def test_alpha_spending_matches_closed_forms_and_levels_sum_to_the_cumulative_spend():
    alpha = 0.05
    z = stats.norm.ppf(1 - alpha / 2)
    for t in (0.25, 0.5, 1.0):
        assert ch.spending("obrien_fleming", [t], alpha)[0] == pytest.approx(2 - 2 * stats.norm.cdf(z / np.sqrt(t)), rel=1e-12)
        assert ch.spending("pocock", [t], alpha)[0] == pytest.approx(alpha * np.log(1 + (np.e - 1) * t), rel=1e-12)
    assert ch.spending("obrien_fleming", [1.0], alpha)[0] == pytest.approx(alpha, rel=1e-9)
    for rule in ch.SPENDING:
        lv = ch.levels(rule, [20, 40, 80], alpha)
        assert sum(lv) == pytest.approx(alpha, rel=1e-9) and all(x > 0 for x in lv)
    assert ch.levels("obrien_fleming", [20, 40, 80], alpha)[0] < ch.levels("obrien_fleming", [20, 40, 80], alpha)[-1]       # OBF spends little early
    with pytest.raises(ch.ChampionError):
        ch.spending("nope", [0.5], alpha)


# ------------------------------------------------------------------------------------------------------------------ ops.hpo
def test_hpo_study_counts_every_trial_is_reproducible_and_finds_a_smooth_optimum():
    space = {"x": hpo.Float(-3, 3), "y": hpo.LogFloat(1e-2, 1e2)}
    f = lambda p: -((p["x"] - 1.0) ** 2) - (np.log10(p["y"]) - 0.5) ** 2                 # noqa: E731
    a, b = hpo.Study(space, "maximize", 3), hpo.Study(space, "maximize", 3)
    a.optimize(f, 60, "tpe")
    b.optimize(f, 60, "tpe")
    assert a.n_trials == 60 and [t.params for t in a.trials] == [t.params for t in b.trials]
    r = hpo.Study(space, "maximize", 3)
    r.optimize(f, 60, "random")
    assert a.best.value > -0.15 and a.best.value >= r.best.value - 0.05
    boom = hpo.Study({"x": hpo.Float(0, 1)}, "maximize", 0)
    boom.optimize(lambda p: (_ for _ in ()).throw(ValueError("x")) if p["x"] < 0.5 else p["x"], 12, "random")
    assert boom.n_trials == 12 and any(t.error for t in boom.trials)                  # failed trials are still looks
    for t in a.trials:
        assert -3 <= t.params["x"] <= 3 and 1e-2 <= t.params["y"] <= 1e2


def test_hpo_selection_report_discounts_the_winner_of_pure_noise_and_not_a_real_edge():
    rng = np.random.default_rng(4)
    T, n = 500, 20

    def run(edge):
        st = hpo.Study({"c": hpo.Int(0, 100)}, "maximize", 0)

        def obj(p):
            r = pd.Series(rng.standard_normal(T) * 0.01 + (edge * 0.01 if p["c"] == 50 else 0.0))
            return float(r.mean() / r.std()), r
        st.optimize(obj, n, "random")
        return st
    st = run(0.0)
    rep = st.selection_report(n_boot=100)
    assert rep["n_trials"] == n and rep["n_with_returns"] == n
    assert rep["deflated_sharpe_probability"] < 0.9 and rep["pbo"] > 0.2 and rep["survivors_at_5pct"] <= 1
    assert rep["best_annual_sharpe"] > 0


# ------------------------------------------------------------------------------------------------------------------ ml.prospective: replays never count
SV = "model:verify@1"
DEC = pd.Timestamp("2024-03-01")
BEFORE = pd.Timestamp("2024-03-01 20:00").timestamp()
AFTER = pd.Timestamp("2024-03-05 09:00").timestamp()
F = {"A": 0.3, "B": -0.1, "C": 0.2, "D": 0.0}


@pytest.fixture
def reg(tmp_path):
    return rg.Registry(tmp_path / "ml")


def _commit(reg, *, now=BEFORE, sv=SV, **over):
    kw = dict(strategy_version=sv, decision_ts=DEC, universe_version="u", horizon=3, forecasts=F, data_cutoff=DEC, fit_cutoff=DEC - pd.Timedelta(days=20), model_created=pd.Timestamp("2024-02-01"),
              label_start=DEC + pd.offsets.BDay(1), actor="v", now=now)
    kw.update(over)
    return pr.commit(reg, **kw)


# RETIRED (S14.0.27 round 9): the fixture commits a fit cutoff (2024-02-10) AFTER the model creation (2024-02-01), which the round-18 prospective-order rule classifies as a replay; replacement in tests/test_s14027_mllab_prospective_order.py
@pytest.mark.skip(reason="RETIRED: fit cutoff after model creation; see tests/test_s14027_mllab_prospective_order.py")
def test_classification_table_on_a_simulated_clock():
    assert _commit(_Reg(), now=BEFORE)["classification"] == "prospective"
    cases = [("late", dict(now=AFTER)), ("no model time", dict(model_created=None)), ("model after commit", dict(model_created=pd.Timestamp("2024-03-02"))), ("data cutoff after decision", dict(data_cutoff=DEC + pd.Timedelta(days=1))),
             ("no data cutoff", dict(data_cutoff=None)), ("fit after decision", dict(fit_cutoff=DEC + pd.Timedelta(days=1))), ("no fit cutoff", dict(fit_cutoff=None))]
    for name, over in cases:
        r = _commit(_Reg(), **over)
        assert r["classification"] == "replay", name


class _Reg:
    """A throw-away registry per call (the classification table commits the same key repeatedly)."""

    def __new__(cls):
        import tempfile
        return rg.Registry(tempfile.mkdtemp() + "/ml")


def test_a_replay_is_never_counted_even_when_settled_and_cannot_be_promoted_by_recommitting(reg):
    late = _commit(reg, now=AFTER)
    assert late["classification"] == "replay"
    pr.settle(reg, late["commitment_id"], {"A": 0.1, "B": -0.2, "C": 0.05, "D": 0.0}, actor="v")
    c = pr.counts(reg, SV)
    assert c["prospective"] == {"committed": 0, "settled": 0, "distinct_settled_days": 0} and c["replay"]["settled"] == 1
    assert pr.evaluate(reg, SV)["n_settled"] == 0 and pr.evaluate(reg, SV, classification="replay")["n_settled"] == 1
    again = _commit(reg, now=BEFORE)                                              # the same key, content and a clock set back: idempotent, still a replay
    assert again["status"] == "unchanged"
    assert pr.counts(reg, SV)["prospective"]["committed"] == 0
    with pytest.raises(pr.CommitmentConflict):
        _commit(reg, now=BEFORE, forecasts={**F, "A": 9.0})
    with reg._conn() as cn, pytest.raises(Exception):
        cn.execute("UPDATE commitments SET classification='prospective'")         # the ledger refuses an update (triggers)


# RETIRED (S14.0.27 round 9): the fixture commits a fit cutoff (2024-02-10) AFTER the model creation (2024-02-01), which the round-18 prospective-order rule classifies as a replay; replacement in tests/test_s14027_mllab_prospective_order.py
@pytest.mark.skip(reason="RETIRED: fit cutoff after model creation; see tests/test_s14027_mllab_prospective_order.py")
def test_prospective_commitments_count_once_per_decision_day_and_settlement_is_appended_in_versions(reg):
    ok = _commit(reg, now=BEFORE)
    assert ok["classification"] == "prospective"
    pr.settle(reg, ok["commitment_id"], {"A": 0.1, "B": -0.2, "C": 0.05, "D": 0.0}, actor="v")
    c = pr.counts(reg, SV)
    assert c["prospective"] == {"committed": 1, "settled": 1, "distinct_settled_days": 1}
    ev = pr.evaluate(reg, SV)
    exp = stats.spearmanr([0.3, -0.1, 0.2, 0.0], [0.1, -0.2, 0.05, 0.0]).statistic
    assert ev["ic_first_observed"]["mean"] == pytest.approx(exp, abs=1e-12)
    with pytest.raises(pr.LedgerError):
        pr.settle(reg, ok["commitment_id"], {"A": 0.5, "B": 0.1, "C": -0.3, "D": 0.0}, actor="v")        # a revision needs a reason
    pr.settle(reg, ok["commitment_id"], {"A": 0.5, "B": 0.1, "C": -0.3, "D": 0.0}, reason="data vendor correction", actor="v")
    assert pr.evaluate(reg, SV)["n_revised"] == 1 and pr.evaluate(reg, SV)["ic_first_observed"]["mean"] == pytest.approx(exp, abs=1e-12)


def test_a_replay_cannot_be_disguised_as_prospective_with_a_future_label_start(reg):
    r = _commit(reg, now=AFTER, label_start=pd.Timestamp("2035-01-01"))
    assert r["classification"] == "replay"
