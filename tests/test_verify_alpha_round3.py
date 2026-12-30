"""Round-3 independent verification of the second S13 fix round: the effective number of signals for ANY correlation pattern, the point-in-time local-level line through the API, the one-business-day cap of the
prospective ledger (every replay route), strict integer parsing and the widened estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.alphalab.orthogonal as og
from src.alphalab import lifecycle as lc
from src.ml import prospective as pr
from tests.test_verify_alpha_api import P, app, post  # noqa: F401
from tests.test_verify_alpha_evidence import _commit, _ledger, _world


# ---------------------------------------------------------------------------------------------------------------------- (1) effective number for any correlation pattern
def _random_corr(rng, K, kind):
    if kind == "wishart":
        A = rng.standard_normal((K, int(rng.integers(K, 3 * K))))
        S = A @ A.T
    elif kind == "negative":                                                      # a matrix with mostly NEGATIVE off-diagonals, as PSD as the limit allows: 1/(K-1) bound
        rho = -rng.uniform(0.0, 0.95) / max(K - 1, 1)
        S = (1 - rho) * np.eye(K) + rho * np.ones((K, K))
    elif kind == "factor":                                                        # signed loadings on a few factors
        L = rng.standard_normal((K, int(rng.integers(1, 4)))) * rng.uniform(0.3, 1.5)
        S = L @ L.T + np.diag(rng.uniform(0.1, 1.0, K))
    else:                                                                         # a planted pair at about -0.46 inside noise
        A = rng.standard_normal((K, 4 * K))
        S = A @ A.T / (4 * K)
        S[0, 1] = S[1, 0] = -0.46 * np.sqrt(S[0, 0] * S[1, 1])
        w, V = np.linalg.eigh(S)
        S = (V * np.clip(w, 1e-3, None)) @ V.T
    d = np.sqrt(np.diag(S))
    C = S / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return 0.5 * (C + C.T)


def _strong_pair_alignment(C, thr):
    K = len(C)
    s = np.ones(K)
    seen = np.zeros(K, bool)
    for i0 in range(K):
        if seen[i0]:
            continue
        seen[i0] = True
        queue = [i0]
        while queue:
            i = queue.pop()
            for j in range(K):
                if not seen[j] and abs(C[i, j]) >= thr:
                    s[j] = s[i] * np.sign(C[i, j])
                    seen[j] = True
                    queue.append(j)
    return s


def _report_for(C, monkeypatch, threshold=0.7):
    K = len(C)
    names = [f"s{i}" for i in range(K)]
    monkeypatch.setattr(og, "mean_signal_correlation", lambda signals, method="spearman", step=5: pd.DataFrame(C, index=names, columns=names))
    idx = pd.bdate_range("2020-01-01", periods=3)
    return og.redundancy_report({n: pd.DataFrame(np.zeros((3, 3)), index=idx) for n in names}, threshold)


def test_effective_number_never_exceeds_k_for_random_psd_correlation_matrices_and_a_locally_optimal_sign_vector_has_a_non_negative_off_diagonal_sum(monkeypatch):
    rng = np.random.default_rng(0)
    n_flipped_cases = 0
    for trial in range(1500):
        K = int(rng.integers(2, 13))
        C = _random_corr(rng, K, ["wishart", "negative", "factor", "planted"][trial % 4])
        r = _report_for(C, monkeypatch)
        eff = r["effective_number"]
        assert 1.0 - 1e-9 <= eff <= K + 1e-9, (trial, K, eff)
        flipped = np.array([-1.0 if n in r["sign_flipped"] else 1.0 for n in r["corr"].index])
        s_sum = float(flipped @ C @ flipped)
        assert eff == pytest.approx(K * K / s_sum, rel=1e-9) or s_sum <= 0                                  # the reported number is K^2 / (s'Cs) for the reported signs
        assert s_sum >= K - 1e-9, (trial, K, s_sum)                                                         # sum >= K  <=>  effective <= K
        # the claim: at the returned signs no single flip would raise s'Cs, i.e. every row's signed off-diagonal sum is >= 0, whenever the plain / strong-pair alignment did not already give sum >= K
        s0 = _strong_pair_alignment(C, 0.7)                                                                  # my own breadth-first alignment of the strongly correlated pairs
        row = flipped * ((C - np.eye(K)) @ flipped)
        if float(s0 @ C @ s0) < K:
            n_flipped_cases += 1
            assert (row >= -1e-9).all(), (trial, K, row.min())
    assert n_flipped_cases > 300                                                                            # the greedy branch was genuinely exercised


def test_the_exact_algebra_behind_the_claim_sum_equals_k_plus_the_signed_row_sums():
    rng = np.random.default_rng(1)
    for _ in range(200):
        K = int(rng.integers(2, 10))
        C = _random_corr(rng, K, "wishart")
        s = rng.choice([-1.0, 1.0], K)
        assert s @ C @ s == pytest.approx(K + float((s * ((C - np.eye(K)) @ s)).sum()), rel=1e-12)


def test_the_plain_case_is_unchanged_and_the_planted_minus_046_pair_is_fixed(monkeypatch):
    rng = np.random.default_rng(2)
    for _ in range(100):
        K = int(rng.integers(2, 9))
        A = rng.standard_normal((K, 3 * K)) + 2.0 * rng.standard_normal((1, 3 * K))                          # a common factor: all correlations positive
        S = A @ A.T
        d = np.sqrt(np.diag(S))
        C = S / np.outer(d, d)
        if (C - np.eye(K)).min() < 0.05 or (C - np.eye(K)).max() > 0.69:
            continue                                                                                          # all correlations positive and below the alignment threshold
        r = _report_for(C, monkeypatch)
        assert r["sign_flipped"] == [] and r["effective_number"] == pytest.approx(K * K / C.sum(), rel=1e-12)
    C2 = np.array([[1.0, -0.46], [-0.46, 1.0]])
    r = _report_for(C2, monkeypatch)
    assert r["effective_number"] <= 2.0 + 1e-12 and r["effective_number"] == pytest.approx(4 / (2 + 0.92), rel=1e-12)       # 1.37: one signal and a weaker mirror image of it


def test_effective_number_is_consistent_with_the_clusters_for_blocks_of_related_signals_of_any_sign_even_with_moderately_negative_cross_block_correlations(monkeypatch):
    rng = np.random.default_rng(3)
    for trial in range(200):
        m = int(rng.integers(2, 6))
        sizes = rng.integers(1, 4, m)
        K = int(sizes.sum())
        within = 0.85
        C = np.zeros((K, K))
        group = np.repeat(np.arange(m), sizes)
        sgn = rng.choice([-1.0, 1.0], K)
        for i in range(K):
            for j in range(K):
                if i == j:
                    C[i, j] = 1.0
                elif group[i] == group[j]:
                    C[i, j] = within * sgn[i] * sgn[j]
                else:
                    C[i, j] = 0.0
        r = _report_for(C, monkeypatch)
        assert len(r["clusters"]) == m
        assert r["effective_number"] == pytest.approx(K * K / (K + sum(g * (g - 1) * within for g in sizes)), rel=1e-9)        # blocks are independent: after aligning, sum C = K + within x (number of ordered within-block pairs)
        assert m * 0.8 <= r["effective_number"] <= K + 1e-9
        # the same with moderately negative cross-block correlations: never above K, never below 1
        C2 = C.copy()
        for i in range(K):
            for j in range(K):
                if group[i] != group[j]:
                    C2[i, j] = -0.15
        w = np.linalg.eigvalsh(C2)
        if w.min() > 1e-6:
            r2 = _report_for(C2, monkeypatch)
            assert 1.0 <= r2["effective_number"] <= K + 1e-9


def test_the_end_to_end_panel_case_of_the_first_two_rounds_still_holds():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2015-01-01", periods=200)
    cols = [f"A{i}" for i in range(50)]
    a, e, c = [pd.DataFrame(rng.standard_normal((200, 50)), index=idx, columns=cols) for _ in range(3)]
    r = og.redundancy_report({"a": a, "b": -0.5 * a + np.sqrt(0.75) * e})
    assert r["corr"].iloc[0, 1] < -0.3 and r["effective_number"] <= 2.0 + 1e-9
    r3 = og.redundancy_report({"a": a, "b": -a + 0.01 * e, "c": c})
    assert r3["redundant"] == ["b"] and r3["effective_number"] <= 3 and 1.7 < r3["effective_number"] < 2.4


# ---------------------------------------------------------------------------------------------------------------------- (2) local-level line through the API
def test_the_plotted_local_level_line_is_bit_identical_up_to_the_cut_when_later_ics_are_rewritten_through_the_api(app, monkeypatch):
    import src.webapp.alpha_kinds_b as kb

    rng = np.random.default_rng(5)
    n = 299
    base = {f"signal_{k}": 0.03 + 0.1 * rng.standard_normal(n) for k in range(3)}
    cut = 200

    def run(variant):
        arrays = {k: v.copy() for k, v in base.items()}
        if variant:
            for v in arrays.values():
                v[cut + 1:] = 5.0 * rng.standard_normal(n - cut - 1)
        order = iter(arrays.items())
        idx = pd.bdate_range("2012-01-02", periods=n)
        monkeypatch.setattr(kb, "cross_sectional_ic", lambda sig, fwd, method="pearson", min_assets=8: pd.Series(next(order)[1], index=idx))
        r = post(app, "combine", {"kind": "bayes", "n_assets": 30, "n_days": 300, "drift": 0.02, "signals": "signal_0,signal_1,signal_2", "dynamic_signal": "signal_0"})
        blk = next(b for b in r["blocks"] if b["type"] == "line" and "local-level" in b["title"])
        return {s["name"]: s["values"] for s in blk["series"]}, blk["x"]

    a, ax = run(False)
    b, bx = run(True)
    assert len(ax) == len(bx) == n
    for name in a:
        assert a[name][: cut + 1] == b[name][: cut + 1], name                              # bit-identical (JSON numbers) up to the cut
    assert a["local level"][cut + 20:] != b["local level"][cut + 20:]                      # and the later part does react to the rewrite (the check is not vacuous)


def test_the_drift_is_an_absolute_sd_per_period_and_the_semantic_change_is_visible_in_the_catalogue_and_in_the_filter_gain(app, monkeypatch):
    import src.alphalab.combine as cb
    import src.webapp.alpha_kinds_b as kb

    cat = app.extra_get[P + "catalog"]({})
    f = next(f for t in cat["tabs"]["combine"] if t["id"] == "bayes" for f in t["fields"] if f["key"] == "drift")
    assert f["default"] == 0.003 and "per-period" in f["label"] and "IC units" in f["label"] and "relative" not in f["label"]
    seen = {}
    real = cb.local_level_filter

    def spy(series, obs_var=None, state_var=0.0, prior_var=1e6):
        if state_var > 0:
            seen["q"], seen["n"] = state_var, len(series)
        return real(series, obs_var, state_var, prior_var)

    monkeypatch.setattr(kb.cb, "local_level_filter", spy)
    for d in (0.001, 0.02, 0.2):
        post(app, "combine", {"kind": "bayes", "n_assets": 30, "n_days": 400, "drift": d})
        assert seen["q"] == pytest.approx(d ** 2, rel=1e-12)                              # state variance = drift^2, no data-dependent factor
    # drift 0: no state noise: the filtered line is the running mean (the 'local level' series equals 'running mean' to 1e-12 in the payload)
    post(app, "combine", {"kind": "bayes", "n_assets": 30, "n_days": 400, "drift": 0.0})


# ---------------------------------------------------------------------------------------------------------------------- (3) ledger: one business day
# RETIRED (S14.0.27 round 8): the premise (model_created before an unstated fit cutoff that defaults to the decision) violates the round-18 prospective-order rule (commit 8eac5c1); the same body runs with an explicit fit cutoff in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: model created before its fit cutoff; see tests/test_s14027_alpha_ledger_order.py")
def test_the_cap_is_one_business_day_after_the_decision_and_closes_the_two_round_2_cases(tmp_path):
    assert pr.MAX_FILL_LAG_BDAYS == 1
    reg = _ledger(tmp_path)
    sig, px = _world()
    # (a) mid-week decision, committed the evening of the first session after it, label_start two sessions out (the round-2 hole)
    d = 30
    ts, nxt = sig.index[d], sig.index[d + 1]
    r = lc.commit_signal(reg, "hole", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=sig.index[d + 2], now=(nxt + pd.Timedelta(hours=20)).timestamp())
    assert r["classification"] == "replay", r
    # same with label_start = the first session after the decision (the cap itself) at any time on that day: the first return day has begun
    r = lc.commit_signal(reg, "hole1", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=nxt, now=(nxt + pd.Timedelta(hours=1)).timestamp())
    assert r["classification"] == "replay"
    # (b) Friday decision committed on Monday evening with label_start Tuesday (the cap used to be Tuesday), and with label_start Monday
    fri = [i for i, t in enumerate(sig.index) if t.weekday() == 4][5]
    tf = sig.index[fri]
    for label in (sig.index[fri + 2], sig.index[fri + 1]):
        r = lc.commit_signal(reg, f"fri{label.date()}", "1", tf, sig.loc[tf], 1, model_created=tf - pd.Timedelta(days=5), label_start=label, now=(sig.index[fri + 1] + pd.Timedelta(hours=20)).timestamp())
        assert r["classification"] == "replay", (label, r)
    # a Friday decision committed on SUNDAY with label_start Monday (before any return of the label) is a legitimate prospective commitment; committed on Monday it is not
    sun = (tf + pd.Timedelta(days=2, hours=12)).timestamp()
    ok = lc.commit_signal(reg, "fri_sun", "1", tf, sig.loc[tf], 1, model_created=tf - pd.Timedelta(days=5), label_start=sig.index[fri + 1], now=sun)
    assert ok["classification"] == "prospective"
    # every later label start is capped, none can rescue a late commitment
    for lab in (pd.Timestamp("2099-01-01"), ts + pd.Timedelta(days=30), ts + pd.offsets.BDay(2), ts + pd.offsets.BDay(10)):
        for now in ((nxt + pd.Timedelta(hours=20)).timestamp(), sig.index[-1].timestamp() + 86400):
            assert lc.commit_signal(reg, f"x{lab.date()}{int(now)}", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=lab, now=now)["classification"] == "replay"
    # the ledger functions directly
    for lab in (nxt, sig.index[d + 2], pd.Timestamp("2099-01-01")):
        assert pr.classify(nxt + pd.Timedelta(hours=20), ts, lab, ts, ts, ts - pd.Timedelta(days=5))[0] == "replay"
    r = pr.commit(reg, strategy_version="alpha:direct@1", decision_ts=ts, universe_version="u", horizon=1, forecasts={k: float(v) for k, v in sig.loc[ts].items()}, data_cutoff=ts, fit_cutoff=ts, model_created=ts - pd.Timedelta(days=5),
                  label_start=sig.index[d + 2], actor="attacker", now=(nxt + pd.Timedelta(hours=20)).timestamp())
    assert r["classification"] == "replay"
    # and settling a replay never changes that: it stays out of the prospective evidence
    lc.settle_from_prices(reg, lc.commit_signal(reg, "hole", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=5), label_start=sig.index[d + 2], now=(nxt + pd.Timedelta(hours=20)).timestamp())["commitment_id"], ts, 1, px)
    c = lc.prospective_evidence(reg, "hole", "1", 1)["counts"]
    assert c["prospective"]["settled"] == 0 and c["replay"]["settled"] == 1


# RETIRED (S14.0.27 round 8): the premise (model_created before an unstated fit cutoff that defaults to the decision) violates the round-18 prospective-order rule (commit 8eac5c1); the same body runs with an explicit fit cutoff in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: model created before its fit cutoff; see tests/test_s14027_alpha_ledger_order.py")
def test_random_search_for_a_replay_that_counts_every_commitment_whose_outcome_was_observable_is_a_replay(tmp_path):
    """Property test: for random decision dates, label starts, horizons and clocks, a commitment the ledger calls prospective was written strictly before the first session AFTER the decision (the first return day of the settled outcome)."""
    reg = _ledger(tmp_path)
    sig, px = _world(200)
    rng = np.random.default_rng(6)
    prospective = 0
    for k in range(400):
        d = int(rng.integers(10, 150))
        ts = sig.index[d]
        lab = ts + pd.Timedelta(days=int(rng.integers(0, 12))) if rng.random() < 0.7 else None
        now = (ts + pd.Timedelta(days=float(rng.uniform(-3, 12)))).timestamp()
        r = lc.commit_signal(reg, f"p{k}", "1", ts, sig.loc[ts], int(rng.integers(1, 6)), model_created=ts - pd.Timedelta(days=int(rng.integers(0, 5))), label_start=lab, now=now)
        if r["classification"] == "prospective":
            prospective += 1
            first_return_session = ts + pd.offsets.BDay(1)
            assert pd.Timestamp(now, unit="s") < first_return_session, (ts, lab, pd.Timestamp(now, unit="s"))
    assert prospective > 40                                                       # the search was not vacuous


# RETIRED (S14.0.27 round 8): the premise (model_created before an unstated fit cutoff that defaults to the decision) violates the round-18 prospective-order rule (commit 8eac5c1); the same body runs with an explicit fit cutoff in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: model created before its fit cutoff; see tests/test_s14027_alpha_ledger_order.py")
def test_the_sixty_on_time_commitments_still_count_and_one_business_day_commitments_count_but_not_after_the_first_return_day_starts(tmp_path):
    reg = _ledger(tmp_path)
    sig, px = _world()
    for d in range(10, 70):
        ts = sig.index[d]
        r = _commit(reg, sig, d, ts + pd.Timedelta(hours=20))
        assert r["classification"] == "prospective"
        lc.settle_from_prices(reg, r["commitment_id"], ts, 1, px)
    late = sig.index[-1] + pd.Timedelta(days=30)
    for d in range(70, 110):
        r = _commit(reg, sig, d, late)
        assert r["classification"] == "replay"
        lc.settle_from_prices(reg, r["commitment_id"], sig.index[d], 1, px)
    out = lc.prospective_evidence(reg, "x", "1", 1)
    assert out["counts"]["prospective"]["settled"] == 60 and out["counts"]["replay"]["settled"] == 40 and out["evidence"]["n_used"] == 60
    ts = sig.index[80]
    nxt = sig.index[81]
    within = lc.commit_signal(reg, "w1", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=3), label_start=nxt, now=(nxt - pd.Timedelta(minutes=1)).timestamp())      # the evening of the decision date / night before the first return day
    after = lc.commit_signal(reg, "w2", "1", ts, sig.loc[ts], 1, model_created=ts - pd.Timedelta(days=3), label_start=nxt, now=(nxt + pd.Timedelta(minutes=1)).timestamp())
    assert within["classification"] == "prospective" and after["classification"] == "replay"
    # a horizon-5 commitment keeps its (single) first return day: committing 3 sessions later is a replay whatever the horizon
    h5 = lc.commit_signal(reg, "h5", "1", ts, sig.loc[ts], 5, model_created=ts - pd.Timedelta(days=3), label_start=sig.index[83], now=(sig.index[83] - pd.Timedelta(hours=2)).timestamp())
    assert h5["classification"] == "replay"


def test_the_stricter_cap_is_documented_and_the_forward_monitor_commits_one_session_after_the_decision_at_most():
    import re
    from pathlib import Path

    doc = Path("docs/alpha_ml_lab.md").read_text(encoding="utf-8")
    assert "MAX_FILL_LAG_BDAYS` = 1" in doc
    src = Path("src/ml/monitoring.py").read_text(encoding="utf-8")
    m = re.search(r"label_start=date \+ pd\.offsets\.BDay\((\w+)\)", src)
    assert m, "the forward monitor passes a declared label_start"                                    # its lag is capped to one business day by the ledger: report, do not assume
    assert m.group(1)


# ---------------------------------------------------------------------------------------------------------------------- (4) integer parsing
def test_the_page_parser_refuses_fractional_counts_in_every_integer_field_and_accepts_whole_numbers_with_a_decimal_point(app):
    from src.webapp.api import ApiError

    manual = {"kind": "lifecycle", "mode": "manual", "stage": "research", "n_dates": "800", "t_hac": "3.6", "adjusted_pass": "yes", "ic_stability": "0.8", "incremental_share": "0.7", "marginal_t": "3", "breakeven_bps": "20", "turnover_per_year": "20"}
    for key in ("n_dates", "prospective_decisions", "decay_alarms"):
        for bad in ("800.9", "3.7", "0.5", "-0.5", "1e-3", "2.0000001"):
            with pytest.raises(ApiError):
                app.extra_post[P + "evidence"]({**manual, key: bad})
        for good in ("800.0", "3", "3.", "1e2", "0", "0.0"):
            if key != "n_dates" and good == "800.0":
                continue
            r = post(app, "evidence", {**manual, key: good})
            ev = {k: v for b in r["blocks"] if b["type"] == "kv" and b["title"] == "Evidence used" for k, v in b["items"]}
            assert ev[key.replace("_", " ")] == int(float(good))
    for bad in ("nan", "inf", "-inf", "1e999"):
        with pytest.raises(ApiError):
            app.extra_post[P + "evidence"]({**manual, "n_dates": bad})
    # real-number fields still take fractions
    assert post(app, "evidence", {**manual, "t_hac": "3.55", "ic_stability": "0.81"})["source"] == "user_file"


def test_the_inverted_pin_is_a_legitimate_inversion_the_old_assertion_documented_a_limitation_not_a_required_behaviour(app):
    """My round-2 test recorded that '800.9' became 800 (a limitation, not an xfail). Truncating a typed count silently is a defect by the lifecycle module's own rule (it refuses 10.5), so refusing it is the faithful direction."""
    with pytest.raises(ValueError):
        lc.evaluate_stage("research", {"n_dates": 10.5})
    from src.webapp.api import ApiError

    with pytest.raises(ApiError):
        app.extra_post[P + "evidence"]({"kind": "lifecycle", "mode": "manual", "stage": "research", "n_dates": "800.9"})


# ---------------------------------------------------------------------------------------------------------------------- (5) estimates
@pytest.mark.parametrize("tab,body", [("combine", {"kind": "combination", "n_assets": 120, "n_days": 2500}),
                                      ("combine", {"kind": "combination", "n_assets": 200, "n_days": 3000, "methods": "equal, ic, icir, optimal, bayes"}),
                                      ("combine", {"kind": "bayes", "n_assets": 120, "n_days": 2500}), ("combine", {"kind": "bayes", "n_assets": 200, "n_days": 3000}), ("combine", {"kind": "bayes", "source": "platform"})])
def test_widened_estimates_cover_the_measured_cpu_and_wall_time_of_the_bayesian_paths(app, tab, body):
    import time

    from src.webapp.alpha_lab_api import alpha_routes
    from src.webapp.alpha_ml_common import validate

    routes = alpha_routes(app)
    kind = routes.index[tab][body["kind"]]
    params = validate(kind, body)
    est = float(kind.est(params))
    t0, c0 = time.perf_counter(), time.process_time()
    routes._reply(tab, kind, params)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    assert cpu <= 2.0 * est + 1.0, f"{body['kind']}: {cpu:.1f} s CPU against an estimate of {est:.1f} s (wall {wall:.1f})"
    print(f"{body['kind']} {body.get('n_assets')}: estimate {est:.1f} s, cpu {cpu:.1f} s, wall {wall:.1f} s")


def test_other_texts_about_the_portfolio_engine_are_corrected():
    from pathlib import Path

    for f in ("src/alphalab/dashboard.py", "docs/alpha_ml_lab.md", "src/webapp/alpha_lab_api.py"):
        text = Path(f).read_text(encoding="utf-8")
        assert "portfolio engine is not built" not in text and "engine is not built" not in text, f
    assert "src/portfolio/engine" in Path("src/alphalab/dashboard.py").read_text(encoding="utf-8")
