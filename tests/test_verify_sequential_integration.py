"""Independent verification of S06.0.18 (integration with White's Reality Check, Hansen's SPA, PBO, deflated Sharpe, CPCV, permutation test, block bootstrap, e-BH and the prospective ledger): the
evidence engine's numbers are compared with independent implementations written in this file on seeded cases."""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
from scipy import stats

from src.validation import evidence_engine as ee
from src.validation import sequential as sq

warnings.filterwarnings("ignore")


def _panel(seed, n=300, k=6, signal=0.0):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((n, 1)) * 0.004
    x = 0.005 * rng.standard_normal((n, k)) + common
    x[:, 0] += signal
    return x


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ independent references
def sb_means(x, n_boot, mean_block, rng):
    """Politis-Romano stationary bootstrap means, written as an explicit loop (same index for every column)."""
    n, k = x.shape
    p = 1.0 / max(mean_block, 1.0)
    out = np.empty((n_boot, k))
    for b in range(n_boot):
        idx = np.empty(n, int)
        idx[0] = rng.integers(n)
        u = rng.random(n)
        for t in range(1, n):
            idx[t] = rng.integers(n) if u[t] < p else (idx[t - 1] + 1) % n
        out[b] = x[idx].mean(axis=0)
    return out


def rc_ref(x, n_boot, mean_block, seed):
    n = x.shape[0]
    mean = x.mean(axis=0)
    boot = sb_means(x, n_boot, mean_block, np.random.default_rng(seed))
    stat = math.sqrt(n) * mean.max()
    null = math.sqrt(n) * (boot - mean).max(axis=1)
    return stat, float(np.mean(null >= stat))


def spa_ref(x, n_boot, mean_block, seed):
    n = x.shape[0]
    mean = x.mean(axis=0)
    boot = sb_means(x, n_boot, mean_block, np.random.default_rng(seed))
    sig = math.sqrt(n) * boot.std(axis=0, ddof=1)
    t = math.sqrt(n) * mean / sig
    stat = max(0.0, t.max())
    thr = math.sqrt(2 * math.log(math.log(n)))
    mu = np.where(t <= -thr, mean, 0.0)
    null = np.maximum(0.0, (math.sqrt(n) * (boot - mean + mu) / sig).max(axis=1))
    return stat, float(np.mean(null >= stat))


def pbo_ref(x, blocks):
    n, k = x.shape
    size = n // blocks
    x = x[n - size * blocks:]
    parts = [x[i * size:(i + 1) * size] for i in range(blocks)]
    below = 0
    total = 0
    for chosen in itertools.combinations(range(blocks), blocks // 2):
        ins = np.vstack([parts[i] for i in chosen])
        oos = np.vstack([parts[i] for i in range(blocks) if i not in chosen])
        sh_in = ins.mean(0) / ins.std(0, ddof=1)
        sh_out = oos.mean(0) / oos.std(0, ddof=1)
        b = int(np.argmax(sh_in))
        rank = int(np.sum(sh_out < sh_out[b])) + 1
        w = rank / (k + 1.0)
        below += math.log(w / (1 - w)) <= 0
        total += 1
    return below / total, total


def dsr_ref(r, trial_sharpes, n_trials):
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    v = np.var(trial_sharpes, ddof=1)
    em = 0.5772156649015329
    sr0 = math.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / n_trials) + em * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))), sr0


def perm_ref(x, n_perm, block, seed):
    n, k = x.shape
    sd = np.maximum(x.std(0, ddof=1), 1e-14)
    obs = float(np.max(math.sqrt(n) * x.mean(0) / sd))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    idx = np.repeat(np.arange(nb), block)[:n]
    cnt = 0
    for _ in range(n_perm):
        s = rng.choice([-1.0, 1.0], size=nb)[idx]
        y = x * s[:, None]
        cnt += math.sqrt(n) * np.max(y.mean(0) / np.maximum(y.std(0, ddof=1), 1e-14)) >= obs
    return (1 + cnt) / (n_perm + 1)


def test_pbo_equals_an_independent_enumeration_exactly():
    for seed, signal in ((1, 0.0), (2, 0.002)):
        x = _panel(seed, n=240, k=5, signal=signal)
        from src.validation import multiple_testing as mt
        r = mt.pbo_cscv(x, blocks=8)
        pbo, total = pbo_ref(x, 8)
        assert r["n_splits"] == total == math.comb(8, 4) and abs(r["pbo"] - pbo) < 1e-12


def test_deflated_sharpe_equals_the_bailey_lopez_de_prado_formula():
    from src.stats import inference as inf
    for seed in (3, 4):
        x = _panel(seed, n=500, k=10, signal=0.001)
        sh = x.mean(0) / x.std(0, ddof=1)
        best = int(np.argmax(x.mean(0)))
        got = inf.deflated_sharpe_ratio(x[:, best], trial_sharpes=sh, n_trials=10)
        ref, sr0 = dsr_ref(x[:, best], sh, 10)
        assert abs(got["probability"] - ref) < 1e-10 and abs(got["benchmark"] - sr0) < 1e-12
    # no skill: DSR of the best of many pure-noise candidates is not close to 1
    noise = _panel(5, n=500, k=30, signal=0.0)
    s2 = noise.mean(0) / noise.std(0, ddof=1)
    assert inf.deflated_sharpe_ratio(noise[:, int(np.argmax(noise.mean(0)))], trial_sharpes=s2, n_trials=30)["probability"] < 0.95


@pytest.mark.parametrize("signal", [0.0, 0.0012])
def test_reality_check_and_spa_agree_with_independent_stationary_bootstrap_implementations(signal):
    from src.validation import multiple_testing as mt
    x = _panel(6, n=250, k=5, signal=signal)
    nb, block = 3000, 10.0
    rc = mt.white_reality_check(x, nb, block, seed=11)
    stat, p = rc_ref(x, nb, block, seed=99)
    assert abs(rc["statistic"] - stat) < 1e-12                                                   # the statistic is deterministic and must agree exactly
    tol = 4 * math.sqrt(2 * max(p, 0.02) * (1 - p) / nb) + 0.01
    assert abs(rc["p_value"] - p) < tol, (rc["p_value"], p, tol)
    spa = mt.hansen_spa(x, nb, block, seed=11)
    sstat, sp = spa_ref(x, nb, block, seed=99)
    assert abs(spa["statistic"] - sstat) < 0.05                                                  # sigma_k is itself a bootstrap quantity: agreement to bootstrap noise
    assert abs(spa["p_consistent"] - sp) < 4 * math.sqrt(2 * max(sp, 0.02) * (1 - sp) / nb) + 0.015, (spa["p_consistent"], sp)
    if signal == 0.0:
        assert rc["p_value"] > 0.02                                                              # no spurious certainty about pure noise
    else:
        assert rc["p_value"] < 0.05 and spa["p_consistent"] < 0.05


def test_the_block_sign_flip_permutation_test_equals_an_independent_implementation_with_the_same_draws():
    x = _panel(7, n=160, k=4, signal=0.0006)
    got = ee.permutation_max_t(x, n_perm=400, block=5, seed=21)
    assert abs(got["p_value"] - perm_ref(x, 400, 5, 21)) < 1e-12
    with pytest.raises(ValueError):
        ee.permutation_max_t(x[:20], n_perm=50)
    with pytest.raises(ValueError):
        ee.permutation_max_t(x, n_perm=50, block=100)


def test_cpcv_selection_counts_splits_and_paths_and_the_selection_rule_is_reproducible():
    x = _panel(8, n=420, k=5, signal=0.0015)
    r = ee.cpcv_selection(x, n_groups=6, n_test_groups=2, embargo=2, horizon=1)
    assert r["n_splits"] == math.comb(6, 2) and r["n_paths"] == math.comb(5, 1) and len(r["path_sharpes"]) == 5
    assert max(range(5), key=lambda i: r["selection_counts"][i]) == 0 and r["selection_gain"] > 0           # the planted candidate is chosen and out-of-sample beats the average candidate
    again = ee.cpcv_selection(x, n_groups=6, n_test_groups=2, embargo=2, horizon=1)
    assert again["oos_sharpe_selected"] == r["oos_sharpe_selected"]


def test_candidate_evidence_combines_the_pieces_consistently_and_flags_the_assumptions():
    x = _panel(9, n=300, k=6, signal=0.003)
    out = ee.candidate_evidence(x, lower=-0.1, upper=0.1, alpha=0.05, n_boot=300, seed=5)
    e_final = np.array([r["e_value"] for r in out["rows"]])
    ref = sq.e_bh(e_final, 0.05)
    assert out["sequential"]["e_bh"]["n_rejected"] == ref["n_rejected"] == sum(r["e_bh_rejected"] for r in out["rows"])
    mix = [sq.mixture_e_process(x[:, k], 0.0, -0.1, 0.1) for k in range(6)]
    assert np.allclose([r["log10_e"] for r in out["rows"]], [m.log_e[-1] / math.log(10) for m in mix])
    assert out["rows"][0]["e_bh_rejected"] and not any(r["e_bh_rejected"] for r in out["rows"][1:])      # the planted candidate and only it
    for key in ("white_reality_check", "hansen_spa", "hac_t_bh", "deflated_sharpe_best", "pbo_cscv", "cpcv_selection", "permutation_max_t"):
        assert out["fixed_sample"][key] is not None, key
    for key in ("white_reality_check", "hansen_spa", "hac_t_bh", "deflated_sharpe", "cpcv_selection", "permutation_max_t", "pbo_cscv", "e_bh"):
        a = out["assumptions"][key]
        assert {"guarantee", "null", "dependence", "moments"} <= set(a), key
    assert out["fixed_sample"]["deflated_sharpe_best"]["n_trials"] == 6
    more = ee.candidate_evidence(x, lower=-0.1, upper=0.1, n_boot=200, n_effective_trials=100)
    assert more["fixed_sample"]["deflated_sharpe_best"]["n_trials"] == 100 and more["fixed_sample"]["deflated_sharpe_best"]["benchmark"] > out["fixed_sample"]["deflated_sharpe_best"]["benchmark"]
    with pytest.raises(ValueError):
        ee.candidate_evidence(x[:20])
    bad = x.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        ee.candidate_evidence(bad)
    wide = x.copy()
    wide[5, 1] = 0.5
    with pytest.raises(ValueError):
        ee.candidate_evidence(wide, lower=-0.1, upper=0.1)                                           # bounds are declared in advance: an exceeding value is refused unless clip=True


def test_e_bh_on_final_e_values_of_dependent_candidates_controls_fdr_in_simulation():
    rng = np.random.default_rng(10)
    N, k, n = 300, 8, 200
    fdp = []
    for _ in range(N):
        common = rng.standard_normal((n, 1)) * 0.01
        x = 0.01 * rng.standard_normal((n, k)) + common                                                # k true nulls (mean zero), strongly correlated
        x[:, :2] += 0.004                                                                              # two non-nulls
        e = np.array([sq.mixture_e_process(x[:, j], 0.0, -0.15, 0.15).e[-1] for j in range(k)])
        r = sq.e_bh(e, 0.1)["rejected"]
        fdp.append(r[2:].sum() / max(r.sum(), 1))
    assert np.mean(fdp) - 2.58 * np.std(fdp, ddof=1) / math.sqrt(N) <= 0.1 * (k - 2) / k + 1e-9


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the prospective ledger
def test_ledger_evidence_thinning_uses_business_days_and_ignores_the_future():
    import pandas as pd

    class Reg:                                                         # a stub registry: ledger_evidence only calls ml.prospective.evaluate / _rows
        pass
    from src.ml import prospective as pr
    days = pd.bdate_range("2025-01-01", periods=60)
    ic = {str(d.date()): float(v) for d, v in zip(days, np.random.default_rng(1).uniform(-0.2, 0.4, 60))}
    orig_eval, orig_rows = pr.evaluate, pr._rows
    pr.evaluate = lambda reg, sv: {"ic_by_decision_first": ic}
    pr._rows = lambda reg, sv, kind: [{"decision_ts": d, "horizon": 5} for d in ic]
    try:
        out = ee.ledger_evidence(Reg(), "v1", horizon=1)
        assert out["thinning"] == 5 and out["n_used"] == 12 and out["classification"] == "prospective"          # committed horizon 5 forces non-overlapping windows although the reader asked for 1
        assert out["horizon_note"]
        used = pd.to_datetime(out["dates"])
        assert all(np.busday_count(a.date(), b.date()) >= 5 for a, b in zip(used[:-1], used[1:]))
        # no look-ahead: the e-process after k used decisions is unchanged when later ones are appended
        full = np.array(out["analysis"]["log_e_mixture"])
        pr.evaluate = lambda reg, sv: {"ic_by_decision_first": {d: v for d, v in list(ic.items())[:40]}}
        part = ee.ledger_evidence(Reg(), "v1", horizon=1)
        k = len(part["analysis"]["log_e_mixture"])
        assert np.allclose(np.array(part["analysis"]["log_e_mixture"]), full[:k])
        pr.evaluate = lambda reg, sv: {"ic_by_decision_first": {d: v for d, v in list(ic.items())[:8]}}
        few = ee.ledger_evidence(Reg(), "v1", horizon=1)
        assert few["eligibility"] == "insufficient"
    finally:
        pr.evaluate, pr._rows = orig_eval, orig_rows


@pytest.mark.xfail(strict=True, reason="S06.0.19: e_bonferroni has no METHOD_ASSUMPTIONS entry, and the /fdr API reply for it carries the e_bh entry (an FDR guarantee) under the key 'e_bonferroni' instead of its FWER guarantee")
def test_every_method_the_api_exposes_has_its_own_documented_assumptions():
    from src.webapp.sequential_api import SequentialApi
    assert "e_bonferroni" in sq.METHOD_ASSUMPTIONS
    out = SequentialApi(None, None).fdr({"procedure": "e_bonferroni", "values": [1.0, 5.0, 100.0, 3.0, 2.0]})
    entry = out["data"]["assumptions"]["e_bonferroni"] if "data" in out else out["assumptions"]["e_bonferroni"]
    assert "FWER" in str(entry.get("guarantee"))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ a real ledger (S06.0.17)
def _ledger(tmp_path, skill, n=30, seed=0, version="v1", late=0):
    import pandas as pd

    from src.ml import prospective as pr
    from src.ml import registry as rg
    reg = rg.Registry(tmp_path / "ml")
    rng = np.random.default_rng(seed)
    assets = [f"A{i}" for i in range(10)]
    ids = []
    for i in range(n + late):
        d = pd.Timestamp("2030-01-02") + pd.tseries.offsets.BDay(i)
        out = rng.normal(0, 0.02, 10)
        fc = skill * out + rng.normal(0, 0.02, 10)
        at = d.normalize().timestamp() + 9 * 3600 if i < n else d.normalize().timestamp() + 3 * 86400                    # after the first label day: a replay
        c = pr.commit(reg, strategy_version=version, decision_ts=d, universe_version="u", horizon=1, forecasts=dict(zip(assets, fc)), data_cutoff="2030-01-01", fit_cutoff="2029-12-28",
                      model_created="2029-12-29", actor="t", now=at)
        pr.settle(reg, c["commitment_id"], dict(zip(assets, out)), actor="s", now=at + 3 * 86400)
        ids.append((c["commitment_id"], dict(zip(assets, out)), dict(zip(assets, fc))))
    return reg, ids


def test_real_ledger_replays_are_excluded_commitments_are_immutable_and_revisions_do_not_rewrite_the_evidence(tmp_path):
    from src.ml import prospective as pr
    reg, ids = _ledger(tmp_path, 1.0, n=30, late=10, seed=3)
    out = ee.ledger_evidence(reg, "v1", horizon=1)
    assert out["n_settled"] == 30 and out["n_used"] == 30 and out["classification"] == "prospective"
    assert pr.counts(reg, "v1") is not None
    before = np.array(out["analysis"]["log_e_mixture"])
    cid, outcomes, fc = ids[0]
    # immutability: the same key with different content is refused and audited; nothing changes
    import pandas as pd
    with pytest.raises(pr.CommitmentConflict):
        pr.commit(reg, strategy_version="v1", decision_ts=pd.Timestamp("2030-01-02"), universe_version="u", horizon=1, forecasts={k: -v for k, v in fc.items()}, data_cutoff="2030-01-01",
                  fit_cutoff="2029-12-28", model_created="2029-12-29", actor="t", now=pd.Timestamp("2030-01-02").timestamp() + 9 * 3600)
    # a settlement revision is a new version: the evidence uses the FIRST vintage and is bit-identical afterwards
    pr.settle(reg, cid, {k: v + 0.5 for k, v in outcomes.items()}, reason="data correction", actor="s")
    after = np.array(ee.ledger_evidence(reg, "v1", horizon=1)["analysis"]["log_e_mixture"])
    assert np.array_equal(before, after)
    with pytest.raises(Exception):
        with reg.transaction() as c:
            c.execute("DELETE FROM commitments")                                                         # triggers refuse deletion
    with pytest.raises(Exception):
        with reg.transaction() as c:
            c.execute("UPDATE commitments SET forecasts='{}'")


def test_a_commitment_made_now_for_a_past_decision_date_is_a_replay_and_never_counts(tmp_path):
    import pandas as pd

    from src.ml import prospective as pr
    from src.ml import registry as rg
    reg = rg.Registry(tmp_path / "ml")
    c = pr.commit(reg, strategy_version="r", decision_ts=pd.Timestamp("2020-01-02"), universe_version="u", horizon=1, forecasts={"A": 1.0, "B": -1.0}, data_cutoff="2020-01-01", fit_cutoff="2019-12-01",
                  model_created="2019-12-02", actor="t")                                                  # real clock: far after the label window began
    assert c["classification"] == "replay"
    pr.settle(reg, c["commitment_id"], {"A": 0.01, "B": -0.01}, actor="s")
    out = ee.ledger_evidence(reg, "r", horizon=1)
    assert out["n_settled"] == 0 and out["eligibility"] == "insufficient"


def test_ledger_e_process_type_i_error_is_controlled_under_optional_stopping_for_no_skill_ledgers(tmp_path_factory):
    from src.validation.sequential_sim import wilson
    k, N = 0, 60
    for s in range(N):
        reg, _ = _ledger(tmp_path_factory.mktemp(f"l{s}"), 0.0, n=40, seed=100 + s)
        out = ee.ledger_evidence(reg, "v1", horizon=1, alpha=0.05)
        k += out["analysis"]["mixture"]["rejections"]["0.05"]["rejected"]
    assert wilson(k, N)[1] <= 0.12, k                                                                    # (60 ledgers only: the bound is loose; the full Ville check is in the core tests)


def test_hac_t_with_benjamini_hochberg_in_candidate_evidence_equals_an_independent_newey_west_and_bh():
    x = _panel(12, n=260, k=7, signal=0.0025)
    out = ee.candidate_evidence(x, lower=-0.1, upper=0.1, alpha=0.1, n_boot=100)
    n = x.shape[0]
    lag = max(1, int(round(n ** (1 / 3))))
    ts, ps = [], []
    for k in range(7):
        c = x[:, k] - x[:, k].mean()
        v = c @ c / n
        for j in range(1, lag + 1):
            v += 2 * (1 - j / (lag + 1)) * (c[j:] @ c[:-j]) / n
        t = x[:, k].mean() / math.sqrt(v / n)
        ts.append(t)
        ps.append(stats.norm.sf(t))
    assert np.allclose([r["hac_t"] for r in out["rows"]], ts, rtol=1e-10)
    order = np.argsort(ps)
    m = 7
    kmax = max([i + 1 for i, j in enumerate(order) if ps[j] <= (i + 1) / m * 0.1], default=0)
    expect = set(order[:kmax].tolist())
    assert {i for i, r in enumerate(out["rows"]) if r["bh_rejected"]} == expect and out["fixed_sample"]["hac_t_bh"]["n_rejected"] == kmax
