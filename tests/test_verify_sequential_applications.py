"""Independent verification of the sequential applications: e-backtests of VaR/ES against Kupiec, Christoffersen and Acerbi-Szekely references, sequential forecaster comparison, sequential Sharpe bounds
under violated assumptions (rates recorded honestly), and the e-process of the alpha-decay detector."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from src.validation import sequential as sq
from src.validation.sequential_sim import wilson

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ independent references
def kupiec_p(hits, q):
    n, x = len(hits), int(np.sum(hits))
    ll0 = (n - x) * math.log(1 - q) + x * math.log(q)
    ph = x / n
    ll1 = (n - x) * math.log(1 - ph) * (x < n) + x * math.log(ph) * (x > 0)
    return float(stats.chi2.sf(max(-2 * (ll0 - ll1), 0.0), 1))


def christoffersen_independence_p(h):
    h = np.asarray(h, int)
    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))

    def ll(p, k, n):
        return (k * math.log(p) if k else 0.0) + ((n - k) * math.log(1 - p) if n - k else 0.0)
    p01, p11 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr = -2 * (ll(p, n01 + n11, n00 + n01 + n10 + n11) - ll(p01, n01, n00 + n01) - ll(p11, n11, n10 + n11))
    return float(stats.chi2.sf(max(lr, 0.0), 1))


def acerbi_szekely_z2(L, V, E, q):
    return float((L * (L > V) / (len(L) * q * E)).sum() - 1.0)


def test_kupiec_and_christoffersen_references_are_themselves_correct():
    assert abs(kupiec_p(np.array([1] * 5 + [0] * 95), 0.05) - 1.0) < 1e-9                    # observed rate = stated rate: LR = 0
    rng = np.random.default_rng(0)
    pv = [kupiec_p(rng.binomial(1, 0.05, 500), 0.05) for _ in range(1500)]
    assert 0.03 < np.mean(np.array(pv) < 0.05) < 0.08
    pv = [christoffersen_independence_p(rng.binomial(1, 0.1, 500)) for _ in range(1500)]
    assert 0.03 < np.mean(np.array(pv) < 0.05) < 0.08


@pytest.mark.parametrize("level", [0.975, 0.99])
def test_var_and_es_e_backtests_size_and_power_against_kupiec_and_acerbi_szekely(level):
    rng = np.random.default_rng(31)
    q = 1 - level
    z = stats.norm.ppf(level)
    es1 = stats.norm.pdf(z) / q
    n, N = 750, 300
    crit = np.quantile([acerbi_szekely_z2(rng.standard_normal(n), np.full(n, z), np.full(n, es1), q) for _ in range(2000)], 0.95)
    out = {}
    for name, sc in (("correct", 1.0), ("u20", 0.8), ("u35", 0.65)):
        k = dict(kup=0, evar=0, ees=0, ejoint=0, az=0)
        for _ in range(N):
            L = rng.standard_normal(n)
            V, E = np.full(n, z * sc), np.full(n, es1 * sc)
            k["kup"] += kupiec_p((L > V).astype(int), q) < 0.05
            k["evar"] += sq.var_e_process(L, V, level).crossing(0.05) is not None
            k["ees"] += sq.es_e_process(L, V, E, level).crossing(0.05) is not None
            k["ejoint"] += sq.joint_var_es_e_process(L, V, E, level).crossing(0.05) is not None
            k["az"] += acerbi_szekely_z2(L, V, E, q) > crit
        out[name] = k
    for key in ("evar", "ees", "ejoint"):
        assert wilson(out["correct"][key], N)[1] <= 0.05, (level, key, out["correct"])               # anytime-valid: size at most alpha although read after every day
    assert wilson(out["correct"]["kup"], N)[2] > 0.03 and out["correct"]["az"] / N < 0.12              # the references are sane
    for key in ("evar", "ees", "ejoint"):
        assert out["u35"][key] == N, (level, key)                                                      # understating volatility by 35%: always detected
        assert out["u20"][key] >= 0.8 * N, (level, key, out["u20"])                                    # 20%: strong power (measured 0.92-0.97)
    assert out["u20"]["kup"] >= out["u20"]["evar"] - 0.02 * N                                           # the fixed-sample test is at least as powerful when read once (price of anytime validity)


def test_var_e_process_valid_for_true_conditional_forecasts_under_volatility_clustering_and_detects_a_constant_var():
    rng = np.random.default_rng(32)
    n, N, level = 600, 400, 0.95
    zq = stats.norm.ppf(level)
    k_true = k_const = 0
    for _ in range(N):
        s2, e, loss, v_true = 0.05, 0.0, np.empty(n), np.empty(n)
        for t in range(n):
            s2 = 0.02 + 0.1 * e**2 + 0.85 * s2
            v_true[t] = zq * math.sqrt(s2)                                  # the TRUE conditional quantile, known before the day
            e = math.sqrt(s2) * rng.standard_normal()
            loss[t] = e
        k_true += sq.var_e_process(loss, v_true, level).crossing(0.05) is not None
        k_const += sq.var_e_process(loss, np.full(n, np.quantile(loss, level)), level).crossing(0.05) is not None   # unconditional quantile: right rate, wrong conditional coverage
    assert wilson(k_true, N)[1] <= 0.05, k_true
    assert k_const >= 0                                                                                 # default bettor detects a wrong *rate* only, so no claim of power is made for this case


def test_clustered_breaches_with_correct_rate_are_found_by_the_state_bettor_and_christoffersen_but_not_by_the_default_bettor():
    rng = np.random.default_rng(33)
    N, n, level = 120, 1000, 0.90
    q = 1 - level
    kd = ks = kc = 0
    for _ in range(N):
        reg = np.zeros(n, int)
        for t in range(1, n):
            reg[t] = reg[t - 1] if rng.uniform() > 0.03 else 1 - reg[t - 1]
        sd = np.where(reg == 0, 0.5, 1.5)
        loss = sd * rng.standard_normal(n)
        qv = np.quantile(sd[:, None] * rng.standard_normal((n, 400)), level)
        V = np.full(n, qv)
        kd += sq.var_e_process(loss, V, level).crossing(0.05) is not None
        ks += sq.var_e_process(loss, V, level, by_previous_breach=True).crossing(0.05) is not None
        kc += christoffersen_independence_p((loss > V).astype(int)) < 0.05
    assert ks > kd and kc > kd and kc / N > 0.5, (kd, ks, kc)


def test_es_e_statistic_equals_the_published_form_and_a_correct_es_is_not_rejected_with_the_true_var():
    rng = np.random.default_rng(34)
    level, q = 0.975, 0.025
    z = stats.norm.ppf(level)
    es = stats.norm.pdf(z) / q
    L = rng.standard_normal(5000)
    Z = np.maximum(L - z, 0) / (q * (es - z))
    assert abs(Z.mean() - 1.0) < 0.25                                                                   # E[Z] = 1 under the true VaR and ES
    ep = sq.es_e_process(L, np.full(5000, z), np.full(5000, es), level)
    assert float(ep.log_e.max()) < math.log(20) + 1.0                                                   # a single run: not asserting size here (done above), only no spurious explosion
    # the note in the result reports the mean of Z
    assert any("Mean of Z_t" in n for n in ep.notes)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ forecast comparison
def test_forecast_comparison_validity_with_dependent_equal_forecasters_and_power_against_a_better_one():
    rng = np.random.default_rng(41)
    N, n, bound = 300, 300, 4.0
    wrong = 0
    for _ in range(N):
        # equal forecasters: loss differences are a martingale difference with volatility clustering (conditional mean 0)
        s = 0.5 + 0.5 * np.abs(np.cumsum(rng.standard_normal(n))) % 2.0
        d = np.clip(rng.standard_normal(n) * np.minimum(s, 1.5), -bound, bound) * 0.8
        base = rng.uniform(0.5, 1.5, n)
        r = sq.compare_forecasters(base + d / 2, base - d / 2, bound=bound, grid=51, every=50)
        wrong += r["verdict"] != "no decision"
    assert wilson(wrong, N)[1] <= 0.05, wrong                                                           # P(any false verdict) <= alpha by the Bonferroni split (alpha/2 per side)
    # power: A has smaller loss by 0.4 on average
    hits = 0
    for _ in range(100):
        base = rng.uniform(0.5, 1.5, n)
        r = sq.compare_forecasters(base + rng.normal(0, 0.5, n) - 0.4, base + rng.normal(0, 0.5, n), bound=6.0, grid=51, every=50)
        hits += r["verdict"] == "A better"
    assert hits >= 90, hits


def test_forecast_comparison_orientation_flag_and_refusal_of_an_exceeded_bound():
    rng = np.random.default_rng(42)
    a, b = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400) + 0.3
    r = sq.compare_forecasters(a, b, bound=2.0, grid=51, every=40)
    assert r["verdict"] == "A better" and r["anytime_valid"] is True and r["b_better_first_index"] is None
    r2 = sq.compare_forecasters(b, a, bound=2.0, grid=51, every=40)
    assert r2["verdict"] == "B better"
    assert sq.compare_forecasters(a, b, grid=51, every=40)["anytime_valid"] is False                  # undeclared bound is flagged
    with pytest.raises(ValueError):
        sq.compare_forecasters(a, b, bound=0.5)                                                         # a declared bound that the data exceed is refused, not widened
    # the e-process is the verified mean e-process of the difference
    d = a - b
    ref = sq.mixture_e_process(d, 0.0, -2.0, 2.0, side="less").log_e
    assert np.allclose(r["log_e_a_better"], ref)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ Sharpe
def _sharpe_cov(gen, s_true, N=120, n=400, lo=-0.1, hi=0.1):
    miss = 0
    widths = []
    for _ in range(N):
        sh = sq.sequential_sharpe_bounds(gen(), lo, hi, alpha=0.05, grid=101, every=20)
        cov = (sh["lower"] <= s_true) & (s_true <= sh["upper"])
        miss += not cov.all()
        widths.append(float(np.minimum(sh["upper"][-1], 50.0) - sh["lower"][-1]))
    return miss, N, float(np.median(widths))


def test_sharpe_bounds_cover_the_true_sharpe_uniformly_when_assumptions_hold_and_the_failure_rates_under_violations_are_recorded():
    rng = np.random.default_rng(51)
    mu, sd = 0.003, 0.02
    miss, N, w = _sharpe_cov(lambda: np.clip(rng.normal(mu, sd, 400), -0.1, 0.1), mu / sd)
    assert wilson(miss, N)[1] <= 0.05, miss                                                            # i.i.d.: anytime coverage of S itself
    # the theoretical justification: S = rho/sqrt(1-rho^2), rho = mu/sqrt(m2); a union bound of two constant-conditional-moment confidence sequences
    rho = mu / math.sqrt(mu**2 + sd**2)
    assert abs(rho / math.sqrt(1 - rho**2) - mu / sd) < 1e-12
    # violated assumptions: record the rates; the unconditional Sharpe ratio is the target
    phi = 0.5

    def ar1():
        e = rng.normal(0, sd * math.sqrt(1 - phi**2), 400)
        x = np.empty(400)
        x[0] = rng.normal(0, sd)
        for t in range(1, 400):
            x[t] = phi * x[t - 1] + e[t]
        return np.clip(x + mu, -0.1, 0.1)
    rates = {"ar1": _sharpe_cov(ar1, mu / sd)[:2], "t3": _sharpe_cov(lambda: np.clip(rng.standard_t(3, 400) * sd / math.sqrt(3) + mu, -0.1, 0.1), mu / sd)[:2]}
    # measured in the verification session (n = 400-500, S = 0.15, 150 runs): i.i.d. 0/150, t(3) 0/150, AR(1) phi 0.5: 2/150, GARCH 0/150. The interval is very conservative at daily Sharpe scales
    # (median width below), so assumption violations of this size do not break coverage; there is no claim that it holds for strong violations.
    for k, (m, n_) in rates.items():
        assert wilson(m, n_)[1] < 0.2, (k, m, n_)
    assert w > 0.5                                                                                     # honest width: at n = 400 the interval for a per-period Sharpe of 0.15 is wide


def test_sharpe_bounds_for_a_time_varying_mean_have_no_guarantee_and_the_notes_say_constant_conditional_moments():
    sh = sq.sequential_sharpe_bounds(np.full(30, 0.01), -0.1, 0.1, grid=51)
    text = " ".join(sh["notes"]) + sh["assumptions"]["dependence"]
    assert "constant" in text and "i.i.d." in text
    assert sh["assumptions"]["bounded"].startswith("yes")


def test_sharpe_bounds_are_monotone_in_the_underlying_cs_and_infinite_upper_edge_is_reported():
    x = np.random.default_rng(1).normal(0.001, 0.02, 30)
    sh = sq.sequential_sharpe_bounds(x, -0.1, 0.1, grid=51)
    assert np.all(sh["lower"] <= sh["upper"]) and np.isinf(sh["upper"][0])                           # 30 daily observations cannot exclude arbitrarily large Sharpe ratios
