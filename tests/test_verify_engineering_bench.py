"""Independent verification of the benchmark / optimisation equality claims of MASTER_SPEC section 21 against the ACTUAL pre-optimisation source taken from git history (not against scripts/benchmark_reference.py,
which is the implementer's own copy): betting confidence sequence, BOCPD logsumexp, Hawkes fit, constrained QP, plus the memory claim. Speed-ups are measured on a shared machine and are reported, not asserted."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = "0ca38ef"


def _base_module(path: str, name: str):
    r = subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        pytest.skip("base commit not available")
    pkg = ".".join(Path(path).with_suffix("").parts[:-1])
    mod = types.ModuleType(f"{pkg}.{name}")
    mod.__package__ = pkg
    mod.__file__ = f"<base {path}>"
    sys.modules[mod.__name__] = mod
    exec(compile(r.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def base_seq():
    return _base_module("src/validation/sequential.py", "_base_sequential")


def _eq(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def test_betting_confidence_sequence_is_bit_identical_to_the_git_base_implementation_on_random_configs(base_seq):
    from src.validation import sequential as new
    rng = np.random.default_rng(2026)
    n_cfg = 0
    for trial in range(260):
        n = int(rng.integers(1, 350))
        grid = int(rng.integers(3, 130))
        every = int(rng.integers(1, 12))
        spacing = ["linear", "log"][int(rng.integers(0, 2))]
        lo, hi = (-1.0, 1.0) if rng.random() < 0.5 else (0.0, float(rng.uniform(0.5, 20)))
        kind = int(rng.integers(0, 4))
        x = rng.uniform(lo, hi, n) if kind == 0 else (np.full(n, hi) if kind == 1 else (np.full(n, lo) if kind == 2 else np.clip(rng.normal((lo + hi) / 2, (hi - lo) / 3, n), lo, hi)))
        alpha = float(rng.choice([0.01, 0.05, 0.2]))
        clip = bool(rng.random() < 0.3)
        if clip:
            x = x + rng.normal(0, 0.1 * (hi - lo), n)
        kw = dict(alpha=alpha, grid=grid, every=every, clip=clip, spacing=spacing)
        try:
            ref = base_seq.confidence_sequence_betting(x, lo, hi, **kw)
        except ValueError as e:
            with pytest.raises(ValueError):
                new.confidence_sequence_betting(x, lo, hi, **kw)
            continue
        for block in (1, 7, 50_000, 10 ** 9):                       # block sizes from "one row" to "whole table"
            cur = new.confidence_sequence_betting(x, lo, hi, block_cells=block, **kw)
            assert _eq(cur.lower, ref.lower) and _eq(cur.upper, ref.upper) and _eq(cur.estimate, ref.estimate) and np.array_equal(cur.times, ref.times), (trial, block, kw)
        n_cfg += 1
    assert n_cfg >= 200


def test_betting_confidence_sequence_peak_memory_claim_140mb_to_5mb(base_seq):
    from src.validation import sequential as new
    x = np.random.default_rng(1).uniform(-0.9, 0.9, 6000) + 0.1
    peaks = {}
    for name, fn in (("base", base_seq.confidence_sequence_betting), ("new", new.confidence_sequence_betting)):
        tracemalloc.start()
        res = fn(x, -1.0, 1.0, alpha=0.05, grid=401)
        peaks[name] = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        peaks[name + "_lower_sum"] = float(np.nansum(res.lower))
    print("peak MB (tracemalloc):", peaks)
    assert peaks["base_lower_sum"] == peaks["new_lower_sum"]
    assert 100 < peaks["base"] < 200 and peaks["new"] < 10


def test_lean_logsumexp_equals_scipy_within_tolerance_and_hands_special_cases_to_scipy():
    from scipy.special import logsumexp as sp
    from src.models import regime_bayes as rb
    rng = np.random.default_rng(3)
    worst_abs = worst_rel = 0.0
    for _ in range(3000):
        n = int(rng.integers(1, 400))
        a = rng.normal(0, 1, n) * 10 ** rng.uniform(-3, 3)
        a = a - rng.uniform(0, 800)
        r, s = rb.logsumexp(a), float(sp(a))
        worst_abs = max(worst_abs, abs(r - s))
        worst_rel = max(worst_rel, abs(r - s) / max(abs(s), 1e-300))
    print("lean vs scipy logsumexp: worst abs", worst_abs, "worst rel", worst_rel)
    assert worst_rel < 1e-14
    for a in ([], [-np.inf], [-np.inf, -np.inf], [np.inf, 1.0], [np.nan, 1.0], [0.0], [1e308, 1e308], [-1e308, -1e308], [-np.inf, 0.0], [710.0, 709.0], [-745.0, -746.0]):
        x = np.asarray(a, dtype=float)
        with np.errstate(all="ignore"):
            e = float(sp(x)) if x.size else float(sp(x))
            got = rb.logsumexp(x)
        assert (np.isnan(e) and np.isnan(got)) or got == e or abs(got - e) < 1e-12 * max(1, abs(e)), (a, got, e)
    assert rb.logsumexp(np.array([3, 4])) == pytest.approx(float(sp(np.array([3.0, 4.0]))))       # integer input accepted
    assert rb.logsumexp([[1.0, 2.0]] if False else [1.0, 2.0]) == pytest.approx(float(sp([1.0, 2.0])))


def test_bocpd_outputs_match_the_git_base_within_the_claimed_2e12_and_are_not_claimed_identical():
    from src.models import regime_bayes as new
    base = _base_module("src/models/regime_bayes.py", "_base_regime_bayes")
    worst = [0.0, 0.0]
    identical = True
    for seed, kind, n in ((2, "student_t", 600), (5, "student_t", 900), (7, "gaussian", 700), (9, "student_t", 400)):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(n)
        x[n // 2:] += 1.5
        outs = []
        for m in (base, new):
            try:
                prior = m.prior_from_sample(x[:100], kind=kind)
            except Exception:      # noqa: BLE001 - 'gaussian' may not be a kind name
                prior = m.prior_from_sample(x[:100], kind="student_t")
            o = m.run_bocpd(x, prior, m.ConstantHazard(100.0), max_run=300)
            outs.append(o)
        for f in ("cp_prob", "expected_run_length", "log_marginal", "truncated_mass"):
            a, b = np.asarray(getattr(outs[0], f), float), np.asarray(getattr(outs[1], f), float)
            d = np.nanmax(np.abs(a - b)) if a.size else 0.0
            rel = np.nanmax(np.abs(a - b) / np.maximum(np.abs(a), np.abs(b)).clip(1e-300))
            worst = [max(worst[0], float(d)), max(worst[1], float(rel))]
            identical &= bool(np.array_equal(a, b, equal_nan=True))
    print("BOCPD base vs new: worst abs", worst[0], "worst rel", worst[1], "bit-identical", identical)
    assert worst[0] < 1e-10 and worst[1] < 1e-10


def test_hawkes_fit_with_and_without_the_blas_context_equals_the_git_base_fit():
    from src.microstructure import hawkes as new
    from src.microstructure import hawkes_sim as hs
    base = _base_module("src/microstructure/hawkes.py", "_base_hawkes")
    p = new.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], [[2.0, 3.0], [4.0, 5.0]])
    data = hs.simulate_hawkes(p, T=150.0, seed=5)
    base_data = base.EventData(**{k: getattr(data, k) for k in ("times", "marks", "T")}) if hasattr(base, "EventData") and hasattr(data, "marks") else data
    f_new = new.fit_mle(data, kernel="exp")
    f_wrapped = new.fit_mle.__wrapped__(data, kernel="exp")
    f_base = base.fit_mle(base_data, kernel="exp")
    for a, b in ((f_new, f_wrapped), (f_new, f_base)):
        assert np.array_equal(a.params.mu, b.params.mu) and np.array_equal(a.params.alpha, b.params.alpha) and np.array_equal(np.asarray(a.params.beta), np.asarray(b.params.beta))
        assert a.loglik == b.loglik


_QP = textwrap.dedent('''
    import json, sys, time
    import numpy as np, pandas as pd
    from src.portfolio.engine import core
    out = []
    for n in (10, 25, 50, 80):
        rng = np.random.default_rng(6)
        a = rng.standard_normal((n, n)) * 0.05
        cov = pd.DataFrame(a @ a.T + np.eye(n) * 0.01, index=[f"A{i}" for i in range(n)], columns=[f"A{i}" for i in range(n)])
        mu = pd.Series(rng.standard_normal(n) * 0.01, index=cov.index)
        cons = core.EngineConstraints(min_weight=-0.1, max_weight=0.2, gross_leverage=1.6, net_exposure=1.0)
        obj = core.Objective(cov=cov, mu=mu, risk_aversion=5.0)
        t_plain, t_ctx, w_plain, w_ctx = [], [], None, None
        for rep in range(3):
            order = ("plain", "ctx") if rep % 2 == 0 else ("ctx", "plain")
            for tag in order:
                t = time.perf_counter()
                if tag == "plain":
                    w_plain = core._solve(obj, cons, tol=1e-7).weights.to_numpy(); t_plain.append(time.perf_counter() - t)
                else:
                    w_ctx = core.solve(obj, cons).weights.to_numpy(); t_ctx.append(time.perf_counter() - t)
        out.append({"n": n, "plain_ms": sorted(t_plain)[1] * 1e3, "ctx_ms": sorted(t_ctx)[1] * 1e3, "plain_all_ms": [round(x * 1e3, 1) for x in t_plain], "ctx_all_ms": [round(x * 1e3, 1) for x in t_ctx],
                    "max_abs_diff": float(np.max(np.abs(w_plain - w_ctx))), "identical": bool(np.array_equal(w_plain, w_ctx))})
    print(json.dumps(out))
''')


@pytest.mark.parametrize("omp", ["4"])
def test_constrained_qp_with_the_single_thread_context_gives_the_same_weights_and_the_speedup_is_reported(omp):
    env = {**os.environ, "OMP_NUM_THREADS": omp}
    env.pop("OPENBLAS_NUM_THREADS", None)
    load = os.getloadavg()[0]
    r = subprocess.run([sys.executable, "-c", _QP], cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    rows = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"load average at start {load:.1f}")
    for row in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, "speed-up x%.2f" % (row["plain_ms"] / row["ctx_ms"]))
        assert row["max_abs_diff"] < 1e-11, row
    assert [r["identical"] for r in rows][:2] == [True, True] or all(r["max_abs_diff"] < 1e-12 for r in rows)
