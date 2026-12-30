"""Independent verification (Wave 3s) of P26.00.04 (panel intervals, report builder, API) and P28.8.04 (selection-leakage test). Synthetic data only; own seeds; simulation recovery, not empirical evidence."""
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.validation import inference_report as ir
from src.validation import selection_leakage as sl
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401


# ----------------------------------------------------------------------------------------------------------------- P26.00.04 numeric oracle
def _oracle_se(x, e, t, cluster):
    """Plain-python CR1 oracle: V = G/(G-1) sum_g (sum_{i in g} r_i)^2, two-way = V_e + V_t - V_white (White = n/(n-1) sum r^2)."""
    n = len(x)
    m = sum(x) / n
    r = [v - m for v in x]
    def one(lab):
        d = {}
        for ri, l in zip(r, lab):
            d[l] = d.get(l, 0.0) + ri
        g = len(d)
        return g / (g - 1) * sum(s * s for s in d.values())
    white = n / (n - 1) * sum(ri * ri for ri in r)
    v = {"entity": lambda: one(e), "time": lambda: one(t), "none": lambda: white, "two_way": lambda: one(e) + one(t) - white}[cluster]()
    return (v ** 0.5) / n


@pytest.mark.parametrize("unbalanced", [False, True])
@pytest.mark.parametrize("cluster", ["entity", "time", "two_way", "none"])
def test_panel_se_equals_python_oracle_and_statsmodels(cluster, unbalanced):
    import statsmodels.api as sm
    rng = np.random.default_rng(31_000_001)
    G, T = 11, 14
    ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
    x = 1 + rng.normal(size=G)[ent] + rng.normal(size=T)[per] + rng.normal(size=G * T)
    if unbalanced:
        k = rng.random(G * T) > 0.3
        x, ent, per = x[k], ent[k], per[k]
    r = ir.panel_interval(x, ent, per, cluster)
    assert r["se"] == pytest.approx(_oracle_se(x.tolist(), ent.tolist(), per.tolist(), cluster), rel=1e-12)
    X = np.ones((len(x), 1))
    kw = {"entity": dict(cov_type="cluster", cov_kwds={"groups": ent}), "time": dict(cov_type="cluster", cov_kwds={"groups": per}),
          "two_way": dict(cov_type="cluster", cov_kwds={"groups": np.column_stack([ent, per])}), "none": dict(cov_type="HC1")}[cluster]
    assert r["se"] == pytest.approx(float(sm.OLS(x, X).fit(**kw).bse[0]), rel=1e-9)
    assert r["estimate"] == pytest.approx(float(x.mean()), rel=1e-14)
    assert r["upper"] - r["estimate"] == pytest.approx(r["estimate"] - r["lower"], rel=1e-12)


def _cover(G, T, kind, R, seed0, cluster, unbalanced=False):
    hit = n = 0
    for i in range(R):
        rng = np.random.default_rng(seed0 + i)
        ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
        if kind == "both":
            x = 1 + rng.normal(size=G)[ent] + rng.normal(size=T)[per] + rng.normal(size=G * T)
        elif kind == "ar1_within":
            e = rng.normal(size=(G, T + 50)); y = np.zeros_like(e)
            for t in range(1, T + 50):
                y[:, t] = 0.7 * y[:, t - 1] + e[:, t]
            x = 1 + y[:, 50:].reshape(-1)
        else:
            x = 1 + rng.normal(size=G)[ent] + rng.normal(size=G * T)
        if unbalanced:
            k = rng.random(G * T) > 0.35
            x, ent, per = x[k], ent[k], per[k]
        if len(np.unique(ent)) < 5 or len(np.unique(per)) < 5:
            continue
        r = ir.panel_interval(x, ent, per, cluster)
        hit += r["lower"] <= 1.0 <= r["upper"]
        n += 1
    return hit / n, n


@pytest.mark.parametrize("G,T,kind,cluster,lo,hi", [(30, 30, "both", "two_way", 0.93, 0.97), (30, 30, "both", "none", 0.0, 0.55), (30, 30, "both", "entity", 0.0, 0.90),
                                                     (5, 40, "entity_effect", "entity", 0.92, 0.97), (6, 40, "ar1_within", "entity", 0.92, 0.97), (10, 30, "ar1_within", "entity", 0.92, 0.97)])
def test_panel_coverage_with_own_seeds(G, T, kind, cluster, lo, hi):
    c, n = _cover(G, T, kind, 600, 6_660_000 + 7 * G, cluster)
    assert lo <= c <= hi, (c, n)


def test_unbalanced_panel_coverage_two_way():
    c, n = _cover(30, 30, "both", 600, 6_670_000, "two_way", unbalanced=True)
    assert 0.93 <= c <= 0.975, (c, n)


def test_fewer_than_five_clusters_is_refused_but_exactly_five_is_accepted():
    rng = np.random.default_rng(1)
    for G, ok in ((4, False), (5, True)):
        ent, per = np.repeat(np.arange(G), 20), np.tile(np.arange(20), G)
        x = rng.normal(size=G * 20)
        if ok:
            assert ir.panel_interval(x, ent, per, "entity")["clusters"] == 5
        else:
            with pytest.raises(InferenceError):
                ir.panel_interval(x, ent, per, "entity")


# ----------------------------------------------------------------------------------------------------------------- P26.00.04 pins (real defects)
@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, Wave 3s): two-way variance V_e + V_t - V_white is clamped at 0 (max(v, 0.0)), so a negative estimate returns a ZERO-WIDTH interval [m, m] with se = 0 and the stamp of a valid cluster-robust interval; it must be refused or repaired (eigenvalue fix), never reported as exact")
def test_pin_two_way_negative_variance_does_not_return_a_zero_width_interval():
    G, T = 5, 40
    rng = np.random.default_rng(5555237)             # first replication of the verifier's study with se == 0
    ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
    x = 1 + rng.normal(size=G)[ent] + rng.normal(size=G * T)
    try:
        r = ir.panel_interval(x, ent, per, "two_way")
    except InferenceError:
        return
    assert r["upper"] > r["lower"] and r["se"] > 0


def _stamp(**kw):
    return {"method": "hac", "lag": 3, "block": None, "cluster": None, "level": 0.95, **kw}


@pytest.mark.parametrize("bad", [{"lag": True}, {"lag": -3}, {"lag": "abc"}, {"lag": float("nan")}, {"lag": 3.5}, {"level": 7}, {"method": "stationary_bootstrap", "lag": None, "block": 0},
                                 {"method": "stationary_bootstrap", "lag": None, "block": -2}, {"method": "cluster", "lag": None, "cluster": "zzz"}])
@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, Wave 3s): build_report checks only that the lag/block/cluster is PRESENT (not None); a hand-written stamp with lag=True, -3, 'abc', NaN, 3.5, block<=0, an unknown cluster kind or level 7 is accepted and printed as the inference line, although inference_stamp refuses every one of them")
def test_pin_report_builder_validates_the_stamp_it_is_given(bad):
    with pytest.raises(InferenceError):
        ir.build_report("P4", [{"name": "a", "estimate": 0.1, "inference": _stamp(**bad)}])


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, Wave 3s): build_report accepts estimate None, a string or NaN: a 'result' with no number passes the protocol check")
@pytest.mark.parametrize("est", [None, "abc", float("nan")])
def test_pin_report_builder_requires_a_finite_numeric_estimate(est):
    with pytest.raises(InferenceError):
        ir.build_report("P4", [{"name": "a", "estimate": est, "inference": _stamp()}])


def test_report_builder_refuses_missing_and_incomplete_stamps_and_unreasoned_iid():
    for s in (None, {}, {"method": "nope"}, {"method": "hac"}, {"method": "stationary_bootstrap", "block": None}, {"method": "cluster"}, {"method": "iid"}, {"method": "diebold_mariano", "lag": None}):
        with pytest.raises(InferenceError):
            ir.build_report("P", [{"name": "a", "estimate": 1.0, "inference": s}])
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "a", "estimate": 1.0}])
    ok = ir.build_report("P", [{"name": "a", "estimate": 1.0, "lower": 0.5, "upper": 1.5, "inference": ir.inference_stamp("hac", lag=4)}])
    assert "hac, lag 4" in ok["results"][0]["inference_line"]


def test_iid_stamp_refused_on_serially_correlated_series_with_ar1_half():
    rng = np.random.default_rng(424242)
    e = rng.normal(size=600); x = np.zeros(600)
    for t in range(1, 600):
        x[t] = 0.5 * x[t - 1] + e[t]
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", reason="claimed independent", series=x)
    assert ir.inference_stamp("iid", reason="white noise by construction", series=e)["method"] == "iid"


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, Wave 3s): an inference_stamp('iid', reason=...) WITHOUT a series is accepted for anything (the serial-correlation guard is optional) and build_report never re-runs the guard on the result; the 'iid refused on serially dependent series' protocol is enforceable only if the caller volunteers the series")
def test_pin_iid_stamp_without_series_is_not_accepted_silently():
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", reason="trust me")


# ----------------------------------------------------------------------------------------------------------------- P26.00.04 enforcement inventory
def test_nothing_in_the_repository_outside_the_adapter_calls_build_report():
    """FACT, not a defect pin: the report builder and stamps are used only by the inference API, the registry and the studies; no programme result producer routes through them."""
    import pathlib, re
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    users = set()
    for p in root.rglob("*.py"):
        s = p.read_text(encoding="utf-8")
        if re.search(r"inference_report|inference_stamp", s) and p.name not in ("inference_report.py",):
            users.add(str(p.relative_to(root)))
    assert users == {"validation/assumption_registry.py", "validation/inference_studies.py", "webapp/inference_api.py"}, users


# ----------------------------------------------------------------------------------------------------------------- P26.00.04 API
def _panel_body(seed=3, G=8, T=10):
    rng = np.random.default_rng(seed)
    ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
    return {"values": (1 + rng.normal(size=G)[ent] + rng.normal(size=G * T)).tolist(), "entity": [f"e{i}" for i in ent], "period": [f"t{i}" for i in per], "cluster": "two_way"}


def test_panel_route_equals_the_library_and_refuses_bad_bodies(app):  # noqa: F811
    from src.webapp.api import ApiError
    b = _panel_body()
    r = post(app, "panel_interval", b)
    ref = ir.panel_interval(b["values"], b["entity"], b["period"], "two_way")
    for k in ("estimate", "lower", "upper", "se"):
        assert r[k] == ref[k]
    bad = [{**b, "extra": 1}, {**b, "cluster": "hac"}, {**b, "level": 1.5}, {**b, "level": True}, {**b, "values": "1,2,3"}, {**b, "values": [True] * len(b["values"])}, {**b, "entity": [1.5] * len(b["values"])},
           {**b, "entity": [True] * len(b["values"])}, {**b, "entity": [None] * len(b["values"])}, {**b, "entity": [["a"]] * len(b["values"])}, {**b, "period": b["period"][:-1]}, {**b, "values": b["values"][:-1] + [None]},
           {**b, "entity": ["x" * 41] * len(b["values"])}, {k: v for k, v in b.items() if k != "values"}, {**b, "values": [float("nan")] + b["values"][1:]}]
    for body in bad:
        with pytest.raises(ApiError):
            post(app, "panel_interval", body)
    dup = {**b, "entity": ["a"] * len(b["values"]), "period": ["p"] * len(b["values"])}
    with pytest.raises(ApiError):
        post(app, "panel_interval", dup)


def test_http_duplicate_keys_nan_and_wrong_types_on_the_panel_and_report_routes(app):  # noqa: F811
    from src.webapp import server
    run = server.start(app, "127.0.0.1", 0)
    try:
        def call(path, raw):
            req = urllib.request.Request(run.url + "api/inference/" + path, data=raw, method="POST", headers={"Content-Type": "application/json", "X-Token": run.token})
            try:
                return urllib.request.urlopen(req, timeout=30).status
            except urllib.error.HTTPError as e:
                return e.code
        b = _panel_body()
        assert call("panel_interval", json.dumps(b).encode()) == 200
        s = json.dumps(b)
        assert call("panel_interval", s.replace('"cluster": "two_way"', '"cluster": "two_way", "cluster": "none"').encode()) == 400
        assert call("panel_interval", s.replace('"cluster"', '"values": [1], "cluster"').encode()) == 400
        assert call("panel_interval", s.replace(b["values"].__repr__()[1:6].encode().decode(), "NaN", 1).encode()) == 400
        assert call("panel_interval", b"[1]") == 400
        rep = {"programme": "P4", "results": [{"name": "a", "estimate": 0.1, "inference": {"method": "hac", "lag": 3}}]}
        assert call("report", json.dumps(rep).encode()) == 200
        assert call("report", b'{"programme":"P","programme":"Q","results":[]}') == 400
        assert call("report", json.dumps({**rep, "results": [{"name": "a", "estimate": 0.1}]}).encode()) == 400
        assert call("report", json.dumps({**rep, "extra": 1}).encode()) == 400
    finally:
        run.stop()


# ----------------------------------------------------------------------------------------------------------------- P28.8.04
def _mk(seed, n=240, p=8, beta=1.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, X[:, :2] @ np.array([beta, beta / 2]) + rng.standard_normal(n)


def _topk(X, y, idx, k=2):
    Z = (X[idx] - X[idx].mean(0)) / (X[idx].std(0) + 1e-12)
    return sorted(np.argsort(-np.abs((Z * (y[idx] - y[idx].mean())[:, None]).mean(0)))[:k].tolist())


def _ridge_cv(A, b, grid=(0.01, 0.1, 1, 10, 100)):
    cut = int(0.7 * len(A))
    return min(grid, key=lambda lam: np.mean((b[cut:] - A[cut:] @ np.linalg.solve(A[:cut].T @ A[:cut] + lam * np.eye(A.shape[1]), A[:cut].T @ b[:cut])) ** 2))


def clean_pipe(X, y, n):
    s = _topk(X, y, np.arange(n))
    return {"selected": s, "settings": {"lam": _ridge_cv(X[:n][:, s], y[:n]), "mu": X[:n].mean(0)}}


def leak_whole_sample_selection_then_cv(X, y, n):
    s = _topk(X, y, np.arange(len(X)))
    return {"selected": s, "settings": {"lam": _ridge_cv(X[:n][:, s], y[:n])}}


def leak_target_derived_selection(X, y, n):
    Z = (X - X[:n].mean(0)) / (X[:n].std(0) + 1e-12)
    return {"selected": sorted(np.argsort(-np.abs((Z * (y - y.mean())[:, None]).mean(0)))[:2].tolist())}


def leak_global_scaling_reported(X, y, n):
    return {"selected": _topk(X, y, np.arange(n)), "settings": {"mu": X.mean(0), "sd": X.std(0)}}


def leak_tuning_on_test(X, y, n):
    A, b, At, bt = X[:n], y[:n], X[n:], y[n:]
    return {"settings": {"lam": min((0.01, 0.1, 1, 10, 100), key=lambda lam: np.mean((bt - At @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)) ** 2))}}


def test_no_false_alarm_on_clean_pipelines_over_500_replications():
    bad = 0
    for i in range(500):
        rng = np.random.default_rng(8_800_000 + i)
        n, p, beta = int(rng.choice([120, 240, 400])), int(rng.choice([4, 8, 20])), float(rng.choice([0.0, 0.3, 1.0, 3.0]))
        X, y = _mk(8_800_000 + i, n, p, beta)
        for pipe in (clean_pipe, sl.clean_screen, sl.clean_tuning):
            st = sl.selection_leakage_test(pipe, X, y, int(n * 2 / 3), 3, i)["status"]
            bad += st == "leak_detected"
    assert bad == 0                                   # 1500 clean runs: the test is exact (size 0) for deterministic pipelines


def test_module_planted_leaks_are_detected_in_every_one_of_500_replications():
    miss = 0
    for i in range(500):
        rng = np.random.default_rng(8_800_000 + i)
        n, p, beta = int(rng.choice([120, 240, 400])), int(rng.choice([4, 8, 20])), float(rng.choice([0.0, 0.3, 1.0, 3.0]))
        X, y = _mk(8_800_000 + i, n, p, beta)
        for pipe in (sl.leaky_screen, sl.leaky_tuning):
            miss += sl.selection_leakage_test(pipe, X, y, int(n * 2 / 3), 3, i)["status"] != "leak_detected"
    assert miss == 0


@pytest.mark.parametrize("pipe", [leak_global_scaling_reported])
def test_global_standardisation_whose_constants_are_part_of_the_output_is_always_detected(pipe):
    for i in range(100):
        X, y = _mk(9_100_000 + i)
        assert sl.selection_leakage_test(pipe, X, y, 160, 3, i)["status"] == "leak_detected"


def test_generic_whole_sample_selection_has_limited_power_at_strong_signal_and_it_is_measured():
    """MEASURED LIMITATION (not hidden): a whole-sample selector that returns only the selected set passes the future-scramble battery often when the signal is strong, because the same top features win
    on every scrambled copy. Verifier measurement (600 draws of (n, p, beta in {0, .3, 1, 3}), seeds 8_800_000 + i): detection beta=0: 100%, 0.3: 95%, 1: 44%, 3: 20-25% (selection-only output)."""
    det = {0.3: 0, 3.0: 0}
    tot = {0.3: 0, 3.0: 0}
    for i in range(150):
        for beta in (0.3, 3.0):
            X, y = _mk(9_200_000 + i, 240, 8, beta)
            tot[beta] += 1
            det[beta] += sl.selection_leakage_test(lambda X_, y_, n_: {"selected": _topk(X_, y_, np.arange(len(X_)))}, X, y, 160, 3, i)["status"] == "leak_detected"
    assert det[0.3] / tot[0.3] > 0.85
    assert det[3.0] / tot[3.0] < 0.5                 # documents the blind spot: a pass is NOT evidence of no leak


def test_structural_audit_catches_whole_sample_fits_with_certainty_and_passes_clean():
    X, y = _mk(77, 240, 8, 3.0)
    assert sl.structural_leakage_audit(sl.structural_leaky, X, y, 160)["status"] == "leak_detected"
    assert sl.structural_leakage_audit(sl.structural_clean, X, y, 160)["status"] == "passed"


def test_hyperparameters_and_selected_set_unchanged_by_scrambling_for_a_clean_pipeline():
    X, y = _mk(5, 240, 8, 1.0)
    base = clean_pipe(X, y, 160)
    for seed in range(5):
        X2, y2 = sl.scramble_rows(X, y, 160, seed)
        out = clean_pipe(X2, y2, 160)
        assert out["selected"] == base["selected"] and out["settings"]["lam"] == base["settings"]["lam"]


# ----------------------------------------------------------------------------------------------------------------- P26.00.04 AR(1) phi = 0.5 criterion, own seeds
def _ar1_cover(n, rho, R, seed0, method):
    from src.validation import inference_adapter as ia
    hit = 0
    for i in range(R):
        rng = np.random.default_rng(seed0 + i)
        e = rng.normal(size=n + 100); x = np.zeros(n + 100)
        for t in range(1, n + 100):
            x[t] = rho * x[t - 1] + e[t]
        x = x[100:]
        r = ia.series_interval(x, "mean", "hac") if method == "hac" else None
        if method == "iid":
            from scipy import stats
            hit += abs(x.mean()) <= stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        else:
            hit += r["lower"] <= 0 <= r["upper"]
    return hit / R


def _wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def test_iid_interval_undercovers_at_phi_half_and_hac_is_far_better():
    R = 600
    iid, hac = _ar1_cover(250, 0.5, R, 4_400_000, "iid"), _ar1_cover(250, 0.5, R, 4_400_000, "hac")
    assert _wilson(iid, R)[1] < 0.85                 # measured 0.714 (1200 reps); upper Wilson bound far below the nominal 0.95
    assert hac - iid > 0.12                          # measured 0.884 vs 0.714


@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET (P26.00.04, Wave 3s): 'the HAC/block interval covers within the Monte Carlo tolerance' at AR(1) phi = 0.5, n = 250: verifier's own seeds give HAC 0.884 and stationary-bootstrap 0.880 (1200 replications, MC SE 0.009) against nominal 0.95, i.e. about 7 MC SEs short; at n = 1000 HAC 0.931 (2.6 SEs short). The i.i.d. interval is 0.714 / 0.736")
def test_pin_hac_coverage_at_phi_half_n250_is_within_monte_carlo_tolerance_of_nominal():
    R = 600
    c = _ar1_cover(250, 0.5, R, 4_400_000, "hac")
    lo, hi = _wilson(c, R)
    assert lo <= 0.95 <= hi


# ----------------------------------------------------------------------------------------------------------------- P28.8.04 structural ledger: round-2 defect D15 re-check
def _audit(body):
    X, y = _mk(11, 240, 6, 1.0)
    return sl.structural_leakage_audit(body, X, y, 160)


def test_d15_transform_that_aggregates_the_whole_sample_is_reclassified_as_a_fit_and_flagged():
    def p(ledger, n_train):
        ledger.select_top_k(np.arange(n_train), 2)
        return ledger.transform("centre", lambda A: A - A.mean(axis=0), np.arange(ledger.n))      # learns the mean of ALL rows
    r = _audit(p)
    assert r["status"] == "leak_detected" and any(v["name"] == "centre" for v in r["violations"])


@pytest.mark.parametrize("fn", [lambda A: (A - np.median(A, axis=0)), lambda A: np.argsort(np.argsort(A, axis=0), axis=0) / len(A), lambda A: A / np.abs(A).max(axis=0), lambda A: np.clip(A, *np.percentile(A, [5, 95], axis=0))])
def test_d15_other_cross_row_transforms_are_flagged(fn):
    def p(ledger, n_train):
        ledger.select_top_k(np.arange(n_train), 2)
        return ledger.transform("t", fn, np.arange(ledger.n))
    assert _audit(p)["status"] == "leak_detected"


def test_d15_a_genuinely_row_wise_transform_on_all_rows_is_not_flagged():
    def p(ledger, n_train):
        ledger.select_top_k(np.arange(n_train), 2)
        return ledger.transform("log1p", lambda A: np.log1p(np.abs(A)), np.arange(ledger.n))
    assert _audit(p)["status"] == "passed"


def test_d15_documented_residual_closure_bypass_reads_passed_and_is_in_the_limits_list():
    X, y = _mk(11, 240, 6, 1.0)
    def p(ledger, n_train):
        ledger.select_top_k(np.arange(n_train), 2)
        return {"mu": X.mean(axis=0)}                                   # reads the raw array by a route other than the ledger
    r = sl.structural_leakage_audit(p, X, y, 160)
    assert r["status"] == "passed" and any("other than the ledger" in s for s in r["cannot_detect"])
