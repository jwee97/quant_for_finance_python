"""Wave 4y: INDEPENDENT re-run of the exact-diffuse oracle comparison for P29.2.02 on series generated here (not make_series), over the scale and location envelope the Wave 4x fix claims
(measured offline over mean/sd 0..1e6 and scales 1e-6..1e6, 560 cases, both models, four gap patterns: level error <= 4.6e-8 sd, slope <= 2.4e-7 relative, log-likelihood <= 8.5e-8 except the
documented gap inside the diffuse window). Oracle: tests/wave4w_dk_oracle.py (70-digit mpmath, batch Gaussian conditioning, no recursion, no statsmodels, no production code). Synthetic data only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.econometrics.statespace as S

sys.path.insert(0, str(Path(__file__).parent))
from wave4w_dk_oracle import exact_diffuse  # noqa: E402


def series(seed, n=36, gaps=()):
    r = np.random.default_rng(seed)
    lvl = np.cumsum(r.normal(0, .4, n))
    sl = np.cumsum(r.normal(0, .03, n))
    y = lvl + np.cumsum(sl) + r.normal(0, 1, n)
    for g in gaps:
        y[g] = np.nan
    return pd.Series(y, index=pd.bdate_range("2010-01-04", periods=n))


def _cmp(model, z):
    r = (S.local_level if model == "ll" else S.local_linear_trend)(z)
    y = z.loc[z.first_valid_index():z.last_valid_index()].to_numpy()
    sd = float(np.nanstd(y))
    p = r.params
    if model == "ll":
        sm, ll = exact_diffuse(y, [[1]], [1], p["sigma2_eps"], [[p["sigma2_eta"]]])
    else:
        sm, ll = exact_diffuse(y, [[1, 1], [0, 1]], [1, 0], p["sigma2_eps"], [[p["sigma2_level"], 0], [0, p["sigma2_slope"]]])
    sm = np.array(sm)
    e_level = np.abs(r.smoothed["level"].to_numpy() - sm[:, 0]).max() / sd
    e_slope = 0.0 if model == "ll" else np.abs(r.smoothed["slope"].to_numpy() - sm[:, 1]).max() / (np.abs(sm[:, 1]).max() + 1e-300)
    return e_level, e_slope, abs(r.loglik - ll)


@pytest.mark.parametrize("model", ["ll", "llt"])
@pytest.mark.parametrize("gaps", [(), (7, 8, 20), (0,)])
@pytest.mark.parametrize("c", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("ratio", [0.0, 1e3, 1e6])
def test_smoothed_states_and_diffuse_loglik_equal_the_exact_oracle_over_scale_and_mean_over_sd_up_to_1e6(model, gaps, c, ratio):
    s = series(303, gaps=gaps)
    z = s * c + ratio * float(np.nanstd(s.to_numpy())) * c
    e1, e2, dl = _cmp(model, z)
    assert e1 < 1e-6 and e2 < 1e-5 and dl < 1e-4, (e1, e2, dl)


def test_llt_gap_inside_the_diffuse_window_smoother_exact_likelihood_differs_from_the_exact_diffuse_one_documented_limit():
    e1, e2, dl = _cmp("llt", series(303, gaps=(1, 2)))
    assert e1 < 1e-6 and e2 < 1e-5          # smoother exact
    assert dl > 1.0                         # documented 4 to 24 (not exact diffuse): the claim in the row's limitations is true, and it is a limit


@pytest.mark.parametrize("model", ["ll", "llt"])
def test_fitted_variances_and_q_are_invariant_under_shift_and_rescale_in_the_expected_way(model):
    s = series(404, n=60, gaps=(20, 21))
    fn = S.local_level if model == "ll" else S.local_linear_trend
    a = fn(s)
    sd = float(s.std())
    b = fn(s + 1e5 * sd)                    # shift: variances and q unchanged
    c = fn(s * 1e3)                         # scale c: variances * c^2, q unchanged
    # sigma2_slope is on the boundary (1e-6) and the likelihood is flat in it (measured: ratio 0.06 under the shift with the likelihood unchanged to 1.4e-3): only identified parameters are compared,
    # at the optimiser's flat-likelihood tolerance (measured up to 2.6e-3 relative for the local level and 2.0e-2 for the local linear trend; tolerance 3e-2). See the pin below for the wording 'exactly invariant'.
    for k, v in a.params.items():
        if k == "sigma2_slope":
            continue
        assert b.params[k] == pytest.approx(v, rel=3e-2), k
        assert c.params[k] == pytest.approx(v * 1e6, rel=3e-2), k
    for k, v in a.signal_to_noise.items():
        if k == "q_slope":
            continue
        assert b.signal_to_noise[k] == pytest.approx(v, rel=5e-2), k
        assert c.signal_to_noise[k] == pytest.approx(v, rel=5e-2), k
    n_used = int(s.notna().sum()) - (1 if model == "ll" else 2)
    assert b.loglik == pytest.approx(a.loglik, abs=5e-3)
    # the burn is the first k TIME steps; with no observation missing in them the used count is n_obs - k
    assert c.loglik - a.loglik == pytest.approx(-n_used * np.log(1e3), abs=5e-3)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: the route reply (shift_note) and the local_level docstring say the variances and q are 'Exactly invariant' under a shift of y, and the Wave 4x test asserts rel 1e-3. On an independent series (seed 404, n 60, two interior gaps) the fitted "
                   "sigma2_eta moves by 2.6e-3 relative under a shift of 1e5 sd (local linear trend: sigma2_eps 1.3e-2, sigma2_level 2.0e-2) while the log-likelihood agrees to 1e-5 (local level) / 1.4e-3 (trend): the "
                   "L-BFGS-B finite-difference gradient reads float64 noise of the shifted likelihood and stops early on a flat ridge. Not a likelihood error, but 'exactly' is false for the ESTIMATES. Fix: wording ('the likelihood is "
                   "invariant; estimates to optimiser tolerance') or a tighter optimiser (analytic score / ftol). Fails under --runxfail.")
def test_pin_fitted_local_level_variances_are_invariant_to_a_large_shift_at_the_stated_tolerance():
    s = series(404, n=60, gaps=(20, 21))
    a, b = S.local_level(s), S.local_level(s + 1e5 * float(s.std()))
    assert b.params["sigma2_eta"] == pytest.approx(a.params["sigma2_eta"], rel=1e-3)
    assert b.params["sigma2_eps"] == pytest.approx(a.params["sigma2_eps"], rel=1e-3)
