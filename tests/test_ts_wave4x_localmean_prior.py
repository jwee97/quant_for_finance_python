"""Wave 4x replacement (NEW file) of test_verify_phase2_wave4v_statespace.py::test_local_level_with_gaps_equals_hand_oracle_and_statsmodels_at_fitted_params (6 scenarios; see tests/retired_wave4x.txt).
Premise change: the level prior is now N(mean(y), 1e7 sd(y)^2) (the filter runs on the centred series; a0 was 0 and the prior variance 1e7 (sd^2 + mean^2)). The bodies are the SAME assertions; only the
hand-coded oracle and the statsmodels model are initialised with the new prior (a0 = sample mean of the observed values, P0 = 1e7 sd^2), so nothing is loosened."""
import numpy as np
import pytest
from statsmodels.tsa.statespace.structural import UnobservedComponents

import src.econometrics.statespace as S
from tests.test_verify_phase2_wave4v_statespace import SCENARIOS, make_series


def np_local_level(y, s2e, s2h, a0, P0, burn=1):
    n = len(y)
    ap, Pp, af, Pf = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    a, P, ll = a0, P0, 0.0
    for t in range(n):
        ap[t], Pp[t] = a, P
        if np.isfinite(y[t]):
            F = P + s2e
            v = y[t] - a
            K = P / F
            a, P = a + K * v, P - K * P
            if t >= burn:
                ll += -0.5 * (np.log(2 * np.pi) + np.log(F) + v * v / F)
        af[t], Pf[t] = a, P
        P = P + s2h
    sm = af.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] / Pp[t + 1]
        sm[t] = af[t] + J * (sm[t + 1] - ap[t + 1])
    return ll, ap, Pp, af, sm


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_local_level_with_gaps_equals_hand_oracle_and_statsmodels_at_fitted_params_centred_prior(name):
    s = make_series(**SCENARIOS[name])
    r = S.local_level(s)
    core = s.loc[s.first_valid_index():s.last_valid_index()]
    assert r.filtered.index.equals(core.index) and r.smoothed.index.equals(core.index)
    y = core.to_numpy()
    obs = y[np.isfinite(y)]
    mu, sd = float(obs.mean()), float(obs.std())
    s2e, s2h = r.params["sigma2_eps"], r.params["sigma2_eta"]
    ll, ap, Pp, af, sm = np_local_level(y, s2e, s2h, mu, 1e7 * sd ** 2, burn=1)
    assert abs(r.loglik - ll) < 1e-6
    assert np.allclose(r.filtered["level"], af, atol=1e-6)
    assert np.allclose(r.smoothed["level"], sm, atol=1e-5)
    uc = UnobservedComponents(y, "llevel")
    uc.initialize_known(np.array([mu]), np.array([[1e7 * sd ** 2]]))
    assert abs(r.loglik - uc.loglike([s2e, s2h])) < 1e-4
    res = uc.smooth([s2e, s2h])
    assert np.allclose(r.smoothed["level"], res.smoothed_state[0], atol=1e-4)
    f = r.model.filter(y, 1)
    assert np.allclose(f.predicted_state[:, 0], ap, atol=1e-6)
    assert np.allclose(f.predicted_state[:, 0][1:], res.forecasts[0][1:], atol=1e-4)
    assert np.allclose(r.forecast(5), res.forecast(5), atol=1e-4)
    assert np.isfinite(r.loglik)
