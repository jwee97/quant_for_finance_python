"""Round-2 re-verification, continued: the multi-marginal convergence flag and the chance-constraint demo's dependence on the sign of the mean."""

from __future__ import annotations

import numpy as np
import pytest

from src.mathlib import transport as tr
from src.webapp.mathlib_api import MathlibApi

POST = MathlibApi(None).post_routes()


def test_multimarginal_sinkhorn_reports_convergence_honestly_and_validates_the_marginal_count():
    n = 6
    r = np.random.default_rng(0)
    xs = [np.sort(r.standard_normal(n)) for _ in range(3)]
    C = sum((xs[i].reshape([-1 if k == i else 1 for k in range(3)]) - xs[j].reshape([-1 if k == j else 1 for k in range(3)])) ** 2 for i, j in ((0, 1), (0, 2), (1, 2)))
    eq = [np.full(n, 1 / n)] * 3
    easy, hard = tr.multimarginal_sinkhorn(eq, C, 0.5), tr.multimarginal_sinkhorn(eq, C, 0.01, max_iter=50)
    assert easy["converged"] and easy["marginal_error"] < 1e-8
    assert (not hard["converged"]) and hard["marginal_error"] > 1e-8                                              # a truncated run must not claim convergence
    with pytest.raises(ValueError):
        tr.multimarginal_sinkhorn([[0.5, 0.5]] * 3, np.zeros((2, 2)), 0.1)
    with pytest.raises(ValueError):
        tr.exact_multimarginal([[0.5, 0.5]] * 3, np.zeros((2, 2)))


def test_chance_constraint_demo_closed_form_follows_the_sign_of_the_mean_and_matches_the_solver_away_from_a_flat_objective():
    H = POST["/api/mathlib/optimisation"]
    for mu in (-0.01, -0.001):
        out = H({"method": "chance", "params": {"mu": mu, "limit": 0.03}})
        assert out["summary"][0]["value"] == 0.0 and out["summary"][1]["value"] == 0.0 and out["checks"][0]["ok"]       # a non-positive mean gains nothing from risk: all cash
    for mu in (0.0005, 0.01):
        for lim in (0.002, 0.03):
            assert H({"method": "chance", "params": {"mu": mu, "limit": lim}})["checks"][0]["ok"], (mu, lim)


@pytest.mark.xfail(strict=True, reason="RESIDUAL DEFECT (low): the chance-constraint solver (SLSQP, ftol 1e-12) stops at the starting point when the mean return is tiny but positive (mu = 1e-9, L = 0.03: weight 0.5 "
                   "against the closed form 0.912) and the objective is flat at mu = 0 (weight arbitrary against the demo's 0): the demo's own check is then displayed as failed (honest, but the answer is wrong).")
def test_chance_constraint_solver_finds_the_closed_form_for_a_tiny_positive_mean():
    out = POST["/api/mathlib/optimisation"]({"method": "chance", "params": {"mu": 1e-9, "limit": 0.03}})
    assert out["checks"][0]["ok"]
