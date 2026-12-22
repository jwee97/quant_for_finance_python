"""Section 5 round-3: the portfolio-engine producer of DistributionForecast/PortfolioDecision contracts states TRUE assumptions for the generator that was actually used (a stated assumption that is false is worse than
none)."""
from __future__ import annotations

import pytest

from tests.test_pfe_api import app, post  # noqa: F401

PLAT = {"source": "platform", "tickers": "A00, A01, A02, A03", "n_obs": 600}


def _contracts(app, scenarios, **kw):
    res, _ = post(app, "construct", {"kind": "distributional", **PLAT, "horizon": 5, "scenarios": scenarios, "n_scenarios": 800, **kw})
    return res["contracts"]


def test_the_historical_generator_does_not_claim_a_gaussian_copula(app):
    text = " ".join(_contracts(app, "historical")["distribution_forecasts"][0]["assumptions"]).lower()
    assert "gaussian copula" not in text


def test_the_student_t_generator_gaussian_copula_statement_is_true_per_the_engine_docs(app):
    text = " ".join(_contracts(app, "student_t_copula")["distribution_forecasts"][0]["assumptions"]).lower()
    assert "gaussian copula" in text


def test_every_distribution_forecast_and_the_decision_carry_nonblank_assumptions(app):
    c = _contracts(app, "student_t_copula")
    for f in c["distribution_forecasts"] + [c["decision"]]:
        assert f["assumptions"] and all(isinstance(a, str) and a.strip() for a in f["assumptions"])
    assert any("horizon" in a for a in c["distribution_forecasts"][0]["assumptions"])
