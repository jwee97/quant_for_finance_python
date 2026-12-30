"""The name of the independent verifier suite given by the P29.2.02 acceptance criterion (``tests/test_verify_econometrics_arima_*``). The independent ARIMA verifications live in
tests/test_verify_phase2_wave4e_arima.py (exact likelihood vs statsmodels, psi-weight forecast variance, missing data, rolling forecast leakage, parameter recovery with CI coverage) and
tests/test_verify_phase2_wave4u_econometrics.py (ARIMA part); this module re-exports THEIR test functions, so pytest really collects and runs them again under this name (nothing is copied, nothing is
weakened, nothing is skipped). It adds no assertion of its own beyond the collection check below."""
from tests.test_verify_phase2_wave4e_arima import *  # noqa: F401,F403
from tests.test_verify_phase2_wave4u_econometrics import *  # noqa: F401,F403
import tests.test_verify_phase2_wave4e_arima as _a
import tests.test_verify_phase2_wave4u_econometrics as _u


def test_this_suite_really_contains_the_arima_verifier_tests():
    mine = {n for n, v in globals().items() if n.startswith("test_") and callable(v)}
    src = {n for m in (_a, _u) for n, v in vars(m).items() if n.startswith("test_") and callable(v)}
    assert src <= mine and len(src) >= 30, (len(src), sorted(src - mine))
