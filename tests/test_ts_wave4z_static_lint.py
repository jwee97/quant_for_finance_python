"""Wave 4z replacement (NEW file) of test_verify_phase2_wave4t_browser.py::test_static_lint_no_hard_coded_figures_in_the_multivariate_renderers_with_a_positive_control (see tests/retired_wave4z.txt).
Premise change: the lint's source region (from '// ---- multivariate analyses' to the end of the file, since no 'const MULTI = ' follows inside it any more) now also contains the dynamic-factor renderer, whose
table headers and sentences carry the presentation labels IC1, IC2, IC3 (the names of the three Bai-Ng criteria, not figures). The detection is unchanged: the SAME lint function is imported and used, only
the legitimate-constant allowlist is extended by exactly those three names (a label, never a result: every figure beside them comes from the payload), and the positive control is kept (a planted
figure is still found, and so is a planted figure placed in the new dynamic-factor renderer)."""
from tests.test_verify_phase2_wave4t_browser import JS, hard_coded_figures

LABELS = {"IC1", "IC2", "IC3"}                       # names of the Bai-Ng information criteria used as table headers / sentence labels: identifiers, not results


def _lint(src):
    return [t for t in hard_coded_figures(src) if t not in LABELS]


def test_static_lint_no_hard_coded_figures_in_the_multivariate_and_factor_renderers_with_a_positive_control():
    src = JS.read_text(encoding="utf-8")
    assert _lint(src) == [], _lint(src)
    assert set(hard_coded_figures(src)) <= LABELS                                                          # only the three labels were exempted
    planted = src.replace('h("p", "hint", out, "Critical values: "', 'h("p", "hint", out, "Coverage is 0.93 at nominal 0.90. Critical values: "', 1)
    assert planted != src and "0.93" in _lint(planted)                                                    # the lint can fail (original positive control)
    planted2 = src.replace('Largest principal angle between the estimated and the true factor space:', 'Largest principal angle is 12.5 between the estimated and the true factor space:', 1)
    assert planted2 != src and "12.5" in _lint(planted2)                                                   # and in the new renderer
