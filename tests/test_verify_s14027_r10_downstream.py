"""Round 10 control: the weakest-tier property that `tests/test_verify_s14027_amended_downstream.py::test_a_mixed_formal_and_exploratory_lineage_takes_the_weakest_tier` meant to check, restated at the layer
that can state it. That older test builds the formal node with `judge()`, which by design refuses a policy-gated formal node ("use judge_benchmarked (judge() cannot look a record up)"), so its `ff` is None: a stale
premise, not a defect. The inheritance algebra (`derive_output`) takes the weakest tier of the inputs in either order. Synthetic; nothing is trained."""
from src.experiment import inheritance as inh


def test_a_join_of_a_formal_and_an_exploratory_artifact_is_exploratory_in_either_order():
    raw = inh.derive_output("s", "data.snapshot", [], "h0")
    fe = inh.derive_output("fe", "forecast.ml_neural", [raw], "h1", requested_tier="exploratory")
    ff = inh.derive_output("ff", "forecast.ml_neural", [raw], "h2", requested_tier="formal")
    assert ff.label.tier == "formal" and fe.label.tier == "exploratory"
    for order in ((ff, fe), (fe, ff)):
        assert inh.derive_output("j", "features.build", list(order), "hj").label.tier == "exploratory"


def test_a_mathematical_operator_cannot_state_its_own_formal_tier():
    raw = inh.derive_output("s", "data.snapshot", [], "h0")
    try:
        inh.derive_output("x", "features.build", [raw], "hx", requested_tier="formal")
    except inh.TaintError:
        return
    raise AssertionError("an operator stated its own formal tier")
