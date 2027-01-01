"""S14.0.27 round 8 fixer: replacement for the retired characterisation in tests/test_verify_s14027_r8_ops.py (the premise changed: the ops classifier now folds Unicode compatibility forms, zero-width characters, separators,
Cyrillic / Greek lookalikes, version suffixes, 'bi' prefixes, plain network aliases and dotted class paths) plus controls that the fold does not over-block ordinary non-neural specs."""
import pytest

from src.ops.store import ModelRegistry, _names_neural


def _promotable(tmp_path, params):
    r = ModelRegistry(tmp_path / "ops")
    return r.promotion_check("m", r.register("m", params=params, metrics={}))[0]


@pytest.mark.parametrize("value", ["ιstm", "gnn", "pinn", "lstm2", "bilstm", "torch.nn.LSTM", "ＬＳＴＭ", "l\u200bstm", "neural sde", "Neural-SDE", "deep.hedging", "Deep__Hedging", "GRU_v2", "recurrent ppo", "lstm\u00ad"])
def test_these_spellings_are_neural_under_the_kind_key_and_block_promotion(tmp_path, value):
    assert _names_neural({"kind": value}) and _promotable(tmp_path, {"kind": value}) is False


@pytest.mark.parametrize("value", ["ridge", "lasso", "random_walk", "random walk", "seasonal_naive", "equal_weight", "momentum", "hist_gb", "catboost", "ngboost", "garch", "ols", "naive", "arima"])
def test_ordinary_non_neural_kinds_are_not_over_blocked_under_the_kind_key(value):
    assert not _names_neural({"kind": value}), value


# RETIRED (S14.0.27 round 9): `kind` is now a default-deny model-naming key; replacement in tests/test_s14027_ops_battery_round9.py
@pytest.mark.skip(reason="RETIRED: `kind` is now a default-deny model-naming key; see tests/test_s14027_ops_battery_round9.py")
def test_the_known_remaining_limit_a_lookalike_that_is_not_a_spelling_of_a_name_is_not_classified_under_the_kind_key(tmp_path):
    """LIMIT: 'ѕtm' folds to 'stm', which is not an inventory name; only a model-naming key (MODEL_KEYS) fails closed on unknown values."""
    assert not _names_neural({"kind": "ѕtm"}) and _names_neural({"model": "ѕtm"})
