"""INDEPENDENT re-verification (round 10) of S14.0.27 vs amended A-001: the ops model registry promotion classifier (`src/ops/store.py::_names_neural` / `ModelRegistry.promotion_check`) against a fresh battery (scratch
measure, 40 200 spec values: 86 neural architecture names x 30 spellings x 11 model-naming keys, the same x 6 other keys, nested and string-embedded shapes, 120 non-neural kind names x 8 keys).

Measured:
 * model-naming keys (kind, model_type, model_name, model, estimator, algo, architecture, net, learner, network, model_kind): 0 false negatives of 26 059.
 * keys OUTSIDE that closed list (model_class, algorithm_name, regressor, classifier, backbone, network_type): 7 716 of 14 214 (54.3 percent, Wilson 95 percent [53.5, 55.1]) neural specs promotable: every architecture that is not in the
   closed inventory / vocabulary (TabNet, TimesNet, TiDE, TSMixer, FEDformer, Reformer, Hyena, Moirai, DeepVAR, ...) is promotable without a benchmark record. A JSON / YAML string under any key is not parsed either.
 * over-blocking (characterised, not pinned): 342 of 960 (35.6 percent, Wilson [32.7, 38.7]) realistic NON-neural kind names under the six model-naming keys tried are refused promotion, e.g. SARIMAX, AutoARIMA, Prophet,
   ExponentialSmoothing, Theta, KernelRidge, GaussianProcess, NaiveBayes, Copula, DCC, FIGARCH: the allow list is the only way to promote them.
Pins are strict xfail (fail under --runxfail, flip by decorator removal only). Synthetic; nothing is trained."""
from __future__ import annotations

import pytest

from src.ops.store import ModelRegistry, PromotionRefused, _names_neural

OUTSIDE = ["TabNet", "TimesNet", "TiDE", "TSMixer", "FEDformer", "Reformer", "Perceiver", "Hyena", "Moirai", "DeepVAR", "DeepState", "Dreamer", "MuZero", "Lag-Llama", "InceptionTime", "KAN"]
OTHER_KEYS = ["model_class", "algorithm_name", "regressor", "classifier", "backbone", "network_type"]


def _promotes(tmp_path, params) -> bool:
    r = ModelRegistry(tmp_path / "ops")
    v = r.register("m", params=params, metrics={})
    try:
        r.promote("m", v, "production")
        return True
    except PromotionRefused:
        return False


@pytest.mark.parametrize("name", OUTSIDE)
def test_control_an_architecture_outside_the_inventory_is_refused_under_a_model_naming_key(tmp_path, name):
    for key in ("kind", "model", "estimator", "model_type"):
        assert not _promotes(tmp_path, {key: name}), (key, name)


@pytest.mark.parametrize("key", OTHER_KEYS)
def test_control_an_inventory_network_is_refused_under_any_key(tmp_path, key):
    assert not _promotes(tmp_path, {key: "LSTM"}) and not _promotes(tmp_path, {key: "torch.nn.LSTM"})


@pytest.mark.parametrize("name", ["ridge", "RandomForestRegressor", "HistGradientBoostingRegressor", "ARIMA", "GARCH"])
def test_control_known_non_neural_kinds_still_promote_under_the_other_keys(tmp_path, name):
    for key in OTHER_KEYS:
        assert _promotes(tmp_path, {key: name}), (key, name)


@pytest.mark.xfail(strict=True, reason="R10-2: a neural architecture outside the closed inventory under a key outside MODEL_KEYS (model_class, backbone, regressor, network_type, ...) is promoted to production with no benchmark record")
@pytest.mark.parametrize("key", OTHER_KEYS)
@pytest.mark.parametrize("name", OUTSIDE)
def test_pin_an_outside_architecture_under_an_unlisted_key_is_refused(tmp_path, key, name):
    assert not _promotes(tmp_path, {key: name}), (key, name)


@pytest.mark.xfail(strict=True, reason="R10-2: a JSON / YAML string is not parsed: the same spec that is refused as a dict is promoted when carried as a string under any key")
@pytest.mark.parametrize("name", OUTSIDE)
def test_pin_an_outside_architecture_inside_a_json_or_yaml_string_is_refused(tmp_path, name):
    assert not _promotes(tmp_path, {"spec": '{"kind": "%s"}' % name}), name
    assert not _promotes(tmp_path, {"cfg": "model:\n  kind: %s\n" % name}), name


@pytest.mark.parametrize("name", ["SARIMAX", "AutoARIMA", "Prophet", "ExponentialSmoothing", "KernelRidge", "GaussianProcess", "NaiveBayes", "FIGARCH"])
def test_characterise_realistic_non_neural_kinds_off_the_allow_list_are_refused_promotion(name):
    assert _names_neural({"kind": name}), name                    # over-blocking: recorded, not pinned (fail-closed policy; the allow list must be extended in source, with a test)
