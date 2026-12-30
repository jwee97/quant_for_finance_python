"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001: the ops model registry promotion classifier (`src/ops/store.py::_names_neural`) attacked with a fresh battery of spellings (camelCase, PascalCase
class names, kebab, versions, plurals, compounds, lookalikes, nested configs, aliases, sklearn / torch class names). Measured over the 1095-case battery in this verifier's scratch run: false negatives (neural spec
promotable) 118 of 849 must-block cases (13.9 percent: 33 plurals, 28 glued prefixes, 57 names outside the inventory under the `kind` key, 0 under a MODEL_KEYS key); false positives (a non-neural spec blocked) 0 of 54
realistic non-neural kind names, but a ticker or word that equals an inventory token (AE, TFT, GAT, SAC, GRU, TCN, VAE, PPO, MLP) blocks any spec that lists it. Controls pass; pins are strict xfail (fail under
--runxfail, flip by decorator removal only). Synthetic data only."""
from __future__ import annotations

import pytest

from src.ops.store import ModelRegistry, NEURAL_KINDS, NEURAL_STRATEGIES, _names_neural


def _promotable(tmp_path, params) -> bool:
    r = ModelRegistry(tmp_path / "ops")
    return r.promotion_check("m", r.register("m", params=params, metrics={}))[0]


INV = sorted(NEURAL_KINDS | NEURAL_STRATEGIES)


def _camel(s):
    p = s.split("_")
    return p[0] + "".join(x.title() for x in p[1:])


def _pascal(s):
    return "".join(x.title() for x in s.split("_"))


HELD = {
    "upper": lambda k: k.upper(), "kebab": lambda k: k.replace("_", "-"), "camel": _camel, "pascal": _pascal, "version_us": lambda k: k + "_v2", "version_dash": lambda k: k + "-2",
    "my_model": lambda k: "my_" + k + "_model", "dotted": lambda k: k.replace("_", "."), "space": lambda k: k.replace("_", "  "), "slash_blend": lambda k: k + "/ridge", "plus_blend": lambda k: k + "+ridge",
    "combining": lambda k: k + "\u0301", "bidi": lambda k: "\u202e" + k, "pytorch_dot": lambda k: "pytorch." + k, "padded": lambda k: "  " + k + "\t",
    "fullwidth_all": lambda k: "".join(chr(ord(c) + 0xFEE0) if "a" <= c <= "z" else c for c in k),
}


@pytest.mark.parametrize("label", sorted(HELD))
def test_control_every_inventory_name_in_this_spelling_is_blocked_under_the_kind_key(label):
    miss = [k for k in INV if not _names_neural({"kind": HELD[label](k)})]
    assert not miss, (label, miss)


@pytest.mark.parametrize("shape", ["nested_list", "json_in_string", "key_is_name", "class_path", "model_key"])
def test_control_every_inventory_name_is_blocked_in_this_shape(shape):
    mk = {"nested_list": lambda k: {"cfg": {"a": [{"b": {"estimator": " " + k + " "}}]}}, "json_in_string": lambda k: {"spec": '{"kind": "%s"}' % k}, "key_is_name": lambda k: {k: {"epochs": 3}},
          "class_path": lambda k: {"model": "torch.nn." + k.upper()}, "model_key": lambda k: {"model": k}}[shape]
    assert not [k for k in INV if not _names_neural(mk(k))]


@pytest.mark.parametrize("name", ["ridge", "lasso", "hist_gb", "catboost", "ngboost", "random_walk", "gbm", "xgboost", "elastic_net", "pca_residual", "kalman", "hmm", "markov_switching", "garch_t", "hawkes", "bocpd",
                                  "isolation_forest", "svr", "knn", "equal_weight", "momentum", "gradient_boosting", "lightgbm", "ols", "arima", "ets", "naive", "persistence", "random_forest", "extra_trees", "logit", "har",
                                  "bayesian_ridge", "huber", "quantile_regression", "ewma", "ledoit_wolf", "pca", "kmeans", "gmm", "dbscan", "cox", "kaplan_meier", "mean_variance", "hrp", "risk_parity", "black_litterman",
                                  "RidgeCV", "LassoLars", "GradientBoostingRegressor", "RandomForestRegressor", "HistGradientBoostingClassifier"])
def test_control_realistic_non_neural_kind_names_are_not_over_blocked_under_the_kind_key(name):
    assert not _names_neural({"kind": name}), name


@pytest.mark.parametrize("name", ["lstms", "grus", "tcns", "vaes", "mlps"])
@pytest.mark.xfail(strict=True, reason="R9-3: a plural of an inventory name is promotable under the kind key (33 of the 34 inventory names)")
def test_pin_a_plural_of_a_neural_kind_is_still_neural(tmp_path, name):
    assert _promotable(tmp_path, {"kind": name}) is False


@pytest.mark.parametrize("name", ["LSTMModel", "LSTMRegressor", "GRUClassifier", "TorchLSTM", "MyLSTM", "LSTMCell", "GRUCell", "kerasLSTM", "lstmcell", "deeplstm", "stackedlstm", "attentionlstm", "xlstm", "LSTM2D"])
@pytest.mark.xfail(strict=True, reason="R9-4: CamelCase / glued class names that contain an inventory token (LSTMModel, GRUCell, kerasLSTM, deeplstm) are promotable under the kind key; only a MODEL_KEYS key catches them (by failing closed on unknown values)")
def test_pin_a_camelcase_or_glued_class_name_that_contains_a_neural_kind_is_still_neural(tmp_path, name):
    assert _promotable(tmp_path, {"kind": name}) is False


@pytest.mark.parametrize("name", ["MLPRegressor", "MLPClassifier", "perceptron", "multilayer perceptron", "convnet", "resnet", "bert", "gpt", "mamba", "informer", "autoformer", "wavenet", "deepar", "seq2seq", "ddpg"])
@pytest.mark.xfail(strict=True, reason="R9-5: neural architectures outside the closed inventory (sklearn MLP classes, perceptron, convnet, resnet, transformers, wavenet, deepar, ddpg ...) are promotable under the kind key")
def test_pin_a_neural_architecture_outside_the_inventory_is_blocked_under_the_kind_key(tmp_path, name):
    assert _promotable(tmp_path, {"kind": name}) is False


@pytest.mark.parametrize("name", ["MLPRegressor", "LSTMModel", "bert", "resnet", "xlstm", "lstms", "deeplstm"])
def test_control_the_same_names_are_blocked_under_a_model_naming_key_because_unknown_fails_closed(tmp_path, name):
    assert _promotable(tmp_path, {"model": name}) is False


@pytest.mark.parametrize("name", ["hist_gb", "catboost", "ngboost", "lightgbm", "ridge", "ols"])
def test_characterise_known_non_neural_kinds_under_the_model_key_are_over_blocked_only_when_not_in_the_known_list(tmp_path, name):
    """records the false-positive rate of the fail-closed rule: only kinds missing from KNOWN_NON_NEURAL are over-blocked under a model-naming key (hist_gb, catboost, ngboost)."""
    expected_blocked = name in ("hist_gb", "catboost", "ngboost")
    assert (_promotable(tmp_path, {"model": name}) is False) == expected_blocked


@pytest.mark.parametrize("tick", ["AE", "TFT", "GAT", "SAC", "GRU", "TCN", "VAE", "PPO", "MLP"])
def test_characterise_a_ticker_equal_to_an_inventory_token_blocks_an_otherwise_non_neural_spec(tmp_path, tick):
    """false positive, fail closed (documented as a limit of a value walk over every string): a ridge spec whose universe lists this ticker is not promotable without a benchmark record."""
    assert _promotable(tmp_path, {"kind": "ridge", "universe": [tick, "AAPL"]}) is False
