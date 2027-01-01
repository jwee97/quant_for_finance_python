"""S14.0.27 round 9 fixer: the ops promotion classifier measured on a generated battery, and the replacements for two retired characterisations.

POSTURE: ``kind`` (with ``model_type`` / ``model_name``) is a model-naming key: DEFAULT-DENY. A value there is promotable without a benchmark record only when it is on ``ALLOWED_NON_NEURAL`` (documented in src/ops/store.py);
anything else (plural, CamelCase class name, an architecture outside the inventory, a typo) is treated as neural. Elsewhere (non-model keys) a neural token, CamelCase word, plural or long architecture stem still blocks.
The battery is generated here (inventory x 30 spellings, plurals, glued / CamelCase class names, architectures outside the inventory) and the rates are asserted: zero false negatives under ``kind``."""
import pytest

from src.ops.store import ALLOWED_NON_NEURAL, ModelRegistry, NEURAL_KINDS, NEURAL_STRATEGIES, _names_neural

INV = sorted(NEURAL_KINDS | NEURAL_STRATEGIES)
ARCH = ["MLPRegressor", "MLPClassifier", "perceptron", "multilayer perceptron", "convnet", "resnet", "bert", "gpt", "mamba", "informer", "autoformer", "wavenet", "deepar", "seq2seq", "ddpg", "td3", "dqn", "a2c", "unet", "gan", "pinn", "gnn", "rnn", "cnn",
        "BiLSTM", "ConvLSTM", "TemporalFusionTransformer", "Transformer", "NeuralNetwork", "DeepNet", "SimpleRNN", "TorchModel"]
CAMEL = lambda k: "".join(x.title() for x in k.split("_"))   # noqa: E731
SPELL = {"raw": lambda k: k, "upper": str.upper, "kebab": lambda k: k.replace("_", "-"), "camel": lambda k: k.split("_")[0] + "".join(x.title() for x in k.split("_")[1:]), "pascal": CAMEL, "v2": lambda k: k + "_v2", "dash2": lambda k: k + "-2",
         "plural": lambda k: k + "s", "model": lambda k: k + "Model", "regressor": lambda k: CAMEL(k) + "Regressor", "classifier": lambda k: CAMEL(k) + "Classifier", "cell": lambda k: CAMEL(k) + "Cell", "keras": lambda k: "keras" + k.upper(),
         "deep": lambda k: "deep" + k, "x": lambda k: "x" + k, "stacked": lambda k: "stacked" + k, "my_model": lambda k: "my_" + k + "_model", "dotted": lambda k: k.replace("_", "."), "space": lambda k: k.replace("_", " "),
         "padded": lambda k: "  " + k + "\t", "fullwidth": lambda k: "".join(chr(ord(c) + 0xFEE0) if "a" <= c <= "z" else c for c in k), "zero_width": lambda k: "\u200b".join(k), "blend": lambda k: k + "+ridge", "slash": lambda k: k + "/ridge",
         "torch": lambda k: "torch.nn." + k.upper(), "pytorch": lambda k: "pytorch." + k, "combining": lambda k: k + "\u0301", "bidi": lambda k: "\u202e" + k, "title": str.title, "snake_cls": lambda k: k + "_cls"}
NON_NEURAL = ["ridge", "lasso", "hist_gb", "catboost", "ngboost", "random_walk", "gbm", "xgboost", "elastic_net", "pca_residual", "kalman", "hmm", "markov_switching", "garch_t", "hawkes", "bocpd", "isolation_forest", "svr", "knn", "equal_weight",
              "momentum", "gradient_boosting", "lightgbm", "ols", "arima", "ets", "naive", "persistence", "random_forest", "extra_trees", "logit", "har", "bayesian_ridge", "huber", "quantile_regression", "ewma", "ledoit_wolf", "pca", "kmeans", "gmm",
              "dbscan", "cox", "kaplan_meier", "mean_variance", "hrp", "risk_parity", "black_litterman", "RidgeCV", "LassoLars", "GradientBoostingRegressor", "RandomForestRegressor", "HistGradientBoostingClassifier", "Ridge", "Lasso", "XGBoost",
              "LightGBM", "CatBoost", "ElasticNet", "LinearRegression", "LogisticRegression", "DecisionTreeRegressor", "ExtraTreesRegressor", "SVR", "KNeighborsClassifier", "random-forest", "Random Walk", "mean", "drift", "seasonal_naive"]


def _promotable(tmp_path, params) -> bool:
    r = ModelRegistry(tmp_path / "ops")
    return r.promotion_check("m", r.register("m", params=params, metrics={}))[0]


def test_measured_false_negative_rate_under_the_kind_key_is_zero_and_false_positive_rate_is_reported(capsys):
    cases = [(k, name) for name in SPELL for k in INV] + [(a, "arch") for a in ARCH]
    values = [SPELL[n](k) for k, n in cases[:-len(ARCH)]] + ARCH
    missed = [v for v in values if not _names_neural({"kind": v})]
    assert not missed, f"{len(missed)} of {len(values)} must-block cases promotable: {missed[:10]}"
    blocked_clean = [v for v in NON_NEURAL if _names_neural({"kind": v})]
    fp = f"false negatives 0/{len(values)}; false positives {len(blocked_clean)}/{len(NON_NEURAL)} realistic non-neural kinds ({blocked_clean})"
    print("BATTERY:", fp)
    assert len(blocked_clean) == 0, fp


@pytest.mark.parametrize("name", ["hist_gb", "catboost", "ngboost", "lightgbm", "ridge", "ols"])
def test_the_allow_listed_kinds_are_promotable_under_the_model_key_too(tmp_path, name):
    assert name.replace("_", "") in ALLOWED_NON_NEURAL and _promotable(tmp_path, {"model": name}) is True


def test_an_unlisted_value_under_kind_is_neural_by_default_and_a_non_model_key_is_not_default_deny(tmp_path):
    assert _names_neural({"kind": "ѕtm"}) and _names_neural({"kind": "totally_new_estimator"})                   # default-deny: not on the allow list
    assert not _names_neural({"notes": "a totally new estimator", "strategy_note": "ѕtm"})                      # a non-model key is read for neural tokens only
    assert _promotable(tmp_path, {"kind": "ridge", "universe": ["AAPL"]}) is True


@pytest.mark.parametrize("tick", ["AE", "TFT", "GAT", "SAC", "GRU", "TCN", "VAE", "PPO", "MLP"])
def test_a_ticker_equal_to_an_inventory_token_still_blocks_as_documented_fail_closed(tmp_path, tick):
    assert _promotable(tmp_path, {"kind": "ridge", "universe": [tick, "AAPL"]}) is False
