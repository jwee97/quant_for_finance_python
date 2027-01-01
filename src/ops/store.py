"""A content-addressed artifact store and a model registry.

**ArtifactStore.** Objects are stored under the SHA-256 of their serialised bytes (``root/ab/cdef...``), so identical content is stored once, a reference is a proof of what was saved
(``get`` re-hashes the bytes and refuses a mismatch, which also detects tampering before anything is deserialised), and a result can be reproduced from its recorded hash alone. Kinds:
``json`` (dicts and lists), ``npz`` (dict of arrays), ``frame`` (a pandas DataFrame/Series, pickled: only open stores you trust, the hash check protects integrity, not provenance) and ``bytes``.

**ModelRegistry.** A SQLite table of versioned models: what was trained (``params``), on which data (``data_key``) with which code (``git_commit``) and settings (``config_fingerprint``),
how it scored (``metrics``), where its artifact is, what it was derived from (``parent``), and its lifecycle ``stage`` (``staging`` -> ``production`` -> ``archived``). Promoting a version to production
archives the previous production version, so there is never more than one. ``register_run`` records a recorded experiment (a pipeline spec) as a model version, which makes strategies
first-class registered models next to trained ones.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
import pickle
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("json", "npz", "frame", "bytes")
STAGES = ("staging", "production", "archived")


class PromotionRefused(PermissionError):
    """A promotion to production was refused because the model is (or may be) a neural / complex model without a promotion-eligible benchmark record (MASTER_SPEC S14.0.27 as amended, A-001)."""


# Strategy / model names and kinds that make a registered spec a NEURAL (gated) model. Kept local (this layer must not import the ML lab); a test compares it with ``mllab.gate.neural_kinds`` and the strategy registry.
NEURAL_STRATEGIES = frozenset({"deep_window", "deep_representation", "chronos", "timesfm"})
NEURAL_KINDS = frozenset({"ae", "autoencoder", "dlinear", "gat", "gcn", "gru", "itransformer", "lstm", "nbeats", "nhits", "patchtst", "ppo", "recurrent_ppo", "rl_ppo", "rl_recurrent_ppo", "rl_sac", "sac", "tcn", "tft", "vae", "mlp", "mdn",
                          "pnn_normal", "pnn_t", "wgan_gp", "factor_vae", "diffusion", "neural_sde", "deep_hedging"})


# Keys whose string value names a MODEL; an unrecognised value under one of them is treated as neural (fail closed): only these known non-neural kinds are promotable without a benchmark record.
MODEL_KEYS = frozenset({"model", "model_kind", "estimator", "net", "network", "architecture", "algo", "algorithm", "learner", "base", "member", "members"})
KNOWN_NON_NEURAL = frozenset({"ridge", "lasso", "enet", "elasticnet", "ols", "linear", "naive", "mean", "persistence", "random_walk", "seasonal_naive", "gbm", "lightgbm", "xgboost", "rf", "random_forest", "extra_trees", "logit",
                              "logistic", "knn", "svr", "svm", "tree", "arima", "ets", "var", "har", "garch", "kalman", "momentum", "reversal", "equal_weight", "none"})
# Round 9: default-deny under the keys that NAME a model. ``kind`` (and ``model_type`` / ``model_name``) joins MODEL_KEYS, and a value there is promotable without a benchmark record ONLY when it is on this positive allow
# list of known non-neural kinds (compact, lower-case, separators removed; a trailing word such as Regressor / Classifier / CV / Regression / Estimator / Model or a version suffix is ignored). ANYTHING else under a model-naming
# key (a plural, a CamelCase class name, a neural architecture outside the inventory, a typo) is treated as neural: unknown fails closed. Extend the list here, with a test, when a new non-neural kind is introduced.
MODEL_KEYS = MODEL_KEYS | frozenset({"kind", "model_type", "model_name"})
ALLOWED_NON_NEURAL = frozenset({
    "ridge", "ridgecv", "lasso", "lassocv", "lassolars", "lars", "enet", "elasticnet", "elasticnetcv", "bayesianridge", "huber", "quantile", "quantileregression", "ols", "linear", "linearregression", "logit", "logistic",
    "logisticregression", "naive", "mean", "persistence", "randomwalk", "seasonalnaive", "drift", "historicalmean", "gbm", "gradientboosting", "histgradientboosting", "histgb", "hgb", "lightgbm", "lgbm", "xgboost", "xgb",
    "catboost", "ngboost", "adaboost", "randomforest", "rf", "extratrees", "isolationforest", "decisiontree", "tree", "cart", "forest", "svr", "svm", "svc", "knn", "kneighbors", "kmeans", "gmm", "gaussianmixture", "dbscan", "pca",
    "pcaresidual", "pcr", "pls", "kalman", "kalmanfilter", "hmm", "markovswitching", "garch", "garcht", "egarch", "gjrgarch", "arch", "hawkes", "bocpd", "cox", "kaplanmeier", "arima", "sarima", "ets", "var", "vecm", "har", "harrv",
    "ewma", "ledoitwolf", "shrinkage", "sample", "momentum", "reversal", "meanreversion", "equalweight", "meanvariance", "minimumvariance", "hrp", "riskparity", "blacklitterman", "none", "baseline"})
BENIGN_SUFFIX = frozenset({"regressor", "classifier", "cv", "regression", "estimator", "model", "models", "v1", "v2", "v3"})
ARCH_VOCAB = frozenset({"perceptron", "multilayerperceptron", "convnet", "convolutional", "resnet", "bert", "gpt", "mamba", "informer", "autoformer", "wavenet", "deepar", "seq2seq", "ddpg", "td3", "dqn", "a2c", "a3c", "trpo",
                        "neuralnetwork", "deepnet", "rnn", "cnn", "dnn", "gnn", "pinn", "transformer", "attention", "lstm", "gru", "bilstm", "bigru", "unet", "gan", "wgan", "diffusion", "vae", "autoencoder", "mlp", "tcn", "tft"})
_STEMS = ("lstm", "nbeats", "nhits", "patchtst", "itransformer", "dlinear", "transformer", "perceptron", "autoencoder", "wavenet", "convnet", "resnet", "mamba", "informer", "autoformer", "deepar", "seq2seq", "neuralnet", "deepnet", "pinn")
_SPLIT = re.compile(r"[\s,;/+|:&()\[\]{}\"']+")
_PARTS = re.compile(r"[^0-9a-z]+")
NEURAL_ALIASES = frozenset({"gnn", "pinn", "rnn", "cnn", "dnn", "bilstm", "bigru", "convlstm", "transformer", "neuralnet", "neuralnetwork"})   # names outside the inventory that are plainly networks
# Latin lookalikes of Cyrillic and Greek letters (a confusables fold, not a full table); the Greek iota and the Cyrillic i / palochka may stand for 'i' or 'l', so both foldings are tried
_CONFUSABLE = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "ѕ": "s", "ј": "j", "к": "k", "м": "m", "т": "t", "н": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ɡ": "g",
               "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "κ": "k", "η": "n", "ε": "e", "υ": "u", "χ": "x", "γ": "y", "β": "b", "ς": "s", "σ": "o", "μ": "u", "ω": "w", "θ": "o", "δ": "d"}
_ILIKE = {"ι": ("i", "l"), "і": ("i", "l"), "ӏ": ("l", "l"), "ı": ("i", "l"), "ǀ": ("l", "l"), "ℓ": ("l", "l")}


def _canon_forms(value: str) -> list[str]:
    """The canonical spellings of a string: NFKD-normalised (fullwidth and other compatibility forms become ASCII), zero-width and other format characters and combining marks removed, lower-cased, Cyrillic / Greek
    lookalikes folded to Latin (two foldings for the ambiguous i / l lookalikes), ``-`` and ``.`` and ``_`` kept as separators."""
    text = "".join(ch for ch in unicodedata.normalize("NFKD", value) if unicodedata.category(ch) not in ("Cf", "Mn", "Cc") or ch in "\t\n ").lower()
    return [text.translate(str.maketrans({**_CONFUSABLE, **{k: v[j] for k, v in _ILIKE.items()}})) for j in (0, 1)]


def _compact(token: str) -> str:
    return _PARTS.sub("", token)


_INVENTORY_COMPACT = frozenset(_compact(x) for x in NEURAL_KINDS | NEURAL_STRATEGIES) | NEURAL_ALIASES
_KNOWN_COMPACT = frozenset(_compact(x) for x in KNOWN_NON_NEURAL)


def _word_forms(value: str) -> list[list[str]]:
    """The word lists of a string under both lookalike foldings: NFKD, format characters and combining marks dropped, split at every non-alphanumeric run AND at CamelCase boundaries (``LSTMModel`` -> lstm, model; ``kerasLSTM`` -> keras, lstm), lower-cased."""
    out = []
    for j in (0, 1):
        raw = "".join(ch for ch in unicodedata.normalize("NFKD", value) if unicodedata.category(ch) not in ("Cf", "Mn", "Cc") or ch in "\t\n ")
        raw = raw.translate(str.maketrans({**_CONFUSABLE, **{k: v[j] for k, v in _ILIKE.items()}}))
        spaced = re.sub(r"[^0-9A-Za-z]+", " ", raw)
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", spaced)
        out.append([w.lower() for w in spaced.split() if w])
    return out


def _allowed_kind(value: str) -> bool:
    """True only for a known non-neural kind (``ALLOWED_NON_NEURAL``): the words, minus benign trailing words (Regressor, Classifier, CV, a version), joined compactly, must be on the list under EVERY folding."""
    for words in _word_forms(value):
        w = list(words)
        while len(w) > 1 and w[-1] in BENIGN_SUFFIX:
            w.pop()
        if not w or "".join(w) not in ALLOWED_NON_NEURAL:
            return False
    return True


def _architecture_named(value: str) -> bool:
    """A neural architecture named anywhere in a string beyond the closed inventory: a CamelCase / separated word (or its plural) in the inventory or ``ARCH_VOCAB``, or a long architecture stem glued into a word (``deeplstm``)."""
    for words in _word_forms(value):
        for w in words:
            for c in {w, w[:-1] if w.endswith("s") else w}:
                if c in _INVENTORY_COMPACT or c in ARCH_VOCAB:
                    return True
        glued = "".join(words)
        if any(stem in glued for stem in _STEMS):
            return True
        for i in range(len(words) - 1):
            if words[i] + words[i + 1] in _INVENTORY_COMPACT | ARCH_VOCAB:
                return True
    return False


def _neural_part(p: str) -> bool:
    if not p:
        return False
    cands = {p, re.sub(r"(v?\d+)$", "", p)}
    if p.startswith("bi") and len(p) > 4:
        cands.add(p[2:])
    return any(c in _INVENTORY_COMPACT and (len(c) > 2 or c == p) for c in cands)


def _norm_tokens(value: str) -> list[str]:
    """The canonical tokens of a string value: the whole string and its separator-split pieces, each compacted (case, spaces, ``-``, ``_``, ``.``, zero-width characters and fullwidth or lookalike letters do not matter)."""
    out = set()
    for form in _canon_forms(value):
        whole = form.strip()
        out.add(_compact(whole))
        out.update(_compact(t) for t in _SPLIT.split(whole))
    return [t for t in out if t]


def _is_neural_string(value: str) -> bool:
    return _is_neural_string_closed(value) or _architecture_named(value)


def _is_neural_string_closed(value: str) -> bool:
    """A neural inventory name, alias or dotted class path (``torch.nn.LSTM``), a versioned (``lstm2``) or ``bi``-prefixed (``bilstm``) one, in any spelling of ``_norm_tokens``; two-word names such as ``neural sde`` meet ``neural_sde``."""
    for form in _canon_forms(value):
        whole = form.strip()
        if _compact(whole) in _INVENTORY_COMPACT:
            return True
        for piece in _SPLIT.split(whole):
            if _compact(piece) in _INVENTORY_COMPACT or any(_neural_part(p) for p in _PARTS.split(piece)):
                return True
            words = [w for w in _PARTS.split(piece) if w]
            for i in range(len(words) - 1):                                                       # adjacent words that together spell a two-word name: 'neural sde', 'deep hedging', 'recurrent ppo'
                if _compact(words[i] + words[i + 1]) in _INVENTORY_COMPACT:
                    return True
        words = [w for w in _PARTS.split(whole) if w]
        if any(_compact(words[i] + words[i + 1]) in _INVENTORY_COMPACT for i in range(len(words) - 1)):
            return True
    return False


def _names_neural(node, key: str | None = None) -> bool:
    """True when a spec / params structure names a neural strategy or neural kind: a RECURSIVE walk of every string value (and every key) against the neural inventory, whatever the key is called (``kind``,
    ``model_kind``, ``estimator``, ``net``, ``type``, ``family``, ...), insensitive to case, padding, separators (space, ``-``, ``_``, ``.``), Unicode compatibility forms (fullwidth), zero-width characters and Cyrillic / Greek
    lookalikes. A string under a model-naming key (MODEL_KEYS) that is neither a known neural nor a known non-neural kind is treated as neural: unknown fails closed."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str) and _is_neural_string(k):
                return True
            if _names_neural(v, _canon_forms(k)[0].strip() if isinstance(k, str) else None):
                return True
    elif isinstance(node, (list, tuple, set, frozenset)):
        return any(_names_neural(v, key) for v in node)
    elif isinstance(node, str):
        if _is_neural_string(node):
            return True
        if key in MODEL_KEYS and node.strip() and not _allowed_kind(node):                               # default-deny under a model-naming key
            return True
    return False


@dataclass(frozen=True)
class ArtifactRef:
    sha256: str
    kind: str
    size: int

    def to_dict(self) -> dict:
        return {"sha256": self.sha256, "kind": self.kind, "size": self.size}


def _serialise(obj, kind: str) -> bytes:
    if kind == "json":
        return json.dumps(obj, sort_keys=True, default=_json_default).encode()
    if kind == "npz":
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: np.asarray(v) for k, v in obj.items()})
        return buf.getvalue()
    if kind == "frame":
        buf = io.BytesIO()
        pickle.dump(obj, buf, protocol=4)
        return buf.getvalue()
    if kind == "bytes":
        return bytes(obj)
    raise ValueError(f"kind must be one of {KINDS}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sha: str) -> Path:
        return self.root / sha[:2] / sha[2:]

    def put(self, obj, kind: str = "json") -> ArtifactRef:
        data = _serialise(obj, kind)
        sha = hashlib.sha256(data).hexdigest()
        path = self._path(sha)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)                                               # atomic: a reader never sees a half-written artifact
        return ArtifactRef(sha, kind, len(data))

    def get(self, ref: ArtifactRef | dict | str, kind: str | None = None):
        sha = ref if isinstance(ref, str) else (ref["sha256"] if isinstance(ref, dict) else ref.sha256)
        kind = kind or (ref["kind"] if isinstance(ref, dict) else getattr(ref, "kind", None))
        if kind is None:
            raise ValueError("pass kind when loading by hash string")
        path = self._path(sha)
        if not path.exists():
            raise KeyError(f"artifact {sha[:12]} is not in the store")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"artifact {sha[:12]} is corrupted: its content no longer matches its hash")
        if kind == "json":
            return json.loads(data)
        if kind == "npz":
            with np.load(io.BytesIO(data)) as z:
                return {k: z[k] for k in z.files}
        if kind == "frame":
            return pickle.loads(data)       # noqa: S301 - integrity verified by the hash above; the store is trusted local storage
        return data

    def exists(self, ref) -> bool:
        sha = ref if isinstance(ref, str) else (ref["sha256"] if isinstance(ref, dict) else ref.sha256)
        return self._path(sha).exists()

    def verify(self) -> list[str]:
        """Re-hash every stored object and return the hashes that no longer match (an empty list means the store is intact)."""
        bad = []
        for p in self.root.glob("*/*"):
            if p.suffix == ".tmp":
                continue
            sha = p.parent.name + p.name
            if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                bad.append(sha)
        return bad

    def list(self) -> list[str]:
        return sorted(p.parent.name + p.name for p in self.root.glob("*/*") if p.suffix != ".tmp")

    def gc(self, keep: set[str]) -> int:
        """Delete every object whose hash is not in ``keep``; returns the number removed."""
        n = 0
        for sha in self.list():
            if sha not in keep:
                self._path(sha).unlink()
                n += 1
        return n


DDL = """
CREATE TABLE IF NOT EXISTS models (
    name TEXT NOT NULL, version INTEGER NOT NULL, stage TEXT NOT NULL, created TEXT NOT NULL, description TEXT, params TEXT, metrics TEXT, data_key TEXT,
    config_fingerprint TEXT, git_commit TEXT, parent_version INTEGER, artifact TEXT, tags TEXT, PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS stage_log (name TEXT, version INTEGER, stage TEXT, at TEXT, note TEXT);
"""


def _git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class ModelRegistry:
    def __init__(self, db_path: str | Path, store: ArtifactStore | None = None, root: Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.store = store or ArtifactStore(self.db_path.parent / "artifacts")
        self.root = root or self.db_path.parent
        with self._con() as con:
            con.executescript(DDL)

    def _con(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def register(self, name: str, params: dict | None = None, artifact=None, artifact_kind: str = "json", metrics: dict | None = None, data_key: str = "",
                 config_fingerprint: str = "", parent_version: int | None = None, tags: list[str] | None = None, description: str = "", stage: str = "staging") -> int:
        """Record a new version of ``name`` (the next integer) and return it. ``artifact`` (a fitted model's parameters, weights, a table...) goes into the store."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        ref = self.store.put(artifact, artifact_kind).to_dict() if artifact is not None else None
        with self._con() as con:
            last = con.execute("SELECT COALESCE(MAX(version), 0) FROM models WHERE name = ?", (name,)).fetchone()[0]
            if parent_version is not None and not con.execute("SELECT 1 FROM models WHERE name = ? AND version = ?", (name, parent_version)).fetchone():
                raise KeyError(f"parent version {parent_version} of '{name}' does not exist")
            version = int(last) + 1
            con.execute("INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (name, version, "staging", datetime.now(timezone.utc).isoformat(timespec="seconds"), description, json.dumps(params or {}, sort_keys=True, default=_json_default),
                         json.dumps(metrics or {}, sort_keys=True, default=_json_default), data_key, config_fingerprint, _git_commit(self.root), parent_version,
                         json.dumps(ref) if ref else None, json.dumps(tags or [])))
            con.execute("INSERT INTO stage_log VALUES (?,?,?,?,?)", (name, version, "staging", datetime.now(timezone.utc).isoformat(timespec="seconds"), "registered"))
        if stage != "staging":
            self.promote(name, version, stage)
        return version

    def register_run(self, manager, run_id: str, name: str | None = None, **kwargs) -> int:
        """Register a recorded experiment run as a model version: the spec as ``params``, the headline metrics, the data key and the config fingerprint of the run."""
        import sqlite3 as _sq

        spec = manager.spec_of(run_id)
        with _sq.connect(manager.db_path) as con:
            row = con.execute("SELECT sharpe, cagr, ann_vol, max_drawdown, ann_turnover, deflated_sharpe_probability, n_trials, data_version, config_fingerprint FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        keys = ("sharpe", "cagr", "ann_vol", "max_drawdown", "ann_turnover", "deflated_sharpe_probability", "n_trials")
        metrics = {k: v for k, v in zip(keys, row[:7])} | {"run_id": run_id}
        with _sq.connect(manager.db_path) as con:                                                    # the run's benchmark / validation label (S14.0.27 amended); a run without one is 'unknown/legacy'
            lab = con.execute("SELECT validation_label, validation_json FROM runs WHERE run_id = ?", (run_id,)).fetchone() if "validation_label" in {c[1] for c in con.execute("PRAGMA table_info(runs)")} else None
        detail = json.loads(lab[1]) if lab and lab[1] else {}
        metrics |= {"validation_status": (lab[0] if lab and lab[0] else "unknown/legacy"), "promotion_eligible": detail.get("promotion_eligible"), "validation_experiment_db": str(Path(manager.db_path).resolve())}
        return self.register(name or spec.name, params=spec.to_dict(), metrics=metrics, data_key=str(row[7]), config_fingerprint=str(row[8]), description=f"recorded run {run_id}", **kwargs)

    def _row(self, con, name, version):
        return con.execute("SELECT name, version, stage, created, description, params, metrics, data_key, config_fingerprint, git_commit, parent_version, artifact, tags FROM models "
                           "WHERE name = ? AND version = ?", (name, version)).fetchone()

    def resolve(self, name: str, version: int | str | None = None) -> int:
        """A version number from an explicit number, a stage name (``production`` / ``staging``) or ``None`` (production, else the latest)."""
        with self._con() as con:
            if isinstance(version, int):
                return version
            if version in STAGES:
                row = con.execute("SELECT MAX(version) FROM models WHERE name = ? AND stage = ?", (name, version)).fetchone()[0]
            else:
                row = (con.execute("SELECT MAX(version) FROM models WHERE name = ? AND stage = 'production'", (name,)).fetchone()[0]
                       or con.execute("SELECT MAX(version) FROM models WHERE name = ?", (name,)).fetchone()[0])
        if row is None:
            raise KeyError(f"no model '{name}'" + (f" at stage '{version}'" if version in STAGES else ""))
        return int(row)

    def get(self, name: str, version: int | str | None = None) -> dict:
        v = self.resolve(name, version)
        with self._con() as con:
            r = self._row(con, name, v)
        if r is None:
            raise KeyError(f"model '{name}' has no version {v}")
        keys = ("name", "version", "stage", "created", "description", "params", "metrics", "data_key", "config_fingerprint", "git_commit", "parent_version", "artifact", "tags")
        d = dict(zip(keys, r))
        for k in ("params", "metrics", "artifact", "tags"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def load(self, name: str, version: int | str | None = None):
        """The artifact of a version (production by default), integrity-checked by the store."""
        rec = self.get(name, version)
        if rec["artifact"] is None:
            raise ValueError(f"{name} v{rec['version']} has no artifact")
        return self.store.get(rec["artifact"])

    def promotion_check(self, name: str, version: int) -> tuple:
        """``(eligible, reason)`` for promoting ``name`` v``version`` to production. A model whose spec names a neural / complex architecture (or whose recorded run label names a gated model) needs a PROMOTION-ELIGIBLE benchmark
        record: its run's label, RE-READ from the experiment database at promotion time (the value copied into this registry is not trusted), must be ``benchmark_passed``. ``unvalidated`` (opted down, no ladder), ``benchmark_recorded`` (a ladder
        record only: policy ml.forward_return.neural calls that promotion-ineligible), failed, incomplete, missing or unreadable are refused. A non-neural model is unaffected. A policy control, not a security boundary: a direct SQL edit of the registry file is outside it."""
        with self._con() as con:
            row = self._row(con, name, version)
        if row is None:
            raise KeyError(f"model '{name}' has no version {version}")
        params = json.loads(row[5]) if row[5] else {}
        metrics = json.loads(row[6]) if row[6] else {}
        stored = metrics.get("validation_status")
        neural = _names_neural(params) or (stored not in (None, "no_gated_model", "unknown/legacy"))
        if not neural:
            return True, "no neural architecture in this model: the benchmark policy does not apply"
        status, why_src = None, ""
        db, rid = metrics.get("validation_experiment_db"), metrics.get("run_id")
        if isinstance(db, str) and isinstance(rid, str) and Path(db).exists():
            try:
                with sqlite3.connect(db) as con:
                    cols = {c[1] for c in con.execute("PRAGMA table_info(runs)")}
                    r = con.execute("SELECT validation_label, validation_json FROM runs WHERE run_id = ?", (rid,)).fetchone() if "validation_label" in cols else None
                status = (r[0] if r and r[0] else "unknown/legacy") if r is not None or "validation_label" in cols else "unknown/legacy"
                eligible = bool(json.loads(r[1]).get("promotion_eligible")) if r and r[1] else False
            except (sqlite3.Error, ValueError):
                status, eligible, why_src = None, False, " (the experiment record could not be read)"
        else:
            eligible, why_src = False, " (no readable experiment record: the label of a model registered without its run is not trusted)"
        if status == "benchmark_passed" and eligible:
            return True, "benchmark passed (re-read from the experiment record)"
        return False, (f"{name} v{version} contains a neural / complex model whose benchmark status is {status!r}{why_src}: promotion to production needs a promotion-eligible benchmark record "
                       "(MASTER_SPEC S14.0.27 as amended, A-001): an unvalidated run, a ladder record alone, a failed or missing benchmark cannot be promoted")

    def promote(self, name: str, version: int, stage: str, note: str = "") -> None:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if stage == "production":
            ok, why = self.promotion_check(name, version)
            if not ok:
                raise PromotionRefused(why)
        with self._con() as con:
            if self._row(con, name, version) is None:
                raise KeyError(f"model '{name}' has no version {version}")
            if stage == "production":
                for (old,) in con.execute("SELECT version FROM models WHERE name = ? AND stage = 'production' AND version != ?", (name, version)).fetchall():
                    con.execute("UPDATE models SET stage = 'archived' WHERE name = ? AND version = ?", (name, old))
                    con.execute("INSERT INTO stage_log VALUES (?,?,?,?,?)", (name, old, "archived", now, f"superseded by v{version}"))
            con.execute("UPDATE models SET stage = ? WHERE name = ? AND version = ?", (stage, name, version))
            con.execute("INSERT INTO stage_log VALUES (?,?,?,?,?)", (name, version, stage, now, note))

    def lineage(self, name: str, version: int | None = None) -> list[dict]:
        """The chain of versions this one was derived from, newest first."""
        v = self.resolve(name, version)
        out = []
        while v is not None:
            rec = self.get(name, v)
            out.append({"version": rec["version"], "stage": rec["stage"], "created": rec["created"], "metrics": rec["metrics"]})
            v = rec["parent_version"]
        return out

    def versions(self, name: str | None = None) -> pd.DataFrame:
        """All versions with their stage and headline metrics, as a table."""
        with self._con() as con:
            rows = con.execute("SELECT name, version, stage, created, metrics, data_key, git_commit, parent_version, description FROM models" + (" WHERE name = ?" if name else "")
                               + " ORDER BY name, version", (name,) if name else ()).fetchall()
        out = pd.DataFrame(rows, columns=["name", "version", "stage", "created", "metrics", "data_key", "git_commit", "parent_version", "description"])
        if len(out):
            metric_frame = pd.DataFrame([json.loads(m) for m in out["metrics"]])
            out = pd.concat([out.drop(columns="metrics"), metric_frame], axis=1)
        return out

    def history(self, name: str) -> pd.DataFrame:
        with self._con() as con:
            return pd.read_sql_query("SELECT version, stage, at, note FROM stage_log WHERE name = ? ORDER BY at, rowid", con, params=(name,))
