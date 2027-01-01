"""The experiment and model registry: SQLite for the records, plain files for the artifacts.

Layout under the registry root (default ``artifacts/ml``)::

    registry.sqlite                      tables: experiments, trials, metrics, artifacts, models, feature_sets, predictions, forward_signals
    experiments/<id>/config.yaml         the merged configuration the experiment ran with
                     metrics.json        the flat metrics (also in the ``metrics`` table)
                     predictions.parquet out-of-sample scores with their segment and the realised target
                     positions.parquet   target weights (date x asset)
                     returns.parquet     net / gross returns, costs, turnover, benchmark, segment
                     model.pkl           the final model, fitted to all labelled data
                     report.json         everything the dashboard shows
                     report.html         the same as one self-contained page
    models/<model_id>.pkl                registered models (a copy of an experiment's final model, with a stage)
    features/<dataset_key>/              a saved dataset (features, targets, prices, returns)
    predictions/<id>.parquet             forward-test signals
    reports/                             exports

The registry is also where the TRIAL COUNT lives. Every experiment run and every search trial on a dataset is a recorded look at that data; ``trial_count`` is what the deflated Sharpe ratio of the next
result is deflated by, so a result cannot be reported as if it were the first thing tried.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT

import hashlib
import json
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from ..benchmarks import validation_status as vs

import pandas as pd
import yaml

from .r5_schema import MIGRATIONS as RELEASE_5_MIGRATIONS
from src.utils.timeparse import as_timestamp

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, name TEXT, created TEXT, status TEXT, config_hash TEXT, dataset_key TEXT, universe TEXT, model_kind TEXT, target TEXT, horizon INTEGER,
    signal_method TEXT, trials_at_run INTEGER, notes TEXT, artifact_dir TEXT, parent_id TEXT, stage TEXT DEFAULT 'none', seconds REAL, source TEXT);
CREATE TABLE IF NOT EXISTS metrics (experiment_id TEXT, segment TEXT, name TEXT, value REAL, PRIMARY KEY (experiment_id, segment, name));
CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT, dataset_key TEXT, experiment_id TEXT, number INTEGER, params TEXT, value REAL, seconds REAL, created TEXT, stage TEXT);
CREATE TABLE IF NOT EXISTS artifacts (experiment_id TEXT, name TEXT, path TEXT, kind TEXT, bytes INTEGER, sha256 TEXT, PRIMARY KEY (experiment_id, name));
CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, experiment_id TEXT, kind TEXT, path TEXT, created TEXT, stage TEXT, features TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS feature_sets (id TEXT PRIMARY KEY, dataset_key TEXT, created TEXT, path TEXT, n_rows INTEGER, n_features INTEGER, start TEXT, end TEXT, universe TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS predictions (experiment_id TEXT, segment TEXT, n INTEGER, path TEXT, ic REAL, PRIMARY KEY (experiment_id, segment));
CREATE TABLE IF NOT EXISTS forward_signals (id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT, signal_date TEXT, created TEXT, weights TEXT, scores TEXT, turnover REAL, realised REAL, realised_date TEXT);
"""
MIGRATIONS = [                                                  # additive and versioned: a migration is applied once, in order, inside one transaction; nothing here drops or rewrites an existing table
    (1, "verification_checks", """
CREATE TABLE IF NOT EXISTS verification_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, requirement_id TEXT NOT NULL, check_id TEXT NOT NULL, check_version INTEGER NOT NULL, subject_hash TEXT, status TEXT NOT NULL, tolerances TEXT, observed TEXT,
    environment TEXT, artifact_hash TEXT, artifact_path TEXT, reason TEXT, created TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_verification_requirement ON verification_checks (requirement_id, created);
"""),
    (2, "research_lineage", [
        "CREATE TABLE IF NOT EXISTS research_studies (study_id TEXT PRIMARY KEY, name TEXT, hypothesis TEXT, parent_study TEXT, baseline_hash TEXT, candidate_family TEXT, selection_rule TEXT, metrics TEXT, "
        "manifest_hash TEXT, plan_hash TEXT, budget TEXT, status TEXT, created TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS lineage_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, op_key TEXT NOT NULL, study_id TEXT NOT NULL, parent_key TEXT, kind TEXT NOT NULL, state TEXT NOT NULL, "
        "counts INTEGER NOT NULL DEFAULT 1, config_hash TEXT, feature_hash TEXT, dataset_key TEXT, data_identity TEXT, seed INTEGER, experiment_id TEXT, detail TEXT, at TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_lineage_study ON lineage_events (study_id, op_key)",
        "CREATE INDEX IF NOT EXISTS idx_lineage_op ON lineage_events (op_key, seq)",
        "CREATE TRIGGER IF NOT EXISTS lineage_events_no_update BEFORE UPDATE ON lineage_events BEGIN SELECT RAISE(ABORT, 'lineage events are append-only'); END",
        "CREATE TRIGGER IF NOT EXISTS lineage_events_no_delete BEFORE DELETE ON lineage_events BEGIN SELECT RAISE(ABORT, 'lineage events are append-only'); END",
        "CREATE TABLE IF NOT EXISTS experiment_tombstones (experiment_id TEXT PRIMARY KEY, name TEXT, status TEXT, config_hash TEXT, dataset_key TEXT, study_id TEXT, stage TEXT, parent_id TEXT, report_sha256 TEXT, "
        "deleted_at TEXT NOT NULL)",
    ]),
    (3, "provenance", [
        "CREATE TABLE IF NOT EXISTS provenance (seq INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL, identity TEXT NOT NULL, data_hash TEXT, code_hash TEXT, environment_hash TEXT, config_hash TEXT, "
        "features_hash TEXT, folds_hash TEXT, contract_hash TEXT, seed INTEGER, record TEXT NOT NULL, created TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_provenance_experiment ON provenance (experiment_id, seq)",
        "CREATE TRIGGER IF NOT EXISTS provenance_no_update BEFORE UPDATE ON provenance BEGIN SELECT RAISE(ABORT, 'provenance records are append-only'); END",
        "CREATE TRIGGER IF NOT EXISTS provenance_no_delete BEFORE DELETE ON provenance BEGIN SELECT RAISE(ABORT, 'provenance records are append-only'); END",
    ]),
    (4, "holdout_controls", [
        "CREATE TABLE IF NOT EXISTS evaluation_plans (plan_id TEXT PRIMARY KEY, study_id TEXT NOT NULL, content TEXT NOT NULL, content_hash TEXT NOT NULL, created TEXT NOT NULL)",
        "CREATE TRIGGER IF NOT EXISTS evaluation_plans_frozen_content BEFORE UPDATE ON evaluation_plans BEGIN SELECT RAISE(ABORT, 'an evaluation plan is immutable; create a new one'); END",
        "CREATE TRIGGER IF NOT EXISTS evaluation_plans_no_delete BEFORE DELETE ON evaluation_plans BEGIN SELECT RAISE(ABORT, 'evaluation plans are kept for audit'); END",
        "CREATE TABLE IF NOT EXISTS plan_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, state TEXT NOT NULL, actor TEXT, detail TEXT, at TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_plan_events ON plan_events (plan_id, seq)",
        "CREATE TRIGGER IF NOT EXISTS plan_events_no_update BEFORE UPDATE ON plan_events BEGIN SELECT RAISE(ABORT, 'plan events are append-only'); END",
        "CREATE TRIGGER IF NOT EXISTS plan_events_no_delete BEFORE DELETE ON plan_events BEGIN SELECT RAISE(ABORT, 'plan events are append-only'); END",
        "CREATE TABLE IF NOT EXISTS holdout_reservations (reservation_id TEXT PRIMARY KEY, plan_id TEXT NOT NULL, study_id TEXT NOT NULL, assets TEXT NOT NULL, range_start TEXT NOT NULL, range_end TEXT NOT NULL, "
        "outcome_hash TEXT, untouched INTEGER NOT NULL, overlaps TEXT, created TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_reservation_plan ON holdout_reservations (plan_id)",
        "CREATE TABLE IF NOT EXISTS holdout_access_log (seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, reservation_id TEXT, plan_id TEXT, study_id TEXT, access_kind TEXT NOT NULL, purpose TEXT, "
        "idempotency_key TEXT, actor TEXT, entry_point TEXT, status TEXT NOT NULL, result_ref TEXT, assets TEXT, range_start TEXT, range_end TEXT, detail TEXT)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_access_idempotency ON holdout_access_log (idempotency_key, status) WHERE idempotency_key IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS idx_access_reservation ON holdout_access_log (reservation_id, seq)",
        "CREATE TRIGGER IF NOT EXISTS access_log_no_update BEFORE UPDATE ON holdout_access_log BEGIN SELECT RAISE(ABORT, 'the holdout access log is append-only'); END",
        "CREATE TRIGGER IF NOT EXISTS access_log_no_delete BEFORE DELETE ON holdout_access_log BEGIN SELECT RAISE(ABORT, 'the holdout access log is append-only'); END",
    ]),
    (5, "selection_evidence_and_null_studies", [
        "CREATE TABLE IF NOT EXISTS selection_evidence (id INTEGER PRIMARY KEY AUTOINCREMENT, study_id TEXT NOT NULL, subject TEXT, method TEXT NOT NULL, status TEXT NOT NULL, assumptions TEXT, scope TEXT, "
        "dependence TEXT, limitations TEXT, reason TEXT, statistic TEXT, created TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_selection_study ON selection_evidence (study_id, id)",
        "CREATE TRIGGER IF NOT EXISTS selection_evidence_no_update BEFORE UPDATE ON selection_evidence BEGIN SELECT RAISE(ABORT, 'selection evidence is append-only'); END",
        "CREATE TABLE IF NOT EXISTS null_studies (null_id TEXT PRIMARY KEY, study_id TEXT NOT NULL, spec TEXT NOT NULL, spec_hash TEXT NOT NULL, state TEXT NOT NULL, planned INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0, "
        "result TEXT, created TEXT NOT NULL, finished TEXT)",
        "CREATE TABLE IF NOT EXISTS null_replications (id INTEGER PRIMARY KEY AUTOINCREMENT, null_id TEXT NOT NULL, replication INTEGER NOT NULL, seed INTEGER NOT NULL, promoted INTEGER NOT NULL, "
        "selected TEXT, statistic REAL, detail TEXT, created TEXT NOT NULL, UNIQUE (null_id, replication))",
    ]),
    (6, "gate_decisions", [
        "CREATE TABLE IF NOT EXISTS gate_decisions (seq INTEGER PRIMARY KEY AUTOINCREMENT, subject_id TEXT NOT NULL, gate TEXT NOT NULL, policy_version TEXT NOT NULL, status TEXT NOT NULL, stale INTEGER NOT NULL DEFAULT 0, "
        "evidence TEXT, reasons TEXT, actor TEXT, previous_seq INTEGER, at TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_gate_subject ON gate_decisions (subject_id, gate, seq)",
        "CREATE TRIGGER IF NOT EXISTS gate_decisions_no_update BEFORE UPDATE ON gate_decisions BEGIN SELECT RAISE(ABORT, 'gate decisions are append-only'); END",
        "CREATE TRIGGER IF NOT EXISTS gate_decisions_no_delete BEFORE DELETE ON gate_decisions BEGIN SELECT RAISE(ABORT, 'gate decisions are append-only'); END",
        "CREATE TABLE IF NOT EXISTS stage_changes (seq INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT NOT NULL, from_stage TEXT, to_stage TEXT NOT NULL, actor TEXT, note TEXT, gate_seq TEXT, at TEXT NOT NULL)",
        "CREATE TRIGGER IF NOT EXISTS stage_changes_no_update BEFORE UPDATE ON stage_changes BEGIN SELECT RAISE(ABORT, 'stage changes are append-only'); END",
    ]),
] + RELEASE_5_MIGRATIONS                                                                                     # 7 analysis records and policies, 8 the prospective ledger, 9 governance (Release 5)
CHECK_STATUSES = ("pass", "fail", "not_run", "blocked", "not_applicable")
STAGES = ("none", "candidate", "staging", "production", "archived")
SUBDIRS = ("experiments", "models", "features", "predictions", "reports")


SEAL_FIELDS = ("model_kinds", "neural_kinds", "gate_mode", "validation_status", "derived_from", "inherited_status", "fit_evidence")


def status_seal(exp_id: str, rec: dict) -> str:
    """A tamper-evident HMAC-SHA256 over (experiment id, status fields, lineage, fit-evidence digest) under the installation's integrity key (``ml.deep.integrity``: ``QUANT_LAB_INTEGRITY_KEY`` or a host-local
    key file; never in a client, never in a response). It makes an edit of ``benchmark_status.json`` after the fact DETECTABLE by this installation; it does not stop a person who can read the key and write the file."""
    from .deep import integrity

    body = {"experiment": exp_id, **{k: rec.get(k) for k in SEAL_FIELDS}}
    return integrity.sign_durable(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode())


MAX_STATUS_BYTES = 262_144                                                                           # a real record is a few hundred bytes; anything larger is hostile
MAX_STATUS_NESTING = 64


def read_status_record(path) -> dict | None:
    """The parsed ``benchmark_status.json`` or ``None`` for ANYTHING unreadable (oversized, deeply nested, not UTF-8, not JSON, not an object, any decode failure including RecursionError / MemoryError). Size and bracket nesting
    are bounded BEFORE parsing."""
    try:
        path = Path(path)
        if path.stat().st_size > MAX_STATUS_BYTES:
            return None
        raw = path.read_text(encoding="utf-8")
        depth = peak = 0
        in_str = esc = False
        for ch in raw:                                                                                    # bounded by MAX_STATUS_BYTES
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "[{":
                depth += 1
                peak = max(peak, depth)
                if peak > MAX_STATUS_NESTING:
                    return None
            elif ch in "]}":
                depth -= 1
        rec = json.loads(raw)
    except BaseException as exc:                                                                          # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None
    return rec if isinstance(rec, dict) else None


def seal_ok(exp_id: str, rec: dict) -> bool | None:
    """``None`` for a record written before seals existed (unsealed: read as before, flagged), ``True`` / ``False`` for a sealed one."""
    if "seal" not in rec:
        return None
    from .deep import integrity

    if not (rec["seal"] and isinstance(rec["seal"], str)):
        return False
    try:
        return integrity.hmac.compare_digest(status_seal(exp_id, rec), rec["seal"])
    except integrity.KeyUnavailable:                                                                 # no durable key: a seal cannot be verified, so it does not hold
        return False


def fit_evidence_valid(ev) -> bool:
    """Evidence that models were really FITTED in this run: at least one fitted model and one fold fit, with a digest of the fold fit records."""
    return isinstance(ev, dict) and int(ev.get("n_models") or 0) >= 1 and int(ev.get("folds_fitted") or 0) >= 1 and bool(ev.get("digest"))


_FIT_RUNS: dict = {}                                                                     # run_id -> digest, registered ONLY by fit_evidence_of on a real TrainResult holding fitted models, in this process


def fit_evidence_attested(ev) -> bool:
    """Structural validity AND attestation: the evidence carries a ``run_id`` that ``fit_evidence_of`` registered in THIS process for a real ``TrainResult`` with fitted models and the same digest. A hand-written dict
    (an API body, a script) cannot name such a run. Limits: a local process can still call ``fit_evidence_of`` on a stub; the artifacts of the run are not re-hashed here."""
    return fit_evidence_valid(ev) and isinstance(ev.get("run_id"), str) and _FIT_RUNS.get(ev["run_id"]) == ev.get("digest")


def fit_evidence_of(train) -> dict:
    """The fit evidence of a ``TrainResult``: the fitted models and fold fits it holds (a run rebuilt from saved predictions by ``load_run`` holds none)."""
    fitted = [f for f in (getattr(train, "folds", None) or []) if not f.get("skipped")]
    n_models = sum(1 for m in (getattr(train, "models", None) or []) if m is not None)
    digest = hashlib.sha256(json.dumps([str(f.get("train_rows_hash") or f.get("fit_cutoff") or i) for i, f in enumerate(fitted)] + [n_models], sort_keys=True).encode()).hexdigest()[:16]
    out = {"n_models": n_models, "folds_fitted": len(fitted) if n_models else 0, "digest": digest if n_models else ""}
    if n_models and type(train).__name__ == "TrainResult":                                           # only a real training result is registered as a run of this process
        import uuid

        out["run_id"] = uuid.uuid4().hex
        _FIT_RUNS[out["run_id"]] = digest
    return out


COMPOSITE_KINDS = ("stable_select", "model_ensemble")                                               # a registry row of one of these kinds names its networks only in the config: their neural-ness is never read from the row alone
MAX_LINEAGE_DEPTH = 16
FACTS_TABLE = "status_facts"


def _facts_seal(exp_id: str, facts: dict) -> str | None:
    """A seal over the facts written into the REGISTRY DATABASE at log time (kinds, own status, lineage). ``None`` when there is no durable key (the facts are then used only to STRENGTHEN a reading, never to relax it)."""
    from .deep import integrity

    body = {"facts": exp_id, **{k: facts.get(k) for k in ("model_kinds", "neural_kinds", "validation_status", "derived_from")}}
    try:
        return integrity.sign_durable(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode())
    except integrity.KeyUnavailable:
        return None


def _db_of(row: dict):
    """The registry database of a row (``<root>/registry.sqlite``, the root being two levels above ``artifact_dir``), or ``None`` when the row names none that exists."""
    try:
        d = Path(str(row.get("artifact_dir") or ""))
        db = d.parent.parent / "registry.sqlite"
        return db if str(row.get("artifact_dir") or "") and db.is_file() else None
    except Exception:                                                                                  # noqa: BLE001
        return None


def _db_query(db, sql: str, args: tuple = ()):
    import sqlite3

    conn = sqlite3.connect(str(db), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def _facts_of(db, exp_id: str) -> dict | None:
    """The facts of an experiment as written into the registry database: ``{..., 'trusted': bool}`` (trusted = the seal verifies), ``None`` when no row exists (a legacy experiment) or the table cannot be read."""
    if db is None:
        return None
    try:
        rows = _db_query(db, f"SELECT model_kinds, neural_kinds, validation_status, derived_from, seal FROM {FACTS_TABLE} WHERE experiment_id=?", (exp_id,))
    except Exception:                                                                                  # noqa: BLE001 - no table: legacy
        return None
    if not rows:
        return None
    r = rows[0]
    try:
        f = {"model_kinds": json.loads(r["model_kinds"] or "[]"), "neural_kinds": json.loads(r["neural_kinds"] or "[]"), "validation_status": r["validation_status"], "derived_from": json.loads(r["derived_from"] or "[]")}
    except Exception:                                                                                  # noqa: BLE001
        return {"model_kinds": [], "neural_kinds": ["unreadable"], "validation_status": "unvalidated", "derived_from": [], "trusted": False}
    from .deep import integrity

    try:
        f["trusted"] = bool(r["seal"]) and integrity.hmac.compare_digest(_facts_seal(exp_id, f) or "", r["seal"])
    except Exception:                                                                                  # noqa: BLE001
        f["trusted"] = False
    return f


def _tombstone_of(db, exp_id: str, live: bool = True) -> str | None:
    """The status a DELETED id is held to, derived from SEALED data first (R9-1): the sealed ``tombstone_status`` row decides whether a tombstone exists, so deleting the unsealed ``experiment_tombstones`` existence row
    (a database write, no key) hides nothing. In order: (1) a ``tombstone_status`` row whose seal verifies -> its status; one that does not verify, or has no status -> ``unvalidated``; (2) an existence row with no status row
    -> ``unvalidated``; (3) ``live=False`` (the id has no live row, the caller is asking about a deleted id) and a ``status_facts`` row survives -> the weakest of that sealed fact, ``unvalidated`` when the fact is unsealed or
    unreadable. ``None`` only when nothing at all records the id. A missing or damaged existence row is therefore never read as 'not deleted'."""
    if db is None:
        return None
    try:
        status_rows = _db_query(db, "SELECT validation_status, seal FROM tombstone_status WHERE experiment_id=?", (exp_id,))
    except Exception:                                                                                  # noqa: BLE001 - no such table (no deletion ever recorded), or unreadable
        status_rows = None
    try:
        exists = bool(_db_query(db, "SELECT 1 FROM experiment_tombstones WHERE experiment_id=?", (exp_id,)))
    except Exception:                                                                                  # noqa: BLE001
        exists = False
    if status_rows:
        r = status_rows[0]
        if not r["seal"] or not isinstance(r["validation_status"], str):
            return "unvalidated"
        from .deep import integrity

        try:
            ok = integrity.hmac.compare_digest(Registry._tomb_seal(exp_id, r["validation_status"]) or "", r["seal"])
        except Exception:                                                                              # noqa: BLE001
            ok = False
        return r["validation_status"] if ok else "unvalidated"
    if exists:
        return "unvalidated"                                                                           # a tombstone from before the status was kept (or its status row was removed)
    if not live:
        f = _facts_of(db, exp_id)
        if f is not None:
            if not f["trusted"] or f["neural_kinds"] or f["validation_status"] == "unvalidated" or f["derived_from"]:
                return "unvalidated" if (not f["trusted"] or f["validation_status"] == "unvalidated" or f["derived_from"]) else "benchmark_recorded"
            return "not_applicable"
    return None


def _config_neural(row: dict) -> list:
    """The neural kinds named in the experiment's ``config.yaml`` (bounded read). Used only to STRENGTHEN a reading: the file is editable, so it can add a neural kind, never remove one."""
    try:
        p = Path(str(row.get("artifact_dir") or "")) / "config.yaml"
        if not p.is_file() or p.stat().st_size > MAX_STATUS_BYTES:
            return []
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        from ..mllab import gate as bench_gate

        return bench_gate.neural_in(bench_gate.model_kinds(cfg["model"])) if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict) else []
    except BaseException as exc:                                                                       # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return []


class RegistryError(ValueError):
    """A request the user can fix (an unknown experiment, a bad stage)."""


class Registry:
    def __init__(self, root: str | Path = "artifacts/ml"):
        self.root = Path(root)
        for d in SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.sqlite"
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)
            self._migrate(c)

    @staticmethod
    def _migrate(c) -> None:
        c.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT, applied TEXT)")
        done = {r[0] for r in c.execute("SELECT version FROM schema_migrations")}
        for version, name, script in MIGRATIONS:
            if version in done:
                continue
            c.execute("BEGIN")
            try:
                statements = list(script) if isinstance(script, (list, tuple)) else [x.strip() for x in script.split(";") if x.strip()]       # a trigger body has semicolons: those migrations are lists
                for statement in statements:
                    c.execute(statement)
                c.execute("INSERT INTO schema_migrations VALUES (?,?,?)", (version, name, time.strftime("%Y-%m-%d %H:%M:%S")))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def schema_version(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()[0])

    # ------------------------------------------------------------------------------------------------------------ verification evidence
    def log_check(self, requirement_id: str, check_id: str, status: str, check_version: int = 1, subject_hash: str | None = None, tolerances: dict | None = None, observed: dict | None = None,
                  environment: dict | None = None, artifact_hash: str | None = None, artifact_path: str | None = None, reason: str | None = None) -> int:
        """Record one check result. Evidence is appended, never updated: a later run is another row."""
        if status not in CHECK_STATUSES:
            raise RegistryError(f"a check status is one of {', '.join(CHECK_STATUSES)}")
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO verification_checks (requirement_id, check_id, check_version, subject_hash, status, tolerances, observed, environment, artifact_hash, artifact_path, reason, created) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (requirement_id, check_id, int(check_version), subject_hash, status, json.dumps(tolerances or {}), json.dumps(observed or {}, default=str),
                                                                  json.dumps(environment or {}, default=str), artifact_hash, artifact_path, reason, time.strftime("%Y-%m-%d %H:%M:%S")))
            return int(cur.lastrowid)

    @checked_counts(non_negative=('limit',), maximum={'limit': MAX_COUNT})
    def list_checks(self, requirement_id: str | None = None, limit: int = 500) -> list[dict]:
        sql, args = "SELECT * FROM verification_checks" + (" WHERE requirement_id=?" if requirement_id else "") + " ORDER BY id DESC LIMIT ?", ([requirement_id] if requirement_id else []) + [int(limit)]
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(sql, args)]
        for r in rows:
            for k in ("tolerances", "observed", "environment"):
                r[k] = json.loads(r[k]) if r[k] else {}
        return rows

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def transaction(self):
        """One write transaction taken up front (``BEGIN IMMEDIATE``): concurrent writers, threads or processes, queue behind it instead of both reading the same state and both writing. Yields a connection;
        nothing else may call the registry's own locked methods inside the block."""
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    # ------------------------------------------------------------------------------------------------------------ experiments
    @staticmethod
    def new_id(name: str) -> str:
        return time.strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha1(f"{name}{time.time_ns()}".encode()).hexdigest()[:6]

    def experiment_dir(self, exp_id: str) -> Path:
        d = self.root / "experiments" / exp_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log_experiment(self, exp_id: str, cfg: dict, config_hash: str, dataset_key: str, trials_at_run: int, status: str = "done", seconds: float = 0.0, source: str = "platform",
                       parent_id: str | None = None, retrained: bool = False, fit_evidence: dict | None = None) -> None:
        """``parent_id`` makes this experiment a CHILD: unless it is ``retrained`` (a genuinely new training run), it inherits the WEAKEST validation status of its parents (S14.0.27 A-001: a derivation, such as a
        re-backtest or a meta-label, never launders an unvalidated status); the lineage and the inherited status are written beside the own gate mode. ``retrained`` is a CLAIM, not evidence: it is honoured only
        with ``fit_evidence`` (fitted models and fold fits of THIS run, see ``fit_evidence_of``); without it the experiment is treated as derived from its parent."""
        d = self.experiment_dir(exp_id)
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
        from ..mllab import gate as bench_gate                       # benchmark policy (owner decision 1): the experiment records the kinds of ALL its models (an ensemble stores model_kind 'model_ensemble'), which are neural, and the gate mode it ran under

        kinds = sorted(bench_gate.model_kinds(cfg["model"]))
        inherited = None
        genuinely_retrained = bool(retrained) and fit_evidence_attested(fit_evidence)
        if parent_id and not genuinely_retrained:
            inherited = vs.status_of_id(self, parent_id)                                   # a stored parent reads its record, lineage and tombstone; a DELETED parent reads its sealed tombstone status; an unknown one is legacy (never silently clean)
        own_unval = bool(bench_gate.neural_in(kinds)) and bench_gate.scope_mode() != "enforce"
        rec_status = {"model_kinds": kinds, "neural_kinds": bench_gate.neural_in(kinds), "gate_mode": bench_gate.scope_mode(),
                                                             "validation_status": "unvalidated" if own_unval or (inherited is not None and vs.rank(inherited) == vs.UNKNOWN_RANK) else None,
                                                             "derived_from": [parent_id] if inherited is not None else [], "inherited_status": inherited,
                                                             "fit_evidence": fit_evidence if genuinely_retrained else None}
        try:
            rec_status["seal"] = status_seal(exp_id, rec_status)
        except Exception as e:                                                                       # no durable integrity key: write NO seal; readers treat an unsealed neural record as unvalidated (fail closed), never a guessable key
            from .deep import integrity as _int

            if not isinstance(e, _int.KeyUnavailable):
                raise
        (d / "benchmark_status.json").write_text(json.dumps(rec_status, indent=1))
        uni = cfg["dataset"]["universe"]
        facts = {"model_kinds": kinds, "neural_kinds": rec_status["neural_kinds"], "validation_status": rec_status["validation_status"], "derived_from": rec_status["derived_from"]}
        with self._lock, self._conn() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS {FACTS_TABLE} (experiment_id TEXT PRIMARY KEY, model_kinds TEXT, neural_kinds TEXT, validation_status TEXT, derived_from TEXT, seal TEXT)")
            c.execute(f"INSERT OR REPLACE INTO {FACTS_TABLE} VALUES (?,?,?,?,?,?)", (exp_id, json.dumps(kinds), json.dumps(rec_status["neural_kinds"]), rec_status["validation_status"], json.dumps(rec_status["derived_from"]), _facts_seal(exp_id, facts)))
            c.execute("INSERT OR REPLACE INTO experiments (id, name, created, status, config_hash, dataset_key, universe, model_kind, target, horizon, signal_method, trials_at_run, notes, artifact_dir, parent_id, "
                      "seconds, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (exp_id, cfg["name"], time.strftime("%Y-%m-%d %H:%M:%S"), status, config_hash, dataset_key, uni if isinstance(uni, str) else f"{len(uni)} tickers", cfg["model"]["kind"],
                       cfg["dataset"]["target"], int(cfg["dataset"]["horizon"]), cfg["signal"]["method"], int(trials_at_run), cfg.get("notes", ""), str(d), parent_id, float(seconds), source))

    def log_metrics(self, exp_id: str, metrics: dict) -> None:
        """``metrics`` is ``{segment: {name: value}}`` (segment ``all`` for the whole out-of-sample run); non-numeric and non-finite values are skipped."""
        rows = [(exp_id, seg, name, float(v)) for seg, d in metrics.items() for name, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")]
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM metrics WHERE experiment_id=?", (exp_id,))
            c.executemany("INSERT OR REPLACE INTO metrics VALUES (?,?,?,?)", rows)
        (self.experiment_dir(exp_id) / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

    def log_artifact(self, exp_id: str, name: str, path: Path, kind: str) -> None:
        data = Path(path).read_bytes()
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?,?)", (exp_id, name, str(path), kind, len(data), hashlib.sha256(data).hexdigest()[:16]))

    @checked_counts(non_negative=('n',), maximum={'n': MAX_COUNT})
    def log_prediction_summary(self, exp_id: str, segment: str, n: int, path: Path, ic: float | None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?)", (exp_id, segment, int(n), str(path), None if ic is None else float(ic)))

    def set_status(self, exp_id: str, status: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE experiments SET status=? WHERE id=?", (status, exp_id))

    def get_experiment(self, exp_id: str) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
            if row is None:
                raise RegistryError(f"unknown experiment '{exp_id}'")
            metrics = c.execute("SELECT segment, name, value FROM metrics WHERE experiment_id=?", (exp_id,)).fetchall()
            arts = c.execute("SELECT name, path, kind, bytes FROM artifacts WHERE experiment_id=?", (exp_id,)).fetchall()
        out = dict(row)
        out["metrics"] = {}
        for m in metrics:
            out["metrics"].setdefault(m["segment"], {})[m["name"]] = m["value"]
        out["artifacts"] = [dict(a) for a in arts]
        return out

    def report(self, exp_id: str) -> dict:
        """The saved ``report.json`` of an experiment."""
        self.get_experiment(exp_id)                                         # an unknown id is reported as unknown, not as a missing file
        p = self.root / "experiments" / exp_id / "report.json"
        if not p.exists():
            raise RegistryError(f"experiment '{exp_id}' has no report")
        return json.loads(p.read_text())

    @checked_counts(non_negative=('limit',), maximum={'limit': MAX_COUNT})
    def list_experiments(self, limit: int = 200, universe: str | None = None, model_kind: str | None = None, stage: str | None = None, status: str = "done") -> list[dict]:
        q, args = "SELECT * FROM experiments WHERE status=?", [status]
        for col, val in (("universe", universe), ("model_kind", model_kind), ("stage", stage)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        q += " ORDER BY created DESC LIMIT ?"
        args.append(int(limit))
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def leaderboard(self, sort_by: str = "validation.sharpe", limit: int = 50, universe: str | None = None, descending: bool = True) -> list[dict]:
        """Experiments ranked by one metric (``segment.name``), each with its headline metrics and the trial count at the time it ran."""
        seg, _, name = sort_by.partition(".")
        rows = self.list_experiments(1000, universe)
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        with self._conn() as c:
            marks = ",".join("?" * len(ids))
            mets = c.execute(f"SELECT experiment_id, segment, name, value FROM metrics WHERE experiment_id IN ({marks})", ids).fetchall()
        by: dict[str, dict] = {}
        for m in mets:
            by.setdefault(m["experiment_id"], {})[f"{m['segment']}.{m['name']}"] = m["value"]
        out = [{**r, "metrics": by.get(r["id"], {}), "validation_status": self.benchmark_status_of(r)} for r in rows]
        out = [r for r in out if sort_by in r["metrics"]] + [r for r in out if sort_by not in r["metrics"]]
        out.sort(key=lambda r: (vs.rank(r["validation_status"]), sort_by not in r["metrics"], -(r["metrics"].get(sort_by, 0.0)) if descending else r["metrics"].get(sort_by, 0.0)))     # S14.0.27 amended: ONE order (ml.validation_status.RANK): passed / not applicable > recorded > unknown/legacy > unvalidated, then the metric
        return out[: int(limit)]

    @staticmethod
    def benchmark_status_of(row: dict) -> str:
        """The benchmark / validation status of a stored experiment: ``unvalidated`` (a neural member trained opted down, an unreadable / oversized / hostile / unsealed record, a missing record of a neural experiment or
        an unrecorded ensemble, or an unvalidated ANCESTOR), ``benchmark_recorded`` (neural, trained under the enforce gate: a ladder record, no acceptance evidence for the network) or ``not_applicable`` (no neural
        architecture). Neural-ness is decided from the REGISTRY (the row's ``model_kind``, the sealed facts written into the database at log time, the lineage in ``parent_id``, the tombstone of the id), never from the
        status file alone, which a person with file access can edit; the ``config.yaml`` can only strengthen a reading. It NEVER raises: any failure reads ``unvalidated`` (fail closed)."""
        try:
            return Registry._benchmark_status_unsafe(row)
        except BaseException as exc:                                                                      # noqa: BLE001 - RecursionError, MemoryError and anything else: fail closed
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return "unvalidated"
        finally:
            vs.note_consulted(str((row or {}).get("id") or ""))                                          # the runtime chokepoint: every status read leaves a trace for the route backstop test

    @staticmethod
    def _benchmark_status_unsafe(row: dict, _path: tuple = ()) -> str:
        exp_id = str(row.get("id") or Path(str(row.get("artifact_dir") or "")).name)
        if exp_id in _path or len(_path) >= MAX_LINEAGE_DEPTH:                                          # a cycle or an absurd depth in the lineage: fail closed
            return "unvalidated"
        _path = (*_path, exp_id)
        path = Path(str(row.get("artifact_dir") or "")) / "benchmark_status.json"
        from ..mllab import gate as bench_gate

        db = _db_of(row)
        kind = row.get("model_kind")
        facts = _facts_of(db, exp_id)
        row_neural = kind == "model_ensemble" or bool(bench_gate.neural_in(bench_gate.model_kinds({"kind": kind})))
        facts_neural = bool(facts and (facts["neural_kinds"] or facts["validation_status"] == "unvalidated"))
        composite_unknown = kind in COMPOSITE_KINDS and not (facts and facts["trusted"])                # a composite kind whose members the sealed facts do not vouch for: assume a network
        neural = row_neural or composite_unknown or facts_neural or bool(_config_neural(row))
        if facts and facts["trusted"] and facts["validation_status"] == "unvalidated":                  # the database says opted down, whatever the file now says
            return "unvalidated"
        tomb = _tombstone_of(db, exp_id)                                                                 # an id that was deleted and re-used keeps its tombstone's status: delete + re-log never clears it
        out = None
        if path.is_file():
            rec = read_status_record(path)
            if rec is None:
                return "unvalidated"
            sealed = seal_ok(exp_id, rec)
            if sealed is False:                                                                      # a sealed record that no longer verifies was edited: fail closed
                return "unvalidated"
            if sealed is None and (neural or rec.get("neural_kinds")):                               # R6-1 / R8-1: a neural record (by the registry, not only by the file) with NO seal is never trusted
                return "unvalidated"
            if rec.get("validation_status") == "unvalidated":
                return "unvalidated"
            own = "benchmark_recorded" if (rec.get("neural_kinds") or (facts and facts["neural_kinds"])) else "not_applicable"
            inh = rec.get("inherited_status")
            out = vs.inherit(own, [inh]) if inh is not None else own                                  # a child is never stronger than its parents
        elif neural:
            return "unvalidated"                                                                      # R6-2 / R8-1: a neural experiment with no record (deleted, or never written) fails closed
        else:
            out = "not_applicable"
        if facts and facts["trusted"]:
            parents = [str(p) for p in (facts["derived_from"] or []) if p]                              # sealed: a genuinely retrained child derives from nothing even though parent_id links it
        else:
            parents = [str(row["parent_id"])] if row.get("parent_id") else []                           # no sealed facts (legacy / edited): the registry row's parent_id is the lineage
        statuses = [out] + ([tomb] if tomb is not None else [])
        for pid in parents[:MAX_LINEAGE_DEPTH]:                                                         # R8-2: the lineage comes from the registry, so a file edit cannot cut it
            try:
                prow = _db_query(db, "SELECT * FROM experiments WHERE id=?", (pid,)) if db else None
            except Exception:                                                                          # noqa: BLE001
                statuses.append("unvalidated")
                continue
            if prow:
                statuses.append(Registry._benchmark_status_unsafe(dict(prow[0]), _path))
            elif db is not None:
                t = _tombstone_of(db, pid, live=False)                                                  # R8-12 / R9-1: a deleted parent keeps its sealed status, found even when the existence row was removed
                statuses.append(t if t is not None else "unknown/legacy")
        return vs.inherit(statuses[0], statuses[1:])

    @staticmethod
    def _tomb_seal(exp_id: str, status: str) -> str | None:
        from .deep import integrity

        try:
            return integrity.sign_durable(json.dumps({"tombstone": exp_id, "status": status}, sort_keys=True).encode())
        except integrity.KeyUnavailable:
            return None

    def _keep_tombstone_status(self, c, exp_id: str, status: str) -> None:
        c.execute("CREATE TABLE IF NOT EXISTS tombstone_status (experiment_id TEXT PRIMARY KEY, validation_status TEXT, seal TEXT)")
        c.execute("INSERT OR REPLACE INTO tombstone_status VALUES (?,?,?)", (exp_id, status, self._tomb_seal(exp_id, status)))

    def tombstone_status(self, exp_id: str) -> str | None:
        """``None`` when nothing records ``exp_id`` as deleted; otherwise the status kept when it was deleted (``unvalidated`` when it has none, no valid seal, or only the unsealed existence row remains). Derived from the SEALED
        rows first, see ``_tombstone_of``; a surviving sealed fact of an id with no live row also counts as a deletion."""
        with self._conn() as c:
            live = c.execute("SELECT 1 FROM experiments WHERE id=?", (exp_id,)).fetchone() is not None
        return _tombstone_of(self.path, exp_id, live)

    def delete_experiment(self, exp_id: str) -> None:
        """Remove an experiment's files and rows. What the research record needs survives it: a tombstone (its look still counts toward the trial count), the lineage events, the provenance record, the holdout
        access log, the gate decisions and the stage history are append-only and are not touched."""
        record = self.get_experiment(exp_id)
        kept_status = self.benchmark_status_of(record)                                                   # the status the experiment HAD, kept (sealed) in its tombstone: a deleted unvalidated trial stays unvalidated
        report_file = self.root / "experiments" / exp_id / "report.json"
        digest = hashlib.sha256(report_file.read_bytes()).hexdigest() if report_file.exists() else None
        with self._lock, self._conn() as c:
            study = c.execute("SELECT study_id FROM lineage_events WHERE experiment_id=? ORDER BY seq DESC LIMIT 1", (exp_id,)).fetchone()
            c.execute("INSERT OR REPLACE INTO experiment_tombstones (experiment_id, name, status, config_hash, dataset_key, study_id, stage, parent_id, report_sha256, deleted_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (exp_id, record.get("name"), record.get("status"), record.get("config_hash"), record.get("dataset_key"), study["study_id"] if study else None, record.get("stage"), record.get("parent_id"), digest,
                       time.strftime("%Y-%m-%d %H:%M:%S")))
            for t in ("metrics", "artifacts", "predictions"):
                c.execute(f"DELETE FROM {t} WHERE experiment_id=?", (exp_id,))
            c.execute("DELETE FROM experiments WHERE id=?", (exp_id,))
            self._keep_tombstone_status(c, exp_id, kept_status)
        shutil.rmtree(self.root / "experiments" / exp_id, ignore_errors=True)

    # ------------------------------------------------------------------------------------------------------------ trials
    def trial_count(self, dataset_key: str) -> int:
        """How many looks at this dataset have been recorded: finished experiments plus search trials. The next result's deflated Sharpe ratio counts them all."""
        with self._conn() as c:
            n_exp = c.execute("SELECT COUNT(*) FROM experiments WHERE dataset_key=? AND status='done'", (dataset_key,)).fetchone()[0]
            n_trials = c.execute("SELECT COUNT(*) FROM trials WHERE dataset_key=?", (dataset_key,)).fetchone()[0]
            n_gone = c.execute("SELECT COUNT(*) FROM experiment_tombstones WHERE dataset_key=? AND status='done'", (dataset_key,)).fetchone()[0]          # deleting an experiment does not un-try it
        return int(n_exp + n_trials + n_gone)

    def log_trial(self, study: str, dataset_key: str, number: int, params: dict, value: float, seconds: float, stage: str = "random", experiment_id: str | None = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO trials (study, dataset_key, experiment_id, number, params, value, seconds, created, stage) VALUES (?,?,?,?,?,?,?,?,?)",
                      (study, dataset_key, experiment_id, int(number), json.dumps(params, default=str, sort_keys=True), None if value != value else float(value), float(seconds), time.strftime("%Y-%m-%d %H:%M:%S"), stage))

    @checked_counts(non_negative=('limit',), maximum={'limit': MAX_COUNT})
    def list_trials(self, study: str | None = None, dataset_key: str | None = None, limit: int = 500) -> list[dict]:
        q, args = "SELECT * FROM trials WHERE 1=1", []
        for col, val in (("study", study), ("dataset_key", dataset_key)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._conn() as c:
            return [{**dict(r), "params": json.loads(r["params"])} for r in c.execute(q, args).fetchall()]

    # ------------------------------------------------------------------------------------------------------------ models
    def register_model(self, exp_id: str, model_bytes: bytes, kind: str, features: list, stage: str = "candidate", notes: str = "") -> str:
        if stage not in STAGES:
            raise RegistryError(f"stage must be one of {STAGES}")
        self.get_experiment(exp_id)
        model_id = f"{kind}-{exp_id}"
        path = self.root / "models" / f"{model_id}.pkl"
        path.write_bytes(model_bytes)
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?,?)", (model_id, exp_id, kind, str(path), time.strftime("%Y-%m-%d %H:%M:%S"), stage, json.dumps(list(features)), notes))
        return model_id

    def list_models(self, stage: str | None = None) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM models" + (" WHERE stage=?" if stage else "") + " ORDER BY created DESC", ([stage] if stage else [])).fetchall()
        return [{**dict(r), "features": json.loads(r["features"])} for r in rows]

    def load_model_bytes(self, model_id: str) -> bytes:
        with self._conn() as c:
            row = c.execute("SELECT path FROM models WHERE id=?", (model_id,)).fetchone()
        if row is None:
            raise RegistryError(f"unknown model '{model_id}'")
        return Path(row["path"]).read_bytes()

    def promote(self, model_id: str, stage: str, actor: str | None = None, note: str = "", approval: dict | None = None) -> dict:
        """Move a registered model to a stage; at most one model per experiment universe may be ``production`` (the previous one is archived).

        ``none`` and ``archived`` are always allowed (taking something out of use needs no evidence); ``candidate`` only registers; ``staging`` needs Gate B and ``production`` needs Gates A, B and C and a recorded
        human ``approval`` (``{"actor": ..., "note": ...}``): the gates are computed here from the persisted evidence (``gates.authorize_stage``), never read from the request. Every change is appended to
        ``stage_changes``. Returns the decision that allowed it."""
        if stage not in STAGES:
            raise RegistryError(f"stage must be one of {STAGES}")
        with self._conn() as c:
            row = c.execute("SELECT experiment_id, stage FROM models WHERE id=?", (model_id,)).fetchone()
        if row is None:
            raise RegistryError(f"unknown model '{model_id}'")
        from . import gates

        decision = gates.authorize_stage(self, model_id, row["experiment_id"], stage, approval)
        with self._lock, self._conn() as c:
            if stage == "production":
                uni = c.execute("SELECT universe FROM experiments WHERE id=?", (row["experiment_id"],)).fetchone()["universe"]
                c.execute("UPDATE models SET stage='archived' WHERE stage='production' AND experiment_id IN (SELECT id FROM experiments WHERE universe=?)", (uni,))
            c.execute("UPDATE models SET stage=? WHERE id=?", (stage, model_id))
            c.execute("UPDATE experiments SET stage=? WHERE id=?", (stage, row["experiment_id"]))
            c.execute("INSERT INTO stage_changes (model_id, from_stage, to_stage, actor, note, gate_seq, at) VALUES (?,?,?,?,?,?,?)",
                      (model_id, row["stage"], stage, (approval or {}).get("actor") or actor, note or (approval or {}).get("note", ""), json.dumps(decision.get("gate_seqs", {})), time.strftime("%Y-%m-%d %H:%M:%S")))
        return decision

    # ------------------------------------------------------------------------------------------------------------ feature sets
    def register_feature_set(self, dataset, dataset_key: str) -> str:
        fid = f"{dataset_key}-{dataset.meta.get('data_fingerprint', 'x')}"
        path = self.root / "features" / fid
        if not (path / "features.parquet").exists():
            dataset.save(path)
        s = dataset.summary()
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO feature_sets VALUES (?,?,?,?,?,?,?,?,?,?)", (fid, dataset_key, time.strftime("%Y-%m-%d %H:%M:%S"), str(path), s["n_rows"], s["n_features"], s["start"], s["end"],
                                                                                          str(dataset.meta.get("universe")), json.dumps({k: v for k, v in dataset.meta.items() if k != "skipped"}, default=str)))
        return fid

    def list_feature_sets(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT id, dataset_key, created, path, n_rows, n_features, start, end, universe FROM feature_sets ORDER BY created DESC").fetchall()]

    # ------------------------------------------------------------------------------------------------------------ forward signals
    def log_forward_signal(self, exp_id: str, signal_date, weights: dict, scores: dict, turnover: float) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO forward_signals (experiment_id, signal_date, created, weights, scores, turnover) VALUES (?,?,?,?,?,?)",
                            (exp_id, str(as_timestamp(signal_date, name="signal_date", naive=True, required=True).date()), time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(weights), json.dumps(scores), float(turnover)))
            return int(cur.lastrowid)

    def forward_signals(self, exp_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM forward_signals WHERE experiment_id=? ORDER BY signal_date", (exp_id,)).fetchall()
        return [{**dict(r), "weights": json.loads(r["weights"]), "scores": json.loads(r["scores"])} for r in rows]

    def set_realised(self, signal_id: int, realised: float, realised_date) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE forward_signals SET realised=?, realised_date=? WHERE id=?", (float(realised), str(as_timestamp(realised_date, name="realised_date", naive=True, required=True).date()), int(signal_id)))
