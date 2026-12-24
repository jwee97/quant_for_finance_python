"""The signed-authorisation OPERATIONAL route for fundamentals-derived signal panels (S15.2.28; owner decision of Dec 22: approved conditionally).

``POST /api/signalroute/dryrun``      operator + {operation, params} -> what the operation WOULD do (read-only), its ``dry_run_sha256`` and the confirmation phrase
``POST /api/signalroute/authorise``   operator + {operation, params, dry_run_sha256, confirm} -> a short-lived, single-use signed token (the server re-runs the dry run and checks it matches)
``POST /api/signalroute/execute``     operator + {operation, params, token} -> verifies, re-validates, atomically consumes the token, executes
``GET  /api/signalroute/status``      whether the route is configured (never a secret) and, with a valid credential, who you are
``GET  /api/signalroute/audit``       the last entries of the audit log and the result of verifying its chain (viewer role or above)

Two operations exist, and they are the ONLY way a fundamentals-derived panel reaches a stored registry or the prospective ledger:

``panel.register``       store a panel as a *registered panel* after the panel token (:mod:`src.fundamentals.lab.panelseal`) verifies and proves origin ``historical`` (a book sealed by the platform's loaders).
                         Simulated and typed panels are refused. The stored record carries a server HMAC; a record that is edited, copied from elsewhere or signed by a removed key is not used.
``ledger.commit_panel``  commit the last date of a REGISTERED panel (restricted to the assets of the platform's sealed book, at least five) to the prospective ledger under ``<name>@<version>``, as the operator.
                         The ledger classifies the commitment by its own clock (a panel dated inside the bundled history is a REPLAY and never counts as prospective evidence): the dry run shows the classification
                         it would get now.

Controls (each has adversarial tests in ``tests/test_verify_signedtoken_*.py``): operator identity and role from a credential in the ``Authorization`` header (never the body); a mandatory server-recorded dry
run; an explicit confirmation phrase checked by the server; a signed token bound to operator, operation, SHA-256 of the exact parameters, affected resources, dry-run result hash and the hash of the underlying state
(panel record, platform book calendar and assets, ledger content); expiry (at most ten minutes); single use with an atomic consumed-token store; per-resource exclusive locks and a full re-validation of the dry run
INSIDE the lock, immediately before the effect; fail closed on any error; every event in a hash-chained, HMAC-sealed audit log; no secret ever in a response.

NOT covered (honest): Machine-learning datasets do not consume registered panels (the dataset builder has no external-feature ingestion; building one is a separate, larger piece of work with its own point-in-time and
fingerprint requirements); the Alpha Lab's read-only scoring of an external panel still verifies the panel token without an operator (it changes no state). Code running inside the server process can still call
``lifecycle.commit_signal`` or ``panelseal.sign_panel`` directly: the route is a control on the HTTP surface and on the module's own API (:class:`Grant` cannot be built outside it), not a sandbox.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import re
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..alphalab import lifecycle as lc
from ..fundamentals.lab import panelseal as PS
from ..ml import prospective as pr
from ..utils.timeparse import parse_time
from . import authz as Z
from .alpha_ml_common import platform_prices
from .api import ApiError
from .integration_inputs import parse_signal_panel
from .payload import clean
from .typed import only

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,59}\Z")
VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,19}\Z")
PANEL_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
MAX_PANEL_TEXT = 110_000
PROBLEM_PREFIX = "signalroute"
_GRANT_KEY = object()


class Grant:
    """Proof that an execution is running under a consumed authorisation. Only :meth:`SignalRoute._execute` builds one; an effect function refuses anything else."""

    __slots__ = ("operator", "op", "jti", "used")

    def __init__(self, key, operator: str, op: str, jti: str):
        if key is not _GRANT_KEY:
            raise Z.AuthzError("a Grant can be created only by the authorisation route", 403, "no_grant")
        self.operator, self.op, self.jti, self.used = operator, op, jti, False

    def spend(self, op: str) -> None:
        if self.op != op or self.used:
            raise Z.AuthzError("this grant does not cover this effect (wrong operation or already spent)", 403, "no_grant")
        self.used = True


def _need_grant(grant, op: str) -> None:
    if not isinstance(grant, Grant):
        raise Z.AuthzError("this effect needs an authorisation grant from the signed-authorisation route", 403, "no_grant")
    grant.spend(op)


def _text(params: dict, key: str, cap: int) -> str:
    v = params.get(key)
    if not isinstance(v, str) or not v.strip() or len(v) > cap:
        raise ApiError(f"params.{key} must be text of 1 to {cap} characters")
    return v


# ------------------------------------------------------------------------------------------------------------------------------ registered panels
class PanelRegistry:
    """Registered panels: one JSON file per panel id with a server HMAC (``kid`` + ``mac``) over its canonical content."""

    def __init__(self, directory: Path):
        self.dir = Path(directory) / "panels"
        Z.private_dir(self.dir)

    @staticmethod
    def panel_id(text: str) -> str:
        return PS.panel_sha256(text)[:32]

    def _path(self, pid: str) -> Path:
        if not PANEL_ID_RE.match(pid):
            raise ApiError("params.panel_id must be 32 lower-case hex digits")
        return self.dir / f"{pid}.json"

    @staticmethod
    def _body_hash(record: dict) -> str:
        return Z.sha256_json({k: v for k, v in record.items() if k not in ("kid", "mac")})

    def write(self, keyring: Z.Keyring, record: dict, grant: Grant) -> dict:
        _need_grant(grant, "panel.register")
        path = self._path(record["panel_id"])
        full = {**record, "kid": keyring.active}
        full["mac"] = keyring.mac(keyring.active, b"panel-record", self._body_hash(record).encode("ascii"))
        tmp = path.with_suffix(".tmp." + os.urandom(4).hex())
        with Z.open_private(tmp, "w") as fh:
            fh.write(Z.canonical(full))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        return full

    def read(self, keyring: Z.Keyring, pid: str) -> dict | None:
        """The record when it exists and its HMAC verifies under a key still in the keyring; ``None`` when it does not exist; an :class:`AuthzError` when it exists but cannot be trusted."""
        path = self._path(pid)
        if not path.exists():
            return None
        try:
            rec = json.loads(path.read_text(encoding="ascii"))
            kid, mac = rec["kid"], rec["mac"]
            body = {k: v for k, v in rec.items() if k not in ("kid", "mac")}
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            raise Z.AuthzError("the registered panel record is unreadable", 409, "bad_record") from None
        if keyring.get(kid) is None or not isinstance(mac, str):
            raise Z.AuthzError("the registered panel was sealed with a key that is no longer accepted: register the panel again", 409, "bad_record")
        want = keyring.mac(kid, b"panel-record", Z.sha256_json(body).encode("ascii"))
        if not hmac.compare_digest(want.encode("ascii"), mac.encode("ascii", "replace")):
            raise Z.AuthzError("the registered panel record does not verify (edited or not written by this route)", 409, "bad_record")
        if body.get("panel_id") != pid or PS.panel_sha256(str(body.get("panel_text", "")))[:32] != pid:
            raise Z.AuthzError("the registered panel record does not match its id", 409, "bad_record")
        return rec


# ------------------------------------------------------------------------------------------------------------------------------ operations
class Op:
    name = ""
    description = ""
    keys: tuple[str, ...] = ()

    def validate(self, params: dict) -> dict:
        raise NotImplementedError

    def resources(self, params: dict) -> list[str]:
        raise NotImplementedError

    def dry_run(self, route: "SignalRoute", params: dict, now: datetime) -> tuple[dict, dict, dict]:
        """``(binding, state, preview)``: ``binding`` is the deterministic result the operator reviews (hashed into the token), ``state`` the underlying versions (hashed), ``preview`` volatile extras."""
        raise NotImplementedError

    def execute(self, route: "SignalRoute", params: dict, operator: str, grant: Grant, now: datetime) -> dict:
        raise NotImplementedError


class RegisterPanel(Op):
    name = "panel.register"
    description = "Register a platform-sealed, historical fundamentals panel (verified panel token) so that it can be committed to the prospective ledger"
    keys = ("panel_text", "panel_token")

    def validate(self, params: dict) -> dict:
        only(params, self.keys, "params of panel.register")
        text = _text(params, "panel_text", MAX_PANEL_TEXT)
        return {"panel_text": text.strip(), "panel_token": _text(params, "panel_token", PS.MAX_TOKEN_CHARS).strip()}

    def resources(self, params: dict) -> list[str]:
        return ["panel:" + PanelRegistry.panel_id(params["panel_text"])]

    def dry_run(self, route, params, now):
        try:
            payload = PS.verify_panel_token(params["panel_token"], params["panel_text"], now=now)
        except PS.PanelTokenError as error:
            raise Z.AuthzError(f"the panel token is refused: {error}", 409, "panel_token") from None
        if payload["origin"] != "historical":
            raise Z.AuthzError(f"only a panel whose token proves origin 'historical' can be registered; this one is '{payload['origin']}' (simulated and typed panels are never committed)", 409, "origin")
        panel = parse_signal_panel(params["panel_text"])
        pid = PanelRegistry.panel_id(params["panel_text"])
        existing = route.panels.read(route.keyring, pid)
        binding = {"panel_id": pid, "panel_sha256": payload["panel_sha256"], "origin": payload["origin"], "factor": payload["factor"], "book_digest": payload["book"], "first": payload["first"],
                   "last": payload["last"], "n_dates": int(len(panel)), "n_assets": int(panel.shape[1]), "assets": [str(c) for c in panel.columns], "panel_token_issued_at": payload["issued_at"]}
        state = {"panel_sha256": payload["panel_sha256"], "book_digest": payload["book"], "already_registered": existing is not None}
        return binding, state, {"effect": "writes one HMAC-sealed record to the panel registry; changes nothing else", "already_registered": existing is not None}

    def execute(self, route, params, operator, grant, now):
        binding, _, _ = self.dry_run(route, params, now)
        rec = {**{k: binding[k] for k in ("panel_id", "panel_sha256", "origin", "factor", "book_digest", "first", "last", "n_dates", "n_assets")}, "panel_text": params["panel_text"],
               "registered_by": operator, "registered_at": Z._utc_text(now)}
        route.panels.write(route.keyring, rec, grant)
        return {"registered": True, "panel_id": binding["panel_id"], "origin": binding["origin"], "n_assets": binding["n_assets"], "last": binding["last"]}


class CommitPanel(Op):
    name = "ledger.commit_panel"
    description = "Commit the last date of a registered panel (platform-book assets only) to the prospective ledger"
    keys = ("panel_id", "name", "version", "horizon")

    def validate(self, params: dict) -> dict:
        only(params, self.keys, "params of ledger.commit_panel")
        pid, name, version, h = params.get("panel_id"), params.get("name"), params.get("version", "1"), params.get("horizon")
        if not isinstance(pid, str) or not PANEL_ID_RE.match(pid):
            raise ApiError("params.panel_id must be 32 lower-case hex digits")
        if not isinstance(name, str) or not NAME_RE.match(name) or not isinstance(version, str) or not VERSION_RE.match(version):
            raise ApiError("params.name (letters, digits, '_', '.', '-', up to 60) and params.version (up to 20) are required")
        if isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= 252:
            raise ApiError("params.horizon must be a whole number of trading days between 1 and 252")
        return {"panel_id": pid, "name": name, "version": version, "horizon": h}

    def resources(self, params: dict) -> list[str]:
        return ["panel:" + params["panel_id"], "ledger:" + lc.strategy_version(params["name"], params["version"])]

    def _load(self, route, params, now):
        rec = route.panels.read(route.keyring, params["panel_id"])
        if rec is None:
            raise Z.AuthzError("no registered panel has this id: register it first (operation panel.register)", 409, "not_registered")
        if rec.get("origin") != "historical":
            raise Z.AuthzError("only a registered historical panel can be committed", 409, "origin")
        provider = getattr(route.app, "alpha_ml_registry_provider", None)
        if provider is None:
            raise ApiError("the prospective ledger is not available in this build")
        reg = provider()
        px, info = platform_prices(route.app)
        panel = parse_signal_panel(rec["panel_text"])
        last = parse_time(panel.index[-1], "panel last date")
        if last > px.index[-1]:
            raise Z.AuthzError(f"the panel's last date {last.date()} is after the last day of the platform's book ({px.index[-1].date()}): it cannot be committed against this book", 409, "future_panel")
        row = panel.iloc[-1].dropna()
        in_book = sorted(a for a in row.index if a in set(px.columns))
        if len(in_book) < 5:
            raise Z.AuthzError(f"only {len(in_book)} of the panel's {len(row)} assets on its last date are in the platform's sealed book; a commitment needs at least five (companies without prices in the book cannot be settled)", 409, "universe")
        return rec, reg, px, info, last, row[in_book]

    def dry_run(self, route, params, now):
        rec, reg, px, info, last, row = self._load(route, params, now)
        sv = lc.strategy_version(params["name"], params["version"])
        rows = pr._rows(reg, sv)                                                                    # noqa: SLF001
        ledger_version = Z.sha256_json(sorted([r["commitment_id"], r["content_hash"]] for r in rows))
        universe = "fundamentals-panel:" + rec["panel_id"][:12]
        key = pr.commit_key(sv, last, universe, params["horizon"])
        exists = any(r["commit_key"] == key for r in rows)
        values_sha = Z.sha256_json({a: round(float(v), 10) for a, v in row.items()})
        binding = {"panel_id": rec["panel_id"], "panel_record_sha256": PanelRegistry._body_hash({k: v for k, v in rec.items() if k not in ("kid", "mac")}), "strategy_version": sv, "horizon": params["horizon"],
                   "decision_ts": str(last.date()), "universe_version": universe, "assets": list(row.index), "values_sha256": values_sha, "book_first": info["first"], "book_last": info["last"],
                   "commit_key_exists": exists}
        state = {"panel_record_sha256": binding["panel_record_sha256"], "book_last": info["last"], "book_assets_sha256": Z.sha256_json(sorted(map(str, px.columns))), "ledger_version": ledger_version, "n_ledger_rows": len(rows)}
        cls, why = pr.classify(parse_time(Z._utc_text(now), "now"), last, last + pd.Timedelta(days=1), last, last, None)
        return binding, state, {"classification_if_committed_now": cls, "why": why, "effect": "appends ONE immutable commitment to the prospective ledger (or reports 'unchanged' if identical content exists)"}

    def execute(self, route, params, operator, grant, now):
        _need_grant(grant, "ledger.commit_panel")
        rec, reg, px, info, last, row = self._load(route, params, now)
        res = lc.commit_signal(reg, params["name"], params["version"], last, row, params["horizon"], "fundamentals-panel:" + rec["panel_id"][:12], data_cutoff=last, fit_cutoff=last, model_created=None,
                               actor=f"operator:{operator}")
        return {"committed": res.get("status"), "classification": res.get("classification"), "commitment_id": res.get("commitment_id"), "why": res.get("why")}


OPS: dict[str, Op] = {o.name: o for o in (RegisterPanel(), CommitPanel())}


# ------------------------------------------------------------------------------------------------------------------------------ the route
class SignalRoute:
    """The state machine: authenticate -> dry run (recorded) -> confirm -> token -> verify + lock + re-validate + consume -> execute."""

    def __init__(self, app, clock=None):
        self.app = app
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.dir = Path(app.root) / "data" / "user" / "authz"
        self._lock = threading.Lock()
        self.source_limiter = Z.Limiter(threshold=10)                 # wrong or missing operator credentials per peer address
        self.operator_limiter = Z.Limiter(threshold=60)               # refusals of an AUTHENTICATED operator's authorise / execute requests (a flood of audit entries needs a valid key)
        self._startup: dict = {}                                      # audit directory -> result of the one full chain verification done when the route is first used there
        self.keyring: Z.Keyring | None = None
        self.panels: PanelRegistry | None = None

    # -------------------------------------------------------------------------------------------------------- plumbing
    def _now(self) -> datetime:
        t = self.clock()
        if not isinstance(t, datetime) or t.tzinfo is None:
            raise Z.AuthzError("the server clock must be timezone-aware UTC", 503, "clock")
        return t.astimezone(timezone.utc)

    def _audit_log(self) -> Z.AuditLog:
        return Z.AuditLog(self.dir)

    def _log(self, event: str, now: datetime, **kw) -> None:
        try:
            self._audit_log().append(self.keyring, event, at=now, **kw)
        except Exception as error:                                                           # noqa: BLE001 - an unwritable log must stop the operation, not be skipped
            raise Z.AuthzError(f"the audit log cannot be written ({type(error).__name__}): the operation is refused", 503, "audit_unavailable") from None

    def _setup(self) -> tuple[Z.Directory, Z.Keyring]:
        """Load operators and keyring from the files named in the environment on every request (rotation needs no restart). Any problem closes the route."""
        directory, keyring = Z.Directory.load(), Z.Keyring.load()
        self.keyring = keyring
        self.panels = PanelRegistry(self.dir)
        return directory, keyring

    def _authenticate(self, role: str, now: datetime, op: str | None = None) -> tuple[str, str]:
        try:
            directory, _ = self._setup()
        except Z.AuthzError:
            self.keyring = None                                                    # not configured: refused WITHOUT an audit entry (an unconfigured route has no key to sign one with, and must not be a log-flooding target)
            raise
        src, t = ("src", Z.source()), now.timestamp()
        self.source_limiter.check(src, t)                                          # a locked source is refused before its credential is even looked at, and without a log line
        try:
            name, have = directory.authenticate(Z.credential())
        except Z.AuthzError as error:
            started = self.source_limiter.fail(src, t)
            self._log("refused", now, reason=f"{error.code}", op=op)
            if started:
                self._log("lockout", now, reason="source locked after repeated refused credentials (exponential backoff)", op=op)
            raise
        self.source_limiter.ok(src)
        self.operator_limiter.check(("op", name), t)
        if Z.ROLES[have] < Z.ROLES[role]:
            self._log("refused", now, operator=name, role=have, op=op, reason=f"role {have} may not do this (needs {role})")
            raise Z.AuthzError(f"the role '{have}' may not do this; it needs '{role}'", 403, "role")
        self._check_startup()
        return name, have

    def _operator_refusal(self, name: str, now: datetime) -> None:
        if self.operator_limiter.fail(("op", name), now.timestamp()):
            self._log("lockout", now, operator=name, reason="operator locked after repeated refused requests")

    def _check_startup(self) -> None:
        """The full chain is verified ONCE per audit directory, when the route is first used there (and on every explicit /audit request), never per request. A broken chain closes authorise and execute."""
        key = str(self.dir)
        if key not in self._startup:
            Z.harden_tree(self.dir)                                                          # files copied or restored with loose modes are tightened (0600 / 0700)
            self._startup[key] = self._audit_log().verify(self.keyring)

    def _chain_ok(self) -> bool:
        return self._startup.get(str(self.dir), {"ok": True})["ok"]

    @contextlib.contextmanager
    def ledger_write(self, strategy_version: str, actor: str, detail: str = "") -> Iterator[None]:
        """For the OTHER writers of the prospective ledger (the Alpha Lab and ML Lab commit actions, authorised by the page token only): take the same exclusive lock as ``ledger.commit_panel`` for this strategy
        version, so a route execution that revalidated the ledger is serialised with them, and record a signed audit entry (when the route is configured) that a lab commit was made. It does NOT require an operator."""
        res = ["ledger:" + strategy_version]
        with Z.resource_locks(self.dir, res):
            try:
                self.keyring = Z.Keyring.load()
            except Z.AuthzError:
                self.keyring = None
            if self.keyring is not None:
                self._log("lab_ledger_write", self._now(), role="page_token", op="lab.commit", resources=res, reason=f"{actor} commits to the ledger with the page token only (no operator)", detail=detail)
            yield

    @contextlib.contextmanager
    def privileged_write(self, action: str, resources: list[str], detail: str = "") -> Iterator[str]:
        """The operator-authenticated counterpart of :meth:`ledger_write` (owner directive, Dec 23, item 15): the Alpha Lab and ML Lab actions that change AUTHORITATIVE records (a ledger commitment or settlement, a promotion,
        a deleted formal experiment, a reset of the trial counts) need an operator credential (``Authorization: Bearer <key>``, role ``operator`` or ``admin``) that this route's directory recognises. The credential is checked
        on every call (fail closed: no operators file, a malformed or group-readable file, no keyring, an unknown, wrong or revoked key, a viewer, a locked source or operator, an unwritable audit log all refuse), the exclusive
        locks of ``resources`` are held, and a signed audit entry naming the OPERATOR (never the key) is written BEFORE the action runs; a failure of the action is logged too. It is not the dry-run/token route: that route
        stays the way to register panels and commit fundamentals panels; this one authenticates the existing lab commit actions without changing what they do."""
        now = self._now()
        name, role = self._authenticate("operator", now, op=action)
        with Z.resource_locks(self.dir, list(resources)):
            self._log("lab_privileged", now, operator=name, role=role, op=action, resources=list(resources), reason="authenticated operator performs a privileged lab action", detail=detail)
            try:
                yield name
            except BaseException as error:
                self._log("lab_privileged_failed", self._now(), operator=name, role=role, op=action, resources=list(resources), reason=f"the action raised {type(error).__name__}")
                raise

    @staticmethod
    def _op(body: dict) -> tuple[Op, dict]:
        name = body.get("operation")
        if not isinstance(name, str) or name not in OPS:
            raise ApiError(f"operation must be one of {sorted(OPS)}")
        params = body.get("params")
        if not isinstance(params, dict):
            raise ApiError("params must be an object")
        op = OPS[name]
        return op, op.validate(params)

    @staticmethod
    def _confirm_phrase(op: str, dry: str) -> str:
        return f"CONFIRM {op} {dry[:12]}"

    def _dry(self, op: Op, params: dict, now: datetime) -> tuple[dict, dict, dict, str, str, str]:
        binding, state, preview = op.dry_run(self, params, now)
        dry = Z.sha256_json({"op": op.name, "params_sha256": Z.sha256_json(params), "binding": binding})
        return binding, state, preview, dry, Z.sha256_json(state), Z.sha256_json(params)

    # -------------------------------------------------------------------------------------------------------- routes
    def status(self, query: dict | None = None) -> dict:
        now = self._now()
        out: dict = {"configured": False, "problems": [], "operations": {n: {"description": o.description, "params": list(o.keys)} for n, o in OPS.items()}, "token_ttl_seconds": Z.DEFAULT_TTL,
                     "max_token_ttl_seconds": Z.MAX_TTL, "dry_run_max_age_seconds": Z.DRYRUN_MAX_AGE, "ml_consumption": "not implemented (no external-feature ingestion in the ML dataset builder)"}
        try:
            directory, keyring = self._setup()
            out["configured"] = True
            out["active_key_id"] = keyring.active
        except Z.AuthzError as error:
            out["problems"].append(str(error))
            return clean(out)
        cred = Z.credential()
        if cred:
            try:
                name, role = directory.authenticate(cred)
                out["operator"], out["role"] = name, role
            except Z.AuthzError:
                out["operator"] = None
                out["credential"] = "not valid"
        h = self._audit_log().head()                                                   # O(1): the chain itself is verified once at startup and on /audit, never per status request
        sv = self._startup.get(str(self.dir))
        out["audit"] = {"entries": h["entries"], "head": h["last_hash"], "startup_chain_ok": None if sv is None else sv["ok"], "full_verification": "GET /api/signalroute/audit (viewer role)",
                        "anchor": "record this head outside the server: tail truncation is detectable only against a kept head"}
        out["audit"]["refused_while_locked"] = self.source_limiter.blocked_total() + self.operator_limiter.blocked_total()
        return clean(out)

    def dryrun(self, body: dict | None = None) -> dict:
        body = body if isinstance(body, dict) else {}
        only(body, ("operation", "params"), "/api/signalroute/dryrun")
        now = self._now()
        op, params = self._op(body)
        name, role = self._authenticate("operator", now, op.name)
        try:
            binding, state, preview, dry, state_sha, params_sha = self._dry(op, params, now)
        except Z.AuthzError as error:
            self._log("dry_run_refused", now, operator=name, role=role, op=op.name, reason=f"{error.code}: {error}")
            raise
        except ApiError as error:
            self._log("dry_run_refused", now, operator=name, role=role, op=op.name, reason=str(error))
            raise
        Z.Store(self.dir).record_dry_run(dry, name, op.name, params_sha, state_sha, now.timestamp())
        self._log("dry_run", now, operator=name, role=role, op=op.name, params_sha256=params_sha, dry_run_sha256=dry, state_sha256=state_sha, resources=op.resources(params))
        return clean({"operation": op.name, "dry_run_sha256": dry, "state_sha256": state_sha, "params_sha256": params_sha, "binding": binding, "preview": preview, "resources": op.resources(params),
                      "confirmation_phrase": self._confirm_phrase(op.name, dry), "operator": name, "valid_for_seconds": Z.DRYRUN_MAX_AGE,
                      "next": "review the binding, then POST /api/signalroute/authorise with dry_run_sha256 and confirm = confirmation_phrase"})

    def authorise(self, body: dict | None = None) -> dict:
        body = body if isinstance(body, dict) else {}
        only(body, ("operation", "params", "dry_run_sha256", "confirm"), "/api/signalroute/authorise")
        now = self._now()
        op, params = self._op(body)
        name, role = self._authenticate("operator", now, op.name)
        claimed, confirm = body.get("dry_run_sha256"), body.get("confirm")
        params_sha = Z.sha256_json(params)
        res = op.resources(params)

        def refuse(reason: str, code: str, status: int = 409, **kw):
            self._log("authorise_refused", now, operator=name, role=role, op=op.name, params_sha256=params_sha, reason=reason, resources=res, **kw)
            self._operator_refusal(name, now)
            raise Z.AuthzError(reason, status, code)

        if not self._chain_ok():
            refuse("the audit log failed its integrity check when the route started: no authorisation is issued until it is investigated (GET /api/signalroute/audit)", "audit_broken", 503)

        if not isinstance(claimed, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed):
            refuse("dry_run_sha256 is required: run the dry run first", "no_dry_run")
        if not hmac.compare_digest(str(confirm or "").encode("utf-8", "replace"), self._confirm_phrase(op.name, claimed).encode()):
            refuse(f"the confirmation is missing or wrong: send confirm = '{self._confirm_phrase(op.name, claimed)}'", "no_confirmation", 403, dry_run_sha256=claimed)
        store = Z.Store(self.dir)
        if not store.has_dry_run(claimed, name, op.name, params_sha, now.timestamp()):
            refuse(f"no dry run by this operator with this hash and these parameters in the last {Z.DRYRUN_MAX_AGE} seconds: run the dry run again", "stale_dry_run", dry_run_sha256=claimed)
        try:
            _, _, _, dry, state_sha, _ = self._dry(op, params, now)                                   # re-run NOW: the state may have changed since the operator looked
        except (Z.AuthzError, ApiError) as error:
            refuse(f"the dry run no longer succeeds: {error}", "dry_run_failed", dry_run_sha256=claimed)
        if dry != claimed:
            refuse("the underlying state or the operation changed since the dry run: run it again and review the new result", "state_changed", dry_run_sha256=claimed)
        token, payload = Z.issue_token(self.keyring, operator=name, op=op.name, params_sha256=params_sha, resources=res, dry_run_sha256=dry, state_sha256=state_sha, now=now)
        store.record_token(payload, now.timestamp(), parse_time(payload["exp"], "exp").tz_localize("UTC").timestamp())
        self._log("token_issued", now, operator=name, role=role, op=op.name, params_sha256=params_sha, dry_run_sha256=dry, state_sha256=state_sha, jti=payload["jti"], resources=res)
        return {"token": token, "expires_at": payload["exp"], "operation": op.name, "operator": name, "single_use": True, "dry_run_sha256": dry,
                "note": "the token is bound to you, to these exact parameters and to the state the dry run saw; it works once"}

    def execute(self, body: dict | None = None) -> dict:
        body = body if isinstance(body, dict) else {}
        only(body, ("operation", "params", "token"), "/api/signalroute/execute")
        now = self._now()
        op, params = self._op(body)
        name, role = self._authenticate("operator", now, op.name)
        params_sha, res = Z.sha256_json(params), op.resources(params)
        token = body.get("token")
        jti = ""

        def refuse(reason: str, code: str, status: int = 403, **kw):
            self._log("execute_refused", now, operator=name, role=role, op=op.name, params_sha256=params_sha, reason=reason, resources=res, jti=jti, **kw)
            self._operator_refusal(name, now)
            raise Z.AuthzError(reason, status, code)

        if not self._chain_ok():
            refuse("the audit log failed its integrity check when the route started: nothing is executed until it is investigated (GET /api/signalroute/audit)", "audit_broken", 503)

        try:
            payload = Z.verify_token(self.keyring, token, now)
        except Z.AuthzError as error:
            refuse(str(error), error.code, error.http_status)
        jti = payload["jti"]
        if payload["operator"] != name:
            refuse("the token was issued to another operator", "other_operator")
        if payload["op"] != op.name:
            refuse("the token authorises another operation", "other_operation")
        if payload["params_sha256"] != params_sha:
            refuse("the parameters differ from the ones the token was issued for", "params_changed")
        if payload["resources"] != sorted(res):
            refuse("the affected resources differ from the ones the token was issued for", "resource_changed")
        outcome = ""
        if Z.Store(self.dir).status(jti, name) == "consumed":                                          # the precise reason for a replay; the atomic consume below stays the decision
            refuse("the token was already used", "replayed", 409)
        with Z.resource_locks(self.dir, res):
            try:
                _, _, _, dry, state_sha, _ = self._dry(op, params, now)                                # revalidation immediately before the effect, inside the lock
            except (Z.AuthzError, ApiError) as error:
                refuse(f"the operation no longer validates: {error}", "revalidation_failed", 409)
            if dry != payload["dry_run_sha256"] or state_sha != payload["state_sha256"]:
                refuse("the underlying state or the dry-run result changed after the dry run: the authorisation is void; run the dry run again", "state_changed", 409)
            try:
                got = Z.Store(self.dir).consume(jti, name, now.timestamp())
            except Exception:                                                                       # noqa: BLE001
                refuse("the token store is unavailable: refused", "store_unavailable", 503)
            if got != "consumed":
                refuse({"replayed": "the token was already used", "unknown": "the token is not known to this server or was issued to another operator", "expired": "the token expired"}[got], got, 409)
            self._log("token_consumed", now, operator=name, role=role, op=op.name, params_sha256=params_sha, dry_run_sha256=dry, state_sha256=state_sha, jti=jti, resources=res)
            try:                                                                                    # a second look AFTER the consume and immediately before the effect: a writer that does not take the lock
                _, _, _, dry2, state2, _ = self._dry(op, params, now)                              # (code in this process calling the ledger directly) and landed in between voids the execution
            except (Z.AuthzError, ApiError) as error:
                Z.Store(self.dir).set_outcome(jti, "void: revalidation failed after consumption")
                refuse(f"the operation no longer validates immediately before the effect: {error} (the token is spent)", "revalidation_failed", 409)
            if dry2 != dry or state2 != state_sha:
                Z.Store(self.dir).set_outcome(jti, "void: state changed after consumption")
                refuse("the underlying state changed between revalidation and the effect: nothing was executed and the token is spent; run the dry run again", "state_changed", 409)
            grant = Grant(_GRANT_KEY, name, op.name, jti)
            try:
                result = op.execute(self, params, name, grant, now)
            except Exception as error:                                                              # noqa: BLE001 - fail closed: the token is spent, the failure is logged and shown
                outcome = f"failed: {type(error).__name__}"
                Z.Store(self.dir).set_outcome(jti, outcome)
                self._log("execute_failed", now, operator=name, role=role, op=op.name, jti=jti, resources=res, reason=str(error)[:250], detail=type(error).__name__)
                if isinstance(error, ApiError):
                    raise
                raise ApiError(f"the operation failed after the token was consumed ({type(error).__name__}): the token cannot be reused; run the dry run again") from None
            outcome = "succeeded"
            Z.Store(self.dir).set_outcome(jti, outcome)
            self._log("execute_succeeded", now, operator=name, role=role, op=op.name, params_sha256=params_sha, dry_run_sha256=dry, state_sha256=state_sha, jti=jti, resources=res,
                      detail=json.dumps(result, sort_keys=True, default=str)[:280])
        return clean({"operation": op.name, "result": result, "operator": name, "token_id": jti, "status": "executed", "audit_head": self._audit_log().head(),
                      "audit_note": "every step is in the audit log; keep audit_head.last_hash outside this server: it is the only way to detect a truncated tail (GET /api/signalroute/audit?expected_head=...)"})

    def audit(self, query: dict | None = None) -> dict:
        now = self._now()
        name, role = self._authenticate("viewer", now)
        log = self._audit_log()
        head = (query or {}).get("expected_head")
        if head is not None and not re.fullmatch(r"[0-9a-f]{64}", str(head)):
            raise ApiError("expected_head must be a 64-digit hexadecimal hash")
        base = log.verify(self.keyring)
        self._startup[str(self.dir)] = base                                            # an explicit full verification refreshes the startup result (a bogus expected_head from a viewer must not close the route, so it is judged apart)
        v = base if head is None else log.verify(self.keyring, expected_head=head)
        return clean({"operator": name, "chain": v, "head": log.head(), "entries": log.entries(50), "note": "the chain detects edited, removed (except at the tail), reordered and unsigned-rewritten entries; a truncated tail is detected only against a head you recorded earlier (expected_head)"})


class SignalRouteApi:
    def __init__(self, app, ml=None):
        self.app = app
        self.route = SignalRoute(app)
        app.signalroute = self.route

    def get_routes(self) -> dict:
        return {"/api/signalroute/status": self.route.status, "/api/signalroute/audit": self.route.audit}

    def post_routes(self) -> dict:
        return {"/api/signalroute/dryrun": self.route.dryrun, "/api/signalroute/authorise": self.route.authorise, "/api/signalroute/execute": self.route.execute}
