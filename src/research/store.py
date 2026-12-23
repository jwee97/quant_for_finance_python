"""Sessions and saved results of the research workspace, as small versioned JSON files.

``<root>/sessions/<id>.json``    one session: its name, its context (see :mod:`context`), its notes and its comparison groups
``<root>/artifacts/<id>.json``   one saved result: what produced it, the context it was made under, its metrics and, for a return stream, the dates and the equity curve

Why files and not a database: the application already keeps its other research records this way (``data/user/signals``, ``data/user/jobs``), a session is a few kilobytes, and a person can read, copy
or delete one by hand. The browser keeps nothing but the id of the session that is open: a result may hold thousands of points and must not sit in ``localStorage``.

Every record carries ``schema``. A record from an older version is migrated when it is read (the old file is kept next to it as ``.v<n>.bak``); a record written by a *newer* version is never
rewritten, and reading it says so. Writes are atomic (a temporary file, then a rename), so a crash leaves the old record or the new one, never half of one.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
from pathlib import Path

from .context import ContextError, validate_context

SCHEMA = 2                                                       # 2 added saved configurations to a session
ARTIFACT_SCHEMA = 2                                              # a saved result's own version: 2 added hypothesis, benchmark, costs, validation, attribution, source, lineage (version, parent) and a place for unknown fields
ID = re.compile(r"^[0-9a-f]{12}\Z")
KINDS = ("backtest", "ml_experiment", "regime", "options", "futures", "crypto", "forecast", "tune", "portfolio_lab", "factor_study", "trading_study")
EVIDENCE = ("in_sample", "out_of_sample", "walk_forward", "historical_simulation", "simulated", "retrospective", "paper", "live")
DATA_KINDS = ("platform", "user_file", "downloaded", "simulated", "mixed", "unavailable")          # the vocabulary of the provenance badges the tabs already show
MAX_SESSIONS, MAX_ARTIFACTS, MAX_NOTES, MAX_GROUPS, MAX_CONFIGS = 200, 200, 200, 20, 50
CONFIG_KEYS = ("tickers", "classes", "start", "source", "models", "combination", "allocator", "allocator_params", "regime", "regime_risk", "aum", "capital", "account", "validate", "label")
MAX_POINTS, MAX_ARTIFACT_CHARS, MAX_SESSION_CHARS = 20_000, 8_000_000, 1_000_000


class StoreError(ValueError):
    """A request the store cannot honour (unknown id, a limit, a record from a newer version); the message is meant for the person."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return secrets.token_hex(6)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _finite(x):
    """A JSON-safe number: ``None`` for NaN and infinity (a missing value must not become the text ``NaN``)."""
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    return x


# ------------------------------------------------------------------------------------------------------ migration of older records
def _session_from_v0(rec: dict) -> dict:
    """Version 0 was the first shape a session was kept in: the tickers, the first date and the data source at the top level, no context object and no groups."""
    ctx = {k: v for k, v in {"assets": rec.get("tickers") or [], "start": rec.get("start") or "", "data_source": rec.get("source") or ""}.items() if v}
    try:
        ctx = validate_context(ctx)
    except ContextError:
        ctx = {}
    return {"schema": 1, "id": rec["id"], "name": rec.get("name") or "Imported session", "created": rec.get("created") or _now(), "updated": _now(), "context": ctx,
            "notes": [{"id": _new_id(), "ts": _now(), "text": str(n)[:4000]} for n in rec.get("notes", []) if isinstance(n, str)], "groups": [], "artifacts": list(rec.get("runs") or [])}


def _session_from_v1(rec: dict) -> dict:
    """Version 1 had no saved configurations: a session gets an empty list."""
    return {**rec, "schema": 2, "configs": list(rec.get("configs") or [])}


SESSION_MIGRATIONS = {0: _session_from_v0, 1: _session_from_v1}                       # version -> function that returns the record as the next version


def migrate_session(rec: dict) -> tuple[dict, bool]:
    """``(record at the current version, whether it had to change)``. A record from a newer version raises :class:`StoreError`."""
    version = int(rec.get("schema", 0))
    if version > SCHEMA:
        raise StoreError(f"this session was written by a newer version of the app (schema {version}; this one reads up to {SCHEMA}); update the app to open it")
    changed = False
    while version < SCHEMA:
        step = SESSION_MIGRATIONS.get(version)
        if step is None:
            raise StoreError(f"no way to read a session of schema {version}")
        rec, version, changed = step(rec), version + 1, True
    return rec, changed


# ------------------------------------------------------------------------------------------------------ the store
ARTIFACT_KNOWN = {"schema", "id", "session_id", "created", "kind", "title", "evidence", "data_kind", "context", "config", "metrics", "refs", "notes", "series", "hypothesis", "benchmark", "costs", "validation",
                  "attribution", "source", "version", "parent", "extra", "migrated_from"}
V2_DEFAULTS = {"hypothesis": "", "benchmark": "", "costs": {}, "validation": {}, "attribution": None, "source": {}, "version": 1, "parent": "", "extra": {}}


def migrate_artifact(rec: dict) -> dict:
    """An artifact of an older schema read as the current one. The file is not touched: the older record stays as it was written, and ``migrated_from`` says what it was. A field this version does not know is
    kept (under ``extra``), never dropped."""
    schema = int(rec.get("schema", 0))
    if schema >= ARTIFACT_SCHEMA:
        return rec
    out = dict(rec)
    for k, v in V2_DEFAULTS.items():
        out.setdefault(k, json.loads(json.dumps(v)))
    ctx = out.get("context") or {}
    if not out["costs"] and ctx.get("costs"):
        out["costs"] = dict(ctx["costs"]) if isinstance(ctx["costs"], dict) else {"assumption": ctx["costs"]}
    if not out["benchmark"] and (out.get("series") or {}).get("benchmarks"):
        out["benchmark"] = next(iter(out["series"]["benchmarks"]))
    stray = {k: v for k, v in rec.items() if k not in ARTIFACT_KNOWN}
    if stray:
        out["extra"] = {**stray, **out["extra"]}
        for k in stray:
            out.pop(k, None)
    out["schema"], out["migrated_from"] = ARTIFACT_SCHEMA, schema
    return out


class ResearchStore:
    def __init__(self, root):
        self.root = Path(root)
        self._lock = threading.RLock()

    # ---------------------------------------------------------------------------------------------- paths and reading
    def _path(self, kind: str, rec_id: str) -> Path:
        if not ID.match(str(rec_id)):
            raise StoreError("unknown id")
        return self.root / kind / f"{rec_id}.json"

    def _read(self, path: Path) -> dict | None:
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return rec if isinstance(rec, dict) and ID.match(str(rec.get("id", ""))) else None

    def _session(self, session_id: str) -> dict:
        path = self._path("sessions", session_id)
        rec = self._read(path)
        if rec is None:
            raise StoreError("unknown session")
        rec, changed = migrate_session(rec)
        if changed:
            old = int(json.loads(path.read_text(encoding="utf-8")).get("schema", 0))
            shutil.copy2(path, path.with_suffix(f".v{old}.bak"))
            self._save_session(rec)
        return rec

    def _save_session(self, rec: dict) -> None:
        rec["updated"] = _now()
        text = json.dumps(rec, allow_nan=False, indent=1)
        if len(text) > MAX_SESSION_CHARS:
            raise StoreError("this session has grown too large to keep: remove notes or groups")
        _write(self._path("sessions", rec["id"]), text)

    # ---------------------------------------------------------------------------------------------- sessions
    def create_session(self, name: str = "", context: dict | None = None) -> dict:
        with self._lock:
            if len(self.list_sessions()) >= MAX_SESSIONS:
                raise StoreError(f"at most {MAX_SESSIONS} sessions are kept; delete one first")
            ctx = validate_context(context or {})
            rec = {"schema": SCHEMA, "id": _new_id(), "name": (name or ctx.get("name") or "Untitled session").strip()[:80], "created": _now(), "updated": _now(), "context": ctx, "notes": [], "groups": [], "configs": [], "artifacts": []}
            self._save_session(rec)
            return rec

    def get_session(self, session_id: str) -> dict:
        with self._lock:
            return self._session(session_id)

    def list_sessions(self) -> list[dict]:
        """A short summary of every session, most recently changed first. A session this version cannot read is listed with ``readable: false`` and the reason."""
        out = []
        folder = self.root / "sessions"
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            raw = self._read(path)
            if raw is None:
                continue
            try:
                rec, _ = migrate_session(dict(raw))
            except StoreError as error:
                out.append({"id": raw["id"], "name": raw.get("name", "?"), "updated": raw.get("updated", ""), "readable": False, "reason": str(error)})
                continue
            ctx = rec.get("context", {})
            out.append({"id": rec["id"], "name": rec["name"], "updated": rec.get("updated", ""), "created": rec.get("created", ""), "readable": True, "assets": ctx.get("assets", []), "start": ctx.get("start", ""),
                        "end": ctx.get("end", ""), "n_artifacts": len(rec.get("artifacts", [])), "n_notes": len(rec.get("notes", [])), "n_groups": len(rec.get("groups", [])), "n_configs": len(rec.get("configs", []))})
        return sorted(out, key=lambda r: r["updated"], reverse=True)

    def update_session(self, session_id: str, *, name: str | None = None, context: dict | None = None, replace_context: bool = False) -> dict:
        """Change the name and/or the context. ``context`` is merged over the old one (a field set to ``None`` is removed) unless ``replace_context``."""
        with self._lock:
            rec = self._session(session_id)
            if name is not None:
                rec["name"] = str(name).strip()[:80] or rec["name"]
            if context is not None:
                new = validate_context(context)
                new.update({k: None for k, v in context.items() if v is None})                            # a field given as null is taken out of the context
                merged = new if replace_context else {**rec["context"], **new}
                rec["context"] = {k: v for k, v in merged.items() if v is not None}               # a field given as null is taken out of the context
            self._save_session(rec)
            return rec

    def delete_session(self, session_id: str, *, keep_artifacts: bool = False) -> None:
        with self._lock:
            rec = self._session(session_id)
            if not keep_artifacts:
                for art in rec.get("artifacts", []):
                    try:
                        self._path("artifacts", art).unlink()
                    except (OSError, StoreError):
                        pass
            self._path("sessions", session_id).unlink()

    def duplicate_session(self, session_id: str) -> dict:
        """A new session with the same context, notes and groups and *no* artifacts: a result belongs to the session that made it."""
        with self._lock:
            old = self._session(session_id)
            new = self.create_session(f"{old['name']} (copy)", old["context"])
            new["notes"] = [dict(n, id=_new_id()) for n in old.get("notes", [])]
            new["configs"] = [dict(c, id=_new_id()) for c in old.get("configs", [])]
            self._save_session(new)
            return new

    # ---------------------------------------------------------------------------------------------- notes
    def add_note(self, session_id: str, text: str) -> dict:
        text = str(text or "").strip()
        if not text:
            raise StoreError("a note needs some text")
        with self._lock:
            rec = self._session(session_id)
            if len(rec["notes"]) >= MAX_NOTES:
                raise StoreError(f"at most {MAX_NOTES} notes in a session")
            note = {"id": _new_id(), "ts": _now(), "text": text[:4000]}
            rec["notes"].append(note)
            self._save_session(rec)
            return note

    def delete_note(self, session_id: str, note_id: str) -> None:
        with self._lock:
            rec = self._session(session_id)
            rec["notes"] = [n for n in rec["notes"] if n.get("id") != note_id]
            self._save_session(rec)

    # ---------------------------------------------------------------------------------------------- saved configurations
    def add_config(self, session_id: str, name: str, body: dict, *, kind: str = "backtest") -> dict:
        """Keep the setup of a lab (for the Strategy Lab: the request body that starts a backtest) under a name. Only the keys a setup is made of are kept; the open session and one-off flags are not."""
        if kind != "backtest":
            raise StoreError("only a Strategy Lab setup can be saved as a configuration")
        if not isinstance(body, dict):
            raise StoreError("a configuration must be an object")
        clean = {k: body[k] for k in CONFIG_KEYS if k in body and body[k] is not None}
        if not clean.get("models"):
            raise StoreError("a configuration needs at least one strategy")
        try:
            text = json.dumps(clean, allow_nan=False)
        except (TypeError, ValueError):
            raise StoreError("the configuration holds a value that cannot be saved") from None
        if len(text) > 50_000:
            raise StoreError("the configuration is too large to keep")
        with self._lock:
            rec = self._session(session_id)
            if len(rec["configs"]) >= MAX_CONFIGS:
                raise StoreError(f"at most {MAX_CONFIGS} configurations in a session")
            cfg = {"id": _new_id(), "name": (name or "Configuration").strip()[:80], "kind": kind, "created": _now(), "body": json.loads(text)}
            rec["configs"].append(cfg)
            self._save_session(rec)
            return cfg

    def delete_config(self, session_id: str, config_id: str) -> None:
        with self._lock:
            rec = self._session(session_id)
            rec["configs"] = [c for c in rec["configs"] if c.get("id") != config_id]
            self._save_session(rec)

    # ---------------------------------------------------------------------------------------------- artifacts
    def add_artifact(self, session_id: str, artifact: dict) -> dict:
        """Keep a result in a session. ``artifact`` is checked (see :func:`check_artifact`); it gets an id and the session id."""
        with self._lock:
            rec = self._session(session_id)
            if len(rec["artifacts"]) >= MAX_ARTIFACTS:
                raise StoreError(f"at most {MAX_ARTIFACTS} results in a session; delete one first")
            parent = str(artifact.get("parent") or "")
            version = 1
            if parent:
                try:
                    prev = self.get_artifact(parent, series=False)
                except StoreError:
                    raise StoreError("the study this is a new version of no longer exists") from None
                if prev["session_id"] != session_id:
                    raise StoreError("a new version is kept in the same session as the study it replaces")
                version = int(prev.get("version", 1)) + 1                                  # the earlier study is left exactly as it was
            key = (artifact.get("refs") or {}).get("save_key")
            if key:                                                                         # saving the same finished run twice keeps one study
                for art_id in rec["artifacts"]:
                    try:
                        old = self.get_artifact(art_id, series=False)
                    except StoreError:
                        continue
                    same_data = (old.get("context") or {}).get("dataset_version") == (artifact.get("context") or {}).get("dataset_version")
                    if old.get("refs", {}).get("save_key") == key and str(old.get("parent") or "") == parent and same_data:
                        return {**old, "duplicate": True}
            art = check_artifact({**artifact, "id": _new_id(), "session_id": session_id, "created": _now(), "schema": ARTIFACT_SCHEMA, "version": version, "parent": parent})
            text = json.dumps(art, allow_nan=False, separators=(",", ":"))
            if len(text) > MAX_ARTIFACT_CHARS:
                raise StoreError("this result is too large to keep")
            _write(self._path("artifacts", art["id"]), text)
            rec["artifacts"].append(art["id"])
            self._save_session(rec)
            return art

    def get_artifact(self, artifact_id: str, *, series: bool = True) -> dict:
        rec = self._read(self._path("artifacts", artifact_id))
        if rec is None:
            raise StoreError("unknown result")
        if int(rec.get("schema", 0)) > ARTIFACT_SCHEMA:
            raise StoreError("this result was written by a newer version of the app")
        rec = migrate_artifact(rec)
        if not series:
            rec = {k: v for k, v in rec.items() if k != "series"}
        return rec

    def versions(self, artifact_id: str) -> list[dict]:
        """The chain of versions of a study, oldest first: each one is a separate, unchanged artifact whose ``parent`` is the one before."""
        cur = self.get_artifact(artifact_id, series=False)
        chain = [cur]
        seen = {cur["id"]}
        while cur.get("parent") and cur["parent"] not in seen:
            try:
                cur = self.get_artifact(cur["parent"], series=False)
            except StoreError:
                break
            seen.add(cur["id"])
            chain.append(cur)
        root = chain[-1]["id"]
        later = [a for a in self.list_artifacts(chain[0]["session_id"]) if a.get("parent") and a["id"] not in seen]
        children = {a["parent"]: a["id"] for a in later}
        head = chain[0]["id"]
        forward = []
        while head in children:
            nxt = self.get_artifact(children[head], series=False)
            forward.append(nxt)
            head = nxt["id"]
        return [{k: a.get(k) for k in ("id", "title", "created", "version", "parent")} for a in list(reversed(chain)) + forward]

    def list_artifacts(self, session_id: str | None = None) -> list[dict]:
        """Short summaries (no series), newest first, of one session's results or of all of them."""
        with self._lock:
            ids = self._session(session_id)["artifacts"] if session_id else [p.stem for p in (self.root / "artifacts").glob("*.json")] if (self.root / "artifacts").is_dir() else []
            out = []
            for art_id in ids:
                try:
                    a = self.get_artifact(art_id, series=False)
                except StoreError:
                    continue
                out.append({k: a.get(k) for k in ("id", "session_id", "kind", "title", "created", "evidence", "data_kind", "metrics", "context", "refs", "version", "parent", "hypothesis", "benchmark")})
            return sorted(out, key=lambda r: r["created"] or "", reverse=True)

    def delete_artifact(self, artifact_id: str) -> None:
        with self._lock:
            art = self.get_artifact(artifact_id, series=False)
            try:
                rec = self._session(art["session_id"])
            except StoreError:
                rec = None
            if rec is not None:
                rec["artifacts"] = [a for a in rec["artifacts"] if a != artifact_id]
                for g in rec["groups"]:
                    g["artifacts"] = [a for a in g["artifacts"] if a != artifact_id]
                if rec["context"].get("selected_run") == artifact_id:
                    rec["context"]["selected_run"] = ""
                self._save_session(rec)
            self._path("artifacts", artifact_id).unlink()

    # ---------------------------------------------------------------------------------------------- comparison groups
    def save_group(self, session_id: str, name: str, artifact_ids: list[str], *, group_id: str | None = None, benchmark: str = "", start: str = "", end: str = "") -> dict:
        with self._lock:
            rec = self._session(session_id)
            ids = [a for a in dict.fromkeys(artifact_ids) if a in rec["artifacts"]]
            if len(ids) != len(list(dict.fromkeys(artifact_ids))):
                raise StoreError("a result in the group is not in this session")
            ctx = validate_context({"start": start, "end": end, "benchmark": benchmark})
            group = {"id": group_id or _new_id(), "name": (name or "Comparison").strip()[:80], "artifacts": ids, "benchmark": ctx.get("benchmark", ""), "start": ctx.get("start", ""), "end": ctx.get("end", "")}
            rest = [g for g in rec["groups"] if g["id"] != group["id"]]
            if len(rest) >= MAX_GROUPS:
                raise StoreError(f"at most {MAX_GROUPS} comparison groups in a session")
            rec["groups"] = rest + [group]
            self._save_session(rec)
            return group

    def delete_group(self, session_id: str, group_id: str) -> None:
        with self._lock:
            rec = self._session(session_id)
            rec["groups"] = [g for g in rec["groups"] if g["id"] != group_id]
            self._save_session(rec)


# ------------------------------------------------------------------------------------------------------ artifact validation
def check_artifact(raw: dict) -> dict:
    """An artifact as it is kept. Raises :class:`StoreError` for anything that would make a comparison later misleading: an unknown kind, evidence or data kind, a series whose parts have different lengths."""
    kind, evidence, data_kind = raw.get("kind"), raw.get("evidence"), raw.get("data_kind")
    if kind not in KINDS:
        raise StoreError(f"unknown kind of result {kind!r}; the kinds are {', '.join(KINDS)}")
    if evidence not in EVIDENCE:
        raise StoreError(f"every saved result says what kind of evidence it is: one of {', '.join(EVIDENCE)}")
    if data_kind not in DATA_KINDS:
        raise StoreError(f"every saved result says what kind of data it rests on: one of {', '.join(DATA_KINDS)}")
    out = {"schema": raw.get("schema", ARTIFACT_SCHEMA), "id": raw["id"], "session_id": raw["session_id"], "created": raw.get("created") or _now(), "kind": kind, "title": str(raw.get("title") or kind)[:120],
           "evidence": evidence, "data_kind": data_kind}
    ctx = validate_context(raw.get("context") or {}, classes=("equity", "rates", "fixed_income", "credit", "commodity", "real_estate", "crypto", "futures", "options", "mixed", "unknown"))
    out["context"] = ctx
    config = raw.get("config") or {}
    if len(json.dumps(config, default=str)) > 200_000:
        raise StoreError("the configuration is too large to keep")
    out["config"] = json.loads(json.dumps(config, default=str, allow_nan=False)) if config else {}
    out["metrics"] = {str(k)[:60]: _finite(v) for k, v in (raw.get("metrics") or {}).items() if isinstance(v, (int, float, str, type(None))) and not isinstance(v, bool)}
    refs = raw.get("refs") or {}
    out["refs"] = {str(k)[:40]: str(v)[:200] for k, v in refs.items() if v not in (None, "")}
    out["notes"] = [str(n)[:500] for n in (raw.get("notes") or [])][:20]
    out["hypothesis"] = str(raw.get("hypothesis") or "")[:1000]
    out["benchmark"] = str(raw.get("benchmark") or "")[:120]
    for name in ("costs", "validation", "source"):
        value = raw.get(name) or {}
        if not isinstance(value, dict):
            raise StoreError(f"{name} must be an object")
        if len(json.dumps(value, default=str)) > 200_000:
            raise StoreError(f"{name} is too large to keep")
        out[name] = json.loads(json.dumps(value, default=str, allow_nan=False)) if value else {}
    attribution = raw.get("attribution")
    if attribution:
        if len(json.dumps(attribution, default=str)) > 2_000_000:
            raise StoreError("the attribution is too large to keep")
        out["attribution"] = json.loads(json.dumps(attribution, default=str, allow_nan=False))
    else:
        out["attribution"] = None
    out["version"] = max(int(raw.get("version") or 1), 1)
    out["parent"] = str(raw.get("parent") or "")
    extra = dict(raw.get("extra") or {})
    extra.update({k: v for k, v in raw.items() if k not in ARTIFACT_KNOWN and k != "duplicate"})                  # a field this version does not know is kept, not dropped
    if len(json.dumps(extra, default=str)) > 200_000:
        raise StoreError("the extra fields are too large to keep")
    out["extra"] = json.loads(json.dumps(extra, default=str, allow_nan=False)) if extra else {}
    if raw.get("migrated_from") is not None:
        out["migrated_from"] = raw["migrated_from"]
    series = raw.get("series")
    if series:
        dates = [str(d)[:10] for d in series.get("dates", [])]
        if len(dates) > MAX_POINTS:
            raise StoreError(f"a series of {len(dates)} points is too long to keep (the limit is {MAX_POINTS})")
        if any(b <= a for a, b in zip(dates, dates[1:])):
            raise StoreError("the dates of a series must be strictly increasing")
        keep = {"dates": dates}
        for key in ("equity",):
            if key in series:
                values = [_finite(v) for v in series[key]]
                if len(values) != len(dates):
                    raise StoreError(f"the series {key!r} has {len(values)} values for {len(dates)} dates")
                keep[key] = values
        for group in ("benchmarks", "extra"):
            for name, values in (series.get(group) or {}).items():
                values = [_finite(v) for v in values]
                if len(values) != len(dates):
                    raise StoreError(f"the series {name!r} has {len(values)} values for {len(dates)} dates")
                keep.setdefault(group, {})[str(name)[:60]] = values
        meta = series.get("meta")
        if isinstance(meta, dict):                                                                          # the declared convention of the series (frequency, calendar, periods per year, ...)
            keep["meta"] = {str(k)[:40]: (v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else str(v)[:120]) for k, v in meta.items() if v is not None}
        out["series"] = keep
    return out
