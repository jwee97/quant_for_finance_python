"""The Quantitative Research Observatory's endpoints (MASTER_SPEC sections 20 and 23).

``GET  /api/observatory/catalog``                 filters and counts (facets), the 20 record fields, vocabularies and how each label is derived
``GET  /api/observatory/papers``                  search, filter and sort the per-paper registry (query: ``q``, ``reading_depth``, ``maturity``, ``publication_status``, ``replication_status``,
                                                  ``topic``, ``section``, ``has_implementation``, ``has_tests``, ``sort``, ``order``, ``limit``, ``offset``)
``POST /api/observatory/papers``                  the same search with a strictly typed JSON body (numbers must be integers, booleans must be booleans, ``null`` is refused)
``GET  /api/observatory/paper?id=RC4``            one record with every field, its source line, linked files, tests, tracker rows and documentation pointers
``GET  /api/observatory/coverage``                field coverage, the priority list and foundational authors with the registry rows that match, link integrity
``GET  /api/observatory/verification``            the verification-coverage matrices (15 test categories, 11 techniques, 11 empirical requirements) per code family
``GET  /api/observatory/verification/family?name=derivatives``   one family: counts, modules without a direct test, example tests per category, tracker status

Everything is read from the repository (``RESEARCH_REGISTRY.md``, ``tracking/requirements.csv``, ``tests/``) at request time and cached by file signature: nothing is fetched, fabricated
or invented.  A field the registry does not state is reported as ``not_recorded``.  The verification scan parses ~770 test files and takes seconds, so the first request starts it in a
background thread and answers ``state: computing``; the page polls.  Sizes are capped before any allocation (``limit`` <= 200, ``q`` <= 200 characters).
"""

from __future__ import annotations

import re
import threading
import time

from ..assets import common
from ..research import observatory as ob
from ..research import verification_coverage as vc
from .api import ApiError
from .payload import clean

SORT_ORDERS = ("asc", "desc")
_INT = re.compile(r"[0-9]{1,6}")
_ID = re.compile(r"[A-Z]{1,3}[0-9]{1,3}")
_NAME = re.compile(r"[A-Za-z_()0-9]{1,40}")
SEARCH_KEYS = {"q", "reading_depth", "maturity", "publication_status", "replication_status", "topic", "section", "has_implementation", "has_tests", "sort", "order", "limit", "offset"}


def _only(body: dict, allowed: set, path: str) -> None:
    extra = set(body) - allowed
    if extra:
        raise ApiError(f"{path} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")


def _choice(raw, allowed, label: str):
    if not isinstance(raw, str) or raw not in allowed:
        raise ApiError(f"{label} must be one of {sorted(allowed)}")
    return raw


def _int(raw, lo: int, hi: int, label: str, from_query: bool) -> int:
    """A strict integer: JSON numbers must be integers (not booleans, not 3.0, not strings); a query string must be plain digits."""
    if from_query:
        if not isinstance(raw, str) or not _INT.fullmatch(raw):
            raise ApiError(f"{label} must be a whole number between {lo} and {hi}")
        v = int(raw)
    else:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ApiError(f"{label} must be a whole number between {lo} and {hi}")
        v = raw
    if not lo <= v <= hi:
        raise ApiError(f"{label} must be between {lo} and {hi}")
    return v


def _bool(raw, label: str, from_query: bool) -> bool:
    if isinstance(raw, bool) and not from_query:
        return raw
    if from_query and raw in ("true", "false"):
        return raw == "true"
    raise ApiError(f"{label} must be true or false")


def parse_search(body: dict, from_query: bool, path: str) -> dict:
    """Validated arguments of ``observatory.search`` from a query string or a JSON body.  Unknown settings, wrong types, ``null`` and out-of-range values are refused with the reason."""
    _only(body, SEARCH_KEYS, path)
    facets = ob.facets()
    out: dict = {}
    if "q" in body:
        q = body["q"]
        if not isinstance(q, str):
            raise ApiError("q must be text")
        if len(q) > ob.MAX_QUERY:
            raise ApiError(f"q is at most {ob.MAX_QUERY} characters")
        if any(ord(c) < 32 for c in q):
            raise ApiError("q must not contain control characters")
        out["q"] = q
    for key, vocab in (("reading_depth", ob.READING), ("maturity", ob.MATURITY), ("publication_status", ob.PUBLICATION), ("replication_status", ob.REPLICATION)):
        if key in body:
            out[key] = _choice(body[key], set(vocab), key)
    if "topic" in body:
        out["topic"] = _choice(body["topic"], set(ob.TOPICS), "topic")
    if "section" in body:
        out["section"] = _int(body["section"], 1, 40, "section", from_query)
    for key in ("has_implementation", "has_tests"):
        if key in body:
            out[key] = _bool(body[key], key, from_query)
    if "sort" in body:
        out["sort"] = _choice(body["sort"], set(ob.SORTS), "sort")
    if "order" in body:
        out["descending"] = _choice(body["order"], set(SORT_ORDERS), "order") == "desc"
    out["limit"] = _int(body["limit"], 1, ob.MAX_LIMIT, "limit", from_query) if "limit" in body else 50
    if "offset" in body:
        out["offset"] = _int(body["offset"], 0, 100000, "offset", from_query)
    del facets
    return out


class ObservatoryApi:
    def __init__(self, app, ml):
        self.app, self.ml = app, ml
        self._lock = threading.Lock()
        self._job: dict = {"state": "idle", "signature": None, "started": None, "seconds": None, "error": None, "attempts": 0, "retry_at": 0.0}

    def get_routes(self) -> dict:
        p = "/api/observatory/"
        return {p + "catalog": self.catalog, p + "papers": self.papers, p + "paper": self.paper, p + "coverage": self.coverage, p + "verification": self.verification,
                p + "verification/family": self.verification_family}

    def post_routes(self) -> dict:
        return {"/api/observatory/papers": self.papers_post}

    # ----------------------------------------------------------------------------------------------------------------------------------- helpers
    @staticmethod
    def _envelope(kind: str, data: dict, notes: list[str] | None = None) -> dict:
        return clean(common.envelope(kind, data, {"observatory": "platform"}, [], None, notes or []))

    def _ready(self, block: bool = False) -> bool:
        """True when the verification scan for the current files is cached; otherwise start it (once) in a background thread.  ``block`` runs it in the caller (tests)."""
        sig = vc._signature()
        if vc.is_cached():
            with self._lock:
                self._job = {"state": "ready", "signature": sig, "started": None, "seconds": 0.0, "error": None}
            return True
        with self._lock:
            if self._job["state"] == "ready" and self._job["signature"] == sig:
                return True
            computing = self._job["state"] == "computing"
        if computing and block:
            deadline = time.time() + 600
            while self._job["state"] == "computing" and time.time() < deadline:
                time.sleep(0.2)
            return self._job["state"] == "ready"
        with self._lock:
            if self._job["state"] == "computing":
                return False
            attempts = self._job.get("attempts", 0) if self._job["state"] == "error" and self._job["signature"] == sig else 0
            if self._job["state"] == "error" and self._job["signature"] == sig and time.time() < self._job.get("retry_at", 0.0):         # a failed scan is retried after a growing pause (2, 4, ... 60 s), not on every poll
                return False
            self._job = {"state": "computing", "signature": sig, "started": time.time(), "seconds": None, "error": None, "attempts": attempts, "retry_at": 0.0}
            vc.PROGRESS.update({"state": "starting", "files_done": 0, "tests_found": 0})

        def work() -> None:
            t0 = time.time()
            try:
                vc.scan()
                state, err = "ready", None
            except Exception as error:                                                       # reported to the page, never swallowed silently
                state, err = "error", f"{type(error).__name__}: {error}"
            with self._lock:
                self._job.update({"state": state, "seconds": round(time.time() - t0, 2), "error": err})
                if state == "error":
                    self._job["attempts"] += 1
                    self._job["retry_at"] = time.time() + min(60.0, 2.0 ** self._job["attempts"])

        if block:
            work()
            return self._job["state"] == "ready"
        threading.Thread(target=work, daemon=True, name="observatory-scan").start()
        return False

    @staticmethod
    def _progress() -> dict:
        p = dict(vc.PROGRESS)
        p["share"] = round(p["files_done"] / p["files_total"], 3) if p["files_total"] else None
        p.pop("started", None)
        return p

    # ----------------------------------------------------------------------------------------------------------------------------------- routes
    def catalog(self, q: dict) -> dict:
        _only(q, set(), "/api/observatory/catalog")
        return self._envelope("observatory_catalog", {
            "facets": ob.facets(), "fields": [{"key": k, "label": lab} for k, lab in ob.FIELDS], "not_recorded_text": ob.NOT_RECORDED,
            "vocabularies": {"reading_depth": list(ob.READING), "maturity": list(ob.MATURITY), "publication_status": list(ob.PUBLICATION), "replication_status": list(ob.REPLICATION)},
            "definitions": {
                "reading_depth": "The deepest reading the registry row itself claims: read_in_full / read_in_part / abstract_only / bibliographic_only (record verified, nothing of the text read) / not_read (named from memory or not verified) / mixed (a bundled row with both) / not_recorded.",
                "maturity": "established = a peer-reviewed venue or a classical book whose record was verified; preliminary = preprint, working paper, unknown venue or a record not verified. A statement about the record, not about whether the result is true.",
                "replication_status": "replicated = published numbers reproduced; not_replicated = implemented or derived without that claim (the registry's default, and nothing is currently replicated); not_implemented; not_recorded.",
                "labelled_by": "rule-based; precision measured on hand-labelled samples (docs/research_observatory.md)"},
            "sorts": list(ob.SORTS), "max_limit": ob.MAX_LIMIT})

    def _search(self, args: dict) -> dict:
        res = ob.search(**args)
        return self._envelope("observatory_papers", res, ["Labels are derived from the registry text by rules; see the catalogue for their definitions and docs/research_observatory.md for their measured precision."])

    def papers(self, q: dict) -> dict:
        return self._search(parse_search(q, True, "/api/observatory/papers"))

    def papers_post(self, body: dict) -> dict:
        return self._search(parse_search(body, False, "/api/observatory/papers"))

    def paper(self, q: dict) -> dict:
        _only(q, {"id"}, "/api/observatory/paper")
        rid = q.get("id")
        if not isinstance(rid, str) or not _ID.fullmatch(rid):
            raise ApiError("id must be a registry id such as R9 or RC4")
        rec = ob.get(rid)
        if rec is None:
            raise ApiError(f"no registry row {rid}")
        return self._envelope("observatory_paper", {"record": rec, "fields_in_order": [{"key": k, "label": lab} for k, lab in ob.FIELDS]})

    def coverage(self, q: dict) -> dict:
        _only(q, set(), "/api/observatory/coverage")
        return self._envelope("observatory_coverage", ob.coverage(), ["Matches are keyword matches in registry rows; they say a row mentions a topic, not that it is the paper the specification has in mind."])

    def verification(self, q: dict) -> dict:
        _only(q, set(), "/api/observatory/verification")
        if not self._ready():
            return self._envelope("observatory_verification", {"state": self._job["state"], "error": self._job["error"], "retry_after_seconds": 2, "progress": self._progress()})
        mx = vc.matrix()
        slim = []
        for r in mx["families"]:
            r = {k: v for k, v in r.items() if k != "module_tests"}
            r["modules_without_direct_test"] = r["modules_without_direct_test"][:30]
            slim.append(r)
        base = vc.load_baseline()
        return self._envelope("observatory_verification", {**mx, "families": slim, "state": "ready", "scan_seconds": self._job["seconds"], "baseline": None if base is None else {"classifier_version": base.get("classifier_version"), "totals": base.get("totals")},
                                                            "measured_precision": measured_precision()},
                              ["The matrix counts tests whose names or docstrings say they check something; it is not a verdict on any family. Only the tracker's independently verified rows say a family is verified."])

    def verification_family(self, q: dict) -> dict:
        _only(q, {"name"}, "/api/observatory/verification/family")
        name = q.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ApiError("name must be a family name such as derivatives")
        if name not in vc.families():
            raise ApiError(f"no code family {name!r}")
        if not self._ready():
            return self._envelope("observatory_verification_family", {"state": self._job["state"], "error": self._job["error"], "retry_after_seconds": 2, "progress": self._progress()})
        d = vc.family_detail(name)
        d["modules_without_direct_test"] = d["modules_without_direct_test"][:200]
        return self._envelope("observatory_verification_family", {"state": "ready", "family_detail": d})


@__import__("functools").lru_cache(maxsize=1)
def _labels_cached() -> dict:
    import json

    path = vc.ROOT / "tests" / "fixtures" / "verification_labels.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def measured_precision() -> dict | None:
    """The classifier's precision and recall on the hand-labelled samples shipped in ``tests/fixtures`` (``None`` when the fixture is absent: then nothing is claimed)."""
    d = _labels_cached()
    if not d.get("labels"):
        return None
    ev = vc.evaluate(d["labels"])
    out = {g: {"judged": ev[g]["judged"], "correct": ev[g]["correct"], "precision": ev[g]["precision"], "per_tag": {k: [v["correct"], v["judged"]] for k, v in ev[g]["per_tag"].items()}} for g in ("categories", "techniques", "empirical")}
    if d.get("recall_sample", {}).get("truth"):
        out["category_recall"] = vc.evaluate_recall(d["recall_sample"]["truth"])
    out["note"] = "one judge, small samples; see docs/research_observatory.md"
    return out
