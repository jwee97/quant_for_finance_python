"""Server-side enforcement of the hand-off table (MASTER_SPEC section 22: workspaces behave as one product; sections 10, 12, 13, 15, 18 cross-lab hand-offs).

The page (``workspaces.js``) checks the table in the browser for convenience; that is not a control. A receiving endpoint that is given a ``handoff`` object in its request body calls :func:`enforce`, which
decides from the REQUEST ACTUALLY POSTED, not from what the sender says about it:

* the hand-off id is in :data:`workspaces_api.HANDOFFS` and its receiver is this workspace, its target tab and analysis are the ones being asked for;
* the data source of the posted request (``source``) is a provenance the rule accepts (and equal to the provenance the sender declared): a typed table is never passed off as platform data;
* every field the sender says it carries is a field the rule allows and is present in the posted request; a carried value the receiver changed afterwards is listed, not hidden;
* an optional ``expect`` block, the sender's own contract (horizon in days, asset order, currency, model version, dataset key), is compared with what the receiver will use: a different horizon, a
  different asset order or set, or a different currency is REFUSED with the reason; a model version or dataset key the receiver cannot verify is refused, not ignored;
* the reply carries a record with the sender's fingerprint, the fingerprint of the exact posted request (SHA-256 of its canonical JSON without the ``handoff`` key) and the checks that were made.

A fingerprint identifies a request; it is an integrity label, not a signature: whoever can post to the API can compute it. The record is shaped like the research contracts of ``src/research/contracts``
(``Provenance`` with source, dataset key and content hash), so it can be stored next to a ``PortfolioDecision`` or an ``AlphaForecast``.
"""

from __future__ import annotations

import hashlib
import json
import re

from ..research import contracts as C
from .api import ApiError

RECEIVERS = {"pfengine": "Portfolio Construction Lab", "alphaexp": "Alpha Lab"}
ID_RE = re.compile(r"[a-z_]{1,40}\Z")
FP_RE = re.compile(r"[0-9a-f]{8,64}\Z")
HANDOFF_KEYS = {"id", "provenance", "sender_fingerprint", "fields", "label", "expect"}
EXPECT_KEYS = {"horizon_days", "assets", "currency", "model_version", "dataset_key"}
LONG_RE = re.compile(r"#sha256:([0-9a-f]{64}):([0-9]{1,9})\Z")
PROVENANCE = ("simulated", "platform", "user_file", "mixed")


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def request_fingerprint(posted: dict) -> str:
    """SHA-256 (first 16 hex digits) of the canonical JSON of the posted request WITHOUT its ``handoff`` key: the exact request the receiver ran."""
    body = {k: v for k, v in posted.items() if k != "handoff"}
    return hashlib.sha256(canonical(body).encode()).hexdigest()[:16]


def split(body: dict) -> tuple[dict, dict | None]:
    """``(body without the handoff key, validated handoff or None)``. The handoff object is validated strictly: known keys only, bounded text, a hex fingerprint, scalar carried fields."""
    if "handoff" not in body:
        return body, None
    h = body["handoff"]
    rest = {k: v for k, v in body.items() if k != "handoff"}
    if not isinstance(h, dict):
        raise ApiError("handoff must be an object {id, provenance, sender_fingerprint, fields, expect}")
    extra = set(h) - HANDOFF_KEYS
    if extra:
        raise ApiError(f"handoff has no key {sorted(extra)[0]!r}; it takes {sorted(HANDOFF_KEYS)}")
    if not isinstance(h.get("id"), str) or not ID_RE.match(h["id"]):
        raise ApiError("handoff.id must be a hand-off name (lower-case letters and '_')")
    if h.get("provenance") not in PROVENANCE:
        raise ApiError(f"handoff.provenance must be one of {list(PROVENANCE)}")
    fp = h.get("sender_fingerprint", "")
    if fp != "" and (not isinstance(fp, str) or not FP_RE.match(fp)):
        raise ApiError("handoff.sender_fingerprint must be a hexadecimal fingerprint")
    fields = h.get("fields", [])
    if isinstance(fields, dict):                                                           # {key: value at send time}: lets the receiver say which carried values the user changed
        if len(fields) > 30 or not all(isinstance(k, str) and len(k) <= 40 for k in fields) or not all(isinstance(v, (str, int, float, bool)) for v in fields.values()):
            raise ApiError("handoff.fields: at most 30 keys with text, number or yes/no values")
    elif not (isinstance(fields, list) and len(fields) <= 30 and all(isinstance(k, str) and len(k) <= 40 for k in fields)):
        raise ApiError("handoff.fields must be a list of field names or an object of field values")
    label = h.get("label", "")
    if not isinstance(label, str) or len(label) > 160:
        raise ApiError("handoff.label must be text of at most 160 characters")
    ex = h.get("expect", {})
    if not isinstance(ex, dict) or set(ex) - EXPECT_KEYS:
        raise ApiError(f"handoff.expect takes only {sorted(EXPECT_KEYS)}")
    if "horizon_days" in ex and (isinstance(ex["horizon_days"], bool) or not isinstance(ex["horizon_days"], (int, float)) or not 0 < ex["horizon_days"] <= 400):
        raise ApiError("handoff.expect.horizon_days must be a number of days between 0 and 400")
    if "assets" in ex and not (isinstance(ex["assets"], list) and 1 <= len(ex["assets"]) <= 200 and all(isinstance(a, str) and len(a) <= 16 for a in ex["assets"])):
        raise ApiError("handoff.expect.assets must be a list of 1 to 200 asset names")
    for k in ("currency", "model_version", "dataset_key"):
        if k in ex and (not isinstance(ex[k], str) or len(ex[k]) > 120):
            raise ApiError(f"handoff.expect.{k} must be text")
    return rest, {"id": h["id"], "provenance": h["provenance"], "sender_fingerprint": fp, "fields": fields, "label": label, "expect": ex}


def enforce(handoff: dict, lab: str, tab: str, kind: str, params: dict, posted: dict, *, assets: list | None = None, currency: str | None = None, dataset_key: str = "", content_hash: str = "",
            observed_through=None, model_version: str = "") -> dict:
    """Check ``handoff`` against the table and the request actually posted; return the contract-shaped record or raise ``ApiError`` with the reason.

    ``params`` are the validated settings of the request (defaults filled in), ``posted`` is the body as it arrived (without ``handoff``). ``assets``/``currency``/``model_version`` are what the receiver
    will use, supplied by the receiving route for the checks the sender asked for in ``expect``."""
    from .workspaces_api import HANDOFFS

    receiver = RECEIVERS.get(lab)
    if receiver is None:
        raise ApiError(f"the endpoint /api/{lab}/... is not a receiver of hand-offs")
    rule = next((r for r in HANDOFFS if r["id"] == handoff["id"]), None)
    if rule is None:
        raise ApiError(f"unknown hand-off {handoff['id']!r}")
    if rule["to"] != receiver:
        raise ApiError(f"the hand-off {rule['id']} is addressed to {rule['to']}, not to {receiver}")
    target = rule.get("target")
    if target and (target["tab"] != tab or target.get("kind", kind) != kind):
        raise ApiError(f"the hand-off {rule['id']} targets {target['tab']}/{target.get('kind', 'any analysis')}; this request is {tab}/{kind}")
    checks = [f"receiver {receiver} matches the rule {rule['id']}"]
    actual = params.get("source")
    if actual is None:
        raise ApiError(f"the request has no data source: the hand-off {rule['id']} cannot be checked against what it will run on")
    if handoff["provenance"] != actual:
        raise ApiError(f"the sender declared provenance '{handoff['provenance']}' but the request runs on '{actual}': a hand-off cannot change the data source it was made from")
    if "any" not in rule["accepts"] and (actual not in rule["accepts"] or actual in rule["refuses"]):
        why = f" ({rule['why_refused']})" if rule.get("why_refused") else ""
        raise ApiError(f"{rule['to']} does not accept {actual} data from {rule['from']}{why}")
    checks.append(f"provenance '{actual}' is accepted by the rule")
    carried = list(handoff["fields"])
    illegal = [k for k in carried if k not in rule["fields"]]
    if illegal:
        raise ApiError(f"the hand-off {rule['id']} does not carry {illegal}; it carries {rule['fields']}")
    absent = [k for k in carried if k not in posted]
    if absent:
        raise ApiError(f"the hand-off says it carries {absent} but the posted request does not set them: the receiver would not be running what was handed over")
    modified, length_only = [], []
    if isinstance(handoff["fields"], dict):
        def same(k, v):                                                                  # a long text travels as '#sha256:<hex>:<characters>' (its content hash), compared by content
            got = posted[k]
            if isinstance(v, str) and isinstance(got, str):
                m = LONG_RE.match(v)
                if m:
                    return hashlib.sha256(got.encode("utf-8")).hexdigest() == m.group(1) and len(got) == int(m.group(2))
                if v.startswith("#len:"):                                                  # legacy marker: a length proves nothing about content, so a same-length text is listed as UNVERIFIABLE, not as unmodified
                    if v != f"#len:{len(got)}":
                        return False
                    length_only.append(k)
                    return True
            return got == v
        modified = sorted(k for k, v in handoff["fields"].items() if k in posted and not same(k, v))
    checks.append(f"{len(carried)} carried field(s) are allowed by the rule and set in the request")
    ex = handoff["expect"]
    if "horizon_days" in ex:
        h = params.get("horizon")
        if h is None or float(h) != float(ex["horizon_days"]):
            raise ApiError(f"horizon mismatch: the sender's forecast is for {ex['horizon_days']:g} days, the receiving request uses {h}")
        checks.append(f"horizon {h} days equals the sender's")
    if "assets" in ex:
        if assets is None:
            raise ApiError("this receiver cannot verify the order of the assets, so a hand-off that fixes it is refused")
        if list(ex["assets"]) != list(assets):
            same_set = sorted(ex["assets"]) == sorted(assets)
            raise ApiError(("asset order mismatch: " if same_set else "asset set mismatch: ") + f"the sender's assets are {list(ex['assets'])[:10]}, the receiving book is {list(assets)[:10]}"
                           + ("; the same assets in another order would silently permute the weights" if same_set else ""))
        checks.append(f"asset order of {len(assets)} assets equals the sender's")
    if "currency" in ex:
        if currency is None:
            raise ApiError("this receiver cannot verify the currency, so a hand-off that fixes it is refused")
        if ex["currency"] != currency:
            raise ApiError(f"currency mismatch: the sender's quantities are in '{ex['currency']}', the receiving book is in '{currency or 'no currency (dimensionless returns)'}'")
        checks.append(f"currency '{currency}' equals the sender's")
    for key, have in (("model_version", model_version), ("dataset_key", dataset_key)):
        if key in ex:
            if not have:
                extra = " (no density model ran in this request: scenarios is not density_forecast)" if key == "model_version" else ""
                raise ApiError(f"the hand-off fixes {key} but this request has none to compare with{extra}")
            if ex[key] != have:
                raise ApiError(f"{key} mismatch: the sender's is '{ex[key]}', the receiver will use '{have}'")
            checks.append(f"{key} equals the sender's")
    prov = C.Provenance(source=actual, dataset_key=dataset_key, content_hash=content_hash, observed_through=observed_through, available_through=observed_through,
                        lineage=(f"hand-off {rule['id']}: {rule['from']} -> {rule['to']}",), label=handoff["label"])
    return {"id": rule["id"], "from": rule["from"], "to": rule["to"], "accepted": True, "provenance": actual, "sender_fingerprint": handoff["sender_fingerprint"] or None,
            "request_fingerprint": request_fingerprint(posted), "fields_carried": carried, "fields_modified_after_hand_off": modified, "fields_unverifiable_length_only": sorted(length_only), "checks": checks, "contract_provenance": C.to_dict(prov),
            "note": "the fingerprints label the request; they are not signatures. The receiver ran the posted request, not the sender's result."}
