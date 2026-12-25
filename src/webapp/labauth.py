"""Operator authentication for privileged Alpha Lab / ML Lab actions (owner directive, Dec 23, item 15; S15.2.28 machinery).

Five kinds of action, kept apart:

* ``local_draft``       a calculation on the page, nothing stored: OPEN (no credential).
* ``exploratory_run``   a model or study run that is labelled exploratory/unvalidated and writes only run records: OPEN (the benchmark gate and the exploratory labels govern what it may be called).
* ``formal_experiment`` a formal committed experiment record: written by the run itself; deleting one is PRIVILEGED (``ml.delete``).
* ``ledger_mutation``   a commitment or a settlement written to the prospective ledger, which is the platform's authoritative out-of-sample evidence: PRIVILEGED (``alpha.prospective.commit``, ``alpha.prospective.settle``,
  ``ml.prospective.commit``, ``ml.prospective.settle``). A reset of the recorded trial counts, which feed the multiple-testing correction, is PRIVILEGED too (``trials.reset``).
* ``promotion``         moving a model to ``staging`` or ``production``: PRIVILEGED (``ml.promote``); taking a model out of use needs nothing.

A privileged action needs an authenticated OPERATOR (``Authorization: Bearer <key>``; the directory is the owner-only file named by ``QUANT_OPERATORS_FILE``; see :mod:`.authz`). The page token (``X-Token``) is NOT an
operator credential. The audit entry names the operator, never the key, and the record the action writes carries ``actor = operator:<name>``: under the ``operator`` policy a client-typed ``actor`` or ``approval.actor``
in the request body is IGNORED (a person cannot be named by the client); under ``local_dev`` the legacy client-typed value is kept.

Policy (``QUANT_LAB_LEDGER_POLICY``): ``operator`` (the default; fail closed) or ``local_dev``. Under ``local_dev`` a privileged action is allowed on the page token alone, runs under the OLD lock and audit entry
(``lab_ledger_write``, role ``page_token``), is labelled ``authority: local_dev_unauthenticated`` and writes the legacy actor (``alpha_lab_ui`` / ``ml_lab_ui``): a developer's machine, never a shared deployment. Any other
value is an error that refuses the action (a typo cannot open it). The suite sets ``local_dev`` in ``tests/conftest.py`` so the older tests keep exercising the mechanics; tests of this module set the policy themselves.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

from .authz import AuthzError

POLICY_ENV = "QUANT_LAB_LEDGER_POLICY"
POLICIES = ("operator", "local_dev")
CLASSES = ("local_draft", "exploratory_run", "formal_experiment", "ledger_mutation", "promotion")
PRIVILEGED = {
    "alpha.prospective.commit": "ledger_mutation", "alpha.prospective.settle": "ledger_mutation", "ml.prospective.commit": "ledger_mutation", "ml.prospective.settle": "ledger_mutation",
    "trials.reset": "ledger_mutation", "ml.promote": "promotion", "ml.delete": "formal_experiment",
    "ml.champion.commit": "ledger_mutation",                # /api/ml/champion/commit: both forecasts of a pair to the prospective ledger (V2-L1)
    "ml.governance.approve": "promotion",                   # /api/ml/governance/action action=approve: the separate human deployment approval that feeds promotion (V2-L3)
    "ml.champion.look": "ledger_mutation",                  # /api/ml/champion/look: spends one of the pair's predeclared alpha-spending looks (irreversible use of the evidence budget) and records the verdict (V3-L)
    "ml.governance.rollback": "ledger_mutation",            # action=rollback: takes a version out of service for good (V3-L1)
    "ml.governance.resume": "ledger_mutation",              # action=resume: lifts a safety halt (V3-L2); halting stays open by design
    "ml.evaluate": "formal_experiment",                     # /api/ml/evaluate: consumes the frozen plan's reserved holdout (V3-L3). NEVER run by agents on a real plan
    "ml.evaluation_plan.freeze": "formal_experiment",       # /api/ml/evaluation-plan/freeze: the immutable transition after which a plan (and its reserved holdout) can be evaluated (V2-L4). NEVER run by agents
}


@dataclass(frozen=True)
class Authority:
    action: str
    privilege_class: str
    authority: str                  # "operator" | "local_dev_unauthenticated"
    operator: str                   # operator name, or "" under local_dev
    legacy_actor: str

    @property
    def actor(self) -> str:
        return f"operator:{self.operator}" if self.authority == "operator" else self.legacy_actor

    def label(self) -> dict:
        return {"authority": self.authority, "privilege_class": self.privilege_class, "actor": self.actor}


def policy(environ=None) -> str:
    raw = (environ if environ is not None else os.environ).get(POLICY_ENV, "")
    if raw == "":
        return "operator"
    if raw not in POLICIES:
        raise AuthzError(f"{POLICY_ENV} must be one of {POLICIES}, not a value of {len(raw)} characters: privileged actions are refused until it is fixed", 503, "policy")
    return raw


@contextlib.contextmanager
def privileged(app, action: str, resources: list[str], detail: str = "", legacy_actor: str = "lab_ui") -> Iterator[Authority]:
    """Wrap a privileged action. ``resources`` are lock names (``ledger:<strategy_version>``, ``trials``, ``model:<id>``). Yields the :class:`Authority` to record."""
    if action not in PRIVILEGED:
        raise AuthzError(f"'{action}' is not a registered privileged action", 500, "unregistered")
    cls = PRIVILEGED[action]
    mode = policy()
    route = getattr(app, "signalroute", None)
    if mode == "local_dev":
        if route is not None and resources and resources[0].startswith("ledger:"):
            with route.ledger_write(resources[0][len("ledger:"):], legacy_actor, detail):
                yield Authority(action, cls, "local_dev_unauthenticated", "", legacy_actor)
        else:
            yield Authority(action, cls, "local_dev_unauthenticated", "", legacy_actor)
        return
    if route is None:
        raise AuthzError("privileged lab actions need the operator route, which this application does not have: refused (fail closed)", 403, "not_configured")
    with route.privileged_write(action, resources, detail) as name:
        yield Authority(action, cls, "operator", name, legacy_actor)


def status(app, query=None) -> dict:
    """``GET /api/lab/auth/status``: only the effective policy and whether an operators file is usable. No operator names, no key material, no paths. ``policy`` is ``operator``, ``local_dev`` or ``invalid`` (a mistyped value: privileged actions are refused)."""
    try:
        mode = policy()
    except AuthzError:
        mode = "invalid"
    configured = False
    if mode == "operator" and getattr(app, "signalroute", None) is not None:
        from .authz import Directory
        try:
            Directory.load()
            configured = True
        except AuthzError:
            configured = False
    return {"policy": mode, "configured": configured, "privileged_actions": sorted(PRIVILEGED)}
