"""The headers of the HTTP request being handled on this thread (set by ``server.make_handler`` after the page token check, cleared at the start of every request).

The operator credential of the signed-authorisation route (:mod:`signalroute`) travels in the ``Authorization`` header, never in the body, so a handler that is called directly from Python (a test, a
script) has no credential and is refused: fail closed. Only the header names the route needs are exposed.
"""

from __future__ import annotations

import threading
from typing import Any

_local = threading.local()


def bind(headers: Any, remote: str = "") -> None:
    _local.headers = {"authorization": headers.get("Authorization") or "", "remote": str(remote)[:64]}


def clear() -> None:
    _local.headers = None


def header(name: str) -> str:
    h = getattr(_local, "headers", None)
    return "" if h is None else str(h.get(name.lower(), ""))
