"""The headers of the HTTP request being handled on this thread (set by ``server.make_handler`` after the page token check, cleared at the start of every request).

The operator credential of the signed-authorisation route (:mod:`signalroute`) travels in the ``Authorization`` header, never in the body, so a handler that is called directly from Python (a test, a
script) has no credential and is refused: fail closed. Only what the route needs is exposed: the credential and the SOURCE address used by its lockout.

**Source address.** By default it is the TCP peer address. A client-supplied ``X-Forwarded-For`` is NEVER trusted by default (anyone can write it, and trusting it would let an attacker pick a fresh source
for every guess). Behind a reverse proxy every client shares the proxy's address; set ``QUANT_TRUSTED_PROXIES`` to a comma-separated list of proxy addresses (IPv4 or IPv6) and, only for a request whose
TCP peer is in that list, the source becomes the rightmost ``X-Forwarded-For`` address that is not itself a trusted proxy (the standard right-to-left walk: the proxy appends the address it saw). An entry
that is not an IP address is ignored; a malformed header falls back to the peer address.
"""

from __future__ import annotations

import ipaddress
import os
import threading
from typing import Any

_local = threading.local()
TRUSTED_ENV = "QUANT_TRUSTED_PROXIES"


def trusted_proxies() -> set[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    out = set()
    for part in os.environ.get(TRUSTED_ENV, "").split(","):
        part = part.strip()
        if part:
            try:
                out.add(ipaddress.ip_address(part))
            except ValueError:
                continue
    return out


def resolve_source(remote: str, forwarded: str, trusted: set[ipaddress.IPv4Address | ipaddress.IPv6Address]) -> str:
    """The source address of a request from TCP peer ``remote`` with the given ``X-Forwarded-For`` text (see the module docstring)."""
    try:
        peer = ipaddress.ip_address(str(remote))
    except ValueError:
        return str(remote)[:64]
    if peer not in trusted or not forwarded:
        return str(peer)
    for part in reversed([p.strip() for p in forwarded.split(",")]):
        try:
            addr = ipaddress.ip_address(part)
        except ValueError:
            return str(peer)                                                           # a malformed header is not interpreted
        if addr not in trusted:
            return str(addr)
    return str(peer)


def bind(headers: Any, remote: str = "") -> None:
    _local.headers = {"authorization": headers.get("Authorization") or "", "remote": resolve_source(remote, (headers.get("X-Forwarded-For") or "")[:512], trusted_proxies())}


def clear() -> None:
    _local.headers = None


def header(name: str) -> str:
    h = getattr(_local, "headers", None)
    return "" if h is None else str(h.get(name.lower(), ""))
