"""Helpers for the signed-authorisation route tests (S15.2.28): operator and key files, an HTTP client for the real server, a fake UTC clock, and a platform-sealed panel on the platform book."""

from __future__ import annotations

import json
import os
import secrets
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.webapp import authz as Z
from src.webapp.alpha_ml_common import platform_prices
from src.webapp.integration_inputs import panel_to_text
from tests.fundlab_panel_util import signed_panel


class FakeClock:
    def __init__(self):
        self.t = datetime.now(timezone.utc).replace(microsecond=0)

    def __call__(self):
        return self.t

    def advance(self, seconds: float):
        self.t = self.t + timedelta(seconds=seconds)


def new_secrets(tmp_path) -> dict:
    """Write an operators file and a keyring file (mode 600) and return the clear secrets so a test can check that none of them ever comes back."""
    keys = {n: secrets.token_urlsafe(32) for n in ("alice", "bob", "vera", "adm")}
    roles = {"alice": "operator", "bob": "operator", "vera": "viewer", "adm": "admin"}
    ops = tmp_path / "operators.json"
    ops.write_text(json.dumps({"operators": [{"operator": n, "role": roles[n], "key_sha256": Z.hash_api_key(k)} for n, k in keys.items()]}))
    kring = {"k1": secrets.token_hex(32), "k2": secrets.token_hex(32)}
    kf = tmp_path / "keys.json"
    write_keyring(kf, "k1", {"k1": kring["k1"]})
    os.chmod(ops, 0o600)
    return {"keys": keys, "ops": ops, "kf": kf, "kring": kring}


def write_keyring(path, active: str, keys: dict) -> None:
    path.write_text(json.dumps({"active": active, "keys": keys}))
    os.chmod(path, 0o600)


class Http:
    def __init__(self, running):
        self.r = running
        self.seen: list[str] = []                                    # every response body, to look for secrets

    def call(self, method, path, body=None, key=None, token=True, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = {"Content-Type": "application/json"}
        if token:
            h["X-Token"] = self.r.token
        if key is not None:
            h["Authorization"] = "Bearer " + key
        req = urllib.request.Request(self.r.url.rstrip("/") + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = resp.read().decode()
                code = resp.status
        except urllib.error.HTTPError as exc:
            text, code = exc.read().decode(), exc.code
        self.seen.append(text)
        try:
            return code, json.loads(text)
        except ValueError:
            return code, {"raw": text}

    def post(self, path, body, key=None, **kw):
        return self.call("POST", path, body, key, **kw)

    def get(self, path, key=None, **kw):
        return self.call("GET", path, None, key, **kw)


def book_panel(app, n_assets: int = 6, n_dates: int = 3, seed: int = 0, source: str = "platform", factor: str = "roe", shift_days: int = 0):
    """``(text, token)`` of a panel on the LAST ``n_dates`` dates of the platform book (``shift_days`` earlier), signed as the Fundamentals Lab would for a book of this provenance source."""
    px, _ = platform_prices(app)
    cols = list(px.columns[:n_assets])
    idx = px.index[len(px) - n_dates - shift_days: len(px) - shift_days]
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
    return signed_panel(df, source=source, factor=factor)
