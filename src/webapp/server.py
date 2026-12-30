"""A small threaded HTTP server for the dashboard.

It listens on localhost only by default. Every API call needs the per-launch token that is embedded in the page it served (so another web page you have open
cannot drive it), the Host and Origin headers must be this server, and POST bodies must be JSON of at most 200 KB.

Where the server is reachable by others (a Replit preview, a container), the token alone is no gate: anyone who can load the page receives it. An **access code** closes that: with
``QUANT_LAB_ACCESS_CODE`` set, the page, the scripts and the API are served only to a browser that has entered the code (a session cookie that is HttpOnly and SameSite=Strict, kept in
memory, so a restart signs everyone out; wrong guesses are limited to ten in five minutes).

The server speaks HTTP. Where the traffic crosses a network you do not trust (a machine others can reach, rather than a Replit preview, whose proxy already serves HTTPS), it can speak HTTPS itself:
set ``QUANT_LAB_TLS_CERT`` and ``QUANT_LAB_TLS_KEY`` to the paths of a certificate and its private key (PEM). The handshake is done in the connection's own thread, so a client that connects and never
finishes it holds that thread and nothing else; TLS 1.2 is the oldest version offered; the session cookie then carries ``Secure``. No ``Strict-Transport-Security`` is sent: on ``localhost`` it would
make a browser refuse plain HTTP to every other local server for as long as it lasts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from html import escape as html_escape
import os
import secrets
import ssl
import sys
import threading
import time
import webbrowser
from collections import deque
from html import escape
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlparse

from ..dataplatform import audit_guard
from ..dataplatform import gate as licence_gate
from ..experiment.validate import MAX_SPEC_BYTES
from . import obs
from . import reqctx
from .api import ApiError, App

STATIC = Path(__file__).parent / "static"


def static_file(rel: str) -> Path | None:
    """The file behind ``/static/<rel>``: the copy in ``static/`` or, for the optional Plotly and AG Grid bundles, the one inside the installed ``plotly`` / ``dash_ag_grid`` package (so ``pip install plotly`` is
    enough: nothing has to be copied). ``None`` if there is none."""
    here = STATIC / rel
    if here.is_file():
        return here
    import importlib.util

    for name, (package, patterns) in {"vendor/plotly.min.js": ("plotly", ["package_data/plotly.min.js"]), "vendor/ag-grid-community.min.js": ("dash_ag_grid", ["ag-grid-community.min.js", "ag-grid-community*.min.js"]),
                                       "vendor/ag-grid.css": ("dash_ag_grid", ["ag-grid.css"]), "vendor/ag-theme-quartz.css": ("dash_ag_grid", ["ag-theme-quartz.css"])}.items():
        if rel != name:
            continue
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            return None
        if spec and spec.submodule_search_locations:
            base = Path(spec.submodule_search_locations[0])
            for pat in patterns:
                hit = sorted(base.rglob(pat))
                if hit:
                    return hit[0]
    return None
JS = "text/javascript; charset=utf-8"
FILES = {"app.js": JS, "style.css": "text/css; charset=utf-8", "charts.js": JS, "tradechart.js": JS, "charts_ec.js": JS, "vendor/echarts.min.js": JS, "vendor/plotly.min.js": JS, "vendor/plotly.LICENSE": "text/plain; charset=utf-8", "vendor/ag-grid-community.min.js": JS, "vendor/ag-grid-community.LICENSE": "text/plain; charset=utf-8", "vendor/ag-grid.css": "text/css; charset=utf-8", "vendor/ag-theme-quartz.css": "text/css; charset=utf-8", "libs.js": JS, "vendor/echarts.LICENSE": "text/plain; charset=utf-8", "vendor/echarts.NOTICE": "text/plain; charset=utf-8", "workspace.js": JS, "options_studio.js": JS, "crypto_research.js": JS, "shell.js": JS, "research.js": JS, "pages.js": JS, "regime.js": JS, "finml.js": JS, "alpharesearch.js": JS, "alphalab.js": JS, "strategy.js": JS, "universe.js": JS, "modelcompare.js": JS, "evidence.js": JS, "evidence_sequential.js": JS, "gates.js": JS, "importance.js": JS, "compare.js": JS, "health.js": JS, "options.js": JS, "experiments.js": JS, "surface3d.js": JS, "options_research.js": JS, "vol_surface.js": JS, "futures_research.js": JS, "futures.js": JS, "crypto.js": JS, "ml.js": JS, "tune.js": JS, "forecast.js": JS, "signals.js": JS, "scenarios.js": JS, "rates.js": JS, "fundamentals.js": JS, "fundamentals_lab.js": JS, "fundamentals_enter.js": JS, "fundamentals_import.js": JS, "fundamentals_review.js": JS, "fundamentals_research.js": JS}

# Static-file slots: each workstream allows its script on its own line (FILES.update({"name.js": JS})) replacing its marker.
FILES.update({"covariance_lab.js": JS})

FILES.update({"regime_bayes.js": JS})

FILES.update({"microstructure.js": JS})

FILES.update({"mathlib.js": JS})
FILES.update({"data_layer.js": JS})

FILES.update({"network_lab.js": JS})

FILES.update({"execution_realism.js": JS})

FILES.update({"distributional.js": JS})

FILES.update({"systemic.js": JS})

FILES.update({"options_lab.js": JS})

FILES.update({"alpha_ml.js": JS})

FILES.update({"fundamentals_expansion.js": JS})

FILES.update({"portfolio_engine.js": JS})

FILES.update({"observatory.js": JS})

FILES.update({"blocks.js": JS, "workspaces.js": JS})        # slot:engineering

FILES.update({"datacontracts.js": JS})  # slot:datacontracts

FILES.update({"integration_handoffs.js": JS})  # slot:integration

FILES.update({"prereg.js": JS})  # slot:prereg

FILES.update({"dataplatform.js": JS})  # slot:dataplatform
FILES.update({"inference_foundations.js": JS})  # slot:inference
FILES.update({"ts_research.js": JS})  # slot:tsresearch

FILES.update({"viz.js": JS})  # slot:viz
FILES.update({"labauth.js": JS})  # slot:labauth_ui

SPEC_ROUTE_MAX_BODY = 6 * MAX_SPEC_BYTES + 4096              # POST /api/experiment/validate only: a JSON string escapes one byte of text into up to 6 ('\\u0001'), so the decoded spec text (MAX_SPEC_BYTES, the library's cap) is what is capped, not the envelope (W1E-S1b)
MAX_BODY = 200_000                                            # the HTTP cap on a request body (413 above it); the experiment validator's own cap is 1 000 000 characters of spec TEXT, so a spec between the two is judged by the library and the CLI but refused here with 413 (documented, tested)


class DuplicateKeyError(ValueError):
    """A request body object that names a key twice (``json.loads`` would silently keep the last)."""


def _refuse_duplicate_keys(pairs):
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKeyError(k)
        out[k] = v
    return out


MAX_QUERY_FIELDS = 40
BUILTIN_POST_ROUTES = ("/api/tickers", "/api/backtest", "/api/formula", "/api/requirements", "/api/source/test", "/api/exec", "/api/cash", "/api/reload", "/api/trials/reset")      # dispatched by name, not through extra_post: each needs a class too (V6-R1)
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
ACCESS_ENV = "QUANT_LAB_ACCESS_CODE"
TLS_ENV = ("QUANT_LAB_TLS_CERT", "QUANT_LAB_TLS_KEY")
SESSION_COOKIE, SESSION_SECONDS = "ql_session", 24 * 3600
LOGIN_ATTEMPTS, LOGIN_WINDOW = 10, 300.0
REQUEST_TIMEOUT = 30                                          # seconds a client may take to send its request or take the answer: a stalled connection is dropped, not kept for ever
MIN_GZIP = 1024
COMPRESSIBLE = ("text/", "application/json")

LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Quant Lab: access code</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;background:#fcfcfb;color:#0b0b0b}}@media(prefers-color-scheme:dark){{body{{background:#0b0b0b;color:#f2f2f0}}}}
main{{width:min(360px,calc(100vw - 32px))}}h1{{font-size:1.3rem;margin:0 0 .25rem}}p{{margin:.25rem 0 1rem;opacity:.8}}label{{display:block;font-weight:600;margin-bottom:.25rem}}
input{{width:100%;box-sizing:border-box;font:inherit;padding:.6rem .7rem;border:1px solid #888;border-radius:8px;background:transparent;color:inherit}}
button{{margin-top:.8rem;font:inherit;padding:.6rem 1rem;border:0;border-radius:8px;background:#226fcb;color:#fff;cursor:pointer}}.err{{color:#b3261e;margin:.5rem 0 0}}@media(prefers-color-scheme:dark){{.err{{color:#ff8a80}}}}
:focus-visible{{outline:2px solid #226fcb;outline-offset:2px}}</style></head>
<body><main><h1>Quant Lab</h1><p>This app asks for its access code before it shows anything.</p>
<form method="post" action="/login"><label for="code">Access code</label><input id="code" name="code" type="password" autocomplete="current-password" autofocus required>{message}
<button type="submit">Open the app</button></form></main></body></html>"""


def tls_context(cert: str, key: str) -> ssl.SSLContext:
    """A server-side TLS context from a certificate and its private key (PEM files). TLS 1.2 is the oldest version offered. A file that is missing or does not match is told in words."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        context.load_cert_chain(certfile=cert, keyfile=key)
    except FileNotFoundError as error:
        raise ValueError(f"the certificate or key file is missing: {error.filename}") from None
    except (ssl.SSLError, OSError) as error:
        raise ValueError(f"the certificate and key could not be used (they must be PEM files that belong together): {error}") from None
    return context


def make_handler(app: App, token: str, port_holder: list, access: str | None = None, tls: ssl.SSLContext | None = None):
    sessions: dict[str, float] = {}                             # session id -> when it expires
    attempts: deque = deque()                                   # times of recent wrong guesses
    gate = threading.Lock()
    reqlog = obs.RequestLog(app.root / "data" / "user" / "logs" / "requests.jsonl")
    roots = (str(app.root), os.path.expanduser("~"), str(Path(__file__).resolve().parents[2]))
    shadow_log = getattr(app, "shadow_log", None)                # the shadow licence log belongs to THIS app (its root), not to the process: two apps in one process never see each other's entries
    if shadow_log is None:
        shadow_log = app.shadow_log = licence_gate.ShadowLog()

    class Handler(BaseHTTPRequestHandler):
        server_version = "QuantLab"
        timeout = REQUEST_TIMEOUT

        def version_string(self) -> str:                        # do not announce which Python this is
            return self.server_version

        def setup(self) -> None:
            if tls is not None:                                 # the handshake is done here, in the connection's own thread, and under the request timeout: a client that stalls holds only that
                self.request.settimeout(self.timeout)
                self.request = tls.wrap_socket(self.request, server_side=True)
            super().setup()

        def log_message(self, fmt, *args):                      # quiet: the terminal belongs to the backtests
            pass

        def _begin(self) -> None:
            """Start of a request: its correlation id and clock. A connection is reused, so this runs for every request, not once per connection."""
            self._rid = obs.request_id(self.headers.get("X-Request-Id"))
            self._t0 = time.perf_counter()
            self._error_kind = ""
            reqctx.clear()                                                    # the credential of the PREVIOUS request on this connection's thread is never visible to this one
            self._logged = False

        # ------------------------------------------------------------------------------------------ helpers
        def _headers(self, extra: dict | None = None) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            # Only the exposed Replit preview may be embedded; local use stays frame-blocked.
            ancestors = "'none'"
            if self.server.server_address[0] not in LOOPBACK and os.environ.get("REPLIT_DEV_DOMAIN"):
                ancestors = "https://replit.com https://*.replit.com https://*.replit.dev"
            self.send_header("Content-Security-Policy", f"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; object-src 'none'; "
                                                        f"frame-ancestors {ancestors}")
            for k, v in (extra or {}).items():
                self.send_header(k, v)

        def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None, revalidate: bool = False) -> None:
            """Send ``body``, compressed when the browser accepts it and it is worth it. A page that carries the token or an answer is ``no-store``; a script or stylesheet (``revalidate``) is kept
            by the browser but checked against its ETag on every use, so an updated app is picked up at once and an unchanged one is not sent again."""
            headers = dict(extra or {})
            if revalidate:
                etag = '"' + hashlib.sha1(body).hexdigest()[:20] + '"'
                headers["ETag"], headers["Cache-Control"] = etag, "no-cache"
                theirs = [v.strip().removeprefix("W/") for v in (self.headers.get("If-None-Match") or "").split(",")]
                if etag in theirs:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self._headers(headers)
                    self.end_headers()
                    return
            else:
                headers["Cache-Control"] = "no-store"
            if len(body) >= MIN_GZIP and content_type.startswith(COMPRESSIBLE) and "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
                body = gzip.compress(body, 5, mtime=0)
                headers["Content-Encoding"] = "gzip"
            headers["Vary"] = "Accept-Encoding"
            self._log(status, len(body))                                                      # before the answer leaves, so that a client that has the answer can find its line in the log
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", getattr(self, "_rid", "") or obs.new_id())
            self._headers(headers)
            self.end_headers()
            self.wfile.write(body)

        def _log(self, status: int, size: int) -> None:
            """One line in the request log. Whatever the request looked like (a query with too many fields, a path that does not decode), logging never raises: it must not turn an answer into a dropped connection."""
            if getattr(self, "_logged", True):
                return
            self._logged = True
            try:
                parsed = urlparse(self.path)
                try:
                    names = sorted({k for k, _ in parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=MAX_QUERY_FIELDS)})
                except ValueError:
                    names = ["(too many fields)"]
                reqlog.write(kind="request", request_id=self._rid, method=self.command, route=parsed.path[:200], query_fields=names, status=int(status), ms=round((time.perf_counter() - self._t0) * 1000, 1), bytes=int(size),
                             category=obs.category(status, self._error_kind))
            except Exception:                                                                 # noqa: BLE001
                pass

        def _json(self, status: int, payload) -> None:
            self._send(status, json.dumps(payload, allow_nan=False).encode(), "application/json")

        def _redirect(self, where: str, extra: dict | None = None) -> None:
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", where)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self._headers(extra)
            self.end_headers()

        def _host_ok(self) -> bool:
            if self.server.server_address[0] not in LOOPBACK:         # deliberately exposed: the token (and the access code, if one is set) is the only gate
                return True
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0] if not (self.headers.get("Host") or "").startswith("[") else "[::1]"
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).hostname not in LOOPBACK:
                return False
            return host in LOOPBACK

        # ------------------------------------------------------------------------------------------ the access code
        def _signed_in(self) -> bool:
            if access is None:
                return True
            jar = SimpleCookie()
            try:
                jar.load(self.headers.get("Cookie") or "")
            except Exception:
                return False
            morsel = jar.get(SESSION_COOKIE)
            with gate:
                now = time.time()
                for sid in [s for s, until in sessions.items() if until < now]:
                    sessions.pop(sid, None)
                return bool(morsel and morsel.value in sessions)

        def _login_page(self, status: int = HTTPStatus.OK, message: str = "") -> None:
            note = f'<p class="err" role="alert">{escape(message)}</p>' if message else ""
            self._send(status, LOGIN_PAGE.format(message=note).encode(), "text/html; charset=utf-8")

        def _login(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= 2048:
                self._login_page(HTTPStatus.BAD_REQUEST, "That request could not be read.")
                return
            code = parse_qs(self.rfile.read(length).decode("utf-8", "replace")).get("code", [""])[0]
            with gate:
                now = time.time()
                while attempts and attempts[0] < now - LOGIN_WINDOW:
                    attempts.popleft()
                blocked = len(attempts) >= LOGIN_ATTEMPTS
                good = not blocked and secrets.compare_digest(code.encode(), (access or "").encode())
                if not good:
                    attempts.append(now)
                else:
                    sid = secrets.token_urlsafe(32)
                    sessions[sid] = now + SESSION_SECONDS
            if blocked:
                self._send(HTTPStatus.TOO_MANY_REQUESTS, LOGIN_PAGE.format(message='<p class="err" role="alert">Too many wrong codes. Wait a few minutes and try again.</p>').encode(), "text/html; charset=utf-8",
                           {"Retry-After": str(int(LOGIN_WINDOW))})
            elif not good:
                self._login_page(HTTPStatus.UNAUTHORIZED, "That code is not right.")
            else:
                secure = "; Secure" if tls is not None or (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else ""
                self._redirect("/", {"Set-Cookie": f"{SESSION_COOKIE}={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}{secure}"})

        def _guard(self, api: bool) -> bool:
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "unexpected Host or Origin"})
                return False
            if not self._signed_in():
                if api:
                    self._json(HTTPStatus.UNAUTHORIZED, {"error": "this app is locked: open the page and enter the access code"})
                else:
                    self._redirect("/login")
                return False
            if api and not secrets.compare_digest(self.headers.get("X-Token", ""), token):
                self._json(HTTPStatus.FORBIDDEN, {"error": "missing or wrong token: reload the page"})
                return False
            if api:
                reqctx.bind(self.headers, self.client_address[0])                                      # the operator credential of the signed-authorisation route is read from here, never from the body
            return True

        def _body(self) -> dict | None:
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send application/json"})
                return None
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:                                          # a negative or unreadable length would make the read wait for the client to hang up
                self._json(HTTPStatus.BAD_REQUEST, {"error": "the Content-Length is not a valid size"})
                return None
            spec_route = urlparse(self.path).path == "/api/experiment/validate"
            if length > (SPEC_ROUTE_MAX_BODY if spec_route else MAX_BODY):
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
                return None
            try:
                body = json.loads(self.rfile.read(length) or b"{}", object_pairs_hook=_refuse_duplicate_keys)
            except DuplicateKeyError as exc:                        # one name with two meanings: refused here, the same verdict the text form of a spec gets from the library and the CLI (W1C-S2)
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"the request body repeats the key {exc.args[0]!r}: a JSON object names each key once"})
                return None
            except (ValueError, UnicodeDecodeError, RecursionError):      # RecursionError: a body of 100000 '[' would otherwise drop the connection
                self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body is not valid JSON"})
                return None
            if not isinstance(body, dict):
                self._json(HTTPStatus.BAD_REQUEST, {"error": "the request body must be a JSON object"})
                return None
            if spec_route and length > MAX_BODY:                    # W1E-S1b: the experiment route caps the DECODED spec text (the library's rule), not the escaped envelope; a body above MAX_BODY is only allowed for a text spec within the cap
                spec = body.get("spec")
                if not isinstance(spec, str) or len(spec.encode("utf-8", "surrogatepass")) > MAX_SPEC_BYTES:
                    self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
                    return None
            return body

        def _call(self, fn, *args) -> None:
            try:
                self._json(HTTPStatus.OK, fn(*args))
            except ApiError as error:
                self._error_kind = "rejected"
                body = {"error": str(error)}
                if isinstance(getattr(error, "code", None), str) and hasattr(error, "http_status"):      # a refusal of the authorisation machinery names its reason (no_credential, bad_credential, role, ...), so the page can ask for the operator key rather than show a raw error
                    body["code"] = error.code
                self._json(getattr(error, "http_status", HTTPStatus.BAD_REQUEST), body)
            except licence_gate.LicenceError as error:                                  # the licence gate (enforce mode): a refusal, not a server fault
                self._error_kind = "licence_refused"
                self._json(HTTPStatus.FORBIDDEN, {"error": str(error)[:500], "code": "licence_refused"})
            except (OverflowError, TypeError, ValueError, KeyError) as error:
                # What Python raises for a value of the wrong type or size that a legacy handler did not check (a number with 400 digits, a ticker given as a number, a missing key) is the caller's to fix: HTTP 400
                # with the reason, not 500. The traceback is logged all the same (with the request id), so that a genuine bug that happens to raise one of these is not hidden from the log, only from the status code.
                self._error_kind = "rejected:" + type(error).__name__
                rid = getattr(self, "_rid", "") or obs.new_id()
                reqlog.error(rid, urlparse(self.path).path[:200], error)
                detail = obs.scrub(error.args[0] if isinstance(error, KeyError) and error.args else error, roots)
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"the request could not be processed ({type(error).__name__}): {detail} (ref {rid})", "request_id": rid})
            except Exception as error:                             # reach the page as a message, not a dropped connection
                self._error_kind = type(error).__name__
                rid = getattr(self, "_rid", "") or obs.new_id()
                reqlog.error(rid, urlparse(self.path).path[:200], error)                  # the traceback stays in the log; the page gets the kind of error and a reference, without file paths
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {obs.scrub(error, roots)} (ref {rid})", "request_id": rid})

        # ------------------------------------------------------------------------------------------ routes
        def _query(self) -> dict:
            """The query string as ``{name: last value}`` (at most ``MAX_QUERY_FIELDS`` fields, so a crafted URL cannot make the parser do unbounded work)."""
            try:
                fields = parse_qs(urlparse(self.path).query, keep_blank_values=True, max_num_fields=MAX_QUERY_FIELDS)
            except ValueError:
                raise ApiError("too many query fields") from None
            return {k: v[-1] for k, v in fields.items()}

        def do_GET(self):
            self._begin()
            path = urlparse(self.path).path
            if access is not None and path == "/login":
                if self._host_ok():
                    self._login_page()
                else:
                    self._json(HTTPStatus.FORBIDDEN, {"error": "unexpected Host or Origin"})
            elif access is not None and path == "/logout":
                self._redirect("/login", {"Set-Cookie": f"{SESSION_COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"})
            elif path in ("/", "/index.html"):
                if self._guard(False):
                    html = (STATIC / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", token).replace("__LIBS__", html_escape(json.dumps({"plotly": static_file("vendor/plotly.min.js") is not None, "ag-grid": static_file("vendor/ag-grid-community.min.js") is not None, "ag-grid-css": [f for f in ("ag-grid.css", "ag-theme-quartz.css") if static_file("vendor/" + f) is not None]}), quote=True))
                    self._send(HTTPStatus.OK, html.encode(), "text/html; charset=utf-8")
            elif path.startswith("/static/") and path[8:] in FILES and static_file(path[8:]) is not None:
                if self._guard(False):
                    self._send(HTTPStatus.OK, static_file(path[8:]).read_bytes(), FILES[path[8:]], revalidate=True)
            elif path.startswith("/api/"):
                if not self._guard(True):
                    return
                if path == "/api/catalog":
                    self._call(app.catalog)
                elif path == "/api/docs":
                    self._call(app.docs_index)
                elif path.startswith("/api/docs/"):
                    self._call(app.doc, path[len("/api/docs/"):])
                elif path.startswith("/api/job/"):
                    self._call(app.job, path[len("/api/job/"):])
                elif path in app.extra_get:
                    def run():
                        query = self._query()
                        resolved = licence_gate.route_precheck(path, request=query)               # under an activation record (valid or not): a refused export never runs
                        result = app.extra_get[path](query)
                        licence_gate.route_result_guard(path, result)                                  # a route with no declared class that returns a dataset is refused (V6-R1)
                        licence_gate.route_guard(path, shadow_log, request=query, resolved=resolved)                             # shadow-only licence evaluation of an export route AFTER the request was accepted (a rejected request is not an export attempt); never enforced, never raises
                        return result
                    self._call(run)
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            self._begin()
            path = urlparse(self.path).path
            if access is not None and path == "/login":
                if self._host_ok():
                    self._login()
                else:
                    self._json(HTTPStatus.FORBIDDEN, {"error": "unexpected Host or Origin"})
                return
            if not path.startswith("/api/") or not self._guard(True):
                if not path.startswith("/api/"):
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            routes = {"/api/tickers": app.check_tickers, "/api/backtest": app.submit, "/api/formula": app.check_formula, "/api/requirements": app.requirements,
                      "/api/source/test": app.test_source, "/api/exec": app.exec_lab, "/api/cash": app.cash_lab, **app.extra_post}
            if path in routes:
                body = self._body()
                if body is not None:
                    def run(b):
                        resolved = licence_gate.route_precheck(path, request=b)
                        result = app.with_request(path, routes[path], b)
                        licence_gate.route_result_guard(path, result)
                        licence_gate.route_guard(path, shadow_log, request=b, resolved=resolved)                             # shadow-only, after the body and the handler accepted the request (see the GET routes)
                        return result
                    self._call(run, body)
            elif path == "/api/reload":
                self._call(app.reload_strategies)
            elif path == "/api/trials/reset":
                self._call(app.reset_trials)
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


class QuantServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128                                      # the default backlog of 5 resets a burst of simultaneous connects

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ssl.SSLError, ConnectionError, TimeoutError)):      # a handshake that failed or was abandoned is not worth a traceback on the terminal
            return
        super().handle_error(request, client_address)


class Running:
    """A started server: ``url``, ``token`` and ``stop()``."""

    def __init__(self, httpd: ThreadingHTTPServer, token: str, thread: threading.Thread, secure: bool = False):
        self.httpd, self.token, self.thread, self.secure = httpd, token, thread, secure
        self.url = f"{'https' if secure else 'http'}://{httpd.server_address[0]}:{httpd.server_address[1]}/"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def start(app: App, host: str = "127.0.0.1", port: int = 8765, access_code: str | None = None, tls: ssl.SSLContext | None = None) -> Running:
    """Start serving in a background thread (port 0 picks a free one). With an ``access_code`` nothing is served to a browser that has not entered it; with a ``tls`` context (:func:`tls_context`) it
    speaks HTTPS."""
    token = secrets.token_urlsafe(16)
    holder: list = []
    threading.Thread(target=licence_gate.warm_scan, daemon=True).start()   # round 9: parse the repository scan once in the background so /api/dataplatform/gate is cheap
    audit_guard.install()                            # round 9: the runtime guard for in-process writers (inert unless an activation record is in force)
    if licence_gate.enforcing():                    # a handler that looks like an export and is in no inventory entry is refused at START under an activation record (V5-R1)
        offenders = licence_gate.startup_offenders([*app.extra_get, *app.extra_post, *BUILTIN_POST_ROUTES])
        if offenders:
            raise licence_gate.GateError("routes registered without a declared licence-gate class (or export-like and not in the inventory): " + ", ".join(offenders))
    httpd = QuantServer((host, port), make_handler(app, token, holder, access_code or None, tls))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return Running(httpd, token, thread, tls is not None)


def serve(config, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> int:
    cert, key = (os.environ.get(name, "").strip() for name in TLS_ENV)
    context = None
    if cert or key:
        if not (cert and key):
            print(f"HTTPS needs both {TLS_ENV[0]} and {TLS_ENV[1]} (the paths of a certificate and its private key); only one is set.")
            return 2
        try:
            context = tls_context(cert, key)
        except ValueError as error:
            print(error)
            return 2
    app = App(config)
    access = os.environ.get(ACCESS_ENV) or None
    running = start(app, host, port, access, context)
    print(f"Quant Lab is running at {running.url}   (Ctrl+C to stop)")
    if context is not None:
        print("Serving HTTPS with the certificate in " + TLS_ENV[0] + " (a browser warns about a certificate you made yourself: that is expected, and you accept it once).")
    if access:
        print("An access code is required (the QUANT_LAB_ACCESS_CODE secret).")
    if host not in LOOPBACK and not access:
        print("WARNING: listening on a non-local address; anyone who can reach this port and obtains the page can run backtests on this machine. "
              f"Set {ACCESS_ENV} (a Replit secret) to ask for a code first.")
    if open_browser:
        webbrowser.open(running.url)
    try:
        running.thread.join()
    except KeyboardInterrupt:
        print("\nstopping")
        running.stop()
    return 0
