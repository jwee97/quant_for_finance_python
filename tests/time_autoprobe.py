"""Automatic probing engine for the time contract (used by tests/test_time_parse_autoprobe.py).

It walks EVERY public function, method and class constructor under ``src``, finds the parameters whose NAME or annotation says 'time' (an instant, a duration, a limit), builds a call that is valid for every other
parameter (defaults, or a dummy chosen from the annotation) and feeds the time parameter a battery of bad values. A call counts as REFUSED when it raises a ValueError family error (or a TypeError that names the
parameter); it counts as a DEFECT when it returns normally, hangs, or fails with a raw OverflowError / AttributeError / IndexError / ZeroDivisionError / ... : the bad value was either used or crashed the function.
A function whose valid baseline call cannot be built or fails is SKIPPED with the recorded reason (never silently)."""
from __future__ import annotations

import importlib
import inspect
import math
import pkgutil
import re
import signal
import socket
import typing
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tests.time_autoprobe_fixtures import FIXTURES, RECEIVERS

# ---------------------------------------------------------------------------------------------------------------------------------- what is time-like
INSTANT = re.compile(r"(^|_)(as_of|asof|until|since|date|dates|time|times|timestamp|ts|now|expiry|maturity|effective|effective_date|known_at|available_at|decision_time|decision_times|valid_time|valid_from|valid_to|"
                     r"observed_at|period_end|cutoff|cut|day|when|start|end|first|last|trade_date|ex_date|issue_date|settle_date|settlement_date|value_date|fixing_date|reference_date)($|_)")
DURATION = re.compile(r"(^|_)(lag|latency|max_age|ttl|tolerance|delay|timeout|max_gap|max_stale|stale|age|offset)($|_)")
LAG_NAME = re.compile(r"(^|_)(lag|lags|latency|delay|embargo|skip|offset|purge|gap|lookback_lag|release_lag|entry_lag|signal_lag|shift|lead|horizon_days|days_back|lag_days|lag_bars|delay_days|delay_bars)($|_)")
COUNT_LIMIT = re.compile(r"^(step|every|interval|freq|period|periods|window|horizon|n_steps)$")
LOOP_COUNT = re.compile(r"^(step|every|interval|freq)$")               # a zero step can loop forever; the others are counts of bars
NOT_TIME = re.compile(r"(_col|_cols|_column|_columns|_name|_id|_ids|_type|_kind|_mode|_count|_label|n_dates|_tolerance_days|_path|_dir|_file|_key|_fmt|_format|_units?)$|^(date_col|date_column|time_col|index_col)$")
NOT_TIME_ANNOT = ("bool", "callable", "path", "dict", "mapping", "logger")

INSTANT_BAD = {"nat": pd.NaT, "empty": "", "now": "now", "garbage": "garbage", "nan": float("nan"), "true": True, "number": 20300228, "ts_aware": pd.Timestamp("2030-06-01 10:00", tz="Asia/Tokyo"),
               "year500": "0500-01-01", "year2300": "2300-01-01", "unpadded": "2030-1-1", "dt64nat": np.datetime64("NaT"), "interval": "2030-01-01/2030-02-01", "clock": "10:30", "td_generic": np.timedelta64(86400)}
DURATION_BAD = {"nat": pd.NaT, "empty": "", "now": "now", "garbage": "garbage", "nan": float("nan"), "inf": float("inf"), "true": True, "number": 5, "negative": "-1D", "td_generic": np.timedelta64(86400),
                "comma": "1,5D", "two_numbers": "1 30min", "clock": "00:75:00"}
COUNT_BAD = {"nan": float("nan"), "inf": float("inf"), "negative": -1}
LAG_BAD = {"nan": float("nan"), "inf": float("inf"), "true": True, "neg1": -1, "neg50": -50}   # a lag / embargo / skip counts bars back: a negative one reads the future unless the function says otherwise
NEGATIVE_NAMES = ("neg1", "neg50", "negative")
LOOP_BAD = {**COUNT_BAD, "zero": 0}
OPTIONAL_NONE_OK = True                                    # None is the documented 'not given' of every optional parameter; it is probed only for a REQUIRED parameter (no default)

RAW_FAILURES = (OverflowError, AttributeError, IndexError, ZeroDivisionError, RecursionError, MemoryError, KeyError, NameError, UnicodeError, AssertionError)


@dataclass
class Target:
    module: str
    qualname: str
    func: object
    cls: type | None
    params: list = field(default_factory=list)            # (name, kind) kinds: instant | duration | count

    @property
    def key(self) -> str:
        return f"{self.module}:{self.qualname}"


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout()


def _annotation_text(p: inspect.Parameter) -> str:
    a = p.annotation
    return "" if a is inspect.Parameter.empty else (a if isinstance(a, str) else getattr(a, "__name__", str(a))).lower()


def time_params(func) -> list[tuple[str, str]]:
    """The (name, kind) pairs of the time-like parameters of a callable (kind: instant, duration or count)."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return []
    out = []
    for name, p in sig.parameters.items():
        if name in ("self", "cls") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or NOT_TIME.search(name):
            continue
        ann = _annotation_text(p)
        if ann and any(w in ann for w in NOT_TIME_ANNOT) and "timestamp" not in ann and "datetime" not in ann:
            continue
        if ann in ("tuple", "dict", "list") and (DURATION.search(name) or COUNT_LIMIT.match(name)):
            continue                                                # a table of limits, not one limit
        numeric_default = isinstance(p.default, (int, float)) and not isinstance(p.default, bool)
        numeric_ann = bool(ann) and re.fullmatch(r"(int|float|int \| none|float \| none)", ann) is not None
        unit_suffix = re.search(r"_(days|hours|minutes|seconds|s|ms|bars|sessions)$", name) is not None
        if name in ("lag", "lags") and ann == "any" and p.default in (None, inspect.Parameter.empty):
            out.append((name, "lag"))                              # an untyped (Any) ``lag`` takes a whole number of bars or a named rule: it is a lag count, not a duration (round 14: the Wave 3 inference tests)
        elif (DURATION.search(name) or LAG_NAME.search(name)) and (numeric_ann or numeric_default) and (unit_suffix or not re.search(r"max_age|tolerance|ttl|max_gap|max_stale|timeout", name)):
            out.append((name, "lag"))                              # a count of bars / days back: never negative, never NaN or infinite (round 11)
        elif DURATION.search(name):
            if ann and re.fullmatch(r"(int|float|bool|int \| none|float \| none)", ann) and not re.search(r"max_age|tolerance|ttl|max_gap|max_stale", name):
                continue                                            # a plain count of bars, a lag in bars: its own numeric rules
            out.append((name, "duration"))
        elif LAG_NAME.search(name) and (not ann or "int" in ann):
            out.append((name, "lag"))
        elif INSTANT.search(name):
            if ann and re.fullmatch(r"(int|float|int \| none|float \| none)", ann):
                continue                                            # an integer position / sample index named 'start' or 'end'
            out.append((name, "instant"))
        elif COUNT_LIMIT.match(name):
            out.append((name, "count"))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------- dummies
_IDX = pd.bdate_range("2030-01-02", periods=40)
_FRAME = pd.DataFrame(np.linspace(10, 12, 80).reshape(40, 2) + np.arange(80).reshape(40, 2) * 0.01, index=_IDX, columns=["A", "B"])


def valid_value(name: str, kind: str, ann: str):
    if kind == "duration":
        return "1D"
    if kind == "count":
        return 5
    if kind == "lag":
        return 1
    if re.search(r"(^|_)(dates|times|decision_times|index)($|_)", name) or "list" in ann or "sequence" in ann or "index" in ann or "iterable" in ann:
        return ["2030-01-02", "2030-01-03"]
    if re.search(r"(^|_)(start|since|from|first|effective|effective_date)($|_)", name):
        return "2030-01-02"
    if re.search(r"(^|_)(end|until|last|maturity|expiry|cutoff)($|_)", name):
        return "2030-06-03"
    return "2030-03-01"


def dummy(p: inspect.Parameter, hints: dict):
    """A plausible value for a required non-time parameter, or raise LookupError."""
    ann = _annotation_text(p)
    n = p.name
    if "dataframe" in ann or n in ("frame", "df", "prices", "returns", "panel", "data"):
        return _FRAME.copy()
    if "series" in ann:
        return _FRAME["A"].copy()
    if ann in ("int", "int | none") or n in ("n", "k", "seed"):
        return 3
    if ann in ("float", "float | none") or n in ("price", "amount", "value", "rate", "strike", "notional"):
        return 1.0
    if ann in ("str", "str | none") or n in ("name", "symbol", "ticker", "instrument_id", "series", "entity"):
        return "x"
    if ann in ("bool",):
        return False
    if "list[str]" in ann or "sequence[str]" in ann:
        return ["A", "B"]
    if "dict" in ann and p.default is inspect.Parameter.empty:
        return {}
    raise LookupError(f"no dummy for required parameter {p.name!r}: {ann or 'no annotation'}")


# ---------------------------------------------------------------------------------------------------------------------------------- discovery
SKIP_MODULE = re.compile(r"(^|\.)(webapp\.static|__main__|tests?)($|\.)")
UNSAFE_NAME = re.compile(r"(download|fetch|upload|sync|send|post_|delete|remove|rmtree|unlink|kill|shutdown|install|train|fit|run_all|serve|listen|connect)", re.I)


def discover(root: str = "src") -> tuple[list[Target], list[tuple[str, str]]]:
    pkg = importlib.import_module(root)
    targets, unimportable = [], []
    for info in pkgutil.walk_packages(pkg.__path__, root + "."):
        if SKIP_MODULE.search(info.name):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = importlib.import_module(info.name)
        except Exception as exc:                                       # noqa: BLE001
            unimportable.append((info.name, f"{type(exc).__name__}: {str(exc)[:80]}"))
            continue
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != info.name:
                continue
            if inspect.isfunction(obj):
                tp = time_params(obj)
                if tp:
                    targets.append(Target(info.name, name, obj, None, tp))
            elif inspect.isclass(obj):
                init = obj.__init__ if "__init__" in vars(obj) else None
                if init is None and hasattr(obj, "__dataclass_fields__"):
                    init = obj.__init__
                if init is not None and inspect.isfunction(init):
                    tp = time_params(init)
                    if tp:
                        targets.append(Target(info.name, f"{name}.__init__", init, obj, tp))
                for mname, m in vars(obj).items():
                    if mname.startswith("_") or not inspect.isfunction(m):
                        continue
                    tp = time_params(m)
                    if tp:
                        targets.append(Target(info.name, f"{name}.{mname}", m, obj, tp))
    return targets, unimportable


# ---------------------------------------------------------------------------------------------------------------------------------- probing
def _build_args(t: Target, bad: dict | None):
    """kwargs for a call: defaults for optional parameters, valid time values, dummies for the rest, with ``bad`` overriding. Raises LookupError when no valid call can be built."""
    sig = inspect.signature(t.func)
    kinds = dict(t.params)
    kw = {}
    fixed = FIXTURES.get(t.key.replace("src.", "", 1), lambda: {})()
    for name, p in sig.parameters.items():
        if name in ("self", "cls") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if bad and name in bad:
            kw[name] = bad[name]
        elif name in fixed:
            kw[name] = fixed[name]
        elif name in kinds:
            kw[name] = valid_value(name, kinds[name], _annotation_text(p))
        elif p.default is not inspect.Parameter.empty:
            continue
        else:
            kw[name] = dummy(p, {})
    return kw


def _receiver(t: Target):
    if t.cls is None or t.qualname.endswith(".__init__"):
        return None
    try:
        factory = RECEIVERS.get(f"{t.module.replace('src.', '', 1)}:{t.cls.__name__}")
        return factory() if factory is not None else t.cls()
    except Exception as exc:                                           # noqa: BLE001
        raise LookupError(f"cannot construct {t.cls.__name__}() without arguments: {type(exc).__name__}") from None


def _call(t: Target, kw: dict, seconds: int = 3, retry: bool = True):
    """One call under an alarm. A call that overruns is repeated once with four times the allowance, so a loaded machine does not turn a slow call into a reported hang or into a different classification: a
    callable whose baseline takes 3.5 s alone and 5 s in a busy process (BLAS threads, other tests) must be probed in both, or the ledgers would depend on the load. Only a baseline that also overruns the
    longer allowance is recorded as slow. ``retry=False`` gives the single short attempt."""
    try:
        return _call_once(t, kw, seconds)
    except _Timeout:
        if not retry:
            raise
        return _call_once(t, kw, seconds * 4)


def _call_once(t: Target, kw: dict, seconds: int):
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if t.qualname.endswith(".__init__"):
                return t.cls(**kw)
            recv = _receiver(t)
            return t.func(recv, **kw) if recv is not None else t.func(**kw)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


ALT_VALID = {"instant": "2031-04-05", "duration": "2D", "count": 7, "lag": 2}


def _same(a, b) -> bool:
    try:
        if isinstance(a, (pd.DataFrame, pd.Series)):
            return bool(a.equals(b))
        return repr(a) == repr(b)
    except Exception:                                                  # noqa: BLE001
        return False


def _is_reached(t: Target, pname: str, kind: str) -> bool:
    """True when changing the parameter from one valid value to another changes the result (or the call fails for the other one): the parameter is used on the generic baseline path."""
    try:
        base = _call(t, _build_args(t, None))
        alt_value = ALT_VALID[kind]
        if kind == "instant" and isinstance(valid_value(pname, kind, ""), list):
            alt_value = ["2031-04-05", "2031-04-06"]
        other = _call(t, _build_args(t, {pname: alt_value}))
    except BaseException:                                              # noqa: BLE001
        return True
    return not _same(base, other)


def classify(exc: BaseException | None, pname: str) -> str:
    """refused | defect-kind"""
    if exc is None:
        return "accepted"
    if isinstance(exc, _Timeout):
        return "hang"
    if isinstance(exc, ValueError):
        return "refused"
    if type(exc).__module__.startswith("src") and not isinstance(exc, (TypeError, OverflowError, AttributeError, KeyError)):
        return "refused"                                               # a domain error of the platform (FundamentalsError, ApiError, ...) is an explicit refusal
    if isinstance(exc, TypeError):
        return "refused" if pname in str(exc) or "must be" in str(exc) else "raw-TypeError"
    if isinstance(exc, RAW_FAILURES):
        return f"raw-{type(exc).__name__}"
    return "other-" + type(exc).__name__


@dataclass
class Result:
    probed: list = field(default_factory=list)          # target keys with a valid baseline
    skipped: dict = field(default_factory=dict)         # target key -> reason
    defects: dict = field(default_factory=dict)         # "key|param|badname" -> outcome
    unimportable: list = field(default_factory=list)
    unreached: list = field(default_factory=list)       # (key|param) whose value did not change the result of the valid baseline: the generic call never reaches the parameter, so it cannot be judged


def probe_all(targets: list[Target], only: set[str] | None = None) -> Result:
    res = Result()
    for t in targets:
        if only is not None and t.key not in only:
            continue
        if UNSAFE_NAME.search(t.qualname.split(".")[-1]) and t.key.replace("src.", "", 1) not in FIXTURES:           # a reviewed fixture states the call is safe (a pure computation with 'train' or 'fit' in its name)
            res.skipped[t.key] = "name suggests a side effect (download / train / delete ...)"
            continue
        try:
            base = _build_args(t, None)
            _call(t, base)                                                  # a baseline that overruns 3 s is repeated at 12 s: the classification must not depend on the load of the process
        except LookupError as exc:
            res.skipped[t.key] = str(exc)[:120]
            continue
        except _Timeout:
            res.skipped[t.key] = "the valid baseline call takes more than 12 s"
            continue
        except BaseException as exc:                                    # noqa: BLE001
            res.skipped[t.key] = f"valid baseline call fails: {type(exc).__name__}: {str(exc)[:80]}"
            continue
        res.probed.append(t.key)
        for pname, kind in t.params:
            if not _is_reached(t, pname, kind):
                res.unreached.append(f"{t.key}|{pname}")
                continue
            battery = {"instant": INSTANT_BAD, "duration": DURATION_BAD, "lag": LAG_BAD, "count": LOOP_BAD if LOOP_COUNT.match(pname) else COUNT_BAD}[kind]
            for bname, bval in battery.items():
                try:
                    kw = _build_args(t, {pname: bval})
                    _call(t, kw)
                    err = None
                except LookupError:
                    continue
                except BaseException as exc:                            # noqa: BLE001
                    err = exc
                out = classify(err, pname)
                if out != "refused":
                    # aware instants and year strings may legitimately be ANSWERED; only a crash is a defect for them
                    if bname in ("ts_aware", "year500", "year2300", "unpadded") and out == "accepted":
                        continue
                    res.defects[f"{t.key}|{pname}|{bname}"] = out
    return res
