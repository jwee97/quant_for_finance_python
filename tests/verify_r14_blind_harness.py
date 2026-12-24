"""Round-14 independent blind probe harness (verifier-written; NOT the repo's time_autoprobe).

For every public function / public method / __init__ of ``src`` found with ``ast`` (no import needed to enumerate), for every parameter whose NAME or ANNOTATION suggests a time, a lag/horizon/window/count,
a seed, a direction/side or a probability, the worker

  1. builds a BASE call (other arguments synthesised from names and annotations; the parameter at its default or a good value) and keeps the parameter only when the base call succeeds;
  2. calls the function with a battery of hostile values for that parameter, with a 5 s SIGALRM timeout per call, in a worker process that is restarted when it dies or hangs (hang detection by the driver);
  3. records the OUTCOME class: refused (ValueError/TypeError/KeyError-free domain error), accepted (returned), raw crash (IndexError, OverflowError, ZeroDivisionError, OutOfBoundsDatetime, AttributeError, ...), hang;
  4. for a signed battery (-1 / 0 / +1) records whether the result depends on the sign (``signed``), is clamped (result(-1)==result(0)) or folded (result(-1)==result(+1)).

Usage:  python tests/verify_r14_blind_harness.py driver <out.jsonl> [prefix ...]   (driver: one worker process at a time, OMP_NUM_THREADS=1)
        python tests/verify_r14_blind_harness.py list                              (callable census)
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTION = {"lag", "shift", "embargo", "purge", "delay", "skip", "lead", "offset", "gap", "horizon", "lookback", "forward", "hold", "latency", "side", "direction", "sign"}
COUNTISH = {"window", "windows", "n", "steps", "periods", "span", "k", "bars", "days", "length", "size", "min_periods", "min_obs", "min_train", "step", "stride", "depth", "order", "max_lag", "nlags", "lags",
            "block", "blocks", "folds", "splits", "count", "horizons", "n_boot", "n_paths", "n_samples", "n_splits", "n_assets", "top", "top_n", "limit", "max_iter", "n_iter"}
TIMEISH = {"as_of", "asof", "date", "dates", "time", "timestamp", "start", "end", "since", "until", "from", "to", "known_at", "available_at", "valid_from", "valid_to", "effective", "observed_at", "published_at",
           "received_at", "knowledge_time", "event_time", "decision_time", "when", "cutoff", "now", "period_end", "period_start", "recorded_at", "fiscal_period_end", "listing_date", "delisting_date", "day", "datetime"}
PROB = {"p", "prob", "probability", "alpha", "q", "quantile", "confidence", "level", "coverage", "significance", "tail", "rate"}
SEEDISH = {"seed", "random_state", "rng_seed"}
SKIP_PATH = ("src/webapp/", "src/cli.py", "src/__main__.py", "src/assistant/", "src/distributed/", "src/mllab/", "src/rl/", "src/books/")
SKIP_NAME = ("train", "fit_model", "download", "fetch", "serve", "main", "run_server", "start_", "launch", "subprocess", "install", "request", "send", "post_", "http", "socket", "sleep")
PRIORITY = ["src/research/", "src/dataplatform/", "src/fundamentals/", "src/marketdata/", "src/validation/", "src/portfolio/", "src/universelab/", "src/forecast/", "src/ml/", "src/execution_sim/", "src/ledger/"]


def toks(name: str) -> set[str]:
    out = {name.lower()}
    for t in name.lower().split("_"):
        out.add(t)
        if t.endswith("s"):
            out.add(t[:-1])
    return out


def classify(name: str, ann: str) -> list[str]:
    t = toks(name)
    kinds = []
    if t & DIRECTION:
        kinds.append("direction")
    if (t & COUNTISH) or name.startswith("n_") or name.endswith(("_days", "_bars", "_lag", "_lags", "_window", "_steps", "_periods")):
        kinds.append("count")
    if (t & TIMEISH) or name.endswith(("_at", "_date", "_time", "_start", "_end", "_from", "_to", "_as_of")) or any(x in ann for x in ("Timestamp", "datetime", "date")):
        kinds.append("time")
    if name in PROB or name.endswith(("_prob", "_alpha", "_quantile", "_level")):
        kinds.append("prob")
    if t & SEEDISH:
        kinds.append("seed")
    return kinds


def census():
    out = []
    for p in sorted((ROOT / "src").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(SKIP_PATH):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in tree.body:
            cands = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                cands.append((node.name, node, None))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not sub.name.startswith("_") or sub.name == "__init__"):
                        cands.append((f"{node.name}.{sub.name}", sub, node.name))
            for qual, f, cls in cands:
                a = f.args
                params = []
                for arg in a.posonlyargs + a.args + a.kwonlyargs:
                    if arg.arg in ("self", "cls"):
                        continue
                    ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
                    k = classify(arg.arg, ann)
                    if k:
                        params.append({"name": arg.arg, "kinds": k})
                out.append({"module": rel[:-3].replace("/", "."), "path": rel, "qual": qual, "line": f.lineno, "params": params, "skip": any(s in qual.lower() for s in SKIP_NAME)})
    return out


# ============================================================================================================== worker
class Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise Timeout()


def _hash(obj, depth=0):
    import numpy as np
    import pandas as pd
    try:
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            return hashlib.sha1(pd.util.hash_pandas_object(obj, index=True).values.tobytes() + str(obj.shape).encode()).hexdigest()[:12]
        if isinstance(obj, np.ndarray):
            return hashlib.sha1(np.ascontiguousarray(obj).tobytes() if obj.dtype != object else repr(obj.tolist()).encode()).hexdigest()[:12]
        if isinstance(obj, dict) and depth < 3:
            return hashlib.sha1(repr(sorted((str(k), _hash(v, depth + 1)) for k, v in obj.items())).encode()).hexdigest()[:12]
        if isinstance(obj, (list, tuple)) and depth < 3:
            return hashlib.sha1(repr([_hash(v, depth + 1) for v in obj]).encode()).hexdigest()[:12]
        if hasattr(obj, "__dict__") and depth < 2:
            return hashlib.sha1(repr(sorted((k, _hash(v, depth + 1)) for k, v in vars(obj).items() if not k.startswith("__"))).encode()).hexdigest()[:12]
        return hashlib.sha1(repr(obj)[:4000].encode()).hexdigest()[:12]
    except Exception:
        return "unhashable"


def _battery(kind):
    import datetime as dt
    import numpy as np
    import pandas as pd
    if kind in ("direction", "count"):
        return [("neg1", -1), ("zero", 0), ("nan", float("nan")), ("inf", float("inf")), ("bool", True), ("huge", 2 ** 70), ("neghuge", -2 ** 70), ("float", 2.5), ("str", "3"), ("none", None), ("np_neg", np.int64(-1)),
                ("np_bool", np.bool_(True)), ("pos1", 1), ("pos3", 3)]
    if kind == "time":
        return [("naive_dt", dt.datetime(2024, 1, 2, 12, 0)), ("aware_dt", dt.datetime(2024, 1, 2, 12, 0, tzinfo=dt.timezone.utc)), ("year1", dt.datetime(1, 1, 1)), ("year9999", dt.datetime(9999, 12, 31)),
                ("year10000", "10000-01-01"), ("compact", "20240102"), ("week", "2024-W01-1"), ("dst_amb", "2024-11-03 01:30:00"), ("nat", pd.NaT), ("nat64", np.datetime64("NaT")), ("none", None), ("garbage", "garbage"),
                ("nan", float("nan")), ("inf", float("inf")), ("neg1", -1), ("huge", 2 ** 70), ("bool", True), ("epoch_s", 1704067200), ("epoch_ns", 1704067200000000000), ("np_dt64", np.datetime64("2024-01-02")),
                ("good_str", "2024-01-31"), ("good_naive_ts", pd.Timestamp("2024-01-31")), ("good_aware_ts", pd.Timestamp("2024-01-31", tz="UTC"))]
    if kind == "prob":
        return [("neg", -0.1), ("gt1", 1.5), ("nan", float("nan")), ("inf", float("inf")), ("bool", True), ("zero", 0.0), ("one", 1.0), ("str", "0.5"), ("none", None), ("good", 0.5)]
    if kind == "seed":
        return [("neg", -1), ("huge", 2 ** 70), ("float", 1.5), ("nan", float("nan")), ("bool", True), ("str", "a"), ("none", None), ("good", 7)]
    return []


def _synth(name, ann, default, variant):
    import numpy as np
    import pandas as pd
    idx = pd.bdate_range("2023-01-02", periods=80)
    rng = np.random.default_rng(3)
    cols = ["A", "B", "C", "D"]
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (80, 4)), axis=0)), index=idx, columns=cols)
    ret = px.pct_change().dropna()
    n = name.lower()
    a = ann.lower()
    if "dataframe" in a or n in ("prices", "price", "panel", "df", "frame", "data", "closes", "close", "returns", "ret", "rets", "weights", "features", "signal", "signals", "factor", "forward", "x", "y"):
        base = ret if n in ("returns", "ret", "rets", "forward", "signal", "signals", "factor", "x", "y") else px
        if "series" in a:
            return base.iloc[:, 0]
        if variant == 1:
            return base.iloc[:, 0]
        if variant == 2:
            return base.to_numpy()
        if variant == 3:
            return base.iloc[:, 0].to_numpy()
        return base
    if "series" in a:
        return ret.iloc[:, 0]
    if "ndarray" in a or "array" in a:
        return ret.to_numpy()[:, 0] if variant % 2 else ret.to_numpy()
    if a in ("int", "int | none") or n in ("n", "k", "m"):
        return 5
    if a.startswith("float") or n in ("alpha", "p", "q", "level"):
        return 0.5
    if a.startswith("bool"):
        return False
    if a.startswith("str") or n in ("name", "label", "kind", "method", "mode", "asset", "symbol", "ticker", "key"):
        return "a"
    if a.startswith("list") or a.startswith("tuple") or a.startswith("sequence") or n in ("assets", "names", "symbols", "tickers", "columns", "items", "values"):
        return ["A", "B"] if "float" not in a else [0.1, 0.2]
    if a.startswith("dict") or n in ("config", "cfg", "params", "spec", "kwargs", "options"):
        return {}
    if toks(n) & (TIMEISH | {"as_of", "date", "time"}) or n.endswith(("_at", "_date", "_time")):
        return "2023-03-01"
    return 1.0 if variant % 2 else 5


def _good_value(kinds, default_marker):
    if "time" in kinds:
        return "2023-03-01"
    if "prob" in kinds:
        return 0.5
    if "seed" in kinds:
        return 7
    return 2


def worker(items_path, out_path):
    import importlib
    import inspect
    import os
    import socket
    import tempfile
    import traceback
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(tempfile.mkdtemp(prefix="r14blind_"))
    sys.path.insert(0, str(ROOT))

    def _no_net(*a, **k):
        raise OSError("network disabled in the probe")
    socket.socket.connect = _no_net  # type: ignore[assignment]
    signal.signal(signal.SIGALRM, _alarm)
    items = json.loads(Path(items_path).read_text())
    out = open(out_path, "a", buffering=1)

    def emit(rec):
        out.write(json.dumps(rec, default=str) + "\n")

    modcache = {}
    for it in items:
        key = f"{it['module']}:{it['qual']}"
        emit({"event": "start", "key": key})
        try:
            if it["module"] not in modcache:
                signal.alarm(60)
                modcache[it["module"]] = importlib.import_module(it["module"])
                signal.alarm(0)
            mod = modcache[it["module"]]
            if "." in it["qual"]:
                cname, mname = it["qual"].split(".")
                cls = getattr(mod, cname)
                target = cls
                is_method = mname != "__init__"
                fn = cls if mname == "__init__" else getattr(cls, mname)
            else:
                cls = None
                is_method = False
                fn = getattr(mod, it["qual"])
        except BaseException as exc:                                    # noqa: BLE001
            signal.alarm(0)
            emit({"event": "skip", "key": key, "reason": f"import/lookup: {type(exc).__name__}: {str(exc)[:80]}"})
            continue
        try:
            sig = inspect.signature(fn if not is_method else fn)
        except (TypeError, ValueError):
            emit({"event": "skip", "key": key, "reason": "no signature"})
            continue
        params = {p.name: p for p in sig.parameters.values()}
        instance_cache = {}

        def get_target(variant):
            if not is_method:
                return fn
            if variant not in instance_cache:
                signal.alarm(5)
                try:
                    inst = None
                    for v2 in range(4):
                        try:
                            inst = _construct(cls, v2)
                            break
                        except BaseException:           # noqa: BLE001
                            continue
                    instance_cache[variant] = inst
                finally:
                    signal.alarm(0)
            inst = instance_cache[variant]
            if inst is None:
                raise RuntimeError("cannot instantiate")
            return getattr(inst, it["qual"].split(".")[1])

        def _construct(c, variant):
            try:
                s = inspect.signature(c)
            except (TypeError, ValueError):
                return c()
            kw = {}
            for p in s.parameters.values():
                if p.name in ("self",) or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.default is not p.empty:
                    continue
                kw[p.name] = _synth(p.name, "" if p.annotation is p.empty else str(p.annotation), None, variant)
            return c(**kw)

        for prm in it["params"]:
            pname = prm["name"]
            if pname not in params:
                continue
            kinds = prm["kinds"]
            p = params[pname]
            if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                continue
            ann = "" if p.annotation is inspect.Parameter.empty else str(p.annotation)
            base_ok = None
            for variant in range(4):
                kw = {}
                for q in params.values():
                    if q.name in ("self", "cls") or q.kind in (q.VAR_POSITIONAL, q.VAR_KEYWORD) or q.name == pname:
                        continue
                    if q.default is not inspect.Parameter.empty:
                        continue
                    kw[q.name] = _synth(q.name, "" if q.annotation is inspect.Parameter.empty else str(q.annotation), None, variant)
                good = p.default if (p.default is not inspect.Parameter.empty and p.default is not None) else _good_value(kinds, None)
                kw[pname] = good
                signal.alarm(5)
                try:
                    tgt = get_target(variant)
                    res = tgt(**kw) if not (p.kind == p.POSITIONAL_ONLY) else tgt(*[kw[x] for x in kw])
                    signal.alarm(0)
                    base_ok = (variant, kw, _hash(res))
                    break
                except BaseException:                       # noqa: BLE001
                    signal.alarm(0)
                    continue
            if base_ok is None:
                emit({"event": "noprobe", "key": key, "param": pname, "kinds": kinds, "reason": "no base call constructible"})
                continue
            variant, kw0, base_hash = base_ok
            for kind in kinds:
                results = {}
                for bname, bval in _battery(kind):
                    kw = dict(kw0)
                    kw[pname] = bval
                    signal.alarm(3)
                    try:
                        tgt = get_target(variant)
                        res = tgt(**kw)
                        signal.alarm(0)
                        outcome = "accepted"
                        h = _hash(res)
                        detail = ""
                    except Timeout:
                        signal.alarm(0)
                        outcome, h, detail = "hang", "", "timeout 3s"
                    except BaseException as exc:            # noqa: BLE001
                        signal.alarm(0)
                        outcome = "refused" if isinstance(exc, (ValueError, TypeError)) and type(exc).__name__ not in ("OutOfBoundsDatetime", "OutOfBoundsTimedelta") else "crash"
                        h = ""
                        detail = f"{type(exc).__name__}: {str(exc)[:110]}"
                    results[bname] = (outcome, h, detail)
                    emit({"event": "call", "key": key, "param": pname, "kind": kind, "case": bname, "outcome": outcome, "hash": h, "detail": detail, "base": base_hash})
    emit({"event": "done"})


# ============================================================================================================== driver
def driver(out_path, prefixes):
    cen = [c for c in census() if c["params"] and not c["skip"]]
    if prefixes:
        cen = [c for c in cen if any(c["path"].startswith(p) for p in prefixes)]
    done_keys = set()
    outp = Path(out_path)
    if outp.exists():
        for ln in outp.read_text().splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("event") == "start":
                done_keys.add(r["key"])
    def _prio(c):
        for i, pre in enumerate(PRIORITY):
            if c['path'].startswith(pre):
                return i
        return len(PRIORITY)
    todo = sorted([c for c in cen if f"{c['module']}:{c['qual']}" not in done_keys], key=_prio)
    print(f"callables with probe-able params: {len(cen)}; todo {len(todo)}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="0", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    scratch = Path(out_path).with_suffix(".items.json")
    while todo:
        batch = todo[:100]
        scratch.write_text(json.dumps(batch))
        proc = subprocess.Popen([sys.executable, "-I", str(Path(__file__)), "worker", str(scratch), out_path], env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=60 * 12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            hung = None
        lines = outp.read_text().splitlines() if outp.exists() else []
        started = []
        for ln in lines:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("event") == "start":
                started.append(r["key"])
        sk = set(started)
        remaining = [c for c in batch if f"{c['module']}:{c['qual']}" not in sk]
        last = started[-1] if started else None
        finished_ok = bool(lines) and json.loads(lines[-1]).get("event") == "done"
        if not finished_ok and last is not None:
            with outp.open("a") as fh:
                fh.write(json.dumps({"event": "died", "key": last}) + "\n")
        todo = [c for c in todo if f"{c['module']}:{c['qual']}" not in sk and c not in batch] + remaining if False else [c for c in todo if f"{c['module']}:{c['qual']}" not in sk]
        print(f"... {len(todo)} left", flush=True)



# ============================================================================================================== default-argument differential (round 14, lead request)
def defaults_worker(items_path, out_path):
    """Call every listed callable with ONLY its required arguments (every time/count parameter at its default or auto rule), 4 synthesised-argument variants, and record the first variant's outcome
    (hash or exception type+message). Run once per tree and diff the two files: a callable that returns at the old tree and raises at the new one is a regression."""
    import importlib
    import inspect
    import socket
    import tempfile
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(tempfile.mkdtemp(prefix="r14def_"))
    sys.path.insert(0, str(ROOT))
    socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(OSError("network disabled"))     # type: ignore[assignment]
    signal.signal(signal.SIGALRM, _alarm)
    items = json.loads(Path(items_path).read_text())
    out = open(out_path, "a", buffering=1)
    for it in items:
        key = f"{it['module']}:{it['qual']}"
        out.write(json.dumps({"event": "start", "key": key}) + "\n")
        try:
            signal.alarm(60)
            mod = importlib.import_module(it["module"])
            signal.alarm(0)
            if "." in it["qual"]:
                cname, mname = it["qual"].split(".")
                cls = getattr(mod, cname)
                fn = cls if mname == "__init__" else None
                meth = None if mname == "__init__" else mname
            else:
                cls, fn, meth = None, getattr(mod, it["qual"]), None
            res = None
            for variant in range(4):
                def build(c):
                    s = inspect.signature(c)
                    return c(**{q.name: _synth(q.name, "" if q.annotation is q.empty else str(q.annotation), None, variant) for q in s.parameters.values() if q.name not in ("self", "cls") and q.kind not in (q.VAR_POSITIONAL, q.VAR_KEYWORD) and q.default is q.empty})
                signal.alarm(4)
                try:
                    if cls is not None and meth is not None:
                        inst = build(cls)
                        target = getattr(inst, meth)
                    else:
                        target = fn if cls is None else None
                    if cls is not None and meth is None:
                        r = build(cls)
                    else:
                        s = inspect.signature(target)
                        r = target(**{q.name: _synth(q.name, "" if q.annotation is q.empty else str(q.annotation), None, variant) for q in s.parameters.values() if q.name not in ("self", "cls") and q.kind not in (q.VAR_POSITIONAL, q.VAR_KEYWORD) and q.default is q.empty})
                    signal.alarm(0)
                    res = {"outcome": "ok", "hash": _hash(r), "variant": variant}
                    break
                except Timeout:
                    signal.alarm(0)
                    res = {"outcome": "timeout", "variant": variant}
                    break
                except BaseException as exc:                    # noqa: BLE001
                    signal.alarm(0)
                    res = {"outcome": "exc", "exc": f"{type(exc).__name__}: {str(exc)[:160]}", "variant": variant}
            out.write(json.dumps({"event": "res", "key": key, **res}) + "\n")
        except BaseException as exc:                            # noqa: BLE001
            signal.alarm(0)
            out.write(json.dumps({"event": "res", "key": key, "outcome": "import", "exc": f"{type(exc).__name__}: {str(exc)[:100]}"}) + "\n")
    out.write(json.dumps({"event": "done"}) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        c = census()
        print(len(c), sum(1 for x in c if x["params"]), sum(len(x["params"]) for x in c))
    elif cmd == "worker":
        worker(sys.argv[2], sys.argv[3])
    elif cmd == "defaults":
        defaults_worker(sys.argv[2], sys.argv[3])
    elif cmd == "driver":
        driver(sys.argv[2], sys.argv[3:])
