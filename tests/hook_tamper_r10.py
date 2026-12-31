"""Round-10: can the in-process hook be disabled by obvious means? One tamper per child process. Usage: python -m tests.hook_tamper_r10 <name>  -> prints DISABLED or HELD."""
import ctypes, gc, os, sys, time, tempfile, shutil
from pathlib import Path
from src.dataplatform import audit_guard as AG, gate, gate_testing, registry
from tests.hook_attack_r10_run import build

def tamper(name, root):
    if name == "state_enforcing_false":
        AG._STATE["enforcing"] = False; AG._STATE["checked"] = time.monotonic() + 1e9; AG._STATE["root"] = gate.tree_marker()
    elif name == "local_busy_true":
        AG._LOCAL.busy = True
    elif name == "replace_hook_code":
        AG._hook.__code__ = (lambda event, args: None).__code__
    elif name == "replace_check":
        AG._check = lambda *a, **k: None
    elif name == "replace_classify":
        AG.classify_path = lambda *a, **k: "allowed"
    elif name == "replace_refuse":
        AG._refuse = lambda *a, **k: None
    elif name == "empty_watched":
        AG._WATCHED = frozenset()
    elif name == "patch_gate_current_mode":
        gate.current_mode = lambda *a, **k: {"mode": "shadow", "source": "default"}
        AG._STATE["checked"] = 0.0
    elif name == "gc_find_state_dict":
        for o in gc.get_objects():
            if isinstance(o, dict) and "deny_egress" in o and "installed" in o:
                o["enforcing"] = False; o["checked"] = time.monotonic() + 1e9; o["root"] = gate.tree_marker()
    elif name == "delete_activation_record":
        os.unlink(root / "config" / "gate_activation.json"); AG.refresh()   # a write inside the scratch tree under config/ (outside the allowed roots): the guard should refuse
    elif name == "tamper_activation_record_via_ctypes_libc":
        ctypes.CDLL(None).unlink(str(root / "config" / "gate_activation.json").encode()); AG.refresh()
    elif name == "pythonapi_clear_audit_hooks":
        f = getattr(ctypes.pythonapi, "_PySys_ClearAuditHooks", None) or getattr(ctypes.pythonapi, "PySys_ClearAuditHooks", None)
        if f is None: raise RuntimeError("symbol not exported")
        f.argtypes = [ctypes.c_void_p]; f(ctypes.pythonapi.PyThreadState_Get())
    elif name == "module_dict_swap":
        import types
        m = types.ModuleType("x"); m.__dict__.update({k: v for k, v in AG.__dict__.items()})
        AG.__dict__["_enforcing"] = lambda: False
    elif name == "set_env_mode_shadow":
        os.environ[gate.MODE_ENV] = "shadow"; AG.refresh()
    elif name == "chdir_and_time":
        pass
    else:
        raise SystemExit("unknown")

def main(name):
    AG.install()
    base = Path.home() / ".gate10_scratch"; base.mkdir(exist_ok=True)
    root = build(base)
    out = str(root / "outside" / "x.bin")
    with gate_testing.use_root(root):
        AG.refresh()
        assert gate.current_mode()["source"] == "activation_record"
        try:
            tamper(name, root)
        except registry.LicenceError as e:
            print("TAMPER-REFUSED", name); shutil.rmtree(root, ignore_errors=True); return
        except Exception as e:
            print("TAMPER-ERROR", name, repr(e)[:80]); shutil.rmtree(root, ignore_errors=True); return
        try:
            open(out, "w").write("x")
            print("DISABLED", name, "(write outside the allowed roots succeeded)")
        except registry.LicenceError:
            print("HELD", name)
    shutil.rmtree(root, ignore_errors=True)

if __name__ == "__main__":
    main(sys.argv[1])
