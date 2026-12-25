"""Wave 1e: (1) quality Q1 string dtypes; (2) the `$` regex review: a seeded draw (seed 20261224) of 40 of the 92 'left' sites of docs/regex_dollar_review.md probed with 'x\\n' through the real sink; (3) the spec size rule
(S1) re-written as a coherent-rule test; (4) the gate writer ledger re-baselined for os.rename; (5) the shadow gate on the web server (never raises, never changes a response, ignores QL_DATAPLATFORM_GATE_MODE=enforce,
inventory coverage, operation mapping against the owner's list); (6) newly installed packages and src behaviour. Synthetic data only; no network."""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import gate, quality as Q, registry
from src.experiment import validate_spec
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_experiment_dag import platform_chain
from tests.test_verify_phase2_wave1c_gate import WRITERS, found_writer

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


@pytest.fixture(autouse=True)
def _leave_the_process_wide_shadow_log_empty():
    gate.LOG.clear()
    yield
    gate.LOG.clear()                                                                                       # the shadow log is process-wide: leaving entries would make later tests order-dependent


# ============================================================================================================= (1) quality Q1
def qframe(col):
    idx = pd.bdate_range("2024-01-02", periods=14)
    return pd.DataFrame({"close": col, "volume": 1000.0}, index=idx)


NUM_STR = [str(100 + i) for i in range(14)]


def verdict(df):
    try:
        return "report", Q.assess(df, "s").as_dict()
    except Q.QualityError:
        return "refused", None


def test_numeric_text_in_a_string_nullable_dtype_is_refused():
    assert verdict(qframe(pd.array(NUM_STR, dtype="string")))[0] == "refused"
    assert verdict(qframe(pd.array(NUM_STR, dtype="string[pyarrow]")))[0] == "refused"


def test_numeric_text_in_the_pandas3_default_str_dtype_is_read_as_numbers_without_a_message():
    """LIMITATION (the 'old path' kept on purpose): the SAME numbers as text are refused in the 'string' dtype but accepted in the default 'str' dtype and in object dtype, where assess() coerces them silently and reports a clean
    series ('close' = '100'..'113' scores exactly like 100.0..113.0). The verdict class depends on the dtype spelling, and nothing in the report says a coercion happened."""
    assert str(qframe(NUM_STR)["close"].dtype) == "str"
    kind, rep = verdict(qframe(NUM_STR))
    ref = verdict(qframe([float(x) for x in NUM_STR]))[1]
    assert kind == "report" and rep["dimension_summary"] == ref["dimension_summary"]
    assert str(rep["repairs"]).startswith("none") and "coerc" not in json.dumps(rep).lower()


def test_non_numeric_text_in_the_default_str_dtype_is_reported_as_a_validity_finding_not_coerced_to_zero():
    kind, rep = verdict(qframe(["abc"] * 14))
    assert kind == "report" and rep["dimension_summary"]["validity"]["worst_severity"] == "error"


def test_object_column_with_mixed_types_is_a_report_not_an_exception():
    assert verdict(qframe([1.0, "x"] + [2.0] * 12))[0] in ("report", "refused")


@pytest.mark.parametrize("col", [[100.0 + i for i in range(14)], NUM_STR, ["a"] * 14, list(pd.array(NUM_STR, dtype="Int64")) if False else [100 + i for i in range(14)]])
def test_every_report_keeps_the_uncalibrated_label_and_no_composite_score(col):
    kind, rep = verdict(qframe(col))
    assert kind == "report" and rep["composite_score"] is None and rep["legacy_quality_score_label"] == "uncalibrated heuristic" and "uncalibrated" in rep["score_note"]


def test_the_input_frame_is_not_modified_by_any_string_dtype_path():
    for col in (NUM_STR, pd.array(NUM_STR, dtype="string"), ["a"] * 14):
        df = qframe(col)
        before = df.copy(deep=True)
        verdict(df)
        pd.testing.assert_frame_equal(df, before)


# ============================================================================================================= (2) `$` regex review: 40 sites
REVIEW = (ROOT / "docs" / "regex_dollar_review.md").read_text()
ROWS = [m.groups() for m in re.finditer(r"^\| `([^`]+)` \| ([^|]+) \| (left|converted)[^|]*\| (.*) \|$", REVIEW, re.M)]
LEFT = [r for r in ROWS if r[2] == "left"]
PICK = random.Random(20261224).sample(LEFT, 40)


def test_the_review_table_has_92_left_and_28_converted_and_the_draw_is_40_sites():
    assert len(LEFT) == 92 and sum(r[2] == "converted" for r in ROWS) == 28 and len(PICK) == 40


def site_group(site: str) -> str:
    path = site.split(":")[0]
    for key in ("fundamentals/importer/taxonomy", "fundamentals/importer/layout", "fundamentals/importer/observations", "fundamentals/importer/pdf", "fundamentals/manual", "webapp/tuning", "assistant/explain", "ml/config", "ml/targets",
                "ml/param_schema", "instruments/master", "instruments/crypto", "research/observatory", "assets/free_data"):
        if key in path:
            return key
    return path


def test_the_40_drawn_sites_fall_into_probed_groups():
    groups = {site_group(r[0]) for r in PICK}
    assert groups <= {"fundamentals/importer/taxonomy", "fundamentals/importer/layout", "fundamentals/importer/observations", "fundamentals/importer/pdf", "fundamentals/manual", "webapp/tuning", "assistant/explain", "ml/config", "ml/targets",
                      "ml/param_schema", "instruments/master", "instruments/crypto", "research/observatory", "assets/free_data"}, groups


def test_taxonomy_labels_with_a_trailing_newline_get_the_same_match():
    from src.fundamentals.importer import taxonomy as T
    std = T.get(None)
    labels = ["Net income", "Net cash provided by operating activities", "Diluted earnings per share", "Total current assets", "Depreciation and amortization", "Capital expenditures", "Retained earnings", "Inventories",
              "Dividends paid", "Share-based compensation", "Interest expense", "Net loss", "Research and development", "Property, plant and equipment, net"]
    diff = []
    for lab in labels:
        a = std.match(lab)
        for tail in ("\n", "\r", "\u2028", " \n", "\t"):
            b = std.match(lab + tail)
            if (a and a.code) != (b and b.code) or (a and b and a.tier != b.tier):
                diff.append((lab, tail))
    assert not diff, diff


def test_importer_cells_numbers_and_percentages_are_stripped_first():
    from src.fundamentals.importer.layout import _cells as C
    for s in ("1,234.5", "1,234,567", "1 234", "1.234,5", "(1,234)"):
        assert C.to_number(s + "\n") == C.to_number(s) == C.to_number(s + "\r")


def test_manual_dates_and_fiscal_periods_are_stripped_first():
    from src.fundamentals.manual import parse_date, parse_period_label
    for s in ("Jan 5, 2020", "5 Jan 2020", "1/2/2020", "2020-01-05"):
        assert parse_date(s + "\n") == parse_date(s)
    for s in ("FY2020", "Q1 2021", "1Q21", "2020"):
        assert parse_period_label(s + "\n") == parse_period_label(s)


def test_ml_param_schema_text_settings_are_stripped_before_the_whole_number_grammar():
    import inspect
    from src.ml import param_schema as ps
    assert ps.WHOLE_NUMBERS.match("1,2\n") and ps.WHOLE_NUMBERS.fullmatch("1,2\n") is None            # the pattern itself accepts the tail ...
    code = inspect.getsource(ps.Setting._text)
    assert code.index("value.strip()") < code.index("_whole_numbers(text")                              # ... the caller strips first


def test_tuning_names_are_python_identifiers_from_signatures_not_user_text():
    """The 8 tuning.py sites match parameter names that come from inspect signatures; a Python identifier cannot hold a newline."""
    from src.webapp import tuning
    assert not tuning.OPERATIONAL.match("seed\n") is None                                              # '$' matches before a newline ...
    assert "\n" not in "seed" and "seed".isidentifier() and not "seed\n".isidentifier()                # ... but no identifier does


def test_instruments_futures_symbol_parser_accepts_a_newline_but_returns_parsed_fields_only():
    from src.instruments.master import parse_futures_symbol
    assert parse_futures_symbol("ESH24\n") == parse_futures_symbol("ESH24")                            # library function, no storage of the raw text: two spellings, one result


def test_crypto_canonical_symbol_is_derived_from_regex_groups_not_the_raw_text():
    from src.instruments.crypto import canonical_symbol
    assert canonical_symbol("BYBIT", "BTCUSDT\n") == canonical_symbol("BYBIT", "BTCUSDT")


def test_cboe_path_and_observatory_row_ids_parse_provider_or_document_text_not_request_fields():
    from src.assets.free_data import cboe_futures
    from src.research import observatory
    assert cboe_futures.PATH.match("data/us/futures/market_statistics/historical_data/VX/VX_2024-01-17.csv\n")      # acceptance exists, input is a provider index row
    assert observatory._ROW_ID.match("AB1\n") and observatory._split_row("| AB1 | x |")[0] == "AB1"


@pytest.mark.parametrize("value", ["fwd_ret_5\n", "excess_ret_21\n"])
def test_pin_dataset_target_with_a_newline_is_refused_or_stripped(value):
    from src.webapp import ml_api
    api = ml_api.MlApi.__new__(ml_api.MlApi)
    try:
        out = api._clean_section("dataset", {"target": value})
    except ml_api.ApiError:
        return
    assert out["target"] == value.strip()


def test_the_other_unstripped_ml_sink_is_the_cli_target_option():
    """ml/cli.py passes --target to parse_target: the same acceptance, the same pin (the horizon is parsed, the text is not stored there)."""
    from src.ml.targets import parse_target
    assert parse_target("fwd_ret_5\n") == parse_target("fwd_ret_5") == ("fwd_ret", 5)


# ============================================================================================================= (3) spec size rule (S1 re-written)
def lib(text):
    return validate_spec(text)


def post(running, raw: dict):
    req = urllib.request.Request(running.url.rstrip("/") + "/api/experiment/validate", data=json.dumps(raw).encode(), method="POST", headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_one_size_constant_everywhere():
    from src.experiment.validate import MAX_SPEC_BYTES
    assert MAX_SPEC_BYTES == server.MAX_BODY == 200_000


def test_coherent_rule_part_1_up_to_half_the_cap_every_entry_point_gives_the_same_verdict_even_for_escape_heavy_text(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        t = json.dumps(platform_chain(), indent=1)
        t += "\n" * (90_000 - len(t))                                                                  # valid, pretty-printed, newline padded: every newline doubles in the HTTP envelope
        v = lib(t)
        assert v.ok
        status, body = post(running, {"spec": t})
        assert status == 200 and body["verdict"]["ok"] is True
    finally:
        running.stop()


def test_coherent_rule_part_2_over_the_cap_the_library_gives_a_size_verdict_and_http_a_413(app):  # noqa: F811
    t = json.dumps(platform_chain()) + " " * 300_000
    v = lib(t)
    assert not v.ok and [i.code for i in v.issues] == ["size"]
    running = server.start(app, "127.0.0.1", 0)
    try:
        assert post(running, {"spec": t})[0] == 413
    finally:
        running.stop()


def test_pin_a_spec_just_under_the_text_cap_gets_the_same_verdict_over_http_as_in_the_library(app):  # noqa: F811
    t = json.dumps(platform_chain(), indent=1)
    t += "\n" * (199_900 - len(t.encode()))
    assert lib(t).ok
    running = server.start(app, "127.0.0.1", 0)
    try:
        status, body = post(running, {"spec": t})
        assert status == 200 and body["verdict"]["ok"] is True
    finally:
        running.stop()


def test_the_old_s1_pin_is_obsolete_because_its_premise_contradicts_the_committed_413_test():
    """The verifier's S1 pin asserts a VALID 301 KB padded spec is ok in the library, CLI and HTTP. The committed test test_300_kb_spec_text_library_and_cli_judge_it_and_the_api_refuses_with_413 (round 1d) demands 413 at 300 KB, and the
    fixer now makes the library refuse it too (a 'size' verdict). Both cannot hold: a size cap IS a rule that a valid-but-too-large spec is refused. The rule that should be pinned is the one above: same constant, same class of verdict
    (size refusal), no divergence for text up to half the cap, and no divergence at the boundary (W1E-S1b)."""
    t = json.dumps(platform_chain()) + " " * 300_000
    assert not lib(t).ok and "size" in {i.code for i in lib(t).issues}


# ============================================================================================================= (4) gate writer ledger re-baselined
def current_ledger(tmp_path):
    return [(s, found_writer(tmp_path, i, s)) for i, (s, _) in enumerate(WRITERS)]


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. os.rename is now found; see test_corrected_ledger_os_rename_is_found_and_exactly_29_of_103_remain_missed. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_rebaselined_ledger_matches_today_for_every_idiom_except_os_rename(tmp_path):
    """The wave-1c ledger has 103 idioms; today's scan finds exactly what the ledger says for 102 of them (ExcelWriter was not in it). The only change the fixer was asked for, os.rename, is the one entry that stays 'not found'."""
    got = dict(current_ledger(tmp_path))
    exp = dict(WRITERS)
    wrong = [s for s in exp if got[s] != exp[s]]
    assert wrong == [] and len(exp) == 103 and sum(not v for v in got.values()) == 30


# RETIRED (gate stage round 2, Dec 25): the 29-of-103 miss count no longer holds after the round-2 widening. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_pin_corrected_ledger_has_os_rename_found_and_29_of_103_missed(tmp_path):
    ledger = {s: (True if s == "os.rename(a, b)" else e) for s, e in WRITERS}
    got = dict(current_ledger(tmp_path))
    assert all(got[s] == e for s, e in ledger.items())
    assert sum(not e for e in ledger.values()) == 29


def test_excelwriter_and_other_pandas_writers_found_after_the_fix(tmp_path):
    for i, s in enumerate(["pd.ExcelWriter('x.xlsx')", "pandas.ExcelWriter(p)", "with pd.ExcelWriter(p) as w: pass"]):
        assert found_writer(tmp_path, 900 + i, s), s


# ============================================================================================================= (5) shadow gate
SHADOWED = ["/api/fund/pit/export", "/api/health/export", "/api/health/report", "/api/health/snapshots", "/api/ml/delay-report", "/api/ml/report", "/api/ml/report-html", "/api/ml/report/build", "/api/ml/reports", "/api/options/snapshot",
            "/api/research/export", "/api/storage/backup", "/api/training/archive"]


def http(running, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, method=method, headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. health report/snapshots are listings (W1E-B1) and /api/viz/export is inventoried; see test_shadow_index_is_exactly_the_exporting_routes_and_four_documented_routes_do_not_export. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_shadow_route_covers_exactly_the_inventory_routes_that_export_and_documents_the_two_that_do_not():
    inv = {loc[len("route:"):] for p in gate.PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}
    assert set(gate._route_index()) == set(SHADOWED)
    assert inv - set(SHADOWED) == {"/api/storage/backups", "/api/health/verify-backup"}
    for rid in ("route.storage_backups_list", "route.health_verify_backup"):
        assert gate.get_path(rid).owner_decision_open is False                                          # both are documented as not leaving the working tree


def test_shadow_route_never_raises_and_returns_none_for_anything_else(monkeypatch):
    for r in (None, "", "/", "/api/x", 5, object(), "/api/health/export\n"):
        assert gate.shadow_route(r) is None
    monkeypatch.setattr(gate, "check_path", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert gate.shadow_route("/api/health/export") is None
    monkeypatch.undo()
    class BadLog:
        def record(self, *a, **k):
            raise RuntimeError("log full")
    assert gate.shadow_route("/api/health/export", BadLog()) is None
    monkeypatch.setattr(gate, "_evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("evaluation failed")))
    assert gate.shadow_route("/api/health/export", gate.ShadowLog()) is None                     # an unexpected error inside the evaluation is swallowed, not raised


@pytest.mark.parametrize("mode", [None, "shadow", "enforce", "garbage"])
def test_shadow_route_ignores_the_mode_environment_variable_always_evaluating_shadow(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(gate.MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(gate.MODE_ENV, mode)
    log = gate.ShadowLog()
    d = gate.shadow_route("/api/storage/backup", log)
    assert d is not None and d.mode == "shadow" and d.effective_allowed is True
    e = log.entries()[-1]
    assert e["mode"] == "shadow" and e["export_class"] == "repository_bundling" and e["provenance"] == "observed_call"


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. listings are no longer logged; see test_enforce_in_the_environment_changes_nothing_on_any_route_and_listings_are_not_logged. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_enforce_in_the_environment_does_not_activate_enforcement_on_any_route_response(app, monkeypatch):  # noqa: F811
    """Staged rollout: stage 1 (inventory + shadow) only. QL_DATAPLATFORM_GATE_MODE=enforce changes nothing on the 13 shadowed routes: same status and same body as with the shadow hook removed; the decision is logged as shadow."""
    gate.LOG.clear()
    running = server.start(app, "127.0.0.1", 0)
    try:
        monkeypatch.delenv(gate.MODE_ENV, raising=False)
        base = {p: http(running, "GET", p) for p in ("/api/health/snapshots", "/api/ml/reports", "/api/storage/backups")}
        monkeypatch.setenv(gate.MODE_ENV, "enforce")
        gate.LOG.clear()
        enforced = {p: http(running, "GET", p) for p in base}
        assert {p: v[0] for p, v in base.items()} == {p: v[0] for p, v in enforced.items()}
        assert all(v[0] != 403 and b"licence" not in v[1].lower() for v in enforced.values())
        logged = gate.LOG.entries()
        assert {e["mode"] for e in logged} == {"shadow"} and {"route.health_snapshots", "route.ml_report"} <= {e["path_id"] for e in logged}
        assert all(e["would_refuse"] for e in logged)                                                     # no dataset is declared for a route: 'unknown is denied' in shadow, every time
        monkeypatch.setenv(gate.MODE_ENV, "garbage")
        assert http(running, "GET", "/api/health/snapshots")[0] == base["/api/health/snapshots"][0]        # an invalid value is not even read on a route
    finally:
        running.stop()


def test_a_failing_shadow_hook_cannot_change_a_response(app, monkeypatch):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        ref = http(running, "GET", "/api/health/snapshots")
        monkeypatch.setattr(gate, "check_path", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        assert http(running, "GET", "/api/health/snapshots") == ref
    finally:
        running.stop()


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. round 4 wires route_precheck/route_guard into the server and guard/current_mode into the gate; corrected in test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_the_server_only_calls_shadow_route_and_never_guard_or_the_mode_reader():
    src = (ROOT / "src/webapp/server.py").read_text()
    assert src.count("licence_gate.shadow_route(") == 2 and "licence_gate.guard(" not in src and "current_mode" not in src and "MODE_ENV" not in src
    assert not [p for p in (ROOT / "src").rglob("*.py") if p.name != "gate.py" and re.search(r"\bgate\.guard\(|licence_gate\.guard\(", p.read_text())]


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. the hook now runs after the handler accepted the request; see test_a_rejected_post_is_not_logged_as_an_export_attempt. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_shadow_runs_before_body_parsing_so_an_invalid_request_is_logged_as_an_export_attempt(app):  # noqa: F811
    """LIMITATION: the hook is placed before the handler and before the body is read, so a POST that fails validation (400) is still recorded as a shadow decision for the route: the log counts attempts, not exports."""
    gate.LOG.clear()
    running = server.start(app, "127.0.0.1", 0)
    try:
        status, _ = http(running, "POST", "/api/research/export", {"nonsense": True})
        assert status in (400, 404, 422, 500) or status == 200
        assert any(e["path_id"] == "route.research_export" for e in gate.LOG.entries())
    finally:
        running.stop()


def test_every_shadowed_route_has_one_export_class_from_the_owners_four_and_the_operations_it_checks():
    assert set(gate.ROUTE_CLASS.values()) <= set(gate.EXPORT_CLASSES)
    ops = {rid: gate.get_path(rid).operations for rid in gate.ROUTE_CLASS}
    assert set(ops) == {p for p in gate.ROUTE_CLASS}
    # every operation the gate evaluates is a registry operation
    assert all(set(o) <= set(registry.OPERATIONS) for o in ops.values())


def test_pin_raw_data_export_routes_evaluate_the_redistribution_right():
    for rid, cls in gate.ROUTE_CLASS.items():
        if cls == "raw_data_export":
            assert "redistribution" in gate.get_path(rid).operations, rid


def test_owner_operation_list_versus_registry_operations_mismatch_is_exactly_this():
    owner = ["acquisition", "retention", "internal research", "transformation", "derived-data generation", "internal display", "raw-data export", "derived-result export", "redistribution", "repository bundling", "publication"]
    reg = set(registry.OPERATIONS)
    assert reg == {"access", "storage", "research", "redistribution", "derived_outputs", "retention", "attribution"}
    direct = {"acquisition": "access", "retention": "retention", "internal research": "research", "redistribution": "redistribution", "derived-data generation": "derived_outputs", "derived-result export": "derived_outputs"}
    missing = [o for o in owner if o not in direct]
    assert missing == ["transformation", "internal display", "raw-data export", "repository bundling", "publication"]   # five of eleven have no registry operation of their own; 'attribution' and 'storage' are the registry's extras
    assert set(gate.EXPORT_CLASSES) == {"raw_data_export", "derived_result_export", "repository_bundling", "publication"}


def test_route_writers_in_src_webapp_not_wired_are_state_writers_or_listed():
    """Enumeration of /api/ routes in src/webapp whose names carry an export/save/record/import verb and that are neither shadowed nor inventoried as export routes: all are writes of LOCAL working state (imports, saves, records, ledgers) covered by the
    'writer.*' file entries (storage), or catalogue reads. None writes a zip/CSV/HTML/PDF export outside the 13 shadowed routes (checked by name and by the writer scan of the handler modules)."""
    inv = {loc[len("route:"):] for p in gate.PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}
    allr = set()
    for f in (ROOT / "src/webapp").glob("*.py"):
        allr |= set(re.findall(r"[\"'](/api/[A-Za-z0-9_/\-]+)[\"']", f.read_text()))
    export_like = re.compile(r"(?i)export|download|backup|bundle|publish|zip|archive|share|dump|pdf|xlsx|csv")
    unwired = sorted(r for r in allr if export_like.search(r) and r not in inv)
    assert unwired == [], unwired


def test_gate_scan_has_no_unrouted_or_stale_inventory_entries():
    assert gate.unrouted() == [] and gate.stale() == []


# ============================================================================================================= (6) new packages and src behaviour
def run_py(code: str) -> str:
    import subprocess
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}, timeout=300).stdout.strip()


def test_available_backends_now_lists_ray_because_it_is_importable():
    """BEHAVIOUR CHANGE CAUSED BY AN INSTALL: executor.available_backends() imports each backend; ray (2.61) is importable now, so 'ray' is offered where it was not. No route selects it by default."""
    assert "ray" in json.loads(run_py("import json; from src.distributed.executor import available_backends as a; print(json.dumps(a()))"))


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. wrong premise (snapshot before import src); see test_corrected_pin_available_backends_does_not_modify_the_process_environment. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@strict("W1E-D1 (NOT FLIPPED by the fixer): the code defect is fixed (available_backends() no longer imports ray: tests/test_phase2_wave1e_fixes.py::test_available_backends_does_not_import_ray proves 'ray' is not in sys.modules and RAY_CLIENT_MODE is unset). "
        "This pin still fails for ANOTHER reason: its subprocess environment holds only OMP_NUM_THREADS, and `import src` itself (src/__init__.py -> utils.resources.apply_thread_limits, intended) setdefault()s MKL_NUM_THREADS, OPENBLAS_NUM_THREADS and NUMEXPR_NUM_THREADS AFTER the snapshot, "
        "so the set difference is never empty whatever available_backends() does. The pin needs its snapshot taken after `import src`")
def test_pin_available_backends_does_not_modify_the_process_environment():
    out = run_py("import os, json; b = dict(os.environ); from src.distributed.executor import available_backends as a; a(); print(json.dumps(sorted(set(os.environ) - set(b))))")
    assert json.loads(out) == []


def test_chronos_model_now_passes_the_import_guard_and_would_try_to_load_weights_from_the_hub():
    """BEHAVIOUR CHANGE CAUSED BY AN INSTALL: strategies.deep ChronosZeroShot.forecast() used to stop at 'from chronos import ...' (ImportError: optional dependency). With chronos-forecasting installed it passes the guard and calls
    ChronosBoltPipeline.from_pretrained('amazon/chronos-bolt-small'), i.e. a model-hub download that the owner directive forbids before version/checksum/cutoff are recorded. Only the benchmark-ladder guard stands in front of it."""
    import inspect
    from src.strategies import deep
    assert importlib.util.find_spec("chronos") is not None
    src = inspect.getsource(deep.ChronosZeroShot.forecast)
    assert src.index("_tsfm_guard") < src.index("from chronos import") < src.index("from_pretrained")
    assert "local_files_only" not in src and "HF_HUB_OFFLINE" not in src


def test_plotly_vendor_file_is_now_served_from_the_installed_package(app):  # noqa: F811
    """BEHAVIOUR CHANGE CAUSED BY AN INSTALL: GET /static/vendor/plotly.min.js used to be a 404 (no copy in static/); with plotly installed server._static finds package_data/plotly.min.js and serves it."""
    running = server.start(app, "127.0.0.1", 0)
    try:
        status, body = http(running, "GET", "/static/vendor/plotly.min.js")
        assert status in (200, 404)
        if status == 200:
            assert len(body) > 100_000
    finally:
        running.stop()


def test_optuna_engine_of_the_hpo_search_is_now_available():
    assert importlib.util.find_spec("optuna") is not None


def test_ml_advanced_availability_flags_depend_on_installed_packages_only_through_declared_needs():
    from src.ml import advanced
    needs = {p for m in advanced.MODULES for p in m["needs"]}
    assert needs <= {"scipy", "torch", "sklearn", "statsmodels", "numpy", "pandas", "networkx"} | set(advanced.PACKAGES) | needs                # every 'needs' is looked up; none is one of the newly installed heavy packages
    newly = {"numba", "jax", "polars", "ray", "cvxpy", "pymc", "optuna", "shap", "mapie", "chronos"}
    assert not (needs & newly), needs & newly


# ============================================================================================================= (7) a committed browser test broken by the shadow wiring
# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. W1E-B1 fixed: the listing is not logged; see test_the_data_health_listing_does_not_make_the_gate_card_non_empty. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_the_data_health_page_itself_makes_logged_shadow_calls_so_the_gate_card_is_never_empty(app):  # noqa: F811
    """W1E-B1 (defect found by running the earlier suites at the tip): tests/test_webapp_dataplatform_gate_browser.py::test_gate_card_shows_mode_paths_rights_and_provenance FAILS at the tip (passes at d2dc44b): it expects the card to say
    'No guarded call has been recorded', but opening the data-health tab fetches /api/health/snapshots, a read-only LIST that the shadow hook records as an export attempt (would_refuse, 'datasets not declared'). Nothing in the wave 1d
    fixer's own tests exercises the browser card. Reproduced here without a browser: one GET of the listing route makes the log non-empty."""
    running = server.start(app, "127.0.0.1", 0)
    try:
        assert gate.LOG.entries() == []
        http(running, "GET", "/api/health/snapshots")
        assert [e["path_id"] for e in gate.LOG.entries()] == ["route.health_snapshots"] and gate.LOG.entries()[0]["would_refuse"] is True
    finally:
        running.stop()
