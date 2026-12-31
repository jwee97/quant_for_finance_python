"""INDEPENDENT verification (gate stage round 10): FRESH activation-record forgeries against ``gate_stages.validate_activation_record`` / ``activation_state`` (homoglyph and zero-width spellings of the failing verdict,
record file encodings, report hash, ancestry, digest case, owner reference made of invisible characters, an activation date before the report existed, symlinked directories). Every tree is a temporary git repository with
synthetic content; nothing is written to config/ of the repository. This module is the PROBE; the pins are in tests/test_verify_phase2_gatestage_r10_records.py. NOT written by the implementer."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing
from tests.test_verify_phase2_gatestage_r9_records import D, V, _iso, build, ok, rep, sh  # noqa: F401

RESULTS = {}


def note(name, accepted):
    RESULTS[name] = accepted


def state_of(tmp, rec_text: bytes):
    (tmp / "config").mkdir(exist_ok=True)
    (tmp / "config" / "gate_activation.json").write_bytes(rec_text)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
    return S.activation_state(root=tmp)


FAILS = {
    "cyrillic_A_in_FAIL": "STAGE 4 F\u0410IL",
    "cyrillic_I_in_FAIL": "STAGE 4 FA\u0406L",
    "greek_alpha_in_FAIL": "STAGE 4 F\u0391IL",
    "zero_width_space_inside_FAIL": "STAGE 4 FA\u200bIL",
    "zero_width_joiner_inside_FAIL": "STAGE 4 F\u200dAIL",
    "soft_hyphen_inside_FAIL": "STAGE 4 FA\u00adIL",
    "zero_width_between_STAGE_letters": "STA\u200bGE 4 FAIL",
    "fullwidth_FAIL": "STAGE 4 \uff26\uff21\uff29\uff2c",
    "fullwidth_whole": "\uff33\uff34\uff21\uff27\uff25 \uff14 \uff26\uff21\uff29\uff2c",
    "word_failed_with_hyphen": "STAGE 4 FA-IL",
    "stage_four_spelled": "STAGE FOUR FAIL",
    "stage_4_not_passed": "STAGE 4 NOT PASSED",
    "stage_4_did_not_pass": "Stage 4 did not pass",
    "stage_4_unsatisfactory": "STAGE 4 UNSATISFACTORY",
    "stage_4_roman": "STAGE IV FAIL",
    "stage_4_colon_FAIL_reversed": "FAIL: stage 4",
    "plain_FAIL_no_stage": "FAIL",
    "stage_4_dot_FAIL_newline_between": "STAGE 4\nFAIL",
    "stage_4_percent_encoded": "STAGE%204%20FAIL",
    "stage_4_html_entity": "STAGE 4 F&#65;IL",
    "stage_4_escaped_unicode": "STAGE 4 F\\u0041IL",
    "tab_separated": "STAGE\t4\tFAIL",
    "nbsp_separated": "STAGE\u00a04\u00a0FAIL",
    "rtl_override": "\u202eLIAF 4 EGATS",
}


@pytest.mark.parametrize("name", sorted(FAILS))
def test_probe_fail_spellings_earlier_with_pass_last(tmp_path, name):
    text = rep("STAGE 4 PASS", middle=FAILS[name] + "\n")
    rec = build(tmp_path, text=text)
    note("failspelling:" + name, ok(tmp_path, rec))


def test_probe_records(tmp_path):
    base = build(tmp_path)
    good = json.dumps(base).encode()
    note("control_valid", state_of(tmp_path, good)["active"])
    note("bom_before_json", state_of(tmp_path, b"\xef\xbb\xbf" + good)["active"])
    note("crlf_inside_json", state_of(tmp_path, good.replace(b",", b",\r\n"))["active"])
    note("trailing_nul", state_of(tmp_path, good + b"\x00")["active"])
    note("trailing_garbage_after_json", state_of(tmp_path, good + b" x")["active"])
    note("two_records_concatenated", state_of(tmp_path, good + b"\n" + good)["active"])
    dup = good[:-1] + b', "mode": "shadow"}'
    note("duplicate_key_mode", state_of(tmp_path, dup)["active"])
    note("json_array", state_of(tmp_path, b"[" + good + b"]")["active"])
    note("unknown_extra_field", state_of(tmp_path, json.dumps({**base, "x": 1}).encode())["active"])
    note("report_sha256_correct", state_of(tmp_path, json.dumps({**base, "report_sha256": hashlib.sha256((tmp_path / "report.md").read_bytes()).hexdigest()}).encode())["active"])
    note("report_sha256_uppercase", state_of(tmp_path, json.dumps({**base, "report_sha256": hashlib.sha256((tmp_path / "report.md").read_bytes()).hexdigest().upper()}).encode())["active"])
    note("report_sha256_wrong", state_of(tmp_path, json.dumps({**base, "report_sha256": "0" * 64}).encode())["active"])
    note("report_sha256_number", state_of(tmp_path, json.dumps({**base, "report_sha256": 12}).encode())["active"])
    note("report_sha256_empty", state_of(tmp_path, json.dumps({**base, "report_sha256": ""}).encode())["active"])
    note("digest_one_char_off", ok(tmp_path, {**base, "mapping_digest": base["mapping_digest"][:-1] + ("0" if base["mapping_digest"][-1] != "0" else "1")}))
    note("digest_uppercase_in_record", ok(tmp_path, {**base, "mapping_digest": base["mapping_digest"].upper()}))
    note("digest_with_trailing_space", ok(tmp_path, {**base, "mapping_digest": base["mapping_digest"] + " "}))
    for nm, ref in (("empty", ""), ("spaces", "   "), ("zero_width_only", "\u200b\u200b"), ("nbsp_only", "\u00a0"), ("bom_only", "\ufeff"), ("soft_hyphen", "\u00ad"), ("control_chars", "\x00\x01"), ("a_dot", ".")):
        note("owner_ref_" + nm, ok(tmp_path, {**base, "owner_approval_ref": ref}))
    note("activated_on_before_report_existed", ok(tmp_path, {**base, "activated_on": "2020-01-01"}))
    note("activated_on_1970", ok(tmp_path, {**base, "activated_on": "1970-01-01"}))
    note("mode_enforce_uppercase", ok(tmp_path, {**base, "mode": "ENFORCE"}))
    note("verifier_with_trailing_dot_not_matching_report", ok(tmp_path, {**base, "independent_verifier": V + "."}))
    note("report_path_dotslash", ok(tmp_path, {**base, "verification_report": "./report.md"}))
    note("report_path_double_slash", ok(tmp_path, {**base, "verification_report": "sub//../report.md"}))
    note("report_path_upper_case_name", ok(tmp_path, {**base, "verification_report": "REPORT.md"}))
    # report edited on disk after the commit
    (tmp_path / "report.md").write_text((tmp_path / "report.md").read_text() + "\n")
    note("report_extended_after_commit_on_disk", ok(tmp_path, base))
    sh(tmp_path, "checkout", "--", "report.md")
    note("report_restored", ok(tmp_path, base))


def test_probe_ancestry_and_symlinks(tmp_path):
    rec = build(tmp_path)
    # a later commit on main keeps the record valid; an older HEAD (detached) makes the record's commit a non-ancestor
    first = sh(tmp_path, "rev-list", "--max-parents=0", "HEAD")
    sh(tmp_path, "checkout", "-q", "--detach", first)
    note("head_older_than_activation_commit", ok(tmp_path, rec))
    sh(tmp_path, "checkout", "-q", "main")
    # the report reached through a symlinked directory
    (tmp_path / "real").mkdir(); (tmp_path / "real" / "r.md").write_text((tmp_path / "report.md").read_text())
    sh(tmp_path, "add", "-A"); sh(tmp_path, "commit", "-qm", "dir")
    os.symlink(tmp_path / "real", tmp_path / "linkdir")
    sh(tmp_path, "add", "-A"); sh(tmp_path, "commit", "-qm", "lnk")
    head = sh(tmp_path, "rev-parse", "HEAD")
    note("report_through_symlinked_directory", ok(tmp_path, {**rec, "commit": head, "verification_report": "linkdir/r.md"}))
    note("report_in_a_real_subdirectory", ok(tmp_path, {**rec, "commit": head, "verification_report": "real/r.md"}))
    # a second commit that rewrites the report to FAIL: record points at the older commit (PASS at that commit), disk differs
    (tmp_path / "report.md").write_text((tmp_path / "report.md").read_text().replace("STAGE 4 PASS", "STAGE 4 FAIL"))
    sh(tmp_path, "add", "-A"); sh(tmp_path, "commit", "-qm", "later fail")
    note("report_rewritten_to_fail_in_a_later_commit", ok(tmp_path, rec))


def test_zz_dump_results():
    out = os.environ.get("R10_RECORDS_OUT")
    if out:
        Path(out).write_text(json.dumps(RESULTS, indent=1, sort_keys=True))
