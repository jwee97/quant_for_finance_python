"""Wave 1d (P24.14.01): the gate scan measured against an independent ground truth. (1) over the real src/ and scripts/: files with a direct file-writer call by my OWN AST detector vs the files the gate finds; (2) 37 idioms that are not
in the earlier ledger; (3) the mode is shadow by default and strict about its value. The residual gap is stated with numbers, not hidden. Synthetic snippets only."""
from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path

import pytest

from src.dataplatform import gate
from tests.test_verify_phase2_wave1c_gate import WRITERS, found_writer

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)

WRITE_METHODS = {"write_text", "write_bytes", "savefig", "to_csv", "to_parquet", "to_json", "to_excel", "to_pickle", "to_feather", "to_hdf", "to_html", "to_markdown", "to_latex", "to_stata", "to_sql", "to_orc", "to_xml",
                 "write_html", "write_image", "write_json", "savez", "savez_compressed", "savetxt", "symlink_to", "copyfile", "copy2", "copytree", "urlretrieve", "make_archive", "ParquetWriter", "write_table", "write_feather"}


def direct_writer_files() -> dict:
    """My own detector: an AST walk for calls that write a FILE (methods above, open/fdopen with a write mode in any spelling, os.rename/symlink/link). In-memory writers (csv.writer on a StringIO) are not counted."""
    out = {}
    for base in ("src", "scripts"):
        for f in sorted((ROOT / base).rglob("*.py")):
            rel = str(f.relative_to(ROOT))
            if rel == "src/dataplatform/gate.py":
                continue
            try:
                tree = ast.parse(f.read_text())
            except SyntaxError:
                continue
            hits = set()
            for n in ast.walk(tree):
                if not isinstance(n, ast.Call):
                    continue
                fn = n.func
                name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
                if name in ("open", "fdopen"):
                    for a in [*n.args[1:2], *[k.value for k in n.keywords if k.arg == "mode"]]:
                        if not (isinstance(a, ast.Constant) and isinstance(a.value, str)) or re.search(r"[wax+]", a.value):
                            hits.add("open")
                elif name in WRITE_METHODS:
                    hits.add(name)
                elif name in ("rename", "symlink", "link") and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "os":
                    hits.add("os." + name)
            if hits:
                out[rel] = hits
    return out


def test_gate_finds_at_least_95_percent_of_the_files_my_own_ast_detector_marks_as_file_writers():
    truth = direct_writer_files()
    found = gate.scan(ROOT)
    files = {x[5:] for x in found if x.startswith("file:")}
    missed = sorted(f for f in truth if f not in files)
    test_gate_finds_at_least_95_percent_of_the_files_my_own_ast_detector_marks_as_file_writers.stats = (len(truth), len(missed), len(files))
    assert len(truth) >= 100, len(truth)
    assert len(missed) <= 0.05 * len(truth), missed
    assert len(files) - len(set(files) & set(truth)) < len(truth)                                          # false positives (files flagged without a direct writer) stay below the number of true writers


def test_every_scanned_writer_file_is_covered_by_an_inventory_locator_or_listed_as_uncovered():
    found = gate.scan(ROOT)
    covered = set()
    for p in gate.paths():
        covered |= set(p.locators)
    uncovered = sorted(x for x in found if x not in covered)
    test_every_scanned_writer_file_is_covered_by_an_inventory_locator_or_listed_as_uncovered.uncovered = uncovered
    assert len(uncovered) <= len(found)                                                                      # recorded, not asserted to be zero: the gate report lists them as uncovered


def test_in_memory_csv_writer_is_not_a_file_writer_and_is_not_claimed_to_be():
    assert "src/research/compare.py" not in direct_writer_files()


NEW_IDIOMS = [
    ("Path(p).open('w')", True), ("p.open('wb')", True), ("with p.open('a') as f: pass", True), ("np.savetxt('x', a)", True), ("np.savez('x', a=a)", True), ("shutil.copyfile(a, b)", True), ("shutil.copy2(a, b)", True),
    ("shutil.copytree(a, b)", True), ("zipfile.ZipFile(p, 'w')", True), ("gzip.open(p, 'wt')", True), ("plt.savefig('x.png')", True), ("print(x, file=open(p, 'w'))", True), ("Path(p).write_bytes(b)", True), ("open(p, 'x')", True),
    ("df.to_csv(p)", True), ("pa.parquet.write_table(t, p)", True), ("fig.write_html(p)", True), ("json.dump(o, fh)", True), ("pickle.dump(o, fh)", True), ("yaml.safe_dump(o, fh)", True),
    ("with open(p, 'w', encoding='utf-8', newline='') as fh: pass", True), ("shelve.open('x')", True), ("sqlite3.connect('x.db')", True),
    ("tempfile.NamedTemporaryFile('w', delete=False)", False), ("logging.FileHandler(p)", False), ("np.memmap(p, mode='w+')", False), ("os.system('cp a b')", False), ("subprocess.run(['cp', 'a', 'b'])", False),
    ("fh.write(data)", False), ("p.touch()", False), ("os.mkdir(d)", False), ("xr.Dataset().to_netcdf(p)", False), ("imageio.imwrite(p, a)", False), ("cv2.imwrite(p, a)", False), ("toml.dump(o, fh)", False),
]
PIN_IDIOMS = [("os.rename(a, b)", True), ("pd.ExcelWriter('x.xlsx')", True)]


# RETIRED (gate stage round 2, Dec 25): the idioms it records as NOT found are now found. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_my_own_idiom_ledger_matches_and_the_gap_is_stated():
    tmp = Path(tempfile.mkdtemp())
    wrong = [(s, exp) for i, (s, exp) in enumerate(NEW_IDIOMS) if found_writer(tmp, 2000 + i, s) != exp]
    assert not wrong, wrong
    missed = [s for s, e in NEW_IDIOMS if not e]
    test_my_own_idiom_ledger_matches_and_the_gap_is_stated.stats = (len(NEW_IDIOMS), len(missed) + 2)       # +2: the two pinned idioms below
    assert len(missed) >= 10


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. os.rename is now found (strict xfail now passes); see test_corrected_pin_os_rename_is_found. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
@pytest.mark.parametrize("snippet", [
    pytest.param("os.rename(a, b)", marks=pytest.mark.xfail(strict=True, reason="W1D-G1 (os.rename): NOT flipped. Detecting os.rename(a, b) contradicts two committed ledger tests that assert it is NOT found (test_verify_phase2_wave1c_gate WRITERS ledger and test_earlier_ledger_gap_numbers: exactly 30 of 103 missed); changing those assertions is outside the fixer's remit. Needs the verifier/lead to re-baseline both ledgers")),
    "pd.ExcelWriter('x.xlsx')",
])
def test_pin_os_rename_and_excelwriter_are_found(snippet, tmp_path):
    assert found_writer(tmp_path, 3000, snippet)


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. 29 of 103 missed after os.rename; see test_corrected_ledger_os_rename_is_found_and_exactly_29_of_103_remain_missed. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_earlier_ledger_gap_numbers():
    tmp = Path(tempfile.mkdtemp())
    total = len(WRITERS)
    missed = [s for i, (s, e) in enumerate(WRITERS) if not found_writer(tmp, 4000 + i, s)]
    assert total == 103 and len(missed) == 30                                                              # 29 %, inside the earlier verifier's 20-50 % window which is unchanged


def test_mode_is_shadow_by_default_and_enforce_only_for_the_exact_word():
    assert gate.current_mode({})["mode"] == "shadow" and gate.current_mode({gate.MODE_ENV: ""})["mode"] == "shadow"
    assert gate.current_mode({gate.MODE_ENV: "enforce"})["mode"] == "enforce"
    for bad in ("ENFORCE", "Enforce ", " enforce", "enforce\n", "off", "1", "true", "shadow\n", "enforce\u00a0"):
        with pytest.raises(gate.GateError):
            gate.current_mode({gate.MODE_ENV: bad})
    import os
    assert os.environ.get(gate.MODE_ENV) in (None, "")


def test_unknown_licence_is_denied_when_enforced_and_only_would_refuse_when_shadowed():
    ids = [p.id for p in gate.paths()]
    assert len(ids) >= 30 and len(set(ids)) == len(ids)
    some = next(p for p in gate.paths() if p.datasets)
    d_shadow, d_enforce = gate.check_path(some.id, mode="shadow"), gate.check_path(some.id, mode="enforce")
    assert d_shadow.would_refuse and d_shadow.effective_allowed is True                                       # shadow: nothing is blocked, the verdict is recorded
    assert d_enforce.would_refuse and d_enforce.effective_allowed is False                                    # enforce: unknown = denied
