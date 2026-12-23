"""Wave 1c independent re-verification of the P24.14.01 gate scan (stated limit: textual). Fuzz of writer / route / client idioms through the REAL scan() on a mini tree: controls must be found, the false-negative ledger records the residual gap (size asserted so a change is noticed), common misses are strict pins. Also: stale inventory note, shadow default, UNKNOWN denied."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dataplatform import gate
from src.dataplatform import registry as R

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)

# (snippet, found?)  every snippet WRITES or EXPORTS data; found=False is a false negative of the textual scan
WRITERS = [
    # controls: found
    ("df.to_csv('x')", True), ("df.to_csv(path, index=False)", True), ("df.to_parquet('x')", True), ("p.write_text(s)", True), ("p.write_bytes(b)", True), ("open('x', 'w')", True), ("open('x','wb')", True),
    ("open(p, 'a')", True), ("open(p, 'x')", True), ("open(p, mode='w')", True), ("open(p, mode=\"wb\")", True), ("io.open(p, 'w')", True), ("gzip.open(p, 'wb')", True), ("codecs.open(p, 'w', 'utf-8')", True),
    ("Path(p).open('w')", True), ("p.open(\"a\")", True), ("json.dump(o, f)", True), ("pickle.dump(o, f)", True), ("np.save('x', a)", True), ("np.savez('x', a=a)", True), ("np.savetxt('x', a)", True),
    ("fig.savefig('x.png')", True), ("fig.write_html('x')", True), ("df.to_excel('x')", True), ("df.to_json('x')", True), ("df.to_html('x')", True), ("zipfile.ZipFile(p, 'w')", True),
    ("shutil.copy(a, b)", True), ("shutil.copyfile(a, b)", True), ("shutil.copytree(a, b)", True), ("shutil.copy2(a, b)", True), ("shutil.make_archive('x', 'zip')", True), ("sqlite3.connect(p)", True),
    ("df.to_pickle('x')", True), ("df.to_feather('x')", True), ("df.to_hdf('x', 'k')", True), ("df.to_markdown('x')", True), ("df.to_latex('x')", True), ("df.to_sql('t', con)", True), ("df.to_stata('x')", True),
    ("pq.write_table(t, 'x')", True), ("joblib.dump(o, 'x')", True), ("torch.save(o, 'x')", True), ("f = open(os.path.join(d, 'a'), 'w')", True), ("open(str(p), 'w')", True), ("open(f(x)(y), 'w')", True),
    # known / stated gaps
    ("open(p, 'r+')", False), ("open(p, 'rb+')", False), ("open(p, 'w+')", True), ("open(p, 'wb+')", True), ("open(\n    p,\n    'w',\n)", False), ("open(p, MODE)", False), ("mode = 'w'\nopen(p, mode)", False),
    ("open(p, 'w' if overwrite else 'a')", True), ("open(p, 'a' if x else 'r+')", True), ("open(p, ''.join(['w']))", False), ("os.open(p, os.O_WRONLY | os.O_CREAT)", False), ("os.fdopen(fd, 'wb')", True),
    ("tarfile.open(p, 'w:gz')", False), ("tarfile.open(p, mode='w')", True), ("numpy.save('x', a)", False), ("np.save_compressed", True), ("yaml.dump(o, f)", False), ("toml.dump(o, f)", False), ("marshal.dump(o, f)", False),
    ("shutil.move(a, b)", False), ("os.replace(a, b)", False), ("os.rename(a, b)", False), ("os.link(a, b)", False), ("os.symlink(a, b)", False), ("Path(a).rename(b)", False), ("Path(a).symlink_to(b)", False),
    ("Path(a).touch()", False), ("urllib.request.urlretrieve(u, p)", False), ("wb.save('x.xlsx')", False), ("img.save('x.png')", False), ("h5py.File(p, 'w')", False), ("df.to_orc('x')", False),
    ("df.to_gbq('t')", False), ("df.to_clipboard()", False), ("tree.write('x.xml')", False), ("csv.writer(f)", False), ("sys.stdout.write(df.to_csv())", True), ("subprocess.run(['curl', '-o', p, u])", False),
    ("os.write(fd, data)", False), ("fh.write(data)", False), ("fig.write_image('x.png')", False), ("fig.write_json('x')", False), ("pyarrow.parquet.ParquetWriter(p, s)", False), ("pa.ipc.new_file(p, s)", False),
    ("pd.DataFrame.to_csv(df, p)", True), ("getattr(df, 'to_' + fmt)(p)", False), ("getattr(df, 'to_csv')(p)", False), ("eval('df.to_' + 'csv')", False), ("exec('open(p,\"w\")')", True),
    ("with open(p, 'w') as f: pass", True), ("with open(p, \"w\", encoding='utf-8') as f: pass", True), ("with open(p, encoding='utf-8', mode='w') as f: pass", True), ("with open(p,'W') as f: pass", False),
    ("open (p, 'w')", False), ("o = open\no(p, 'w')", False), ("builtins.open(p, 'w')", True), ("_open(p, 'w')", True),
]
ROUTES = [
    ('"/api/x/export"', True), ("'/api/x/export'", True), ('"/api/x/download"', True), ('"/api/x/backup"', True), ('"/api/x/bundle"', True), ('"/api/x/publish"', True), ('"/api/x/zip"', True), ('"/api/x/report"', True),
    ('"/api/x/export_all"', True), ('"/api/x/csv_export"', True), ('"/api/x/Export"', False), ('"/api/x/EXPORT"', False), ('"/api/x/dump"', False), ('"/api/x/archive"', False), ('"/api/x/share"', False),
    ('"/api/x/save"', False), ('"/api/x/csv"', False), ('"/api/x/snapshot"', False), ('"/api/x/extract"', False), ('"/api/x/copy"', False), ('"/api/x/raw"', False), ('"/api/x/xlsx"', False),
    ('"/api/" + name', False), ('f"/api/x/{op}"', False), ('"/api/x/" + "export"', False), ('PREFIX + "/export"', False), ('"/api/x/ex" "port"', False), ("'/api/x/export\\n'", False), ('"/x/export"', False),
    ('"/api/x/export?fmt=csv"', False), ('"/api/x/export/"', True),
]
CLIENT = [
    ("a.download = 'x.csv';", True), ("saveAs(blob, 'x');", True), ("a.setAttribute('download', 'x');", True), ("URL.createObjectURL(b)", True), ("download(x)", True),
    ("showSaveFilePicker({})", False), ("navigator.clipboard.writeText(csv)", False), ("a.href = 'data:text/csv;base64,' + b64;", False), ("window.open('data:text/csv,' + csv)", False),
    ("new FileSaver().save(b)", False), ("a['download'] = 'x'", False), ("a.setAttribute(\"down\" + \"load\", 'x')", False), ("document.execCommand('copy')", False), ("location.href = '/api/x/export'", False),
]


def mini(tmp_path, rel, text):
    f = tmp_path / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return f


def found_writer(tmp_path, i, snippet):
    root = tmp_path / f"w{i}"
    mini(root, "src/zz_probe.py", f"def f():\n    {snippet.replace(chr(10), chr(10) + '    ')}\n")
    return "file:src/zz_probe.py" in gate.scan(root)


def test_writer_scan_matches_the_expected_ledger_for_every_idiom(tmp_path):
    wrong = [(s, exp) for i, (s, exp) in enumerate(WRITERS) if found_writer(tmp_path, i, s) != exp]
    assert not wrong, wrong


def test_writer_scan_residual_gap_size(tmp_path):
    total = len(WRITERS)
    missed = [s for i, (s, exp) in enumerate(WRITERS) if not found_writer(tmp_path, i, s)]
    test_writer_scan_residual_gap_size.stats = (total, len(missed))
    assert total >= 100 and 0.20 <= len(missed) / total <= 0.50, (total, len(missed))              # a large share of the unusual idioms is invisible: reported as the residual gap


def found_route(tmp_path, i, snippet):
    root = tmp_path / f"r{i}"
    mini(root, "src/webapp/zz_probe.py", f"ROUTES = {{{snippet}: 1}}\n")
    return any(x.startswith("route:") for x in gate.scan(root))


def test_route_scan_matches_the_expected_ledger(tmp_path):
    wrong = [(s, exp) for i, (s, exp) in enumerate(ROUTES) if found_route(tmp_path, i, s) != exp]
    assert not wrong, wrong


def found_client(tmp_path, i, snippet):
    root = tmp_path / f"c{i}"
    mini(root, "src/webapp/static/zz_probe.js", snippet + "\n")
    return any(x.startswith("client:") for x in gate.scan(root))


def test_client_scan_matches_the_expected_ledger(tmp_path):
    wrong = [(s, exp) for i, (s, exp) in enumerate(CLIENT) if found_client(tmp_path, i, s) != exp]
    assert not wrong, wrong


@strict("W1C-G7: open(...) whose arguments span several lines (the normal black/ruff formatting of a long call) is not found: the argument pattern excludes newlines")
def test_pin_multiline_open_writer_is_found(tmp_path):
    assert found_writer(tmp_path, 900, "open(\n    p,\n    'w',\n)")


@strict("W1C-G8: open(p, 'r+') / 'rb+' (read-write, can overwrite a file in place) is not recognised as a writer (the mode class is [wax])")
def test_pin_read_write_mode_is_found(tmp_path):
    assert found_writer(tmp_path, 901, "open(p, 'r+')")


@strict("W1C-G9: os.open(..., os.O_WRONLY) / os.fdopen / shutil.move / os.replace / os.rename / urlretrieve / tarfile.open(p, 'w:gz') / numpy.save / yaml.dump are not recognised as writers")
@pytest.mark.parametrize("snippet", ["os.open(p, os.O_WRONLY | os.O_CREAT)", "shutil.move(a, b)", "os.replace(a, b)", "urllib.request.urlretrieve(u, p)", "tarfile.open(p, 'w:gz')", "numpy.save('x', a)", "yaml.dump(o, f)", "wb.save('x.xlsx')"])
def test_pin_common_other_writers_are_found(tmp_path, snippet):
    assert found_writer(tmp_path, 902, snippet)


@strict("W1C-G10: routes whose name uses another export verb (dump, archive, share, save, csv, snapshot, extract), an upper-case 'Export', or is built by concatenation / f-string are not found")
@pytest.mark.parametrize("route", ['"/api/x/dump"', '"/api/x/archive"', '"/api/x/share"', '"/api/x/csv"', '"/api/x/snapshot"', '"/api/x/Export"', '"/api/" + name'])
def test_pin_other_export_route_spellings_are_found(tmp_path, route):
    assert found_route(tmp_path, 903, route)


@strict("W1C-G11: client-side exits other than download()/createObjectURL (data: URIs, clipboard write, File System Access showSaveFilePicker) are not found")
@pytest.mark.parametrize("js", ["showSaveFilePicker({})", "navigator.clipboard.writeText(csv)", "a.href = 'data:text/csv;base64,' + b64;"])
def test_pin_other_client_exit_idioms_are_found(tmp_path, js):
    assert found_client(tmp_path, 904, js)


# ------------------------------------------------------------------------------------------------------------ the repository itself
def test_the_repository_has_no_unrouted_locator_and_no_stale_entry():
    assert gate.unrouted() == [] and gate.stale() == []


def test_default_mode_is_shadow_and_unknown_is_denied_for_every_committed_data_path():
    assert gate.current_mode({})["mode"] == "shadow"
    for p in gate.paths():
        if p.kind in ("committed_data", "package_data") and p.datasets:
            d = gate.check_path(p.id, mode="enforce")
            assert d.would_refuse and not d.effective_allowed, p.id
            assert gate.check_path(p.id, mode="shadow").effective_allowed
    with pytest.raises(gate.LicenceError):
        gate.guard("data.committed_etf_csv", mode="enforce")


@pytest.mark.parametrize("mode", ["ENFORCE", "enforce ", "off", "1", "true", "Shadow"])
def test_hostile_mode_values_are_errors_not_silently_shadow_or_enforce(mode):
    with pytest.raises(gate.GateError):
        gate.current_mode({gate.MODE_ENV: mode})


def test_a_dataset_not_in_the_registry_or_a_path_not_in_the_inventory_is_denied():
    assert gate.check_path("no.such.path", mode="enforce").would_refuse
    assert gate.check_path("data.committed_etf_csv", datasets=["nope/none"], mode="enforce").would_refuse
    assert gate.check_path("data.committed_etf_csv", datasets=[], mode="enforce").would_refuse
    assert gate.check_bundle(["yahoo/equity_etf_daily"], mode="enforce").would_refuse


def test_committed_manifest_licence_fields_are_unknown_and_name_real_registry_rows():
    keys = {r.key for r in R.ROWS}
    for f in sorted((ROOT / "data" / "metadata").glob("*.json")):
        lic = json.loads(f.read_text())["licence"]
        assert lic["status"] == "UNKNOWN" and "denied" in lic["effect"]
        for k in lic["dataset_registry_ids"]:
            assert k in keys, (f.name, k)


@strict("W1C-L1: the downloaders that WRITE data/metadata/*_manifest.json (src/data/crypto.py, macro.py, altdata.py) build the manifest dict without a licence entry: a forced re-download silently drops the licence record (the G6 criterion holds for the committed files only)")
def test_pin_manifest_writers_carry_the_licence_record():
    for rel in ("src/data/crypto.py", "src/data/macro.py", "src/data/altdata.py"):
        assert "licen" in (ROOT / rel).read_text().lower(), rel


@strict("W1C-L2: the gate inventory still describes data/metadata as carrying 'no licence field' although the manifests now carry one (stale text in a report the API serves)")
def test_pin_inventory_text_matches_the_manifests():
    p = gate.get_path("data.committed_manifests")
    assert "no licence field" not in (p.title + " " + p.note)
