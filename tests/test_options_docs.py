"""The numbers quoted in docs/options_vol_lab.md are the numbers the committed script produced: the block between the markers is regenerated from reports/options_studies.json and compared, and the quick studies are
re-run (seeded) and compared with the committed JSON. The slow studies (Monte Carlo, hedging, bootstraps) are re-run by ``python scripts/run_options_studies.py``."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def test_the_numbers_block_of_the_document_is_generated_from_the_committed_json():
    doc_mod = _load("options_studies_doc")
    res = json.loads((ROOT / "reports" / "options_studies.json").read_text())
    doc = (ROOT / "docs" / "options_vol_lab.md").read_text()
    m = re.search(r"<!-- numbers:begin -->\n(.*?)\n<!-- numbers:end -->", doc, re.S)
    assert m and m.group(1).strip() == doc_mod.markdown(res).strip()
    assert res["studies"]["validation"]["failed"] == 0 and set(res["studies"]) == {"svi", "essvi", "localvol", "rough", "swaps", "vrp", "dispersion", "signals", "hedging", "rl_samples", "mot", "modelrisk", "scenarios_attribution", "validation"}


def test_the_quick_studies_reproduce_the_committed_json():
    mod = _load("run_options_studies")
    res = json.loads((ROOT / "reports" / "options_studies.json").read_text())["studies"]
    quick = mod.run(["svi", "essvi", "localvol", "mot", "swaps"])["studies"]
    for name, got in quick.items():
        assert json.loads(json.dumps(got)) == res[name] or _close(got, res[name]), name


def _close(a, b, tol=1e-9):
    if isinstance(a, dict):
        return set(a) == set(b) and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))
    return a == b
