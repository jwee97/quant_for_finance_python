"""Independent verification of the Research Observatory's registry layer (MASTER_SPEC section 20).

Written by the verifier, not the implementer.  ``RESEARCH_REGISTRY.md`` is parsed here by a SEPARATE parser (regular expressions on the raw text, no import from ``src.research.observatory`` for
parsing), the record count, field states and link counts are re-derived, every displayed fact is traced back to a registry cell, and the rule-based labels are compared with the verifier's own hand
labels (``tests/fixtures/verify_observatory_row_labels.json``: 40 rows that are in neither of the implementer's samples).  Defects are pinned with strict xfail.
"""

from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

import pytest

from src.research import observatory as ob

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "RESEARCH_REGISTRY.md").read_text(encoding="utf-8")
ID = re.compile(r"[A-Z]{1,3}\d{1,3}")


# ---------------------------------------------------------------------------------------------------------------- an independent parser
def my_parse() -> list[dict]:
    """Rows of every pipe table: a header row (first cell ``#`` or ``ID``) names the columns; a body row has the same number of cells, split on a pipe surrounded by blanks (a bare ``|t|`` inside a cell
    is text, not a separator).  Returns dicts with lower-cased header names plus ``_line`` and ``_group``."""
    out, hdr, group = [], None, None
    for n, line in enumerate(TEXT.split("\n"), 1):
        if line.startswith("## "):
            hdr, group = None, line[3:].strip()
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"\s+\|\s+", line.strip().strip("|").strip())]
        if cells[0] in ("#", "ID"):
            hdr = [c.lower() for c in cells]
            continue
        if re.fullmatch(r"[-:| ]+", line):
            continue
        if hdr and len(cells) == len(hdr) and ID.fullmatch(cells[0]):
            row = dict(zip(hdr, cells))
            row["_id"], row["_line"], row["_group"] = cells[0], n, group
            out.append(row)
    return out


MINE = my_parse()
BY_ID = {r["_id"]: r for r in MINE}
RECS = {r["id"]: r for r in ob.records()}


def col(row, *names):
    for h, v in row.items():
        if any(h.startswith(n) for n in names):
            return v
    return ""


def nolabel(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\[\[[A-Za-z ]+: .*?\]\]", "", s)).strip()


def test_two_parsers_agree_on_the_240_records_and_their_lines_and_groups():
    assert len(MINE) == 240 and len(BY_ID) == 240, "ids must be unique"
    assert set(BY_ID) == set(RECS)
    assert len(ob.records()) == 240
    for rid, r in RECS.items():
        assert r["registry_line"] == BY_ID[rid]["_line"], rid
        assert r["registry_group"] == BY_ID[rid]["_group"], rid
        assert r["fields"]["bibliographic_information"]["source"].endswith(f"line {BY_ID[rid]['_line']}"), rid
    # every pipe-table body line is accounted for: a line the parser skipped would be a hidden record
    body = [n for n, l in enumerate(TEXT.split("\n"), 1) if l.startswith("|") and re.match(r"\|\s*[A-Z]{1,3}\d{1,3}\s*\|", l)]
    assert len(body) == 240, "a table line that looks like a record but was not parsed would shrink the denominator silently"
    assert ob.coverage()["malformed_registry_lines"] == []


def test_the_bibliographic_field_is_the_reference_cell_verbatim():
    for rid, r in RECS.items():
        want = nolabel(col(BY_ID[rid], "reference"))
        assert r["fields"]["bibliographic_information"]["value"] == want, rid


def test_hypothesis_deviation_and_methodology_states_are_re_derived_from_the_cells():
    n_hyp = n_dev = 0
    for rid, r in RECS.items():
        row = BY_ID[rid]
        hyp = nolabel(col(row, "hypothesis", "used for"))
        dev = nolabel(col(row, "deviations", "notes"))
        repro = nolabel(col(row, "reproducibility"))
        status = nolabel(col(row, "status", "verification status"))
        if hyp:
            n_hyp += 1
            assert r["fields"]["hypothesis"]["status"] == "recorded" and r["fields"]["hypothesis"]["value"] == hyp, rid
        else:
            assert r["fields"]["hypothesis"]["status"] == "not_recorded" and r["fields"]["hypothesis"]["value"] is None, rid
        if dev:
            n_dev += 1
            assert r["fields"]["deviations"]["value"] == dev and r["fields"]["limitations"]["value"] == dev, rid
        else:
            assert r["fields"]["deviations"]["status"] == "not_recorded" and r["fields"]["limitations"]["status"] == "not_recorded", rid
        meth = r["fields"]["replication_methodology"]
        if repro:
            assert meth["value"] == repro, rid
        elif status:
            assert meth["value"] == status, rid
        else:
            assert meth["status"] == "not_recorded", rid
    cov = {f["field"]: f for f in ob.coverage()["field_coverage"]}
    assert cov["hypothesis"]["recorded"] == n_hyp == 179
    assert cov["deviations"]["recorded"] == n_dev == 198


def test_doi_and_arxiv_identifiers_are_exactly_those_in_the_text_of_the_row():
    n_rec = 0
    for rid, r in RECS.items():
        row = BY_ID[rid]
        txt = col(row, "reference") + " " + col(row, "status", "verification status")
        dois = set(re.findall(r"\b(?:doi|DOI)[: ]\s*(10\.\d{4,9}/[^\s,;)`]+)", txt))
        arx = set(re.findall(r"arXiv[: ]\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", txt))
        got = r["fields"]["doi_or_verified_source"]
        if dois or arx:
            n_rec += 1
            assert got["status"] == "recorded", rid
            assert set(got["value"]) == dois | {f"arXiv:{a}" for a in arx}, rid
        else:
            assert got["status"] != "recorded", rid
    assert n_rec == 139


def test_labelled_facts_exist_only_in_ob1_to_ob4_and_each_is_traceable_to_the_registry_text():
    labelled = {rid for rid, row in BY_ID.items() if "[[" in " ".join(str(v) for v in row.values())}
    assert labelled == {"OB1", "OB2", "OB3", "OB4"}
    keys = ("dataset_requirements", "original_sample_period", "original_benchmark", "original_reported_results", "transaction_cost_assumptions", "economic_significance",
            "statistical_evidence", "mathematical_formulation", "assumptions", "integration_opportunities")
    for rid, r in RECS.items():
        for k in keys:
            f = r["fields"][k]
            if f["status"] == "recorded":
                assert rid in labelled, (rid, k)
                for piece in f["value"].split(" | "):
                    assert piece in TEXT, (rid, k, piece[:60])
    cov = {f["field"]: f["recorded"] for f in ob.coverage()["field_coverage"]}
    assert (cov["dataset_requirements"], cov["original_sample_period"], cov["original_benchmark"], cov["original_reported_results"], cov["transaction_cost_assumptions"]) == (1, 2, 2, 3, 1)
    for k in ("statistical_evidence", "economic_significance", "integration_opportunities"):
        assert cov[k] == 0


def test_nothing_is_invented_every_displayed_string_is_a_substring_of_the_registry_or_a_declared_derivation():
    """Every ``value`` is either a registry substring (after whitespace normalisation), a path that exists, a rule label, or the single derived replication sentence."""
    norm = re.sub(r"\s+", " ", TEXT)
    derived = re.compile(r"No published number was reproduced \(the registry records the row as (not replicated|not implemented)\)\.")
    for rid, r in RECS.items():
        for k, f in r["fields"].items():
            v = f["value"]
            if f["status"] == "not_recorded":
                assert v is None, (rid, k)
            elif k in ("implementation_files", "tests"):
                assert all((ROOT / p).is_file() for p in v), (rid, k)
            elif k == "reproducibility_status":
                assert v in ob.REPLICATION, (rid, k)
            elif k == "replication_results":
                assert derived.fullmatch(v) or v in norm, (rid, k)
            elif k == "doi_or_verified_source":
                assert all(x.replace("arXiv:", "") in TEXT for x in v), (rid, k)
            elif f["status"] == "partial" and k in ("mathematical_formulation", "assumptions"):
                pass                                                  # checked cell by cell in the next test (two stitched strings are a defect pinned there)
            else:
                assert v in norm or v.replace(" | ", " ") in norm, (rid, k, str(v)[:80])


@pytest.mark.xfail(strict=True, reason="DEFECT: the partial 'assumptions' value is a regex hit over deviations + ' ' + reproducibility, so when a cell has no full stop the displayed text runs into the "
                   "next cell: X8 'The coefficient is an assumption unless calibrated Arithmetic checked by hand', AM13 '... assumed by the bound, not verified subsampling implemented'. "
                   "Neither string exists in the registry (violates 'every displayed fact is traceable to one registry cell').")
def test_every_partial_text_is_a_substring_of_a_single_registry_cell():
    bad = []
    for rid, r in RECS.items():
        cells = [re.sub(r"\s+", " ", v) for k, v in BY_ID[rid].items() if not k.startswith("_")]
        for k in ("assumptions", "mathematical_formulation"):
            f = r["fields"][k]
            if f["status"] == "partial" and not any(f["value"] in c for c in cells):
                bad.append((rid, k))
    assert bad == [], bad


def test_a_partial_field_always_carries_a_note_explaining_why_it_is_partial():
    for rid, r in RECS.items():
        for k, f in r["fields"].items():
            if f["status"] == "partial":
                assert f.get("note"), (rid, k)


# ---------------------------------------------------------------------------------------------------------------------------- link checks
def _my_backticks(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_test_links_are_re_derived_and_every_named_test_file_exists():
    n = 0
    for rid, r in RECS.items():
        row = BY_ID[rid]
        txt = " ".join([col(row, "tests"), col(row, "implementation", "methods using it"), col(row, "hypothesis", "used for"), col(row, "status", "verification status")])
        toks = {t.split("::")[0].split(" ")[0].rstrip(",;") for t in re.findall(r"tests/[\w./*\-]+\.py(?:::\w+)?", txt)}
        exist = {p for t in toks for p in glob.glob(str(ROOT / t))}
        got = r["fields"]["tests"]
        if exist:
            n += 1
            assert got["status"] in ("recorded", "partial"), rid
            assert {str(ROOT / p) for p in got["value"]} == exist, rid
        elif toks:
            assert got["status"] == "partial", rid
        else:
            assert got["status"] == "not_recorded", rid
    assert n == 105
    assert len(ob.coverage()["records_without_tests"]) == 135


def test_a_row_reported_as_naming_no_implementation_contains_no_token_that_resolves_to_a_source_file():
    """72 rows are reported with no implementation.  Independent resolver: a backticked token whose last path component (or dotted module) is a file under src/ counts as an implementation."""
    files = {p.stem for p in (ROOT / "src").rglob("*.py")} | {p.parent.name for p in (ROOT / "src").rglob("__init__.py")}
    missing = ob.coverage()["records_without_implementation"]
    assert len(missing) == 72
    leaked = []
    for rid in missing:
        row = BY_ID[rid]
        for tok in _my_backticks(col(row, "implementation", "methods using it")) + _my_backticks(col(row, "hypothesis", "used for")):
            tok = tok.strip().split(" ")[0]
            if tok.startswith(("tests/", "docs/")):
                continue
            segs = [s for s in re.split(r"[./]", tok.removesuffix(".py")) if s]
            if any(s in files for s in segs) and len(segs) >= 2 and "/" in tok:
                leaked.append((rid, tok))
    assert leaked == []


def test_resolved_implementation_files_exist_and_name_the_token_they_resolve():
    for rid, r in RECS.items():
        for c in r["code_tokens"]:
            if c["status"] in ("file", "symbol", "symbol_global"):
                assert (ROOT / c["path"]).is_file(), (rid, c)
            else:
                assert c["status"] in ("unresolved", "ambiguous")
    li = ob.coverage()["link_integrity"]
    assert li["code_tokens"] == 279 and li["code_tokens_unresolved_or_ambiguous"] == 18 and li["symbols_not_found"] == []


def test_unresolved_tokens_are_not_secretly_resolvable_to_one_file_by_a_second_method():
    """The 18 unresolved/ambiguous tokens: re-check each with a plain filesystem search; a token that has exactly one obvious file is a false 'unresolved'."""
    py = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")]
    obvious = []
    for r in ob.records():
        for c in r["code_tokens"]:
            if c["status"] != "unresolved":
                continue
            tok = c["token"].strip().split(" ")[0].split("(")[0]
            if "/" in tok and tok.endswith(".py"):
                hits = [p for p in py if p.endswith("/" + tok) or p.endswith(tok)]
                if len(hits) == 1:
                    obvious.append((r["id"], tok, hits[0]))
    assert obvious == []


def test_the_tracker_links_are_re_derived_from_requirements_csv():
    ids = set(BY_ID)
    cited: dict[str, set] = {}
    with (ROOT / "tracking" / "requirements.csv").open(encoding="utf-8", newline="") as fh:
        for t in csv.DictReader(fh):
            for m in re.finditer(r"\b([A-Z]{1,3})(\d{1,3})(?:\s*[-–]\s*(?:[A-Z]{1,3})?(\d{1,3}))?", t.get("references", "")):
                lo, hi = int(m.group(2)), int(m.group(3) or m.group(2))
                for k in range(lo, hi + 1):
                    if m.group(1) + str(k) in ids:
                        cited.setdefault(m.group(1) + str(k), set()).add(t["id"])
    for rid, r in RECS.items():
        assert {t["id"] for t in r["tracker_rows"]} == cited.get(rid, set()), rid
    assert len(cited) == ob.coverage()["records_with_tracker_rows"]


@pytest.mark.xfail(strict=True, reason="DEFECT (documentation): docs/research_observatory.md says '158 records are cited by at least one tracker row'; scripts/observatory_report.py on the same commit prints 164 "
                   "(an independent re-derivation from tracking/requirements.csv also gives 164). The docs also still quote 10 101 tests in 768 files; the repository has 10 164 in 773.")
def test_documentation_states_the_tracker_citation_count_the_script_prints():
    """docs/research_observatory.md quotes numbers printed by scripts/observatory_report.py; the tracker-citation figure must match."""
    doc = (ROOT / "docs" / "research_observatory.md").read_text(encoding="utf-8")
    now = ob.coverage()["records_with_tracker_rows"]
    m = re.search(r"(\d+) records are cited by at least one tracker row", doc)
    assert m and int(m.group(1)) == now, (m.group(1) if m else None, now)


# --------------------------------------------------------------------------------------------------------------------------- derived labels
def test_reading_depth_counts_reproduce_the_documented_numbers():
    c = ob.facets()["reading_depth"]
    assert c == {"abstract_only": 39, "bibliographic_only": 152, "not_read": 24, "read_in_part": 7, "mixed": 8, "not_recorded": 10}
    assert "read_in_full" not in c, "no row claims to be read in full"
    texts = [nolabel(" ".join(str(v) for k, v in r.items() if not k.startswith("_"))).lower() for r in MINE]
    assert not any("read in full" in t and not re.search(r"\bnot\b|\bno\b", t) for t in texts)


@pytest.mark.xfail(strict=True, reason="DEFECT: a NEGATED statement ('the paper's text was not re-read', 'formula not re-read in this session') is classified read_in_part (regex _IN_PART "
                   "'formulas?[^|]{0,120}\\bread in\\b' ignores the negation). RC1 and RC6 say the text was NOT re-read; 2 of the 7 read_in_part rows are wrong, so 'read in part 7' is really 5.")
def test_a_row_that_says_the_text_was_not_re_read_is_not_labelled_read_in_part():
    wrong = [rid for rid in ("RC1", "RC6") if RECS[rid]["reading_depth"] == "read_in_part"]
    assert wrong == []


def test_the_remaining_read_in_part_rows_do_state_a_reading_of_part_of_the_text():
    for rid in ("R9", "RC4", "RC10", "SY3", "OV1"):
        assert RECS[rid]["reading_depth"] == "read_in_part"
        cell = " ".join(BY_ID[rid].values() if False else [str(v) for k, v in BY_ID[rid].items() if not k.startswith("_")])
        assert re.search(r"read in the|text read|confirmed from the text|read in", cell), rid


def test_verifier_hand_labels_of_40_fresh_rows_against_the_rule_labels():
    fx = json.loads((ROOT / "tests" / "fixtures" / "verify_observatory_row_labels.json").read_text(encoding="utf-8"))["labels"]
    used = json.loads((ROOT / "tests" / "fixtures" / "observatory_labels.json").read_text(encoding="utf-8"))
    assert len(fx) == 40 and not (set(fx) & (set(used["labels"]) | set(used["heldout_labels"])))
    score = {"reading_depth": 0, "publication_status": 0, "replication_status": 0}
    for rid, lab in fx.items():
        for k in score:
            score[k] += RECS[rid][k] == lab[k]
    # measured 2026-12-14 (verifier alone): 38/40, 38/40, 37/40; the implementer reported 37/40, 38/40, 38/40
    assert score["reading_depth"] >= 36 and score["publication_status"] >= 36 and score["replication_status"] >= 35, score
    # the claimed accuracy range 92.5-95% is reproduced on an independent sample (within the sampling noise of n = 40)
    assert min(score.values()) / 40 >= 0.9


def test_mixed_is_documented_as_a_bundled_row_but_is_assigned_to_single_reference_rows_too():
    """The catalogue defines 'mixed' as 'a bundled row with both kinds of claim'.  R5 and AM13 cite a single paper and are 'mixed' because another sentence says something is 'not verified'."""
    single = [rid for rid, r in RECS.items() if r["reading_depth"] == "mixed" and r["bundled_references"] == 1]
    assert {"R5", "AM13"} <= set(single)


def test_priority_topics_and_foundational_authors_all_have_a_row_and_the_matches_are_real_mentions():
    cov = ob.coverage()
    assert cov["priority_missing"] == [] and cov["foundational_missing"] == []
    assert len(cov["priority"]) == 12 and len(cov["foundational"]) == 12
    for f in cov["foundational"]:
        for rid in f["matched_rows"]:
            ref = col(BY_ID[rid], "reference")
            surname = f["label"].split(" ")[0].replace("Candès", "Candes")
            assert re.search(surname[:5], ref, re.I) or f["id"] in ("avellaneda_lee", "adams_mackay"), (f["id"], rid)
    # the specification names 12 foundational author groups: each must match at least one reference column
    assert all(f["n_rows"] >= 1 for f in cov["foundational"])


def test_a_foundational_match_in_the_reference_column_is_a_real_author_not_a_title_word():
    """Greenwood, Landier, Thesmar (SY9) and Buehler et al. (OV10) are the specification's groups; check the row text, not just the count."""
    assert re.search(r"Greenwood, R", col(BY_ID["SY9"], "reference")) and re.search(r"Buehler, H", col(BY_ID["OV10"], "reference"))
    assert re.search(r"Gibbs, I", col(BY_ID["DF7"], "reference")) and re.search(r"Gneiting, T", col(BY_ID["DF1"], "reference"))
    assert re.search(r"Adams, R", col(BY_ID["RG1"], "reference")) and re.search(r"Avellaneda, M", col(BY_ID["N1"], "reference"))


# -------------------------------------------------------------------------------------------------------- rows OB1-OB4 and bibliographic checks
def test_ob_rows_state_only_what_the_abstracts_state_and_flag_what_was_not_confirmed():
    """Facts re-confirmed by the verifier on 2026-12-14 against the arXiv abstract pages and RePEc/Crossref (see the verification JSON):
    OB1 2611.34209 Zhu, Zhu, Martin, Cucuringu (q-fin.ST, v1 25 Nov 2026, v2 28 Nov 2026, no journal reference); OB2 2611.32790 Colombi, Di Francesco, Rossi (v1 24 Nov 2026, q-fin.CP primary, q-fin.RM);
    OB3 2205.05614 Cao, Chen, Farghadani, Hull, Poulos, Wang, Yuan (v1 10 May 2022, v4 4 Jan 2023); OB4 RFS 33(5):2019-2133 (2020), NBER w23394 (2017)."""
    ob1, ob2, ob3, ob4 = (col(BY_ID[i], "reference") for i in ("OB1", "OB2", "OB3", "OB4"))
    assert "arXiv:2611.34209" in ob1 and "Cucuringu" in ob1 and "v1 25 Nov 2026" in ob1 and "v2 28 Nov 2026" in ob1 and "q-fin.ST" in ob1
    assert "arXiv:2611.32790" in ob2 and "Colombi" in ob2 and "Di Francesco" in ob2 and "v1 24 Nov 2026" in ob2
    assert "arXiv:2205.05614" in ob3 and "Hull" in ob3 and "v4 4 Jan 2023" in ob3 and "not** confirmed on a publisher page" in ob3.replace("**not**", "not**") or "venue" in ob3 + col(BY_ID["OB3"], "deviations")
    assert "33(5):2019-2133" in ob4 and "23394" in ob4 and "DOI was **not** retrieved" in ob4
    for rid in ("OB1", "OB2", "OB3", "OB4"):
        assert RECS[rid]["reading_depth"] == "abstract_only" and RECS[rid]["replication_status"] == "not_implemented"
    assert RECS["OB3"]["maturity"] == "preliminary" and RECS["OB1"]["maturity"] == "preliminary"
    assert RECS["OB4"]["maturity"] == "established"


def test_ob4_does_not_claim_the_numbers_were_checked_against_the_paper():
    dev = col(BY_ID["OB4"], "deviations")
    assert "not verified against the paper" in dev
    hyp = col(BY_ID["OB4"], "hypothesis")
    assert "search-result summary" in hyp and "published count was not checked against the text" in hyp


# ----------------------------------------------------------------------- foundational rows re-verified against the originals (2026-12-14)
#: facts the verifier confirmed on 2026-12-14 against Crossref (DOI metadata), the arXiv API and the PMLR / NEJSDS / RePEc pages; the registry cell must contain every string.
#: row: (authors' family names in order, strings that must appear: venue volume(issue):pages and the identifier)
VERIFIED_AGAINST_ORIGINALS = {
    "R2": (["Ramdas", "Grünwald", "Vovk", "Shafer"], ["Statistical Science", "38(4):576–601", "10.1214/23-STS894"]),
    "R3": (["Howard", "Ramdas", "McAuliffe", "Sekhon"], ["Annals of Statistics", "49(2):1055–1080", "10.1214/20-AOS1991"]),
    "R4": (["Wang", "Ramdas"], ["JRSSB", "84(3):822–852", "10.1111/rssb.12489"]),
    "R5": (["Xu", "Ramdas"], ["AISTATS 2024", "PMLR 238:3997–4005"]),
    "R6": (["Javanmard", "Montanari", "Ramdas", "Yang", "Wainwright", "Jordan"], ["46(2):526–554", "10.1214/17-AOS1559", "arXiv:1710.00499"]),
    "R7": (["Ramdas", "Zrnic", "Wainwright", "Jordan"], ["ICML 2018", "PMLR 80:4286–4294", "arXiv:1802.09098"]),
    "R8": (["Choe", "Ramdas"], ["Operations Research", "72(4):1368–1387", "10.1287/opre.2021.0792"]),
    "R10": (["Shin", "Ramdas", "Rinaldo"], ["2(2):229–260", "arXiv:2203.03532"]),
    "RC1": (["Ledoit", "Wolf"], ["88(2):365-411", "(2004)"]),
    "RC2": (["Ledoit", "Wolf"], ["30(4):110-119", "(2004)"]),
    "RC3": (["Ledoit", "Wolf"], ["40(2):1024-1060", "(2012)", "1207.5322"]),
    "RC4": (["Ledoit", "Wolf"], ["48(5):3043-3065", "(2020)", "10.1214/19-AOS1921"]),
    "RC7": (["Fan", "Liao", "Mincheva"], ["75(4):603-680", "(2013)", "10.1111/rssb.12016", "1201.0175"]),
    "RG1": (["Adams", "MacKay"], ["arXiv:0710.3742", "(2007)"]),
    "RH4": (["Bacry", "Mastromatteo", "Muzy"], ["1(1):1550005", "(2015)", "10.1142/S2382626615500057", "1502.04592"]),
    "RH5": (["Bacry", "Muzy"], ["14(7):1147–1166", "(2014)", "10.1080/14697688.2014.897000"]),
    "RH6": (["Bacry", "Delattre", "Hoffmann", "Muzy"], ["13(1):65–77", "10.1080/14697688.2011.647054"]),
    "ML25": (["Gatheral", "Jaisson", "Rosenbaum"], ["18(6), 933-949", "(2018)", "10.1080/14697688.2017.1393551", "1410.3394"]),
    "ML44": (["Chernozhukov", "Chetverikov", "Demirer", "Duflo", "Hansen", "Newey", "Robins"], ["21(1), C1-C68", "(2018)", "10.1111/ectj.12097"]),
    "N1": (["Avellaneda", "Lee"], ["10(7), 761-782", "(2010)", "10.1080/14697680903124632"]),
    "DF1": (["Gneiting", "Raftery"], ["102(477), 359-378", "(2007)", "10.1198/016214506000001437"]),
    "DF5": (["Chernozhukov", "Fernandez-Val", "Galichon"], ["78(3), 1093-1125", "(2010)", "10.3982/ECTA7880"]),
    "DF7": (["Gibbs", "Candes"], ["2021", "arXiv:2106.00170"]),
    "DF9": (["Barber", "Candes", "Ramdas", "Tibshirani"], ["51(2), 816-845", "(2023)", "10.1214/23-AOS2276"]),
    "DF12": (["Ranjan", "Gneiting"], ["72(1), 71-91", "(2010)", "10.1111/j.1467-9868.2009.00726.x"]),
    "DF22": (["Ledoit", "Wolf"], ["2008", "15(5):850-859"]),
    "SY9": (["Greenwood", "Landier", "Thesmar"], ["115(3):471–485", "(2015)", "10.1016/j.jfineco.2014.11.006"]),
    "OV1": (["Gatheral", "Jacquier"], ["14(1):59–71", "(2014)", "10.1080/14697688.2013.819986", "1204.0646"]),
    "OV3": (["Bayer", "Friz", "Gatheral"], ["16(6):887–904", "(2016)", "10.1080/14697688.2015.1099717"]),
    "OV10": (["Buehler", "Gonon", "Teichmann", "Wood"], ["19(8):1271–1291", "(2019)", "10.1080/14697688.2019.1571683"]),
    "OB4": (["Hou", "Xue", "Zhang"], ["33(5):2019-2133", "(2020)", "23394"]),
}


def test_thirty_foundational_and_added_rows_carry_exactly_the_bibliographic_details_confirmed_against_the_originals():
    """The registry text of 31 rows covering all 12 foundational author groups (and OB4) was compared with Crossref / arXiv / PMLR / RePEc on 2026-12-14: authors (in order), venue, volume, issue,
    pages, year and identifier.  No wrong detail was found.  This offline test keeps those facts as a regression guard."""
    groups = {"Ramdas": 0, "Adams": 0, "Ledoit": 0, "Fan": 0, "Avellaneda": 0, "Bacry": 0, "Gatheral": 0, "Buehler": 0, "Greenwood": 0, "Gibbs": 0, "Gneiting": 0, "Chernozhukov": 0}
    for rid, (authors, strings) in VERIFIED_AGAINST_ORIGINALS.items():
        ref = col(BY_ID[rid], "reference")
        pos = -1
        for a in authors:                                                    # authors appear in the stated order
            i = ref.find(a, pos + 1)
            assert i > pos, (rid, a)
            pos = i
        for s in strings:
            assert s in ref, (rid, s)
        for g in groups:
            groups[g] += g in ref
    assert all(v >= 1 for v in groups.values()), groups
    assert len(VERIFIED_AGAINST_ORIGINALS) == 31


@pytest.mark.xfail(strict=True, reason="DEFECT (label accuracy): classify_publication misclassifies peer-reviewed journals it does not know: RC23 (Advances in Mathematics) is 'book_or_classical', "
                   "ML1 (Physical Review E) and ML3 (Physical Review Letters) and ML47 (IEE Proceedings F) are 'unknown', ML2 (Physical Review Letters with an arXiv number) is "
                   "'preprint_or_working_paper'; their maturity is therefore 'preliminary' (an understatement, but a wrong label: the catalogue says peer reviewed = established).")
def test_peer_reviewed_physics_and_mathematics_journals_are_labelled_peer_reviewed():
    wrong = {rid: RECS[rid]["publication_status"] for rid in ("RC23", "ML1", "ML2", "ML3", "ML47") if RECS[rid]["publication_status"] != "peer_reviewed"}
    assert wrong == {}, wrong


def test_ob3_was_confirmed_as_published_by_the_verifier_so_the_row_understates_rather_than_overstates():
    """Frontiers in Artificial Intelligence 6 (2023), doi 10.3389/frai.2023.1129370 (Crossref/Frontiers search 2026-12-14).  The row says 'not confirmed on a publisher page' and labels the record
    preliminary: safe, but now stale; pinned so the update is noticed."""
    ref = col(BY_ID["OB3"], "reference")
    assert "not** confirmed on a publisher page" in ref and "Frontiers in Artificial Intelligence" in ref
    assert RECS["OB3"]["publication_status"] == "preprint_or_working_paper" and RECS["OB3"]["maturity"] == "preliminary"


def test_a_catch_all_row_is_counted_as_a_foundational_author_row_although_it_is_not_a_paper_by_that_author():
    """OV16 ('Gatheral, J. et al. classical results used in docstrings and NOT re-verified ...') is one of the five 'Gatheral et al.' rows in the coverage; it is a catch-all, not a verified paper."""
    gath = next(f for f in ob.coverage()["foundational"] if f["id"] == "gatheral")
    assert "OV16" in gath["matched_rows"] and RECS["OV16"]["reading_depth"] in ("not_read", "mixed", "not_recorded")
