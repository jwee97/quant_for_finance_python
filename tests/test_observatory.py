"""The Research Observatory's registry parser (MASTER_SPEC section 20): every table row of RESEARCH_REGISTRY.md becomes one record, nothing is invented, links to code, tests and tracker rows are
checked against the files, the labels are measured against hand-labelled samples, and the specification's priority topics and foundational authors are reported with the rows that match."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.research import observatory as ob

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / "tests" / "fixtures" / "observatory_labels.json").read_text(encoding="utf-8"))


def test_every_registry_table_row_is_one_record_and_none_is_dropped():
    text = (ROOT / "RESEARCH_REGISTRY.md").read_text(encoding="utf-8")
    ids = [m.group(1) for m in re.finditer(r"^\| ([A-Z]{1,3}\d{1,3}) \|", text, re.M)]
    recs = ob.records()
    assert [r["id"] for r in recs] == ids and len(ids) == len(set(ids)) >= 236
    assert ob.coverage()["malformed_registry_lines"] == []


def test_each_record_has_the_twenty_fields_with_a_status_and_nothing_is_invented():
    assert len(ob.FIELDS) == 20
    for r in ob.records():
        assert list(r["fields"]) == ob.FIELD_KEYS
        for key, f in r["fields"].items():
            assert f["status"] in ("recorded", "partial", "not_recorded"), (r["id"], key)
            if f["status"] == "not_recorded":
                assert f["value"] is None, (r["id"], key)
        assert r["recorded_fields"] + r["partial_fields"] + r["not_recorded_fields"] == 20


def test_fields_the_registry_does_not_state_are_not_recorded_for_every_row_without_a_labelled_fact():
    labelled = {r["id"] for r in ob.records() if "[[" in json.dumps(r["fields"])}
    for r in ob.records():
        if r["id"] in {"OB1", "OB2", "OB3", "OB4"}:
            continue
        for key in ("original_sample_period", "original_benchmark", "original_reported_results", "transaction_cost_assumptions", "economic_significance", "statistical_evidence", "dataset_requirements", "integration_opportunities"):
            assert r["fields"][key]["status"] == "not_recorded", (r["id"], key)
    assert not labelled


def test_labelled_facts_are_parsed_with_their_source_and_are_the_only_way_to_fill_those_fields():
    r = ob.get("OB1")
    sample = r["fields"]["original_sample_period"]
    assert sample["status"] == "recorded" and "2015 to 2024" in sample["value"] and "labelled fact" in sample["source"]
    assert "1.78" in r["fields"]["original_reported_results"]["value"]
    assert r["fields"]["transaction_cost_assumptions"]["status"] == "not_recorded"            # the abstract does not state costs: not guessed
    assert ob.get("OB3")["fields"]["original_reported_results"]["status"] == "not_recorded"
    assert "10.3389/frai.2023.1129370" in ob.get("OB3")["fields"]["doi_or_verified_source"]["value"]
    assert "[[" not in r["fields"]["hypothesis"]["value"] and "[[" not in r["fields"]["bibliographic_information"]["value"]


def test_the_added_rows_name_only_what_was_verified_and_are_not_claimed_replicated_or_implemented():
    for rid in ("OB1", "OB2", "OB3", "OB4"):
        r = ob.get(rid)
        assert r["replication_status"] == "not_implemented" and r["reading_depth"] == "abstract_only", rid
        assert "text **not** read" in (ob.REGISTRY.read_text(encoding="utf-8").split(f"| {rid} |")[1].split("\n")[0]), rid
    assert ob.get("OB1")["maturity"] == "preliminary"
    assert ob.get("OB3")["maturity"] == "established" and ob.get("OB3")["year"] == 2023                       # venue, volume and DOI confirmed on Crossref on 2026-12-14; the text is still unread (abstract_only)
    assert "2611.34209" in ob.get("OB1")["fields"]["doi_or_verified_source"]["value"][0]


def test_every_linked_file_and_test_exists_and_unresolved_links_are_reported_not_hidden():
    n_files = n_tests = 0
    for r in ob.records():
        for key in ("implementation_files", "tests"):
            f = r["fields"][key]
            for path in f["value"] or []:
                assert (ROOT / path).is_file(), (r["id"], path)
                n_files += key == "implementation_files"
                n_tests += key == "tests"
        for c in r["code_tokens"]:
            assert c["status"] in ("file", "symbol", "symbol_global", "ambiguous", "unresolved")
            if c["status"] in ("file", "symbol", "symbol_global"):
                assert (ROOT / c["path"]).is_file()
    assert n_files > 100 and n_tests > 100
    cov = ob.coverage()["link_integrity"]
    assert cov["code_tokens_unresolved_or_ambiguous"] > 0                                    # the gap is counted, not papered over
    assert cov["symbols_not_found"] == []


def test_a_symbol_named_in_a_row_is_found_in_the_file_it_resolves_to():
    c = ob.resolve_code_token("validation/sequential.py")
    assert c["status"] == "file" and c["path"] == "src/validation/sequential.py"
    c = ob.resolve_code_token("hawkes_diag.time_rescaling")
    assert c["status"] == "file" and c["symbol_found"] is True
    assert ob.resolve_code_token("hawkes_diag.no_such_function_xyz")["symbol_found"] is False
    assert ob.resolve_code_token("zz_not_a_module")["status"] == "unresolved"
    sym = ob.resolve_symbols([ob.resolve_code_token("validation/sequential.py"), ob.resolve_code_token("betting_e_process")])
    assert sym[1]["status"] == "symbol" and sym[1]["path"] == "src/validation/sequential.py"


def test_tracker_rows_link_through_the_registry_ids_and_ranges():
    r9 = ob.get("R9")
    assert any(t["id"].startswith("S06") for t in r9["tracker_rows"])                          # "RESEARCH_REGISTRY.md R1-R12" covers R9
    assert ob._id_tokens("RESEARCH_REGISTRY.md RC1-RC3, AM9; RH1-RH9", {"RC1", "RC2", "RC3", "AM9", "RH4", "RH10"}) == {"RC1", "RC2", "RC3", "AM9", "RH4"}
    assert all("not a statement about" in r["implementing_requirement_note"] or "No tracker" in r["implementing_requirement_note"] for r in ob.records())


def test_the_specifications_priority_topics_and_foundational_authors_are_reported_with_their_rows():
    cov = ob.coverage()
    prio = {p["id"]: p for p in cov["priority"]}
    assert len(prio) == 12 and prio["e_backtesting_es"]["matched_rows"] == ["R9"] and "RG1" in {r for p in cov["foundational"] if p["id"] == "adams_mackay" for r in p["matched_rows"]}
    assert "OB1" in prio["dynamic_residual_network_stat_arb"]["matched_rows"] and "OB2" in prio["rl_delta_vega_hedging"]["matched_rows"] and "OB4" in prio["financial_ml_replication"]["matched_rows"]
    fnd = {p["id"]: p for p in cov["foundational"]}
    assert len(fnd) == 12 and cov["foundational_missing"] == [] and cov["priority_missing"] == []
    assert fnd["gibbs_candes"]["matched_rows"] == ["DF7"] and fnd["greenwood"]["matched_rows"] == ["SY9"] and "RG4" not in fnd["gibbs_candes"]["matched_rows"]        # "Gibbs sampler" is not Gibbs and Candes
    assert fnd["chernozhukov"]["n_rows"] >= 2 and fnd["fan"]["matched_rows"] == ["RC7"]


def test_coverage_counts_add_up_and_state_that_no_paper_is_read_in_full():
    cov = ob.coverage()
    for f in cov["field_coverage"]:
        assert f["recorded"] + f["partial"] + f["not_recorded"] == cov["records"]
    assert cov["reading_depth"].get("read_in_full", 0) == 0 and cov["replication_status"].get("replicated", 0) == 0
    assert sum(cov["reading_depth"].values()) == cov["records"]
    share = {f["field"]: f["recorded_share"] for f in cov["field_coverage"]}
    assert share["original_sample_period"] < 0.05 and share["bibliographic_information"] == 1.0


@pytest.mark.parametrize("group,floor", [("labels", 0.95), ("heldout_labels", 0.9)])
def test_the_labels_agree_with_the_hand_labelled_samples(group, floor):
    recs = {r["id"]: r for r in ob.records()}
    labels = LABELS[group]
    for key in ("reading_depth", "publication_status", "replication_status"):
        ok = sum(recs[i][key] == lab[key] for i, lab in labels.items())
        assert ok / len(labels) >= floor - 0.0001, (group, key, ok, len(labels))


def test_a_bundled_row_with_both_verified_and_unverified_references_is_labelled_mixed_not_averaged():
    assert ob.classify_reading("Smith (2000) (verified by search); Jones (1999) (**NOT verified**, named from memory)") == "mixed"
    assert ob.classify_reading("X (record verified by search; volume and pages **not** verified)") == "bibliographic_only"
    assert ob.classify_reading("X (record and abstract verified)") == "abstract_only"
    assert ob.classify_reading("X (formulas (3.1) read in the published PDF; record verified)") == "read_in_part"
    assert ob.classify_reading("X (survey content not re-read in full; verified)") == "bibliographic_only"
    assert ob.classify_reading("named from memory") == "not_read" and ob.classify_reading("") == "not_recorded"
    assert ob.classify_reading("X (the paper was read in full; verified)") == "read_in_full"


def test_publication_and_replication_rules_on_small_cases():
    assert ob.classify_publication("A. B. \"T\", *Econometrica* 61(4) (1993)") == "peer_reviewed"
    assert ob.classify_publication("A. B. \"T\", arXiv:0710.3742 (2007) (arXiv record verified)") == "preprint_or_working_paper"
    assert ob.classify_publication("A. B. \"T\", arXiv:2205.05614; *Frontiers in Artificial Intelligence* (2023); **not** confirmed on a publisher page") == "preprint_or_working_paper"
    assert ob.classify_publication("Karatzas and Shreve *Brownian Motion and Stochastic Calculus*, 2nd ed., Springer (1991)") == "book_or_classical"
    assert ob.classify_replication("implemented from the paper's formulas, not replicated") == "not_replicated"
    assert ob.classify_replication("replicated the paper's Table 2") == "replicated"
    assert ob.classify_replication("NOT replicated") == "not_replicated"
    assert ob.classify_replication("framework NOT implemented") == "not_implemented" and ob.classify_replication("—") == "not_recorded"


def test_search_filters_sorts_pages_and_refuses_bad_arguments():
    all_ = ob.search(limit=200)
    assert all_["total"] == len(ob.records()) and len(all_["rows"]) == 200
    h = ob.search(q="hawkes")
    assert h["total"] >= 5 and all("hawkes" in json.dumps(ob.get(r["id"])["fields"]["bibliographic_information"]).lower() or "hawkes" in ob._haystack(ob.get(r["id"])) for r in h["rows"])
    assert ob.search(q="hawkes bacry")["total"] < h["total"]                                  # every term must match
    ab = ob.search(reading_depth="abstract_only", limit=200)
    assert ab["total"] > 0 and all(r["reading_depth"] == "abstract_only" for r in ab["rows"])
    assert {r["id"] for r in ob.search(section=20, limit=50)["rows"]} == {"OB1", "OB2", "OB3", "OB4"}
    by_year = ob.search(sort="year", descending=True, limit=10)["rows"]
    assert [r["year"] for r in by_year if r["year"]] == sorted((r["year"] for r in by_year if r["year"]), reverse=True)
    page1, page2 = ob.search(limit=5, offset=0)["rows"], ob.search(limit=5, offset=5)["rows"]
    assert not {r["id"] for r in page1} & {r["id"] for r in page2}
    assert ob.search(has_implementation=False, limit=200)["total"] == len(ob.coverage()["records_without_implementation"])
    for bad in ({"limit": 0}, {"limit": 201}, {"offset": -1}, {"sort": "nope"}, {"q": "x" * 201}):
        with pytest.raises(ValueError):
            ob.search(**bad)


def test_the_parser_is_deterministic_and_reads_the_file_on_every_signature_change(tmp_path, monkeypatch):
    a, b = ob.records(), ob.records()
    assert a is b
    text = "## Test section (section 8)\n\n| # | Reference (verified against) | Hypothesis / result used | Implementation | Tests | Reproducibility | Deviations and limits |\n|---|---|---|---|---|---|---|\n" \
           "| T1 | Doe, J. \"A paper\", *Annals of Statistics* 1(1) (2001), doi:10.1000/xyz (record verified) | a [[Original sample: 1990-2000 (abstract)]] claim | `validation/sequential.py` | `tests/test_observatory.py` | not replicated | none |\n" \
           "| T2 | Roe (2002) (**NOT verified**, named from memory) | claim | `no/such/file.py` | `tests/no_such_test.py` | not replicated | limits |\n"
    rows = ob._parse_registry_text(text)
    assert [r["id"] for r in rows] == ["T1", "T2"]
    rec = ob._build(rows[0], {}, [], {})
    assert rec["spec_sections"] == [8] and rec["fields"]["original_sample_period"]["value"] == "1990-2000 (abstract)" and rec["fields"]["doi_or_verified_source"]["value"] == ["10.1000/xyz"]
    assert rec["fields"]["tests"]["value"] == ["tests/test_observatory.py"] and rec["fields"]["implementation_files"]["value"] == ["src/validation/sequential.py"]
    bad = ob._build(rows[1], {}, [], {})
    assert bad["reading_depth"] == "not_read" and bad["fields"]["tests"]["status"] == "partial" and "no_such_test" in bad["fields"]["tests"]["note"] and bad["fields"]["implementation_files"]["status"] == "partial"


def test_garbage_in_a_registry_does_not_crash_the_parser():
    junk = "| # | Reference |\n|---|---|\n| X1 | a | b |\n| not an id | zz |\n|||\n## \n| ID | Used for |\n| ZZ9 | only |\n" + "\x00" * 5 + "\n| R1 |\n"
    rows = ob._parse_registry_text(junk)
    assert [r["id"] for r in rows] == ["ZZ9"]
    assert ob._malformed_lines(junk) != []


def test_a_year_is_read_only_from_a_recognised_citation_position_and_is_otherwise_not_recorded():
    cases = {
        'Bun, J. "Cleaning large correlation matrices", *Physics Reports* 666:1-109, arXiv:1610.08104': None,          # neither the number 1610 nor the id's YYMM is a publication year
        'Hou, K. "Replicating Anomalies", *RFS* 33(5):2019-2133 (2020); NBER working paper 23394 (2017)': 2020,       # the working paper's year is secondary
        'Andrews, D. *Econometrica* 61(4):821-856 (1993); corrigendum 71(1):395-397 (2003)': 1993,
        'Krogh, A. "Neural Network Ensembles", NIPS 7 (published 1995), pp. 231-238': 1995,
        'Giles, M. Smoking adjoints. Risk, Jan. 2006': 2006,
        'Gretton, A. "Kernel test", ICLR 2017, arXiv:1610.06545; Lopez-Paz, D. (2012)': None,                           # two references with different years
        'White (2000) *Econometrica*; Hansen (2005) *JBES*': None,
        'Pages 1601-1610 and 1705 only, doi:10.1000/1705': None,
        'No year at all': None,
    }
    for text, want in cases.items():
        assert ob.parse_year(text)[0] == want, text
        assert (ob.parse_year(text)[1] is None) == (want is not None)
    for r in ob.records():
        if r["year"] is not None:
            ref = r["fields"]["bibliographic_information"]["value"]
            assert 1900 <= r["year"] <= 2030 and (str(r["year"]) in ref or f"arXiv:{str(r['year'])[2:]}" in ref), r["id"]
        else:
            assert r["year_note"], r["id"]
    for rid, year in (("RC6", 2017), ("ML23", 2019), ("N7", 2017), ("R1", 2024), ("OB4", 2020), ("AM14", 2015), ("AM10", None), ("DL2", None)):
        assert ob.get(rid)["year"] == year, rid


def test_sorting_by_year_puts_undated_rows_last_in_both_directions():
    for desc in (False, True):
        ys = [r["year"] for r in ob.search(sort="year", descending=desc, limit=200)["rows"]] + [r["year"] for r in ob.search(sort="year", descending=desc, limit=200, offset=200)["rows"]]
        dated = [y for y in ys if y is not None]
        assert ys[: len(dated)] == dated == sorted(dated, reverse=desc) and all(y is None for y in ys[len(dated):])


def test_every_displayed_partial_text_is_one_verbatim_clause_of_one_registry_cell():
    text = ob.REGISTRY.read_text(encoding="utf-8")
    rows = {r["id"]: r for r in ob._parse_registry_text(text)}
    n = 0
    for r in ob.records():
        for key in ("assumptions", "mathematical_formulation"):
            f = r["fields"][key]
            if f["status"] == "partial":
                n += 1
                cells = [v for k, v in rows[r["id"]].items() if isinstance(v, str)]
                assert sum(f["value"] in c for c in cells) >= 1, (r["id"], key)
    assert n > 20
    assert ob.get("X8")["fields"]["assumptions"]["value"] == "The coefficient is an assumption unless calibrated"
    assert ob._clause("one. two assumed; three", r"assum") == "two assumed" and ob._clause("[[Assumptions: x]] assumed", r"assum") is None


def test_a_negated_statement_of_reading_is_not_a_reading():
    assert ob.classify_reading("formula transcribed from the paper; the paper's text was not re-read in this session (record verified)") == "bibliographic_only"
    assert ob.classify_reading("formula as recalled; formula not re-read in this session (verified by search)") == "bibliographic_only"
    assert ob.classify_reading("(formulas (3.1), (4.3) read in the published PDF; verified)") == "read_in_part"
    assert ob.get("RC1")["reading_depth"] == "bibliographic_only" and ob.get("RC6")["reading_depth"] == "bibliographic_only"
    assert ob.facets()["reading_depth"].get("read_in_part") == 6
    assert ob.classify_reading("X (verified); Y (**NOT verified**)", bundled=True) == "mixed" and ob.classify_reading("X (verified; a later extension **NOT verified**)", bundled=False) == "bibliographic_only"


def test_peer_reviewed_journals_the_rules_did_not_know_are_recognised_and_magazines_are_not():
    for rid in ("RC23", "ML1", "ML2", "ML3", "ML47"):
        assert ob.get(rid)["publication_status"] == "peer_reviewed" and ob.get(rid)["maturity"] == "established", rid
    for rid in ("OV15", "OV6", "ML50", "FL14"):
        assert ob.get(rid)["publication_status"] == "unknown", rid
    assert ob.get("FL13")["publication_status"] == "book_or_classical"                          # a bold "**NOT verified**" is not an italic book title


def test_rows_that_say_nothing_about_replication_are_not_labelled_not_replicated():
    for rid in ("R11", "DL2"):
        assert ob.get(rid)["replication_status"] == "not_recorded", rid


def test_a_catch_all_row_is_listed_apart_from_the_foundational_authors_rows():
    g = next(f for f in ob.coverage()["foundational"] if f["id"] == "gatheral")
    assert "OV16" not in g["matched_rows"] and g["excluded_unverified_rows"] == ["OV16"]


def test_the_documentation_numbers_are_the_ones_the_scripts_compute():
    """docs/research_observatory.md carries its numbers between markers; scripts/observatory_report.py --write-docs rewrites them.  Stale numbers fail here (and the fix is that one command)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("observatory_report", ROOT / "scripts" / "observatory_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.write_docs(check=True) == [], "run: python scripts/observatory_report.py --write-docs"
    doc = (ROOT / "docs" / "research_observatory.md").read_text(encoding="utf-8")
    m = __import__("re").search(r"<!--k:tracker_cited-->(\d+) records are cited", doc)
    assert m and int(m.group(1)) == ob.coverage()["records_with_tracker_rows"]


def test_bundled_references_counts_distinct_papers_not_identifiers():
    assert ob.count_papers('Fan, J. "T", *JRSS B* 75(4) (2013), doi:10.1111/rssb.12016; arXiv 1201.0175 (verified)') == 1                      # DOI and arXiv of one paper
    assert ob.count_papers('Wang, Q. "E-backtesting", arXiv:2209.00991; published in *Management Science* (DOI 10.1287/x; volume not verified)') == 1
    assert ob.count_papers("Benjamini-Hochberg (JRSS B 57(1), 1995), Benjamini-Yekutieli (Ann. Stat. 29(4), 2001), Holm (Scand. J. Stat. 6, 1979), White (Econometrica 68(5), 2000)") == 4
    assert ob.count_papers('Andrews, D. *Econometrica* 61(4) (1993); corrigendum 71(1):395-397 (2003)') == 1                                        # a corrigendum is not another paper
    assert ob.count_papers('Hou, K. "Replicating Anomalies", *RFS* 33(5) (2020); NBER working paper 23394 (2017)') == 1
    assert ob.count_papers('Kupiec, P. (1995) Techniques; Christoffersen, P. (1998) Evaluating interval forecasts') == 2
    single = ("RC7", "RG4", "RH4", "ML13", "ML16", "ML25", "ML27", "ML28", "ML32", "ML56", "N2", "N5", "DF12", "OV1", "OB3", "R9", "ML14")
    assert [rid for rid in single if ob.get(rid)["bundled_references"] != 1] == []
    assert ob.get("AM5")["bundled_references"] >= 4 and ob.get("RH9")["bundled_references"] >= 4 and ob.get("RC23")["bundled_references"] == 3


def test_rows_that_state_a_reading_or_a_search_record_are_not_under_labelled():
    assert ob.classify_reading("(working-paper text read: Proposition 1, eq. (8)-(10); record verified)") == "read_in_part"
    assert ob.classify_reading("(record by search; text **not** read)") == "bibliographic_only"
    assert ob.classify_reading("verified (a different paper of the same year exists)") == "bibliographic_only"
    assert ob.classify_reading("(**NOT verified**, named from memory)") == "not_read"                       # a plain 'verified' must not rescue an unverified row
    assert ob.classify_reading("(not re-verified here)") == "not_read" and ob.classify_reading("(text not read)") == "not_recorded"
    for rid, want in (("SY7", "read_in_part"), ("FL10", "bibliographic_only"), ("RH1", "bibliographic_only")):
        assert ob.get(rid)["reading_depth"] == want, rid


def test_a_trade_magazine_is_labelled_the_same_in_every_row():
    magazine = {rid: ob.get(rid)["publication_status"] for rid in ("RC21", "AM8", "ML50", "OV7", "OV15", "OV6")}
    assert set(magazine.values()) == {"unknown"}, magazine                                                 # Risk, Wilmott and a bank's notes: practitioner publications, not peer reviewed
    assert ob.get("SY17")["publication_status"] == "peer_reviewed"                                          # the *Journal of Risk* is a journal
    assert ob.classify_publication('A. B. "T", *Risk* 13(1):92-95 (2000)') == "unknown" and ob.classify_publication("A. B. T. Risk, January 2006") == "unknown"
    assert ob.classify_publication('A. B. "T", *Journal of Risk* 3(2):5-39 (2001)') == "peer_reviewed"
