"""Independent behavioural verification of the REUSED ingestion modules that S15.1.03 (XBRL / inline XBRL), S15.1.04 (PDF table extraction) and S15.1.05 (manual filing ingestion) depend on. Inputs are built here from
the iXBRL / PDF specifications, not taken from the existing test fixtures."""

from __future__ import annotations

import pytest

from src.fundamentals import manual
from src.fundamentals.errors import FundamentalsError
from src.fundamentals.importer import pdf, xbrl

HEAD = ('<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xbrli="http://www.xbrl.org/2003/instance" '
        'xmlns:us-gaap="http://fasb.org/us-gaap/2023" xmlns:dei="http://xbrl.sec.gov/dei/2023" xmlns:iso4217="http://www.xbrl.org/2003/iso4217" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
        'xmlns:ixt="http://www.xbrl.org/inlineXBRL/transformation/2020-02-12"><body><div style="display:none"><ix:header><ix:resources>')
CTX = ('<xbrli:context id="{id}"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">0000000001</xbrli:identifier>{seg}</xbrli:entity><xbrli:period>{period}</xbrli:period></xbrli:context>')
DUR = "<xbrli:startDate>{s}</xbrli:startDate><xbrli:endDate>{e}</xbrli:endDate>"
SEG = '<xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">x:AMember</xbrldi:explicitMember></xbrli:segment>'
UNITS = '<xbrli:unit id="USD"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit><xbrli:unit id="EUR"><xbrli:measure>iso4217:EUR</xbrli:measure></xbrli:unit>'


def doc(facts: str, doc_type="10-K", focus="FY", end="December 31, 2023", extra_ctx="") -> bytes:
    ctx = (CTX.format(id="FY23", seg="", period=DUR.format(s="2023-01-01", e="2023-12-31")) + CTX.format(id="FY22", seg="", period=DUR.format(s="2022-01-01", e="2022-12-31"))
           + CTX.format(id="I23", seg="", period="<xbrli:instant>2023-12-31</xbrli:instant>") + CTX.format(id="SEG", seg=SEG, period=DUR.format(s="2023-01-01", e="2023-12-31"))
           + CTX.format(id="Q4", seg="", period=DUR.format(s="2023-10-01", e="2023-12-31")) + extra_ctx)
    cover = (f'<ix:nonNumeric name="dei:DocumentType" contextRef="FY23">{doc_type}</ix:nonNumeric><ix:nonNumeric name="dei:DocumentPeriodEndDate" contextRef="FY23">{end}</ix:nonNumeric>'
             f'<ix:nonNumeric name="dei:DocumentFiscalPeriodFocus" contextRef="FY23">{focus}</ix:nonNumeric><ix:nonNumeric name="dei:EntityRegistrantName" contextRef="FY23">Test Co</ix:nonNumeric>')
    return (HEAD + ctx + UNITS + "</ix:resources></ix:header></div>" + cover + facts + "</body></html>").encode()


def nf(name, ctx, unit, text, **attrs):
    a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f'<ix:nonFraction name="us-gaap:{name}" contextRef="{ctx}" unitRef="{unit}" {a}>{text}</ix:nonFraction>'


def test_inline_xbrl_scale_sign_formats_contexts_and_currency_are_read_as_the_specification_says():
    facts = "".join([nf("Revenues", "FY23", "USD", "1,234", scale=3), nf("Revenues", "FY22", "USD", "1,100", scale=3), nf("NetIncomeLoss", "FY23", "USD", "56", scale=3, sign="-"),
                     nf("Assets", "I23", "USD", "1.5", scale=6, format="ixt:num-dot-decimal"), nf("Revenues", "SEG", "USD", "999", scale=3), nf("CostOfRevenue", "FY23", "EUR", "77", scale=3),
                     nf("LongTermDebtNoncurrent", "I23", "USD", "-", format="ixt:fixed-zero"), nf("Liabilities", "I23", "USD", "2.345,5", scale=3, format="ixt:num-comma-decimal"),
                     nf("OperatingIncomeLoss", "Q4", "USD", "9", scale=3)])
    r = xbrl.extract(doc(facts), "0001234567-24-000001.htm")
    assert r["method"] == "ixbrl" and r["accession"] == "0001234567-24-000001" and r["currency"] == "USD" and r["document_type"] == "10-K"
    assert len(r["periods"]) == 1 and r["periods"][0]["fiscal_period"] == "FY" and r["periods"][0]["period_end"] == "2023-12-31"
    v = r["periods"][0]["values"]
    assert v["revenue"] == 1_234_000.0                                    # scale 3; the prior-year context and the segment context are not the reporting period's consolidated figure
    assert v["net_income"] == -56_000.0                                   # sign="-" negates
    assert v["total_assets"] == 1_500_000.0 and v["long_term_debt"] == 0.0 and v["total_liabilities"] == 2_345_500.0
    assert "cost_of_revenue" not in v                                      # a EUR fact in a USD filing is not mixed in
    assert "operating_income" not in v                                     # a fourth-quarter slice of a 10-K is not the year
    assert r["periods"][0]["sources"]["revenue"]["tag"] == "us-gaap:Revenues" and r["periods"][0]["sources"]["revenue"]["context"] == "FY23"
    both = xbrl.extract(doc(facts), "x.htm", comparatives=True)
    assert {p["period_end"] for p in both["periods"]} >= {"2023-12-31", "2022-12-31"}
    assert [p["values"]["revenue"] for p in both["periods"] if p["period_end"] == "2022-12-31"] == [1_100_000.0]


def test_inline_xbrl_nil_facts_zero_dash_and_non_filings_are_handled_and_refused():
    facts = nf("Revenues", "FY23", "USD", "5", scale=0) + '<ix:nonFraction name="us-gaap:Assets" contextRef="I23" unitRef="USD" xsi:nil="true" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"/>'
    r = xbrl.extract(doc(facts), "a.htm")
    assert r["periods"][0]["values"] == {"revenue": 5.0}
    with pytest.raises(FundamentalsError):
        xbrl.extract(b"<html><body><p>no tagged numbers here</p></body></html>", "a.htm")
    with pytest.raises(Exception) as e:                                                                  # not a FundamentalsError but a raw lxml error: only reachable by calling extract directly (the pipeline sniffs first)
        xbrl.extract(b"\x00\x01 not xml at all", "a.htm")
    assert type(e.value).__name__ == "XMLSyntaxError"
    assert xbrl.looks_like_xbrl(doc(facts)) and not xbrl.looks_like_xbrl(b"<html><body>hello</body></html>")


def test_xbrl_number_parser_follows_the_transformation_rules():
    n = xbrl._number
    assert n("1,234", 3, None, None) == 1_234_000.0 and n("1,234", 0, "-", None) == -1234.0 and n("1.234,56", 0, None, "ixt:num-comma-decimal") == 1234.56
    assert n("15 170", 0, None, "ixt:num-comma-decimal") == 15170.0 and n("-", 0, None, "ixt:zerodash") == 0.0 and n("abc", 0, None, None) is None and n("2", -2, None, None) == 0.02


@pytest.mark.xfail(strict=True, reason="OBSERVATION (minor, deviates from the iXBRL specification): a displayed '(300)' INSIDE an ix:nonFraction without sign='-' is read as -300; in inline XBRL the sign of a fact is carried only "
                                      "by the sign attribute, so such a tag is a filer error that the reader silently turns into a negative number instead of refusing or flagging it")
def test_parentheses_inside_a_fact_without_a_sign_attribute_are_not_a_negative_value():
    r = xbrl.extract(doc(nf("StockholdersEquity", "I23", "USD", "(300)", scale=3) + nf("Revenues", "FY23", "USD", "5")), "a.htm")
    assert r["periods"][0]["values"].get("shareholders_equity", 300_000.0) == 300_000.0


def _pdf(lines, header="Year ended December 31, 2023 2022", title="Consolidated Statements of Income (in millions, except per share data)"):
    pm = pytest.importorskip("pymupdf")
    d = pm.open()
    p = d.new_page()
    y = 80
    for t in ("Acme Corp", title, header):
        p.insert_text((60, y), t, fontsize=11)
        y += 20
    for label, a, b in lines:
        p.insert_text((60, y), label, fontsize=11)
        p.insert_text((330, y), a, fontsize=11)
        p.insert_text((430, y), b, fontsize=11)
        y += 18
    return d.tobytes()


def test_pdf_table_extraction_reads_the_right_column_sign_unit_and_keeps_the_page_and_line():
    out = pdf.extract(_pdf([("Revenue", "1,234.5", "1,100.0"), ("Cost of revenue", "700.0", "650.0"), ("Net income", "120.5", "(90.0)"), ("Total assets", "5,000.0", "4,800.0")]))
    by = {p["period_end"]: p for p in out["periods"]}
    assert set(by) == {"2023-12-31", "2022-12-31"}
    assert by["2023-12-31"]["values"] == {"revenue": 1234.5, "cost_of_revenue": 700.0, "net_income": 120.5, "total_assets": 5000.0}
    assert by["2022-12-31"]["values"] == {"revenue": 1100.0, "cost_of_revenue": 650.0, "net_income": -90.0, "total_assets": 4800.0}      # parentheses mean negative in a PDF table
    s = by["2023-12-31"]["sources"]["revenue"]
    assert s["page"] == 1 and s["unit"] == "millions" and "Revenue 1,234.5 1,100.0" in s["text"] and s["method"] == "pdf-text"
    assert any("review" in n for n in out["notes"])


def test_pdf_with_no_text_layer_is_refused_or_ocr_rather_than_guessed_and_unknown_lines_are_ignored():
    pm = pytest.importorskip("pymupdf")
    blank = pm.open()
    blank.new_page()
    try:
        out = pdf.extract(blank.tobytes())
    except FundamentalsError:
        pass                                                                                           # refused: no digits are invented
    else:                                                                                              # an OCR engine is installed: it must then have found nothing it could use
        assert not out["periods"]
    with pytest.raises(FundamentalsError):
        pdf.extract(_pdf([("Number of employees", "12,000", "11,000"), ("Weather", "sunny", "rainy")]))


def test_manual_entry_flags_a_broken_balance_sheet_and_a_future_period_and_reads_numbers_like_an_accountant():
    ok = {"units": {"money": "millions", "shares": "millions"}, "currency": "USD", "periods": [{"fiscal_period": "FY", "period_end": "2022-12-31", "filing_date": "2023-02-15",
                                                                                              "values": {"revenue": 100.0, "total_assets": 500.0, "total_liabilities": 300.0, "shareholders_equity": 200.0}}]}
    r = manual.check_entry(ok)
    assert not any(i["level"] == "error" for i in r["issues"])
    bad = {**ok, "periods": [{**ok["periods"][0], "values": {**ok["periods"][0]["values"], "shareholders_equity": 120.0}}]}
    r = manual.check_entry(bad)
    assert any("equity" in i["message"].lower() or "balance" in i["message"].lower() or "assets" in i["message"].lower() for i in r["issues"])
    future = {**ok, "periods": [{**ok["periods"][0], "period_end": "2099-12-31"}]}
    assert any(i["level"] == "error" for i in manual.check_entry(future)["issues"])
    assert manual.parse_number("(1,234)") == -1234.0 and manual.parse_number("1,234") == 1234.0
    with pytest.raises(ValueError):
        manual.parse_number("abc")
    with pytest.raises(FundamentalsError):
        manual.check_entry({"periods": []})
