"""Annual-report textual change detection and management-discussion analysis (S15.2.22, S15.2.23).

Change detection between two versions of a report (this year's and last year's):

* ``cosine`` of term-frequency vectors, ``jaccard`` of word sets and ``change_share`` = (words deleted + words added) / (words in the old + words in the new), from a word-level diff
  (:class:`difflib.SequenceMatcher`, no auto-junk). This is the SPIRIT of the measure of Cohen, Malloy and Nguyen (2020, "Lazy Prices", Journal of Finance 75(3):1371-1415; bibliographic details
  verified by search; the abstract describes counting words added or deleted against the total) but NOT their tool or their similarity set: no replication of their numbers is claimed.
* sentence-level additions and removals, and the same measures section by section (``Item 1A`` ... headings recognised by pattern).
A change between two reports is a statement about wording, not about the business; boilerplate, reordering and a changed layout move it. A trading signal needs an out-of-sample test with the
filing date as the information date: ``text_change_signal`` stamps every value with the date the NEW report was public.

Management discussion and analysis (MD&A): the section is cut out by its headings (Item 7 up to Item 7A / 8, or "Management's Discussion and Analysis"), then measured:

* tone: counts of positive, negative and uncertainty words per 1000 words from a lexicon THE USER SUPPLIES. The Loughran-McDonald (2011) finance dictionary is the standard one (Journal of Finance
  66(1):35-65: bibliographic details were requested but not confirmed in this session) and is licensed separately, so it is not bundled; ``DEMO_LEXICON`` is a tiny illustrative list of the author, NOT that
  dictionary, for mechanism tests only (its results must not be read as finance-valid tone);
* readability: the Gunning fog index ``0.4 (words/sentences + 100 complex/words)`` with a vowel-group syllable heuristic (a word of three or more syllables is complex); forward-looking density
  (hedged and forward phrases per 1000 words), numeric density and average sentence length.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MAX_WORDS = 40_000
WORD = re.compile(r"[a-z][a-z'’-]*|\d[\d,\.]*%?", re.I)
SENT = re.compile(r"(?<=[\.\?!])\s+(?=[A-Z0-9\"“(])")
ITEM = re.compile(r"^\s*(?:part\s+[iv]+\s*[,\.-]?\s*)?item\s+(\d+[a-c]?)\s*[\.:\-–—]?\s*(.{0,120})$", re.I | re.M)
FORWARD = ("expect", "anticipate", "believe", "intend", "plan to", "may", "might", "could", "will", "should", "forecast", "outlook", "project", "estimate", "target", "continue to")
DEMO_LEXICON = {"positive": {"improved", "strong", "growth", "gain", "gains", "increase", "increased", "record", "success", "successful", "benefit", "favorable", "profitable"},
                "negative": {"decline", "declined", "loss", "losses", "weak", "weaker", "decrease", "decreased", "adverse", "impairment", "unfavorable", "litigation", "default", "restructuring"},
                "uncertainty": {"uncertain", "uncertainty", "may", "might", "could", "approximately", "possible", "risk", "risks", "volatile", "fluctuate", "unpredictable"},
                "name": "DEMO LEXICON: author's illustrative list, NOT Loughran-McDonald"}


class TextError(ValueError):
    pass


def count_words(text: str) -> int:
    """The number of words without building a list longer than needed (for caps checked before any work)."""
    if not isinstance(text, str):
        raise TextError("text must be a string")
    return sum(1 for _ in WORD.finditer(text))


def words(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TextError("text must be a string")
    w = [m.group(0).lower() for m in WORD.finditer(text)]
    if len(w) > MAX_WORDS:
        raise TextError(f"a text may have at most {MAX_WORDS} words (this has {len(w)}): cut it by section")
    return w


def cosine(a: list[str], b: list[str]) -> float:
    ca, cb = Counter(a), Counter(b)
    num = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    den = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values()))
    return num / den if den else float("nan")


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else float("nan")


MAX_EXACT_BLOCK = 1500                                                    # words per side of one replaced block diffed exactly; difflib's word diff is quadratic, so larger blocks are bounded by counts


def _word_diff(a: list[str], b: list[str]) -> tuple[int, int, bool]:
    """(words deleted, words added, approximate). Exact (difflib, no auto-junk) while both sides are at most MAX_EXACT_BLOCK words; beyond that the two sides are cut into pieces at the same fractions of
    their length and each pair is diffed exactly (linear time; an insertion that shifts the alignment across a cut is counted as change, so the result can OVERSTATE the change), flagged approximate."""
    if len(a) <= MAX_EXACT_BLOCK and len(b) <= MAX_EXACT_BLOCK:
        deleted = added = 0
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag in ("delete", "replace"):
                deleted += i2 - i1
            if tag in ("insert", "replace"):
                added += j2 - j1
        return deleted, added, False
    k = max(2, math.ceil(max(len(a), len(b)) / (MAX_EXACT_BLOCK * 0.66)))                  # both sides cut into k pieces at the same fractions of their length, each pair diffed exactly
    deleted = added = 0
    for c in range(k):
        pa, pb = a[len(a) * c // k: len(a) * (c + 1) // k], b[len(b) * c // k: len(b) * (c + 1) // k]
        d, ad, _ = _word_diff(pa, pb)
        deleted += d
        added += ad
    return deleted, added, True


def change_share(a: list[str], b: list[str]) -> dict:
    d, ad, approx = _word_diff(a, b)
    tot = len(a) + len(b)
    return {"deleted": d, "added": ad, "change_share": (d + ad) / tot if tot else float("nan"), "words_old": len(a), "words_new": len(b), "approximate": approx}


def change_share_text(old: str, new: str) -> dict:
    """The same measure for two texts in near-linear time: sentences are aligned first (a diff of a few hundred sentence keys), and only the sentences that changed are diffed word by word, so the cost grows
    with the amount of CHANGE, not with the square of the text. For small texts it equals :func:`change_share` of the word lists whenever the changed sentences are aligned the same way (a sentence-level
    alignment can keep a pair of unchanged sentences that the pure word diff would match differently, but never produces a smaller change than the longest common subsequence allows)."""
    so, sn = [words(x) for x in sentences(old)], [words(x) for x in sentences(new)]
    so, sn = [s for s in so if s], [s for s in sn if s]
    ka, kb = [" ".join(s) for s in so], [" ".join(s) for s in sn]
    deleted = added = 0
    approx = False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        d, ad, ap = _word_diff([w for s in so[i1:i2] for w in s], [w for s in sn[j1:j2] for w in s])
        deleted += d
        added += ad
        approx = approx or ap
    n_old, n_new = sum(len(s) for s in so), sum(len(s) for s in sn)
    tot = n_old + n_new
    return {"deleted": deleted, "added": added, "change_share": (deleted + added) / tot if tot else float("nan"), "words_old": n_old, "words_new": n_new, "approximate": approx}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT.split(re.sub(r"\s+", " ", text)) if len(s.strip()) > 3]


def compare(old: str, new: str, max_items: int = 30) -> dict:
    """All the change measures between an old and a new text, and the sentences that appear only in one."""
    a, b = words(old), words(new)
    if len(a) < 20 or len(b) < 20:
        raise TextError("each text needs at least 20 words")
    so, sn = sentences(old), sentences(new)
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    no, nn = {norm(s) for s in so}, {norm(s) for s in sn}
    out = {"cosine": cosine(a, b), "jaccard": jaccard(a, b), **change_share_text(old, new), "sentences_old": len(so), "sentences_new": len(sn),
           "sentences_added": [s for s in sn if norm(s) not in no][:max_items], "sentences_removed": [s for s in so if norm(s) not in nn][:max_items]}
    out["n_added_sentences"] = sum(norm(s) not in no for s in sn)
    out["n_removed_sentences"] = sum(norm(s) not in nn for s in so)
    return out


def split_sections(text: str) -> dict[str, str]:
    """Sections by 'Item N' headings (the first occurrence of each item after a heading line; a table of contents that lists the items before the body is skipped by keeping the LONGEST span of each item)."""
    marks = [(m.start(), m.group(1).upper(), m.group(2).strip()) for m in ITEM.finditer(text)]
    best: dict[str, str] = {}
    for k, (pos, item, _) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(text)
        body = text[pos:end]
        if item not in best or len(body) > len(best[item]):
            best[item] = body
    return best


def compare_sections(old: str, new: str) -> dict:
    so, sn = split_sections(old), split_sections(new)
    rows = []
    for item in sorted(set(so) & set(sn), key=lambda s: (int(re.match(r"\d+", s).group()), s)):
        a, b = words(so[item]), words(sn[item])
        if len(a) >= 20 and len(b) >= 20:
            rows.append({"item": item, "words_old": len(a), "words_new": len(b), "cosine": cosine(a, b), "change_share": change_share(a, b)["change_share"]})
    return {"sections": rows, "only_in_old": sorted(set(so) - set(sn)), "only_in_new": sorted(set(sn) - set(so))}


def text_change_signal(reports: list[dict]) -> pd.DataFrame:
    """``reports``: ``[{ticker, period_end, filed, text}]``. For each company's consecutive reports, the change between the new and the previous, stamped ``available_at`` = the day AFTER the new report was
    filed (the old report was public earlier). A report filed before its period end is refused."""
    rows = []
    byt: dict[str, list] = {}
    for k, r in enumerate(reports):
        if not isinstance(r, dict) or any(c not in r for c in ("ticker", "period_end", "filed", "text")):
            raise TextError(f"report {k} needs ticker, period_end, filed and text")
        pe, fl = pd.Timestamp(r["period_end"]), pd.Timestamp(r["filed"])
        if fl < pe:
            raise TextError(f"report {k} is filed before its period end")
        byt.setdefault(str(r["ticker"]), []).append((pe, fl, r["text"]))
    for tk, lst in byt.items():
        lst.sort()
        for (pe0, fl0, t0), (pe1, fl1, t1) in zip(lst[:-1], lst[1:]):
            if fl1 <= fl0:
                raise TextError(f"{tk}: reports must be filed in period order")
            c = compare(t0, t1, 0)
            rows.append({"ticker": tk, "period_end": pe1, "cosine": c["cosine"], "jaccard": c["jaccard"], "change_share": c["change_share"], "available_at": fl1 + pd.Timedelta(days=1)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------------------ MD&A
def extract_mdna(text: str) -> dict:
    """The MD&A of a 10-K style text: Item 7 up to Item 7A or 8; failing that the text from a 'Management's Discussion and Analysis' heading to the next Item. ``found`` is false (and the text empty) when neither is."""
    sec = split_sections(text)
    for k in ("7",):
        if k in sec and len(sec[k].split()) > 50:
            return {"found": True, "method": "item 7", "text": sec[k]}
    m = re.search(r"^\s*management[’']?s\s+discussion\s+and\s+analysis.*$", text, re.I | re.M)
    if m:
        rest = text[m.start():]
        n = ITEM.search(rest, m.end() - m.start())
        return {"found": True, "method": "heading", "text": rest[:n.start()] if n else rest}
    return {"found": False, "method": None, "text": ""}


def _syll(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(n, 1)


def readability(text: str) -> dict:
    ws = [w for w in words(text) if re.match(r"[a-z]", w)]
    ss = sentences(text)
    if len(ws) < 30 or not ss:
        raise TextError("at least 30 words are needed")
    complex_n = sum(_syll(w) >= 3 for w in ws)
    fog = 0.4 * (len(ws) / len(ss) + 100.0 * complex_n / len(ws))
    return {"words": len(ws), "sentences": len(ss), "avg_sentence_length": len(ws) / len(ss), "complex_word_share": complex_n / len(ws), "gunning_fog": fog}


def validate_lexicon(lex: dict) -> dict:
    if not isinstance(lex, dict):
        raise TextError("a lexicon is an object of word lists")
    out = {"name": str(lex.get("name", "user lexicon"))}
    for cat in ("positive", "negative", "uncertainty"):
        v = lex.get(cat, [])
        if not isinstance(v, (list, set, tuple)) or not all(isinstance(x, str) for x in v):
            raise TextError(f"lexicon[{cat!r}] must be a list of words")
        out[cat] = {x.lower() for x in v}
    if not any(out[c] for c in ("positive", "negative", "uncertainty")):
        raise TextError("the lexicon has no words")
    return out


def tone(text: str, lexicon: dict | None = None) -> dict:
    lex = validate_lexicon(lexicon if lexicon is not None else DEMO_LEXICON)
    ws = words(text)
    if len(ws) < 30:
        raise TextError("at least 30 words are needed")
    c = Counter(ws)
    per = lambda cat: 1000.0 * sum(c[w] for w in lex[cat]) / len(ws)
    pos, neg = per("positive"), per("negative")
    fwd = sum(len(re.findall(r"\b" + re.escape(p) + r"\b", text.lower())) for p in FORWARD)
    nums = sum(bool(re.match(r"\d", w)) for w in ws)
    return {"lexicon": lex["name"], "words": len(ws), "positive_per_1000": pos, "negative_per_1000": neg, "uncertainty_per_1000": per("uncertainty"), "net_tone": (pos - neg) / (pos + neg) if pos + neg > 0 else float("nan"),
            "forward_looking_per_1000": 1000.0 * fwd / len(ws), "numeric_density": nums / len(ws), "lexicon_is_demo": lex["name"].startswith("DEMO")}


def mdna_analysis(text: str, lexicon: dict | None = None, previous: str | None = None) -> dict:
    """Extract, measure and (with ``previous``) difference the MD&A: tone and readability of the section, and the change measures against last year's section."""
    m = extract_mdna(text)
    if not m["found"]:
        return {"found": False, "note": "no MD&A section was recognised (no 'Item 7' and no 'Management's Discussion and Analysis' heading)"}
    out = {"found": True, "method": m["method"], "words": len(words(m["text"])), "tone": tone(m["text"], lexicon), "readability": readability(m["text"])}
    if previous is not None:
        pm = extract_mdna(previous)
        if pm["found"]:
            out["change"] = {k: v for k, v in compare(pm["text"], m["text"], 10).items() if k in ("cosine", "jaccard", "change_share", "n_added_sentences", "n_removed_sentences")}
            pt = tone(pm["text"], lexicon)
            out["tone_change"] = {"net_tone": out["tone"]["net_tone"] - pt["net_tone"], "uncertainty_per_1000": out["tone"]["uncertainty_per_1000"] - pt["uncertainty_per_1000"],
                                  "negative_per_1000": out["tone"]["negative_per_1000"] - pt["negative_per_1000"]}
    return out


def load_fomc(directory: str | Path, limit: int | None = None) -> list[dict]:
    """The bundled real FOMC statements (``data/raw/text/fomc/YYYYMMDD.txt``): HISTORICAL public texts used ONLY to demonstrate the change detector on real language; they are not annual reports."""
    files = sorted(Path(directory).glob("*.txt"))[: limit]
    return [{"date": f.stem, "text": f.read_text(errors="ignore")} for f in files]
