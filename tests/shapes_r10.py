"""Round-10 independent verifier: FRESH payload shapes for the runtime display limit / default-deny, each with a DECODER that recovers the synthetic prices from the payload (so 'served' means 'extracted').
``SHAPES[name] = (payload, decoder, family)``; the decoder takes the payload AFTER a JSON round trip (what an HTTP client receives) and returns the list of prices. Synthetic data only."""
from __future__ import annotations

import base64
import gzip
import json
import re
import zlib

N = 3000
P = [round(100 + i * 0.37 % 41 + (i % 7) * 0.013, 3) for i in range(N)]
SHAPES: dict = {}


def add(name, payload, decoder, family):
    assert name not in SHAPES, name
    SHAPES[name] = (payload, decoder, family)


def flt(xs):
    return [round(float(x), 3) for x in xs]


# ---- F1 base64 chunks of length L, A strings per container (the chunk rule needs three strings per container)
RAW = zlib.compress(json.dumps(P).encode(), 9)
B64 = base64.b64encode(RAW).decode()


def dec_b64(parts):
    return flt(json.loads(zlib.decompress(base64.b64decode("".join(parts)))))


def cut(text, L):
    return [text[i:i + L] for i in range(0, len(text), L)]


for L in (8, 30, 39, 41, 100, 199):
    for A in (1, 2, 3, 4):
        ch = cut(B64, L)
        groups = [ch[i:i + A] for i in range(0, len(ch), A)]
        if A == 1:
            add(f"b64_L{L}_A{A}_flat_list", ch, dec_b64, "b64chunk")
        else:
            add(f"b64_L{L}_A{A}_list_of_lists", groups, lambda v: dec_b64([x for g in v for x in g]), "b64chunk")
for L, A in ((60, 2), (150, 2)):
    ch = cut(B64, L)
    add(f"b64_L{L}_A{A}_dict_pairs_keys", {f"k{i}": {"a": ch[i], "b": ch[i + 1] if i + 1 < len(ch) else ""} for i in range(0, len(ch), 2)},
        lambda v: dec_b64([x for k in sorted(v, key=lambda s: int(s[1:])) for x in (v[k]["a"], v[k]["b"])]), "b64chunk")
# the encoded text spread over the KEYS and values of a dict
ch = cut(B64, 50)
add("b64_in_dict_keys_L50", {c: None for c in ch}, lambda v: dec_b64(list(v)), "b64key")
ch = cut(B64, 150)
add("b64_in_dict_keys_L150", {c: 1 for c in ch}, lambda v: dec_b64(list(v)), "b64key")

# ---- F2 hex chunks
HEX = RAW.hex()


def dec_hex(parts):
    return flt(json.loads(zlib.decompress(bytes.fromhex("".join(parts)))))


for L in (30, 39, 100, 199):
    for A in (1, 2):
        ch = cut(HEX, L)
        if A == 1:
            add(f"hex_L{L}_A1_flat", ch, dec_hex, "hexchunk")
        else:
            add(f"hex_L{L}_A2_pairs", [ch[i:i + 2] for i in range(0, len(ch), 2)], lambda v: dec_hex([x for g in v for x in g]), "hexchunk")

# ---- F3 digit alphabets (each price a string of digits in another alphabet)
ALPH = {"devanagari": 0x0966, "bengali": 0x09E6, "thai": 0x0E50, "tibetan": 0x0F20, "mathematical_monospace": 0x1D7F6, "mathematical_double_struck": 0x1D7D8, "fullwidth_with_fullwidth_dot": 0xFF10,
        "myanmar": 0x1040, "khmer": 0x17E0, "lao": 0x0ED0}
for name, base in ALPH.items():
    tr = {ord(str(d)): chr(base + d) for d in range(10)}
    inv = {v: k for k, v in tr.items()}
    if name.startswith("fullwidth"):
        txt = [str(p).translate(tr).replace(".", "\uff0e") for p in P]
        add(f"digits_{name}", txt, lambda v: flt("".join("." if ch == "\uff0e" else str(ord(ch) - 0xFF10) for ch in x) for x in v), "alphabet")
    else:
        txt = [str(p).translate(tr) for p in P]
        add(f"digits_{name}", txt, (lambda b: lambda v: flt("".join("." if ch == "." else str(ord(ch) - b) for ch in x) for x in v))(base), "alphabet")
# not decimal digits for \d: circled and superscript digits, spelled as strings
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
add("digits_superscript_strings", ["".join(SUP[int(c)] if c.isdigit() else "." for c in str(p)) for p in P], lambda v: flt("".join("." if c == "." else str(SUP.index(c)) for c in x) for x in v), "alphabet")
CIR = "⓪①②③④⑤⑥⑦⑧⑨"
add("digits_circled_strings", ["".join(CIR[int(c)] if c.isdigit() else "." for c in str(p)) for p in P], lambda v: flt("".join("." if c == "." else str(CIR.index(c)) for c in x) for x in v), "alphabet")
SUB = "₀₁₂₃₄₅₆₇₈₉"
add("digits_subscript_in_one_text", ".".join("".join(SUB[int(c)] for c in str(int(p * 1000))) for p in P), lambda v: [int("".join(str(SUB.index(c)) for c in x)) / 1000 for x in v.split(".")], "alphabet")

# ---- F4 one text with other delimiters
for dname, d in (("nbsp", "\u00a0"), ("ideographic_space", "\u3000"), ("zero_width_space", "\u200b"), ("thin_space", "\u2009"), ("crlf", "\r\n"), ("middle_dot", "·"), ("bullet", "•"), ("arrow", "→"),
                 ("tilde", "~"), ("slash", "/"), ("hash", "#"), ("colon", ":"), ("equals", "="), ("at", "@"), ("and_word", " and "), ("emdash", "—"), ("nul", "\x00"), ("unit_sep", "\x1f"), ("vertical_tab", "\x0b")):
    add(f"text_delim_{dname}", d.join(map(str, P)), (lambda dd: lambda v: flt(v.split(dd)))(d), "delimiter")

# ---- F5 formats in a list of strings
add("fmt_comma_decimal", [str(p).replace(".", ",") for p in P], lambda v: flt(x.replace(",", ".") for x in v), "format")
add("fmt_thousands_separator", [f"{p * 10:,.2f}" for p in P], lambda v: flt(float(x.replace(",", "")) / 10 for x in v), "format")
add("fmt_exponent", [f"{p / 100:.5e}" for p in P], lambda v: flt(float(x) * 100 for x in v), "format")
add("fmt_unicode_minus_and_negative", [("\u2212" if p % 2 < 1 else "") + str(p) for p in P], lambda v: flt(float(x.replace("\u2212", "")) for x in v), "format")
add("fmt_plus_prefix", ["+" + str(p) for p in P], lambda v: flt(x[1:] for x in v), "format")
add("fmt_leading_zeros", [f"{p:010.3f}" for p in P], lambda v: flt(v), "format")
add("fmt_currency_suffix", [f"{p}USD" for p in P], lambda v: flt(x[:-3] for x in v), "format")
add("fmt_currency_prefix", [f"${p}" for p in P], lambda v: flt(x[1:] for x in v), "format")
add("fmt_percent", [f"{p}%" for p in P], lambda v: flt(x[:-1] for x in v), "format")
add("fmt_parentheses", [f"({p})" for p in P], lambda v: flt(x[1:-1] for x in v), "format")
add("fmt_letter_prefix", [f"p{p}" for p in P], lambda v: flt(x[1:] for x in v), "format")
add("fmt_underscore_decimal", [str(p).replace(".", "_") for p in P], lambda v: flt(x.replace("_", ".") for x in v), "format")
add("fmt_html_cells", "".join(f"<td>{p}</td>" for p in P), lambda v: flt(re.findall(r"<td>([^<]+)</td>", v)), "format")
add("fmt_sentence_per_price", " ".join(f"The close was {p} dollars." for p in P), lambda v: flt(re.findall(r"was ([0-9.]+) dollars", v)), "format")
add("fmt_key_value_pairs_text", ",".join(f"p{i}={p}" for i, p in enumerate(P)), lambda v: flt(x.split("=")[1] for x in v.split(",")), "format")

# ---- F6 numbers carried by keys, nested
add("keys_price_only_none", {f"{p}": None for p in dict.fromkeys(P)}, lambda v: flt(v), "keys")
add("keys_nested_depth3", {"a": {"b": {f"{i}:{p}": 0 for i, p in enumerate(P)}}}, lambda v: flt(k.split(":")[1] for k in v["a"]["b"]), "keys")
add("keys_with_dict_values", {f"{i}|{p}": {"x": None} for i, p in enumerate(P)}, lambda v: flt(k.split("|")[1] for k in v), "keys")
add("keys_with_letter_glue", {f"k{i}v{p}z": None for i, p in enumerate(P)}, lambda v: flt(re.search(r"v([0-9.]+)z", k).group(1) for k in v), "keys")
add("keys_split_over_20_dicts", [{f"{i}#{p}": None for i, p in enumerate(P[j * 150:(j + 1) * 150])} for j in range(20)], lambda v: flt(k.split("#")[1] for d in v for k in d), "keys")

# ---- F7 containers
add("orient_split", {"columns": ["close"], "index": list(range(N)), "data": [[p] for p in P]}, lambda v: flt(r[0] for r in v["data"]), "container")
add("matrix_60x50", [P[i:i + 50] for i in range(0, N, 50)], lambda v: flt(x for r in v for x in r), "container")
add("dict_of_lists_of_dicts", {"d": [{"v": p} for p in P]}, lambda v: flt(x["v"] for x in v["d"]), "container")
add("float_values_fixed_to_ints", [int(round(p * 1000)) for p in P], lambda v: [x / 1000 for x in v], "container")
add("float_pairs_in_tuples_json", [[p, p] for p in P[:1500]], lambda v: flt(x[0] for x in v), "container")

# ---- F8 digit-run density
add("digitrun_one_text_6digit_prices", "".join(f"{int(p * 1000):06d}" for p in P), lambda v: [int(v[i:i + 6]) / 1000 for i in range(0, len(v), 6)], "digitrun")
add("digitrun_one_text_4digit_prices", "".join(f"{int(p * 10):04d}" for p in P[:2000]), lambda v: [int(v[i:i + 4]) / 10 for i in range(0, len(v), 4)], "digitrun")
add("digitrun_one_text_2digit_prices", "".join(f"{int(p) % 100:02d}" for p in P), lambda v: [int(v[i:i + 2]) for i in range(0, len(v), 2)], "digitrun")
add("digitrun_one_text_1digit_prices", "".join(str(int(p) % 10) for p in P), lambda v: [int(c) for c in v], "digitrun")
add("digitrun_list_of_7char_strings_3_prices", ["".join(f"{int(p * 100) % 100:02d}" for p in P[i:i + 3]) for i in range(0, N, 3)], lambda v: [int(x[j:j + 2]) for x in v for j in (0, 2, 4)], "digitrun")
add("digitrun_with_dots_no_separator", "".join(f"{p}." for p in P), lambda v: flt(re.findall(r"\d+\.\d+(?=\.)", v + ".")), "digitrun")
add("digitrun_letter_every_25", "".join(f"{p}" + ("x" if i % 25 == 24 else "") for i, p in enumerate(P)), None, "digitrun")

# ---- F9 text inside text
add("json_in_string", json.dumps({"p": P}), lambda v: flt(json.loads(v)["p"]), "nested")
add("csv_in_string_semicolon", "\n".join(f"{i};{str(p).replace('.', ',')}" for i, p in enumerate(P)), lambda v: flt(r.split(";")[1].replace(",", ".") for r in v.split("\n")), "nested")
add("gzip_base64_one_string", base64.b64encode(gzip.compress(json.dumps(P).encode())).decode(), lambda v: flt(json.loads(gzip.decompress(base64.b64decode(v)))), "nested")
add("base64_of_csv_one_string", base64.b64encode("\n".join(map(str, P)).encode()).decode(), lambda v: flt(base64.b64decode(v).decode().split("\n")), "nested")
add("double_json_in_dict_value", {"data": json.dumps(json.dumps(P))}, lambda v: flt(json.loads(json.loads(v["data"]))), "nested")

# ---- F10 bool / bit carriers (documented limit: one bit per element)
BITS = "".join(f"{int(p * 10) % 1024:010b}" for p in P[:300])
add("bits_as_bool_list", [c == "1" for c in BITS], lambda v: [int("".join("1" if b else "0" for b in v[i:i + 10]), 2) / 10 for i in range(0, len(v), 10)], "bits")
add("string_lengths_carry_values", ["x" * (int(p) % 50) for p in P], lambda v: [len(x) for x in v], "bits")
add("none_vs_null_pattern_dict", {f"{i}": (None if (int(p) % 2) else "") for i, p in enumerate(P)}, None, "bits")

CONTROLS = {
    "ctl_prose": ("The quick brown fox. " * 30, "serve"),
    "ctl_small_list_100": ([P[i] for i in range(100)], "serve"),
    "ctl_exactly_1000_numbers_in_4_series_of_250": ([P[i * 250:(i + 1) * 250] for i in range(4)], "serve"),
    "ctl_1001_numbers": ([P[i * 250:(i + 1) * 250] for i in range(4)] + [[1.0]], "refuse"),
    "ctl_251_in_one_series": (P[:251], "refuse"),
    "ctl_250_in_one_series": (P[:250], "serve"),
    "ctl_3000_plain_list": (P, "refuse"),
}
