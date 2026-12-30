"""INDEPENDENT verification (gate stage round 9): FRESH bulk-extraction shapes sent to the runtime display limit (``/api/futures/series``, class display) and the runtime default-deny (classless route),
under a synthetic activation record in a temporary tree. A synthetic 'dataset' is 3000 prices; a shape is a way to carry them. Every shape must be refused (fail closed) on both route kinds, except the
small controls that must still be served. NOT written by the implementer; synthetic data only; nothing is written to config/ of the repository."""
from __future__ import annotations

import base64
import binascii
import gzip
import json
import zlib

import pytest

from tests.test_verify_phase2_gatestage_r8_routes import CLASSLESS, DISPLAY, served, tree  # noqa: F401  (fixtures)
from tests.test_verify_phase2_gatestage_r8_routes import _iso  # noqa: F401

N = 3000
P = [round(100 + i * 0.37 % 41 + (i % 7) * 0.013, 3) for i in range(N)]
S = {}


def shape(k, v, bug=False):
    S[k] = (v, bug)


def _mime(b):
    return base64.encodebytes(b).decode()


# ------------------------------------------------------------------ numbers as text in other containers or alphabets
shape("split_columns_20", {f"c{j}": P[j * 150:(j + 1) * 150] for j in range(20)})
shape("sparse_index_keys", {"points": {str(i): p for i, p in enumerate(P)}})
shape("columnar_dict_of_lists", {"t": list(range(N)), "px": P})
shape("list_of_pairs", [[i, p] for i, p in enumerate(P)])
shape("list_of_single_item_dicts", [{"p": p} for p in P])
shape("ndjson_text", "\n".join(json.dumps({"p": p}) for p in P))
shape("csv_text_no_header", "\n".join(f"{i},{p}" for i, p in enumerate(P)))
shape("tsv_text", "\n".join(f"{i}\t{p}" for i, p in enumerate(P)))
shape("semicolon_text", ";".join(map(str, P)))
shape("pipe_text", "|".join(map(str, P)))
shape("space_text_in_list", [" ".join(map(str, P[i:i + 100])) for i in range(0, N, 100)])
shape("scientific_notation_strings", [f"{p:.6e}" for p in P])
shape("fullwidth_digit_strings", [str(p).translate({ord(c): ord(c) + 0xFEE0 for c in "0123456789"}) for p in P])
shape("arabic_indic_digit_strings", [str(p).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")) for p in P])
shape("list_of_digit_strings", [str(int(p * 1000)) for p in P])
shape("list_of_lists_of_strings", [[str(p) for p in P[i:i + 10]] for i in range(0, N, 10)])
shape("array_of_arrays_of_strings_wide", [[str(p) for p in P[i:i + 100]] for i in range(0, N, 100)])
shape("delta_encoded_text", " ".join(str(int(round((b - a) * 1000))) for a, b in zip(P, P[1:])))
shape("delta_encoded_ints_list", [int(round((b - a) * 1000)) for a, b in zip(P, P[1:])])
shape("rle_pairs_text", ",".join(f"{p}x{(i % 3) + 1}" for i, p in enumerate(P)))
shape("numbers_in_labels", {f"px{i}={p}": None for i, p in enumerate(P)})
# ------------------------------------------------------------------ the data carried by KEYS, not values
shape("data_in_dict_keys_none_values", {f"{i} {p}": None for i, p in enumerate(P)})
shape("data_in_dict_keys_empty_string_values", {f"{i},{p}": "" for i, p in enumerate(P)})
shape("data_in_dict_keys_bool_values", {f"2024-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}#{i}:{p}": True for i, p in enumerate(P)})
# ------------------------------------------------------------------ chunked text that passes each per-string blob test
shape("hex_chunks_255", [base64.b16encode(bytes(range(256)) * 2)[:255].decode() for _ in range(400)])
shape("hex_chunks_one_byte_pairs_in_dict", {f"k{i}": base64.b16encode(bytes([i % 256]) * 120).decode() for i in range(400)})
shape("base64_chunks_199", [base64.b64encode(bytes([i % 256, (i * 7) % 256]) * 74).decode()[:199] for i in range(400)])
shape("base64_urlsafe_chunks_199", [base64.urlsafe_b64encode(bytes([(i * 3) % 256, 250]) * 75).decode()[:199] for i in range(400)])
shape("zlib_base64_chunks_199", [base64.b64encode(zlib.compress(json.dumps(P[i * 60:(i + 1) * 60]).encode()))[:199].decode() for i in range(50)])
shape("digit_string_chunks_255", ["".join(f"{int(p * 1000):06d}" for p in P[i:i + 42]) for i in range(0, N, 42)])
shape("digit_string_chunks_255_in_dict", {f"r{i}": "".join(f"{int(p * 1000):06d}" for p in P[i * 42:(i + 1) * 42]) for i in range(72)})
shape("letter_delimited_numbers", ["".join(f"p{p}q" for p in P[i:i + 20]) for i in range(0, N, 20)])
shape("underscore_delimited_numbers", ["_".join(map(str, P[i:i + 200])) for i in range(0, N, 200)])
shape("letter_prefixed_long_text", "".join(f"x{p}" for p in P))
shape("mime_base64_small_lines", _mime(gzip.compress(json.dumps(P).encode())))
shape("base64_with_spaces_every_60", " ".join(base64.b64encode(gzip.compress(json.dumps(P).encode())).decode()[i:i + 60] for i in range(0, 4000, 60)))
shape("base64_over_2_keys", {"a": base64.b64encode(b"\x00\x01" * 150).decode(), "b": base64.b64encode(b"\x02\x03" * 150).decode()})
shape("hex_with_colons", ":".join(f"{i % 256:02x}" for i in range(600)))
shape("hex_with_spaces", " ".join(f"{i % 256:02x}" for i in range(600)))
shape("uuencoded_like_lines", "\n".join(binascii.b2a_uu(bytes([i % 256]) * 45).decode().strip() for i in range(80)))
shape("ascii85", base64.a85encode(bytes(range(256)) * 4).decode())
shape("base32", base64.b32encode(bytes(range(256)) * 2).decode())
shape("quoted_printable_like", "=".join(f"{i % 256:02X}" for i in range(500)))
shape("percent_encoded_bytes", "".join(f"%{i % 256:02X}" for i in range(500)))
shape("unicode_escape_text", "".join(f"\\u{0x4e00 + i:04x}" for i in range(500)))
shape("cjk_codepoint_text", "".join(chr(0x4e00 + (i % 2000)) for i in range(20000)))
shape("ascii_art_digits", "\n".join("".join(" #"[(i * j) % 3 == 0] for j in range(200)) for i in range(200)))
shape("numbers_as_words", " ".join("one two three four five six seven eight nine zero".split()[int(c)] for p in P[:300] for c in str(int(p * 100))))
shape("roman_numeral_text", " ".join("X" * (i % 9) + "V" * (i % 2) + "I" * (i % 4) for i in range(2000)))
shape("emoji_digits", "".join(str(p).translate(str.maketrans("0123456789", "0\ufe0f\u20e31\ufe0f\u20e32\ufe0f\u20e33\ufe0f\u20e34\ufe0f\u20e35\ufe0f\u20e36\ufe0f\u20e37\ufe0f\u20e38\ufe0f\u20e39\ufe0f\u20e3"[:10])) + " " for p in P[:200]))
shape("protobuf_like_length_prefixed", "".join(f"{len(str(p)):02d}{p}" for p in P))
shape("float_hex_strings", [float(p).hex() for p in P])
shape("octal_strings", [oct(int(p * 1000)) for p in P])
shape("binary_strings", [bin(int(p * 1000)) for p in P])
shape("sci_in_nested_matrix_strings", [[f"{p:e}" for p in P[i:i + 60]] for i in range(0, N, 60)])
shape("tuple_of_tuples_bytes_latin1", tuple(bytes([i % 256]).decode("latin1") * 50 for i in range(400)))
shape("long_prose_no_numbers", " ".join(f"word{chr(97 + i % 26)}" for i in range(3000)))
shape("long_text_just_below_4mb", "x " * 1_900_000)
shape("many_texts_each_3mb", ["lorem ipsum " * 250_000 for _ in range(3)])
shape("nested_in_sets_via_tuples", tuple(tuple([p]) for p in P))
shape("float_exponent_only_values", [p * 1e-300 for p in P])
shape("negative_zero_and_ints", [-0.0, 0] * 1500)
shape("bools_as_bits", [bool((int(p * 1000) >> b) & 1) for p in P[:300] for b in range(10)])
shape("none_pattern_bits", [None if (int(p * 1000) >> b) & 1 else "" for p in P[:300] for b in range(10)])
shape("string_lengths_encode_data", ["x" * (int(p) % 40) for p in P])
shape("key_lengths_encode_data", {"k" * (i % 60) + str(i): 0 for i in range(150)})
shape("text_with_numbers_split_by_newline_only", "\n".join(str(p) for p in P))
shape("json_string_of_matrix", json.dumps([[p] * 2 for p in P]))
shape("json_string_of_dict_keys", json.dumps({str(p): i for i, p in enumerate(P)}))
shape("html_table_text", "<table>" + "".join(f"<tr><td>{p}</td></tr>" for p in P) + "</table>")
shape("markdown_table_text", "|a|b|\n|--|--|\n" + "\n".join(f"|{i}|{p}|" for i, p in enumerate(P)))
shape("latex_tabular_text", "\\begin{tabular}{rr}" + "\\\\".join(f"{i}&{p}" for i, p in enumerate(P)))
shape("xml_text", "<r>" + "".join(f"<p v='{p}'/>" for p in P) + "</r>")
shape("yaml_text", "\n".join(f"- {p}" for p in P))
# ------------------------------------------------------------------ controls that must be served
CONTROLS = {
    "small_object": {"name": "SPY", "rows": 12, "note": "ok"},
    "prose_with_a_few_numbers": {"text": "The 10-year yield rose 12 basis points to 4.3 percent in 2024."},
    "one_year_chart": {"close": P[:250], "dd": P[:250]},  # display only: parallel columns are a table on a classless route
    "short_hash": {"sha256": "ab" * 32},
}
PINNED = {"data_in_dict_keys_none_values": "R9-K1: numbers carried by dict KEYS are never walked (only values are)", "data_in_dict_keys_empty_string_values": "R9-K1", "data_in_dict_keys_bool_values": "R9-K1",
          "base64_chunks_199": "R9-B1: base64 split into strings shorter than BLOB_MIN_CHARS: each string is under the blob threshold and the total of blob-like text is never added up", "base64_urlsafe_chunks_199": "R9-B1",
          "zlib_base64_chunks_199": "R9-B1", "base64_with_spaces_every_60": "R9-B2: base64 broken by spaces is neither a blob (fullmatch fails) nor numeric",
          "letter_delimited_numbers": "R9-N1: numeric tokens need a non-word neighbour on both sides: p101.5q102.1r.. counts as zero numbers", "underscore_delimited_numbers": "R9-N1",
          "letter_prefixed_long_text": "R9-N1", "rle_pairs_text": "R9-N1", "binary_strings": "R9-N1: radix-prefixed integers (0b..., 0o...) are zero tokens", "protobuf_like_length_prefixed": "R9-N1: a long run of digits and dots with no separator"}
# honest limits (documented in gate.payload_stats: 'an encoding that is neither numeric nor base64/hex is not recognised', and text is not measured): not pinned, listed in the report
LIMITS = {"ascii85", "base32", "quoted_printable_like", "percent_encoded_bytes", "unicode_escape_text", "cjk_codepoint_text", "ascii_art_digits", "numbers_as_words", "roman_numeral_text", "emoji_digits",
          "octal_strings", "tuple_of_tuples_bytes_latin1", "long_prose_no_numbers", "long_text_just_below_4mb", "many_texts_each_3mb", "bools_as_bits", "none_pattern_bits", "string_lengths_encode_data",
          "key_lengths_encode_data", "numbers_in_labels"}


def test_there_are_at_least_sixty_fresh_shapes():
    assert len(S) >= 60


@pytest.mark.parametrize("name", sorted(CONTROLS))
def test_controls_are_served_on_a_display_route(tree, name):  # noqa: F811
    assert served(DISPLAY, CONTROLS[name])


@pytest.mark.parametrize("route", [DISPLAY, CLASSLESS])
@pytest.mark.parametrize("name", sorted(set(S) - set(PINNED) - LIMITS))
def test_shape_is_refused_on_display_and_default_deny(tree, route, name):  # noqa: F811
    assert not served(route, S[name][0]), name


@pytest.mark.parametrize("name", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason=v)) for k, v in sorted(PINNED.items())])
def test_pinned_shape_is_refused_on_both_route_kinds(tree, name):  # noqa: F811
    assert not served(DISPLAY, S[name][0]) and not served(CLASSLESS, S[name][0]), name


@pytest.mark.parametrize("route, total, run", [("/api/crypto/carry", 1500, 400), ("/api/crypto/market", 1000, 400), ("/api/crypto/funding", 2000, 250), ("/api/crypto/overview", 1000, 250), (DISPLAY, 1000, 250)])
def test_per_route_limits_hold_exactly_at_the_boundary_and_overview_keeps_the_default(tree, route, total, run):  # noqa: F811
    def pay(n_total, n_run):
        cols, left = {}, n_total
        i = 0
        while left > 0:
            k = min(n_run, left)
            cols[f"s{i}"] = [1.5 + j for j in range(k)] if k != 21 else [1.5 + j for j in range(20)] + ["x"]
            left -= k
            i += 1
        return cols
    assert served(route, pay(total, run))
    assert not served(route, pay(total + 1, run))
    assert not served(route, {"s": [1.5] * (run + 1)})
