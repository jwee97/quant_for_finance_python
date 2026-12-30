"""INDEPENDENT VERIFICATION round 7 (P25.06.01): seal-key entropy checks (false-refusal rate over random keys, structured-key battery, every sealing path under a weak key) and the absence of any
environment bypass. The verifier wrote none of the code. Synthetic; no network; no holdout."""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import os
import pathlib
import random
import string

import pytest

from src.experiment.verdict import (VerdictSealError, _trivial_key, _verdict_bytes, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, PERM, real_record

REPO = pathlib.Path(__file__).resolve().parents[1]
VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"


def h(c):
    return "artifact-v1:" + c * 64


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


def accepted(raw: str) -> bool:
    """independent restatement of 'a key that seals': integrity floor AND experiment pattern floor"""
    k, ok = integrity._parse(raw)
    return ok and not _trivial_key(k)


# ------------------------------------------------------------------------------------------------ false refusals
def test_5000_random_32_byte_keys_are_never_refused():
    refused = sum(_trivial_key(os.urandom(32)) for _ in range(5000))
    assert refused == 0
    rng = random.Random(0)
    refused = sum(_trivial_key(bytes(rng.randrange(256) for _ in range(32))) for _ in range(5000))
    assert refused == 0


@pytest.mark.parametrize("alphabet,n", [(string.ascii_letters + string.digits, 32), (string.ascii_lowercase, 32), (string.ascii_letters + string.digits + "+/", 43), ("0123456789abcdef", 64),
                                        (string.printable.strip(), 32)])
def test_5000_random_operator_text_keys_are_never_refused(alphabet, n):
    rng = random.Random(len(alphabet) * n)
    bad = [t for t in ("".join(rng.choice(alphabet) for _ in range(n)) for _ in range(5000)) if not accepted(t)]
    assert bad == [], bad[:3]


def test_random_32_byte_keys_seal_end_to_end_through_the_environment(monkeypatch):
    """500 random keys through QUANT_LAB_INTEGRITY_KEY: judge seals, the seal verifies, a different random key does not verify it"""
    prev = None
    for _ in range(500):
        k = os.urandom(32).hex()
        monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", k)
        integrity._cache.clear()
        v, _a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
        assert v.final_verdict == "run_formal" and verify_verdict_seal(v), k
        if prev is not None:
            assert not verify_verdict_seal(prev)
        prev = v


# ------------------------------------------------------------------------------------------------ structured keys
def structured_battery():
    rng = random.Random(11)
    words = ["password", "letmein", "correcthorse", "battery", "staple", "quant", "finance", "secret", "admin", "qwerty", "dragon", "monkey"]
    out = []
    out += [("constant", c * 32) for c in string.ascii_letters + string.digits]
    for u in range(1, 9):
        out += [("unit<=8", "".join(rng.choice(string.ascii_lowercase) for _ in range(u)) * (32 // u + 1)) for _ in range(40)]
    for u in range(9, 16):
        out += [("unit9-15", ("".join(rng.choice(string.ascii_lowercase) for _ in range(u)) * 5)[:u * (32 // u + 1)]) for _ in range(40)]
    out += [("counter-step", bytes(((i * s) % 256 for i in range(32))).hex()) for s in range(1, 100)]
    out += [("ascii-run", bytes(range(32 + a, 64 + a)).hex()) for a in range(0, 100)]
    out += [("zero-padded-int", f"{i:064x}") for i in range(500)]
    out += [("sha256-of-int", hashlib.sha256(str(i).encode()).hexdigest()) for i in range(3000)]
    out += [("sha256-of-word", hashlib.sha256(w.encode()).hexdigest()) for w in words]
    out += [("word+digits", (w + "1234567890" * 3)[:32]) for w in words]
    out += [("low-variety-3-letters", "".join(rng.choice("abc") for _ in range(48))) for _ in range(300)]
    out += [("low-variety-6-letters", "".join(rng.choice("ghijkl") for _ in range(48))) for _ in range(300)]
    out += [("repeat-unit16x2", ("".join(rng.choice(string.ascii_lowercase) for _ in range(16))) * 2) for _ in range(100)]
    return out


def test_structured_key_battery_with_the_accepted_ones_listed():
    battery = structured_battery()
    assert len(battery) >= 5000
    acc = {}
    for cat, k in battery:
        if accepted(k):
            acc.setdefault(cat, []).append(k)
    # categories that MUST be fully refused: guessable by construction from a tiny search space
    for cat in ("constant", "unit<=8", "unit9-15", "counter-step", "ascii-run", "zero-padded-int", "low-variety-3-letters", "low-variety-6-letters"):   # the 6-letter category is a FALSE refusal (48 random chars over 6 letters is ~124 bits): the < 8 distinct-values rule refuses it; stated, not a defect (random bytes and alphabets of >= 8 symbols pass)
        assert cat not in acc, (cat, acc[cat][:3])
    # categories that are accepted by a heuristic that cannot see how the key was made: STATED here (accepted list is part of the report), asserted so a change is noticed
    assert set(acc) == {"sha256-of-int", "sha256-of-word", "word+digits", "repeat-unit16x2"}, sorted(acc)
    assert len(acc["sha256-of-int"]) == 3000 and len(acc["sha256-of-word"]) == 12 and len(acc["word+digits"]) == 12 and len(acc["repeat-unit16x2"]) == 100


def test_the_experiment_floor_is_stricter_than_the_integrity_floor_on_exactly_the_pattern_keys():
    for k in ("abcd" * 8, "abcdxyzw" * 4, "abcdefghi" * 4, "z" * 32, "ab" * 32 + "x", bytes(range(1, 33)).hex()):
        kb, ok = integrity._parse(k)
        if ok:
            assert _trivial_key(kb), k


# ------------------------------------------------------------------------------------------------ every path under a weak key
WEAK = ["abcd" * 8, "abcdxyzw" * 4, "abcdefghi" * 4, "z" * 32, "ab" * 32, bytes(range(1, 33)).hex(), "passwordpasswordpasswordpassword1", "\ufeff" + "ab" * 32, "00", "", "   ", "ab"]


@pytest.mark.parametrize("weak", WEAK)
def test_no_sealing_path_produces_a_valid_seal_under_a_weak_env_key(monkeypatch, weak):
    good, _ = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert good.final_verdict == "run_formal"
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", weak)
    integrity._cache.clear()
    root, ident, _ = real_record()
    outs = [judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)[0],
            judge_benchmarked("fc", "forecast.ml_neural", [], h("b"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)[0]]
    for v in outs:
        if weak in ("", "   "):
            continue           # a blank env value falls back to the key FILE (a real durable key): sealing under it is correct, not a weak-key path; covered by test_blank_env_uses_the_file_key
        assert v.refused and v.seal is None and not verify_verdict_seal(v)
    if weak not in ("", "   "):
        with pytest.raises(VerdictSealError):
            seal_verdict(dataclasses.replace(good, seal=None))
    # a seal computed by hand under the weak key (what an attacker who guessed it would do) does not verify, whatever primitive made it
    k = integrity._parse(weak)[0]
    assert not verify_verdict_seal(dataclasses.replace(good, seal=hmac.new(k, _verdict_bytes(good), hashlib.sha256).hexdigest()))
    if weak not in ("", "   "):
        try:
            s = integrity.sign_durable(_verdict_bytes(good))
        except integrity.KeyUnavailable:
            pass
        else:
            assert not verify_verdict_seal(dataclasses.replace(good, seal=s))


def test_blank_env_uses_the_file_key(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text(os.urandom(32).hex())
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "")
    integrity._cache.clear()
    v, _ = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


@pytest.mark.parametrize("weak", ["abcd" * 8, "abcdefghi" * 4, "ab" * 32, "z" * 32, bytes(range(1, 33)).hex(), "\x01\x02\x03\x04" * 8])
def test_a_weak_key_file_gives_no_seal_and_does_not_fall_back_to_a_good_env_key(monkeypatch, tmp_path, weak):
    p = tmp_path / "k"
    p.write_text(weak)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None


def test_sign_durable_can_still_sign_under_a_pattern_key_that_passes_the_integrity_floor_but_that_is_not_a_verdict_seal(monkeypatch):
    """STATED: ml.deep.integrity has a 4-distinct-byte floor; experiment.verdict has the stricter pattern floor. 'abcdxyzw'*4 signs checkpoints / status seals under integrity (S14.0.27's file) but can never seal or verify a
    verdict. The two floors differ by design (ml.deep.integrity is not edited by this row)."""
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "abcdxyzw" * 4)
    integrity._cache.clear()
    assert integrity.sign_durable(b"x")
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None


def test_the_other_sealing_modules_of_the_experiment_layer_do_not_seal_verdicts():
    """grep: the only HMAC over a node verdict is experiment.verdict.seal_verdict; sealing.py seals manifests under QUANT_SEAL_KEY, a different domain"""
    hits = []
    for f in (REPO / "src" / "experiment").rglob("*.py"):
        t = f.read_text()
        if "hmac" in t:
            hits.append(f.name)
    assert sorted(hits) == ["sealing.py", "verdict.py"], hits
    t = (REPO / "src" / "experiment" / "sealing.py").read_text()
    assert "node-verdict" not in t


# ------------------------------------------------------------------------------------------------ no environment bypass anywhere
def test_no_trivial_key_switch_exists_in_src_scripts_conftest_or_tests_support_code():
    names = ("QUANT_ALLOW_TRIVIAL_SEAL_KEY", "ALLOW_TRIVIAL", "TRIVIAL_SEAL", "ALLOW_WEAK", "INSECURE_SEAL")
    hits = []
    targets = [REPO / "src", REPO / "scripts", REPO / "tests" / "conftest.py", REPO / "conftest.py", REPO / "config", REPO / "app.py"]
    for root in targets:
        files = [root] if root.is_file() else (list(root.rglob("*.py")) + list(root.rglob("*.json")) + list(root.rglob("*.toml")) if root.exists() else [])
        for f in files:
            t = f.read_text(errors="ignore")
            for n in names:
                if n in t:
                    hits.append((str(f.relative_to(REPO)), n))
    assert hits == [], hits
    import subprocess
    out = subprocess.run(["grep", "-rn", "QUANT_ALLOW_TRIVIAL_SEAL_KEY", str(REPO / "src"), str(REPO / "scripts"), str(REPO / "tests" / "conftest.py")], capture_output=True, text=True)
    assert out.stdout == "" and out.returncode == 1
