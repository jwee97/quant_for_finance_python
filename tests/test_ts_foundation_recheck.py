"""Wave 4f: the weights checksum is re-verified at every fit and predict (R4), cached against (resolved path, size, mtime_ns, inode), and a backend cannot opt out of the gate by declaring requires_weights False
when a weights path is supplied or declared. Test-double backends only; no weights downloaded, no network."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from src.forecast import protocol as pr
from src.forecast.base import History
from src.research import ts_foundation as tf


def hist(n=900, start="2018-01-01"):
    r = np.random.default_rng(0).standard_normal(n) * 0.01
    return History(100 * np.exp(np.r_[0.0, np.cumsum(r)]), pd.bdate_range(start, periods=n + 1))


def rec(tmp_path, content=b"A" * 1000):
    f = tmp_path / "w.bin"
    f.write_bytes(content)
    return tf.IdentityRecord("m", "1", hashlib.sha256(content).hexdigest(), "2016-01-01", "synthetic"), f


class NeedsW(tf.StubBackend):
    requires_weights = True
    backend_id = "needs_w_test_double"


class OptOut(tf.StubBackend):
    requires_weights = False                                                                   # tries to opt out
    backend_id = "opt_out_test_double"


class Declares(tf.StubBackend):
    requires_weights = False
    backend_id = "declares_test_double"

    def __init__(self, path):
        super().__init__()
        self.weights_path = path


def test_swapped_content_is_refused_at_fit_and_at_predict(tmp_path):
    r, f = rec(tmp_path)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    h = hist()
    state = m.fit(h, (1,))
    m.predict(state, h, (1,), 20, np.random.default_rng(0))
    st = os.stat(f)
    f.write_bytes(b"B" * 1000)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5))
    with pytest.raises(tf.FoundationRefusal, match="differs from the recorded checksum"):
        m.fit(h, (1,))
    with pytest.raises(tf.FoundationRefusal):
        m.predict(state, h, (1,), 20, np.random.default_rng(0))


def test_replaced_file_with_same_size_new_inode_is_refused(tmp_path):
    r, f = rec(tmp_path)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    other = tmp_path / "other.bin"
    other.write_bytes(b"C" * 1000)
    os.replace(other, f)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))


def test_symlink_retarget_and_dangling_link_are_refused(tmp_path):
    r, f = rec(tmp_path)
    evil = tmp_path / "evil.bin"
    evil.write_bytes(b"A" * 1000 + b"x")
    link = tmp_path / "link.bin"
    link.symlink_to(f)
    m = tf.FoundationForecaster(NeedsW(), r, link)
    m.fit(hist(), (1,))
    link.unlink()
    link.symlink_to(evil)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))
    link.unlink()
    link.symlink_to(tmp_path / "nowhere")
    with pytest.raises(tf.FoundationRefusal):
        m.predict({}, hist(), (1,), 10, np.random.default_rng(0))


def test_truncated_or_deleted_file_is_refused(tmp_path):
    r, f = rec(tmp_path)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    m.fit(hist(), (1,))
    f.write_bytes(b"A" * 10)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))
    f.unlink()
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))


def test_unchanged_file_is_hashed_once_and_cached_by_stat_key(tmp_path, monkeypatch):
    r, f = rec(tmp_path)
    calls = []
    real = tf.file_sha256
    monkeypatch.setattr(tf, "file_sha256", lambda p: (calls.append(1), real(p))[1])
    m = tf.FoundationForecaster(NeedsW(), r, f)
    h = hist()
    for _ in range(3):
        st = m.fit(h, (1,))
        m.predict(st, h, (1,), 20, np.random.default_rng(1))
    assert len(calls) == 1                                                                      # one hash at construction; six checks hit the cache
    os.utime(f, ns=(1, 2))                                                                      # the stat key changed (mtime): hashed again, still the same bytes, so still fine
    m.fit(h, (1,))
    assert len(calls) == 2


def test_a_backend_cannot_opt_out_when_a_weights_path_is_supplied_or_declared(tmp_path):
    r, f = rec(tmp_path)
    f.write_bytes(b"tampered")
    with pytest.raises(tf.FoundationRefusal, match="differs from the recorded checksum"):
        tf.FoundationForecaster(OptOut(), r, f)
    with pytest.raises(tf.FoundationRefusal, match="no identity record"):
        tf.FoundationForecaster(OptOut(), None, f)
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(Declares(f), r)
    r2, f2 = rec(tmp_path / ".." if False else tmp_path, content=b"Z" * 500)
    m = tf.FoundationForecaster(Declares(f2), r2)
    assert m._needs_weights and "test double" not in m.evidence_class
    f2.write_bytes(b"Y" * 500)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))


def test_pure_test_double_without_a_path_is_unchanged():
    m = tf.FoundationForecaster(tf.StubBackend())
    assert m._needs_weights is False and "test double" in m.evidence_class
    pr.forecast_at(m, hist(), 700, (1,), 20, 1)
