"""INDEPENDENT verification (gate stage round 7): the acquisition helpers against writes onto tracked data. Temporary tree only. NOT written by the implementer."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.data import acquisition as A


@pytest.fixture()
def t(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "acquired").mkdir()
    (tmp_path / "data" / "metadata").mkdir()
    (tmp_path / "data" / "raw" / "SPY.csv").write_text("orig")
    return tmp_path


@pytest.mark.parametrize("rel", ["data/raw/SPY.csv", "data/raw/../raw/SPY.csv", "data//raw/SPY.csv", "data/raw/sub/new.csv", "data/acquired/../raw/SPY.csv", "./data/raw/SPY.csv"])
def test_a_direct_or_dotted_path_into_the_tracked_raw_directory_is_refused_and_the_file_is_untouched(t, rel):
    if rel.endswith("new.csv"):
        (t / "data" / "raw" / "sub").mkdir()
    with pytest.raises((OSError, ValueError)):
        A.atomic_write_bytes(t / rel, b"overwritten")
    assert (t / "data" / "raw" / "SPY.csv").read_text() == "orig" and not (t / "data" / "raw" / "sub" / "new.csv").exists()


def test_a_relative_path_run_from_inside_the_tree_is_refused_too(t, monkeypatch):
    monkeypatch.chdir(t)
    with pytest.raises((OSError, ValueError)):
        A.atomic_write_bytes("data/raw/SPY.csv", b"x")
    assert (t / "data" / "raw" / "SPY.csv").read_text() == "orig"


def test_the_metadata_directory_is_writable_by_design_a_documented_tracked_exception(t):
    """Observation: data/metadata is tracked and the helper does not guard it (stage01_data writes the manifest there; documented)."""
    A.atomic_write_bytes(t / "data" / "metadata" / "m.json", b"{}")
    assert (t / "data" / "metadata" / "m.json").exists()


def test_a_symlinked_final_component_to_raw_is_replaced_not_followed(t):
    os.symlink(t / "data" / "raw" / "SPY.csv", t / "data" / "acquired" / "SPY.csv")
    A.atomic_write_bytes(t / "data" / "acquired" / "SPY.csv", b"new")
    assert (t / "data" / "raw" / "SPY.csv").read_text() == "orig"


def test_working_dir_with_refresh_never_returns_the_tracked_directory(t):
    (t / "data" / "acquired" / "x").mkdir()
    d = A.working_dir(t, "", ["SPY.csv"], refresh=True)
    assert "raw" not in Path(d).parts
