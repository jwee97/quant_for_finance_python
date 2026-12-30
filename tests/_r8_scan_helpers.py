"""Synthetic helpers for tests/test_verify_s14027_r8_scan.py: functions in another module that read the saved-experiment store (nothing here is executed)."""
from pathlib import Path

import pandas as pd


def read_returns_plain(root, eid):
    return pd.read_parquet(Path(root) / "experiments" / eid / "returns.parquet")


def read_experiment_row(registry, eid):
    return registry.get_experiment(eid)
