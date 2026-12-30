"""Synthetic helpers for tests/test_verify_s14027_r9_scan.py (nothing here is executed)."""
from pathlib import Path


def read_report_text(root, eid):
    return (Path(root) / "experiments" / eid / "report.json").read_text()


class Facade:
    def __init__(self, registry):
        self.registry = registry

    def row(self, eid):
        return self.registry.get_experiment(eid)


def make_facade(registry):
    return Facade(registry)
