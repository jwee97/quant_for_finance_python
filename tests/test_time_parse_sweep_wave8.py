"""Sweep probes for the Wave 8 visualisation framework (src/webapp/viz): the count-taking builders refuse every non-count (NaN, infinity, booleans, negatives, zero, fractions, strings) through
``checked_counts`` and the registry's strict schema, and the one time-like field of a spec (``provenance.data_as_of``) goes through the repository's strict time parser. Control first: a valid call is
accepted, so a refusal cannot be an unrelated fixture failure (pattern of tests/test_time_parse_sweep_phase2.py)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from tests import test_time_parse_sweep as sw
from src.webapp.viz import builders, registry
from src.webapp.viz.spec import VizError, validate

COUNT_CALLS = {
    "ou_paths": (builders.ou_paths, dict(x0=1.0, theta=1.0, mu=0.0, sigma=0.5, horizon=1.0, steps=10, n_paths=10, n_display=2, band_sd=2.0, seed=1), ("steps", "n_paths", "n_display", "seed")),
    "normal_density": (builders.normal_density, dict(mu=0.0, sigma=1.0, n=60, bins=6, seed=1), ("n", "bins", "seed")),
    "normal_cdf": (builders.normal_cdf, dict(mu=0.0, sigma=1.0, n=60, bins=6, seed=1), ("n", "bins", "seed")),
    "sequential_eprocess": (builders.sequential_eprocess, dict(n=30, true_mean=0.01, sd=0.1, bound=0.3, alpha=0.05, seed=1), ("n", "seed")),
}
BAD_COUNTS = [float("nan"), float("inf"), -float("inf"), True, False, -1, 0, 2.5, "3", None, np.float64("nan"), pd.NaT, [3], 2 ** 70]
CASES = [(k, p) for k, (_, _, params) in COUNT_CALLS.items() for p in params]


def test_the_control_valid_calls_are_accepted():
    for k, (fn, good, _) in COUNT_CALLS.items():
        assert fn(**good)["series"], k


@pytest.mark.parametrize("key,param", CASES)
def test_a_non_count_is_refused_with_a_value_error(key, param):
    fn, good, _ = COUNT_CALLS[key]
    for bad in BAD_COUNTS:
        if param == "seed" and bad in (0, False):
            continue                                                                      # a seed of 0 is a valid seed (False is refused elsewhere: see the registry test)
        with pytest.raises((ValueError, TypeError)):
            fn(**{**good, param: bad})


@pytest.mark.parametrize("key", sorted(registry.REGISTRY))
def test_the_registry_schema_refuses_every_non_number_for_every_parameter(key):
    for p in registry.REGISTRY[key]["params"]:
        for bad in [float("nan"), float("inf"), True, "3", None, [3], {}, p["max"] * 10 + 1, p["min"] - 1 - abs(p["min"])]:
            with pytest.raises(VizError):
                registry.normalise(key, {p["key"]: bad})


GOOD_ASOF = "2030-02-28"
BAD_TIMES = [pd.NaT, "", "   ", "garbage", float("nan"), float("inf"), "2030-13-45", "2030-02-30", [], {}, b"2030-01-01", 20300228, 1.7e9, True, "now", "today", "10:30", "jan 5", "2030-02-28T10:00:00", pd.Timedelta(days=1)]


def _with_asof(v):
    base = registry.render("normal_cdf", {})
    s = copy.deepcopy(base)
    s["provenance"]["dataset_id"] = "SPY"
    s["origin"] = {"class": "historical_descriptive", "data_source": "dataset"}
    for e in s["series"]:
        if e["origin"] != "analytical":
            e["origin"] = "historical_descriptive"
    s["provenance"]["seed"] = None
    s["provenance"]["data_as_of"] = v
    return s


def test_control_a_valid_data_as_of_is_accepted():
    assert validate(_with_asof(GOOD_ASOF))["provenance"]["data_as_of"] == GOOD_ASOF


@pytest.mark.parametrize("bad", BAD_TIMES, ids=sw._id)
def test_an_unparseable_or_wall_clock_data_as_of_is_refused(bad):
    with pytest.raises(ValueError):
        validate(_with_asof(bad))
