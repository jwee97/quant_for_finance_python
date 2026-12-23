"""Experiment orchestration (PHASE II section 25): the typed experiment DAG, its deterministic schedule, its typed component contracts and its strict configuration validation.

Layer 6 (orchestration), imports downward only. This wave (WS-O1) delivers the specification side: :func:`validate_spec` is the single validator behind the library, the API and the CLI. The executor,
cache, manifest, sweeps and run-time gate resolution are later requirements (P25.02.02 onwards, P25.06.*); nothing here runs a component.
"""

from .registry import REGISTRY, Component, Port, Registry, check_output
from .validate import Issue, Verdict, validate_spec

__all__ = ["REGISTRY", "Component", "Port", "Registry", "Issue", "Verdict", "validate_spec", "check_output"]
