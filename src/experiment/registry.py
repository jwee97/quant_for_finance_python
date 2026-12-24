"""The node-type table: every component a DAG node may name, with its typed ports, its config schema and its gate declaration.

Architecture (PHASE_II_ARCHITECTURE.md section 3.1): *every node type is registered with exactly one of a benchmark ``policy_id`` resolvable in ``benchmarks.policy`` or a declared library reason* (the node runs
a pure numerical routine, produces no signal or score, and is tier 1). A component with neither, or with both, cannot be registered; a spec naming a component that is not in the table is refused (fail closed).

**Typed ports.** A port type is the name of an existing research contract (``research.contracts.CONTRACTS``, ``Provenance`` excluded because it is a part of the others, not a record that flows) or one of
:data:`RECORD_TYPES`, the stored records the existing adapters (``research.adapters``) consume. There is no implicit conversion and no sub-typing: an edge connects ports of equal type, and the only way to
change a type is an *adapter* component, which names the existing function of ``research.adapters`` it wraps (checked at registration).

**What this table is and is not.** It is the declaration side of P25.01.03: names, types, schemas and gates. It does not bind a ``run()`` to a component; wrapping the existing stage functions (and the golden
tests that the orchestrated output equals the direct call) is P25.01.04, and the executor that resolves the gate immediately before each run is P25.06.01. A component registered here therefore cannot run yet,
and :attr:`Component.runnable` says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..benchmarks import policy as bp
from ..ml import param_schema as ps
from ..portfolio.nco import OBJECTIVES
from ..research import adapters as ad
from ..research import contracts as C
from .config import BOOL, CHOICE, DATE, FLOAT, INT, ML_PARAMS, TEXT, TICKERS, Field, validate_fields

CONTRACT_TYPES = tuple(n for n in C.CONTRACTS if n != "Provenance")
RECORD_TYPES = ("ExperimentReport",)                     # the ML experiment ``report.json`` (``ml.registry``) that ``research.adapters.artifact_from_report`` and ``manifest_from_experiment`` consume
PORT_TYPES = CONTRACT_TYPES + RECORD_TYPES
KINDS = ("data", "features", "forecaster", "baseline", "risk", "portfolio", "execution", "adapter")
TIERS = bp.TIERS                                         # library, exploratory, formal, promotion: the registry's own vocabulary
MODES = bp.RESEARCH_MODES                                # formal, exploratory
MIN_REASON = 20                                          # a library reason is a sentence, not a flag


@dataclass(frozen=True)
class Port:
    name: str
    type: str
    required: bool = True

    def as_dict(self) -> dict:
        return {"name": self.name, "type": self.type, "required": self.required}


@dataclass(frozen=True)
class Component:
    """One node type. ``policy_id`` xor ``library_reason`` is the gate declaration."""

    id: str
    kind: str
    title: str
    inputs: tuple = ()
    outputs: tuple = ()
    fields: tuple = ()
    relations: tuple = ()
    policy_id: str | None = None
    library_reason: str | None = None
    adapter: str | None = None                           # the function of research.adapters this component wraps (adapter kind only)
    bound: str | None = None                             # dotted name of the existing function the executor will call (set by P25.01.04); None until then
    doc: str = ""

    def __post_init__(self):
        import re

        if not re.fullmatch(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+", self.id):
            raise ValueError(f"component id {self.id!r} must look like family.name in lower case")
        if self.kind not in KINDS:
            raise ValueError(f"component {self.id}: kind must be one of {KINDS}")
        has_policy, has_reason = self.policy_id is not None, self.library_reason is not None
        if has_policy == has_reason:
            raise ValueError(f"component {self.id}: declare exactly one of a benchmark policy_id or a library_reason (got {'both' if has_policy else 'neither'}): an ungated node type is a bypass")
        if has_policy:
            try:
                bp.get(self.policy_id)
            except ValueError as exc:
                raise ValueError(f"component {self.id}: {exc}") from None
        elif not isinstance(self.library_reason, str) or len(self.library_reason.strip()) < MIN_REASON:
            raise ValueError(f"component {self.id}: a library reason must state in a sentence why no benchmark applies (at least {MIN_REASON} characters)")
        for p in (*self.inputs, *self.outputs):
            if p.type not in PORT_TYPES:
                raise ValueError(f"component {self.id}: port {p.name!r} has type {p.type!r}; the types are {PORT_TYPES}")
        if not self.outputs:
            raise ValueError(f"component {self.id}: a node declares at least one output")
        for group, label in ((self.inputs, "input"), (self.outputs, "output")):
            names = [p.name for p in group]
            if len(set(names)) != len(names):
                raise ValueError(f"component {self.id}: duplicate {label} port name")
        if self.adapter is not None:
            if self.kind != "adapter":
                raise ValueError(f"component {self.id}: only an adapter component names an adapter")
            if not callable(getattr(ad, self.adapter, None)):
                raise ValueError(f"component {self.id}: research.adapters has no function {self.adapter!r}: an adapter node converts only through an existing adapter")
        elif self.kind == "adapter":
            raise ValueError(f"component {self.id}: an adapter component must name the research.adapters function it wraps")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError(f"component {self.id}: duplicate config field")
        if has_policy:                                    # a gated node states its research mode explicitly
            if "research_mode" not in names:
                raise ValueError(f"component {self.id}: a policy-gated component must have a research_mode field")
        elif "research_mode" in names:
            raise ValueError(f"component {self.id}: a library component has no research mode")

    @property
    def gated(self) -> bool:
        return self.policy_id is not None

    @property
    def runnable(self) -> bool:
        return self.bound is not None

    def input(self, name: str) -> Port | None:
        return next((p for p in self.inputs if p.name == name), None)

    def output(self, name: str) -> Port | None:
        return next((p for p in self.outputs if p.name == name), None)

    def gate(self) -> dict:
        return {"policy_id": self.policy_id} if self.gated else {"library_reason": self.library_reason}

    def check_config(self, raw: Any, path: str = "config") -> tuple[dict, list]:
        return validate_fields(self.fields, raw, path, self.relations)

    def as_dict(self) -> dict:
        pol = bp.get(self.policy_id) if self.gated else None
        return {"id": self.id, "kind": self.kind, "title": self.title, "inputs": [p.as_dict() for p in self.inputs], "outputs": [p.as_dict() for p in self.outputs],
                "config": [f.describe() for f in self.fields], "gate": self.gate(), "adapter": self.adapter, "runnable": self.runnable, "doc": self.doc,
                "runner_status": pol.runner_status if pol else None, "baselines_required": list(pol.baselines_required) if pol else []}


class Registry:
    """A node-type table. :data:`REGISTRY` is the platform's; tests build their own."""

    def __init__(self):
        self._items: dict[str, Component] = {}

    def register(self, c: Component) -> Component:
        if not isinstance(c, Component):
            raise TypeError("register a Component")
        if c.id in self._items:
            raise ValueError(f"component {c.id!r} is already registered")
        self._items[c.id] = c
        return c

    def get(self, cid: Any) -> Component | None:
        return self._items.get(cid) if isinstance(cid, str) else None

    def __iter__(self):
        return iter(sorted(self._items.values(), key=lambda c: c.id))

    def __len__(self) -> int:
        return len(self._items)

    def ids(self) -> list:
        return sorted(self._items)


# ------------------------------------------------------------------------------------------------------------------ the platform's components
_MODE = Field("research_mode", CHOICE, "formal", choices=MODES, doc="formal (default): the benchmark ladder is required before the run; exploratory: explicit UNVALIDATED mode, never promotable")
REGISTRY = Registry()


def _neural_kinds(policy_id: str) -> tuple:
    arch = set(bp.get(policy_id).architectures)
    return tuple(k for k in (*ps.DEEP_KINDS, *ps.GRAPH_KINDS, *ps.AGENT_KINDS) if k in arch)


def _dates_ordered(cfg: dict) -> str | None:
    if not cfg["start"] <= cfg["end"] <= cfg["as_of"]:
        return "start <= end <= as_of is required (data may not be taken from after the as-of date)"
    return None


REGISTRY.register(Component(
    "data.snapshot", "data", "Point-in-time data snapshot", (), (Port("snapshot", "DataSnapshot"),),
    (Field("dataset", TEXT, doc="id of a committed dataset version"), Field("assets", TICKERS), Field("start", DATE), Field("end", DATE), Field("as_of", DATE, doc="the decision date: nothing later than this is read")),
    (_dates_ordered,), library_reason="reads a committed dataset version as of a stated date and recomputes nothing: it produces no signal and no score",
    doc="Wraps the point-in-time dataset (research.datalayer / research.adapters.dataset_contracts) once bound."))
REGISTRY.register(Component(
    "data.ml_experiment_report", "data", "Stored ML experiment report", (), (Port("report", "ExperimentReport"),), (Field("run_id", TEXT, doc="id of a run in the ML registry"),),
    library_reason="reads the stored report.json of an earlier experiment and recomputes nothing: it produces no signal and no score",
    doc="Source of the records the adapter components convert."))
REGISTRY.register(Component(
    "features.build", "features", "Feature set from a snapshot", (Port("snapshot", "DataSnapshot"),), (Port("features", "FeatureSet"),),
    (Field("feature_set", TEXT, doc="name of a registered feature recipe"), Field("lookback", INT, 252, 1, 5000, doc="trading days of history a feature may use")),
    library_reason="a deterministic transformation of the supplied snapshot into features known by the as-of date: it forecasts nothing and scores nothing"))
REGISTRY.register(Component(
    "forecast.ml_neural", "forecaster", "Neural forward-return forecaster (ML path)", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),),
    (Field("model", CHOICE, choices=_neural_kinds("ml.forward_return.neural")), Field("params", ML_PARAMS, {}, doc="the model's settings; every default is filled and recorded"),
     Field("horizon", INT, 21, 1, 252, doc="forward horizon in trading days"), _MODE), policy_id="ml.forward_return.neural"))
REGISTRY.register(Component(
    "forecast.factor_mlp", "forecaster", "MLP factor model", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), (_MODE,), policy_id="ml.factor_mlp",
    doc="The policy fixes the horizon at 21 trading days."))
REGISTRY.register(Component(
    "forecast.tsfm", "forecaster", "Time-series foundation model (zero-shot)", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),),
    (Field("model", CHOICE, choices=("chronos", "timesfm")), _MODE), policy_id="tsfm.zero_shot"))
REGISTRY.register(Component(
    "forecast.distribution_neural", "forecaster", "Neural predictive distribution (MDN, probabilistic NN)", (Port("features", "FeatureSet"),), (Port("distribution", "DistributionForecast"),),
    (Field("model", CHOICE, choices=("mdn", "pnn_normal", "pnn_t")), Field("horizon", INT, 21, 1, 252), _MODE), policy_id="dist.mdn_pnn"))
REGISTRY.register(Component(
    "forecast.graph", "forecaster", "Graph forecaster", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), (_MODE,), policy_id="graph.forecast",
    doc="Its policy has no benchmark runner (runner_status not_implemented): a formal run is refused, exploratory is the only mode."))
# The remaining benchmark-policy entries (P25.06.01: one gated component per registry entry). Port types are the nearest existing contracts; a component declares only what the policy needs to resolve
# (architecture choice and research mode): its training configuration is the platform's own and is not duplicated here.
for _cid, _title, _pid, _in, _out in (
        ("forecast.network_gnn", "Graph neural network (node-level prediction)", "network.gnn", Port("features", "FeatureSet"), Port("forecast", "AlphaForecast")),
        ("hedging.deep", "Deep hedging policy", "hedging.deep", Port("snapshot", "DataSnapshot"), Port("decision", "PortfolioDecision")),
        ("model.neural_sde", "Neural SDE calibration", "sde.neural", Port("snapshot", "DataSnapshot"), Port("distribution", "DistributionForecast")),
        ("model.pinn", "Physics-informed network (pricing PDE)", "pinn", Port("snapshot", "DataSnapshot"), Port("distribution", "DistributionForecast")),
        ("control.rl_deep", "Deep reinforcement-learning policy", "rl.deep", Port("snapshot", "DataSnapshot"), Port("decision", "PortfolioDecision")),
        ("scenario.generative", "Generative scenario model", "scenario.generative", Port("snapshot", "DataSnapshot"), Port("distribution", "DistributionForecast"))):
    REGISTRY.register(Component(_cid, "forecaster", _title, (_in,), (_out,), (Field("model", CHOICE, choices=tuple(bp.get(_pid).architectures)), _MODE), policy_id=_pid,
                                doc=f"Gated by benchmark policy {_pid} (runner_status {bp.get(_pid).runner_status}); a policy whose runner is not implemented refuses a formal run."))
REGISTRY.register(Component(
    "risk.historical", "risk", "Historical-simulation VaR and expected shortfall", (Port("snapshot", "DataSnapshot"),), (Port("risk", "RiskForecast"),),
    (Field("confidence", FLOAT, 0.99, 0.5, 1.0, low_open=True, high_open=True), Field("horizon_days", INT, 1, 1, 60)),
    library_reason="a descriptive tail statistic of the supplied history under stated assumptions: it forecasts no return and ranks no asset"))
REGISTRY.register(Component(
    "portfolio.construct", "portfolio", "Portfolio construction", (Port("forecast", "AlphaForecast"), Port("risk", "RiskForecast", False)), (Port("decision", "PortfolioDecision"),),
    (Field("objective", CHOICE, "risk_parity", choices=tuple(OBJECTIVES)), Field("cost_bps", FLOAT, 0.0, 0.0, 1000.0)),
    library_reason="a deterministic optimiser over the forecasts it is given: it adds no signal, and its output tier is inherited from those inputs"))
REGISTRY.register(Component(
    "execution.simulate", "execution", "Execution simulation (no orders)", (Port("decision", "PortfolioDecision"),), (Port("plan", "ExecutionPlan"),),
    (Field("fill_convention", CHOICE, "next_close", choices=tuple(C.FILL_CONVENTIONS)),),
    library_reason="a simulator of fills under stated assumptions: it submits no order, holds no credential, and its output tier is inherited from the decision"))
# Reference baselines (owner directive Part B item 10): forecasters that PRODUCE SCORES and serve as the comparison rungs of benchmark ladders. They are declared with their own role (reference_baseline, see
# experiment.inheritance.ROLE_TABLE), not as "no signal". Their task-specific benchmark-policy entries are a later serialised task (proposal: docs/adr/ADR-0009-baseline-policies.md); until those entries exist
# the declaration below is a library reason and ``experiment.inheritance`` caps their outputs at the exploratory tier (fail closed: no portfolio can be formal-lineage on a baseline whose policy is pending).
_BASELINE_REASON = ("reference baseline forecaster: it produces scores and is a comparison rung of benchmark ladders, never a candidate for promotion; its benchmark-policy entry is proposed in ADR-0009 and is pending")
for _bid, _title, _extra in (("naive", "Naive forecast (last value)", ()), ("historical_mean", "Historical-mean forecast", (Field("window", INT, 252, 2, 5000),)),
                             ("persistence", "Persistence forecast", ()), ("random_walk", "Random walk (zero-change) forecast", ()),
                             ("seasonal_naive", "Seasonal naive forecast", (Field("season", INT, 5, 2, 400, doc="period in observations; the value one season ago is the forecast"),)),
                             ("ridge", "Ridge-regression forecast on trailing returns", (Field("alpha", FLOAT, 1.0, 0.0, 1e6, low_open=True), Field("lookback", INT, 21, 1, 1000)))):
    REGISTRY.register(Component(f"baseline.{_bid}", "baseline", _title, (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (Field("horizon", INT, 21, 1, 252), *_extra),
                                library_reason=_BASELINE_REASON, doc="Reference baseline component (role reference_baseline)."))
REGISTRY.register(Component(
    "adapter.artifact_from_report", "adapter", "ModelArtifact from an experiment report", (Port("report", "ExperimentReport"),), (Port("artifact", "ModelArtifact"),), (),
    library_reason="converts a stored record to a typed contract through the existing adapter and computes nothing new", adapter="artifact_from_report"))
REGISTRY.register(Component(
    "adapter.manifest_from_experiment", "adapter", "ExperimentManifest from an experiment report", (Port("report", "ExperimentReport"),), (Port("manifest", "ExperimentManifest"),), (),
    library_reason="converts a stored record to a typed contract through the existing adapter and computes nothing new", adapter="manifest_from_experiment"))


def check_output(port_type: str, value: Any) -> Any:
    """Contract validation of one node output (timestamps, provenance, the rules of ``research.contracts``). A contract object is re-validated by rebuilding it (its ``__post_init__`` runs again); an
    experiment report must be an object with an ``id`` and a ``config_hash``. Raises ``research.contracts.ContractError``; returns the value. The executor (P25.04.*) calls this on every node output."""
    import dataclasses
    from collections.abc import Mapping

    if port_type in RECORD_TYPES:
        if not isinstance(value, Mapping) or not value.get("id") or not value.get("config_hash"):
            raise C.ContractError(f"{port_type} must be an object with an id and a config_hash")
        return value
    cls = C.CONTRACTS.get(port_type)
    if cls is None or port_type == "Provenance":
        raise C.ContractError(f"{port_type!r} is not a port type; the types are {PORT_TYPES}")
    if not isinstance(value, cls):
        raise C.ContractError(f"the output must be a {port_type}, not {type(value).__name__}")
    dataclasses.replace(value)
    return value
