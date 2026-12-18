"""One declarative input contract for the CLI, Python and the stateless agent."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from formalgen.phenomena.interventions import intervention


VERSION = "milfoil/experiment/v1"
Number = int | float
Tick = Number | str


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Grid(Record):
    start: Tick
    step: Tick
    count: int = Field(gt=0)


class Projection(Record):
    offset: Tick = 0
    terms: dict[str, Tick]


class Step(Record):
    """Feed an earlier output to a downstream input in the identical unit."""

    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    model: str
    links: dict[str, str] = Field(min_length=1)


class Search(Record):
    mode: Literal["exact", "sample"] = "exact"
    budget: int = Field(default=10_000, gt=0)
    seed: int = Field(default=0, ge=0)
    retain: int = Field(default=64, ge=0, le=10_000)


class Bounds(Record):
    min: Number | None = None
    max: Number | None = None


class CrossingRequest(Record):
    """Round the first continuous target crossing to these decimal places."""

    places: int = Field(ge=0, le=15)


class Pattern(Record):
    display: str
    ranks: list[int | None] = Field(min_length=2, max_length=32)


class Probe(Record):
    sigma: Number = Field(gt=0)
    cost: Number = Field(gt=0)
    threshold: Number | None = None
    thresholds: list[Number] | None = Field(default=None, min_length=2)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Preserve the canonical manifest of existing midpoint probes.
        data = handler(self)
        for key in ("threshold", "thresholds"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class BernoulliProbe(Record):
    """The named display already predicts the probability of observing a one."""

    law: Literal["bernoulli"]
    cost: Number = Field(gt=0)


class Measurement(Record):
    test: str
    value: Number | None


class Study(Record):
    basis: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    prior: dict[str, Number]
    probes: dict[str, Probe | BernoulliProbe]
    cost_unit: str
    require_targets: bool = False
    observations: list[Measurement] = []
    holdout: list[Measurement] = []
    policy: dict | None = None
    preference: dict | None = None
    choice: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Retain the canonical bytes of v1 studies made before this option.
        data = handler(self)
        if not self.require_targets:
            data.pop("require_targets", None)
        return data


class Manifest(Record):
    version: Literal["milfoil/experiment/v1"]
    model: str
    question: str = Field(min_length=1)
    kind: Literal["simulation", "observation", "control"] = "simulation"
    # The question gives the system and every input, as a textbook or what-if problem does.
    # The answer then follows from them exactly, so no forecast range applies.
    stated: bool = False
    fixed: dict[str, Number]
    controls: dict[str, Grid | list[Tick]]
    displays: list[str] = Field(min_length=1)
    steps: list[Step] = []
    projections: dict[str, Projection] = {}
    hypotheses: dict[str, dict[str, Number]] = {}
    sweep: Search = Search()
    targets: dict[str, Bounds] = {}
    crossing: CrossingRequest | None = None
    patterns: dict[str, Pattern] = Field(default_factory=dict, max_length=32)
    cutoffs: dict[str, Grid] = {}
    design: Study | None = None
    claims: list[dict] = []
    parent: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.crossing is None:
            data.pop("crossing", None)
        # Experiments made before this option keep their canonical bytes.
        if not self.stated:
            data.pop("stated", None)
        return data


def template(name):
    """Expand a catalog contrast to a standalone manifest, never an implicit default."""
    item = intervention(name)
    return dict(version=VERSION, question=item["description"],
                **{k: item[k] for k in ("kind", "model", "fixed", "controls", "displays")})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def require_json(value):
    """Prevent lossy coercion of mapping keys, tuples and datetimes in programmatic calls."""
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Expected a text key, got {key!r}")
            require_json(child)
    elif isinstance(value, list):
        for child in value:
            require_json(child)
    elif value is not None and type(value) not in (int, float, str, bool):
        raise ValueError("Use JSON-compatible scalars, arrays and objects")


def digest(value):
    return "sha256:" + sha256(canonical(value).encode()).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Expected a unique text key, got {key!r}")
        result[key] = value
    return result


def read_document(path):
    """JSON or a safe, alias-free YAML subset with the same JSON value types."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return json.loads(text, object_pairs_hook=unique)

    import yaml

    class Loader(yaml.SafeLoader):
        def compose_node(self, parent, index):
            if self.check_event(yaml.AliasEvent):
                raise ValueError("YAML aliases are not allowed")
            return super().compose_node(parent, index)

        def construct_mapping(self, node, deep=False):
            return unique(self.construct_pairs(node, deep=True))

    try:
        result = yaml.load(text, Loader=Loader)
        canonical(result)
        return result
    except (yaml.YAMLError, TypeError) as error:
        raise ValueError(f"Invalid YAML manifest: {error}") from error
