"""One declarative input contract for the CLI, Python and the stateless agent."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from formalgen.phenomena.interventions import intervention


VERSION = "milfoil/experiment/v1"
MAX_COUNT = 1_000_000_000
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


class Translation(Record):
    """Let an earlier output stand for an input in another unit: input = plus + times × output."""

    output: str
    times: Number = 1
    plus: Number = 0
    whole: bool = Field(default=False, description="Round to the nearest whole number, for an input that counts")
    reason: str = Field(max_length=240, pattern=r"\S", description="Why the one becomes the other in this topic")

    @model_validator(mode="after")
    def _check(self):
        if not self.times:
            raise ValueError("A translation carries the output over, so times is not 0")
        return self


class Step(Record):
    """Feed an earlier output to a downstream input, as it is in the identical unit or through a stated translation."""

    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    model: str
    links: dict[str, str | Translation] = Field(min_length=1)

    def sources(self):
        """The earlier output that each linked input reads."""
        return {key: link if isinstance(link, str) else link.output for key, link in self.links.items()}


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


class Observation(Measurement):
    """A result of one more independent trial, or a count of trials that gave the same result."""

    count: int = Field(default=1, ge=1, le=MAX_COUNT)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Retain the canonical bytes of studies made before tests could repeat.
        data = handler(self)
        if self.count == 1:
            data.pop("count", None)
        return data


class Action(Record):
    """Observed counts and possible success rates if assigned to the other occasions."""

    successes: int = Field(ge=0)
    total: int = Field(gt=0)
    otherwise: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def _check(self):
        if self.successes > self.total:
            raise ValueError("Successes cannot exceed total")
        if self.otherwise and len(set(self.otherwise)) != len(self.otherwise):
            raise ValueError("Use distinct counterfactual rates")
        return self


class CausalWorlds(Record):
    """Keep the joint action/outcome table fixed. Vary only the missing potential outcomes."""

    basis: Literal["illustrative", "observed"]
    outcome: str = Field(pattern=r"\S")
    actions: dict[Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")], Action] = Field(
        min_length=2, max_length=6)

    def generate(self):
        if not 2 <= prod(len(a.otherwise) if a.otherwise else 2 for a in self.actions.values()) <= 64:
            raise ValueError("Generate between 2 and 64 causal worlds")
        choices = {}
        for name, a in sorted(self.actions.items()):
            # Selection preserves the other occasions' usual outcomes. Transfer
            # gives them the rate among those who already chose this action.
            choices[name] = {str(q): q for q in a.otherwise} if a.otherwise else {"selection": 0, "transfer": 1}
        worlds = {}
        for labels in product(*choices.values()):
            world = dict(zip(choices, labels))
            key = "|".join(f"{name}={label}" for name, label in world.items())
            worlds[key] = {name: choices[name][label] for name, label in world.items()}
        return worlds

    def inputs(self):
        return {name: "success probability on other occasions" if a.otherwise else "0 selection, 1 transfer"
                for name, a in sorted(self.actions.items())}

    def counts(self):
        return sum(a.successes for a in self.actions.values()), sum(a.total for a in self.actions.values())

    def predict(self, assumptions, *, exact=False):
        successes, total = self.counts()
        result = {}
        for name, a in self.actions.items():
            value = assumptions[name]
            if a.otherwise:
                probability = (a.successes + (total - a.total) * Fraction(str(value))) / total
            else:
                probability = Fraction(a.successes, a.total) if value else Fraction(successes, total)
            result[name] = probability if exact else float(probability)
        return result

    def report(self, next_test):
        successes, total = self.counts()
        return dict(basis=self.basis, outcome=self.outcome, baseline=successes / total,
                    next_intervention=next_test.split(":", 1)[1] if next_test else None,
                    effect_bounds={k: [(a.successes - successes) / total,
                                       (a.successes + total - a.total - successes) / total]
                                   for k, a in self.actions.items()})


class Study(Record):
    basis: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    prior: dict[str, Number] | Literal["uniform"]
    probes: dict[str, Probe | BernoulliProbe]
    cost_unit: str
    objective: Literal["information", "decision"] = "information"
    require_targets: bool = False
    observations: list[Observation] = []
    proposed: list[str] = Field(default=[], description="Written by fork. Tests an earlier study proposed that still "
                                                        "await a first result")
    holdout: list[Measurement] = []
    policy: dict | None = None
    preference: dict | None = None
    choice: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Retain the canonical bytes of v1 studies made before this option.
        data = handler(self)
        if self.objective == "information":
            data.pop("objective", None)
        if not self.require_targets:
            data.pop("require_targets", None)
        if not self.proposed:
            data.pop("proposed", None)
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
    worlds: CausalWorlds | None = None
    sweep: Search = Search()
    targets: dict[str, Bounds] = {}
    crossing: CrossingRequest | None = None
    patterns: dict[str, Pattern] = Field(default_factory=dict, max_length=32)
    cutoffs: dict[str, Grid] = {}
    design: Study | None = None
    claims: list[dict] = []
    parent: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _generate(self):
        if self.worlds:
            if (self.model != "causation" or self.kind != "simulation" or self.fixed or self.controls
                    or self.projections or self.steps or self.crossing):
                raise ValueError("Causal worlds require a standalone causation simulation with empty fixed and controls")
            if self.design and any(not isinstance(p, BernoulliProbe) for p in self.design.probes.values()):
                raise ValueError("Causal worlds require Bernoulli probes")
            generated = self.worlds.generate()
            if self.hypotheses and self.hypotheses != generated:
                raise ValueError("Causal worlds generate their own hypotheses")
            self.hypotheses = generated
            self.stated = True
        if self.design and self.design.prior == "uniform":
            if not self.worlds:
                raise ValueError("A uniform prior shorthand requires generated causal worlds")
            self.design.prior = dict.fromkeys(self.hypotheses, 1 / len(self.hypotheses))
        if self.design and self.design.objective == "decision":
            if not self.worlds or self.design.policy is not None or self.design.preference is not None:
                raise ValueError("The decision objective requires causal worlds without policy or preference replay")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.crossing is None:
            data.pop("crossing", None)
        if self.worlds is None:
            data.pop("worlds", None)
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
