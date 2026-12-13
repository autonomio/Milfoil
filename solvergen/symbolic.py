"""Explicit, falsifiable analogies. The symbolic result is never a solver evidence receipt."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from formalgen.phenomena import predict
from . import bazi, iching

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Value = Annotated[int, Field(ge=6, le=9)]
Position = Annotated[int, Field(ge=1, le=6)]
Role = Literal["peer", "output", "asset", "constraint", "support"]
Polarity = Literal["same", "opposite"]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Figure(_Input):
    """King Wen number and distinct changing positions, numbered from the bottom."""

    hexagram: int = Field(ge=1, le=64)
    moving: list[Position] = Field(default_factory=list, max_length=6)


class Cast(_Input):
    """Six values in bottom-to-top order. Only six and nine change."""

    lines: list[Value] = Field(min_length=6, max_length=6)


class Indicator(_Input):
    name: Label
    before: bool
    after: bool


class Threshold(_Input):
    """True when the named model output reaches the declared threshold in its native units."""

    name: Label
    model: Label
    output: Label
    at_least: int | float
    before: dict[str, int | float]
    after: dict[str, int | float]


class Contrast(_Input):
    """A modern encoding. True is solid. Keep position order and definitions fixed."""

    positions: list[Indicator | Threshold] = Field(min_length=6, max_length=6)


class Pillars(_Input):
    """Four normalized stem-branch pairs from Eight-Characters, with an optional fifth pair."""

    year: Label
    month: Label
    day: Label
    hour: Label
    period: Label | None = None


class Factor(_Input):
    """Role relative to the focal subject. Supply polarity only if justified independently."""

    name: Label
    role: Role
    polarity: Polarity | None = None
    when: Literal["before", "after", "both", "indicator"] = "both"


class Network(_Input):
    factors: list[Factor] = Field(min_length=1, max_length=10)


def _unique(names):
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("Give each factor a distinct name")


def _transition(spec, excerpts):
    names = [str(n) for n in range(1, 7)]
    if isinstance(spec, Figure):
        if len(set(spec.moving)) != len(spec.moving):
            raise ValueError("A position can change only once")
        start = iching.FIGURES[spec.hexagram]["lines"]
        end = "".join(str(int(bit) ^ (n in spec.moving)) for n, bit in enumerate(start, 1))
    elif isinstance(spec, Cast):
        start = "".join(str(value % 2) for value in spec.lines)
        end = "".join(str(int(value in (6, 7))) for value in spec.lines)
    else:
        names = [p.name for p in spec.positions]
        _unique(names)
        observations = []
        for p in spec.positions:
            row = p.model_dump()
            if isinstance(p, Threshold):
                values = {}
                for state in ("before", "after"):
                    result = predict(p.model, row[state])
                    if p.output not in result:
                        raise ValueError(f"{p.model} has no output {p.output!r}")
                    values[state] = result[p.output]
                row["values"] = values
                row["states"] = {key: value >= p.at_least for key, value in values.items()}
            else:
                row["states"] = {"before": p.before, "after": p.after}
            observations.append(row)
        start, end = ("".join(str(int(o["states"][t])) for o in observations) for t in ("before", "after"))
        result = iching.interpret(start, end, names, excerpts)
        result["encoding"] = observations
        for reading in result["priority"]:
            if reading["section"].startswith("line_"):
                reading["factor"] = names[int(reading["section"][-1])-1]
        return result
    return iching.interpret(start, end, names, excerpts)


class Reading(_Input):
    """One named subject. Native symbols and user-defined analogies remain distinguishable."""

    subject: Label
    iching: Figure | Cast | Contrast | None = None
    bazi: Pillars | Network | None = None
    excerpts: bool = False

    def _network(self, change):
        factors = [f.model_dump() for f in self.bazi.factors]
        _unique([f["name"] for f in factors])
        indicators = {p["name"]: p["states"] for p in change.get("encoding", [])}
        for item in factors:
            if item["when"] == "indicator":
                name = item["name"]
                if name not in indicators:
                    raise ValueError(f"{name!r} must match a named I Ching position")
                states = [t for t, active in indicators[name].items() if active]
                item["when"] = states[0] if len(states) == 1 else ("both" if states else "neither")
        network = bazi.relationships(factors)
        selected = {r["factor"] for r in change.get("priority", []) if "factor" in r}
        if selected:
            network["selected_tests"] = [i for i, t in enumerate(network["tests"])
                                         if selected.intersection(t["factors"])]
        return network

    def analyze(self):
        if self.iching is None and self.bazi is None:
            raise ValueError("Supply iching, bazi or both")
        result = dict(subject=self.subject, status="hypotheses_only",
                      limit="The mapping is an assumption. Check predictions independently against a rival.")
        if self.iching is not None:
            result["iching"] = _transition(self.iching, self.excerpts)
        if self.bazi is not None:
            if isinstance(self.bazi, Pillars):
                roles = bazi.chart(self.bazi.model_dump(exclude={"period"}), self.bazi.period)
            else:
                roles = self._network(result.get("iching", {}))
            roles["sources"] = bazi.references(self.excerpts)
            result["bazi"] = roles
        return result
