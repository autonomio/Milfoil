"""Stateless, versioned JSON access to Milfoil. Read one request from stdin."""

import argparse
from contextlib import closing
from functools import partial
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from formalgen.equation_catalog import catalogs
from formalgen.phenomena import FAMILIES, standing
from formalgen.milfoil import BACKENDS, CARDS

from . import QUESTIONS, STATUSES, __version__, equation, evaluate_plan, investigate, report
from .symbolic import Reading
from .behavior import analyze_behavior, catalog as behavior_catalog, forecast_catalog, method_catalog
from .tracing import local_events, traced


class _Object(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_serialization_defaults_required=True)


class _Request(_Object):
    version: Literal["milfoil/v1"]


class Catalog(_Request):
    """Discover references, model IDs and the evidence vocabulary."""

    operation: Literal["catalog"]


class Equation(_Request):
    """Look up a catalog/id. Supply a check object or request a built-in information example."""

    operation: Literal["equation"]
    reference: str
    check: dict | None = None
    dimensions: bool = False
    example: bool = False


class Phenomenon(_Request):
    """Predict in declared units. Omitting inputs runs the packaged example."""

    operation: Literal["phenomenon"]
    name: str
    inputs: dict[str, int | float] | None = None
    check: bool = False


Solver = Literal[*BACKENDS]


class _Stage(_Object):
    solvers: list[Solver] = Field(min_length=1)
    requires_support: list[Solver] = []


class _Claim(_Object):
    id: str
    statement: str = ""
    question: Literal[*QUESTIONS] = "mathematical_possibility"
    assumptions: list[str] = []
    domain: dict = {}
    units: dict = {}
    parameters: dict[Literal[*BACKENDS, "investigation", "model", "fuller"], dict]
    stages: list[_Stage] = Field(min_length=1)


# The most claims one evaluate may carry. Each claim can take a solver its full work, so a longer list is refused before
# anything runs, rather than left to run for as long as it is long.
CLAIMS = 32


class Evaluate(_Request):
    """Run an inline plan. Lean and CalculiX require an explicit trusted base from the host."""

    operation: Literal["evaluate"]
    claims: list[_Claim] = Field(min_length=1, max_length=CLAIMS)

    @field_validator("claims", mode="before")
    @classmethod
    def _few(cls, claims):
        if isinstance(claims, list) and len(claims) > CLAIMS:
            raise PydanticCustomError("too_many_claims", "{count} claims are more than the {most} one evaluate may carry. Send the rest in "
                                      "another evaluate", dict(count=len(claims), most=CLAIMS))
        return claims


class _Test(_Object):
    cost: float = Field(gt=0)
    likelihoods: dict[str, dict[str, float]]


class _Observation(_Object):
    test: str
    outcome: str | None


class Investigate(_Request):
    """Rank finite tests by expected information per unit cost."""

    operation: Literal["investigate"]
    prior: dict[str, float]
    cost_unit: str
    tests: dict[str, _Test]
    observations: list[_Observation] = []
    policy: dict | None = None


class Experiment(_Request):
    """Compile and run the same inline documents as the experiment CLI."""

    operation: Literal["experiment"]
    action: Literal["template", "describe", "schema", "validate", "profile", "compile",
                    "run", "replay", "fork", "compare"]
    name: str | None = None
    document: dict | None = None
    other: dict | None = None
    observation: dict | list[dict] | None = None
    choice: str | None = None


class Behavior(_Request):
    """Supply a study, forecast or source ID. Omit data for the schema and example. Use source alone for provenance."""

    operation: Literal["behavior"]
    study: str | None = None
    data: dict | None = None
    example: bool = False
    source: str | None = None


class Symbolic(_Request, Reading):
    """I Ching and BaZi hypotheses for a named subject, outside the evidence profiles."""

    operation: Literal["symbolic"]


class Success(_Object):
    version: Literal["milfoil/v1"] = "milfoil/v1"
    ok: Literal[True] = True
    result: dict


class Failure(_Object):
    version: Literal["milfoil/v1"] = "milfoil/v1"
    ok: Literal[False] = False
    error: Literal["invalid_request", "execution_error"]
    message: str


_REQUEST = TypeAdapter(Annotated[Catalog | Equation | Phenomenon | Evaluate | Investigate | Symbolic | Experiment | Behavior,
                                 Field(discriminator="operation")])


def schema():
    """Return two independent JSON Schema documents for tool registration."""
    return {"request": _REQUEST.json_schema(),
            "response": TypeAdapter(Success | Failure).json_schema(mode="serialization")}


def _execute(request, trusted_base):
    if isinstance(request, Catalog):
        return {
            "package_version": __version__,
            "behavior": behavior_catalog(),
            "behavior_methods": method_catalog(),
            "behavior_forecasts": forecast_catalog(),
            "equations": {item["id"]: item["equations"] for item in catalogs()},
            "phenomena": {key: family["name"] for key, family in FAMILIES.items()},
            "standing": {key: standing(key)["grade"] for key in FAMILIES},
            "backends": {key: kind for key, (_, kind) in BACKENDS.items()},
            "questions": QUESTIONS, "statuses": STATUSES,
            "symbolic": {"iching": ["hexagram", "lines", "positions"],
                         "bazi": [["year", "month", "day", "hour"], ["factors"]]},
        }
    if isinstance(request, Symbolic):
        return request.analyze()
    args = request.model_dump(exclude={"operation", "version"})
    if isinstance(request, Behavior):
        return analyze_behavior(**args)
    if isinstance(request, Experiment):
        from .experiment_cli import dispatch

        return dispatch(**args, trusted_base=trusted_base, limit=100_000)
    if isinstance(request, Equation):
        return equation(**args)
    if isinstance(request, Phenomenon):
        return report(**args)
    if isinstance(request, Investigate):
        return investigate(**args)
    trusted = [card for card in CARDS.values() if card.files]
    if trusted_base is None and any(
        CARDS[name].files
        for claim in request.claims for stage in claim.stages for name in stage.solvers
    ):
        raise ValueError(f"{' and '.join(card.library for card in trusted)} require a trusted plan and a host-supplied --trusted-base")
    from .experiments import engine_identity

    # An evaluation names its engine as an experiment's plan does, so a replay can tell what made it.
    return evaluate_plan(args, base=trusted_base) | {"engine": engine_identity(claims=True)}


def _failure(error, message):
    return Failure(error=error, message=message).model_dump()


@partial(traced, operation="agent")
def run(document, *, trusted_base: Path | None = None):
    """Dispatch one JSON object. Success describes execution, never the truth of a claim."""
    try:
        json.dumps(document, allow_nan=False)
        request = _REQUEST.validate_python(document)
        result = _execute(request, trusted_base)
    except ValidationError as error:
        issue = error.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, issue["loc"])) or "request"
        return _failure("invalid_request", f"{field}: {issue['msg']}")
    except (ValueError, TypeError, ArithmeticError, KeyError, RecursionError) as error:
        return _failure("invalid_request", str(error))
    except (OSError, ImportError, RuntimeError) as error:
        return _failure("execution_error", str(error))
    try:
        json.dumps(result, allow_nan=False)
        return Success(result=result).model_dump(mode="json")
    except (ValueError, TypeError) as error:
        return _failure("execution_error", str(error))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}")
        result[key] = value
    return result


def _attached(document, target, purpose, partial):
    """Submit through the desk's revision-checked path. Never retry outside the turn."""
    match = re.fullmatch(r"([0-9]{1,5})/([0-9a-f]{24})", target)
    if not match or not 1 <= int(match[1]) <= 65535:
        return _failure("invalid_request", "Expected PORT/REVISION from the waiting local inquiry")
    try:
        check = dict(purpose=purpose, request_json=json.dumps(document, allow_nan=False))
        reply = dict(checks=[check], partial=partial, answer=None)
        body = json.dumps(dict(action="respond", revision=match[2], reply=reply))
        with closing(HTTPConnection("127.0.0.1", int(match[1]), timeout=300)) as connection:
            connection.request("POST", "/api/v1/inquiry", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            state = json.load(response)
        if response.status != 200:
            return _failure("invalid_request" if response.status < 500 else "execution_error", state["error"])
        return state["thread"]["turns"][-1]["checks"][-1]["response"]
    except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return _failure("execution_error", "Check the local inquiry and its saved checks before retrying")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil agent", description=__doc__)
    parser.add_argument("--inquiry", metavar="PORT/REVISION", help="Submit to this waiting local desk")
    parser.add_argument("--purpose", help="Describe the question for this desk check")
    parser.add_argument("--partial", action="store_true", help="A later batch depends on this check")
    parser.add_argument("--events", action="store_true", help="Read the last 1000 standalone calls on this account")
    parser.add_argument("--schema", action="store_true", help="Print request and response schemas")
    parser.add_argument("--trusted-base", type=Path,
                        help="Enable native tools on trusted plans and resolve paths relative to this directory")
    args = parser.parse_args(argv)
    if args.inquiry is not None:
        if args.trusted_base or not (args.purpose or "").strip() or args.schema or args.events:
            parser.error("--inquiry requires --purpose and accepts only --partial alongside it")
    elif args.purpose is not None or args.partial:
        parser.error("--purpose and --partial require --inquiry")
    if args.events:
        try:
            print(json.dumps(dict(events=local_events())))
        except (OSError, RuntimeError, sqlite3.Error) as error:
            parser.exit(1, f"Milfoil event log: {type(error).__name__}\n")
        return 0
    if args.schema:
        print(json.dumps(schema(), indent=2))
        return 0
    try:
        document = json.load(sys.stdin, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as error:
        response = _failure("invalid_request", str(error))
    else:
        response = (_attached(document, args.inquiry, args.purpose, args.partial)
                    if args.inquiry is not None else run(document, trusted_base=args.trusted_base))
    print(json.dumps(response, allow_nan=False))
    if response["ok"]:
        return 0
    return 2 if response["error"] == "invalid_request" else 1
