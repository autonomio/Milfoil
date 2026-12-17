"""Behavior change models, designs and their sources. Never fetch data or deploy an intervention."""

import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import sys

from ..manifest import digest, unique
from ..tracing import traced


LENSES = {
    "behavior": tuple(f"R{i:02d}" for i in range(1, 15)),
    "switching": ("R09", "R10", "R11"),
    "renewal": ("R09",),
    "learning": ("R07", "R08"),
    "causation": ("R10", "R12", "R13", "R14"),
}

FORECASTS = {
    "transfer_response": ("behavior", "Action after a change in opportunity"),
    "follow_through": ("behavior", "Follow-through across studies"),
    "next_move": ("learning", "Next adjustment after a prediction error"),
    "age_forecast": ("renewal", "Event risk by elapsed time"),
    "selection_sensitivity": ("causation", "Sensitivity to residual selection"),
}


def forecast_catalog(lens="behavior"):
    return {k: title for k, (name, title) in FORECASTS.items() if lens in ("behavior", name)}


@lru_cache
def _records(name):
    rows = json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in rows}


def catalog():
    return {k: v["name"] for k, v in _records("models").items()}


def applies(study, lens):
    if study in FORECASTS:
        return study in forecast_catalog(lens)
    routes = _records("resources").get(study, {}).get("routes", [study])
    return any(key in LENSES.get(lens, ()) for key in routes)


def method_catalog(lens="behavior"):
    return {k: v["name"] for k, v in _records("resources").items() if applies(k, lens)}


@lru_cache
def _methods():
    from importlib import import_module

    registry = {}
    modules = (
        "designs policies trials events states attention panels contrasts followup measurement "
        "coding memory twostep learning discount latency limits dynamics reports logs mobility"
    )
    for name in modules.split():
        module = import_module("." + name, __name__)
        for key, method in module.METHODS.items():
            if key in registry or key not in _records("resources"):
                raise RuntimeError(f"Unknown or duplicate behavior method {key}")
            registry[key] = method
    if registry.keys() != _records("resources").keys():
        raise RuntimeError("Missing behavior method for an indexed source")
    return registry


# Keep the numerical stack off unrelated chat and catalog paths.
def _model(study):
    from .observation import Opportunity, PromptFit, Detection, Pathway
    from .choice import Timing, Valuation, Learning, Retrieval
    from .practice import Effort, Strategies, Control
    from .impact import Network, Transfer, Identification

    return {
        "R01": Opportunity,
        "R02": PromptFit,
        "R03": Detection,
        "R04": Pathway,
        "R05": Timing,
        "R06": Valuation,
        "R07": Learning,
        "R08": Retrieval,
        "R09": Effort,
        "R10": Strategies,
        "R11": Control,
        "R12": Network,
        "R13": Transfer,
        "R14": Identification,
    }[study]


def _native(v):
    if isinstance(v, dict):
        return {k: _native(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_native(x) for x in v]
    if hasattr(v, "tolist"):
        return v.tolist()
    return v


@traced
def analyze_behavior(study=None, data=None, *, example=False, source=None):
    """List studies, inspect one schema or source, or calculate from explicit data."""
    if source is not None:
        if study is not None or data is not None or example or source not in _records("resources"):
            raise ValueError("Request one known source ID by itself")
        return deepcopy(_records("resources")[source])
    if study is None and data is None and not example:
        return dict(studies=catalog(), sources={k: r["name"] for k, r in _records("resources").items()}, forecasts=forecast_catalog())
    if study in FORECASTS:
        from .forecasts import MODELS

        model, formula, limit, sources, demo = MODELS[study]
        lens, name = FORECASTS[study]
        entry = dict(id=study, lens=lens, name=name, formula=formula, limit=limit, sources=list(sources))
    elif study in catalog():
        model = _model(study)
        entry = deepcopy(_records("models")[study])

        def demo():
            return _records("examples")[study]["data"]
    elif study in _methods():
        model, demo = _methods()[study]
        record = _records("resources")[study]
        entry = dict(
            id=study,
            name=record["name"],
            formula=record["model"],
            sources=[study],
            **{k: deepcopy(record[k]) for k in ("measurement", "test", "limit", "routes", "url", "locator")},
        )
    else:
        raise ValueError("Select a behavior study, forecast or source ID from the index")
    if data is None:
        data = _native(demo())
        if not example:
            return dict(**entry, schema=model.model_json_schema(), example=deepcopy(data))
    elif example:
        raise ValueError("Supply data or request the example, never both")
    import numpy as np
    from pydantic import ValidationError

    try:
        doc = model.model_validate(data)
    except ValidationError as error:
        issue = error.errors(include_input=False, include_url=False)[0]
        raise ValueError(".".join(map(str, issue["loc"])) + " " + issue["msg"]) from None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _native(doc.run())
    except np.linalg.LinAlgError as error:
        raise ValueError("Model parameters are not identified by these observations") from error
    except ModuleNotFoundError as error:
        if error.name == "scipy":
            raise ValueError("Install milfoil[solvers] for numerical fitting") from error
        raise
    json.dumps(result, allow_nan=False)
    return dict(
        study=study,
        name=entry["name"],
        data_id=digest(data),
        example=example,
        estimates=result,
        formula=entry["formula"],
        limit=entry["limit"],
        sources=entry["sources"],
    )


def main(argv):
    parser = argparse.ArgumentParser(prog="milfoil behavior", description=__doc__)
    parser.add_argument("study", nargs="?", help="Study, forecast or source ID, e.g. R04, next_move or B12. Omit for the index.")
    parser.add_argument("input", nargs="?", help="JSON data file or - for stdin. Omit to inspect the study.")
    parser.add_argument("--example", action="store_true", help="Run the packaged synthetic example")
    parser.add_argument("--source", help="Inspect one source by ID")
    args = parser.parse_args(argv)
    try:
        data = None
        if args.input:
            text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
            data = json.loads(text, object_pairs_hook=unique)
            if not isinstance(data, dict):
                raise ValueError("Supply a JSON object")
        result = analyze_behavior(args.study, data, example=args.example, source=args.source)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, TypeError, ArithmeticError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
