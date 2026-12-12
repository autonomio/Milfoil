"""Small executable models. Keep predictions, reference checks and observations distinct."""

import argparse
from copy import deepcopy
from importlib import import_module
import json
from math import isclose, isfinite
from pathlib import Path


MODELS = (
    "heat", "feedback", "oscillation", "growth", "selection",
    "cascade", "hysteresis", "fluctuations", "congestion", "learning",
)


def compare(name, actual, expected, *, method, atol=1e-9):
    """Report one scalar reference check using absolute tolerance in the stated units."""
    return dict(name=name, actual=actual, expected=expected, method=method, atol=atol,
                passed=isclose(actual, expected, rel_tol=0, abs_tol=atol))


def model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown phenomenon {name!r}")
    return import_module(f".{name}", __name__)


def predict(name, inputs):
    """Use only the named model and its declared inputs. No implicit defaults or unit inference."""
    module = model(name)
    if not isinstance(inputs, dict) or inputs.keys() != module.SPEC["inputs"].keys():
        raise ValueError(f"Expected inputs {module.SPEC['inputs']}")
    if any(type(x) not in (int, float) or not isfinite(x) for x in inputs.values()):
        raise ValueError("Inputs must be finite JSON numbers in the listed units")
    result = module.predict(**inputs)
    if result.keys() != module.SPEC["outputs"].keys() or not all(isfinite(x) for x in result.values()):
        raise ValueError(f"Invalid or non-finite result from {name}")
    return result


def report(name, inputs=None, check=False, *, discriminate=None, generalize=None):
    module = model(name)
    spec = deepcopy(module.SPEC)
    values = dict(spec["example"]) if inputs is None else inputs
    result = dict(id=name, version=1, **spec, prediction={"inputs": values, "outputs": predict(name, values)})
    if hasattr(module, "information"):
        result["information"] = module.information(values, result["prediction"]["outputs"])
    if check or discriminate is not None or generalize is not None:
        result["reference_checks"] = module.checks()
        if hasattr(module, "observations"):
            result["observations"] = module.observations()
    if discriminate is not None or generalize is not None:
        from .. import discovery

        if discriminate is not None:
            result["discrimination"] = discovery.discriminate(result.get("observations", {}), discriminate)
        if generalize is not None:
            result["generalization"] = discovery.generalize(result.get("observations", {}), generalize)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen phenomena", description=__doc__)
    parser.add_argument("name", nargs="?", choices=MODELS)
    parser.add_argument("--input", type=Path, help="Complete JSON object of model inputs in the listed units")
    parser.add_argument("--check", action="store_true", help="Replay fixed checks and available observations")
    parser.add_argument("--discriminate", type=float, metavar="SIGMA",
                        help="Rank paired growth or heat forecasts with assumed Gaussian measurement noise")
    parser.add_argument("--generalize", type=float, metavar="SIGMA",
                        help="Select by description length and score held-out growth or heat measurements")
    args = parser.parse_args(argv)
    if args.input and not args.name:
        parser.error("--input needs a phenomenon name")
    if args.discriminate is not None or args.generalize is not None:
        if not args.name or args.input:
            parser.error("Comparison needs one phenomenon and its packaged observations")
        args.check = True
    try:
        if not args.name and not args.check:
            data = {n: model(n).SPEC["title"] for n in MODELS}
        elif args.name:
            values = json.loads(args.input.read_text()) if args.input else None
            if args.input and not isinstance(values, dict):
                raise ValueError("Expected a JSON input object")
            data = report(args.name, values, args.check, discriminate=args.discriminate, generalize=args.generalize)
        else:
            data = [report(n, check=True) for n in MODELS]
        print(json.dumps(data, indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, ImportError) as error:
        parser.error(str(error))
    if args.check:
        for record in ([data] if args.name else data):
            if not all(c["passed"] for c in record["reference_checks"]):
                return 1
