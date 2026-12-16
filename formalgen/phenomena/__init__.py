"""Small executable models. Keep predictions, reference checks and observations distinct."""

import argparse
from copy import deepcopy
from functools import lru_cache, wraps
from importlib import import_module
from inspect import signature
import json
from math import isclose, isfinite
from pathlib import Path

from .catalog import DESCRIPTORS, FAMILIES

MODELS = tuple(FAMILIES)
_NUMBERS = {int(family["number"]): name for name, family in FAMILIES.items()}


def _resolve(name):
    if type(name) is int:
        name = str(name)
    if not isinstance(name, str):
        raise ValueError("Expected a model name or number")
    if name.isascii() and name.isdecimal() and len(name) <= 2:
        name = _NUMBERS.get(int(name), name)
    if name not in FAMILIES:
        raise ValueError(f"Unknown phenomenon {name!r}")
    return name


def compare(name, actual, expected, *, method, atol=1e-9):
    """Report one scalar reference check using absolute tolerance in the stated units."""
    return dict(name=name, actual=actual, expected=expected, method=method, atol=atol,
                passed=isclose(actual, expected, rel_tol=0, abs_tol=atol))


def finite_inputs(spec):
    """Check direct calls before comparisons or integer conversions can mask bad values."""
    def decorate(function):
        bind = signature(function).bind

        @wraps(function)
        def checked(*args, **kwargs):
            # Python already binds arguments when invoking the function. Only
            # reconstruct the signature on failure to preserve malformed-call errors.
            try:
                finite = all(map(isfinite, args)) and all(map(isfinite, kwargs.values()))
            except (TypeError, OverflowError) as error:
                bind(*args, **kwargs)
                raise ValueError(spec["domain"]) from error
            if not finite:
                bind(*args, **kwargs)
                raise ValueError(spec["domain"])
            return function(*args, **kwargs)
        return checked
    return decorate


@lru_cache(maxsize=len(MODELS))
def _module(resolved):
    return import_module(f".{resolved}", __name__)


def model(name):
    return _module(_resolve(name))


def predict(name, inputs):
    """Use only the named model and its declared inputs. No implicit defaults or unit inference."""
    module = model(name)
    if not isinstance(inputs, dict) or inputs.keys() != module.SPEC["inputs"].keys():
        raise ValueError(f"Expected inputs {module.SPEC['inputs']}")
    try:
        if any(type(x) not in (int, float) or not isfinite(x) for x in inputs.values()):
            raise ValueError("Inputs must be finite JSON numbers in the listed units")
        result = module.predict(**inputs)
        if result.keys() != module.SPEC["outputs"].keys() or not all(isfinite(x) for x in result.values()):
            raise ValueError(f"Invalid or non-finite result from {name}")
    except ArithmeticError as error:
        raise ValueError(f"Inputs outside the numerical range of {name}") from error
    return result


def report(name, inputs=None, check=False, *, discriminate=None, generalize=None):
    name = _resolve(name)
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
    result["family"] = deepcopy(FAMILIES[name])
    if discriminate is not None or generalize is not None:
        from .. import discovery

        if discriminate is not None:
            result["discrimination"] = discovery.discriminate(result.get("observations", {}), discriminate)
        if generalize is not None:
            result["generalization"] = discovery.generalize(result.get("observations", {}), generalize)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil phenomena", description=__doc__)
    parser.add_argument("name", nargs="?", type=_resolve, help="Model name or family number (01–57)")
    parser.add_argument("--canon", action="store_true", help="List families, distinguishing tests and descriptors")
    parser.add_argument("--input", type=Path, help="Complete JSON object of model inputs in the listed units")
    parser.add_argument("--check", action="store_true", help="Replay fixed checks and available observations")
    parser.add_argument("--discriminate", type=float, metavar="SIGMA",
                        help="Rank paired growth or heat forecasts with assumed Gaussian measurement noise")
    parser.add_argument("--generalize", type=float, metavar="SIGMA",
                        help="Select by description length and score held-out growth or heat measurements")
    args = parser.parse_args(argv)
    if args.canon:
        if args.name or args.input or args.check or args.discriminate is not None or args.generalize is not None:
            parser.error("--canon lists the entire catalog and takes no other options")
        print(json.dumps(dict(families=FAMILIES, descriptors=DESCRIPTORS), indent=2, ensure_ascii=False))
        return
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
