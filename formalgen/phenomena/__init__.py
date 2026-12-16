"""Small executable models. Keep predictions, reference checks and observations distinct."""

import argparse
from copy import deepcopy
from functools import lru_cache, wraps
from importlib import import_module
from inspect import signature
import json
from math import inf, isclose, isfinite, prod
from pathlib import Path

from .catalog import DESCRIPTORS, FAMILIES
from .evidence import standing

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


@lru_cache(maxsize=len(MODELS))
def _defaults(resolved):
    return {key: p.default for key, p in signature(_module(resolved).predict).parameters.items() if p.default is not p.empty}


def neutral(name):
    """Inputs a model gained after its first version, each at the value that leaves the earlier equation unchanged."""
    return _defaults(_resolve(name)).copy()


def complete(name, inputs):
    """Spell out every input a prediction uses. Only neutral values may be left unstated."""
    spec = model(name).SPEC
    values = neutral(name) | inputs if isinstance(inputs, dict) else {}
    if values.keys() != spec["inputs"].keys():
        raise ValueError(f"Expected inputs {spec['inputs']}")
    return {key: values[key] for key in spec["inputs"]}


def predict(name, inputs):
    """Use only the named model and its declared inputs. No unit inference."""
    module = model(name)
    inputs = complete(name, inputs)
    try:
        if any(type(x) not in (int, float) or not isfinite(x) for x in inputs.values()):
            raise ValueError("Inputs must be finite JSON numbers in the listed units")
        result = module.predict(**inputs)
        if result.keys() != module.SPEC["outputs"].keys() or not all(isfinite(x) for x in result.values()):
            raise ValueError(f"Invalid or non-finite result from {name}")
    except ArithmeticError as error:
        raise ValueError(f"Inputs outside the numerical range of {name}") from error
    return result


def give_or_take(name, inputs, output, value):
    """The range around one forecast, or None if this output was never judged.

    On sources the lens had not seen, a range this wide held the measured value in nine of ten forecasts. It takes the
    inputs as exact. If an output was judged twice, the wider range counts.
    """
    found = []
    for known in standing(name)["ranges"]:
        if known["output"] != output:
            continue
        if any(k not in inputs or not isclose(inputs[k], v, rel_tol=1e-14) for k, v in known.get("when", {}).items()):
            continue
        if known["times"] is None:  # The miss is a share of the value found, so the far end reaches further.
            ends = [value / (1 + side * known["within"] / 100) for side in (1, -1)]
        else:
            reach = known["within"] * prod(inputs[k] if isinstance(k, str) else k for k in known["times"])
            # These outputs are amounts or shares. A share ends at 1.
            ends = [max(0, value - reach), min(1 if known["times"] == [.01] else inf, value + reach)]
        found.append(dict(low=min(ends), high=max(ends), on=known["on"]))
    return max(found, key=lambda span: span["high"] - span["low"], default=None)


def report(name, inputs=None, check=False, *, discriminate=None, generalize=None):
    name = _resolve(name)
    module = model(name)
    spec = deepcopy(module.SPEC)
    values = complete(name, spec["example"] if inputs is None else inputs)
    outputs = predict(name, values)
    ranges = {key: give_or_take(name, values, key, value) for key, value in outputs.items()}
    result = dict(id=name, version=1, **spec, neutral=neutral(name),
                  prediction=dict(inputs=values, outputs=outputs, give_or_take={k: v for k, v in ranges.items() if v}))
    if hasattr(module, "information"):
        result["information"] = module.information(values, outputs)
    if check or discriminate is not None or generalize is not None:
        result["reference_checks"] = module.checks()
        result["own_test"] = module.own_test()
        result["invariants"] = module.invariants()
        for key in ("observations", "evidence"):
            if hasattr(module, key):
                result[key] = getattr(module, key)()
    result["family"] = deepcopy(FAMILIES[name])
    result["standing"] = standing(name)
    if discriminate is not None or generalize is not None:
        from .. import discovery

        if discriminate is not None:
            result["discrimination"] = discovery.discriminate(result.get("observations", {}), discriminate)
        if generalize is not None:
            result["generalization"] = discovery.generalize(result.get("observations", {}), generalize)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="milfoil phenomena", description=__doc__)
    parser.add_argument("name", nargs="?", type=_resolve, help="Model name or family number (01–64)")
    parser.add_argument("--canon", action="store_true", help="List families, distinguishing tests and descriptors")
    parser.add_argument("--input", type=Path, help="Complete JSON object of model inputs in the listed units")
    parser.add_argument("--check", action="store_true",
                        help="Replay fixed checks, each lens's own test, its invariants and its evidence")
    parser.add_argument("--standing", action="store_true", help="List what each family has passed so far")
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
    if args.standing:
        for name in [args.name] if args.name else MODELS:
            print(FAMILIES[name]["number"], name, f"({standing(name)['grade']})", *standing(name)["lines"])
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
            if not all(c["passed"] for key in ("reference_checks", "own_test", "invariants") for c in record[key]):
                return 1
