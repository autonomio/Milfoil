"""Look up source equations and check their exact arithmetic bounds."""

import argparse
from fractions import Fraction
from importlib.resources import files
import json
from math import ceil, floor
from pathlib import Path

from .solver_bounds import _closed_interval, _rational
from .solver_evidence import Claim
from .solvergen import Stage, evaluate


class UnsupportedExpression(ValueError):
    """This backend cannot represent the expression on the supplied box."""


def _catalog_files():
    paths = files("formalgen").joinpath("data/equations").iterdir()
    return sorted((item for item in paths if item.name.endswith(".json")), key=lambda item: item.name)


def _load(path):
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["schema"] != 1:
        raise ValueError(f"Unknown catalog schema in {path.name}")
    return catalog


def lookup(reference):
    name, separator, identifier = reference.partition("/")
    if separator:
        for path in _catalog_files():
            if path.name == name + ".json":
                catalog = _load(path)
                for record in catalog["equations"]:
                    if record["id"] == identifier:
                        return record | {"catalog": name, "source": catalog["source"] | record["source"]}
    raise ValueError(f"Unknown catalog equation {reference!r}")


def _polynomial(node, box):
    """Translate a closed rational fragment into the existing interval grammar."""
    if isinstance(node, str):
        if node in box:
            low, high = box[node]
            return low if low == high else node
        return _rational(node)
    if len(node) != 3 or node[0] not in {"+", "-", "*", "/", "^"}:
        raise UnsupportedExpression(f"Unsupported exact operation {node[0]!r}")
    op, left, right = node
    lhs, rhs = _polynomial(left, box), _polynomial(right, box)
    if op == "/":
        if not isinstance(rhs, Fraction) or not rhs:
            raise UnsupportedExpression("Division requires a nonzero constant on this box")
        op, rhs = "*", 1 / rhs
    if op == "^":
        if not isinstance(rhs, Fraction) or rhs.denominator != 1 or not 0 <= rhs <= 8:
            raise UnsupportedExpression("Power requires a constant integer exponent from 0 to 8")
        if isinstance(lhs, Fraction):
            return lhs ** int(rhs)
        result = Fraction(1)
        for _ in range(int(rhs)):
            result = ["*", result, lhs]
        return result
    if isinstance(lhs, Fraction) and isinstance(rhs, Fraction):
        return lhs + rhs if op == "+" else lhs - rhs if op == "-" else lhs * rhs
    return [op, lhs, rhs]


def _interval_tree(tree):
    remaining = iter(range(63))

    def translate(node):
        if next(remaining, None) is None:
            raise UnsupportedExpression("Expanded expression exceeds the interval solver's 63-node limit")
        if isinstance(node, list):
            op, lhs, rhs = node
            return [op, translate(lhs), translate(rhs)]
        return str(node)

    return translate(tree)


def _affine(node):
    if isinstance(node, Fraction):
        return node, {}
    if isinstance(node, str):
        return Fraction(0), {node: Fraction(1)}
    op, left, right = node
    a, lhs = _affine(left)
    b, rhs = _affine(right)
    if op == "*":
        if lhs and rhs:
            raise UnsupportedExpression("Z3 range checks require an affine expression on this box")
        return a * b, {name: value * (b if lhs else a) for name, value in (lhs or rhs).items()}
    sign = 1 if op == "+" else -1
    coefficients = {name: lhs.get(name, 0) + sign * rhs.get(name, 0) for name in lhs.keys() | rhs.keys()}
    return a + sign * b, {name: value for name, value in sorted(coefficients.items()) if value}


def check_equation(record, bounds, target):
    if not isinstance(bounds, dict) or bounds.keys() != record["variables"].keys():
        raise ValueError("Provide a closed interval for each declared variable")
    box = {name: _closed_interval(value) for name, value in bounds.items()}
    variables = {name: info.get("sort", "real") for name, info in record["variables"].items()}
    integers = [name for name, sort in variables.items() if sort == "int"]
    effective_bounds = dict(bounds)
    for name in integers:
        left, right = box[name]
        first, last = ceil(left), floor(right)
        if first > last:
            raise ValueError(f"The box for {name} contains no integer")
        box[name] = Fraction(first), Fraction(last)
        effective_bounds[name] = [first, last]
    low, high = _closed_interval(target)
    result = {"equation": record, "box": bounds, "target": [str(low), str(high)], "checks": []}
    if integers:
        result["effective_box"] = effective_bounds
    checks = result["checks"]

    def run(solver, binding, label):
        claim = Claim(record["id"] + "/" + label, f"Range check for source equation {record['id']}",
                      domain=effective_bounds, parameters={solver: binding})
        profile = evaluate(claim, (Stage((solver,)),))
        checks.append(profile["evidence"][0] | {"check": label})

    try:
        polynomial = _polynomial(record["expression"], box)
    except UnsupportedExpression as error:
        for solver in ("interval", "z3"):
            checks.append({"solver": solver, "status": "skipped", "details": {"reason": str(error)}})
        return result

    try:
        interval_expression = _interval_tree(polynomial)
    except UnsupportedExpression as error:
        checks.append({"solver": "interval", "status": "skipped", "details": {"reason": str(error)}})
    else:
        binding = {"box": effective_bounds, "expression": interval_expression, "target": result["target"]}
        if integers:
            binding["integer_variables"] = integers
        run("interval", binding, "range")
    try:
        constant, coefficients = _affine(polynomial)
    except UnsupportedExpression as error:
        checks.append({"solver": "z3", "status": "skipped", "details": {"reason": str(error)}})
        return result

    assumptions = [{"coefficients": {name: 1}, "op": op, "rhs": str(endpoint)}
                   for name, endpoints in box.items() for op, endpoint in zip((">=", "<="), endpoints)]
    terms = {name: str(coefficient) for name, coefficient in coefficients.items()}
    for label, op, endpoint in (("lower", ">=", low), ("upper", "<=", high)):
        run("z3", {"variables": variables, "assumptions": assumptions,
                   "target": {"coefficients": terms, "op": op, "rhs": str(endpoint - constant)}}, label)
    return result


def catalogs():
    """List packaged sources and their equation IDs."""
    return [{"id": catalog["id"], "source": catalog["source"],
             "equations": [record["id"] for record in catalog["equations"]]}
            for catalog in map(_load, _catalog_files())]


def equation(reference, *, check=None, example=False, dimensions=False):
    """Load one record, optionally evaluating it with the same inputs as the CLI."""
    if check is not None and (example or not isinstance(check, dict)):
        raise ValueError("Supply a check object or select the built-in example")
    record = lookup(reference)
    if record["catalog"] != "information":
        if example:
            raise ValueError("--example requires an information record")
        result = check_equation(record, **check) if check is not None else record
        if dimensions:
            from .unit_catalog import check_dimensions

            result = result | {"dimensions": check_dimensions(record)}
        return result
    if dimensions:
        raise ValueError("Information records specify the log base and units directly.")
    if check is None and not example:
        return record
    if "inputs" in record:
        from .information import calculate

        inputs = record["example"] if example else check
        return {"equation": record, "inputs": inputs, "calculation": calculate(record, inputs)}
    if example and "binding" in record:
        claim = Claim("information/" + record["id"], record["formula"],
                      parameters={"information": record["binding"]})
        return {"equation": record, "checks": evaluate(claim, (Stage(("information",)),))["evidence"]}
    raise ValueError("Select an executable example or a measure with numerical inputs.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen equations", description=__doc__)
    parser.add_argument("equation", nargs="?", help="Catalog and equation ID, separated by /")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path, help="JSON file containing bounds and target or information inputs")
    mode.add_argument("--example", action="store_true", help="Run a built-in information calculation or deduction")
    parser.add_argument("--dimensions", action="store_true", help="Check the declared units against QUDT")
    args = parser.parse_args(argv)
    try:
        if args.equation:
            check = None
            if args.check is not None:
                check = json.loads(args.check.read_text(encoding="utf-8"))
                if check is None:
                    raise ValueError("Supply a check object")
            result = equation(args.equation, check=check, example=args.example, dimensions=args.dimensions)
        elif args.check or args.dimensions or args.example:
            raise ValueError("Select an equation to run a check")
        else:
            result = catalogs()
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
