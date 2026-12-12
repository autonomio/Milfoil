"""Look up QUDT dimensions and check catalog equation units."""

import argparse
import ast
from fractions import Fraction
from functools import cache
from importlib.resources import files
import json
import re

from .solver_bounds import _rational


_SYMBOLS = {"m": "M", "kg": "KiloGM", "s": "SEC", "mol": "MOL", "cd": "CD",
            "A": "A", "K": "K", "N": "N", "Pa": "PA", "J": "J", "W": "W",
            "F": "FARAD", "H": "H", "V": "V", "ohm": "OHM", "Hz": "HZ", "C": "C"}
_EXPONENT = re.compile(r"\b([A-Za-z]+)(-?\d+)\b")


@cache
def _index():
    return json.loads(files("formalgen").joinpath("data/units/qudt.json").read_text(encoding="utf-8"))


def _dimension(identifier):
    index = _index()
    try:
        vector = index["units"][identifier]
    except KeyError as error:
        raise ValueError(f"Unknown QUDT unit {identifier!r}") from error
    exponents = index["dimensions"][vector]
    if exponents is None:
        raise ValueError(f"QUDT unit {identifier!r} has no SI dimension vector")
    return tuple(Fraction(value) for value in exponents)


def _report(vector):
    return dict(zip(_index()["basis"], map(str, vector), strict=True))


def _zero():
    return _dimension("UNITLESS")


def _combine(lhs, rhs, sign):
    return tuple(a + sign * b for a, b in zip(lhs, rhs, strict=True))


def _unit(text):
    if text.startswith("qudt:"):
        return _dimension(text.removeprefix("qudt:"))

    def walk(node):
        if isinstance(node, ast.Name) and node.id in _SYMBOLS:
            return _dimension(_SYMBOLS[node.id])
        if isinstance(node, ast.Constant) and node.value == 1:
            return _zero()
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Mult, ast.Div)):
                return _combine(walk(node.left), walk(node.right), 1 if isinstance(node.op, ast.Mult) else -1)
            if isinstance(node.op, ast.Pow):
                exponent = ast.literal_eval(node.right)
                if type(exponent) is int:
                    return tuple(value * exponent for value in walk(node.left))
        raise ValueError(f"Unsupported unit expression {text!r}")

    syntax = _EXPONENT.sub(r"\1**\2", text.replace(".", "*").replace("^", "**"))
    try:
        return walk(ast.parse(syntax, mode="eval").body)
    except SyntaxError as error:
        raise ValueError(f"Invalid unit expression {text!r}") from error


def _expression(node, dimensions):
    if isinstance(node, str):
        if node in dimensions:
            return dimensions[node]
        _rational(node)
        return _zero()
    if node == ["constant", "pi"]:
        return _zero()
    if len(node) != 3:
        raise ValueError(f"Unsupported dimension operation {node[0]!r}")
    op, left, right = node
    lhs = _expression(left, dimensions)
    if op == "^":
        exponent = _rational(right)
        return tuple(value * exponent for value in lhs)
    rhs = _expression(right, dimensions)
    if op in {"*", "/"}:
        return _combine(lhs, rhs, 1 if op == "*" else -1)
    if op in {"+", "-"}:
        if lhs != rhs:
            raise ValueError(f"Operands of {op} have different dimensions")
        return lhs
    raise ValueError(f"Unsupported dimension operation {op!r}")


def check_dimensions(record):
    try:
        kinds = {name: _unit(info["unit"]) for name, info in record["variables"].items()}
        expected = _unit(record["output"]["unit"])
    except KeyError as error:
        raise ValueError("The equation must declare its input and output units") from error
    actual = _expression(record["expression"], kinds)
    return {"status": "supported" if actual == expected else "incompatible",
            "declared": _report(expected), "calculated": _report(actual), "source": _index()["source"]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen units", description=__doc__)
    parser.add_argument("unit", help="QUDT unit identifier, for example N or KiloGM")
    args = parser.parse_args(argv)
    identifier = args.unit.removeprefix("qudt:")
    try:
        dimension = _dimension(identifier)
    except ValueError as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps({"unit": "http://qudt.org/vocab/unit/" + identifier,
                      "dimension": _report(dimension), "source": _index()["source"]}, indent=2))
