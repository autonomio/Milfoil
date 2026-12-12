#!/usr/bin/env python3
"""Reproduce the equation catalog from the pinned SRSD-Feynman source."""

import argparse
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re


REVISION = "7d00b45d56250717ac08a256dc9f79b836d61027"
SOURCE = f"https://github.com/omron-sinicx/srsd-benchmark/blob/{REVISION}/datasets/feynman.py"
SOURCE_SHA256 = "fd8fee3280a2a53143d892fbcdd3044cf2b4a04485c82aa2e80f76f44fdd4378"
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}
FUNCTIONS = {"cos", "exp", "log", "sin", "sqrt", "tanh"}
SAMPLERS = {"DefaultSampling", "IntegerSampling", "SimpleSampling"}
DOCSTRING_CORRECTIONS = {
    "feynman-i.32.5": ({}, [], "The pinned equation uses two inputs and fixed, nonzero radiation constants."),
    "feynman-bonus.5": (
        {"1": "m1 (float, positive)", "2": "m2 (float, positive)"},
        ["x[0] > 0", "x[1] + x[2] > 0"],
        "The executable equation uses x[0] for distance and x[1] and x[2] for the two masses.",
    ),
}


def number(node, source):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return number(node.operand, source) * (-1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(ast.get_source_segment(source, node))
    raise ValueError(f"Expected a numeric literal on line {node.lineno}")


def expression(node, source, constants, columns):
    if isinstance(node, ast.Constant):
        return str(number(node, source))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ["-", "0", expression(node.operand, source, constants, columns)]
    if isinstance(node, ast.Name) and node.id in constants:
        return str(constants[node.id])
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "x"
            and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int):
        if not 0 <= node.slice.value < columns:
            raise ValueError(f"Variable index outside declaration on line {node.lineno}")
        return f"x{node.slice.value}"
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return [OPERATORS[type(node.op)], expression(node.left, source, constants, columns),
                expression(node.right, source, constants, columns)]
    if isinstance(node, ast.Attribute) and ast.unparse(node) in ("np.pi", "sympy.pi"):
        return ["constant", "pi"]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "sympy"
            and node.func.attr in FUNCTIONS and len(node.args) == 1 and not node.keywords):
        return [node.func.attr, expression(node.args[0], source, constants, columns)]
    raise ValueError(f"Unsupported source expression on line {node.lineno}")


def assigned(nodes, target):
    return next(node.value for node in nodes if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and ast.unparse(node.targets[0]) == target)


def sampling(call, source):
    kind = ast.unparse(call.func)
    if kind not in SAMPLERS:
        raise ValueError(f"Unknown sampler on line {call.lineno}")
    return {"type": kind, "arguments": [expression(arg, source, {}, 0) for arg in call.args],
            "options": {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}}


def extract(raw):
    source = raw.decode("utf-8")
    tree = ast.parse(source)
    constants = {node.targets[0].id: number(node.value, source)
                 for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)}
    for model in tree.body:
        if not isinstance(model, ast.ClassDef) or not any(
                ast.unparse(item) == "register_feynman_eq_class" for item in model.decorator_list):
            continue
        setup = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        samplers = assigned(ast.walk(setup), "sampling_objs").elts
        identifier = ast.literal_eval(assigned(model.body, "_eq_name"))
        doc = ast.get_docstring(model)
        variables = dict(re.findall(r"^\s*- x\[(\d+)\]: (.*)$", doc, re.M))
        conditions = re.findall(r"^\s*- (.+)$", doc.split("- Constraints:", 1)[1], re.M)
        location = {"symbol": model.name, "line": model.lineno}
        declared = {str(i) for i in range(len(samplers))}
        if identifier in DOCSTRING_CORRECTIONS:
            descriptions, corrected_conditions, reason = DOCSTRING_CORRECTIONS[identifier]
            location["errata"] = {"reason": reason, "original_conditions": conditions,
                                  "original_variable_descriptions": variables}
            variables = {name: desc for name, desc in (variables | descriptions).items() if name in declared}
            conditions = corrected_conditions
        references = set(re.findall(r"\bx\[(\d+)\]", "\n".join(conditions)))
        if variables.keys() != declared or not references <= declared:
            raise ValueError(f"Source docstring disagrees with the executable inputs in {identifier}")
        inputs = {}
        for i, sampler in enumerate(samplers):
            settings = sampling(sampler, source)
            inputs[f"x{i}"] = {"description": variables[str(i)], "sampling": settings}
            if settings["type"] == "IntegerSampling":
                inputs[f"x{i}"]["sort"] = "int"
        yield {
            "id": identifier,
            "expression": expression(assigned(ast.walk(setup), "self.sympy_eq"), source, constants, len(samplers)),
            "variables": inputs,
            "source": location,
            "conditions": conditions,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Source bytes differ from the pinned revision {REVISION}")
    records = list(extract(raw))
    if len(records) != 120 or len({record["id"] for record in records}) != len(records):
        raise ValueError("Expected 120 unique equation definitions in the pinned source")
    metadata = {"schema": 1, "id": "srsd-feynman",
                "source": {"url": SOURCE, "revision": REVISION, "sha256": SOURCE_SHA256,
                           "license": "MIT", "license_file": "SRSD-Feynman-MIT.txt"}}
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    header = json.dumps(metadata, indent=2, ensure_ascii=False)[:-2]
    args.output.write_text(header + ',\n  "equations": [\n    ' + ",\n    ".join(lines) + "\n  ]\n}\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
