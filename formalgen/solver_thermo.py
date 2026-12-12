"""Evaluate thermophysical properties at one state using CoolProp's HEOS models."""

import argparse
from collections.abc import Mapping
from importlib import import_module
import json
from math import isfinite

from .solver_evidence import Claim, Evidence


_LIMITATIONS = (
    "The calculation evaluates the selected equation of state at a single point.",
    "Agreement with a reference interval is numerical evidence. Empirical validation requires observations.",
)


def _finite(value):
    if type(value) not in (int, float):
        raise ValueError("Thermophysical inputs and target endpoints must be finite JSON numbers")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("Thermophysical input exceeds the floating-point range") from error
    if not isfinite(number):
        raise ValueError("Thermophysical inputs and target endpoints must be finite JSON numbers")
    return number


def _selection(parameters):
    if not isinstance(parameters, Mapping):
        raise ValueError("CoolProp parameters must be an object")
    fluid, output, state, target = (parameters.get(name) for name in ("fluid", "output", "state", "target"))
    if not all(isinstance(value, str) and value for value in (fluid, output)):
        raise ValueError("Supply the canonical fluid name and the output property code")
    if not isinstance(state, Mapping) or len(state) != 2 or not all(isinstance(key, str) for key in state):
        raise ValueError("Supply exactly two state properties in SI units")
    if not isinstance(target, (list, tuple)) or len(target) != 2:
        raise ValueError("Supply a closed target interval in the output property's SI units")
    lower, upper = map(_finite, target)
    if lower > upper:
        raise ValueError("Target lower endpoint exceeds its upper endpoint")
    values = {key: _finite(value) for key, value in state.items()}
    return fluid, output, values, (lower, upper)


def _fluids(backend):
    return sorted(backend.get_global_param_string("FluidsList").split(","))


def _source(backend):
    return {"backend": "HEOS", "version": backend.get_global_param_string("version"),
            "revision": backend.get_global_param_string("gitrevision"),
            "url": "https://coolprop.org/coolprop/HighLevelAPI.html"}


def coolprop(claim: Claim) -> Evidence:
    def evidence(status, **details):
        return Evidence("coolprop", claim.id, "simulation", status, details, _LIMITATIONS)

    try:
        fluid, output, state, target = _selection(claim.parameters)
        backend = import_module("CoolProp.CoolProp")
        if fluid not in _fluids(backend):
            raise ValueError("Unknown CoolProp fluid. Run 'solvergen fluids' for supported names.")
        state_keys = [backend.get_parameter_index(key) for key in state]
        if len(set(state_keys)) != 2:
            raise ValueError("The state properties must be distinct")
        output_key = backend.get_parameter_index(output)
        (first, x), (second, y) = state.items()
        value = _finite(backend.PropsSI(output, first, x, second, y, "HEOS::" + fluid))
        unit = backend.get_parameter_information(output_key, "units")
        source = _source(backend)
    except ImportError as error:
        return evidence("unavailable", reason=str(error))
    except (ValueError, RuntimeError) as error:
        return evidence("error", reason=str(error))

    within_target = target[0] <= value <= target[1]
    return evidence("supported" if within_target else "inconclusive", fluid=fluid, output=output, unit=unit,
                    state=state, target=list(target), value=value, within_target=within_target, source=source)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="solvergen fluids", description=__doc__)
    parser.parse_args(argv)
    try:
        backend = import_module("CoolProp.CoolProp")
    except ImportError:
        parser.exit(2, "solvergen fluids: install the SolverGen extra to use CoolProp\n")
    print(json.dumps({"source": _source(backend), "fluids": _fluids(backend)}, indent=2))
