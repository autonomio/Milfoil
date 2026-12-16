"""Small, straight-line binary64 kernels. Build once from trusted Python functions."""

import ctypes
from dataclasses import dataclass
from hashlib import sha256
from inspect import signature
import math
import operator
from pathlib import Path
import subprocess


# The only operations emitted into a native library. Operands are register numbers.
_OPS = {
    "add": (operator.add, "{} + {}"),
    "sub": (operator.sub, "{} - {}"),
    "mul": (operator.mul, "{} * {}"),
    "div": (operator.truediv, "{} / {}"),
    "pow": (math.pow, "{}.powf({})"),
    "neg": (operator.neg, "-{}"),
    "log1p": (math.log1p, "{}.ln_1p()"),
    "expm1": (math.expm1, "{}.exp_m1()"),
}


@dataclass(frozen=True)
class _Value:
    graph: object
    index: int

    def _emit(self, name, *others):
        if any(not isinstance(x, _Value) or x.graph is not self.graph for x in others):
            raise TypeError("All operands must belong to the same kernel")
        return self.graph(name, self.index, *(x.index for x in others))

    def __eq__(self, other):
        raise TypeError("Select the applicable kernel outside the graph")

    def __bool__(self):
        raise TypeError("Select the applicable kernel outside the graph")

    def __add__(self, other):
        return self._emit("add", other)

    def __sub__(self, other):
        return self._emit("sub", other)

    def __mul__(self, other):
        return self._emit("mul", other)

    def __truediv__(self, other):
        return self._emit("div", other)

    def __pow__(self, other):
        return self._emit("pow", other)

    def __neg__(self):
        return self._emit("neg")

    def log1p(self):
        return self._emit("log1p")

    def expm1(self):
        return self._emit("expm1")


@dataclass(frozen=True)
class Kernel:
    arity: int
    steps: tuple
    output: int

    def __call__(self, *values):
        """Portable evaluator for inputs in the caller's validated domain."""
        if len(values) != self.arity:
            raise TypeError(f"Expected {self.arity} operands")
        if any(isinstance(v, _Value) for v in values):
            # Compose traced functions directly. The enclosing graph shares their operands.
            registers = list(values)
            for name, args in self.steps:
                registers.append(registers[args[0]]._emit(name, *(registers[i] for i in args[1:])))
            return registers[self.output]
        registers = list(map(float, values))
        for name, args in self.steps:
            registers.append(_OPS[name][0](*(registers[i] for i in args)))
        return registers[self.output]

    @property
    def symbol(self):
        return "k" + sha256(self._body().encode()).hexdigest()

    def instructions(self):
        for i, (name, args) in enumerate(self.steps, self.arity):
            expression = _OPS[name][1].format(*(f"r{j}" for j in args))
            yield i, name, args, f"let r{i} = {expression};"

    def _body(self):
        params = ", ".join(f"r{i}: f64" for i in range(self.arity))
        lines = [f"({params}) -> f64 {{"]
        lines.extend("    " + statement for _, _, _, statement in self.instructions())
        return "\n".join([*lines, f"    r{self.output}", "}"])

    def bind(self, library):
        fn = getattr(library, self.symbol)
        fn.argtypes = [ctypes.c_double] * self.arity
        fn.restype = ctypes.c_double
        return fn


def kernel(function):
    """Trace scalar data dependencies and intern identical operations, preserving operand order."""
    arity = len(signature(function).parameters)
    steps = []
    indices = {}

    def emit(name, *args):
        if name == "neg" and args[0] >= arity:
            op, operands = steps[args[0] - arity]
            if op == "neg":
                return _Value(emit, operands[0])
        key = (name, args)
        if key not in indices:
            indices[key] = arity + len(steps)
            steps.append(key)
        return _Value(emit, indices[key])

    result = function(*(_Value(emit, i) for i in range(arity)))
    if not isinstance(result, _Value) or result.graph is not emit:
        raise TypeError("Expected a scalar output from this kernel")
    # Keep only dependencies of the requested output, including after a rewrite.
    live = {result.index}
    for i in reversed(range(len(steps))):
        if arity + i in live:
            live.update(steps[i][1])
    registers = {i: i for i in range(arity)}
    program = []
    for i, (name, args) in enumerate(steps, arity):
        if i in live:
            registers[i] = arity + len(program)
            program.append((name, tuple(registers[j] for j in args)))
    return Kernel(arity, tuple(program), registers[result.index])


def build(kernels, directory, output):
    """Ahead-of-time compilation only. Never accept source code or compiler flags from data."""
    from .packed import source as packed_source
    kernels = tuple(dict.fromkeys(kernels))
    source = Path(directory) / "kernels.rs"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("\n".join(
        f'#[no_mangle]\npub extern "C" fn {k.symbol}{k._body()}' for k in kernels
    ) + "\n" + packed_source(kernels))
    subprocess.run(["rustc", "--crate-type=cdylib", "-C", "opt-level=3",
                    "-C", "no-vectorize-loops", "-C", "no-vectorize-slp", "-o", output, source], check=True)
