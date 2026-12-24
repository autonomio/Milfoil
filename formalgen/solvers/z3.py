"""Z3 looks for the nearest case where the answer fails, or proves that there is none in the ranges."""

from fractions import Fraction
from functools import reduce
import math
import operator

import numpy as np

from ..small_model import COMPARE, evaluate, label, size
from ..solver_bounds import z3 as _binding
from ..solver_minimums import _Unreadable, _box, _places, _solver, _start
from . import Card


def _exact(engine, m):
    """Ask Z3 for a failing case, or None when it cannot read the formula exactly."""
    context, sides, gaps = engine.Context(), [], []

    def number(value):
        return engine.RealVal(str(Fraction(repr(value))), context)

    def root(x):
        # Record the gap before the definition, which has no solution inside it.
        gaps.append((x < 0, len(sides)))
        y = engine.FreshReal("root", context)
        sides.append(engine.And(y >= 0, y * y == x))
        return y

    def over(a, b):
        gaps.append((b == 0, len(sides)))
        return a / b

    def power(base, _, exponent):
        if exponent[0] != "num" or type(exponent[1]) is not int or abs(exponent[1]) > 12:
            raise _Unreadable
        result = number(1)
        for _ in range(abs(exponent[1])):
            result = result * base
        return result if exponent[1] >= 0 else over(number(1), result)

    def no(*_):
        raise _Unreadable

    ops = dict.fromkeys(("pi", "exp", "log", "sin", "cos"), no) | {
        "num": number, "+": operator.add, "-": operator.sub, "*": operator.mul, "/": over, "**": power, "sqrt": root,
        "neg": operator.neg, "abs": lambda a: engine.If(a >= 0, a, -a), "floor": lambda a: engine.ToReal(engine.ToInt(a)),
        "min": lambda a, b: engine.If(a <= b, a, b), "max": lambda a, b: engine.If(a >= b, a, b),
    }
    values = {name: engine.Real(name, context) if name in m.free else number(row["low"]) for name, row in m.quantities.items()}
    try:
        inside = [COMPARE[op](evaluate(left, values, ops), evaluate(right, values, ops)) for left, op, right in m.conditions]
        inside += [engine.Not(gap) for gap, _ in gaps]
        before = len(gaps)
        result = evaluate(m.formula, values, ops)
    except _Unreadable:
        return None

    def ask(share, *goal):
        solver = engine.Solver(ctx=context)
        solver.set("rlimit", 100_000)
        solver.set("timeout", 30_000)
        for name, (low, high) in _box(m, share).items():
            solver.add(values[name] >= number(low), values[name] <= number(high))
        solver.add(*inside, *goal)
        answer = solver.check()
        if answer != engine.sat:
            return ("none" if answer == engine.unsat else "open"), None
        found, point = solver.model(), {}
        for name in m.free:
            value = found.eval(values[name], model_completion=True)
            value = value.approx(20) if engine.is_algebraic_value(value) else value
            point[name] = float(value.as_fraction())
        return "case", point

    defined = [engine.Not(gap) for gap, _ in gaps[before:]]

    def search(share):
        return ask(share, *sides, *defined, engine.Not(COMPARE[m.op](result, number(m.limit))))

    def undefined():
        """A place inside the ranges where the formula has no value."""
        if not defined:
            return "none", None
        cases = [engine.And(gap, *sides[:count], *defined[:i], engine.BoolVal(True, context))
                 for i, (gap, count) in enumerate(gaps[before:])]
        return ask(1.0, engine.Or(*cases, engine.BoolVal(False, context)))

    return search, undefined


def _enclosure(gaps):
    """Arithmetic on whole boxes at once, rounded outward. Marks the boxes where a part may have no value."""
    inf = np.inf

    def out(low, high):
        return np.nextafter(low, -inf), np.nextafter(high, inf)

    def wide(low, high):
        # Library functions can miss the last digits.
        return low - 1e-14 * abs(low) - 1e-300, high + 1e-14 * abs(high) + 1e-300

    def times(a, b):
        ends = [np.where((x == 0) | (y == 0), 0.0, x * y) for x in a for y in b]
        return out(reduce(np.minimum, ends), reduce(np.maximum, ends))

    def over(a, b):
        gap = (b[0] <= 0) & (b[1] >= 0)
        gaps.append(gap)
        low, high = out(1 / b[1], 1 / b[0])
        return times(a, (np.where(gap, -inf, low), np.where(gap, inf, high)))

    def absolute(a):
        ends = abs(a[0]), abs(a[1])
        return np.where((a[0] <= 0) & (a[1] >= 0), 0.0, np.minimum(*ends)), np.maximum(*ends)

    def exponential(a):
        low, high = wide(np.exp(a[0]), np.exp(a[1]))
        return np.maximum(low, 0.0), high

    def logarithm(a):
        gaps.append(a[0] <= 0)
        low, high = wide(np.log(np.maximum(a[0], 0)), np.log(np.maximum(a[1], 0)))
        return low, high

    def root(a):
        gaps.append(a[0] < 0)
        return out(np.sqrt(np.maximum(a[0], 0)), np.sqrt(np.maximum(a[1], 0)))

    def power(base, exponent, node):
        if node[0] == "num" and type(node[1]) is int:
            count = abs(node[1])
            low, high = absolute(base) if count % 2 == 0 else base
            result = wide(np.power(low, count), np.power(high, count))
            result = (np.maximum(result[0], 0.0), result[1]) if count % 2 == 0 else result
            return result if node[1] >= 0 else over((1.0, 1.0), result)
        gaps.append((base[0] < 0) | (base[0] == 0) & (exponent[0] <= 0))
        low, high = wide(np.log(np.maximum(base[0], 0)), np.log(np.maximum(base[1], 0)))
        return exponential(times(exponent, (low, high)))

    def sine(a, shift=0.0):
        def meets(phase):
            return np.ceil((a[0] + shift - phase) / (2 * math.pi) - 1e-9) <= np.floor((a[1] + shift - phase) / (2 * math.pi) + 1e-9)

        ends = np.sin(a[0] + shift), np.sin(a[1] + shift)
        far = np.maximum(abs(a[0]), abs(a[1])) > 1e4
        low = np.where(far | meets(-math.pi / 2), -1.0, np.minimum(*ends) - 1e-11)
        return np.maximum(low, -1.0), np.minimum(np.where(far | meets(math.pi / 2), 1.0, np.maximum(*ends) + 1e-11), 1.0)

    def exact(value):
        return (float(value),) * 2 if float(value).is_integer() else out(float(value), float(value))

    return {
        "num": exact, "pi": lambda: out(math.pi, math.pi), "neg": lambda a: (-a[1], -a[0]),
        "+": lambda a, b: out(a[0] + b[0], a[1] + b[1]), "-": lambda a, b: out(a[0] - b[1], a[1] - b[0]),
        "*": times, "/": over, "**": power, "exp": exponential, "log": logarithm, "sqrt": root, "abs": absolute,
        "sin": sine, "cos": lambda a: sine(a, math.pi / 2), "floor": lambda a: (np.floor(a[0]), np.floor(a[1])),
        "min": lambda a, b: (np.minimum(a[0], b[0]), np.minimum(a[1], b[1])),
        "max": lambda a, b: (np.maximum(a[0], b[0]), np.maximum(a[1], b[1])),
    }


def _enclosed(m, share, work=20_000_000):
    """Cut the ranges into boxes until each one holds the claim, or a failing case turns up."""
    box, best = _box(m, share), m.best()
    low, high = (np.array([[ends[side] for ends in box.values()]]) for side in (0, 1))
    middle = _places(m, share)

    def failing(points):
        result = np.broadcast_to(m.at({**best, **dict(zip(m.free, points.T))}), len(points))
        found = np.flatnonzero(np.isfinite(result) & ~m.holds(result))
        return ("case", dict(zip(m.free, map(float, points[found[0]])))) if len(found) else None

    def certain(count, gaps):
        return ~reduce(np.logical_or, gaps, np.zeros(count, bool))

    if case := failing(middle):
        return case
    swings = np.array([m.swing(name) for name in m.free])
    weight = (swings / (swings.max() or 1) + 0.05) / np.array([row["high"] - row["low"] for name, row in m.quantities.items() if name in m.free])
    parts = size(m.formula) + sum(size(left) + size(right) for left, _, right in m.conditions)
    while len(low):
        work -= parts * max(len(low), 200)  # A small batch takes about as long as one of 200.
        if work < 0:
            return "open", None
        middle, gaps = (low + high) / 2, []
        if case := failing(middle):
            return case
        with np.errstate(all="ignore"):
            values = {name: (best[name],) * 2 for name in best} | {name: (low[:, i], high[:, i]) for i, name in enumerate(m.free)}
            ends = evaluate(m.formula, values, _enclosure(gaps))
            done = m.holds(ends[0]) & m.holds(ends[1]) & certain(len(low), gaps)
            for left, op, right in m.conditions:
                gaps = []
                a, b = (evaluate(side, values, _enclosure(gaps)) for side in (left, right))
                possible = COMPARE[op](a[0], b[1]) if op in ("<", "<=") else COMPARE[op](a[1], b[0])
                done = done | ~possible & certain(len(low), gaps)
        low, high, middle = low[~done], high[~done], middle[~done]
        rows, widest = np.arange(len(low)), np.argmax((high - low) * weight, axis=1)
        left, right = high.copy(), low.copy()
        left[rows, widest] = right[rows, widest] = middle[rows, widest]
        low, high = np.concatenate([low, right]), np.concatenate([left, high])
    return "none", None


def _readable(m, point):
    """Round a failing case as far as it still fails."""
    for extra in range(12):
        rounded = {name: min(max(m.snap(name, value, extra), m.quantities[name]["low"]), m.quantities[name]["high"])
                   for name, value in point.items()}
        result = float(m.at({**m.best(), **rounded}))
        if math.isfinite(result) and not m.holds(result):
            return rounded, extra
    return point, extra


def _reach(m, point):
    """How far a point lies from the best values, as a share of the way to the limits."""
    far = 0.0
    for name, value in point.items():
        row = m.quantities[name]
        if value != row["best"]:
            far = max(far, (value - row["best"]) / ((row["high"] if value > row["best"] else row["low"]) - row["best"]))
    return far


@_solver("constraint")
def z3(engine, model):
    """Find the nearest case where the answer fails, or prove that there is none in the ranges."""
    m = model.narrowed()
    best, exact, used = m.best(), _exact(engine, m), set()

    def search(share, work):
        if exact:
            answer = exact[0](share)
            if answer[0] == "none" and share == 1:
                gap = exact[1]()
                answer = ("gap", gap[1]) if gap[0] == "case" else gap
            if answer[0] != "open":
                used.add("exact")
                return answer
        used.add("enclosure")
        return _enclosed(m, share, work)

    where = " inside what your results leave" if m.data else " inside your ranges"
    limits = ["Covers every value inside the stated ranges and conditions, and none outside them."]
    result, case = float(m.at(best)), None
    if m.holds(result):
        found, point = search(1.0, 20_000_000)
    else:
        used.add("exact")
        found, point, safe = "case", {name: best[name] for name in m.free}, 0.0
        says = f"It already fails at {_start(m)}, where {label(m.result)} is {m.reading(result)}."
    if found == "case" and m.holds(result):
        safe, high = 0.0, _reach(m, point)
        for _ in range(8):
            middle = (safe + high) / 2
            answer, nearer = search(middle, 2_000_000)
            if answer == "open":
                break
            safe, high, point = (safe, min(middle, _reach(m, nearer)), nearer) if answer == "case" else (middle, high, point)
        point, extra = _readable(m, point)
        result = float(m.at({**best, **point}))
        says = f"The nearest case where it fails is {m.say(point, extra)}, where {label(m.result)} is {m.reading(result)}."
        if len(m.free) > 1 and safe > 0.005:
            says += f" It is safe while each quantity moves less than {math.floor(safe * 100)}% of the way to its limits."
    if "enclosure" in used:
        limits.append("Z3 cannot settle this formula, so intervals rounded outward covered the ranges. Gaps below a billionth of a typical result do not count.")
    details = dict(method=" and ".join(sorted(used)))
    if found == "case":
        return "counterexample", says, limits, dict(details, safe_share=safe), dict(assignments=point, value=result)
    if found == "none":
        return "supported", f"No exception exists{where}.", limits, details
    if found == "gap":
        says = f"No case fails{where}, but the formula has no value at {m.say(point)}. Say when it applies in while."
        return "inconclusive", says, limits, details
    return "inconclusive", f"No failing case turned up{where}, but one cannot be ruled out.", limits, details


CARD = Card(
    name="z3", kind="constraint", order=2, library="Z3", asks="Can all of this be true at once?",
    always="Always looks for the nearest case where the answer fails, or proves there is none in your ranges.",
    cannot="Can't say how likely a failure is.", model=z3, run=_binding,
    binding='Besides the model, for rules over whole numbers. variables maps names to "real" or "int". assumptions is an array of comparisons. '
            'target is a comparison. Each comparison has coefficients (variable to integer or rational string), op (<, <=, ==, !=, >=, >) and rhs.',
    packages=("z3-solver",))
