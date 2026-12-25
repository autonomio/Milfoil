"""Z3 asks whether everything said can be true at once.

On the shared small model it looks for the nearest case where the answer fails, or proves that there is none in the
ranges. It then works out how far a proof reaches from other starting points, with a failing case a person could write
down just outside each, and says what a proof rests on. Code beside the model states the rules really in force. Z3 then
brings back one actual case to look at, or the shortest list it finds of statements that cannot all stand and the
smallest change that frees it.

Limits count Z3's own resource units, never seconds, so a busy computer gives the same answer, and a repeat the same
evidence. The arithmetic beside Z3 is made of + - * / and square roots alone, so every computer computes the same points.
Another build of Z3 may count differently: one question was seen to take ten times the units in one context that it
takes in a fresh one. Where a question runs into its limit, a detail of the page can then differ between builds.
"""

import ast
from copy import copy
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache, reduce
import math
import operator

import numpy as np

from ..fuller_run import _LISTS, _MATHS, _PYTHON
from ..small_model import COMPARE, DRAWS, SEED, Model, _after, evaluate, label, show, size, tidy
from ..solver_bounds import z3 as _binding
from ..solver_minimums import _Unreadable, _solver, _start
from . import Card, Code


LIMIT = 100_000  # Z3's own resource units for one question.
LEAST = 10_000  # The same for one question past a proof, at least: each may spend what the proof took, up to LIMIT.
BUDGET = 500_000  # The same for every question about the other starting points together. An answer that itself took
# as much leaves them out.
WORK = 20_000_000  # Intervals: parts of the formula times boxes, for the whole ranges.
STEP = 2_000_000  # Intervals: the same for one smaller box.
SPREAD = 40_000_000  # Intervals: the same for the other starting points together.
PAST = 1_000_000  # Intervals: the same for every question past a proof together.
FAR_PART = 10  # Intervals: what a sine or cosine past _FAR costs, in parts. Measured at 8 in boxes and 12 at points.
FAR = 2.0  # A proof over the whole ranges looks for its first exception up to twice as far out.


def _around(m, center, share):
    """The ranges shrunk towards a starting point, or stretched past their ends. A range above zero stays above zero."""
    box = {}
    for name, row in m.quantities.items():
        if name in m.free:
            c = center[name]
            low, high = c - share * (c - row["low"]), c + share * (row["high"] - c)
            box[name] = (max(low, 0.0) if row["low"] >= 0 else low, high)
    return box


def _counted(solver):
    """Z3's resource units spent in this context so far."""
    stats = solver.statistics()
    return int(stats.get_key_value("rlimit count")) if "rlimit count" in stats.keys() else 0


class _Exact:
    """Z3's exact reading of the formula. Each question may spend limit of Z3's own units, LIMIT unless set. unsettled
    counts the questions it could not settle."""

    def __init__(self, engine, m, context=None, known=None):
        """known: unknowns already made in the same context, by name, which the formula then shares."""
        self.engine, self.m, self.spent, self.limit, self.unsettled = engine, m, 0, LIMIT, 0
        context, sides, gaps = context or engine.Context(), [], []
        self.context, self.sides = context, sides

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
        self.number = number
        known = known or {}
        self.values = {name: known.get(name) or engine.Real(name, context) if name in m.free else number(row["low"])
                       for name, row in m.quantities.items()}
        self.inside = [COMPARE[op](evaluate(left, self.values, ops), evaluate(right, self.values, ops)) for left, op, right in m.conditions]
        self.inside += [engine.Not(gap) for gap, _ in gaps]
        before = len(gaps)
        self.result = evaluate(m.formula, self.values, ops)
        self.gaps = gaps[before:]
        self.defined = [engine.Not(gap) for gap, _ in self.gaps]

    def _check(self, solver, *assumptions):
        solver.set("rlimit", self.limit)
        answer = solver.check(*assumptions)
        self.spent = max(self.spent, _counted(solver))
        self.unsettled += answer == self.engine.unknown
        return answer

    def ask(self, box, *goal):
        engine, values = self.engine, self.values
        solver = engine.Solver(ctx=self.context)
        for name, (low, high) in box.items():
            solver.add(values[name] >= self.number(low), values[name] <= self.number(high))
        solver.add(*self.inside, *goal)
        answer = self._check(solver)
        if answer != engine.sat:
            return ("none" if answer == engine.unsat else "open"), None
        found, point = solver.model(), {}
        for name in self.m.free:
            value = found.eval(values[name], model_completion=True)
            value = value.approx(20) if engine.is_algebraic_value(value) else value
            point[name] = float(value.as_fraction())
        return "case", point

    def failing(self, op=None, limit=None):
        """Where the claim fails, or where a result reaches past another limit."""
        m = self.m
        return self.engine.Not(COMPARE[op or m.op](self.result, self.number(m.limit if limit is None else limit)))

    def fails_at(self, point):
        """Whether the claim fails at this point, exactly: True, False, or None where Z3 cannot tell."""
        engine = self.engine
        solver = engine.Solver(ctx=self.context)
        solver.add(*(self.values[name] == self.number(value) for name, value in point.items() if name in self.m.free))
        solver.add(*self.inside, *self.sides, *self.defined, self.failing())
        answer = self._check(solver)
        return True if answer == engine.sat else False if answer == engine.unsat else None

    def search(self, share, center=None, op=None, limit=None):
        return self.ask(_around(self.m, center or self.m.best(), share), *self.sides, *self.defined, self.failing(op, limit))

    def undefined(self, share=1.0):
        """A place inside the ranges, or as far out as share, where the formula has no value."""
        engine = self.engine
        if not self.defined:
            return "none", None
        cases = [engine.And(gap, *self.sides[:count], *self.defined[:i], engine.BoolVal(True, self.context))
                 for i, (gap, count) in enumerate(self.gaps)]
        return self.ask(_around(self.m, self.m.best(), share), engine.Or(*cases, engine.BoolVal(False, self.context)))

    def walls(self, budget=None):
        """The ends of the ranges a proof needs, with none to spare. None where Z3 cannot say. budget() says what is left
        of the units for it: once they are gone, or once Z3 cannot say whether one end can go, the ends found so far
        stand, though one of them may be spare."""
        engine, m, values = self.engine, self.m, self.values
        marks = {}
        for name in m.free:
            row = m.quantities[name]
            for side, edge in (("low", values[name] >= self.number(row["low"])), ("high", values[name] <= self.number(row["high"]))):
                marks[(name, side)] = engine.Bool(f"wall {name} {side}", self.context), edge

        def proved(kept):
            solver = engine.Solver(ctx=self.context)
            for key in kept:
                mark, edge = marks[key]
                solver.add(engine.Implies(mark, edge))
            solver.add(*self.inside, *self.sides, *self.defined, self.failing())
            answer = self._check(solver, *(marks[key][0] for key in kept))
            if answer != engine.unsat:
                return None
            core = {str(mark) for mark in solver.unsat_core()}
            return [key for key in kept if str(marks[key][0]) in core]

        core = proved(list(marks))
        if core is None:
            return None
        unsettled = self.unsettled
        for key in list(core):  # Drop each end the proof can do without.
            if budget is not None and budget() <= 0 or self.unsettled > unsettled:
                break
            if len(core) > 1 and proved([other for other in core if other != key]) is not None:
                core = [other for other in core if other != key]
        return core


def _exact(engine, m, context=None, known=None):
    """Z3's reading of the formula, or None when it cannot read it exactly."""
    try:
        return _Exact(engine, m, context, known)
    except _Unreadable:
        return None


# Floating point that gives the same digits on every computer. IEEE 754 rounds + - * / and sqrt exactly, but leaves
# exp, log, sin, cos and pow to each library, which may differ in the last digit. These are made of the five alone:
# the range cut down exactly, then a fixed series. Whole powers multiply by repeated squaring.
_LN2_HI, _LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10  # log 2 in two parts, the first exact times any whole exponent
_PIO2 = (1.57079632673412561417e+00, 6.07710050630396597660e-11, 2.02226624871116645580e-21, 8.47842766036889956997e-32)  # pi/2 in parts
_EXP = [1 / math.factorial(n) for n in range(14)]
_SIN = [(-1) ** n / math.factorial(2 * n + 1) for n in range(9)]
_COS = [(-1) ** n / math.factorial(2 * n) for n in range(10)]
_FAR = 823_549.0  # Past about 2**19 quarter turns, the parts of pi/2 above no longer cut the range down exactly.


def _series(coefficients, x):
    total = np.full_like(x, coefficients[-1])
    for coefficient in coefficients[-2::-1]:
        total = total * x + coefficient
    return total


def _exp(x):
    """e to the x, within two units in the last place: 0.94 at worst, measured against 200-bit arithmetic."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        kept = np.where(np.isnan(x), 0.0, np.clip(x, -746.0, 710.0))
        k = np.rint(kept * 1.4426950408889634)
        r = (kept - k * _LN2_HI) - k * _LN2_LO
        result = np.ldexp(_series(_EXP, r), k.astype(np.int64))
    return np.where(np.isnan(x), np.nan, result)


def _log(x):
    """The natural logarithm, within three units in the last place: 2.4 at worst, near 1, measured against 200-bit
    arithmetic. -inf at 0 and nan below it."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        good = np.isfinite(x) & (x > 0)
        fraction, exponent = np.frexp(np.where(good, x, 1.0))
        low = fraction < 0.7071067811865476
        fraction, exponent = np.where(low, fraction * 2, fraction), np.where(low, exponent - 1, exponent).astype(float)
        s = (fraction - 1) / (fraction + 1)
        result = exponent * _LN2_HI + (exponent * _LN2_LO + 2 * s * _series([1 / (2 * n + 1) for n in range(11)], s * s))
    return np.where(good, result, np.where(x == 0, -np.inf, np.where(x == np.inf, np.inf, np.nan)))


@lru_cache(maxsize=1)
def _half_pi():
    """pi/2 to 420 digits, from Machin's formula."""
    with localcontext() as context:
        context.prec = 430

        def turned(n):  # atan(1/n)
            total, term, k, small = Decimal(0), Decimal(1) / n, 1, Decimal(10) ** -440
            while term > small:
                total += term / k if k % 4 == 1 else -term / k
                term, k = term / (n * n), k + 2
            return total

        return (16 * turned(5) - 4 * turned(239)) / 2


_LOWEST = -40  # The lowest power of two of a float's last digit past _FAR is 2**-33.
_PART, _TOP = np.uint64(0xFFFFFFFF), np.uint64(0x3FFFFFFF)


@lru_cache(maxsize=1)
def _two_over_pi():
    """For each power of two a float's last digit can have, the 192 bits of 2/pi its quarter turns need, in six rows of
    32 bits, the lowest first. And pi/2 as two floats, the nearest one and what it leaves, and the nearest in halves."""
    with localcontext() as context:
        context.prec = 430
        bits, rest = int(Decimal(2) ** 1300 / _half_pi()), float(_half_pi() - Decimal(1.5707963267948966))
    rows = [(bits >> (1110 - power)) & ((1 << 192) - 1) for power in range(_LOWEST, 972)]
    table = np.array([[(row >> (32 * j)) & 0xFFFFFFFF for row in rows] for j in range(6)], dtype=np.uint64)
    return table, rest, _halves(1.5707963267948966)


def _two_sum(a, b):
    """a + b as the nearest float and the exact rest."""
    total = a + b
    back = total - a
    return total, (a - (total - back)) + (b - back)


def _halves(a):
    """a as two floats of at most 26 bits each, whose products are exact."""
    c = 134217729.0 * a
    high = c - (c - a)
    return high, a - high


def _far_turns(x):
    """_quarter_turns for floats past _FAR, exactly, in whole numbers: the way of Payne and Hanek. A float is a whole
    number of at most 53 bits times a power of two, so x times 2/pi modulo 4 needs only that number times the 192 bits
    of 2/pi the power picks out, which leave an error below 2**-137."""
    table, rest, (c, d) = _two_over_pi()
    size, power = np.frexp(np.abs(x))
    whole = np.ldexp(size, 53).astype(np.uint64)
    bits = table[:, power.astype(np.int64) - 53 - _LOWEST]
    low, high = whole & _PART, whole >> np.uint64(32)
    by_low, by_high = low * bits, high * bits
    parts, carry = [], 0
    for j in range(6):  # The product, modulo 2**192, 32 bits at a time: x times 2/pi over 4, in parts of 2**192.
        total = carry + (by_low[j] & _PART)
        if j:
            total = total + (by_low[j - 1] >> np.uint64(32)) + (by_high[j - 1] & _PART)
        if j > 1:
            total = total + (by_high[j - 2] >> np.uint64(32))
        parts.append(total & _PART)
        carry = total >> np.uint64(32)
    top = parts[5] + np.uint64(1 << 29)  # Half a quarter turn more, so that the turns below round to the nearest.
    turns = ((top >> np.uint64(30)) & np.uint64(3)).astype(np.int64)
    head, tail = np.ldexp(((top & _TOP).astype(np.int64) - (1 << 29)).astype(float), -30), 0.0
    for j in range(4, -1, -1):  # What is left of a quarter turn, from -1/2 to 1/2, as two floats.
        head, error = _two_sum(head, np.ldexp(parts[j].astype(float), 32 * j - 190))
        tail = tail + error
    head, tail = _two_sum(head, tail)
    a, b = _halves(head)
    product = head * 1.5707963267948966
    r = product + ((((a * c - product) + a * d + b * c) + b * d) + head * rest + tail * 1.5707963267948966)
    negative = x < 0
    return np.where(negative, -r, r), np.where(negative, -turns % 4, turns)


def _quarter_turns(x):
    """x less the nearest whole number of quarter turns, and that number modulo 4."""
    x = np.asarray(x, dtype=float)
    far = np.isfinite(x) & (np.abs(x) > _FAR)
    if far.all() and x.size:  # Every one far out.
        r, turns = _far_turns(x.ravel())
        return r.reshape(x.shape), turns.reshape(x.shape)
    with np.errstate(all="ignore"):
        kept = np.where(np.abs(x) <= _FAR, x, 0.0)
        k = np.rint(kept * 0.6366197723675814)
        r = kept
        for part in _PIO2:
            r = r - k * part
        turns = np.mod(k, 4).astype(np.int64)
    if far.any():  # Exactly, for the values this far out. Into arrays even for one value: numpy hands one back as a
        # scalar, and a scalar's copy keeps no writes.
        r, turns = np.array(r, dtype=float), np.array(turns, dtype=np.int64)
        r[far], turns[far] = _far_turns(x[far])
    return r, turns


def _sin(x, shift=0):
    """The sine, or with shift 1 the cosine, within two units in the last place: 1.9 at worst, measured against 200-bit
    arithmetic. nan at an infinite angle."""
    x = np.asarray(x, dtype=float)
    r, turns = _quarter_turns(x)
    turns = (turns + shift) % 4
    z = r * r
    sine, cosine = r + r * z * _series(_SIN[1:], z), _series(_COS, z)
    result = np.where(turns % 2 == 0, sine, cosine) * np.where(turns >= 2, -1.0, 1.0)
    return np.where(np.isfinite(x), result, np.nan)


def _whole_power(x, count):
    """x to a whole power of at least 0, by repeated squaring. Each squaring at most doubles the error, so count of them
    stay within count units in the last place."""
    x = np.asarray(x, dtype=float)
    result, square = np.ones_like(x), x
    with np.errstate(all="ignore"):
        while count:
            if count & 1:
                result = result * square
            count >>= 1
            if count:
                square = square * square
    return result


def _defined(function):
    """nan wherever the function has no value, as the small model gives it."""
    def apply(*values):
        result = function(*values)
        return np.where(np.isfinite(result), result, np.nan)
    return apply


def _real_power(x, y):
    """x to the power y, from the exp and log above, with the signs and the nan numpy's power gives. It can miss by
    up to 56 units in the last place, so it serves points alone: the intervals widen log and exp themselves."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    with np.errstate(all="ignore"):
        whole = y == np.floor(y)
        size = _exp(y * _log(np.abs(x)))
        signed = np.where(whole & (np.mod(y, 2) == 1), -size, size)
        return np.where(y == 0, 1.0, np.where(x < 0, np.where(whole, signed, np.nan), size))


def _power(base, exponent, node):
    if node[0] == "num" and type(node[1]) is int:
        result = _whole_power(base, abs(node[1]))
        with np.errstate(all="ignore"):
            return result if node[1] >= 0 else 1 / result
    return _real_power(base, exponent)


_OPS = {
    "num": float, "pi": lambda: math.pi, "+": np.add, "-": np.subtract, "*": np.multiply, "neg": np.negative,
    "/": _defined(np.divide), "**": _defined(_power), "log": _defined(_log), "sqrt": _defined(np.sqrt), "exp": _exp,
    "abs": np.abs, "sin": _sin, "cos": lambda a: _sin(a, 1), "floor": np.floor, "min": np.minimum, "max": np.maximum,
}


def _at(m, values):
    """The result at these values, as the small model gives it, with the arithmetic above."""
    with np.errstate(all="ignore"):
        result = evaluate(m.formula, values, _OPS)
        inside = np.True_
        for left, op, right in m.conditions:
            inside = inside & COMPARE[op](evaluate(left, values, _OPS), evaluate(right, values, _OPS))
        return np.where(inside & np.isfinite(result), result, np.nan)


class _Steady(Model):
    """The model with the arithmetic above, so that every computer finds the same cases and the same digits."""

    at = _at


def _steady(m):
    """A copy of the model that works with the arithmetic above. It is a method of the copy's kind, not a value the copy
    holds, so the copy points back at nothing and goes as soon as the answer is given."""
    steady = copy(m)
    steady.__class__ = _Steady
    steady.scale = float(np.median(np.abs(steady.at(steady.draws))))
    return steady


def _enclosure(gaps, far=None):
    """Arithmetic on whole boxes at once, rounded outward. Marks the boxes where a part may have no value, and in far
    the boxes where a sine or cosine reaches past _FAR."""
    inf = np.inf

    def out(low, high):
        return np.nextafter(low, -inf), np.nextafter(high, inf)

    def wide(low, high, margin=1e-14):
        # The functions above can miss the last digits: exp and log by at most three units in the last place, a whole
        # power by count units. 1e-14 is about 45 units, and a whole power's margin count + 1. The sine's below is 1e-11.
        return low - margin * abs(low) - 1e-300, high + margin * abs(high) + 1e-300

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
        low, high = wide(_exp(a[0]), _exp(a[1]))
        return np.maximum(low, 0.0), high

    def logarithm(a):
        gaps.append(a[0] <= 0)
        low, high = wide(_log(np.maximum(a[0], 0)), _log(np.maximum(a[1], 0)))
        return low, high

    def root(a):
        gaps.append(a[0] < 0)
        return out(np.sqrt(np.maximum(a[0], 0)), np.sqrt(np.maximum(a[1], 0)))

    def power(base, exponent, node):
        if node[0] == "num" and type(node[1]) is int:
            count = abs(node[1])
            low, high = absolute(base) if count % 2 == 0 else base
            result = wide(_whole_power(low, count), _whole_power(high, count), max(1e-14, (count + 1) * 2.0 ** -52))
            result = (np.maximum(result[0], 0.0), result[1]) if count % 2 == 0 else result
            return result if node[1] >= 0 else over((1.0, 1.0), result)
        gaps.append((base[0] < 0) | (base[0] == 0) & (exponent[0] <= 0))
        low, high = wide(_log(np.maximum(base[0], 0)), _log(np.maximum(base[1], 0)))
        return exponential(times(exponent, (low, high)))

    def sine(a, shift=0.0):
        def meets(phase):
            return np.ceil((a[0] + shift - phase) / (2 * math.pi) - 1e-9) <= np.floor((a[1] + shift - phase) / (2 * math.pi) + 1e-9)

        reach = np.maximum(abs(a[0]), abs(a[1]))
        if far is not None:
            far.append(reach > _FAR)
        wide = reach > 1e4
        if np.all(wide):  # So far out the ends tell nothing: the sine may be anything.
            return np.full(np.shape(wide), -1.0), np.full(np.shape(wide), 1.0)
        ends = _sin(np.where(wide, 0.0, np.array(np.broadcast_arrays(a[0] + shift, a[1] + shift))))  # Both ends at once.
        low = np.where(wide | meets(-math.pi / 2), -1.0, np.minimum(*ends) - 1e-11)
        return np.maximum(low, -1.0), np.minimum(np.where(wide | meets(math.pi / 2), 1.0, np.maximum(*ends) + 1e-11), 1.0)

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


def _points(m, box, center):
    """The starting point, every corner of a box and even draws from it."""
    ends = list(box.values())
    if not ends:
        return np.zeros((1, 0))
    corners = np.array(np.meshgrid(*ends)).reshape(len(ends), -1).T
    draws = np.random.default_rng(SEED).uniform(*np.array(ends).T, (DRAWS, len(ends)))
    return np.concatenate([[[center[name] for name in m.free]], corners, draws])


def _turning(node):
    """Whether a tree takes a sine or a cosine anywhere."""
    return node[0] in ("sin", "cos") or any(_turning(part) for part in node[1:] if isinstance(part, tuple))


def _enclosed(m, share, work=WORK, center=None, spent=None):
    """Cut a box into smaller ones until each one holds the claim, or a failing case turns up."""
    best = m.best()
    center = center or best
    box = _around(m, center, share)
    low, high = (np.array([[ends[side] for ends in box.values()]]) for side in (0, 1))
    middle = _points(m, box, center)

    def failing(points):
        result = np.broadcast_to(m.at({**best, **dict(zip(m.free, points.T))}), len(points))
        found = np.flatnonzero(np.isfinite(result) & ~m.holds(result))
        return ("case", dict(zip(m.free, map(float, points[found[0]])))) if len(found) else None

    def certain(count, gaps):
        return ~reduce(np.logical_or, gaps, np.zeros(count, bool))

    def boxed():  # The boxes as the enclosure reads them.
        return {name: (best[name],) * 2 for name in best} | {name: (low[:, i], high[:, i]) for i, name in enumerate(m.free)}

    far, sides = [], (m.formula, *(side for left, _, right in m.conditions for side in (left, right)))
    if any(map(_turning, sides)):  # The sines and cosines that reach past _FAR in the box: each point costs FAR_PART
        # parts for each of them.
        with np.errstate(all="ignore"):
            for side in sides:
                evaluate(side, boxed(), _enclosure([], far))
    far = sum(bool(np.any(reach)) for reach in far)
    for start, stop in ((0, 1_000), (1_000, 5_000), (5_000, len(middle))):  # The first look, a few points first: the
        # first failing one is the same, and where failing ones are common it costs a small part of the whole.
        if start < len(middle):
            cost = far * FAR_PART * (min(stop, len(middle)) - start)
            work -= cost
            if spent is not None:
                spent[0] += cost
            if work < 0:
                return "open", None
            if case := failing(middle[start:stop]):
                return case
    swings = np.array([m.swing(name) for name in m.free])
    weight = (swings / (swings.max() or 1) + 0.05) / np.array([row["high"] - row["low"] for name, row in m.quantities.items() if name in m.free])
    parts = size(m.formula) + sum(size(left) + size(right) for left, _, right in m.conditions) + far * (FAR_PART - 1)
    while len(low):
        cost = parts * max(len(low), 200)  # A small batch takes about as long as one of 200.
        work -= cost
        if spent is not None:
            spent[0] += cost
        if work < 0:
            return "open", None
        middle, gaps = (low + high) / 2, []
        if case := failing(middle):
            return case
        with np.errstate(all="ignore"):
            values = boxed()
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


def _written(value, places, way=ROUND_HALF_EVEN):
    """A value rounded to a number of decimal places, or to fewer where it would have more than six significant digits:
    up, down or to the nearest, on the decimal Z3 reads. The page's six-digit copy of it is the same number."""
    exact = Decimal(repr(float(value)))
    if exact:
        places = min(places, 5 - exact.adjusted())
    return float(exact.quantize(Decimal(1).scaleb(-places), rounding=way)) + 0.0


def _fails(m, point, page=True):
    """Whether the claim fails at a point, and with page, whether the six digits the page shows of the result there
    still read as failing. Where floating point leaves the result close to the limit, Z3 judges it exactly, if it can."""
    result = float(m.at({**m.best(), **point}))
    if not math.isfinite(result) or page and m.holds(tidy(result)):
        return False
    if abs(result - m.limit) > 1e-6 * max(m.scale, abs(m.limit), abs(result)):
        return not m.holds(result)
    exactly = getattr(m, "exactly", None)
    found = exactly(point) if exactly else None
    return not m.holds(result) if found is None else found


def _order(width):
    """The power of ten of a range's width, floor(log10(width)), counted on the decimal Python reads and not with the
    platform's log10, so that every computer places the same digits."""
    return Decimal(repr(float(width))).adjusted()


def _printed(m, point, extra):
    """Whether the sentence, naming a case with extra digits, prints the very values of the case."""
    return all(float(f"{m.snap(name, value, extra):.12g}") == value for name, value in point.items())


def _readable(m, point, bounds=None, away=None, own=False, near=None):
    """A failing case as the page may hold it, and the extra digits the sentence needs to print it: at most six
    significant ones, so that the page's six-digit copy is the case itself, and inside the ranges or other bounds. A
    value past the box proved around it that no longer fails rounded to the nearest is rounded away from the box. With
    own, the point's own six digits come first. With near, only a case no further than that share of the way from the
    best guess counts, so that a coarse rounding never stands for a case far nearer. None where no such case fails, and
    extra None where the sentence must print every digit."""
    bounds = bounds or {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in point}

    def candidates():
        if own:
            yield {name: tidy(value) for name, value in point.items()}, 0
        for extra in range(12):
            for outward in (False, True):
                rounded = {}
                for name, value in point.items():
                    row, (low, high), side = m.quantities[name], bounds[name], (away or {}).get(name)
                    places = 2 + extra - _order(row["high"] - row["low"])
                    way = ROUND_HALF_EVEN
                    if outward and side:
                        way = ROUND_CEILING if value > side[1] else ROUND_FLOOR if value < side[0] else ROUND_HALF_EVEN
                    rounded[name] = min(max(_written(value, places, way), _written(low, places, ROUND_CEILING)),
                                        _written(high, places, ROUND_FLOOR))
                yield rounded, extra

    tried = set()
    for rounded, extra in candidates():
        key = tuple(rounded.values())
        if key in tried or any(not bounds[name][0] <= value <= bounds[name][1] for name, value in rounded.items()):
            continue
        tried.add(key)
        if (near is None or _reach(m, rounded) <= near) and _fails(m, rounded):
            return rounded, next((more for more in range(extra, extra + 3) if _printed(m, rounded, more)), None)
    return None, None


def _said(m, point, bounds=None):
    """A failing case as the sentence names it where six digits hold none: rounded as far as it still fails, to the
    digits the sentence prints. A rounding the end of a range cuts off counts only where the sentence prints the value
    the end leaves, so that it never names a case Z3 did not check. Where no rounding fails, every digit it has, and
    extra None."""
    bounds = bounds or {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in point}
    for extra in range(12):
        rounded = {name: float(f"{min(max(m.snap(name, value, extra), bounds[name][0]), bounds[name][1]):.12g}")
                   for name, value in point.items()}
        if all(bounds[name][0] <= value <= bounds[name][1] for name, value in rounded.items()) and _printed(m, rounded, extra) \
                and _fails(m, rounded, page=False):
            return rounded, extra
    return point, None


def _named(m, point, extra):
    """A case in the sentence's words: rounded as _said found it, or with every digit it has where extra is None."""
    if extra is not None:
        return m.say(point, extra)
    order = sorted(m.free, key=m.swing, reverse=True) if len(m.free) > 4 else m.free
    words = [f"{label(name)} {Decimal(repr(float(point[name]))).normalize():,f}{_after(m.quantities[name]['unit'])}" for name in order[:4]]
    return ", ".join(words) + (f" and {len(order) - 4} more" if len(order) > 4 else "")


def _value(m, result):
    """The result at a failing case in words. Where it passes an at most or at least limit by less than floating point
    can show, as at a case only Z3's exact reading tells from the limit, it says so."""
    if m.op in ("<=", ">=") and m.holds(result):
        return f"just {'above' if m.op == '<=' else 'below'} {show(m.limit, 12)}{m.suffix}"
    return m.reading(result)


def _reach(m, point, center=None):
    """How far a point lies from a starting point, as a share of the way to the limits."""
    far = 0.0
    for name, value in point.items():
        row, start = m.quantities[name], (center or m.best())[name]
        if value != start:
            end = row["high"] if value > start else row["low"]
            far = max(far, (value - start) / (end - start) if end != start else math.inf)
    return far


def _bisect(search, m, point, center, steps):
    """The largest share proved around a starting point, and the failing case just outside it. Each failing case found
    on the way brings the upper end down to how far it lies."""
    safe, high = 0.0, _reach(m, point, center)
    for _ in range(steps):
        middle = (safe + high) / 2
        answer, nearer = search(middle, center)
        if answer == "open":
            break
        if answer == "case":
            high, point = min(middle, _reach(m, nearer, center)), nearer
        else:
            safe = middle
    return safe, point


def _starts(m):
    """The other starting points: each quantity at a few settings across its range, the others at their best values.
    The quantities that move the answer most come first. Each setting is a number six digits hold, so that the page
    starts from it too, and one the page cannot tell from the best value or from another setting is left out."""
    best, count = m.best(), 15 if len(m.free) <= 4 else max(5, 60 // len(m.free))
    starts = []
    for name in sorted(m.free, key=m.swing, reverse=True):
        row = m.quantities[name]
        low, high, seen = _written(row["low"], 12, ROUND_CEILING), _written(row["high"], 12, ROUND_FLOOR), {tidy(row["best"])}
        for value in np.linspace(row["low"], row["high"], count):
            value = min(max(tidy(value), low), high)
            if row["low"] <= value <= row["high"] and value not in seen:
                seen.add(value)
                starts.append((name, value))
    return [best | {name: value} for name, value in starts]


def _inner(low, high, width):
    """A proved range rounded inwards, to digits that survive six significant ones, on the decimals Z3 reads."""
    digits = 3 - _order(width)
    return _written(low, digits, ROUND_CEILING), _written(high, digits, ROUND_FLOOR)


def _box_shown(m, box):
    """A proved box as the page may read it: rounded inwards, so it never claims more than was proved."""
    shown = {}
    for name, (low, high) in box.items():
        row = m.quantities[name]
        low, high = _inner(low, high, row["high"] - row["low"])
        if low > high:
            return None
        shown[name] = [low, high]
    return shown


def _listed(m, values):
    """Values by name as a list in the order of the ranges, so that the names are not sent again for every start."""
    return [values[name] for name in m.free]


def _start_shown(m, center, share, case, rounded=False):
    """One starting point: the box proved around it, and the failing case just outside it, rounded so a person could write
    it down. A case already rounded for the sentence stays as the sentence has it. The box and the case list their
    values in the order of the ranges."""
    moved = {name: center[name] for name in m.free if center[name] != m.quantities[name]["best"]}
    row = dict(at=moved, share=math.floor(share * 10_000) / 10_000)
    if share > 0 and (box := _box_shown(m, _around(m, center, share))):
        row["box"] = _listed(m, box)
    own = case is not None and all(case[name] == center[name] for name in case)  # The starting point fails itself.
    point = case if rounded or case is None else _readable(m, case, away=_around(m, center, share), own=own)[0]
    if point is not None:  # Left out where no case six digits can hold fails.
        row["case"] = dict(at=_listed(m, point), value=float(m.at({**m.best(), **point})))
    elif rounded:  # Z3 found the answer's own case, but no copy of it six digits can hold fails: the sentence alone names it.
        row["unwritten"] = True
    return row


def _spread(m, search, best_row, known, budget):
    """Work out the proved share around every other starting point, within the budget. Returns the rows and how many of
    the starting points were left out."""
    rows, starts, cases = [best_row], _starts(m), list(known)
    for k, center in enumerate(starts):
        if budget() <= 0:
            return rows, len(starts) - k
        result = float(m.at(center))
        if not math.isfinite(result):
            continue
        if not m.holds(result):
            rows.append(_start_shown(m, center, 0.0, {name: center[name] for name in m.free}))
            continue
        nearest = min(cases, key=lambda case: _reach(m, case, center))
        share, point = _bisect(search, m, nearest, center, 7)
        cases.append(point)
        rows.append(_start_shown(m, center, share, point))
    return rows, 0


def _closest(m, search, start=None):
    """Where a proved claim comes closest to failing. The case nearest the limit of those twelve halvings find, and the
    level Z3 proved the result never reaches. Where the result reaches the limit itself, as an at most claim
    allows, the case is there and no such level is named. Then whether every halving was settled: where one was not,
    the case is only the closest found. Then the extra digits the sentence names the case with: as few as keep its
    result as near the limit as the case found, to the digits the sentence shows, or None for every digit it has.
    Last, whether a case lies nearer the limit by a digit the sentence shows. The halvings start from the best guess,
    and where that lies far from the limit, their last gap can stay wide: where one does, the case is only the closest
    found too. start: a case and its result to begin from, if not the best guess."""
    op = "<" if m.op in ("<", "<=") else ">"
    case, reached = start or ({name: m.best()[name] for name in m.free}, float(m.at(m.best())))
    never, settled, held = m.limit, True, float(m.at({**m.best(), **case}))
    for _ in range(12):
        middle = (reached + never) / 2
        answer, point = search(1.0, None, op, middle)
        if answer == "case":
            reached, value = middle, float(m.at({**m.best(), **point}))
            if not math.isfinite(held) or math.isfinite(value) and (value >= held if op == "<" else value <= held):
                case, held = point, value  # A later case that lies less near the limit does not replace a nearer one.
        elif answer == "none":
            never = middle
        else:
            settled = False
            break
    if never == m.limit and m.op in ("<=", ">="):  # It never passes the limit. Does it reach it?
        answer, point = search(1.0, None, op, m.limit)
        if answer == "case":
            case, held = point, float(m.at({**m.best(), **point}))
        if answer != "none":
            never = None
    digits = next((n for n in range(4, 13) if m.holds(float(f"{held:.{n}g}")) == m.holds(held)), 12)  # The case found, as the
    level = float(f"{held:.{digits}g}")  # sentence shows its result.

    def inside(name, value, more):  # Snapped, and inside the range: its ends rounded inward to the same digits, so that
        # an end such as 1/7 does not leave a case the sentence cannot print.
        row = m.quantities[name]
        step = Decimal(1).scaleb(math.floor(math.log10(row["high"] - row["low"])) - 2 - more)
        low, high = (float(Decimal(repr(float(row[side]))).quantize(step, rounding=way)) + 0.0
                     for side, way in (("low", ROUND_CEILING), ("high", ROUND_FLOOR)))
        return min(max(m.snap(name, value, more), low), high)

    rounded, value, extra = case, held, None
    for more in range(1, 12):  # Rounded as a person would write it down, where the result stays as near the limit.
        trial = {name: inside(name, value, more) for name, value in case.items()}
        result = float(m.at({**m.best(), **trial}))
        if math.isfinite(result) and (float(f"{result:.{digits}g}") >= level if op == "<" else float(f"{result:.{digits}g}") <= level):
            rounded, value, extra = trial, result, more
            break
    for name, side in _touched(m, rounded):  # A case a hair from the end of a range goes on it, if that comes no further
        # from the limit and the sentence can still print it.
        moved = rounded | {name: m.quantities[name][side]}
        result = float(m.at({**m.best(), **moved}))
        if math.isfinite(result) and m.holds(result) and abs(result - m.limit) <= abs(value - m.limit) and \
                (extra is None or any(_printed(m, moved, more) for more in range(extra, 12))):
            rounded, value = moved, result
    if extra is not None:  # The digits that print the very values of the case.
        extra = next((more for more in range(extra, 12) if _printed(m, rounded, more)), None)
        rounded = rounded if extra is not None else case
        value = value if extra is not None else float(m.at({**m.best(), **case}))
    nearer = _nearer(m, value, never, op) if settled else None  # Last, so that it changes no case: where the halvings left
    if nearer is not None and search(1.0, None, op, nearer)[0] != "none":  # a wide gap, a case nearer the limit by a digit
        settled = False  # the sentence shows, or a question left open, means the case named is only the closest found.
    return rounded, value, never, settled, extra


def _closest_shown(point):
    """The closest case as the evidence may keep it. The evidence holds six digits of each value, so a case the sentence
    prints with more is left out, and marked unwritten: a six-digit copy would name another case."""
    return dict(at=point) if all(tidy(value) == value for value in point.values()) else dict(unwritten=True)


def _nearer(m, value, never, op):
    """Where a result begins to read a digit nearer the limit than the sentence shows value: half a step of its last
    digit past the value as shown. A value on that half step, such as 0.28125 shown as 0.2812, is asked just past
    itself. None where that does not fall short of the limit and of never, the level Z3 proved the result never
    reaches, so that no case lies there. None too where the sentence shows the result as 0, as m.reading has it. 0
    itself has no last digit to step from, also where most draws give 0, so that their scale is 0."""
    if not math.isfinite(value) or value == 0 or abs(value) < 1e-6 * m.scale and m.holds(0.0) == m.holds(value):
        return None
    digits = next((n for n in range(4, 13) if m.holds(float(f"{value:.{n}g}")) == m.holds(value)), 12)  # As m.reading has it.
    shown = float(f"{value:.{digits}g}")
    step = 10.0 ** (math.floor(math.log10(abs(shown))) - digits + 1)  # The last digit of the value as shown.
    nearer = shown + step / 2 if op == "<" else shown - step / 2
    nearer = nearer if (nearer > value if op == "<" else nearer < value) else math.nextafter(value, math.inf if op == "<" else -math.inf)
    bound = m.limit if never is None else never
    return nearer if (nearer < bound if op == "<" else nearer > bound) else None


def _level(m, never):
    """The level a proved result never reaches, as six digits can hold it: rounded away from where the result goes. None
    where six digits put it past the limit, so they cannot name one."""
    if never is None:
        return None
    upper = m.op in ("<", "<=")
    shown = _written(never, 12, ROUND_CEILING if upper else ROUND_FLOOR)
    return None if (shown > m.limit if upper else shown < m.limit) else shown


def _touched(m, case):
    """The ends of the ranges a case lies on."""
    found = []
    for name in m.free:
        row = m.quantities[name]
        width = row["high"] - row["low"]
        for side in ("low", "high"):
            if abs(case[name] - row[side]) <= 0.002 * width:
                found.append((name, side))
    return found


def _walls(m, core, case):
    """What a proof takes for granted: the ends of the ranges it needs and its closest case lies on. Z3's core where it
    has one, else the ends the closest case lies on."""
    touched = _touched(m, case)
    found = [key for key in touched if key in core] if core is not None else touched
    return found or core or []


def _end_words(m, name, side, value=None):
    """One end of a range in words: seconds to serve at most 110 seconds."""
    row = m.quantities[name]
    value = row[side] if value is None else value
    return f"{label(name)} {'at least' if side == 'low' else 'at most'} {show(value, 6)}{f' {row['unit']}' if row['unit'] else ''}"


def _joined(parts, word="and"):
    *others, last = parts
    return f"{', '.join(others)} {word} {last}" if others else last


def _wall_words(m, walls):
    """What a proof takes for granted, in words: up to six ends, and how many more."""
    words = [_end_words(m, *wall) for wall in walls[:6]] + ([f"{len(walls) - 6} more"] if len(walls) > 6 else [])
    return f"It rests on {'this end' if len(walls) == 1 else 'these ends'} of your ranges: {_joined(words)}."


def _beyond(m, search, clear=None):
    """The first exception past the ends of the ranges, from the best guess, up to FAR times as far out, and the box
    around the best guess proved on the way out to it. clear(share) says whether the formula has a value all through the
    box that far out; without it, the search alone settles it."""
    answer, point = search(FAR, None)
    if answer == "none" and (clear is None or clear(FAR)) and (box := _box_shown(m, _around(m, m.best(), FAR))):
        return dict(share=FAR, box=box)  # Proved even this far out, with no exception to show.
    if answer != "case":
        return None
    safe, high = 1.0, max(1.0, _reach(m, point))
    for _ in range(8):
        middle = (safe + high) / 2
        found, nearer = search(middle, None)
        if found == "open":
            break
        if found == "case":
            high, point = min(middle, max(1.0, _reach(m, nearer))), nearer
        else:
            safe = middle
    point, _ = _readable(m, point, _around(m, m.best(), FAR), away=_around(m, m.best(), safe))
    found = dict(at=point, value=float(m.at({**m.best(), **point}))) if point else {}
    if safe > 1 and (clear is None or clear(safe)) and (box := _box_shown(m, _around(m, m.best(), safe))):
        found |= dict(share=math.floor(safe * 10_000) / 10_000, box=box)  # Proved too: no exception this far out.
    return found or None


@_solver("constraint")
def z3(engine, model):
    """Find the nearest case where the answer fails, or prove that there is none in the ranges."""
    m = _steady(model.narrowed())
    try:
        return _answer(engine, m)
    finally:  # The model and Z3's reading of it point at each other. Part them, so that Z3's context goes with the answer.
        m.exactly = None


def _answer(engine, m):
    best, exact, used = m.best(), _exact(engine, m), set()
    m.exactly = exact.fails_at if exact else None  # How the cases it hands over are judged where floats leave them close.

    def search(share, work, center=None, op=None, limit=None, spent=None, method=used, exactly=True):
        if exact and exactly:
            answer = exact.search(share, center, op, limit)
            if answer[0] == "none" and share == 1 and center is None and limit is None:
                gap = exact.undefined()
                answer = ("gap", gap[1]) if gap[0] == "case" else gap
            if answer[0] != "open":
                method.add("exact")
                return answer
        method.add("enclosure")
        moved = m
        if op is not None:
            moved = copy(m)
            moved.op, moved.limit = op, limit
        return _enclosed(moved, share, work, center, spent)

    where = " inside what your results leave" if m.data else " inside your ranges"
    limits = ["Covers every value inside the stated ranges and conditions, and none outside them."]
    result, case = float(m.at(best)), None
    if m.holds(result):
        found, point = search(1.0, WORK)
    else:
        used.add("exact")
        found, point, safe = "case", {name: best[name] for name in m.free}, 0.0
        says = f"It already fails at {_start(m)}, where {label(m.result)} is {m.reading(result)}."
    written = None  # The case as the page may hold it, in six digits. None where none that six digits can hold fails.
    if found == "case":
        if m.holds(result):
            safe, high = 0.0, _reach(m, point)
            for _ in range(8):
                middle = (safe + high) / 2
                answer, nearer = search(middle, 2_000_000)
                if answer == "open":
                    break
                safe, high, point = (safe, min(middle, _reach(m, nearer)), nearer) if answer == "case" else (middle, high, point)
        own = not m.holds(result)  # The nearest case names one at most twice as far as the case Z3 found.
        written, extra = _readable(m, point, away=_around(m, best, safe), own=own, near=None if own else 2 * _reach(m, point))
    if found == "case" and m.holds(result):
        point, extra = (written, extra) if written else _said(m, point)
        result = float(m.at({**best, **point}))
        says = f"The nearest case where it fails is {_named(m, point, extra)}, where {label(m.result)} is {_value(m, result)}."
        if len(m.free) > 1 and safe > 0.005:
            says += f" It is safe while each quantity moves less than {math.floor(safe * 100)}% of the way to its limits."
    if "enclosure" in used:
        limits.append("Z3 cannot settle this formula, so intervals rounded outward covered the ranges. Gaps below a billionth of a typical result do not count.")
    details = dict(method=" and ".join(sorted(used)))
    # What the form needs, worked out here with a method of its own, so the answer above stays as it was. Every question
    # past the answer comes out of one budget: BUDGET of Z3's units, and of the intervals' work SPREAD for the other
    # starting points or PAST for what lies past a proof.
    spread, spent, base, unsettled = set(), [0], exact.spent if exact else 0, [None]

    def asking():  # Past a proof, Z3 itself until it leaves a question unsettled: one near the limit can cost a tenth of a
        # second whatever its units, and the next near it as much. From then on the intervals answer, with PAST more work.
        return "enclosure" not in used and (unsettled[0] is None or exact.unsettled == unsettled[0])

    def room():
        return SPREAD if found == "case" else PAST * (1 if "enclosure" in used or asking() else 2)

    def budget():
        return min(BUDGET - ((exact.spent - base) if exact else 0), room() - spent[0])

    def further(share, center, op=None, limit=None, exactly=True, work=STEP):  # From the other starting points, while the budget lasts.
        return search(share, work, center, op, limit, spent, spread, exactly) if budget() > 0 else ("open", None)

    def past(share, center, op=None, limit=None):  # Where a proof comes closest and past the ends: intervals alone where Z3
        # ran out of units on the answer or left a question past it unsettled, and never more of their work than is left.
        return further(share, center, op, limit, asking(), min(STEP, room() - spent[0]))

    shows = dict(kind="proof", result=m.result, unit=m.unit, op=m.op, limit=m.limit,
                 ranges={name: [m.quantities[name][key] for key in ("low", "best", "high")] for name in m.free},
                 units={name: m.quantities[name]["unit"] for name in m.free if m.quantities[name]["unit"]})
    if found == "case":
        nearest = m.holds(float(m.at(best)))
        first = _start_shown(m, best, safe, written, rounded=True)
        if base >= BUDGET:  # The answer itself took as much as the other starting points may.
            rows, left = [first], len(_starts(m))
        else:
            rows, left = _spread(m, further, first, [point], budget)
        shows |= dict(proved="some", starts=rows, left=left)
        if nearest and len(m.free) > 1:
            says += " It counts every mix of values inside your ranges as possible."
        if base >= BUDGET and left:
            says += " Finding it took Z3 so much work that it did not look from other starting points."
    elif found == "none":
        says = f"No exception exists{where}."
        whole = _box_shown(m, {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in m.free})
        shows |= dict(proved="all", starts=[dict(at={}, share=1.0) | (dict(box=_listed(m, whole)) if whole else {})], left=0, rests=[])
        if base >= BUDGET:  # The proof itself took as much as the questions past it may.
            if m.free:
                says += " Proving it took Z3 so much work that it did not look for where it comes closest or which ends it rests on."
        else:
            if exact:  # Near LIMIT one question can cost seconds, so past a proof each spends what the proof took, which
                # is little where the proof was quick.
                exact.limit, unsettled[0] = min(LIMIT, max(LEAST, base)), exact.unsettled
            closest, reached, never, settled, extra = _closest(m, past)
            core = exact.walls(budget) if exact and "enclosure" not in used and budget() > 0 else None
            walls = _walls(m, core, closest)
            if m.free:
                says += f" {'It comes closest at' if settled else 'The closest case Z3 found is'} {_named(m, closest, extra)}, where "
                says += f"{label(m.result)} is {m.reading(reached)}."
            if walls:
                says += " " + _wall_words(m, walls)
            clear = lambda share: bool(exact) and budget() > 0 and exact.undefined(share)[0] == "none"  # noqa: E731
            shows |= dict(closest=dict(**_closest_shown(closest), value=reached, never=_level(m, never)),
                          rests=[dict(name=n, side=s) for n, s in walls], beyond=_beyond(m, past, clear))
    else:
        shows |= dict(proved="none", starts=[], left=0)
    shows["method"] = " and ".join(sorted(spread | used))
    details["shows"] = shows
    if found == "case":
        if written is None:  # The sentence alone names the case: no copy six digits can hold fails.
            return "counterexample", says, limits, dict(details, safe_share=safe)
        return "counterexample", says, limits, dict(details, safe_share=safe), dict(assignments=written, value=float(m.at({**best, **written})))
    if found == "none":
        return "supported", says, limits, details
    if found == "gap":
        says = f"No case fails{where}, but the formula has no value at {m.say(point)}. Say when it applies in while."
        return "inconclusive", says, limits, details
    return "inconclusive", f"No failing case turned up{where}, but one cannot be ruled out.", limits, details


FORMAT = (
    'Python that states what was said and the rules in force, for Z3. Each quantity of the model is ready as an unknown inside '
    'its range. Make others with number("name"), whole("name", low, high), wholes("name", count, low, high) for a list, or '
    'fact("name") for something true or false. said("words", condition) is something a person said, which may be wrong. '
    'rule("words", condition) is a rule really in force, such as a law, a fact of nature or what a word means. Calls with the '
    'same words make one statement. Words have 1 to 60 letters, digits and spaces. Compare with < <= == != >= >, and join '
    'conditions with And, Or, Not and Implies. If(condition, a, b) is a where the condition holds, else b. Arithmetic, min, max, '
    'abs, sum, sqrt, lists, loops and functions work as in Python, so / between whole numbers gives a fraction and // and % '
    'round down. But if, while, and, or, not, in and a chain such as a < b < c cannot look at an unknown, nor can a set '
    'or a dict hold one, and is never compares numbers: write ==. Z3 settles sums and If at once, but one unknown times '
    'another can be past it: count yes-or-no things with If and And, never by multiplying. Set the result on the last line. '
    'Z3 asks whether what was said, the rules and an exception to the claim can all be true at once. '
    'It brings back that case, or the fewest statements that rule it out and the smallest change that frees it. To ask whether '
    'something can be done, claim that it cannot: a case then shows how. For example, with seen in the model:\n'
    'began = number("month the damp began")\n'
    'needs = number("months such damp takes to show")\n'
    'said("the damp was seen in June", seen == 6)\n'
    'said("such damp takes at least 8 months to show", needs >= 8)\n'
    'rule("damp shows only once it has had time to", seen >= began + needs)\n'
    'months_after_move_in = began - 3')
_WORDS = {"said", "rule", "number", "numbers", "whole", "wholes", "fact", "And", "Or", "Not", "Implies", "If", "Distinct"}


def _prepare(spec, m, job, nodes, drawn):
    """What Z3's process needs: the ranges the code reads, as the reported results leave them, and the formula beside it."""
    named = {node.func.id for node in nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    if not named & {"said", "rule"}:
        raise ValueError('State what was said with said("words", condition) and the rules in force with rule("words", condition). '
                         "One sum anybody can see needs no Z3")
    for node in nodes:  # is asks whether two things are one and the same, so n is 3 is false whatever n is.
        sides = [node.left, *node.comparators] if isinstance(node, ast.Compare) else []
        for kind, a, b in zip(getattr(node, "ops", []), sides, sides[1:]):
            if isinstance(kind, (ast.Is, ast.IsNot)) and not any(isinstance(side, ast.Constant) and side.value is None for side in (a, b)):
                raise ValueError(f"Line {node.lineno}: is asks whether two things are one and the same, not whether two numbers are "
                                 "equal. Write == in place of is, and != in place of is not")
    left = m.narrowed().quantities
    rows = {name: dict(row, **{key: left[name][key] for key in ("low", "high", "best")}) if name in left else row
            for name, row in drawn.items()}
    return job | dict(rows=rows, model=m.spec)


def _work(job):
    """In Z3's own process."""
    from . import _z3_code
    return _z3_code.work(job)


def _read(model, m, job, got):
    """Z3's answer on the code, as its process said it."""
    if got.get("status") not in ("supported", "counterexample", "inconclusive") or not isinstance(got.get("says"), str) \
            or not isinstance(got.get("details"), dict):
        raise ValueError("Z3's process answered outside its contract")
    return got["status"], got["says"], got["details"], None, False


CARD = Card(
    name="z3", kind="constraint", order=2, library="Z3", asks="Can all of this be true at once?",
    always="Always brings back one actual case to look at, or the shortest list it finds of statements that cannot all stand, "
           "and the smallest change that frees it.",
    cannot="Can't say whether a statement is true.", model=z3, run=_binding,
    binding='Besides the model, for rules over whole numbers. variables maps names to "real" or "int". assumptions is an array of comparisons. '
            'target is a comparison. Each comparison has coefficients (variable to integer or rational string), op (<, <=, ==, !=, >=, >) and rhs.',
    guide='Z3 asks whether everything in the model can be true at once, and brings back one actual case to look at, or proves '
          'there is none. Give it ranges that are real limits, not a usual spread: it counts every mix of values inside them as '
          'possible, and a proof rests on their ends. One sum anybody can see, such as 20 shifts for 21 places, needs no Z3. It '
          'does not know whether a statement is true, so tell the reader what cannot all stand and the smallest change that '
          'frees it, not who is right.',
    code=Code(
        format=FORMAT, also="Can also take what was said and the rules in force, and find which statements cannot all stand.",
        guide='Write code beside the model for it when people said things that may not all hold, or when a rule is in force '
              'that the formula leaves out. First find the rules really in force, above all the one nobody mentioned. Put each '
              'thing a person said in said and each rule in rule, and send it in the same claim as "fuller":{"z3":{"code":"..."}}. '
              'The model still needs a formula of more than one name: where the question has no numbers, such as a rota, let a '
              'quantity count what matters, such as wishes, and the formula give your first guess, such as wishes - 1.',
        words=frozenset(_PYTHON | _MATHS | _WORDS), parts=frozenset(_LISTS), keys=frozenset({"low", "high"}),
        prepare=_prepare, work=_work, read=_read,
        limits=("Covers every case that fits what the code says, and none outside it.",
                "It cannot say whether a statement is true, only which ones can stand together."),
        compares=False),
    packages=("z3-solver",))
