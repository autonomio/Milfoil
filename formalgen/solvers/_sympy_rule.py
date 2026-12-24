"""SymPy's rule for a claim's thread. The formula of the shared small model is turned to give each quantity from the
others, and written in a form the page can work out without running code. For one or two quantities it also places the
scales of an alignment chart, on which every true case is one straight line, and SymPy checks that it is so.

The page may work this rule out at the reader's numbers, look it up and draw it. It never derives a rule of its own.

The form is JSON. A tree is a whole number, a name, or a list whose first item says what to do with the rest:
["+", a, b, ...] and ["*", a, b, ...] add and multiply, ["-", a] negates, ["/", a, b] divides, ["^", a, b] raises a to b,
["e", m, k] is m times ten to the k, ["pi"] and ["E"] are the constants, and exp, log, sqrt, sin, cos, tan, asin, acos,
atan, abs, floor and ceil take one tree, min and max two or more. A name is a quantity or the result. Where a step has no
real value, the whole tree has none.
"""

from fractions import Fraction
import math

import numpy as np

from ..small_model import evaluate, tidy

SAFE = 2**53 - 1  # The largest whole number the page reads exactly.
NODES = 600  # The most parts one tree may have.
_MANY = {"min", "max"}
# Ways to stretch a scale, plainest first. Of the charts that work, the plainest wins.
_STRETCH = ("plain", "inverse", "log", "square", "root")


class Unwritable(Exception):
    """SymPy cannot write this in the page's form."""


def number(sp, value):
    """An exact number as the page reads it: whole, a fraction of whole numbers, or fifteen digits and a power of ten."""
    value = sp.Rational(value)
    if value.q == 1 and abs(value.p) <= SAFE:
        return int(value.p)
    if abs(value.p) <= SAFE and value.q <= SAFE:
        return ["/", int(value.p), int(value.q)]
    exact = Fraction(int(value.p), int(value.q))
    if not math.isfinite(float(exact)):
        raise Unwritable("a number too large to write")
    power = math.floor(math.log10(abs(exact))) - 14
    return ["e", int(round(exact / Fraction(10) ** power)), power]


def tree(sp, expr):
    """Write a SymPy expression in the page's form."""
    count = [0]
    funcs = {sp.exp: "exp", sp.log: "log", sp.sin: "sin", sp.cos: "cos", sp.tan: "tan", sp.asin: "asin", sp.acos: "acos",
             sp.atan: "atan", sp.Abs: "abs", sp.floor: "floor", sp.ceiling: "ceil", sp.Min: "min", sp.Max: "max"}

    def walk(e):
        count[0] += 1
        if count[0] > NODES:
            raise Unwritable("too long to write")
        if e is sp.pi:
            return ["pi"]
        if e is sp.E:
            return ["E"]
        if e.is_Rational:
            return number(sp, e)
        if e.is_Float:
            return number(sp, sp.Rational(repr(float(e))))
        if e.is_Symbol:
            return e.name
        if e.is_Add:
            return ["+", *map(walk, e.args)]
        if e.is_Mul:
            if len(e.args) == 2 and e.args[0] == -1:
                return ["-", walk(e.args[1])]
            return ["*", *map(walk, e.args)]
        if e.is_Pow:
            base, power = e.args
            if power == sp.Rational(1, 2):
                return ["sqrt", walk(base)]
            if power == -1:
                return ["/", 1, walk(base)]
            return ["^", walk(base), walk(power)]
        name = funcs.get(e.func)
        if name and (len(e.args) == 1 or name in _MANY):
            return [name, *map(walk, e.args)]
        raise Unwritable(f"{type(e).__name__} cannot be written")
    return walk(expr)


def _real(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else math.nan


_ONE = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan, "abs": abs, "floor": math.floor, "ceil": math.ceil}


def work(node, values):
    """Work a tree out at these values, as the page does. NaN where it has no real value."""
    if isinstance(node, bool):
        return math.nan
    if isinstance(node, int):
        return float(node)
    if isinstance(node, str):
        return float(values.get(node, math.nan))
    kind, *rest = node
    if kind == "pi":
        return math.pi
    if kind == "E":
        return math.e
    if kind == "e":
        return _real(rest[0] * 10.0 ** rest[1])
    parts = [work(part, values) for part in rest]
    if any(math.isnan(part) for part in parts):
        return math.nan
    try:
        if kind == "+":
            return _real(sum(parts))
        if kind == "*":
            return _real(math.prod(parts))
        if kind == "-":
            return -parts[0]
        if kind == "/":
            return _real(parts[0] / parts[1]) if parts[1] else math.nan
        if kind == "^":
            base, power = parts
            return math.nan if base < 0 and power != int(power) else _real(base ** power)
        if kind in _MANY:
            return (min if kind == "min" else max)(parts)
        return _real(_ONE[kind](parts[0]))
    except (ValueError, OverflowError, ZeroDivisionError, TypeError, KeyError):
        return math.nan


def size(node):
    return 1 + sum(size(part) for part in node[1:]) if isinstance(node, list) else 1


# ---------------------------------------------------------------- The formula as SymPy reads it


def symbol(sp, name, low, high):
    """A symbol, positive or negative where its whole range is, so that SymPy can take roots and logarithms."""
    return sp.Symbol(name, positive=True) if low > 0 else sp.Symbol(name, negative=True) if high < 0 else sp.Symbol(name, real=True)


def exact(sp, node, values):
    """A tree of the small model as an exact SymPy expression."""
    return evaluate(node, values, {
        "num": lambda value: sp.Rational(repr(value)), "pi": lambda: sp.pi, "+": lambda a, b: a + b, "-": lambda a, b: a - b,
        "*": lambda a, b: a * b, "/": lambda a, b: a / b, "**": lambda base, power, _: base ** power, "neg": lambda a: -a,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "abs": sp.Abs, "floor": sp.floor,
        "min": sp.Min, "max": sp.Max})


def _count(e, q):
    """How often q occurs in e."""
    found, stack = 0, [e]
    while stack:
        part = stack.pop()
        found += part == q
        stack.extend(part.args)
    return found


def _peel(sp, e, q, target):
    """Undo e one step at a time until q stands alone. Works where q occurs once. Every root is kept, to be checked."""
    if e == q:
        return [target]
    if e.is_Add or e.is_Mul:
        inside = [part for part in e.args if part.has(q)]
        if len(inside) != 1:
            return []
        rest = e.func(*[part for part in e.args if not part.has(q)])
        return _peel(sp, inside[0], q, target - rest if e.is_Add else target / rest)
    if e.is_Pow:
        base, power = e.args
        if base.has(q) and not power.has(q):
            root = target ** (1 / power)
            even = power.is_Rational and sp.Rational(power).p % 2 == 0
            return [found for one in ([root, -root] if even else [root]) for found in _peel(sp, base, q, one)]
        if power.has(q) and not base.has(q):
            return _peel(sp, power, q, sp.log(target) / sp.log(base))
        return []
    inverse = {sp.exp: lambda t: [sp.log(t)], sp.log: lambda t: [sp.exp(t)], sp.Abs: lambda t: [t, -t],
               sp.sin: lambda t: [sp.asin(t), sp.pi - sp.asin(t)], sp.cos: lambda t: [sp.acos(t), -sp.acos(t)]}.get(e.func)
    return [found for one in inverse(target) for found in _peel(sp, e.args[0], q, one)] if inverse else []


def solved(sp, formula, q, w):
    """Every way SymPy writes q from the result and the other quantities. Exact steps only, never a search."""
    if _count(formula, q) == 1:
        return _peel(sp, formula, q, w)
    top, _ = sp.fraction(sp.together(formula - w))
    try:
        poly = sp.Poly(sp.expand(top), q)
    except sp.PolynomialError:
        return []
    # Up to squares the roots are plain. Beyond, a real root can pass through complex numbers the page cannot follow.
    if not 1 <= poly.degree() <= 2:
        return []
    return list(sp.solve(top, q))


def _close(a, b, width):
    return math.isfinite(a) and abs(a - b) <= 1e-9 * (width + abs(b))


def turned(sp, formula, name, q, w, width, points):
    """The rule written to give one quantity, each way that holds somewhere inside the ranges, checked at every point."""
    kept = []
    for root in solved(sp, formula, q, w):
        try:
            written = tree(sp, root)
        except Unwritable:
            continue
        if written not in kept and any(_close(work(written, point), point[name], width) for point in points):
            kept.append(written)
    return kept


# ---------------------------------------------------------------- An alignment chart


def _stretches(sp, x, low, high):
    """Ways to stretch a scale over its range, each as the stretched value."""
    found = {"plain": x}
    if low > 0 or high < 0:
        found["inverse"] = 1 / x
    if low > 0:
        found["log"] = sp.log(x)
        found["root"] = sp.sqrt(x)
    if low >= 0 or high <= 0:
        found["square"] = x ** 2
    return found


def _values(sp, expr, x, grid):
    """An expression at each point of a grid, or None where it has no real value at one of them."""
    f = sp.lambdify(x, expr, "math")
    try:
        values = np.array([float(f(float(v))) for v in grid])
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return values if np.all(np.isfinite(values)) else None


def _charts(sp, left, right, middle, rule):
    """Every arrangement of three scales in which the points of a true case lie on one line.

    Each value of the middle quantity ties the other two by a straight rule: the right one, stretched, is a times the left
    one, stretched, plus b, where a and b depend only on the middle quantity. Then the left and right scales stand upright
    at the two ends, the middle one lies between them on a curve, and every true case is one straight line.
    """
    (lname, lx, (llow, lhigh)), (rname, rx, (rlow, rhigh)), (mname, mx, (mlow, mhigh)) = left, right, middle
    grid = np.linspace(mlow, mhigh, 41)
    charts = []
    for lway, lstretch in _stretches(sp, lx, llow, lhigh).items():
        for rway, rstretch in _stretches(sp, rx, rlow, rhigh).items():
            target = rstretch.subs(rx, rule)
            slope = sp.cancel(sp.diff(target, lx) / sp.diff(lstretch, lx))
            if slope.has(lx) or slope == 0:
                continue
            offset = sp.cancel(target - slope * lstretch)
            if offset.has(lx):
                continue
            slopes = _values(sp, slope, mx, grid)
            if slopes is None or not (np.all(slopes > 0) or np.all(slopes < 0)):
                continue
            # Any stretch of the two upright scales keeps every true case in line, so six digits are plenty.
            ends = []
            for stretch, x, low, high in ((lstretch, lx, llow, lhigh), (rstretch, rx, rlow, rhigh)):
                at = _values(sp, stretch, x, [low, high])
                ends.append(None if at is None else [sp.Rational(repr(tidy(float(v)))) for v in at])
            if None in ends or ends[0][0] == ends[0][1] or ends[1][0] == ends[1][1]:
                continue
            (l0, l1), (r0, r1) = ends
            # The left scale rises with its quantity, from 0 to 1. The right one spans 0 to 1 and faces whichever way
            # puts the middle scale between the two.
            a1 = 1 / (l1 - l0)
            b1 = -a1 * l0
            a2 = (-1 if float(slopes[0]) * float(a1) > 0 else 1) / abs(r1 - r0)
            b2 = -a2 * (r0 if a2 * (r1 - r0) > 0 else r1)
            k = a2 * slope / a1
            x, y = sp.cancel(1 / (1 - k)), sp.cancel((a2 * offset - k * b1 + b2) / (1 - k))
            xs, ys = _values(sp, x, mx, grid), _values(sp, y, mx, grid)
            if xs is None or ys is None or xs.min() <= 0 or xs.max() >= 1:
                continue
            steps = np.diff(ys)
            rises = bool(a2 * (r1 - r0) > 0)
            charts.append(dict(
                # Rising scales read best, then plain stretches, a middle scale clear of the ends, and one that never folds.
                cost=(0 if rises else 2, _STRETCH.index(lway) + _STRETCH.index(rway),
                      0 if min(xs.min(), 1 - xs.max()) > 0.08 else 1, 0 if np.all(steps > 0) or np.all(steps < 0) else 1),
                order=[lname, mname, rname],
                scales={lname: (sp.Integer(0), a1 * lstretch + b1), mname: (x, y), rname: (sp.Integer(1), a2 * rstretch + b2)}))
    return charts


def in_line(sp, scales, order, rule, result):
    """Whether the three points of every true case are in line: the determinant, written out and simplified to zero."""
    rows = sp.Matrix([[*scales[name], 1] for name in order])
    return sp.simplify(sp.together(rows.det().subs(result, rule))) == 0


def _level(sp, name, x, low, high, result, w, back, reach):
    """One quantity and its result as two scales side by side, each result level with the value that gives it, so every
    true case is one level line. The result rises. None where the rule turned back does not cover the range in one way."""
    ends = [work(back, {result: end}) for end in reach]
    if not all(math.isfinite(end) for end in ends) or ends[0] == ends[1]:
        return None
    grid = np.linspace(*reach, 201)
    values = np.array([work(back, {result: v}) for v in grid])
    if not np.all(np.isfinite(values)) or not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)):
        return None
    try:
        turned = _expression(sp, back, {result: w})
    except (Unwritable, ValueError, TypeError):
        return None
    rises = ends[1] > ends[0]
    height = (x - low) / (high - low) if rises else (high - x) / (high - low)
    return dict(order=[name, result], scales={name: (sp.Integer(0), height), result: (sp.Integer(1), height.subs(x, turned))})


def _expression(sp, node, names):
    """A tree back as an exact SymPy expression, its names replaced as given."""
    if isinstance(node, int):
        return sp.Integer(node)
    if isinstance(node, str):
        if node not in names:
            raise Unwritable(node)
        return names[node]
    kind, *rest = node
    if kind == "pi":
        return sp.pi
    if kind == "E":
        return sp.E
    if kind == "e":
        return sp.Integer(rest[0]) * sp.Integer(10) ** rest[1]
    parts = [_expression(sp, part, names) for part in rest]
    ones = dict(exp=sp.exp, log=sp.log, sqrt=sp.sqrt, sin=sp.sin, cos=sp.cos, tan=sp.tan, asin=sp.asin, acos=sp.acos,
                atan=sp.atan, abs=sp.Abs, floor=sp.floor, ceil=sp.ceiling)
    if kind == "+":
        return sp.Add(*parts)
    if kind == "*":
        return sp.Mul(*parts)
    if kind == "-":
        return -parts[0]
    if kind == "/":
        return parts[0] / parts[1]
    if kind == "^":
        return parts[0] ** parts[1]
    if kind in ("min", "max"):
        return (sp.Min if kind == "min" else sp.Max)(*parts)
    if kind in ones:
        return ones[kind](parts[0])
    raise Unwritable(kind)


def placed(sp, names, syms, ranges, result, w, formula, reach, gives):
    """The scales of an alignment chart for one or two quantities, or None where SymPy finds none."""
    exact_reach = [sp.Rational(repr(end)) for end in reach]
    if len(names) == 1:
        (name,) = names
        low, high = (sp.Rational(repr(end)) for end in ranges[name])
        for back in gives.get(name, []):
            if level := _level(sp, name, syms[name], low, high, result, w, back, reach):
                return level
        return dict(order=[name, result], scales={
            name: (sp.Integer(0), (syms[name] - low) / (high - low)),
            result: (sp.Integer(1), (w - exact_reach[0]) / (exact_reach[1] - exact_reach[0]))})
    if len(names) != 2:
        return None
    charts, (u, v) = [], names
    for middle, other in ((v, u), (u, v)):
        charts += _charts(sp, (other, syms[other], ranges[other]), (result, w, reach), (middle, syms[middle], ranges[middle]), formula)
    # The result may stand in the middle instead, with a quantity at each end.
    for left, right in ((u, v), (v, u)):
        ways = solved(sp, formula, syms[right], w)
        if len(ways) == 1:
            for chart in _charts(sp, (left, syms[left], ranges[left]), (right, syms[right], ranges[right]), (result, w, reach), ways[0]):
                chart["cost"] = (1, *chart["cost"][1:])
                charts.append(chart)
    for chart in sorted(charts, key=lambda chart: chart["cost"]):
        if in_line(sp, chart["scales"], chart["order"], formula, w):
            return chart
    return None


# ---------------------------------------------------------------- The rule as the thread needs it


def _points(m, names, count):
    """Points inside the ranges where the formula applies: the best guess, the corners and even draws."""
    rows = [m.quantities[name] for name in names]
    corners = np.array(np.meshgrid(*[(row["low"], row["high"]) for row in rows])).reshape(len(rows), -1).T
    inside = np.random.default_rng(2027).uniform([row["low"] for row in rows], [row["high"] for row in rows], (count, len(rows)))
    grid = np.concatenate([[[row["best"] for row in rows]], corners, inside])
    values = {name: grid[:, i] for i, name in enumerate(names)} | {name: row["low"] for name, row in m.quantities.items() if name not in names}
    result = np.broadcast_to(m.at(values), len(grid))
    return [{name: float(grid[j, i]) for i, name in enumerate(names)} | {m.result: float(result[j])}
            for j in np.flatnonzero(np.isfinite(result))]


def _outward(value, width, up):
    """Round to six significant digits, away from the middle, so the rounded reach still holds the value."""
    scale = abs(value) or width
    unit = 10.0 ** (math.floor(math.log10(scale)) - 5)
    steps = value / unit
    return tidy((math.ceil(steps) if up else math.floor(steps)) * unit)


def reach(m, names):
    """The lowest and highest result anywhere in the ranges, from a fine grid, rounded outwards to six digits."""
    rows = [m.quantities[name] for name in names]
    count = {1: 4001, 2: 401, 3: 61}.get(len(rows))
    if count:
        axes = np.meshgrid(*[np.linspace(row["low"], row["high"], count) for row in rows], indexing="ij")
        values = {name: axis.ravel() for name, axis in zip(names, axes)}
    else:
        corners = np.array(np.meshgrid(*[(row["low"], row["high"]) for row in rows])).reshape(len(rows), -1)
        values = {name: np.concatenate([np.asarray(m.draws[name]), corners[i]]) for i, name in enumerate(names)}
    values |= {name: row["low"] for name, row in m.quantities.items() if name not in names}
    found = np.asarray(np.broadcast_to(m.at(values), len(next(iter(values.values())))), dtype=float)
    found = found[np.isfinite(found)]
    if not found.size or found.min() == found.max():
        return None
    low, high = float(found.min()), float(found.max())
    return [_outward(low, high - low, False), _outward(high, high - low, True)]


def rule(sp, m):
    """The claim's rule turned every way, where it applies, the reach of the result and the chart's scales. None if
    SymPy cannot write it."""
    names = list(m.free)
    if not names:
        return None
    ranges = {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in names}
    syms = {name: symbol(sp, name, *ranges[name]) for name in names}
    values = {name: syms.get(name, sp.Rational(repr(row["low"]))) for name, row in m.quantities.items()}
    try:
        formula = exact(sp, m.formula, values)
        forward = tree(sp, formula)
        held = [[tree(sp, exact(sp, left, values)), op, tree(sp, exact(sp, right, values))] for left, op, right in m.conditions]
    except (Unwritable, ValueError, TypeError, ZeroDivisionError):
        return None
    points = _points(m, names, 200)
    if not points or not all(_close(work(forward, point), point[m.result], abs(m.scale) or 1.0) for point in points):
        return None
    span = reach(m, names)
    if span is None:
        return None
    w = symbol(sp, m.result, *span)
    gives = {m.result: [forward]}
    for name in names:
        if ways := turned(sp, formula, name, syms[name], w, ranges[name][1] - ranges[name][0], points):
            gives[name] = ways
    found = dict(result=m.result, names=names, gives=gives, reach=span)
    if fixed := {name: row["low"] for name, row in m.quantities.items() if name not in names}:
        found["fixed"] = fixed
    if held:
        found["while"] = held
    if m.occasions > 1:
        found["occasions"] = m.occasions
    chart = placed(sp, names, syms, ranges, m.result, w, formula, span, gives)
    if chart:
        try:
            found["scales"] = {name: [tree(sp, chart["scales"][name][0]), tree(sp, chart["scales"][name][1])] for name in chart["order"]}
            found["order"] = chart["order"]
        except Unwritable:
            found.pop("scales", None)
    return found
