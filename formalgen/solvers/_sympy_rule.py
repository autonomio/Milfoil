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

from ..small_model import evaluate, size as _parts, tidy

SAFE = 2**53 - 1  # The largest whole number the page reads exactly.
NODES = 600  # The most parts one tree may have.
# SymPy's work on a rule is bounded by counts alone, so the same claim always gives the same rule, byte for byte, however
# fast the computer. A claim past a bound gets its rule forward only, without ways back or a chart, or a quantity gets no
# way back, and the thread bends.
PARTS = 300  # The most parts a formula may have.
POWER = 12  # The highest power of a sum: turning a higher one would mean multiplying it out.
LAYERS = 3  # The most abs, sin, cos and even powers around one quantity. Each can double its ways back.
ROOTS = 4  # The most ways back one quantity may have.
# The most terms SymPy may multiply out to turn the rule for one quantity. A root writes the middle coefficient twice and
# the others once, so a top with more terms cannot be written in one tree of NODES parts.
TERMS = NODES // 2
OPERATIONS = 120  # The most operations SymPy cancels or simplifies at once.
# The most terms the top and bottom of a fraction may multiply out to, together, for the chart search to cancel it. The
# operations do not bound a cancel: 1/(a + exp(-0.0306*t)) + … over four rates is 61 operations, its top and bottom 141
# terms, and one cancel of it took 1.2 s, of eight rates 8 s. The largest of the 151 models' cancels had 52 terms.
CANCEL = 100
# The most bits of an exact number SymPy works out from a number to a power. The formula may write 0.99999**1200, of
# 20,400 bits, but a held quantity in the power can make it 0.99999**31536000, of 500 million.
BITS = 1 << 16
CHECKS = 64  # The worlds each way back is checked at: the best guess, up to 32 corners, then draws.
TREES, RULE_PARTS = 24, 4000  # The most trees one rule may have, and the most parts in them together.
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
        "*": lambda a, b: a * b, "/": lambda a, b: a / b, "**": lambda base, exponent, _: power(sp, base, exponent),
        "neg": lambda a: -a, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "abs": sp.Abs,
        "floor": sp.floor, "min": sp.Min, "max": sp.Max})


def power(sp, base, exponent):
    """base to the exponent. Where both are numbers SymPy works the power out exactly: past BITS bits, it is worked out to
    fifteen digits instead, as floating point has it."""
    if base.is_number and exponent.is_Rational:
        bits = max(abs(base.p).bit_length(), base.q.bit_length()) - 1 if base.is_Rational else 64
        if abs(exponent) * bits > BITS:
            return base.evalf(15) ** exponent
    return base ** exponent


def steep(sp, part):
    """Whether part is a power or an exponential whose exponent holds a number with more than POWER in its top, as
    (1 + rate/525600)**(525600*years), 0.99999**(seconds + 1000000), exp(1000000*x) or x**1.000001. Such a part is a power
    past POWER of something with a quantity in it, as (1 + rate/525600)**years is raised to the 525,600th. SymPy's steps
    would work 525601/525600 out to that power, or take x**1.000001 as a polynomial of degree 1,000,001, and either takes
    minutes. A power by a whole number is no such part: what holds it to POWER is read from the formula on its own."""
    if part.is_Pow:
        exponent = part.exp
        if exponent.is_Integer:
            return False
        if exponent.is_Rational:
            return abs(exponent.p) > POWER
    elif isinstance(part, sp.exp):
        (exponent,) = part.args
    else:
        return False
    return any(abs(number.p) > POWER for number in exponent.atoms(sp.Rational))


def _far(sp, part):
    """Whether part is a number SymPy's polynomials take as a power past POWER of e or of a root, as exp(-4741/10000) is
    exp(1/10000) to the 4,741st: a quantity held at 5.5 leaves one in exp(-0.0862*h), and factoring with it takes minutes."""
    if part.free_symbols:
        return False
    exponent = part.args[0] if isinstance(part, sp.exp) else part.exp if part.is_Pow else None
    return exponent is not None and exponent.is_Rational and abs(exponent.p) > POWER


def opaque(sp, e, kinds=None):
    """e with each outermost part of the given kinds that holds a quantity written as one new symbol, and the dict that puts
    them back. By default the kinds are every function, root and power by a quantity, and each number raised far, as
    exp(-4741/10000) is. SymPy's own steps would take an exponential of a sum as one unknown for every term in it, and
    factoring in that many can take minutes: with one symbol each, the steps work on what the formula shows. A quantity's
    name starts with a letter, so no new one meets it."""
    plain = kinds is None
    kinds = kinds or (lambda part: part.is_Function or part.is_Pow and not part.exp.is_Integer)
    found, stack = set(), [e]
    while stack:
        part = stack.pop()
        if part.free_symbols and kinds(part) or plain and _far(sp, part):
            found.add(part)
        else:
            stack.extend(part.args)
    names = {part: sp.Symbol(f"_{i}") for i, part in enumerate(sorted(found, key=sp.default_sort_key))}
    return e.xreplace(names), {name: part for part, name in names.items()}


def tamed(sp, e, step, below=True):
    """A step of SymPy's on e, with each steep part one unknown of its own, so that the step never works one out. A part
    SymPy writes below the line is one over the unknown for what stands below, as exp(-0.173*t) is one over exp(0.173*t)
    and 0.5**(t/5.27) one over 2**(t/5.27): so the step still puts it there, and the claim can come down to what is left.
    With below False, each steep part is one unknown as it stands."""
    plain, back = opaque(sp, e, lambda part: steep(sp, part))
    inverted = {}
    for name, part in back.items() if below else ():
        top, bottom = part.as_numer_denom()
        if top == 1 and bottom != 1:
            inverted[name], back[name] = 1 / name, bottom
    return step(plain.xreplace(inverted)).xreplace(back)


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


def _degree(e, q):
    """Bounds on the degree in q of e's top and bottom once e is one fraction, read from the tree without multiplying
    anything out. None where q is inside a function, a root or an exponent, so that e is no ratio of polynomials in q."""
    if not e.has(q):
        return 0, 0
    if e == q:
        return 1, 0
    if e.is_Add or e.is_Mul:
        parts = [_degree(part, q) for part in e.args]
        if None in parts:
            return None
        bottom = sum(b for _, b in parts)
        return (max(t + bottom - b for t, b in parts) if e.is_Add else sum(t for t, _ in parts)), bottom
    if e.is_Pow and e.exp.is_Integer:
        inner = _degree(e.base, q)
        if inner is None:
            return None
        n = int(e.exp)
        return (abs(n) * inner[0], abs(n) * inner[1]) if n > 0 else (abs(n) * inner[1], abs(n) * inner[0])
    return None


def _terms(e):
    """Bounds on the terms in e's top and bottom once e is one fraction and multiplied out, read from the tree. A function
    or a root stays one term, but multiplying out works inside it too, so it counts as many as its longest part. A root of
    a power is multiplied out as the power times a root: x**(23/2) as x**11 times the root of x."""
    if e.is_Add or e.is_Mul:
        parts = [_terms(part) for part in e.args]
        bottom = min(math.prod(b for _, b in parts), SAFE)
        top = math.prod(t for t, _ in parts) if e.is_Mul else sum(t * (bottom // b) for t, b in parts)
        return min(top, SAFE), bottom
    if e.is_Pow and e.exp.is_Rational:
        n, base = abs(int(e.exp)), _terms(e.base)
        # A sum of k terms to the n has at most as many terms as there are ways to pick n of them, repeats allowed.
        t, b = (1 if k == 1 else SAFE if n > 64 else min(math.comb(k + n - 1, n), SAFE) for k in base)
        t, b = (t, b) if e.exp > 0 else (b, t)
        return (t, b) if e.exp.is_Integer else (max(t, *base), b)
    if (e.is_Function or e.is_Pow) and e.args:
        return min(max(max(_terms(part)) for part in e.args), SAFE), 1
    return 1, 1


def solved(sp, formula, q, w, multiply=True):
    """Every way SymPy writes q from the result and the other quantities, at most ROOTS of them. Exact steps only, never a
    search, and nothing multiplied out past the bounds. Without multiply, only where q occurs once and the formula can be
    undone step by step."""
    if _count(formula, q) == 1:
        found = _peel(sp, formula, q, w)
        return found if len(found) <= ROOTS else []
    if not multiply:
        return []
    # Read from the tree first: up to squares the roots are plain. Beyond, a real root can pass through complex numbers the
    # page cannot follow.
    degree = _degree(formula - w, q)
    if degree is None or degree[0] > 2 or _terms(formula - w)[0] > TERMS:
        return []
    # q is in no steep part, since its degree is read, so each can stand as one unknown while SymPy multiplies out.
    top, _ = sp.fraction(tamed(sp, formula - w, sp.together))
    plain, back = opaque(sp, top, lambda part: steep(sp, part))
    try:
        poly = sp.Poly(sp.expand(plain), q)
    except sp.PolynomialError:
        return []
    # The roots written out as they are, without SymPy's search for a simpler form.
    if poly.degree() == 1:
        b, c = poly.all_coeffs()
        return [(-c / b).xreplace(back)]
    if poly.degree() == 2:
        a, b, c = poly.all_coeffs()
        root = sp.sqrt(b**2 - 4 * a * c)
        return [((-b - root) / (2 * a)).xreplace(back), ((-b + root) / (2 * a)).xreplace(back)]
    return []


def _close(a, b, width):
    return math.isfinite(a) and abs(a - b) <= 1e-9 * (width + abs(b))


def turned(sp, formula, name, q, w, width, points, multiply=True, corners=frozenset()):
    """The rule written to give one quantity, each way that holds at one of the points at least. The way that holds at the
    first point, the best guess, comes first. At a corner, given by its place among the points, two roots can meet, as a
    double root does, or acos(1), or 0**(1/n): a way that holds only at corners is kept only where it gives at one of
    them a value no other root gives, so that it adds a value somewhere."""
    roots = []
    for root in solved(sp, formula, q, w, multiply):
        try:
            written = tree(sp, root)
        except Unwritable:
            continue
        if written not in roots:
            roots.append(written)
    kept = []
    for way in roots:
        holds = [j for j, point in enumerate(points) if _close(work(way, point), point[name], width)]
        if holds and set(holds) <= corners:
            holds = [j for j in holds
                     if not any(_close(work(other, points[j]), work(way, points[j]), width) for other in roots if other != way)]
        if holds:
            kept.append(way)
    first = [way for way in kept if points and _close(work(way, points[0]), points[0][name], width)][:1]
    return first + [way for way in kept if way not in first]


def _spent(ways, trees, parts):
    """The ways each quantity keeps within the rule's budget of trees and parts: one way for every quantity first, in
    order, and only then a second way, and so on."""
    kept = {name: [] for name in ways}
    for rank in range(ROOTS):
        for name, found in ways.items():
            if rank < len(found) and trees and size(found[rank]) <= parts:
                kept[name].append(found[rank])
                trees, parts = trees - 1, parts - size(found[rank])
    return {name: found for name, found in kept.items() if found}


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


def _most(e):
    """At most how many terms e multiplies out to, from its shape alone: a sum adds its parts' terms, a product multiplies
    them, and a whole power n of k terms gives at most n + k - 1 choose k - 1. Past a power of 64, of two terms or more,
    it is not said: inf."""
    if e.is_Add:
        return sum(_most(part) for part in e.args)
    if e.is_Mul:
        return math.prod(_most(part) for part in e.args)
    if e.is_Pow and e.exp.is_Integer and e.exp > 0:
        k = _most(e.base)
        return 1 if k == 1 else math.inf if e.exp > 64 or k == math.inf else math.comb(int(e.exp) + k - 1, k - 1)
    return 1


def _cancelled(sp, e):
    """e as one cancelled fraction, or None where it has more operations than SymPy cancels at once, or its top and bottom
    multiply out to more than CANCEL terms. Each function, root and power by a quantity is one unknown of its own, as in
    sympy.py's own _cancelled: SymPy would otherwise take 2**(t/127) to the 10th for 0.5**(t/12.7), and a cancel of three
    such fractions took 23 s. The terms are counted from the shape first, and multiplied out only where that says more
    than CANCEL, as it says of some powers that come to far fewer; past four times that, they are not multiplied out,
    for multiplying out takes as long as the cancel: of the 151 models' cancels, the shape said at most 384."""
    if sp.count_ops(e) > OPERATIONS:
        return None
    # A log of a power by a quantity is written out first, as SymPy's cancel would write it, so that what it leaves
    # cancels: log((1 + r/12)**(12*t)) - 12*t*log(1 + r/12) is 0.
    plain, back = opaque(sp, sp.expand_log(e))
    top, bottom = sp.fraction(sp.together(plain))
    most = _most(top) + _most(bottom)
    if most > CANCEL:
        if most > 4 * CANCEL:
            return None
        names = sorted(plain.free_symbols, key=sp.default_sort_key)
        try:
            if len(sp.Poly(top, *names).terms()) + len(sp.Poly(bottom, *names).terms()) > CANCEL:
                return None
        except sp.PolynomialError:
            return None
    return sp.cancel(plain).xreplace(back)


def _strict(values):
    """Whether values rise all the way or fall all the way."""
    steps = np.diff(values)
    return bool(np.all(steps > 0) or np.all(steps < 0))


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
            slope = _cancelled(sp, sp.diff(target, lx) / sp.diff(lstretch, lx))
            if slope is None or slope.has(lx) or slope == 0:
                continue
            offset = _cancelled(sp, target - slope * lstretch)
            if offset is None or offset.has(lx):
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
            x, y = _cancelled(sp, 1 / (1 - k)), _cancelled(sp, (a2 * offset - k * b1 + b2) / (1 - k))
            if x is None or y is None:
                continue
            xs, ys = _values(sp, x, mx, grid), _values(sp, y, mx, grid)
            if xs is None or ys is None or xs.min() <= 0 or xs.max() >= 1:
                continue
            # A middle scale that comes back on itself puts two of its values in one place: a reader could not tell them
            # apart, nor drag to one of them.
            if not (_strict(xs) or _strict(ys)):
                continue
            rises = bool(a2 * (r1 - r0) > 0)
            charts.append(dict(
                # Rising scales read best, then plain stretches, then a middle scale clear of the ends.
                cost=(0 if rises else 2, _STRETCH.index(lway) + _STRETCH.index(rway), 0 if min(xs.min(), 1 - xs.max()) > 0.08 else 1),
                order=[lname, mname, rname],
                scales={lname: (sp.Integer(0), a1 * lstretch + b1), mname: (x, y), rname: (sp.Integer(1), a2 * rstretch + b2)}))
    return charts


def in_line(sp, scales, order, rule, result):
    """Whether the three points of every true case are in line: the determinant, written out and simplified to zero. One
    with more operations than SymPy simplifies at once is not shown to be zero. Logs are first written out, as
    log(b**e) = e*log(b) where b is positive, and each is taken as one unknown, so that the determinant cancels exactly.
    One with a log left over is not simplified: simplify would write c*log(x) as log(x**c), and for the long numbers of a
    chart's scales work out such a power as (1 + rate/12)**600000000. Each steep part is one unknown as well."""
    (x0, y0), (x1, y1), (x2, y2) = (scales[name] for name in order)
    determinant = (x0 * (y1 - y2) - y0 * (x1 - x2) + x1 * y2 - x2 * y1).subs(result, rule)
    if sp.count_ops(determinant) > OPERATIONS:
        return False
    written = sp.expand_log(determinant, deep=True)
    if tamed(sp, written.xreplace({log: sp.Dummy() for log in written.atoms(sp.log)}), lambda e: sp.cancel(sp.together(e))) == 0:
        return True
    return not written.has(sp.log) and tamed(sp, determinant, lambda e: sp.simplify(sp.together(e))) == 0


def _level(sp, name, x, low, high, result, w, back, reach):
    """One quantity and its result as two scales side by side, each result level with the value that gives it, so every
    true case is one level line. The result rises. None where the rule turned back does not cover the range in one way."""
    ends = [work(back, {result: end}) for end in reach]
    if not all(math.isfinite(end) for end in ends) or ends[0] == ends[1]:
        return None
    # It must give back the whole range, so that every value has a level. A rule for one branch covers only part of it.
    width = float(high - low)
    if abs(min(ends) - float(low)) > 1e-3 * width or abs(max(ends) - float(high)) > 1e-3 * width:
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
        return power(sp, *parts)
    if kind in ("min", "max"):
        return (sp.Min if kind == "min" else sp.Max)(*parts)
    if kind in ones:
        return ones[kind](parts[0])
    raise Unwritable(kind)


def placed(sp, names, syms, ranges, result, w, formula, reach, gives):
    """The scales of an alignment chart for one or two quantities, or None where SymPy finds none. With one quantity the
    chart puts each result level with the value that gives it. Without one, the page's own upright scales show the same."""
    if len(names) == 1:
        (name,) = names
        low, high = (sp.Rational(repr(end)) for end in ranges[name])
        for back in gives.get(name, []):
            if level := _level(sp, name, syms[name], low, high, result, w, back, reach):
                return level
        return None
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
    """Points inside the ranges where the formula applies: the best guess, up to 32 corners, even draws, and the other
    corners where there are at most 64 in all. So the first CHECKS hold the best guess and the corners as well as draws."""
    rows = [m.quantities[name] for name in names]
    corners = np.array(np.meshgrid(*[(row["low"], row["high"]) for row in rows])).reshape(len(rows), -1).T
    corners = corners[:64 if len(rows) <= 6 else 0]
    inside = np.random.default_rng(2027).uniform([row["low"] for row in rows], [row["high"] for row in rows], (count, len(rows)))
    grid = np.concatenate([[[row["best"] for row in rows]], corners[:32], inside, corners[32:]])
    values = {name: grid[:, i] for i, name in enumerate(names)} | {name: row["low"] for name, row in m.quantities.items() if name not in names}
    result = np.broadcast_to(m.at(values), len(grid))
    return [{name: float(grid[j, i]) for i, name in enumerate(names)} | {m.result: float(result[j])}
            for j in np.flatnonzero(np.isfinite(result))]


def _outward(value, width, up):
    """Round away from the middle, to six significant digits of the value or of the width, whichever is larger, so the
    rounded reach still holds the value. So a result next to zero, which one computer may give as zero and another as a
    speck, rounds with the width. The last bits, in which computers may differ, are rounded away first, so every computer
    rounds the same way."""
    scale = max(abs(value), tidy(width))
    unit = 10.0 ** (math.floor(math.log10(scale)) - 5)
    steps = round(value / unit, 6)
    return tidy((math.ceil(steps) if up else math.floor(steps)) * unit)


def _results(m, values, count):
    """The result at each of count worlds, NaN where the formula does not apply."""
    return np.asarray(np.broadcast_to(m.at(values), count), dtype=float)


def _extreme(found, sign):
    """Where the lowest (sign 1) or highest (sign -1) finite result is, or None."""
    known = np.flatnonzero(np.isfinite(found))
    return int(known[np.argmin(sign * found[known])]) if known.size else None


def _along(m, names, held, point, value, sign, passes=3, count=61):
    """Move a world one quantity at a time to the lowest (sign 1) or highest (sign -1) result along that quantity's range,
    a fixed number of times over."""
    for _ in range(passes):
        for name in names:
            row = m.quantities[name]
            grid = np.linspace(row["low"], row["high"], count)
            found = _results(m, point | held | {name: grid}, count)
            j = _extreme(found, sign)
            if j is not None and sign * found[j] < sign * value:
                point, value = point | {name: float(grid[j])}, float(found[j])
    return point, value


def _finer(m, names, held, point, value, sign, steps, passes=4, count=21):
    """Move a world to a lower (sign 1) or higher (sign -1) result one quantity at a time, in a window around where it
    stands that narrows tenfold each pass, a fixed number of times: so a lowest or highest result at a kink between the
    grid's points is reached."""
    for k in range(passes):
        for name in names:
            row, half = m.quantities[name], steps[name] / 10**k
            grid = np.clip(np.linspace(point[name] - half, point[name] + half, count), row["low"], row["high"])
            found = _results(m, point | held | {name: grid}, count)
            j = _extreme(found, sign)
            if j is not None and sign * found[j] < sign * value:
                point, value = point | {name: float(grid[j])}, float(found[j])
    return value


def reach(m, names):
    """The lowest and highest result in the ranges, rounded outwards to six digits. For up to three quantities, from a fine
    grid. For more, from the draws and the corners, each end then moved along one quantity's range at a time, a fixed
    number of times over, so that a top or bottom between the corners is reached. Either way, each end is then looked for
    in ever finer windows around where it was found."""
    rows = [m.quantities[name] for name in names]
    held = {name: row["low"] for name, row in m.quantities.items() if name not in names}
    count = {1: 4001, 2: 401, 3: 61}.get(len(rows))
    if count:
        axes = np.meshgrid(*[np.linspace(row["low"], row["high"], count) for row in rows], indexing="ij")
        values = {name: axis.ravel() for name, axis in zip(names, axes)}
    else:
        corners = np.array(np.meshgrid(*[(row["low"], row["high"]) for row in rows])).reshape(len(rows), -1)
        values = {name: np.concatenate([np.asarray(m.draws[name]), corners[i]]) for i, name in enumerate(names)}
    found = _results(m, values | held, len(values[names[0]]))
    steps = {name: (row["high"] - row["low"]) / ((count or 61) - 1) for name, row in zip(names, rows)}
    ends = []
    for sign in (1, -1):
        j = _extreme(found, sign)
        if j is None:
            return None
        point, value = {name: float(values[name][j]) for name in names}, float(found[j])
        if not count:
            point, value = _along(m, names, held, point, value, sign)
        ends.append(_finer(m, names, held, point, value, sign, steps))
    low, high = ends
    if low == high:
        return None
    return [_outward(low, high - low, False), _outward(high, high - low, True)]


def _bounded(m):
    """Whether SymPy may work on the formula at all: at most PARTS parts, the conditions included, and at most LAYERS abs,
    sin, cos and even powers around any one quantity. Read from the small model's own tree, before any symbolic step."""
    free = set(m.free)
    if _parts(m.formula) + sum(_parts(left) + _parts(right) for left, _, right in m.conditions) > PARTS:
        return False
    stack = [(m.formula, 0)]
    while stack:
        (kind, *rest), layers = stack.pop()
        if kind == "name":
            if rest[0] in free and layers > LAYERS:
                return False
        elif kind == "**":
            base, power = rest
            even = power[0] == "num" and float(power[1]).is_integer() and int(power[1]) % 2 == 0
            stack += [(base, layers + even), (power, layers)]
        else:
            stack += [(part, layers + (kind in ("abs", "sin", "cos"))) for part in rest if isinstance(part, tuple)]
    return True


def _high_power(sp, formula):
    """Whether the formula raises a sum with a quantity in it to a power above POWER."""
    return any(part.is_Pow and part.exp.is_Number and abs(part.exp) > POWER and part.base.free_symbols
               and any(inner.is_Add for inner in sp.preorder_traversal(part.base)) for part in sp.preorder_traversal(formula))


def rule(sp, m):
    """The claim's rule turned every way, where it applies, the reach of the result and the chart's scales. Past a bound,
    the rule forward only, as the formula has it: SymPy takes no step that multiplies out, and turns no quantity, unless
    the formula only raises a sum to a high power and the quantity occurs once. None if SymPy cannot write it."""
    names = list(m.free)
    if not names:
        return None
    bounded = _bounded(m)
    ranges = {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in names}
    syms = {name: symbol(sp, name, *ranges[name]) for name in names}
    values = {name: syms.get(name, sp.Rational(repr(row["low"]))) for name, row in m.quantities.items()}
    try:
        formula = exact(sp, m.formula, values)
        within = bounded and not _high_power(sp, formula)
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
    if bounded:  # Past the parts or the layers, not even a step that undoes the formula: each can double its ways back.
        checked = points[:CHECKS]
        corners = frozenset(j for j, point in enumerate(checked) if all(point[name] in ranges[name] for name in names))
        ways = {name: turned(sp, formula, name, syms[name], w, ranges[name][1] - ranges[name][0], checked, within, corners)
                for name in names}
        gives |= _spent(ways, TREES - 1, RULE_PARTS - size(forward))
    found = dict(result=m.result, names=names, gives=gives, reach=span)
    if fixed := {name: row["low"] for name, row in m.quantities.items() if name not in names}:
        found["fixed"] = fixed
    if held:
        found["while"] = held
    if m.occasions > 1:
        found["occasions"] = m.occasions
    chart = placed(sp, names, syms, ranges, m.result, w, formula, span, gives) if within else None
    if chart:
        try:
            found["scales"] = {name: [tree(sp, chart["scales"][name][0]), tree(sp, chart["scales"][name][1])] for name in chart["order"]}
            found["order"] = chart["order"]
        except Unwritable:
            found.pop("scales", None)
    return found
