"""SymPy asks what the answer is made of. It brings back the law in one line, what drops out of it, the exact point where
it tips and what one step more of each quantity costs. Code beside the model writes down what the field knows, and SymPy
works the law out from it. The shared formula then stands beside it as the common check."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
import json
import math
import operator

import numpy as np

from ..small_model import DRAWS, Model, evaluate, label, names, sentence, show
from ..solver_minimums import _Unreadable, _listed, _solver, _start, _tidied
from . import Card, Code
from . import _sympy_rule as R
from ._sympy_rule import rule as _rule
from ._sympy_code import ATOMS, FORMAT, KEYS, PARTS, WORDS, checked, heavy, numbers as _written_numbers, opaque, said, simplified, termwise
from ._sympy_code import work as _work

RULE_BYTES = 64 << 10  # The most the thread's rule may add to details.shows, well inside its 256 KB.
SHOWS = 64 << 10  # The most details.shows may hold in all, rule and form together, as json.dumps measures it.
REACH = 10**4  # The highest power by a quantity SymPy works out over the ranges, in a twentieth of a second.


def _breaks(sp, m, name):
    """Where a ratio of polynomials meets the limit or has no value. Exact, so a narrow gap is not missed."""
    t = sp.Symbol("t")

    def poly(value):
        return sp.Poly(sp.Rational(repr(value)), t, domain="QQ")

    def keep(top, bottom):
        if max(top.degree(), bottom.degree()) > 12 or bottom.is_zero or any(
                max(abs(c.p), c.q).bit_length() > 4000 for part in (top, bottom) for c in part.coeffs()):
            raise _Unreadable
        return top, bottom

    def power(base, _, exponent):
        if exponent[0] != "num" or type(exponent[1]) is not int or abs(exponent[1]) > 12:
            raise _Unreadable
        result = (poly(1), poly(1))
        for _ in range(abs(exponent[1])):
            result = keep(result[0] * base[0], result[1] * base[1])
        return result if exponent[1] >= 0 else keep(result[1], result[0])

    def no(*_):
        raise _Unreadable

    ops = dict.fromkeys(("pi", "exp", "log", "sqrt", "sin", "cos", "abs", "floor", "min", "max"), no) | {
        "num": lambda value: (poly(value), poly(1)), "neg": lambda a: (-a[0], a[1]), "**": power,
        "+": lambda a, b: keep(a[0] * b[1] + b[0] * a[1], a[1] * b[1]),
        "-": lambda a, b: keep(a[0] * b[1] - b[0] * a[1], a[1] * b[1]),
        "*": lambda a, b: keep(a[0] * b[0], a[1] * b[1]), "/": lambda a, b: keep(a[0] * b[1], a[1] * b[0]),
    }
    values = {key: (poly(value), poly(1)) for key, value in m.best().items()} | {name: (sp.Poly(t, t, domain="QQ"), poly(1))}
    try:
        top, bottom = evaluate(m.formula, values, ops)
    except _Unreadable:
        return None
    low, high = (sp.Rational(repr(m.quantities[name][end])) for end in ("low", "high"))
    return [float((a + b) / 2) for curve in (top - bottom * poly(m.limit), bottom) if curve.degree() > 0
            for (a, b), _ in curve.intervals(eps=(high - low) / 10**10, inf=low, sup=high)]


def _flips(sp, m, name):
    """Where the claim turns from true to false along one range."""
    grid, result = m.sweep(name)
    best, truth, known = m.best(), m.holds(result), np.isfinite(result)
    found = []
    for i in np.flatnonzero(known[:-1] & known[1:] & (truth[:-1] != truth[1:])):
        low, high = grid[i], grid[i + 1]
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if m.holds(m.at({**best, name: middle})) == truth[i] else (low, middle)
        found.append(float(low + high) / 2)
    exact = _breaks(sp, m, name)
    width, flips = grid[-1] - grid[0], []
    for place in sorted(found + (exact or [])):
        if flips and place - flips[-1] < 1e-6 * width:
            continue
        sides = [float(m.at({**best, name: place + side * 1e-7 * width})) for side in (-1, 1)]
        if grid[0] < place < grid[-1] and np.isfinite(sides).all() and m.holds(sides[0]) != m.holds(sides[1]):
            flips.append(place)
    return flips, exact is not None


def _written(sp, m):
    """The formula as SymPy arranges it, with long fractions as decimals."""
    values = {name: sp.Symbol(name, real=True) for name in m.quantities}
    formula = evaluate(m.formula, values, {
        "num": lambda value: sp.Rational(repr(value)), "pi": lambda: sp.pi, "+": operator.add, "-": operator.sub,
        "*": operator.mul, "/": operator.truediv, "**": lambda base, exponent, _: R.power(sp, base, exponent), "neg": operator.neg,
        "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
        "abs": lambda a: sp.Abs(a, evaluate=False), "floor": lambda a: sp.floor(a, evaluate=False),
        "min": lambda a, b: sp.Min(a, b, evaluate=False), "max": lambda a, b: sp.Max(a, b, evaluate=False),
    })
    decimals = {part: sp.Float(part, 6) for part in formula.atoms(sp.Rational) if part.q > 12}
    return sp.sstr(formula.xreplace(decimals), full_prec=False)


def _thread_rule(sp, m):
    """The claim's rule for its thread, within its budget: whole, else without the chart's scales and the turned forms,
    else none. The thread is extra: whatever happens while SymPy writes it, SymPy's own finding stands."""
    try:
        found = _rule(sp, m)
    except Exception:
        return None
    if found is None or len(json.dumps(found)) <= RULE_BYTES:
        return found
    forward = _forward(found)
    return forward if len(json.dumps(forward)) <= RULE_BYTES else None


def _forward(found):
    """The rule without the chart's scales and the turned forms. It still gives the result in any world."""
    forward = {key: value for key, value in found.items() if key not in ("scales", "order")}
    forward["gives"] = {found["result"]: found["gives"][found["result"]]}
    return forward


# ---------------------------------------------------------------- What it comes down to

_FLIPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
_WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}
# Numbers that give a law its shape, such as a square or a half, and the plainest changes of unit. Any other number the
# formula holds fixed is something it takes as given.
_SHAPE = {0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 0.5, -0.5}
_UNITS = {60.0, 3600.0, 24.0, 7.0, 12.0, 52.0, 365.0, 100.0, 1000.0, 1e6, 0.01, 0.001, 86400.0, 1440.0, 8760.0, 168.0, 3.6,
          31536000.0, 180.0}
# Powers that give a law its shape wherever they stand: a square, a cube, a fourth power, a root, a cube root, a fourth
# root, a root's cube, two thirds and three quarters, and their inverses. Any other power is a count the law takes as
# given, as the 360 months of a mortgage.
_POWERS = (0.0, 1.0, 2.0, 3.0, 4.0, 0.5, 1 / 3, 0.25, 1.5, 2 / 3, 0.75)
_COUNTS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def _exact(sp, m):
    """The formula exactly, over symbols that know the sign of their range. Held quantities are numbers."""
    syms = {name: R.symbol(sp, name, m.quantities[name]["low"], m.quantities[name]["high"]) for name in m.free}
    values = {name: syms.get(name, sp.Rational(repr(row["low"]))) for name, row in m.quantities.items()}
    return R.exact(sp, m.formula, values), syms, values


def _named(sp, m):
    """The formula exactly, with every quantity by its name, held ones too: the law keeps the reader's words."""
    try:
        return R.exact(sp, m.formula, {name: R.symbol(sp, name, row["low"], row["high"]) for name, row in m.quantities.items()})
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _law(sp, formula, written):
    """The law in one line: the formula as SymPy writes it most simply, with roots of numbers worked out, or as it came
    where that is no shorter, or where simplifying it would go past what SymPy may do."""
    forms = [written]
    if formula is None:
        return written
    try:
        if heavy(sp, formula, 200):
            pass
        elif formula.is_rational_function(*formula.free_symbols):
            forms.append(said(sp, sp.factor(sp.cancel(formula))))
        else:
            forms.append(said(sp, termwise(sp, formula)))
            if sp.count_ops(formula) <= 60:
                forms.append(said(sp, simplified(sp, formula)))
        numeric = formula.xreplace({part: part.evalf(6) for part in formula.atoms(sp.Pow) if part.is_number and not part.is_Rational})
        if numeric != formula:
            forms.append(said(sp, numeric))
    except (sp.PolynomialError, TypeError, ValueError):
        pass
    return min(forms, key=len)


def _cancelled(sp, formula):
    """The formula with what cancels taken out, so that a length on the top and the bottom is seen to drop out. Each
    function and root is one unknown of its own, and there are at most ATOMS of them."""
    try:
        plain, back = opaque(sp, formula)
        return formula if heavy(sp, formula, 300) or len(back) > ATOMS else sp.cancel(plain).xreplace(back)
    except (sp.PolynomialError, TypeError, ValueError, NotImplementedError):
        return formula


def _sign(sp, part, m, syms):
    """1 or -1 where a part keeps one sign over the whole ranges, proved with interval arithmetic. 0 where it may not. Every
    range goes in at once: one at a time, SymPy would have to compare bounds that still hold the other quantities, and
    that can take minutes."""
    if not part.free_symbols:
        return int(sp.sign(part)) if part.is_real and part != 0 else 0
    if sp.count_ops(part) > 80:
        return 0
    if part.is_positive or part.is_negative:  # Each symbol knows the sign of its range.
        return 1 if part.is_positive else -1
    try:
        ranges = {syms[name]: sp.AccumBounds(*(sp.Rational(repr(m.quantities[name][end])) for end in ("low", "high")))
                  for name in m.free if syms[name] in part.free_symbols}
        # Interval arithmetic works with exact numbers, and a power by a quantity can make numbers of millions of digits:
        # (1 + rate/8760)**(8760*years) over 30 years takes it half a minute. Past REACH, such a part keeps no sign proved.
        # Nor does a steep one within it: (1 + r/525600)**(1.234567*t) raises the ends of r's range to 1234567/1000000, a
        # root SymPy works out through numbers of millions of digits, for a minute. Nor does an exponential of a log, a
        # power in disguise: with the ranges in, SymPy writes exp(c*log(b)) as b**c and works it out, as it does
        # exp(525600*30*log(52560001/52560000)), a power of 15,768,000.
        if any(power.args[0].has(sp.log) for power in part.atoms(sp.exp)):
            return 0
        for power in part.atoms(sp.Pow):
            if power.exp.free_symbols:
                if any(inner.exp.free_symbols for inner in power.exp.atoms(sp.Pow)) or R.steep(sp, power):
                    return 0
                reach = power.exp.xreplace(ranges)
                if max(abs(end) for end in ((reach.min, reach.max) if isinstance(reach, sp.AccumBounds) else (reach,))) > REACH:
                    return 0
        bounds = part.xreplace(ranges)
        low, high = (bounds.min, bounds.max) if isinstance(bounds, sp.AccumBounds) else (bounds, bounds)
        return 1 if low.is_positive else -1 if high.is_negative else 0
    except (TypeError, ValueError, AttributeError, NotImplementedError, ZeroDivisionError):
        return 0


def _plain(sp, side):
    """One side as short as SymPy writes it, with long fractions as decimals."""
    plain, back = opaque(sp, side)
    if side.free_symbols and not heavy(sp, side) and len(back) <= ATOMS:
        factored = sp.factor(plain).xreplace(back)
        side = factored if len(said(sp, factored)) < len(said(sp, side)) else side
    decimals = {part: sp.Float(part, 6) for part in side.atoms(sp.Rational) if _long(part)}
    return said(sp, side.xreplace(decimals))


def _long(number):
    """Whether a fraction is written as a decimal: 22/7 stays as it is, 37.9846153... does not."""
    return number.q > 1000 or abs(number.p) > 10**6


def _bound(sp, number, op):
    """A number alone on its side of an inequality, as the sentence writes it: exact where it is short, else six
    significant digits rounded toward where the claim holds, and the inequality then takes in its own bound. So every
    value it names holds: a product of at least 37.9847 where the claim needs more than 37.98461538."""
    if not number.is_Rational or not _long(number):
        return number, op
    up = op in (">", ">=")
    scale = sp.Rational(10) ** (math.floor(math.log10(abs(float(number)))) - 5)
    rounded = (sp.ceiling if up else sp.floor)(number / scale) * scale
    return (number, op) if rounded == number else (sp.Float(rounded, 6), ">=" if up else "<=")


def _sides(sp, core, op, first):
    """An inequality as a reader writes it, with no minus signs where it can: what adds on one side, what takes away on the
    other, the quantity that moves the answer most on the left, and a number alone on its side."""
    expanded = core if heavy(sp, core) else R.tamed(sp, core, sp.expand)
    terms = sp.Add.make_args(expanded) if len(sp.Add.make_args(expanded)) <= 6 else (core,)
    left = sp.Add(*[t for t in terms if t.as_coeff_Mul()[0] > 0])
    right = -sp.Add(*[t for t in terms if t.as_coeff_Mul()[0] < 0])
    if left == 0 or first in right.free_symbols and first not in left.free_symbols:
        left, right, op = right, left, _FLIPPED[op]
    coeff, rest = left.as_coeff_Mul()
    if not right.free_symbols and left.is_Mul and coeff > 0 and coeff != 1:
        left, right = rest, right / coeff
    if not right.free_symbols:
        right, op = _bound(sp, right, op)
    bound = _plain(sp, right)
    lone = (left.name, op, bound) if left.is_Symbol and not right.free_symbols else None
    return f"{_plain(sp, left)} {op} {bound}", bool(left.free_symbols and right.free_symbols), lone


def _core(sp, m, formula, syms, first):
    """What the claim comes down to: the limit moved over, and every factor that keeps one sign over the whole ranges taken
    out. Those factors change how big the result is, never whether the claim holds, so what is only in them drops out.
    A root is also squared away where both sides are positive, since that keeps their order, and the shorter of the two is
    kept: sqrt(2)*sqrt(drop_height) < 2*sqrt(gravity) comes down to drop_height < 2*gravity. So are steep parts taken
    both below the line and as they stand: below the line, dose*exp(-0.173*t) < 5 comes down to 5*exp(173*t/1000) > dose,
    but L/(1 + exp(-0.173*(t - t0))) < 80 would be multiplied through by the exponential, where as it stands it comes
    down to 80*exp(173*t0/1000 - 173*t/1000) + 80 > L."""
    if len(m.free) < 2 or m.occasions > 1 or heavy(sp, formula, 300):
        return None
    limit = sp.Rational(repr(m.limit))
    found = _cored(sp, m, formula, limit, syms, first)
    kept = _cored(sp, m, formula, limit, syms, first, inverted=False)
    if kept is not None and (found is None or len(kept["text"]) < len(found["text"])):
        found = kept
    rooted = any(power.exp.is_Rational and not power.exp.is_Integer for power in formula.atoms(sp.Pow))
    if limit > 0 and rooted and not heavy(sp, formula**2, 300) and _sign(sp, formula, m, syms) == 1:
        squared = _cored(sp, m, R.tamed(sp, formula**2, sp.expand), limit**2, syms, first, squared=True)
        if squared is not None and (found is None or len(squared["text"]) < len(found["text"])):
            found = squared
    return found


def _factors(sp, part):
    """A part's coefficient and its factors with their powers. SymPy factors with each function and root as one unknown
    of its own, where there are at most ATOMS of them. Past that, a part keeps the factors it is written with, and only
    those that are polynomials in the quantities are factored further."""
    plain, back = opaque(sp, part)
    if len(back) <= ATOMS:
        coeff, factors = sp.factor_list(plain)
        return coeff, [(factor.xreplace(back), power) for factor, power in factors]
    coeff, rest = part.as_coeff_Mul()
    found = []
    for factor in sp.Mul.make_args(rest):
        base, power = (factor.base, int(factor.exp)) if factor.is_Pow and factor.exp.is_Integer and factor.exp > 0 else (factor, 1)
        if base.is_polynomial(*base.free_symbols):
            inner, pieces = sp.factor_list(base)
            coeff *= inner**power
            found += [(piece, times * power) for piece, times in pieces]
        else:
            found.append((base, power))
    return coeff, found


def _cored(sp, m, formula, limit, syms, first, squared=False, inverted=True):
    try:
        top, bottom = sp.fraction(R.tamed(sp, formula - limit, sp.together, inverted))
        sign, kept, gone, taken = 1, [], set(), 0
        for part, below in ((top, False), (bottom, True)):
            coeff, factors = _factors(sp, part)
            sign *= 1 if coeff > 0 else -1
            for factor, power in factors:
                signed = _sign(sp, factor, m, syms)
                if signed:
                    sign *= signed ** power
                    gone |= factor.free_symbols
                    taken += bool(factor.free_symbols)
                elif below or power % 2 == 0:
                    return None
                else:
                    kept.append(factor)
    except (sp.PolynomialError, TypeError, ValueError, NotImplementedError):
        return None
    if len(kept) != 1:
        return None
    (core,) = kept
    drops = [name for name in m.free if syms[name] not in core.free_symbols]
    text, weighed, lone = _sides(sp, core, m.op if sign > 0 else _FLIPPED[m.op], syms[first])
    if not (taken or weighed or squared):
        return None  # Nothing came out and nothing is weighed against anything, so it would only say the claim again.
    return dict(text=text, drops=drops) | (dict(lone=lone) if lone else {}) if len(text) <= 160 else None


def _tip(m, name, place):
    """Where one quantity tips the claim, in words the small model bears out at every value of the digits they show: the
    words, the value and its digits. Of the two values beside the tip at six significant digits, or at the unit where it is
    larger, the shorter one, as below 5; where both are as long, the one on the side where the claim holds, so the sentence
    never says it holds where it fails: at least 166.667 for 500/3, at most 5.04743 for a claim that holds up to 5.047436.
    More digits where the claim turns closer than that, and None where twelve do not do."""
    best, row = m.best(), m.quantities[name]

    def holds(value):
        return bool(m.holds(m.at({**best, name: float(value)})))

    below = holds(place - 1e-6 * (row["high"] - row["low"]))
    exact = Decimal(repr(float(place)))
    for digits in range(min(max(6, exact.adjusted() + 1), 12), 13):
        step = Decimal(1).scaleb(exact.adjusted() - digits + 1)
        down, up = exact.quantize(step, rounding=ROUND_FLOOR), exact.quantize(step, rounding=ROUND_CEILING)
        inner = down if below else up
        for value in sorted({down, up}, key=lambda v: (len(v.normalize().as_tuple().digits), v != inner)):
            inside, outside = (value - step, value + step) if below else (value + step, value - step)
            if holds(inside) and not holds(outside):
                words = ("at most" if below else "at least") if holds(value) else ("below" if below else "above")
                return words, float(value), digits
    return None


def _flipped(m, name, place):
    """Where the answer flips along one range, as the line of flips writes it: to between a hundredth and a thousandth of
    the range, on the side where the claim holds, and with more digits wherever the small model would not bear it out at
    the digits shown. One step of its last digit back the claim holds and one step on it fails, as for a tip: 1,234,555
    euros, never 1,230,000 where the claim still holds at 1,232,000. The value, and how it is written."""
    best, row = m.best(), m.quantities[name]
    low, high, width = row["low"], row["high"], row["high"] - row["low"]

    def holds(value):
        return bool(m.holds(m.at({**best, name: float(value)})))

    below = holds(place - 1e-6 * width)
    exact = Decimal(repr(float(place)))
    for extra in range(12):
        step = Decimal(1).scaleb(math.floor(math.log10(width)) - 2 - extra)
        inner = exact.quantize(step, rounding=ROUND_FLOOR if below else ROUND_CEILING)
        outer = inner + step if below else inner - step
        # A flip at a short number is written so, as 0.4, though the search finds it at 0.3999999984961493.
        for value in ([outer] if abs(outer - exact) <= Decimal("1e-8") * Decimal(repr(float(width))) else []) + [inner]:
            text = f"{m.snap(name, float(value), 12):,.12g}"
            # The last digit written: a unit for 1,230,000, though it was rounded to ten thousands.
            one = min(step, Decimal(1).scaleb(Decimal(text.replace(",", "")).as_tuple().exponent))
            back, on = (value - one, value + one) if below else (value + one, value - one)
            if low < value < high and low <= back <= high and holds(back) and not holds(on):
                return float(value), text
    return float(place), f"{m.snap(name, float(place), 12):,.12g}"


def _step(m, name):
    """One step of a quantity: one of its unit where the range spans two, else a round tenth or hundredth."""
    row = m.quantities[name]
    width = row["high"] - row["low"]
    return 1.0 if width >= 2 else 10.0 ** math.floor(math.log10(width / 2))


def _cost(sp, m, formula, syms):
    """What one step more of each quantity adds to the result at the best guess, and the rate at any world, as a tree. No
    rate where SymPy would have to work through a high power for it: SymPy's checks of signs can then take minutes."""
    best, found, rated = m.best(), {}, not heavy(sp, formula, 300)
    here = float(m.at(best))
    for name in m.free:
        step = _step(m, name)
        there = float(m.at({**best, name: best[name] + step}))
        if not (math.isfinite(here) and math.isfinite(there)):
            continue
        found[name] = dict(step=step, adds=there - here)
        if not rated:
            continue
        try:
            per = R.tree(sp, sp.diff(formula, syms[name]))
            if R.size(per) <= R.NODES:
                found[name]["per"] = per
        except (R.Unwritable, TypeError, ValueError):
            pass
    return found


def _value(node):
    """The number a part of the formula is made of numbers only: 9.81, -8 or 22/10."""
    kind, *rest = node
    if kind == "num":
        return float(rest[0])
    if kind == "neg" and (inner := _value(rest[0])) is not None:
        return -inner
    if kind == "/" and (top := _value(rest[0])) is not None and (bottom := _value(rest[1])):
        return top / bottom
    return None


def _shape(value):
    """Whether a number only gives the law its shape or changes a unit, as a square, a half or 1/60 do."""
    value = abs(value)
    return value in _SHAPE or any(math.isclose(value, unit, rel_tol=1e-12) or math.isclose(value * unit, 1, rel_tol=1e-12)
                                  for unit in _UNITS)


def _shapes(power):
    """Whether a power gives the law its shape, as a square, a fourth root or three quarters do."""
    return any(math.isclose(abs(power), shape, rel_tol=1e-12, abs_tol=1e-12) for shape in _POWERS)


def _numbers(node, found, amount=False, at=()):
    """Where the formula writes a number that is more than its shape, in the order written, with its size and whether it
    is a power. One that multiplies or divides can change a unit, as 60 or 1000 do, and one that something is taken from
    can be a whole, as 100 or 24 are: neither is leaned on. A power is judged by its number alone, wherever it stands: a
    square, a cube, a fourth power, a root, a cube root, a fourth root, 3/2, 2/3 or 3/4 gives the law its shape, as the 4
    in T**4 and in (T/300)**4 does; any other power is a count and is leaned on, as the 5 in rate**5 and the 360 months of
    (1 + rate/12)**-360 are.
    So is a number added on or taken off, an amount such as 12 L to start or 180 euros of rent. Each place counts on its
    own, so two 4s are two numbers."""
    value = _value(node)
    if value is not None:
        if abs(value) not in _SHAPE if amount else not _shape(value):
            found.append((at, abs(value), False))
        return found
    kind, *rest = node
    if kind == "**" and (power := _value(rest[1])) is not None:
        _numbers(rest[0], found, False, (*at, 0))
        if not _shapes(power):
            found.append(((*at, 1), abs(power), True))
        return found
    if kind != "name":
        for i, part in enumerate(rest):
            if isinstance(part, tuple):
                _numbers(part, found, kind == "+" or kind == "-" and i == 1, (*at, i))
    return found


def _leans(sp, m, values, written=None):
    """The numbers the formula holds fixed and the law depends on, and the formula with each as a name of its own, so that
    a doubt about one can be put in and the result worked out again without SymPy, changed only where that number stands.
    The names know no sign, so a doubt may cross zero. Given the numbers the code wrote, only those."""
    places = [(at, n, power) for at, n, power in _numbers(m.formula, [])
              if written is None or any(math.isclose(n, w, rel_tol=1e-12) for w in written)]

    def named(node, slot, at=()):
        if at in slot:
            return ("name", slot[at]) if _value(node) > 0 else ("neg", ("name", slot[at]))
        kind, *rest = node
        return (kind, *[named(part, slot, (*at, i)) if isinstance(part, tuple) else part for i, part in enumerate(rest)])

    def law(slot):
        symbols = {name: sp.Symbol(name, real=True) for name in slot.values()}
        return R.exact(sp, named(m.formula, slot), values | symbols), symbols

    try:
        # Each value first as one name wherever it stands: one the law then does not keep, as g where two terms with it
        # cancel, is no doubt. Each place left gets a name of its own.
        kinds = {value: f"held_{i + 1}" for i, value in enumerate(dict.fromkeys(n for _, n, _ in places))}
        whole, symbols = law({at: kinds[n] for at, n, _ in places})
        places = [(at, n, power) for at, n, power in places if symbols[kinds[n]] in whole.free_symbols]
        if not places:
            return None
        exact, symbols = law({at: f"held_{i + 1}" for i, (at, _, _) in enumerate(places)})
        gives = R.tree(sp, exact)
    except (R.Unwritable, TypeError, ValueError, ZeroDivisionError):
        return None
    held = {f"held_{i + 1}": n for i, (_, n, _) in enumerate(places) if symbols[f"held_{i + 1}"] in exact.free_symbols}
    powers = [name for i, (_, _, power) in enumerate(places) if power and (name := f"held_{i + 1}") in held]
    if not held or R.size(gives) > R.NODES:
        return None
    return dict(held=held, gives=gives, says=_taken(held, powers)) | (dict(powers=powers) if powers else {})


def _given(value, power):
    """A number the law takes as given, as the sentence writes it: six significant digits, or as many more as it takes not
    to read as one that gives the law its shape or changes a unit. So x**1.000001 takes the power 1.000001, never the
    power 1, and 60.0000001*x takes 60.0000001, never 60."""
    for digits in range(6, 16):
        text = show(value, digits)
        shown = float(text.replace(",", ""))
        if shown == value or not (_shapes(shown) if power else _shape(shown)):
            break
    return text


def _taken(held, powers=()):
    """What the law takes as given, in words: each number once, with the places it stands in where there are more, the
    most used first, and then the powers, by their number. Up to three of each, then how many more. So it says "It takes
    5 as given, in three places", "It takes 1.75e-05 in three places, 10 in two, 4 and 2 more as given" and "It takes
    240,000 as given, and the power 360"."""
    def grouped(names):
        found = {}
        for name in names:
            found.setdefault(held[name], []).append(name)
        return sorted(found.items(), key=lambda item: -len(item[1]))

    def named(groups, power):
        parts, first = [], True
        for value, places in groups:
            count = _COUNTS[len(places)] if len(places) < len(_COUNTS) else f"{len(places):,}"
            parts.append(_given(value, power) + (f" in {count}{' places' if first else ''}" if len(places) > 1 else ""))
            first = first and len(places) == 1
        return _listed(parts)  # Up to three, then how many more.

    numbers, raised = grouped([name for name in held if name not in powers]), grouped([name for name in held if name in powers])
    subject, after = (numbers, raised) if numbers else (raised, [])
    lead = "" if numbers else "the power " if len(raised) == 1 else "the powers "
    if len(subject) == 1 and len(places := subject[0][1]) > 1:
        count = _COUNTS[len(places)] if len(places) < len(_COUNTS) else f"{len(places):,}"
        text = f"It takes {lead}{_given(subject[0][0], not numbers)} as given, in {count} places"
    else:
        text = f"It takes {lead}{named(subject, not numbers)} as given"
    if after:
        text += f", and {'the power' if len(after) == 1 else 'the powers'} {named(after, True)}"
    return text + "."


def _unit(unit, one):
    """A unit after a number: 1 second, 0.1 minutes."""
    if not unit:
        return ""
    first, *rest = unit.split(" ")
    if one and first.endswith("s") and not first.endswith("ss") and len(first) > 3:
        first = first[:-1]
    return " " + " ".join([first, *rest])


def _more(m, name, step):
    """One step more of a quantity, in words: one second more, 0.01 euros per kWh more, a step of 0.1 in cool."""
    unit = m.quantities[name]["unit"] or m.spec["quantities"].get(name, {}).get("unit", "")
    if not unit:
        return f"a step of {show(step)} in {label(name)}"
    if step == 1 and len(unit.split(" ")[0]) > 3:
        return f"one{_unit(unit, True)} more"
    return f"{show(step)}{_unit(unit, step == 1)} more"


def _analysis(sp, m, coded=None):
    """What SymPy brings back from one small model: the law, what it comes down to, what drops out, where it tips and what
    one step more costs. Given the numbers code wrote, it names only those as taken as given."""
    result, written = float(m.at(m.best())), _written(sp, m)
    swings = {name: m.swing(name) for name in m.free}
    order = sorted(m.free, key=swings.get, reverse=True)
    found = {name: _flips(sp, m, name) for name in order}
    flips = {name: places for name, (places, _) in found.items() if places}
    try:
        formula, syms, values = _exact(sp, m)
    except (TypeError, ValueError, ZeroDivisionError):
        formula = syms = values = None
    law = _law(sp, _named(sp, m), written) if formula is not None else written
    core = _core(sp, m, formula, syms, order[0]) if formula is not None and order else None
    cost = _cost(sp, m, formula, syms) if formula is not None else {}
    leans = _leans(sp, m, values, coded) if formula is not None else None
    says = [f"{m.result} = {law}."] if len(law) <= 120 else []
    absent = [name for name in m.free if formula is not None and syms[name] not in _cancelled(sp, formula).free_symbols]
    if absent:
        one = len(absent) == 1
        says.append(f"{sentence(_listed([label(name) for name in absent]))} {'drops' if one else 'drop'} out altogether: the law "
                    f"does not depend on {'it' if one else 'them'}.")
    # Each flip is named once, with one number. Where what it comes down to names a quantity's one flip, that is its
    # number, and the line of flips leaves it out. One quantity against a number is said in the reader's words, with its
    # unit, as the line of flips would: reaction time below 2 seconds.
    told = {}
    if core:
        text = core["text"]
        if lone := core.pop("lone", None):
            name, op, bound = lone
            unit = m.quantities[name]["unit"] or m.spec["quantities"].get(name, {}).get("unit", "")
            text = f"{label(name)} {_WORDS[op]} {bound}{_unit(unit, False)}"
            if len(flips.get(name, [])) == 1:
                told[name] = [bound]
        says.append(f"It comes down to {text}.")
        if size := [name for name in core["drops"] if name not in absent]:
            one = len(size) == 1
            says.append(f"{sentence(_listed([label(name) for name in size]))} {'drops' if one else 'drop'} out: "
                        f"{'it changes' if one else 'they change'} how big {label(m.result)} is, never whether it is "
                        f"{_WORDS[m.op]} {m.limit:,.12g}{m.suffix}.")
    elif len(m.free) == 1 and len(flips.get(m.free[0], [])) == 1 and (tip := _tip(m, m.free[0], flips[m.free[0]][0])):
        (name,), (words, value, digits) = m.free, tip
        told[name] = [show(value, digits)]
        says.append(f"It comes down to {label(name)} {words} {told[name][0]}{_unit(m.quantities[name]['unit'], False)}.")
    says.append(f"At {_start(m)}, {label(m.result)} is {m.reading(result)}.")
    # Every other flip as the line of flips writes it, so that the form shows each with the line's number.
    lines = {name: [_flipped(m, name, place) for place in places[:3]] for name, places in flips.items() if name not in told}
    if lines:
        turns = [m.say_one(name, *[value for value, _ in flipped], extra=12) +
                 (f" and {len(flips[name]) - 3} more places" if len(flips[name]) > 3 else "") for name, flipped in list(lines.items())[:4]]
        more = f" and along {len(lines) - 4} more" if len(lines) > 4 else ""
        says.append(f"{'Moving one quantity at a time, the' if len(m.free) > 1 else 'The'} answer flips at {', at '.join(turns)}{more}.")
    elif m.free and not flips:
        says.append("No single quantity flips the answer within its range.")
    told |= {name: [text for _, text in flipped] for name, flipped in lines.items()}
    # Which quantity moves it most is said wherever there are two, as before. One step's change is added where there is
    # one: a step can leave what reported results allow, and a step function does not move with one step.
    top = order[0] if order else None
    adds = cost[top]["adds"] if top in cost else 0
    lead = f"{sentence(label(top))} moves it most, by {show(swings[top], 3)}{m.suffix} across its range" if len(order) > 1 else ""
    if adds:
        step = cost[top]["step"]
        said = f"{_more(m, top, step)}{'' if lead or _more(m, top, step).startswith('a step') else ' of ' + label(top)}"
        said += f" {'adds' if adds > 0 else 'takes off'} {show(abs(adds), 3)}{m.suffix}."
        # The lead keeps a quantity's case, as t or pH. One step alone starts with "one", "a step" or a number, never a name.
        says.append(f"{lead}: {said}" if lead else said[0].upper() + said[1:])
    elif lead:
        says.append(f"{lead}.")
    if leans:
        says.append(leans["says"])
    limits = ["Moves one quantity at a time. The others stay at their best values."]
    if not all(exact for _, exact in found.values()):
        limits.append("Looks for flips at 401 points along each range, so a narrower gap can be missed.")
    if any(len(places) > 20 for places in flips.values()):
        limits.append("Lists the first 20 flips along each range.")
    status = "counterexample" if not m.holds(result) else "inconclusive" if flips else "supported"
    details = dict(formula=written[:1000], law=law[:1000], at_best=result, flips={name: places[:20] for name, places in flips.items()},
                   swings=swings)
    if core:
        details["comes_down_to"] = core
    if absent:
        details["absent"] = absent
    # What the page draws: the rule turned every way, for the claim's thread, and what the form says beside it. The page
    # works these out and never derives one.
    best = m.best()
    shows = dict(result=m.result, law=law[:300], claim=[m.op, m.limit], unit=m.unit, moves=order,
                 at={name: [m.quantities[name]["low"], best[name], m.quantities[name]["high"]] for name in m.free},
                 flips=details["flips"], told=told, cost={name: dict(one) for name, one in cost.items()})
    if units := {name: unit for name in m.free if (unit := m.quantities[name]["unit"] or m.spec["quantities"].get(name, {}).get("unit", ""))}:
        shows["units"] = units
    if absent:
        shows["absent"] = absent
    if found_rule := _thread_rule(sp, m):
        shows["rule"] = found_rule
    if core:
        shows["comes_down_to"] = core
    if leans:
        shows["leans"] = leans
    details["shows"] = _within(shows)
    return status, says, limits, details


def _within(shows):
    """details.shows within its budget, rule and form together, as json.dumps measures it once tidied. Past it, what the form
    needs least goes first: the rates as trees, since the form works one step more out from the rule; then the rule's turned
    forms and the chart's scales, so that a pull still moves the result but finds no tips; then the law with its held
    numbers as names; then the rule; and last every flip past the first three. What SymPy says never depends on them."""
    def rates():
        for entry in shows.get("cost", {}).values():
            entry.pop("per", None)

    def turned():
        if "rule" in shows:
            shows["rule"] = _forward(shows["rule"])

    def named():
        shows.get("leans", {}).pop("gives", None)

    def rule():
        shows.pop("rule", None)

    def flips():
        shows["flips"] = {name: places[:3] for name, places in shows.get("flips", {}).items()}

    for step in (rates, turned, named, rule, flips):
        if len(json.dumps(_tidied(shows))) <= SHOWS:
            break
        step()
    return shows


@_solver("derivation")
def sympy(sp, model):
    """Give the law, what it comes down to, where the answer flips and what one step more costs."""
    status, says, limits, details = _analysis(sp, model.narrowed())
    return status, " ".join(says), limits, details


# ---------------------------------------------------------------- Its own start: the law worked out from code beside the model


def _prepare(spec, m, job, nodes, drawn):
    """What the code's process needs: each quantity the code uses, with its range, so that its symbol knows its sign."""
    from ..fuller_model import _extra

    checked(nodes)
    known = m.quantities | _extra(spec, m)
    used = [*drawn, *job["fixed"]]
    return job | dict(rows={name: {key: known[name][key] for key in ("low", "high", "best", "unit")} for name in used})


def _read(model, m, job, got):
    """The law the code led to, as SymPy reads any formula, and how the shared formula compares with it."""
    import sympy as sp

    uses, spec = got["uses"], model.spec
    if not uses:
        raise ValueError(f"The law SymPy worked out is one number everywhere, {got['shown'][:60]}. Check the code")
    rows = {name: dict(spec["quantities"][name]) if name in spec["quantities"] else
            {key: value for key, value in job["rows"][name].items() if value != ""} for name in uses}
    kept = [text for text, (left, _, right) in zip(model.within, model.conditions) if set(names(left) + names(right)) <= set(uses)]
    kept = list(dict.fromkeys([*kept, *got.get("cases", [])]))[:6]  # Where the law applies: the formula's and its own case.
    seen = [row for row in spec.get("data", []) if row.get("of") in (*uses, model.result)]
    law = Model({key: value for key, value in spec.items() if key not in ("while", "data")} | dict(formula=got["law"], quantities=rows)
                | (dict(data=seen) if seen else {}) | ({"while": kept} if kept else {}))
    status, says, limits, details = _analysis(sp, law.narrowed(), _written_numbers(job["code"]))
    if says and says[0].startswith(f"{model.result} = "):
        says = says[1:]
    shown = got["shown"]
    head = (f"From the code, SymPy works out the law {model.result} = {shown}." if len(shown) <= 160 else
            f"From the code, SymPy works out a law of {_listed(uses)}.")
    dropped = [name for name in [*job["rows"], *model.free] if name not in uses]
    dropped = list(dict.fromkeys(dropped))
    if got.get("cases_shown"):
        head += f" It holds where {_listed(got['cases_shown'])}, the case at your best guess."
    if dropped:
        head += f" {sentence(_listed(dropped))} {'drops' if len(dropped) == 1 else 'drop'} out of it."
    # The shared formula is the common check, at the same draws where both can be worked out.
    small = np.broadcast_to(model.at(model.draws), DRAWS).astype(float)
    if set(uses) <= set(model.quantities):
        values = {name: model.draws[name] if name in model.free else model.quantities[name]["low"] for name in uses}
        own = np.broadcast_to(law.at(values), DRAWS).astype(float)
        both = np.isfinite(small) & np.isfinite(own)
        same = bool(both.mean() > 0.99 and np.all(np.abs(own[both] - small[both]) <= 1e-9 * (np.abs(small[both]) + model.scale)))
    else:
        own, same = np.broadcast_to(law.at(law.draws), DRAWS).astype(float), False
    low, high = (float(v) for v in np.nanquantile(small, [0.025, 0.975]))
    typical, slack = float(np.nanmedian(own)), 0.01 * model.scale
    formula_at, law_at = float(model.at(model.best())), float(law.at(law.best()))
    disagree = not same and (not low - slack <= typical <= high + slack or bool(model.holds(formula_at)) != bool(law.holds(law_at)))
    if same:
        # SymPy may fold the code's numbers into others, as 12 + 4*x into 4*(x + 3), or write 1 + rate/12 as (rate + 12)/12,
        # where 12 looks added on. So what it takes as given is read where the numbers stand as written: in the formula,
        # which is the same law.
        narrow = model.narrowed()
        try:
            leans = _leans(sp, narrow, _exact(sp, narrow)[2])
        except (TypeError, ValueError, ZeroDivisionError):
            leans = details["shows"].get("leans")
        if leans:
            details["shows"]["leans"] = leans
        else:
            details["shows"].pop("leans", None)
        old = next((i for i, one in enumerate(says) if one.startswith("It takes ") and " as given" in one), len(says))
        says[old:old + 1] = [leans["says"]] if leans else []
    if same:
        says.append("The formula is the same law, written another way.")
    else:
        says.append(f"The formula gives {model.reading(formula_at)} at {_start(model)}, against {law.reading(law_at)} from the law.")
        if disagree:
            says.append("The two disagree, so this counts as undecided.")
            status = "inconclusive"
    details["shows"]["from_code"] = shown[:300]
    details["shows"] = _within(details["shows"])  # Again, with what the code added.
    details |= dict(own=dict(law=got["law"], shown=shown, uses=uses, drops=dropped),
                    compared=dict(same=same, disagree=disagree, allowed=[low, high], typical=typical, formula_at_best=formula_at))
    return status, " ".join([head, *says]), details, None, False


# What the agent is told. It goes wherever SymPy runs.
GUIDE = (
    "SymPy asks what the answer is made of: what it depends on, how, and what does not matter at all. First find the law or "
    "mechanism that people who know the field would use, and write the formula as that law, not as a rough fit. Go as deep "
    "as one line you could say aloud and the exact point where it tips. Bring back that line, what drops out of it and the "
    "tipping point, from its sentence. Printing back the formula it was given is going through the motions. Name each number "
    "the law holds fixed that the reader never said, since the answer may lean on it. When the topic resists numbers, write "
    "the mechanism anyway, such as two people who each cool down and answer the other's sharpness, and ask where it tips. It "
    "cannot say how likely anything is.")
# Sent after it only where code runs beside the model.
CODE_GUIDE = (
    "Write SymPy code beside the model, so that SymPy works the law out itself from what the field knows, and the formula "
    "stays as the common check. Send it in the same claim as \"fuller\":{\"sympy\":{\"code\":\"...\"}}. Write down the "
    "mechanism, such as a balance, a rate of change, a conservation law or two sides answering each other, and let solve, "
    "dsolve, summation or a determinant give the law. Writing the formula again as code is going through the motions.")

CARD = Card(
    name="sympy", kind="derivation", order=1, library="SymPy", asks="What does it come down to?",
    always="Always brings back the law in one line, what drops out of it and the exact point where it tips.",
    cannot="Can't say how likely anything is.", model=sympy, guide=GUIDE,
    code=Code(
        format=FORMAT, also="Can also work the law out from what the field knows, written as SymPy beside the model.",
        guide=CODE_GUIDE,
        words=WORDS, parts=PARTS, keys=KEYS, prepare=_prepare, work=_work, read=_read,
        limits=("The law follows from what the code writes down. It cannot show that the world works that way.",
                "Moves one quantity at a time. The others stay at their best values."),
        compares=False),
    packages=("sympy",))
