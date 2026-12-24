"""SymPy writes the formula out, finds where the answer flips and which quantity moves it most."""

import json
import operator

import numpy as np

from ..small_model import evaluate, label, sentence, show
from ..solver_minimums import _Unreadable, _solver, _start
from . import Card
from ._sympy_rule import rule as _rule

RULE_BYTES = 64 << 10  # The most the thread's rule may add to details.shows, well inside its 256 KB.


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
        "*": operator.mul, "/": operator.truediv, "**": lambda base, exponent, _: base**exponent, "neg": operator.neg,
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
    forward = {key: value for key, value in found.items() if key not in ("scales", "order")}
    forward["gives"] = {found["result"]: found["gives"][found["result"]]}
    return forward if len(json.dumps(forward)) <= RULE_BYTES else None


@_solver("derivation")
def sympy(sp, model):
    """Give the formula, where the answer flips and what moves it most."""
    m = model.narrowed()
    result, written = float(m.at(m.best())), _written(sp, m)
    swings = {name: m.swing(name) for name in m.free}
    order = sorted(m.free, key=swings.get, reverse=True)
    found = {name: _flips(sp, m, name) for name in order}
    flips = {name: places for name, (places, _) in found.items() if places}
    says = [f"{m.result} = {written}."] if len(written) <= 120 else []
    says.append(f"At {_start(m)}, {label(m.result)} is {m.reading(result)}.")
    if flips:
        turns = [m.say_one(name, *places[:3]) + (f" and {len(places) - 3} more places" if len(places) > 3 else "")
                 for name, places in list(flips.items())[:4]]
        more = f" and along {len(flips) - 4} more" if len(flips) > 4 else ""
        says.append(f"{'Moving one quantity at a time, the' if len(m.free) > 1 else 'The'} answer flips at {', at '.join(turns)}{more}.")
    elif m.free:
        says.append("No single quantity flips the answer within its range.")
    if len(order) > 1:
        says.append(f"{sentence(label(order[0]))} moves it most, by {show(swings[order[0]], 3)}{m.suffix} across its range.")
    limits = ["Moves one quantity at a time. The others stay at their best values."]
    if not all(exact for _, exact in found.values()):
        limits.append("Looks for flips at 401 points along each range, so a narrower gap can be missed.")
    if any(len(places) > 20 for places in flips.values()):
        limits.append("Lists the first 20 flips along each range.")
    status = "counterexample" if not m.holds(result) else "inconclusive" if flips else "supported"
    details = dict(formula=written[:1000], at_best=result, flips={name: places[:20] for name, places in flips.items()}, swings=swings)
    # The rule turned every way, for the claim's thread. The page works it out and never derives one.
    if found_rule := _thread_rule(sp, m):
        details["shows"] = dict(rule=found_rule)
    return status, " ".join(says), limits, details


CARD = Card(
    name="sympy", kind="derivation", order=1, library="SymPy", asks="What does it come down to?",
    always="Always gives the formula, where the answer flips and what moves it most.", cannot="Can't give odds.",
    model=sympy, packages=("sympy",))
