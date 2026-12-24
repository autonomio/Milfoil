"""What every general solver does with a small model.

Limits count steps, never seconds, so a repeat gives the same answer.
"""

from fractions import Fraction
from functools import reduce
from importlib import import_module
from inspect import signature
import math
import operator

import numpy as np

from .small_model import COMPARE, DRAWS, SEED, Model, between, coarse, evaluate, label, sentence, show, size, tidy
from .solver_evidence import Claim, Evidence


RUNS = 1000
_EVEN = "Every value inside a range counts as equally likely."


class _Unreadable(Exception):
    """This engine has no exact reading of the formula."""


def _tidied(value):
    if isinstance(value, dict):
        return {key: _tidied(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tidied(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return tidy(value) if math.isfinite(value) else None
    return value


def _solver(kind):
    """Turn a function of the small model into an evidence backend."""
    def wrap(solve):
        name = solve.__name__

        def run(claim: Claim) -> Evidence:
            try:
                engine = import_module(name)
            except Exception as error:
                return Evidence(name, claim.id, kind, "unavailable", {"dependency": name, "reason": str(error)})
            status, says, limits, details, *case = solve(engine, Model(claim.parameters))
            return Evidence(name, claim.id, kind, status, {"says": says, **_tidied(details)}, tuple(limits),
                            _tidied(case[0]) if case else None)
        run.__name__, run.__doc__ = name, solve.__doc__
        return run
    return wrap


def _start(m):
    return "the middle of what your results allow" if m.data else "your best guess"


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
    return status, " ".join(says), limits, dict(
        formula=written[:1000], at_best=result, flips={name: places[:20] for name, places in flips.items()}, swings=swings)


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


def _box(m, share):
    """The ranges shrunk towards the best values."""
    return {name: (row["best"] - share * (row["best"] - row["low"]), row["best"] + share * (row["high"] - row["best"]))
            for name, row in m.quantities.items() if name in m.free}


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


def _places(m, share=1.0):
    """The best guess, every corner and even draws from the ranges."""
    ends = list(_box(m, share).values())
    corners = np.array(np.meshgrid(*ends)).reshape(len(ends), -1).T
    draws = np.random.default_rng(SEED).uniform(*np.array(ends).T, (DRAWS, len(ends)))
    return np.concatenate([[[m.quantities[name]["best"] for name in m.free]], corners, draws])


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


@_solver("simulation")
def scipy(_, model):
    """Find the best and the worst result."""
    search = import_module("scipy.optimize").differential_evolution
    m = model.narrowed()
    best, extremes = m.best(), {}
    if not m.free:
        value = float(m.at(best))
        return ("supported" if m.holds(value) else "counterexample", f"{sentence(label(m.result))} is {m.reading(value)}.",
                [], dict(best=value, worst=value))
    ends, places = list(_box(m, 1.0).values()), _places(m)
    low, high = np.array(ends).T

    def result(points):
        return np.broadcast_to(m.at({**best, **dict(zip(m.free, points))}), points.shape[1])

    def pick(points, sign):
        cost = sign * result(points.T)
        return points[np.argmin(np.where(np.isfinite(cost), cost, np.inf))]

    worst = -1 if m.op in ("<", "<=") else 1
    for key, sign in (("best", -worst), ("worst", worst)):
        cost = sign * result(places.T)
        first = places[np.argsort(np.where(np.isfinite(cost), cost, np.inf), kind="stable")[:10]]
        population = np.concatenate([first, places[np.isfinite(cost)][:20 * len(ends) + 30]])
        found = search(lambda x: np.where(np.isfinite(y := sign * result(x)), y, 1e300), ends, init=population, seed=SEED,
                       maxiter=300, tol=1e-10, vectorized=True, updating="deferred", polish=False).x
        near = np.where(abs(found - low) < 1e-5 * (high - low), low, np.where(abs(found - high) < 1e-5 * (high - low), high, found))
        point = pick(np.array([found, near, *first]), sign)
        extremes[key] = dict(value=float(m.at({**best, **dict(zip(m.free, point))})), at=dict(zip(m.free, map(float, point))))
    says = " ".join(f"At {key}, {label(m.result)} is {m.reading(row['value'])}, with {m.say(row['at'])}." for key, row in extremes.items())
    status = "supported" if m.holds(extremes["worst"]["value"]) else "counterexample"
    return status, says, ["A search found these extremes. It cannot prove that nothing lies beyond them."], extremes


def _odds(chance):
    """A chance in words. Draws can never show certainty."""
    return "under 1%" if chance < 0.005 else "over 99%" if chance >= 0.995 else f"{chance:.0%}"


def _listed(names):
    """Name up to three, then count the rest."""
    *others, last = [label(name) for name in names[:3]] + ([f"{len(names) - 3} more"] if len(names) > 3 else [])
    return f"{', '.join(others)} and {last}" if others else last


def _given(m, text):
    """Open with what was kept at its best value because someone decides it."""
    return f"With {m.chosen}, {text}" if m.choices else text[0].upper() + text[1:]


def _steer(m, start, share):
    """The odds as one choice at a time moves across its range, in words and numbers."""
    odds = {}
    for name in sorted(m.choices, key=m.swing, reverse=True)[:3]:
        row = m.quantities[name]
        steps = [step for step in map(float, np.linspace(row["low"], row["high"], 11)) if step != row["best"]]
        found = [(chance, -abs(step - row["best"]), step) for step in steps if (chance := share({name: step})) is not None]
        if found:  # Of equal odds, the best is the smallest move and the worst the largest.
            found.append((start, 0.0, row["best"]))
            odds[name] = {key: dict(value=step, chance=chance) for key, (chance, _, step) in (("best", max(found)), ("worst", min(found)))}
    return (" " + _steered(m, odds), dict(choices=odds)) if odds else ("", {})


def _steered(m, odds, by=""):
    """The value of a choice with the best odds and the one with the worst, in words. A source to go by may come first."""
    name = max(odds, key=lambda name: odds[name]["best"]["chance"] - odds[name]["worst"]["chance"])
    best, worst = odds[name]["best"], odds[name]["worst"]
    if best["chance"] - worst["chance"] < 0.05:
        return f"{f'{by}, no' if by else 'No'} {label(name)} in its range changes the odds much."
    at_best, at_worst = (m.say_one(name, row["value"], extra=2) for row in (best, worst))
    return (f"{f'{by}, {at_best}' if by else sentence(at_best)} gives the best odds, {_odds(best['chance'])}, and {at_worst} the worst, "
            f"{_odds(worst['chance'])}.")


def _share(m, results):
    """How often the claim holds, or nothing where the formula mostly does not apply."""
    known = np.isfinite(results)
    return float(m.holds(results[known]).mean()) if known.mean() > 0.5 else None


def _verdict(chance):
    return "supported" if chance >= 0.95 else "counterexample" if chance <= 0.05 else "inconclusive"


@_solver("uncertainty")
def pymc(pm, model):
    """Update the odds from the reported results, or say what to measure first."""
    m, rng = model.decided(), np.random.default_rng(SEED)
    ops = {name: getattr(pm.math, name) for name in ("exp", "log", "sqrt", "abs", "sin", "cos", "floor")} | {
        "num": float, "pi": lambda: math.pi, "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "**": lambda base, exponent, _: base**exponent, "neg": operator.neg, "min": pm.math.minimum, "max": pm.math.maximum,
    }
    # Compiled code read back from disk rounds differently unless arithmetic is strict, and the odds then shift after a restart.
    with import_module("pytensor").config.change_flags(numba__fastmath=False), pm.Model():
        values = {name: pm.Uniform(name, row["low"], row["high"]) if name in m.free else row["low"] for name, row in m.quantities.items()}
        prior = dict(zip(m.free, pm.draw([values[name] for name in m.free], draws=DRAWS, random_seed=SEED))) if m.free else {}
        before = m.average(values | prior, rng)
        known = np.isfinite(before)
        held = m.holds(before[known])
        start = float(held.mean())

        def steer(draws, chance):
            """The same draws at other values of a choice. Fewer of them when each one covers many occasions."""
            some = {name: seen[::1 if m.occasions <= 30 else max(1, len(seen) // 1000)] for name, seen in draws.items()}
            return _steer(model, chance, lambda moved: _share(m, m.average(values | some | moved, np.random.default_rng(SEED))))

        if not m.data:
            prior = {name: draws[known] for name, draws in prior.items()}
            status, says, limits, details = _worth(model, m, prior, held, start)
            more, odds = steer(prior, start)
            return status, says + more, limits, details | odds
        result = evaluate(m.formula, values, ops)
        for i, (left, op, right) in enumerate(m.conditions):
            pm.Potential(f"while_{i}", pm.math.switch(COMPARE[op](evaluate(left, values, ops), evaluate(right, values, ops)), 0.0, -np.inf))
        for i, row in enumerate(m.data):
            of = result if row["of"] == m.result else values[row["of"]]
            if "yes" in row:
                pm.Binomial(f"seen_{i}", n=row["total"], p=of, observed=row["yes"])
            elif "events" in row:
                pm.Poisson(f"seen_{i}", mu=of * row["over"], observed=row["events"])
            elif "freedom" in row:
                pm.StudentT(f"seen_{i}", nu=row["freedom"], mu=of, sigma=row["error"], observed=row["mean"])
            else:
                pm.Normal(f"seen_{i}", mu=of, sigma=row["error"], observed=row["mean"])
        first = [{name: float(m.draws[name][i]) for name in m.free} for i in range(4)]
        trace = pm.sample(1000, tune=1000, chains=4, cores=1, random_seed=SEED, initvals=first,
                          nuts={"target_accept": 0.9, "max_treedepth": 6}, progressbar=False, compute_convergence_checks=False,
                          **({"quiet": True} if "quiet" in signature(pm.sample).parameters else {}))
    az = import_module("arviz")
    after = {name: np.asarray(trace.posterior[name]).reshape(-1) for name in m.free}
    results = m.average(values | after, rng)
    chance, average = float(m.holds(results).mean()), float(results.mean())
    low, high = map(float, np.quantile(results, [0.025, 0.975]))
    # The odds rest on the result alone. Quantities that only trade off against each other need not settle.
    chains = results.reshape(4, -1)
    rhat, ess = float(az.rhat(chains)), float(az.ess(chains))
    details = dict(before=start, after=chance, average=average, range=[low, high], r_hat=rhat, effective_draws=round(ess) if math.isfinite(ess) else 0)
    if not (rhat < 1.02 and ess > 200):
        return "inconclusive", "The odds did not settle, so they are left out.", [_EVEN], details
    more, odds = steer(after, chance)
    says = (_given(model, f"your results put the chance that {m.claimed} at {_odds(chance)}, from {_odds(start)} before them. ")
            + f"{sentence(label(m.result))} averages {coarse(average, high - low)}{m.suffix}, with a 95% chance that it is between "
              f"{between(low, high)}{m.suffix}.{more}")
    return _verdict(chance), says, ["Every value inside a range counts as equally likely before the results."], details | odds


def _worth(model, m, prior, held, start):
    """How sure each measurement would leave you on average."""
    sure, gains = max(start, 1 - start), {}
    for name in m.free:
        if name in m.repeat:
            continue
        cell = np.digitize(prior[name], np.quantile(prior[name], np.linspace(0, 1, 21)[1:-1]))
        gains[name] = float(sum(max(part.mean(), 1 - part.mean()) * len(part) for part in (held[cell == i] for i in range(20)) if len(part)) / len(held))
    top = max(gains, key=gains.get, default=None)
    says = "No results to learn from. " + _given(model, f"your ranges alone put the chance that {m.claimed} at {_odds(start)}.")
    if top and gains[top] - sure > 0.02:
        says += f" Measure {label(top)} first. Knowing it would leave you {_odds(gains[top])} sure on average, instead of {_odds(sure)}."
    elif m.free:
        says += " Measuring any one quantity would hardly change that."
    return "inconclusive", says, [_EVEN], dict(before=start, sure=sure, sure_after_measuring=gains)


@_solver("simulation")
def simpy(engine, model):
    """Play the model out 1,000 times with the uncertain quantities varying."""
    m, rng = model.decided(), np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)
    fixed = {name: np.asarray(m.draws[name])[chosen] if name in m.free else row["low"] for name, row in m.quantities.items()}
    seen = {name: np.repeat(fixed[name][:, None], m.occasions, 1) for name in m.repeat}
    fresh = {name: rng.uniform(m.quantities[name]["low"], m.quantities[name]["high"], (RUNS, m.occasions)) for name in m.repeat}

    def play(env, run):
        """What nobody knows stays the same all through a run. What differs each time is drawn again."""
        for occasion in range(m.occasions):
            if occasion:
                for name in m.repeat:
                    seen[name][run, occasion] = fresh[name][run, occasion]
            yield env.timeout(1)

    for run in range(RUNS):
        env = engine.Environment()
        env.process(play(env, run))
        env.run()

    def averaged(moved={}):
        each = np.broadcast_to(m.at({name: value[:, None] if name in m.free else value for name, value in (fixed | moved).items()} | seen),
                               (RUNS, m.occasions))
        count = np.isfinite(each).sum(axis=1)
        return np.where(count > 0, np.nansum(each, axis=1) / np.maximum(count, 1), np.nan)

    results = averaged()
    held = m.holds(results)
    share, average = float(held.mean()), float(np.nanmean(results))
    low, middle, high = map(float, np.quantile(results, [0.05, 0.5, 0.95]))
    # Compare the runs where one unknown was low, in the middle and high. Over many occasions what differs each time has no one value.
    thirds = {name: [float(part.mean()) for part in np.array_split(held[np.argsort(fixed[name], kind="stable")], 3)]
              for name in m.free if m.occasions == 1 or name not in m.repeat}
    apart = {name: float(np.ptp(shares)) for name, shares in thirds.items()}
    top = max(apart, key=apart.get, default=None)
    says = _given(model, f"in {int(held.sum()):,} of {RUNS:,} runs {m.claimed}.")
    if low < high:
        says += f" The runs average {coarse(average, high - low)}{m.suffix}, and nine in ten gave {between(low, high, 'to')}{m.suffix}."
    # Chance alone rarely moves a third of the runs by 15 points, or puts two unknowns that far apart.
    if top and apart[top] > 0.15:
        tied = sorted((name for name in apart if apart[top] - apart[name] < 0.15), key=apart.get, reverse=True)
        at_low, between_them, at_high = map(_odds, thirds[top])
        says += (f" It hinges {'about equally ' if len(tied) > 1 else ''}on {_listed(tied)}. It holds in {at_low} of runs when {label(top)} is low, "
                 f"{between_them} when it is in the middle and {at_high} when it is high.")
    elif top:
        says += " Whether any one unknown is low or high makes little difference to that."
    more, odds = _steer(model, share, lambda moved: _share(m, averaged(moved)))
    limits = [_EVEN if not m.data else "Every value inside a range counts as equally likely before the results.",
              "The runs follow the stated formula. They cannot show that it matches real life."]
    return _verdict(share), says + more, limits, dict(share=share, average=average, spread=[low, middle, high], thirds=thirds) | odds
