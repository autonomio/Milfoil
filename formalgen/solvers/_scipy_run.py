"""SciPy's own work on code an agent wrote beside the model. It runs in the code's own process.

The code says what the person can really change, as the arguments of one function, the plan; what binds them, as
need(...) inside it; and what they want, as the number the plan returns. SciPy finds the best plan if things go as
expected, how forgiving it is and where it flips. Then it holds each quantity at 15 settings and searches the unknowns
for the best and the worst result there. Every search counts plans, steps and branches, never seconds, and draws from
fixed seeds, so a repeat finds the same.
"""

import ast
from itertools import product
import math

import numpy as np

from ..fuller_run import _MATHS, _PYTHON, Stopped, _Rewrite, check, compare
from ..small_model import SEED


REACH = 15  # Settings of each quantity held.
PLAN = 20_000  # Steps for one plan with one set of values.
ALL = 60_000_000  # Steps for everything SciPy does with the code.
NODES = 20_000  # Branches milp may open for whole numbers.
GRID = 4_096  # Plans of whole numbers few enough to try every one.
CHECKS = 120  # Held searches between and round the settings: midpoints first, then halving, nearest the plan and the guesses first.
FINE = 1e-3  # Halving a stretch's edge stops at a thousandth of the range, or at the next whole number.
TRIED = 400  # Runs of the plan, as expected, for how far one choice may go: midpoints first, then halving.
FLIPS = 240  # Best plans worked out again for where the best plan flips, the unknowns that move the result most first.
LAWS = ("binom", "norm", "poisson")
USES = ("cdf", "pdf", "pmf", "ppf", "sf")
_GAP = {"Lt": lambda a, b: b - a, "LtE": lambda a, b: b - a, "Gt": lambda a, b: a - b, "GtE": lambda a, b: a - b,
        "Eq": lambda a, b: a - b}
_HUGE = 1e30


def sites(root):
    """Every need in the code, in the order it is written."""
    return sorted((node for node in ast.walk(root) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == "need"), key=lambda node: (node.lineno, node.col_offset))


class _Needs(ast.NodeTransformer):
    """Hand each need its place in the code, its kinds of comparison and its sides, so that SciPy learns by how much it
    holds as well as whether."""

    def __init__(self, found):
        self.place = {(node.lineno, node.col_offset): number for number, node in enumerate(found)}

    def visit_Call(self, node):
        self.generic_visit(node)
        if not (isinstance(node.func, ast.Name) and node.func.id == "need"):
            return node
        condition = node.args[0]
        if isinstance(condition, ast.Compare):
            kinds = ast.Tuple([ast.Constant(type(op).__name__) for op in condition.ops], ast.Load())
            sides = ast.Tuple([condition.left, *condition.comparators], ast.Load())
        else:
            kinds, sides = ast.Constant(None), ast.Tuple([condition], ast.Load())
        return ast.copy_location(ast.Call(node.func, [ast.Constant(self.place[(node.lineno, node.col_offset)]), kinds, sides], []), node)


def _number(value):
    return isinstance(value, (int, float, np.integer, np.floating))


class _Changed(Exception):
    """A plan changed a list, dict or set that the code made outside it."""


def _refuse(self, *arguments, **named):
    raise _Changed(self.name)


class _List(list):
    """A list made outside the plan: the plan reads it, or copies it, but never changes it."""
    append = extend = insert = pop = remove = reverse = sort = clear = __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse


class _Dict(dict):
    __setitem__ = __delitem__ = pop = popitem = setdefault = update = clear = __ior__ = _refuse


class _Set(set):
    add = discard = remove = pop = clear = update = __ior__ = __iand__ = __isub__ = __ixor__ = _refuse
    intersection_update = difference_update = symmetric_difference_update = _refuse


def _frozen(value, name):
    """What the code made outside the plan, with every list, dict and set in it one that the plan cannot change. However
    the plan reaches it, through a name of its own or another function, a change is refused."""
    if isinstance(value, list):
        frozen = _List(_frozen(item, name) for item in value)
    elif isinstance(value, dict):
        frozen = _Dict({key: _frozen(item, name) for key, item in value.items()})
    elif isinstance(value, set):
        frozen = _Set(value)
    elif isinstance(value, tuple):
        return tuple(_frozen(item, name) for item in value)
    else:
        return value
    frozen.name = name
    return frozen


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else math.nan


class _Law:
    """One of SciPy's distributions, with only what a plan needs. Each use counts as ten steps."""

    def __init__(self, law, step):
        self._law, self._step = law, step
        for use in USES:
            if hasattr(law, use):
                setattr(self, use, self._counted(getattr(law, use)))

    def _counted(self, use):
        def counted(*arguments, **named):
            self._step(10)
            return float(use(*arguments, **named))
        return counted


class _Code:
    """The agent's code, ready to give the result of any plan with the unknowns at any values."""

    def __init__(self, job):
        root = check(job["code"], job["solver"], job["known"], job["result"])
        root = _Needs(sites(root)).visit(root)
        setup = ast.Module(body=root.body[:-1], type_ignores=[])
        self.setup = compile(ast.fix_missing_locations(_Rewrite(True).visit(setup)), "model", "exec", dont_inherit=True)
        self.job, self.plan = job, job["plan"]
        # What the code makes before the plan, outside every function: the names it gives, and its functions.
        self.made = {statement.name for statement in setup.body if isinstance(statement, ast.FunctionDef)} | {
            node.id for statement in setup.body if not isinstance(statement, ast.FunctionDef)
            for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        self.unknown = {name: tuple(row) for name, row in job["unknown"].items()}
        self.names = list(self.unknown)
        self.guess = {name: row[2] for name, row in self.unknown.items()}
        self.left, self.spent, self.record = PLAN, 0, []
        self.space, self.values, self.failed, self.cache = None, None, False, {}

    def step(self, cost=1):
        self.left -= cost
        if self.left < 0:
            raise Stopped
        return True

    def _spend(self):
        self.spent += PLAN - self.left
        self.left = PLAN
        if self.spent > ALL:
            raise ValueError(f"The code took more than {ALL:,} steps in all. Make the plan shorter, or give it fewer choices")

    def _ready(self):
        import builtins
        from scipy import stats

        ready = {name: getattr(builtins, name) for name in _PYTHON} | {name: getattr(math, name) for name in _MATHS - {"mean"}}
        laws = {name: _Law(getattr(stats, name), self.step) for name in LAWS}
        return {"__builtins__": {}, "_step": self.step, "_compare": compare, "mean": _mean, "need": self._need} | ready | laws | self.job["fixed"]

    def _need(self, place, kinds, sides):
        self.step()
        if kinds is None:
            held = bool(sides[0])
            self.record.append((place, held, None))
            return held
        held, gaps = compare(kinds, *sides), []
        for kind, a, b in zip(kinds, sides, sides[1:]):
            if kind not in _GAP or not (_number(a) and _number(b)):
                gaps = None
                break
            gaps.append((float(_GAP[kind](a, b)), kind))
        self.record.append((place, held, gaps))
        return held

    def _set(self, values):
        """Give the code's unknowns these values. The code runs again unless it reads them only inside functions."""
        if self.space is not None and values == self.values:
            return
        self.cache = {}
        if self.space is not None and self.job["fast"] and not self.failed:
            self.space.update(values)
            self.values = dict(values)
            return
        space = self._ready() | values
        try:
            exec(self.setup, space)
            self.failed = False
        except Stopped:
            raise ValueError(f"The code took more than {PLAN:,} steps before the plan. Look for a loop that never ends") from None
        except (ArithmeticError, ValueError):
            self.failed = True  # The code does not apply at these values, as when it divides by zero.
        finally:
            self._spend()
        # Every list, dict and set the code made before the plan, and every default of its functions, is the same for every
        # plan: none may carry what one plan did into the next.
        for name in self.made:
            if name in space and not callable(space[name]):
                space[name] = _frozen(space[name], name)
            elif callable(space.get(name)) and getattr(space[name], "__defaults__", None):
                space[name].__defaults__ = tuple(_frozen(value, f"a default of {name}") for value in space[name].__defaults__)
        self.space, self.values = space, dict(values)

    def run(self, plan, values):
        """The plan's result with the unknowns at these values, the needs it breaks, and by how much each need holds."""
        self._set(values)
        key = tuple(plan.values())
        if key in self.cache:
            return self.cache[key]
        if self.failed:
            return math.nan, (), None
        self.record = []
        try:
            value = self.space[self.plan](**plan)
        except Stopped:
            raise ValueError(f"One plan took more than {PLAN:,} steps. Look for a loop that never ends") from None
        except _Changed as change:
            raise ValueError(f"{self.plan} changes {change}, which lies outside it. Make a copy inside") from None
        except (ArithmeticError, ValueError):
            value = math.nan  # The code does not apply to this plan, as when it divides by zero.
        finally:
            self._spend()
        if not _number(value):
            raise ValueError(f"{self.plan} must return one number, the {self.job['result'].replace('_', ' ')}")
        value = float(value) if math.isfinite(value) else math.nan
        broken = tuple(sorted({place for place, held, _ in self.record if not held}))
        gaps = None if any(found is None for _, _, found in self.record) else [
            (place, gap, kind) for place, _, found in self.record for gap, kind in found]
        self.cache[key] = found = (value, broken, gaps)
        return found


class _Search:
    """The searches over plans and over unknowns."""

    def __init__(self, code, job):
        self.code, self.decide = code, job["decide"]
        self.order = list(self.decide)
        self.numeric = [name for name in self.order if "options" not in self.decide[name]]
        self.whole = np.array([bool(self.decide[name].get("whole")) for name in self.numeric], bool)
        self.low = np.array([self.decide[name]["low"] for name in self.numeric], float)
        self.high = np.array([self.decide[name]["high"] for name in self.numeric], float)
        self.combos = [dict(zip(names, values)) for names in [[name for name in self.order if name not in self.numeric]]
                       for values in product(*(self.decide[name]["options"] for name in names))]
        self.op, self.limit, self.scale = job["claim"][0], float(job["claim"][1]), float(job["scale"])
        # Results closer than a millionth of a millionth of the claim's scale count the same, so that a last bit another
        # computer may round apart never picks one plan, or one point, over another.
        self.tol = 1e-12 * max(abs(self.scale), abs(self.limit))
        self.better = 1 if self.op in (">", ">=") else -1  # The way the person wants the result to go.
        self.anyway = job["anyway"]
        self.straight = bool(job.get("linear"))  # Read from the code, never from where it was tried.
        self.small = job.get("small_worst") or {}
        self.points, self.seen = {}, []  # Every end a search of the unknowns found: the plan, the values and what it gave.

    # What counts as better.
    def meets(self, found, drop=()):
        value, broken, _ = found
        if any(place not in drop for place in broken) or not math.isfinite(value):
            return False
        if abs(value - self.limit) <= 1e-9 * self.scale:
            return self.op in ("<=", ">=")
        return value < self.limit if self.op == "<" else value <= self.limit if self.op == "<=" else value > self.limit if self.op == ">" else value >= self.limit

    def energy(self, found, drop=()):
        """Smaller is better: the result where every need holds, else how far the needs miss."""
        value, broken, gaps = found
        if not math.isfinite(value):
            return 4 * _HUGE
        if not any(place not in drop for place in broken):
            return self._level(-self.better * value)
        if gaps is None:
            return 2 * _HUGE
        return _HUGE + sum(abs(gap) if kind == "Eq" else max(0.0, -gap) for place, gap, kind in gaps if place not in drop)

    def plan(self, combo, x):
        numbers = {name: int(round(value)) if whole else float(value) for name, value, whole in zip(self.numeric, x, self.whole)}
        return {name: combo[name] if name in combo else numbers[name] for name in self.order}

    # The best plan with the unknowns at given values.
    def _every(self, combo, values, drop):
        grids = [np.arange(int(low), int(high) + 1) for low, high in zip(self.low, self.high)]
        best = None
        for x in product(*grids):
            found = self.code.run(self.plan(combo, x), values)
            # Plans that tie go by their values, the first in order: one later wins only by more than a last bit.
            if best is None or self.energy(found, drop) < best[0] - 1e-9 * (1 + abs(best[0])):
                best = self.energy(found, drop), np.array(x, float)
        return best[1]

    def _linear(self, combo, values, drop, named=False):
        """Where the code shows the result and every need to be straight lines in the numeric choices, milp finds the best
        exactly. The code shows it when no branch, comparison, min, max, abs or rounding touches a choice, as SciPy read
        it before the run; the lines' slopes are then probed at a few places and checked at more."""
        from scipy.optimize import Bounds, LinearConstraint, milp

        if not self.straight:
            return None
        n, span = len(self.numeric), self.high - self.low
        centre = np.where(self.whole, np.floor((self.low + self.high) / 2), (self.low + self.high) / 2)
        step = np.where(self.whole, np.maximum(1, np.floor(span / 4)), span / 4)

        def probe(x):
            value, _, gaps = self.code.run(self.plan(combo, x), values)
            return (value, None) if gaps is None else (value, gaps)

        f0, g0 = probe(centre)
        if not math.isfinite(f0) or g0 is None:
            return None
        places, kinds = [place for place, _, _ in g0], [kind for _, _, kind in g0]
        s0, slope, rows = np.array([gap for _, gap, _ in g0]), np.zeros(n), np.zeros((len(g0), n))
        for i in range(n):
            x = centre.copy()
            x[i] = min(x[i] + step[i], self.high[i])
            f, g = probe(x)
            if not math.isfinite(f) or g is None or [place for place, _, _ in g] != places or x[i] == centre[i]:
                return None
            slope[i], rows[:, i] = (f - f0) / (x[i] - centre[i]), (np.array([gap for _, gap, _ in g]) - s0) / (x[i] - centre[i])
        rng = np.random.default_rng(SEED + 7)
        reach_f = 1e-9 * (abs(f0) + abs(slope) @ span) + 1e-12
        reach_g = 1e-9 * (abs(s0) + abs(rows) @ span) + 1e-12
        for _ in range(2 * n + 2):
            x = rng.uniform(self.low, self.high)
            x = np.where(self.whole, np.round(x), x)
            f, g = probe(x)
            if not math.isfinite(f) or g is None or [place for place, _, _ in g] != places:
                return None
            if abs(f - f0 - slope @ (x - centre)) > reach_f or (abs(np.array([gap for _, gap, _ in g]) - s0 - rows @ (x - centre)) > reach_g).any():
                return None
        keep = [i for i, place in enumerate(places) if place not in drop]
        strict = np.array([kinds[i] in ("Lt", "Gt") for i in keep], bool)
        lower = rows[keep] @ centre - s0[keep] + np.where(strict, 1e-7 * (1 + abs(s0[keep])), 0.0)
        upper = np.where(np.array([kinds[i] == "Eq" for i in keep], bool), lower, np.inf)
        objective, bounds = -self.better * slope, Bounds(self.low, self.high)
        constraints = [LinearConstraint(rows[keep], lower, upper)] if keep else []
        found = milp(objective, integrality=self.whole.astype(int), bounds=bounds, constraints=constraints or None,
                     options=dict(node_limit=NODES))
        if found.x is None:
            return "none" if found.status == 2 else None
        # Plans that tie go by their values, the lowest of each choice in turn: never by the order the solver met them in.
        # Only the plan named needs it; elsewhere only its value is read.
        status, x = found.status, found.x
        constraints.append(LinearConstraint(objective, -np.inf, found.fun + 1e-9 * (1 + abs(found.fun))))
        for i in range(n if named else 0):
            pick = np.eye(n)[i]
            lowest = milp(pick, integrality=self.whole.astype(int), bounds=bounds, constraints=constraints, options=dict(node_limit=NODES))
            if lowest.x is None:
                break
            status, x = max(status, lowest.status), lowest.x
            value = round(x[i]) if self.whole[i] else x[i]
            spare = 0.0 if self.whole[i] else 1e-9 * (1 + abs(value))
            constraints.append(LinearConstraint(pick, value - spare, value + spare))
        found.status = status
        x = np.clip(np.where(self.whole, np.round(x), x), self.low, self.high)
        value, broken, _ = self.code.run(self.plan(combo, x), values)
        if any(place not in drop for place in broken) or abs(value - f0 - slope @ (x - centre)) > 1e-6 * (abs(f0) + abs(slope) @ span) + 1e-9:
            return None
        return x, "proved" if found.status == 0 else "branches"

    def _polish(self, energy, x, budget=400):
        """Steps along each choice that halve until nothing better is near."""
        x = np.array(x, float)
        best, step, spent = energy(x), np.where(self.whole, np.maximum(1, np.floor((self.high - self.low) / 8)), (self.high - self.low) / 8), 0
        while spent < budget:
            moved = False
            for i in range(len(x)):
                for direction in (1, -1):
                    y = x.copy()
                    y[i] = np.clip(x[i] + direction * step[i], self.low[i], self.high[i])
                    if self.whole[i]:
                        y[i] = round(y[i])
                    if y[i] == x[i]:
                        continue
                    spent += 1
                    if (found := energy(y)) < best:
                        x, best, moved = y, found, True
                        break
            if not moved:
                if ((step <= 1) & self.whole | (step < 1e-7 * (self.high - self.low)) & ~self.whole).all():
                    break
                step = np.where(self.whole, np.maximum(1, np.floor(step / 2)), step / 2)
        return x

    def _numbers(self, combo, values, drop, start, effort, named=False):
        """The best numeric choices for one combination of options. Where the plan is the one named, plans that tie go
        by a fixed rule."""
        def energy(x):
            return self.energy(self.code.run(self.plan(combo, x), values), drop)

        if not self.numeric:
            return np.zeros(0), "every"
        if self.whole.all() and math.prod(self.high - self.low + 1) <= (GRID if effort == "full" else 256):
            return self._every(combo, values, drop), "every"
        linear = self._linear(combo, values, drop, named)
        if isinstance(linear, tuple):
            return linear
        if effort == "full" or start is None:
            from scipy.optimize import differential_evolution

            x0 = start if start is not None else np.where(self.whole, np.floor((self.low + self.high) / 2), (self.low + self.high) / 2)
            found = differential_evolution(energy, list(zip(self.low, self.high)), integrality=self.whole, seed=SEED, x0=x0,
                                           maxiter=60 if len(self.combos) <= 4 else 20, popsize=15, tol=0, atol=0, polish=False,
                                           init="latinhypercube")
            start = np.where(self.whole, np.round(found.x), found.x)
        return self._polish(energy, start), "search"

    def best(self, values, drop=(), starts=None, effort="full", prefer=None, careful=False):
        """The best plan with the unknowns at these values: every combination of options, each with its best numbers.

        Plans that tie go by how bad the worst of a few fixed cases is for them, where careful; else the one preferred,
        such as the best at the last setting, stays."""
        found, numbers = [], {}
        for number, combo in enumerate(self.combos):
            x, how = self._numbers(combo, values, drop, (starts or {}).get(number), effort, named=careful)
            numbers[number] = x
            result = self.code.run(self.plan(combo, x), values)
            found.append([self.energy(result, drop), number, x, result, how])
        top = min(item[0] for item in found)
        tied = [item for item in found if item[0] - top <= 1e-9 * (1 + abs(top))]
        if careful and top < _HUGE:
            for item in tied:
                if self.numeric:
                    item[2] = self._polish(lambda x, combo=self.combos[item[1]]: self._careful(combo, x, values, top), item[2], budget=300)
                    numbers[item[1]] = item[2]
                    item[3] = self.code.run(self.plan(self.combos[item[1]], item[2]), values)
            worst = {item[1]: self.bad(self.extremes(self.plan(self.combos[item[1]], item[2]), {}, ("worst",))["worst"][0]) for item in tied}
            tied.sort(key=lambda item: (math.inf if math.isnan(worst[item[1]]) else worst[item[1]], item[1]))
        elif prefer is not None:
            tied.sort(key=lambda item: (item[1] != prefer, item[1]))
        _, number, x, result, how = tied[0]
        hows = {item[4] for item in found}
        how = "search" if "search" in hows else "branches" if "branches" in hows else "every" if hows == {"every"} else "proved"
        return self.plan(self.combos[number], x), result, how, numbers, number

    def _careful(self, combo, x, values, top):
        """For plans as good as the best if things go as expected: how bad the worst of a few fixed cases is."""
        plan = self.plan(combo, x)
        expected = self.energy(self.code.run(plan, values))
        if expected - top > 1e-9 * (1 + abs(top)):
            return _HUGE + expected - top
        if not self.code.names:
            return expected
        low, high, points = self._start(self.code.names)
        cases = np.concatenate([points[:17], points[-8:]])
        bad = [self.bad(self.code.run(plan, self.code.guess | dict(zip(self.code.names, map(float, case))))) for case in cases]
        return max(math.inf if math.isnan(value) else value for value in bad)

    # The best and the worst over the unknowns, with a plan fixed.
    def _start(self, free):
        if tuple(free) not in self.points:
            low, high = (np.array([self.code.unknown[name][end] for name in free]) for end in (0, 1))
            k = len(free)
            corners = np.array(list(product((0.0, 1.0), repeat=k))) if 2**k <= 32 else np.random.default_rng(SEED + 11).integers(0, 2, (32, k))
            even = np.random.default_rng(SEED + 13).random((32, k))
            guess = np.array([[(self.code.guess[name] - lo) / (hi - lo) for name, lo, hi in zip(free, low, high)]])
            self.points[tuple(free)] = low, high, low + np.concatenate([guess, corners, even]) * (high - low)
        return self.points[tuple(free)]

    def bad(self, found, drop=()):
        """How bad a result is for the claim: larger is worse, and a broken need is worst of all."""
        value, broken, _ = found
        if any(place not in drop for place in broken):
            return math.inf
        return self._level(-self.better * value) if math.isfinite(value) else math.nan

    def _level(self, value):
        """A result in steps of the smallest difference that counts. Far beyond them a float's own steps are coarser."""
        steps = value / self.tol if self.tol else math.inf
        return round(steps) * self.tol + 0.0 if abs(steps) < 1e15 else value

    def _more(self, free, low, high):
        """Places every search of these unknowns tries too: with more than five, where every corner is no longer tried,
        each one low and each one high; and wherever they are, the small model's own worst case."""
        more = [low.copy(), high.copy()] if 2 ** len(free) > 32 else []
        if any(name in self.small for name in free):
            more.append(np.array([self.small.get(name, self.code.guess[name]) for name in free], float))
        return more

    def extremes(self, plan, held, ends=("best", "worst")):
        """The best and the worst result a search of the unknowns finds for one plan, with some unknowns held."""
        free = [name for name in self.code.names if name not in held]
        base = self.code.guess | held
        if not free:
            found = self.code.run(plan, base)
            self.seen.append((dict(plan), dict(base), found))
            return {end: (found, {}) for end in ends}
        low, high, points = self._start(free)
        tried = [(point, self.code.run(plan, base | dict(zip(free, map(float, point))))) for point in [*points, *self._more(free, low, high)]]
        rng, out = np.random.default_rng(SEED + 17), {}
        for end in ends:
            def score(found, end=end):
                bad = self.bad(found)
                return math.inf if math.isnan(bad) else -bad if end == "worst" else bad

            ranked = sorted(range(len(tried)), key=lambda i: (score(tried[i][1]), i))[:4]
            centres = [tried[i] for i in ranked]
            for step in range(8):
                if score(min(centres, key=lambda item: score(item[1]))[1]) == -math.inf:
                    break  # A broken need is as bad as it gets.
                for c, (point, found) in enumerate(centres):
                    cloud = np.clip(point + rng.standard_normal((8, len(free))) * (0.25 * 0.6**step) * (high - low), low, high)
                    cloud = np.where(abs(cloud - low) < 1e-5 * (high - low), low, np.where(abs(cloud - high) < 1e-5 * (high - low), high, cloud))
                    for other in cloud:
                        again = self.code.run(plan, base | dict(zip(free, map(float, other))))
                        if score(again) < score(centres[c][1]):
                            centres[c] = (other, again)
            point, found = min(centres, key=lambda item: score(item[1]))
            out[end] = (found, dict(zip(free, map(float, point))))
            self.seen.append((dict(plan), base | out[end][1], found))
        return out

    # One quantity at a time.
    def settings(self, name):
        if name in self.decide:
            row = self.decide[name]
            if "options" in row:
                return list(row["options"])
            if row.get("whole"):
                return sorted({int(round(value)) for value in np.linspace(row["low"], row["high"], REACH)})
            return [float(value) for value in np.linspace(row["low"], row["high"], REACH)]
        low, high, _ = self.code.unknown[name]
        return [float(value) for value in np.linspace(low, high, REACH)]

    def held(self, name, value, plan, ends=("best", "worst")):
        if name in self.decide:
            return self.extremes(plan | {name: value}, {}, ends)
        return self.extremes(plan, {name: value}, ends)

    def stretches(self, rows, plan):
        """Where even the worst found meets the claim, as stretches of each range, and the options that meet. Every point
        a search found failing counts as a setting that fails, so no stretch holds one: with the plan itself, for every
        quantity; with one choice moved, for that choice. Between two neighbouring settings that meet, the middle is
        searched too, and each edge is halved to a thousandth of the range, or to the next whole number, nearest the
        plan and the best guesses first, while CHECKS held searches last. Returns the stretches, and the quantities left
        with points between their settings unsearched."""
        known = {name: {} for name in rows}  # Each value held, with the worst found there.

        def note(name, value, found):
            here = known[name].get(value)
            if here is None or (self.meets(here) and not self.meets(found)) or self.bad(found) > self.bad(here):
                known[name][value] = found

        def spread(start):
            for seen, values, found in self.seen[start:]:
                if self.meets(found):
                    continue
                moved = [name for name in self.order if seen[name] != plan[name]]
                if not moved:
                    for name in rows:
                        note(name, plan[name] if name in self.decide else values[name], found)
                elif len(moved) == 1 and moved[0] in rows:
                    note(moved[0], seen[moved[0]], found)

        for name, row in rows.items():
            for value, found in row:
                note(name, value, found["worst"][0])
        spread(0)
        numeric = [name for name in rows if "options" not in self.decide.get(name, {})]
        whole = {name: bool(self.decide.get(name, {}).get("whole")) for name in numeric}
        ends = {name: (self.decide[name]["low"], self.decide[name]["high"]) if name in self.decide else self.code.unknown[name][:2] for name in numeric}
        width = {name: ends[name][1] - ends[name][0] for name in numeric}
        guess = {name: plan[name] if name in self.decide else self.code.guess[name] for name in numeric}

        def nearest(between):
            """Middles of neighbouring values that between picks, nearest the plan and the best guesses first."""
            out = []
            for i, name in enumerate(numeric):
                seen = sorted((value, self.meets(found)) for value, found in known[name].items())
                for (a, ok), (b, also) in zip(seen, seen[1:]):
                    if between(ok, also) and (b - a > 1 if whole[name] else b - a > FINE * width[name]):
                        middle = (a + b) // 2 if whole[name] else (a + b) / 2
                        out.append((abs(middle - guess[name]) / width[name], i, middle, name))
            return sorted(out)

        def check(items):
            start = len(self.seen)
            for name, value in items:
                note(name, value, self.held(name, value, plan, ("worst",))["worst"][0])
            spread(start)

        middles = nearest(lambda ok, also: ok and also)
        check([(name, value) for _, _, value, name in middles[:CHECKS]])
        left, unchecked = CHECKS - min(len(middles), CHECKS), {name for *_, name in middles[CHECKS:]}
        edges = nearest(lambda ok, also: ok != also)
        while edges and left:
            take = edges[:min(left, 16)]
            check([(name, value) for _, _, value, name in take])
            left -= len(take)
            edges = nearest(lambda ok, also: ok != also)
        holds = {}
        for name, row in rows.items():
            # Each setting's bar keeps the worst found there: its own search's, or a worse point another search found.
            for i, (value, found) in enumerate(row):
                if known[name][value] is not found["worst"][0]:
                    row[i] = (value, found | {"worst": (known[name][value], found["worst"][1])})
            if name not in numeric:
                holds[name] = [value for value, _ in row if self.meets(known[name][value])]
                continue
            runs, start = [], None
            for value, found in sorted(known[name].items()):
                if self.meets(found):
                    start, last = value if start is None else start, value
                elif start is not None:
                    runs.append([start, last])
                    start = None
            holds[name] = runs + ([[start, last]] if start is not None else [])
        return holds, [name for name in rows if name in unchecked or any(other == name for *_, other in edges)]


def _said(found):
    value, broken, _ = found
    return [value if math.isfinite(value) else None, list(broken)]


def work(job):
    """Everything SciPy finds with the code, for the parent process to read."""
    code = _Code(job)
    search = _Search(code, job)
    guess = code.guess
    plan, result, how, numbers, number = search.best(guess, careful=True)
    anyway = {name: job["anyway"][name] for name in search.order}
    mine = code.run(anyway, guess)
    # What they would do anyway comes first among plans that tie if things go as expected, unless the best plan does better
    # at the worst a search finds, the way the claim wants the result to go.
    top = search.energy(result)
    if plan != anyway and not mine[1] and search.energy(mine) <= top + 1e-9 * (1 + abs(top)):
        ours, theirs = (search.bad(search.extremes(one, {}, ("worst",))["worst"][0]) for one in (plan, anyway))
        if not theirs - ours > 1e-9 * (1 + abs(theirs)):  # Better by more than a last bit, or what they would do anyway stays.
            plan, result = dict(anyway), mine
            number = next(i for i, combo in enumerate(search.combos) if all(anyway[key] == value for key, value in combo.items()))
            numbers = dict(numbers) | {number: np.array([anyway[name] for name in search.numeric], float)}
    feasible = not result[1]
    # How forgiving: where each choice may go, the others at the best plan, and the claim still holds if things go as expected.
    forgiving, why, short = {}, {}, []
    for name in search.order:
        # The best plan's own setting is among those tried, so the stretch around it is found from it.
        values = search.settings(name) if name not in search.numeric else sorted({*search.settings(name), plan[name]})
        row = [(value, {"worst": (code.run(plan | {name: value}, guess), {})}) for value in values]
        if name in search.numeric:
            forgiving[name], why[name], ran_out = _forgiving(search, name, row, plan, guess)
            short += [name] if ran_out else []
        else:
            forgiving[name] = [value for value, found in row if search.meets(found["worst"][0])]
    # What each need costs: the best plan without it.
    needs = []
    for place, text in enumerate(job["needs"]):
        gaps = [gap for at, gap, _ in result[2] or () if at == place]
        loose, cost = None, None
        if feasible and (not gaps or min(abs(gap) for gap in gaps) <= 1e-6 * (1 + abs(result[0]))):
            free, freed, _, _, _ = search.best(guess, drop=(place,), starts=numbers, effort="local" if how == "search" else "full")
            cost = search.better * (freed[0] - result[0]) if math.isfinite(freed[0]) else None
            loose = [free[name] for name in search.order]
        needs.append(dict(text=text, gap=min(gaps, key=abs) if gaps else None, cost=cost, without=loose))
    # Only the end of a range stops a choice that keeps improving towards it.
    edges = []
    for i, name in enumerate(search.numeric):
        for end in (search.low[i], search.high[i]):
            if feasible and plan[name] == (int(end) if search.whole[i] else end):
                inward = end + (1 if search.whole[i] else (search.high[i] - search.low[i]) / 100) * (1 if end == search.low[i] else -1)
                moved = code.run(plan | {name: int(inward) if search.whole[i] else float(inward)}, guess)
                if search.energy(moved) > search.energy(result):
                    edges.append(name)
    # Where it flips: the best plan again at 15 settings of each unknown, the others at their best guess, the unknowns that
    # move the result most first, while FLIPS best plans last. Where its options change, or it stops meeting the claim,
    # halving finds the turn.
    swing = {}
    for name in code.names:
        low, high, _ = code.unknown[name]
        ends = [code.run(plan, guess | {name: end})[0] for end in (low, high)]
        swing[name] = abs(ends[1] - ends[0]) if all(map(math.isfinite, ends)) else math.inf
    flips, left = {}, FLIPS
    for name in sorted(code.names, key=lambda name: (-swing[name], code.names.index(name))):
        settings = search.settings(name)
        if left < len(settings):
            break
        turns = []

        def again(value, last):
            other, found, _, starts, chosen = search.best(guess | {name: value}, starts=last[0], effort="local", prefer=last[1])
            return [value, [other[key] for key in search.order], _said(found), search.meets(found)], (starts, chosen)

        # From the best guess outwards, so that each setting starts from the best plan of its neighbour.
        middle = min(range(len(settings)), key=lambda i: abs(settings[i] - guess[name]))
        found = {}
        for side in (range(middle, len(settings)), range(middle, -1, -1)):
            last = (numbers, number)
            for i in side:
                if i not in found:
                    left -= 1
                found[i], last = again(settings[i], last)
        rows = [found[i] for i in range(len(settings))]
        for one, other in zip(rows, rows[1:]):
            if _turned(search, one, other):
                inside, outside = one, other
                for _ in range(min(8, max(0, left))):
                    left -= 1
                    middle_row, _ = again((inside[0] + outside[0]) / 2, (numbers, number))
                    inside, outside = (middle_row, outside) if not _turned(search, inside, middle_row) else (inside, middle_row)
                turns.append(dict(at=outside[0], before=inside[1], after=outside[1], meets=[inside[3], outside[3]]))
        flips[name] = dict(rows=rows, turns=turns)
    # The reach: each quantity held at 15 settings, the best and the worst a search of the unknowns finds there. What the
    # best plan and what they would do anyway give across every range comes first, so that no stretch holds a point either
    # found failing.
    overall = search.extremes(plan, {})
    theirs = search.extremes(anyway, {})
    rows = {name: [(value, search.held(name, value, plan)) for value in search.settings(name)] for name in [*search.order, *code.names]}
    holds, rough = search.stretches(rows, plan)
    reach = {name: [[value, *_said(found["best"][0]), *_said(found["worst"][0])] for value, found in row] for name, row in rows.items()}
    meets = {name: [search.meets(found["worst"][0]) for _, found in row] for name, row in rows.items()}
    # The plan they would follow anyway, held the same way across each unknown, where it is not the best plan.
    anyway_reach, anyway_meets = {}, {}
    if any(anyway[name] != plan[name] for name in search.order):
        for name in code.names:
            row = [(value, search.held(name, value, anyway)) for value in search.settings(name)]
            anyway_reach[name] = [[value, *_said(found["best"][0]), *_said(found["worst"][0])] for value, found in row]
            anyway_meets[name] = [search.meets(found["worst"][0]) for _, found in row]
    # The best and the worst found for each plan in any search: over every range, or with one quantity held. The status
    # rests on the worst of them.
    def ends(one, found):
        out = dict(found)
        for seen, values, result in search.seen:
            bad = search.bad(result)
            if math.isnan(bad) or any(seen.get(key) != one[key] for key in search.order):
                continue
            point = {name: values[name] for name in code.names}
            if not bad <= search.bad(out["worst"][0]):
                out["worst"] = (result, point)
            if not bad >= search.bad(out["best"][0]):
                out["best"] = (result, point)
        return out

    overall, theirs = ends(plan, overall), ends(anyway, theirs)
    # The plan they would follow anyway, at the small model's own draws, for the common check.
    draws = job["draws"]
    results = [_said(code.run(anyway, guess | {name: values[i] for name, values in draws.items()}))[0]
               for i in range(len(next(iter(draws.values()), [])))] if draws else [mine[0]]
    return dict(
        plan=[plan[name] for name in search.order], value=_said(result), how=how, anyway=_said(mine),
        forgiving=forgiving, why=why, short=short, needs=needs, edges=edges, flips=flips, reach=reach, holds=holds, rough=rough, checks=CHECKS,
        anyway_reach=anyway_reach, anyway_meets=anyway_meets,
        worst=dict(plan=[*_said(overall["worst"][0]), overall["worst"][1]], anyway=[*_said(theirs["worst"][0]), theirs["worst"][1]]),
        best=dict(plan=[*_said(overall["best"][0]), overall["best"][1]], anyway=[*_said(theirs["best"][0]), theirs["best"][1]]),
        meets=dict(plan=search.meets(overall["worst"][0]), anyway=search.meets(theirs["worst"][0]),
                   expected=search.meets(result), anyway_expected=search.meets(mine)),
        results=results, meets_rows=meets, steps=code.spent)


def _turned(search, one, other):
    """Whether the best plan picks another option, or stops or starts meeting the claim, between two settings."""
    options = [i for i, name in enumerate(search.order) if name not in search.numeric]
    return one[3] != other[3] or any(one[1][i] != other[1][i] for i in options)


def _forgiving(search, name, row, plan, guess):
    """Where one numeric choice may go, the others at the best plan, and the claim still holds if things go as expected. With
    each edge inside the range, the needs it breaks just past it. Between two neighbouring settings that hold, the middle
    is tried too, and each edge is halved, while TRIED runs last. Returns the stretches, the edges, and whether the runs
    ran out."""
    code, whole = search.code, search.decide[name].get("whole")
    known = {value: search.meets(found["worst"][0]) for value, found in row}
    left, short, why = [TRIED], [False], []

    def ok(value):
        left[0] -= 1
        return search.meets(code.run(plan | {name: int(value) if whole else float(value)}, guess))

    seen = sorted(known)
    for a, b in zip(seen, seen[1:]):
        if known[a] and known[b] and (b - a > 1 if whole else True):
            if left[0] <= 0:
                short[0] = True
                break
            middle = (a + b) // 2 if whole else (a + b) / 2
            known[middle] = ok(middle)

    def edge(inside, outside):
        # Fine enough that an edge the sentence names is the edge itself, to a billionth of the range.
        for _ in range(40 if whole else 30):
            middle = (inside + outside) // 2 if whole else (inside + outside) / 2
            if middle in (inside, outside):
                break
            if left[0] <= 0:
                short[0] = True
                break
            inside, outside = (middle, outside) if ok(middle) else (inside, middle)
        why.append([inside, sorted(code.run(plan | {name: int(outside) if whole else float(outside)}, guess)[1]), outside])
        return inside

    values, found, start = sorted(known), [], None
    for i, value in enumerate([*values, None]):
        held = value is not None and known[value]
        if held and start is None:
            start = i
        elif not held and start is not None:
            found.append([values[start] if start == 0 else edge(values[start], values[start - 1]),
                          values[i - 1] if i == len(values) else edge(values[i - 1], values[i])])
            start = None
    return found, why, short[0]
