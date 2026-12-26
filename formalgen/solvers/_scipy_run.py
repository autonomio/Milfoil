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
from types import FunctionType

import numpy as np

from ..fuller_run import _MATHS, _PYTHON, Stopped, _Rewrite, check, compare, walked
from ..small_model import SEED


REACH = 15  # Settings of each quantity held.
PLAN = 20_000  # Steps for one plan with one set of values.
ALL = 60_000_000  # Steps for everything SciPy does with the code.
NODES = 20_000  # Branches milp may open for whole numbers, in one call.
BRANCHES = 100_000  # Branches milp may open in all, every call together: past them, a search takes over.
GRID = 4_096  # Plans of whole numbers few enough to try every one.
CHECKS = 120  # Held searches between and round the settings: midpoints first, then halving, nearest the plan and the guesses first.
FINE = 1e-3  # Halving a stretch's edge stops at a thousandth of the range, or at the next whole number.
TRIED = 400  # Runs of the plan, as expected, for how far one choice may go: midpoints first, then halving.
FLIPS = 240  # Best plans worked out again for where the best plan flips, the unknowns that move the result most first.
SHOWN = 12  # Unknowns the page holds at their settings, those that move the result most: every one is searched.
LISTED = 2  # Needs a bar names among those its worst breaks, beside how many it breaks.
STRETCHES = 8  # Stretches the page is handed for one quantity, nearest the plan or the best guess first.
# What one held search may cost at most: every point it tries, each with the code run again before the plan.
HELD = (1 + 32 + 32 + 3 + 8 * 4 * 8) * 2 * PLAN
LAWS = ("binom", "norm", "poisson")
USES = ("cdf", "pdf", "pmf", "ppf", "sf")
_GAP = {"Lt": lambda a, b: b - a, "LtE": lambda a, b: b - a, "Gt": lambda a, b: a - b, "GtE": lambda a, b: a - b,
        "Eq": lambda a, b: a - b}
_HUGE = 1e150  # Above every plan that keeps the needs, and squared still a float.
_FAR = 1e100  # Past this either way, a kept plan weighs by the logarithm of its result: at most about 5e102.


def written(row, value, extra=0):
    """A choice's setting as the words write it, with extra digits more than its range is shown at: an option or a whole
    number as it is, a value that sits on the step or one a tenth as fine as it is, else rounded to that step."""
    if "options" in row:
        return value
    if row.get("whole"):
        return int(round(value))
    digits = 2 + extra - math.floor(math.log10(row["high"] - row["low"]))
    for more in (0, 1):
        scale = 10.0 ** (digits + more)
        if abs(value * scale - round(value * scale)) < 1e-3:
            return round(value * scale) / scale + 0.0
    return round(float(value), digits) + 0.0


def _level(gap, width):
    """How many halvings of its range a gap between two settings is: a wider gap is searched before a narrower one."""
    return math.floor(math.log2(width / gap) + 1e-9)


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


class _Spent(Exception):
    """The code made something before the plan that the first plan to read it would use up, as a generator or a zip."""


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


_VIEWS = {type({}.keys()): dict.keys, type({}.values()): dict.values, type({}.items()): dict.items}


def _frozen(value, name, made=None):
    """What the code made outside the plan, with every list, dict and set in it one that the plan cannot change. However
    the plan reaches it, through a name of its own, a view of a dict or another function, a change is refused. A function
    keeps its own: its defaults, and what a function written inside another keeps of it. made holds what is frozen
    already, so that a list or dict that holds itself, or one reached twice, is frozen once."""
    made = {} if made is None else made
    if id(value) in made:
        return made[id(value)][1]
    if isinstance(value, (list, dict, set)):
        frozen = (_List if isinstance(value, list) else _Dict if isinstance(value, dict) else _Set)()
        frozen.name, made[id(value)] = name, (value, frozen)
        if isinstance(value, list):
            list.extend(frozen, [_frozen(item, name, made) for item in value])
        elif isinstance(value, dict):
            dict.update(frozen, {_frozen(key, name, made): _frozen(item, name, made) for key, item in value.items()})
        else:  # A generator or a zip can sit in a set, or key a dict.
            set.update(frozen, [_frozen(item, name, made) for item in value])
        return frozen
    if type(value) in _VIEWS:  # A view of a dict reads the dict it was made from: it reads a frozen one instead.
        whole = _frozen(dict(value.mapping), name, made)
        made[id(value)] = value, _VIEWS[type(value)](whole)
        return made[id(value)][1]
    if isinstance(value, (tuple, frozenset)):
        made[id(value)] = value, type(value)(_frozen(item, name, made) for item in value)
        return made[id(value)][1]
    if hasattr(value, "__next__"):
        raise _Spent(name)
    if isinstance(value, FunctionType):
        made[id(value)] = value, value  # A function that calls itself keeps itself.
        own = f"a default of {value.__name__}"
        if value.__defaults__:
            value.__defaults__ = tuple(_frozen(item, own, made) for item in value.__defaults__)
        if value.__kwdefaults__:
            value.__kwdefaults__ = {key: _frozen(item, own, made) for key, item in value.__kwdefaults__.items()}
        for cell in value.__closure__ or ():
            try:
                kept = cell.cell_contents
            except ValueError:  # Not given yet.
                continue
            cell.cell_contents = _frozen(kept, f"what {value.__name__} keeps", made)
    return value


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

    def step(self, cost=1, *given):
        """Take cost steps, and one for each item of what a built-in is about to walk, which it hands back."""
        self.left -= cost
        for value in given:
            self.left, value = walked(self.left, value)
        if self.left < 0:
            raise Stopped
        return value if given else True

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
        # Every list, dict and set the code made before the plan, and all its functions keep, is the same for every plan:
        # none may carry what one plan did into the next.
        for name in self.made:
            try:
                if name in space:
                    space[name] = _frozen(space[name], name)
            except _Spent as spent:
                raise ValueError(f"{spent} is made before the plan, and the first plan to read it would use it up for every plan after. "
                                 "Make it inside the plan, or make a list of it") from None
            except RecursionError:
                raise ValueError(f"{name} is made before the plan with lists, dicts or sets inside each other too deeply for SciPy "
                                 "to keep it the same for every plan. Make it flatter") from None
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
        self.branches = BRANCHES

    # What counts as better.
    def meets(self, found, drop=()):
        value, broken, _ = found
        if any(place not in drop for place in broken) or not math.isfinite(value):
            return False
        if abs(value - self.limit) <= 1e-9 * self.scale:
            return self.op in ("<=", ">=")
        return value < self.limit if self.op == "<" else value <= self.limit if self.op == "<=" else value > self.limit if self.op == ">" else value >= self.limit

    def energy(self, found, drop=()):
        """Smaller is better: the result where every need holds, else how far the needs miss, above every plan that keeps
        them. The miss counts through a logarithm: added to a weight that large, it would be lost to rounding, and every
        plan that breaks a need would weigh the same, so that nothing leads a search towards one that keeps it. A plan
        that keeps every need weighs less than one that breaks one however far its result goes, in the same order."""
        value, broken, gaps = found
        if not math.isfinite(value):
            return 32 * _HUGE
        if not any(place not in drop for place in broken):
            kept = self._level(-self.better * value)
            return kept if abs(kept) <= _FAR else math.copysign(_FAR * (1 + math.log(abs(kept) / _FAR)), kept)
        miss = math.inf if gaps is None else sum(abs(gap) if kind == "Eq" else max(0.0, -gap) for place, gap, kind in gaps if place not in drop)
        return _HUGE * (1 + math.log1p(miss) / 64) if miss < math.inf else 16 * _HUGE  # Below 13 times it for any miss a float holds.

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

        def solve(cost):
            limit = min(NODES, self.branches)
            if limit < 1:
                return None, False
            found = milp(cost, integrality=self.whole.astype(int), bounds=bounds, constraints=constraints or None,
                         options=dict(node_limit=limit, mip_rel_gap=0))
            # Every branch counts against all milp may open; one it does not report counts as the most it may.
            self.branches -= limit if found.mip_node_count is None and self.whole.any() else found.mip_node_count or 0
            # Proved only where HiGHS closed the gap between the best it found and its bound on anything better: by
            # default it stops a ten-thousandth short, at a plan its own search path picks.
            return found, found.status == 0 and (found.mip_gap is None or found.mip_gap <= 1e-9)

        found, proved = solve(objective)
        if found is None:
            return None
        if found.x is None:
            return "none" if found.status == 2 else None
        # Plans that tie go by their values, the lowest of each choice in turn: never by the order the solver met them in.
        # Only the plan named needs it; elsewhere only its value is read. A tie it cannot settle leaves a plan found.
        x = found.x
        constraints.append(LinearConstraint(objective, -np.inf, found.fun + 1e-9 * (1 + abs(found.fun))))
        for i in range(n if named else 0):
            pick = np.eye(n)[i]
            lowest, settled = solve(pick)
            if lowest is None or lowest.x is None:
                proved = False
                break
            proved, x = proved and settled, lowest.x
            value = round(x[i]) if self.whole[i] else x[i]
            spare = 0.0 if self.whole[i] else 1e-9 * (1 + abs(value))
            constraints.append(LinearConstraint(pick, value - spare, value + spare))
        x = np.clip(np.where(self.whole, np.round(x), x), self.low, self.high)
        value, broken, _ = self.code.run(self.plan(combo, x), values)
        if any(place not in drop for place in broken) or abs(value - f0 - slope @ (x - centre)) > 1e-6 * (abs(f0) + abs(slope) @ span) + 1e-9:
            return None
        return x, "proved" if proved else "branches"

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
        """For plans as good as the best if things go as expected: how bad the worst of a few fixed cases is. Any other
        plan weighs more than all of them, even those whose worst case breaks a need, so the tie is only ever broken
        among plans that tie."""
        plan = self.plan(combo, x)
        expected = self.energy(self.code.run(plan, values))
        if expected - top > 1e-9 * (1 + abs(top)):
            return math.inf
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
        """Where even the worst found meets the claim: the first midpoints between the settings, and each edge halved."""
        found = _Stretches(self, rows, plan)
        found.first()
        return found


class _Stretches:
    """Where even the worst found meets the claim, as stretches of each range, and the options that meet. Every point a
    search found failing counts as a setting that fails, so no stretch holds one: with the plan itself, for every
    quantity; with one choice moved, for that choice. Between two neighbouring settings that meet, the middle is searched
    too, and each edge is halved to a thousandth of the range, or to the next whole number, nearest the plan and the best
    guesses first. What is left of the CHECKS held searches, once the rest of the work is done and while the steps left
    allow, goes between the settings that meet, the widest gaps first, each edge it finds halved before the next."""

    def __init__(self, search, rows, plan):
        self.search, self.rows, self.plan, self.left = search, rows, plan, CHECKS
        self.known = {name: {} for name in rows}  # Each value held, with the worst found there.
        self.numeric = [name for name in rows if "options" not in search.decide.get(name, {})]
        self.whole = {name: bool(search.decide.get(name, {}).get("whole")) for name in self.numeric}
        ends = {name: (search.decide[name]["low"], search.decide[name]["high"]) if name in search.decide else search.code.unknown[name][:2]
                for name in self.numeric}
        self.width = {name: ends[name][1] - ends[name][0] for name in self.numeric}
        self.guess = {name: plan[name] if name in search.decide else search.code.guess[name] for name in self.numeric}
        for name, row in rows.items():
            for value, found in row:
                self.note(name, value, found["worst"][0])
        self.spread()

    def note(self, name, value, found):
        here, search = self.known[name].get(value), self.search
        if here is None or (search.meets(here) and not search.meets(found)) or search.bad(found) > search.bad(here):
            self.known[name][value] = found

    def spread(self):
        """Every point a search found failing since the last look, as a setting of what it held."""
        search, plan = self.search, self.plan
        for seen, values, found in search.seen[getattr(self, "looked", 0):]:
            if search.meets(found):
                continue
            moved = [name for name in search.order if seen[name] != plan[name]]
            if not moved:
                for name in self.rows:
                    self.note(name, plan[name] if name in search.decide else values[name], found)
            elif len(moved) == 1 and moved[0] in self.rows:
                self.note(moved[0], seen[moved[0]], found)
        self.looked = len(search.seen)

    def nearest(self, between):
        """Middles of neighbouring values that between picks: the widest gaps first, as each halving makes them, and among
        them nearest the plan and the best guesses."""
        out = []
        for i, name in enumerate(self.numeric):
            seen = sorted((value, self.search.meets(found)) for value, found in self.known[name].items())
            for (a, ok), (b, also) in zip(seen, seen[1:]):
                if between(ok, also) and (b - a > 1 if self.whole[name] else b - a > FINE * self.width[name]):
                    middle = (a + b) // 2 if self.whole[name] else (a + b) / 2
                    out.append((_level(b - a, self.width[name]), abs(middle - self.guess[name]) / self.width[name], i, middle, name))
        return sorted(out)

    def check(self, items):
        for *_, value, name in items:
            self.note(name, value, self.search.held(name, value, self.plan, ("worst",))["worst"][0])
            self.left -= 1
        self.spread()

    def first(self):
        middles = self.nearest(_meeting)
        take = middles[:self.left]
        self.check(take)
        self.unchecked = {name for *_, name in middles[len(take):]}
        while self.left and (edges := self.nearest(_edge)):
            self.check(edges[:min(self.left, 16)])

    def more(self, afford):
        """What is left of the checks, while afford says the steps left pay for one more held search at its dearest:
        each edge halved first, then the next midpoint between settings that meet, breadth-first."""
        self.spread()
        while self.left and afford() and (take := self.nearest(_edge)[:1] or self.nearest(_meeting)[:1]):
            self.check(take)

    def result(self, shown):
        """The stretches of the quantities shown, at most STRETCHES each, nearest the plan or the best guess first, and
        those left with a first midpoint unsearched or an edge coarser than a thousandth of the range."""
        search, holds = self.search, {}
        for name, row in self.rows.items():
            # Each setting's bar keeps the worst found there: its own search's, or a worse point another search found.
            for i, (value, found) in enumerate(row):
                if self.known[name][value] is not found["worst"][0]:
                    row[i] = (value, found | {"worst": (self.known[name][value], found["worst"][1])})
            if name not in shown:
                continue
            if name not in self.numeric:
                holds[name] = [value for value, _ in row if search.meets(self.known[name][value])]
                continue
            runs, start = [], None
            for value, found in sorted(self.known[name].items()):
                if search.meets(found):
                    start, last = value if start is None else start, value
                elif start is not None:
                    runs.append([start, last])
                    start = None
            runs += [[start, last]] if start is not None else []
            near = sorted(range(len(runs)), key=lambda k: (0 if runs[k][0] <= self.guess[name] <= runs[k][1] else
                                                           min(abs(runs[k][0] - self.guess[name]), abs(runs[k][1] - self.guess[name])), k))
            holds[name] = [runs[k] for k in sorted(near[:STRETCHES])]
        edges = {name for *_, name in self.nearest(_edge)}
        return holds, [name for name in self.rows if name in shown and (name in self.unchecked or name in edges)]


def _meeting(ok, also):
    return ok and also


def _edge(ok, also):
    return ok != also


def _said(found):
    value, broken, _ = found
    return [value if math.isfinite(value) else None, list(broken)]


def _missed(found, count):
    """How far one run misses each need, through its gaps, as the energy counts it: None where a need gives none."""
    gaps = found[2]
    return [None if gaps is None else sum(abs(gap) if kind == "Eq" else max(0.0, -gap) for at, gap, kind in gaps if at == place)
            for place in range(count)]


def _cell(setting, found):
    """One bar of the page: the setting, the best and the worst a search found there, the needs the worst breaks, at most
    LISTED of them, and how many it breaks."""
    worst = _said(found["worst"][0])
    return [setting, _said(found["best"][0])[0], worst[0], worst[1][:LISTED], len(worst[1])]


def _written(search, plan, guess, worst, afford):
    """The plan as the words write it with 0, 1, 2 and more extra digits, each with what it gives as expected and at the
    worst point found for the plan, up to the plan itself, which needs no run. As expected comes with how far it misses
    each need. The reader takes the fewest digits that give what is said of the plan."""
    out = []
    for extra in range(10):
        shown = {name: written(search.decide[name], plan[name], extra) if name in search.numeric else plan[name] for name in search.order}
        if all(shown[name] == plan[name] for name in search.order):
            out.append([extra, None, None])
            break
        if not afford():
            break
        expected = search.code.run(shown, guess)
        out.append([extra, [*_said(expected), _missed(expected, len(search.code.job["needs"]))], _said(search.code.run(shown, guess | worst))])
    return out


def work(job):
    """Everything SciPy finds with the code, for the parent process to read."""
    code = _Code(job)
    search = _Search(code, job)
    guess = code.guess
    plan, result, how, numbers, number = search.best(guess, careful=True)
    anyway = {name: job["anyway"][name] for name in search.order}
    mine = code.run(anyway, guess)
    # Where no plan keeps every need, the needs no plan tried keeps together. Every run since the unknowns last changed is
    # kept, and with every plan breaking a need, nothing has run but plans at the best guesses.
    together = _together([found[1] for found in code.cache.values() if math.isfinite(found[0])], len(job["needs"])) if (
        result[1] and code.values == guess) else []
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
    forgiving, forgive = {}, {}
    for name in search.order:
        # The best plan's own setting is among those tried, so the stretch around it is found from it.
        values = search.settings(name) if name not in search.numeric else sorted({*search.settings(name), plan[name]})
        row = [(value, {"worst": (code.run(plan | {name: value}, guess), {})}) for value in values]
        if name in search.numeric:
            forgive[name] = _Forgiving(search, name, row, plan, guess)
            forgive[name].first()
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
        needs.append(dict(text=text, gap=min(gaps, key=abs) if gaps else None, cost=cost, without=loose, miss=_missed(result, len(job["needs"]))[place]))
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
    stretches = search.stretches(rows, plan)
    # The page holds every choice and the unknowns that move the result most: every unknown is held and searched.
    shown = {*search.order, *sorted(code.names, key=lambda name: (-swing[name], code.names.index(name)))[:SHOWN]}
    # The plan they would follow anyway, held the same way across each unknown, where it is not the best plan.
    anyway_reach, anyway_meets = {}, {}
    if any(anyway[name] != plan[name] for name in search.order):
        for name in code.names:
            row = [(value, search.held(name, value, anyway)) for value in search.settings(name)]
            if name in shown:
                anyway_reach[name] = [_cell(value, found) for value, found in row]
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

    # The plan they would follow anyway, at the small model's own draws, for the common check.
    draws = job["draws"]
    results = [_said(code.run(anyway, guess | {name: values[i] for name, values in draws.items()}))[0]
               for i in range(len(next(iter(draws.values()), [])))] if draws else [mine[0]]
    # With everything else done, the steps left go to more runs between the settings, and to more held searches, each
    # begun only where it could not take the code past ALL steps at its dearest.
    for one in forgive.values():
        one.more(lambda: ALL - code.spent >= 2 * PLAN)
    stretches.more(lambda: ALL - code.spent >= HELD)
    why, short = {}, []
    for name, one in forgive.items():
        forgiving[name], why[name], ran_out = one.result()
        short += [name] if ran_out else []
    holds, rough = stretches.result(shown)
    reach = {name: [_cell(value, found) for value, found in row] for name, row in rows.items() if name in shown}
    meets = {name: [search.meets(found["worst"][0]) for _, found in row] for name, row in rows.items() if name in shown}
    overall, theirs = ends(plan, overall), ends(anyway, theirs)
    # The best plan, and what they would do anyway, as the words could write them, each with what it gives as expected.
    written_as = {key: _written(search, one, guess, found["worst"][1], lambda: ALL - code.spent >= 4 * PLAN)
                  for key, one, found in (("plan", plan, overall), ("anyway", anyway, theirs))}
    return dict(
        plan=[plan[name] for name in search.order], value=_said(result), how=how, anyway=_said(mine), written=written_as,
        forgiving=forgiving, why=why, short=short, needs=needs, edges=edges, flips=flips, reach=reach, holds=holds, rough=rough, checks=CHECKS,
        anyway_reach=anyway_reach, anyway_meets=anyway_meets,
        worst=dict(plan=[*_said(overall["worst"][0]), overall["worst"][1]], anyway=[*_said(theirs["worst"][0]), theirs["worst"][1]]),
        best=dict(plan=[*_said(overall["best"][0]), overall["best"][1]], anyway=[*_said(theirs["best"][0]), theirs["best"][1]]),
        meets=dict(plan=search.meets(overall["worst"][0]), anyway=search.meets(theirs["worst"][0]),
                   expected=search.meets(result), anyway_expected=search.meets(mine)),
        results=results, meets_rows=meets, steps=code.spent, together=together)


def _together(broken, count):
    """The fewest needs, those first in the code first, that no plan tried keeps all of: each plan breaks one of them."""
    kept = list(range(count))
    for place in reversed(range(count)):
        rest = [other for other in kept if other != place]
        if broken and all(any(other in found for other in rest) for found in broken):
            kept = rest
    return kept


def _turned(search, one, other):
    """Whether the best plan picks another option, or stops or starts meeting the claim, between two settings."""
    options = [i for i, name in enumerate(search.order) if name not in search.numeric]
    return one[3] != other[3] or any(one[1][i] != other[1][i] for i in options)


class _Forgiving:
    """Where one numeric choice may go, the others at the best plan, and the claim still holds if things go as expected,
    with each edge inside the range and the needs it breaks just past it. Between two neighbouring settings that hold, the
    middle is tried too, and each edge is halved until it is the edge itself, to a ten-billionth of the range. What is
    left of the TRIED runs, once the rest of the work is done and while the steps left allow, goes between settings that
    hold, the widest gaps first and nearest the plan, each edge it finds halved before the next."""

    def __init__(self, search, name, row, plan, guess):
        self.search, self.name, self.plan, self.guess, self.left = search, name, plan, guess, TRIED
        row_ = search.decide[name]
        self.whole, self.width = bool(row_.get("whole")), row_["high"] - row_["low"]
        self.known = {value: search.meets(found["worst"][0]) for value, found in row}
        self.broken = {value: sorted(found["worst"][0][1]) for value, found in row}  # The needs each setting breaks.
        self.short = False

    def ok(self, value):
        self.left -= 1
        value = int(value) if self.whole else float(value)
        plan = self.plan | {self.name: value}
        found = self.search.code.run(plan, self.guess)
        self.known[value], self.broken[value] = self.search.meets(found), sorted(found[1])
        # A plan that fails as expected fails at the worst too: the stretches of this choice never hold it.
        self.search.seen.append((plan, dict(self.guess), found))

    def gaps(self, between, finest):
        """Middles of neighbouring values that between picks and that lie more than finest apart: the widest first, then
        nearest the plan's own setting."""
        seen, at, out = sorted(self.known), self.plan[self.name], []
        for a, b in zip(seen, seen[1:]):
            if between(self.known[a], self.known[b]) and (b - a > 1 if self.whole else b - a > finest * self.width):
                middle = (a + b) // 2 if self.whole else (a + b) / 2
                out.append((_level(b - a, self.width), abs(middle - at), middle))
        return sorted(out)

    def edges(self, afford=lambda: True):
        while self.left and afford() and (take := self.gaps(_edge, 1e-10)[:1]):
            self.ok(take[0][-1])

    def first(self):
        middles = self.gaps(_meeting, 0)
        for *_, middle in middles[:self.left]:
            self.ok(middle)
        self.edges()
        self.short = len(middles) > TRIED or bool(self.gaps(_edge, 1e-10))

    def more(self, afford):
        """What is left of the runs, while afford says the steps left pay for one more: each edge halved first, then the
        next midpoint between settings that hold, breadth-first."""
        while self.left and afford():
            self.edges(afford)
            if not (self.left and afford() and (take := self.gaps(_meeting, FINE)[:1])):
                break
            self.ok(take[0][-1])
        self.short = self.short or bool(self.gaps(_edge, 1e-10))

    def result(self):
        """The stretches where the claim holds, the edges inside the range with the needs broken just past each, and
        whether the runs ran out before every edge was halved."""
        values = sorted(self.known)
        found, why, start = [], [], None
        for i, value in enumerate([*values, None]):
            held = value is not None and self.known[value]
            if held and start is None:
                start = i
            elif not held and start is not None:
                for inside, outside in ((values[start], values[start - 1] if start else None), (values[i - 1], values[i] if i < len(values) else None)):
                    if outside is not None:
                        why.append([inside, self.broken[outside], outside])
                found.append([values[start], values[i - 1]])
                start = None
        return found, why, self.short


