"""One small model, written once and read by every general solver.

The formula is parsed into a tree and never executed. Reported results narrow the ranges
before any solver reads them, so all of them start from the same knowledge.
"""

import ast
from copy import copy, deepcopy
from itertools import product
from keyword import iskeyword
import math
import operator
import re

import numpy as np


FORMAT = (
    '{"quantities":{...},"result":"...","unit":"...","formula":"...","claim":["<",20]}. quantities maps 1 to 12 names to '
    '{"low":n,"high":n,"best":n,"unit":"..."}. The reader sees these names, so use plain words such as walking_time. low and high are '
    'how far each could plausibly be, and every value between them counts as equally likely. best defaults to the middle. Leave unit '
    'out for a share, or where the name says it, as in people. Add "each_time":true if it differs on every occasion instead of being '
    'one fixed unknown. Add "choice":true if someone decides it. best is then the value they lean to, so leave it out if they named '
    'none. pymc and simpy give the odds there and say which value in its range has the best and the worst. result is a new name, of '
    'up to 40 letters, for the one number that answers the question and unit is its unit. formula gives it from the quantities with + '
    '- * / **, numbers, pi, exp, log, sqrt, sin, cos, floor, abs, min and max. Every quantity must enter it. claim is what would make '
    'the answer yes, such as ["<",20] with <, <=, > or >=. To compare two options, make the result their difference. If luck decides, '
    'as with goals scored or guests who turn up, make the result the chance of a yes, write that chance out as the formula and claim '
    '[">",0.5]. The average over the runs is then the odds. Optional while lists comparisons the formula needs. If it divides by '
    'something that could reach zero inside the ranges, rule that out there, as in "while":["service_time < time_between"]. Optional '
    'occasions, up to 1000, averages the result over that many draws of the each_time quantities. Optional data lists only results '
    'that were actually reported, never invented ones: {"of":name,"yes":8,"total":10} for a share, {"of":name,"events":118,"over":3} '
    'for a rate counted over 3 periods, or {"of":name,"values":[n,n]} for measurements, with "sd" for the error of one when they do '
    'not differ. name is a quantity that stays the same, or the result. If results vary between occasions, put them on their typical '
    'level and add an each_time quantity for the swing around it.')
SEED = 2027
DRAWS = 20_000
POWER = 1_200  # A hundred years of months, for loans and savings.
COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}
_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
_ORDER = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
_ONE = ("exp", "log", "sqrt", "abs", "sin", "cos", "floor")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")


def _defined(function):
    """Give NaN wherever the function has no value."""
    def apply(*values):
        result = function(*values)
        return np.where(np.isfinite(result), result, np.nan)
    return apply


_NUMERIC = {
    "num": float, "pi": lambda: math.pi, "+": np.add, "-": np.subtract, "*": np.multiply, "neg": np.negative,
    "/": _defined(np.divide), "**": _defined(lambda base, exponent, _: np.power(base, exponent)),
    "log": _defined(np.log), "sqrt": _defined(np.sqrt), "exp": np.exp, "abs": np.abs, "sin": np.sin,
    "cos": np.cos, "floor": np.floor, "min": np.minimum, "max": np.maximum,
}


def evaluate(node, values, ops):
    """Evaluate a tree with one solver's own arithmetic."""
    kind, *rest = node
    if kind == "num":
        return ops["num"](rest[0])
    if kind == "name":
        return values[rest[0]]
    parts = [evaluate(part, values, ops) for part in rest]
    return ops[kind](*parts, rest[1]) if kind == "**" else ops[kind](*parts)


def names(node):
    """List the quantities in a tree in order of appearance."""
    kind, *rest = node
    if kind == "name":
        return rest
    return list(dict.fromkeys(name for part in rest if isinstance(part, tuple) for name in names(part)))


def size(node):
    return 1 + sum(size(part) for part in node[1:] if isinstance(part, tuple))


def divisors(text, known):
    """List what the formula divides by, with its text."""
    found = []
    for item in ast.walk(_parse(text)):
        if isinstance(item, ast.BinOp) and (isinstance(item.op, ast.Div)
                                            or isinstance(item.op, ast.Pow) and isinstance(item.right, ast.UnaryOp)):
            part = item.right if isinstance(item.op, ast.Div) else item.left
            found.append((ast.unparse(part), _walk(part, known, [0])))
    return found


def _constant(node):
    with np.errstate(all="ignore"):
        return float(evaluate(node, {}, _NUMERIC))


def _height(node):
    kind, *rest = node
    inner = max((_height(part) for part in rest if isinstance(part, tuple)), default=1)
    return inner * max(1, abs(rest[1][1])) if kind == "**" and rest[1][0] == "num" else inner


def _power(base, exponent):
    if not names(exponent):
        value = _constant(exponent)
        if not abs(value) <= POWER:
            raise ValueError(f"Powers stop at {POWER:,}")
        if value == 0.5:
            return "sqrt", base
        if value == int(value):
            exponent = "num", int(value)
    node = "**", base, exponent
    if _height(node) > POWER:
        raise ValueError(f"Powers of powers stop at {POWER:,}")
    return node


def _walk(item, known, count):
    count[0] += 1
    if count[0] > 400:
        raise ValueError("A formula has at most 400 parts")
    if isinstance(item, ast.Constant) and type(item.value) in (int, float):
        if not abs(item.value) < 1e15:
            raise ValueError("Numbers stop at 1e15. Choose a larger unit")
        return "num", item.value
    if isinstance(item, ast.Name) and item.id != "pi":
        if item.id not in known:
            raise ValueError(f"{item.id} is not one of the quantities")
        return "name", item.id
    if isinstance(item, ast.Name):
        return ("pi",)
    if isinstance(item, ast.BinOp) and type(item.op) in _BINARY:
        kind, left, right = _BINARY[type(item.op)], _walk(item.left, known, count), _walk(item.right, known, count)
        node = _power(left, right) if kind == "**" else (kind, left, right)
    elif isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.USub, ast.UAdd)):
        node = _walk(item.operand, known, count)
        if isinstance(item.op, ast.USub):
            node = ("num", -node[1]) if node[0] == "num" else ("neg", node)
    elif isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and not item.keywords and (
            item.func.id in _ONE and len(item.args) == 1 or item.func.id in ("min", "max") and len(item.args) > 1):
        parts = [_walk(part, known, count) for part in item.args]
        node = item.func.id, *parts[:2]
        for part in parts[2:]:
            node = item.func.id, node, part
    else:
        hint = " Write powers as **" if isinstance(item, ast.BinOp) and isinstance(item.op, ast.BitXor) else ""
        raise ValueError(f"A formula cannot contain {ast.unparse(item)[:60]!r}.{hint}")
    if not names(node) and not abs(_constant(node)) < 1e300:
        raise ValueError(f"{ast.unparse(item)[:60]} is not a number below 1e300")
    return node


def _parse(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError("Write a formula of 1 to 2,000 characters")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ValueError(f"Cannot read {text[:80]!r} as a formula") from None


def read(text, known):
    """Parse a formula of the known quantities. Nothing in the text is executed."""
    return _walk(_parse(text), known, [0])


def read_condition(text, known):
    item = _parse(text)
    if not isinstance(item, ast.Compare) or len(item.ops) != 1 or type(item.ops[0]) not in _ORDER:
        raise ValueError(f"Write {text[:80]!r} as one comparison, such as load < 1")
    count = [0]
    return (_walk(item.left, known, count), _ORDER[type(item.ops[0])], _walk(item.comparators[0], known, count))


def tidy(value):
    """Six significant digits, so a repeat on another computer reads the same."""
    return float(f"{value:.6g}")


def show(value, digits=4):
    return f"{float(f'{value:.{digits}g}') + 0.0:,.12g}"


def snap(value, width, extra=0):
    """Round to between a hundredth and a thousandth of a range, or finer."""
    return round(float(value), 2 + extra - math.floor(math.log10(width))) + 0.0


def coarse(value, width):
    """Just enough digits to place a value in a range this wide."""
    return f"{snap(value, width, -1):,.12g}" if width else show(value)


def between(low, high, word="and"):
    return f"{coarse(low, high - low)} {word} {coarse(high, high - low)}"


def label(name):
    return name.replace("_", " ")


def sentence(text):
    """Start with a capital, except on a symbol such as x or pH."""
    first = text.split(" ")[0]
    return text[0].upper() + text[1:] if first.islower() and len(first) > 2 else text


def _after(unit):
    """A unit to follow a number. A long description of one would bury the number."""
    return f" {unit}" if 0 < len(unit) <= 24 else ""


def _object(value, what, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= {*required, *optional}:
        extra = f" and optional {', '.join(optional)}" if optional else ""
        raise ValueError(f"{what} needs {', '.join(required)}{extra}")
    return value


def _number(value, what, low=-1e15, high=1e15):
    if type(value) not in (int, float) or not low < value < high:
        raise ValueError(f"{what} must be a number between {low:g} and {high:g}")
    return float(value)


def _count(value, what, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{what} must be a whole number from {low:,} to {high:,}")
    return value


def _text(value, what):
    if not isinstance(value, str) or len(value) > 100:
        raise ValueError(f"{what} must be text of up to 100 characters")
    return value.strip()


def _unit(value, name):
    """A unit, left out where the name already says it."""
    unit = _text(value, f"{name} unit")
    return "" if set(unit.split()) <= set(label(name).split()) else unit


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or iskeyword(value) or value in (*_ONE, "min", "max", "pi"):
        raise ValueError(f"{str(value)[:60]!r} cannot name a quantity. Use up to 40 letters, digits and underscores")
    return value


def _quantity(name, row):
    _object(row, name, ("low", "high"), ("unit", "best", "each_time", "choice"))
    low, high = _number(row["low"], f"{name} low"), _number(row["high"], f"{name} high")
    best = _number(row.get("best", (low + high) / 2), f"{name} best")
    if not low <= best <= high:
        raise ValueError(f"{name} needs low, best and high in that order")
    marks = {key: row.get(key, False) for key in ("each_time", "choice")}
    if any(type(mark) is not bool for mark in marks.values()) or all(marks.values()):
        raise ValueError(f"{name} each_time and choice must be true or false, and not both true")
    return dict(low=low, high=high, best=best, unit=_unit(row.get("unit", ""), name), **marks)


def _result(row):
    """Reduce one reported result to what a likelihood needs."""
    if isinstance(row, dict) and "yes" in row:
        _object(row, "A count", ("of", "yes", "total"))
        total = _count(row["total"], "total", 1, 10**9)
        return dict(row, yes=_count(row["yes"], "yes", 0, total))
    if isinstance(row, dict) and "events" in row:
        _object(row, "A number of events", ("of", "events", "over"))
        return dict(row, events=_count(row["events"], "events", 0, 10**9), over=_number(row["over"], "over", 0))
    _object(row, "Measured values", ("of", "values"), ("sd",))
    values = row["values"]
    if not isinstance(values, list) or not 1 <= len(values) <= 200:
        raise ValueError("values must list 1 to 200 numbers")
    values = [_number(value, "Each value") for value in values]
    count, mean = len(values), math.fsum(values) / len(values)
    if "sd" in row:
        return dict(of=row["of"], count=count, mean=mean, error=_number(row["sd"], "sd", 0) / math.sqrt(count))
    if len(set(values)) < 2:
        raise ValueError(f"The values on {row['of']} show no spread. Add sd, the error of one measurement")
    spread = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (count - 1))
    # An unknown spread leaves the mean with a Student t error.
    return dict(of=row["of"], count=count, mean=mean, error=spread / math.sqrt(count), freedom=count - 1)


class Model:
    """Quantities with ranges, a formula, a claim and any reported results."""

    def __init__(self, spec):
        _object(spec, "A model", ("quantities", "result", "formula", "claim"), ("unit", "while", "occasions", "data"))
        rows = spec["quantities"]
        if not isinstance(rows, dict) or not 1 <= len(rows) <= 12:
            raise ValueError("Name 1 to 12 quantities")
        self.spec, self.result = spec, _name(spec["result"])
        # The unit the result is in, as given. Its words leave it out where the name already says it, as in wait_minutes.
        self.given_unit = _text(spec.get("unit", ""), f"{self.result} unit")
        self.unit = _unit(self.given_unit, self.result)
        if self.result in map(_name, rows):
            raise ValueError(f"{self.result} is the result, so it cannot also be a quantity")
        claim, conditions, data = spec["claim"], spec.get("while", []), spec.get("data", [])
        if not isinstance(claim, (list, tuple)) or len(claim) != 2 or claim[0] not in list(COMPARE):
            raise ValueError('Write the claim as ["<", number] with <, <=, > or >=')
        self.op, self.limit = claim[0], _number(claim[1], "The claimed number")
        if not isinstance(conditions, list) or len(conditions) > 6 or not isinstance(data, list) or len(data) > 20:
            raise ValueError("Give up to 6 conditions in while and up to 20 results in data")
        self.text, self.formula = str(spec["formula"]).strip(), read(spec["formula"], rows)
        self.divisors = divisors(spec["formula"], rows)
        self.conditions = [read_condition(text, rows) for text in conditions]
        self.within = [text.strip() for text in conditions]
        self.occasions = _count(spec.get("occasions", 1), "occasions", 1, 1000)
        # The formula fixes the order, so a file that sorts its keys repeats the same calculation.
        order = list(dict.fromkeys(name for node in (self.formula, *(side for a, _, b in self.conditions for side in (a, b)))
                                   for name in names(node)))
        if idle := sorted(set(rows) - set(order)):
            raise ValueError(f"{', '.join(idle)} never enters the formula")
        self.quantities = {name: _quantity(name, rows[name]) for name in order}
        self.free = [name for name, row in self.quantities.items() if row["low"] < row["high"]]
        self.repeat = [name for name in self.free if self.quantities[name]["each_time"]]
        self.choices = [name for name in self.free if self.quantities[name]["choice"]]
        if self.occasions > 1 and not self.repeat:
            raise ValueError("Mark each_time on the quantities that differ between occasions, or leave occasions out")
        self.data = [_result(row) for row in data]
        self._check_data()
        rng = np.random.default_rng(SEED)
        cube = self._start(rng)
        self.draws = self._values(self._learn(rng, cube) if self.data else cube)
        self.scale = float(np.median(abs(self.at(self.draws))))

    def _check_data(self):
        for row in self.data:
            name = row["of"]
            if name != self.result and name not in self.free:
                *rest, last = [*self.free, self.result]
                where = f"{', '.join(rest)} or {last}" if rest else last
                if isinstance(name, str) and name in self.quantities:
                    raise ValueError(f"{name} is fixed at {self.quantities[name]['low']:g}, so a result on it narrows nothing. "
                                     f"Give {name} a range, low below high, for the result to narrow, or put the result on "
                                     f"{where}")
                raise ValueError(f"{str(name)[:60]} is not a quantity of this model. Put the result on {where}")
            if self.choices and name in (self.result, *self.choices):
                raise ValueError(f"Results on {name} depend on a choice. Give results on what is unknown, or set low and high of "
                                 f"{', '.join(self.choices)} to the value it had")
            if self.repeat and name in (self.result, *self.repeat):
                raise ValueError(f"Results on {name} cannot narrow what differs each time. Set that range to the spread you saw")
            low, high = (self.quantities[name][end] for end in ("low", "high")) if name in self.free else (0, 0)
            if "yes" in row and not 0 <= low <= high <= 1 or "events" in row and low < 0:
                raise ValueError(f"{name} needs a range {'from 0 to 1' if 'yes' in row else 'of 0 or more'} to match its results")
        if self.formula[0] == "name" and self.formula[1] not in [row["of"] for row in self.data]:
            raise ValueError(f"The formula only restates {self.formula[1]}. Say what it depends on, or add results on it")

    def _values(self, cube):
        """Turn positions between 0 and 1 into quantities."""
        values = {name: row["low"] for name, row in self.quantities.items()}
        for column, name in enumerate(self.free):
            row = self.quantities[name]
            values[name] = row["low"] + cube[:, column] * (row["high"] - row["low"])
        return values

    def _inside(self, values):
        inside = np.True_
        for left, op, right in self.conditions:
            inside = inside & COMPARE[op](evaluate(left, values, _NUMERIC), evaluate(right, values, _NUMERIC))
        return inside

    def at(self, values):
        """The result at these values. NaN where a condition fails or the formula has no value."""
        with np.errstate(all="ignore"):
            result = evaluate(self.formula, values, _NUMERIC)
            return np.where(self._inside(values) & np.isfinite(result), result, np.nan)

    def _start(self, rng):
        """Draw evenly from the ranges, inside the conditions."""
        corners = np.array(list(product((0.0, 1.0), repeat=len(self.free))))
        kept, count, tried = [], 0, 0
        while count < DRAWS:
            if tried == 50:
                raise ValueError("The while conditions rule out more than 98% of these ranges. Move the ranges to where they hold")
            cube = rng.random((DRAWS, len(self.free)))
            inside = self._applies(np.concatenate([corners, cube]) if not tried else cube)[-DRAWS:]
            kept.append(cube[inside])
            count, tried = count + int(inside.sum()), tried + 1
        self.outside = 1 - count / (tried * DRAWS)
        if not np.isfinite(self.at(self.best())):
            raise ValueError(f"The formula does not apply at the best guess, {self.say(self.best())}. Give each quantity a best value that meets while")
        return np.concatenate(kept)[:DRAWS]

    def _applies(self, cube):
        """Where the conditions hold. The formula must have a value everywhere there."""
        values = self._values(cube)
        with np.errstate(all="ignore"):
            inside = np.broadcast_to(self._inside(values), len(cube))
            for text, node in self.divisors:
                part = np.broadcast_to(evaluate(node, values, _NUMERIC), len(cube))[inside]
                if part.size and part.min() < 0 < part.max() and abs(part).min() < 1e-3 * abs(part).max():
                    raise ValueError(f"The formula divides by zero inside these ranges, where {text[:80]} changes sign. Say when it applies in while")
        gap = np.flatnonzero(inside & ~np.isfinite(self.at(values)))
        if len(gap):
            point = {name: values[name][gap[0]] for name in self.free}
            raise ValueError(f"The formula has no value at {self.say(point)}. Change the ranges, or say when it applies in while")
        return inside

    def _explain(self, cube):
        """How well each draw explains the reported results, as a log likelihood."""
        values = self._values(cube)
        result = np.broadcast_to(self.at(values), len(cube))
        total = np.where(np.isfinite(result) & (cube >= 0).all(1) & (cube <= 1).all(1), 0.0, -np.inf)
        with np.errstate(all="ignore"):
            for row in self.data:
                x = result if row["of"] == self.result else values[row["of"]]
                if "yes" in row:
                    hits, misses = row["yes"], row["total"] - row["yes"]
                    part = np.where((x >= 0) & (x <= 1), (hits * np.log(x) if hits else 0) + (misses * np.log1p(-x) if misses else 0), -np.inf)
                elif "events" in row:
                    part = np.where(x >= 0, (row["events"] * np.log(x * row["over"]) if row["events"] else 0) - x * row["over"], -np.inf)
                else:
                    gap = ((x - row["mean"]) / row["error"]) ** 2
                    part = -(row["freedom"] + 1) / 2 * np.log1p(gap / row["freedom"]) if "freedom" in row else -gap / 2
                total = total + np.nan_to_num(part, nan=-np.inf, neginf=-np.inf)
        return total

    def _learn(self, rng, cube):
        """Move the draws to where the reported results put them, in steps that keep half of them effective."""
        like = self._explain(cube)
        possible = np.flatnonzero(np.isfinite(like))
        if len(possible) < 200:
            raise ValueError("Almost nothing inside these ranges could give the reported results. Change the ranges")
        chosen = rng.choice(possible, DRAWS)
        cube, like, power = cube[chosen], like[chosen], 0.0

        def weights(target):
            weight = np.exp((target - power) * (like - like.max()))
            return weight / weight.sum()

        for _ in range(200):
            low, high = power, 1.0
            if 1 / np.sum(weights(1.0) ** 2) < DRAWS / 2:
                for _ in range(40):
                    middle = (low + high) / 2
                    low, high = (low, middle) if 1 / np.sum(weights(middle) ** 2) < DRAWS / 2 else (middle, high)
            chosen = rng.choice(DRAWS, DRAWS, p=weights(high))
            cube, like, power = cube[chosen], like[chosen], high
            for _ in range(40 if power == 1 else 8):
                # The gap between two other draws is a step of the right size and direction.
                one, other = rng.integers(DRAWS, size=(2, DRAWS))
                scale = 2.38 / math.sqrt(2 * len(self.free)) * rng.uniform(0.5, 1.2, (DRAWS, 1))
                moved = cube + scale * (cube[one] - cube[other])
                there = self._explain(moved)
                accept = np.log(rng.random(DRAWS)) < power * (there - like)
                cube, like = np.where(accept[:, None], moved, cube), np.where(accept, there, like)
            if power == 1:
                self._check_fit(rng, self._values(cube))
                return cube
        raise ValueError("The reported results are too precise for these ranges. Narrow the ranges around them")

    def _check_fit(self, rng, values):
        for row in self.data:
            x = self.at(values) if row["of"] == self.result else values[row["of"]]
            if "yes" in row:
                seen, again = row["yes"], rng.binomial(row["total"], np.clip(x, 0, 1))
            elif "events" in row:
                seen, again = row["events"], rng.poisson(np.clip(x * row["over"], 0, 1e15))
            else:
                noise = rng.standard_t(row["freedom"], DRAWS) if "freedom" in row else rng.standard_normal(DRAWS)
                seen, again = row["mean"], x + row["error"] * noise
            if 2 * min((again <= seen).mean(), (again >= seen).mean()) < 0.01:
                raise ValueError(f"The results on {row['of']} do not fit the rest of the model. "
                                 "Widen the range, or give what differed between them its own quantity")

    def narrowed(self):
        """Keep the ranges that the reported results leave, which hold 95% of what they allow."""
        if not self.data:
            return self
        left = copy(self)
        left.quantities = deepcopy(self.quantities)
        for name in (name for name in self.free if name not in self.choices):
            row, seen = left.quantities[name], self.draws[name]
            low, high = np.quantile(seen, [0.025, 0.975])
            if 0 < high - low < 0.9 * (row["high"] - row["low"]):
                row.update({key: snap(value, high - low, 2) for key, value in (("low", low), ("high", high), ("best", seen.mean()))})
        if self.result in [row["of"] for row in self.data]:
            low, high = map(float, np.quantile(self.at(self.draws), [0.025, 0.975]))
            left.conditions = [*self.conditions, (self.formula, ">=", ("num", low)), (self.formula, "<=", ("num", high))]
        if not np.isfinite(left.at(left.best())):
            rows = {name: left.quantities[name] for name in self.free}
            distance = sum(((self.draws[name] - row["best"]) / (row["high"] - row["low"])) ** 2 for name, row in rows.items())
            inside = np.all([(self.draws[name] >= row["low"]) & (self.draws[name] <= row["high"]) for name, row in rows.items()], axis=0)
            nearest = np.argmin(np.where(inside & np.isfinite(left.at(self.draws)), distance, np.inf))
            for name, row in rows.items():
                row["best"] = float(self.draws[name][nearest])
        return left

    def decided(self):
        """The same model with each choice at its best value, so that only what is unknown varies."""
        if not self.choices:
            return self
        fixed = {name: dict(self.quantities[name], low=best, high=best, choice=False)
                 for name, best in self.best().items() if name in self.choices}
        try:
            return Model(self.spec | dict(quantities=self.quantities | fixed))
        except ValueError as error:
            raise ValueError(f"With {self.chosen}: {error}") from None

    def best(self):
        return {name: row["best"] for name, row in self.quantities.items()}

    def holds(self, result):
        """Whether the claim holds. A gap below a billionth of a typical result is rounding, so it counts as the limit."""
        at_limit = np.abs(np.subtract(result, self.limit)) <= 1e-9 * self.scale
        return np.where(at_limit, self.op in ("<=", ">="), COMPARE[self.op](result, self.limit))

    def average(self, draws, rng):
        """The result over all occasions, redrawing what differs each time."""
        result = np.broadcast_to(self.at(draws), max(np.size(value) for value in draws.values()))
        total, count = result, np.ones(len(result))
        for _ in range(self.occasions - 1):
            fresh = {name: rng.uniform(self.quantities[name]["low"], self.quantities[name]["high"], len(result)) for name in self.repeat}
            again = self.at({**draws, **fresh})
            total, count = total + np.nan_to_num(again), count + np.isfinite(again)
        return total / count

    def sweep(self, name):
        """The result across one range while the other quantities keep their best values."""
        grid = np.linspace(self.quantities[name]["low"], self.quantities[name]["high"], 401)
        return grid, np.broadcast_to(self.at({**self.best(), name: grid}), 401)

    def swing(self, name):
        _, result = self.sweep(name)
        result = result[np.isfinite(result)]
        return float(result.max() - result.min()) if result.size else 0.0

    @property
    def chosen(self):
        """Each choice at its best value, in words and as it was given."""
        rows = ((name, self.quantities[name]) for name in self.choices)
        return ", ".join(f"{label(name)} {show(row['best'], 12)}{_after(row['unit'])}" for name, row in rows)

    @property
    def suffix(self):
        return _after(self.unit)

    def reading(self, result):
        """A result with its unit and enough digits to tell it from the claimed limit."""
        if abs(result) < 1e-6 * self.scale and self.holds(0.0) == self.holds(result):
            result = 0.0
        digits = next((n for n in range(4, 13) if self.holds(float(f"{result:.{n}g}")) == self.holds(result)), 12)
        return show(result, digits) + self.suffix

    def say(self, values, extra=0):
        """Name the quantities that matter most, at most four of them."""
        order = sorted(self.free, key=self.swing, reverse=True) if len(self.free) > 4 else self.free
        return ", ".join(self.say_one(name, values[name], extra=extra) for name in order[:4]) + (
            f" and {len(order) - 4} more" if len(order) > 4 else "")

    def say_one(self, name, *values, extra=0):
        unit = self.quantities[name]["unit"]
        parts = [f"{self.snap(name, value, extra):,.12g}" for value in values]
        return f"{label(name)} {' or '.join(parts)}{_after(unit)}"

    def snap(self, name, value, extra=0):
        """Round a quantity to between a hundredth and a thousandth of its range, or finer."""
        row = self.quantities[name]
        return snap(value, row["high"] - row["low"], extra)

    @property
    def claimed(self):
        """The claim in words, written from the calculation so it cannot drift from it."""
        subject = label(self.result)
        if self.occasions > 1:
            subject = f"average {subject} over {self.occasions:,} occasions"
        return f"{subject} is {_WORDS[self.op]} {self.limit:,.12g} {self.unit}".strip()

    @property
    def statement(self):
        """The claim with the conditions it was checked under."""
        condition = label(" and ".join(self.within))
        return self.claimed + (f" while {condition if len(condition) <= 120 else 'the formula applies'}" if condition else "")

    @property
    def domain(self):
        return {name: {key: row[key] for key in ("low", "best", "high")} | {key: True for key in ("each_time", "choice") if row[key]}
                for name, row in self.quantities.items()}

    @property
    def units(self):
        return {name: unit for name, unit in [*((name, row["unit"]) for name, row in self.quantities.items()), (self.result, self.unit)] if unit}

    @property
    def assumptions(self):
        """What the answer rests on, in words."""
        notes = [f"{self.result} = {self.text}"]
        for row in self.data:
            seen = (f"{row['yes']:,} of {row['total']:,}" if "yes" in row else
                    f"{row['events']:,} over {show(row['over'])}" if "events" in row else
                    f"{row['count']:,} measured, averaging {show(row['mean'])}")
            notes.append(f"Reported on {label(row['of'])}: {seen}")
        if self.within:
            notes.append(f"The formula applies while {' and '.join(self.within)}" + (
                f", which leaves out {self.outside:.0%} of these ranges" if self.outside > 0.005 else ""))
        return tuple(notes)
