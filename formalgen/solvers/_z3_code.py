"""Code beside the model, in Z3's own process. The code says what was said and which rules are in force. Z3 then asks
whether what was said, the rules and an exception to the claim can all be true at once.

It brings back one actual case to look at, or the fewest statements that cannot all stand and the smallest change that
frees them. It never says whether a statement is true. Every limit counts Z3's own resource units, so a busy computer
gives the same answer.
"""

import builtins
from contextlib import contextmanager
from copy import copy
from fractions import Fraction
from itertools import combinations
import math
import re

import numpy as np
import z3 as engine

from ..fuller_run import _PYTHON, STEPS, Stopped, _compiled, _counter
from ..small_model import COMPARE, Model, label, show
from .z3 import (LIMIT, _beyond, _bisect, _box_shown, _closest_shown, _counted, _end_words, _exact, _joined, _level, _listed, _named,
                 _nearer, _points, _printed, _readable, _reach, _said, _spread, _start_shown, _steady, _touched, _value, _around)


BUDGET = 6_000_000  # Z3's own units for every question about the code together.
TRIES = 300  # Sets of statements tried when looking for a shorter clash or a smaller change.
NAMED = 40  # Statements the code may make, besides the ends of the ranges.
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}
_KINDS = ((engine.is_le, "<="), (engine.is_lt, "<"), (engine.is_ge, ">="), (engine.is_gt, ">"), (engine.is_eq, "=="))
UNHASHED = "A set or a dict cannot hold an unknown, nor look one up. Write Or(n == 3, n == 4) in place of n in {3, 4}"


def _plain(value):
    return type(value) in (int, float, bool) or isinstance(value, Fraction)


def _under(where, need):
    """A need that holds where the code reaches it: everywhere, or where the condition holds."""
    return need if where is True else engine.Implies(where, need)


def _flat(items):
    """Arguments as one list: f(a, b, c) or f([a, b, c])."""
    return list(items[0]) if len(items) == 1 and isinstance(items[0], (list, tuple, range)) else list(items)


def _number(value):
    """A Z3 value as a Python number."""
    if engine.is_true(value) or engine.is_false(value):
        return engine.is_true(value)
    if engine.is_int_value(value):
        return value.as_long()
    if engine.is_algebraic_value(value):
        value = value.approx(20)
    return float(value.as_fraction())


def _line(error):
    """The line of the code where something went wrong."""
    line, trace = None, error.__traceback__
    while trace:
        line, trace = trace.tb_lineno if trace.tb_frame.f_code.co_filename == "model" else line, trace.tb_next
    return f"Line {line}: " if line else ""


def _visible(number, words):
    """Whether the words show the number, so that a reader can see which one to change."""
    shown = {show(number, 6), f"{number:,.12g}"} | ({str(int(number))} if float(number).is_integer() else set())
    return any(re.search(rf"(?<![\d.,]){re.escape(text)}(?![\d]|[.,]\d)", words) for text in shown)


def _comparison(condition):
    """A statement as expression, comparison and number, such as months_to_show >= 8. None for any other kind."""
    for test, op in _KINDS:
        if test(condition):
            left, right = condition.arg(0), condition.arg(1)
            if engine.is_rational_value(right) or engine.is_int_value(right):
                return left, op, right
            if engine.is_rational_value(left) or engine.is_int_value(left):
                return right, _FLIP[op], left
    return None


class _Code:
    """The code's own model in Z3: its unknowns, what was said, the rules in force and the result."""

    def __init__(self, job):
        self.ctx, self.spent = engine.Context(), 0
        self.fm = _steady(Model(job["model"]).narrowed())  # The formula: the common check, shown beside the code's answer.
        rows = {name: dict(row) for name, row in job["rows"].items()}
        self.terms = {name: engine.Real(name, self.ctx) for name in rows}
        self.own, self.parts, self.kinds, self.defs, self.known = {}, {}, {}, [], set(job["known"])
        self.safe, self.first, self.lists, self.needs, self.rooted, self.eager = 0.0, False, {}, {}, {}, {}
        space = {"__builtins__": {}, "_step": _counter()} | self._ready() | self.terms | job["fixed"]
        with self._python() as made:
            exec(_compiled(job), space)
        result = space.get(job["result"])
        if _plain(result) or isinstance(result, engine.BoolRef):
            result = self.term(result)
        if not isinstance(result, engine.ArithRef):
            raise ValueError(f"{job['result']} must end as a number or an expression of the unknowns, set outside any function")
        if not self.kinds:
            raise ValueError("State what was said with said and the rules in force with rule")
        self.result = result
        self.said = [(words, self._joined(words)) for words, kind in self.kinds.items() if kind == "said"]
        self.rules = [(words, self._joined(words)) for words, kind in self.kinds.items() if kind == "rule"]
        self.walls = [((name, side), self.terms[name] >= self.value(row["low"]) if side == "low" else self.terms[name] <= self.value(row["high"]))
                      for name, row in rows.items() for side in ("low", "high")]
        self._defined([result, *(part for words, _ in self.said + self.rules for part in self.parts[words])], made)  # Each call
        # of a statement on its own: Python works each out, so one call never keeps a case from another.
        # The code's own model, read the way the small model is, so that the same searches work on it.
        w = self.w = copy(self.fm)
        w.quantities, w.free = rows, list(rows)
        w.at, w.exactly = self.at, self.fails_at
        w.swing = lambda name: self.fm.swing(name) if name in self.fm.free else 0.0
        self.cache = {}

    @contextmanager
    def _python(self):
        """While the code runs, Z3's terms keep Python's rules. A truth test on an unknown is refused, where z3 would
        answer price == 15 by comparing shapes, so that and, or, not, if, in and a chained comparison drop the condition
        without a word. A set or a dict cannot hold an unknown: it would look one up by its shape, never by its value, so
        that n in {3, 4} is false whatever n is. / divides exactly, also between whole numbers, and // and % round down,
        as Python's do. A whole number to a power below zero, or to an unknown power, is a fraction, as in Python, where
        z3 would give a whole number: 2 ** -1 is a half, not 0. It gives each division and power as it is made: Python
        works it out even where its result goes nowhere, so its divisor must not be zero there either."""
        divide, power, made = engine.ArithRef.__truediv__, engine.ArithRef.__pow__, []

        def real(value):
            if _plain(value):
                return self.value(float(value) if type(value) is bool else value)
            return engine.ToReal(value) if engine.is_int(value) else value

        def whole(value):
            return type(value) in (int, bool) or not _plain(value) and engine.is_int(value)

        def over(a, b):
            if _plain(b) and b == 0:
                raise ZeroDivisionError("division by zero")
            made.append(divide(real(a), real(b)))
            return made[-1]

        def down(a, b):
            floor = engine.ToInt(over(a, b))
            return floor if whole(a) and whole(b) else engine.ToReal(floor)

        def left(a, b):
            return a - b * down(a, b)

        def raised(a, b):
            a, b = (int(side) if type(side) is bool else side for side in (a, b))
            if whole(a) and whole(b) and not (type(b) is int and b >= 0):
                a, b = real(a), real(b)
            made.append(power(self.term(a), b))
            return made[-1]

        def truth(condition):
            settled = engine.simplify(condition)  # Only what holds or fails whatever the unknowns, such as x == x.
            if engine.is_true(settled) or engine.is_false(settled):
                return engine.is_true(settled)
            raise engine.Z3Exception("Symbolic expressions cannot be cast to concrete Boolean values.")

        def unhashed(term):
            raise engine.Z3Exception(UNHASHED)

        changes = {(engine.BoolRef, "__bool__"): truth, (engine.AstRef, "__hash__"): unhashed, (engine.ExprRef, "__hash__"): unhashed,
                   (engine.ArithRef, "__truediv__"): over, (engine.ArithRef, "__rtruediv__"): lambda b, a: over(a, b),
                   (engine.ArithRef, "__floordiv__"): down, (engine.ArithRef, "__rfloordiv__"): lambda b, a: down(a, b),
                   (engine.ArithRef, "__mod__"): left, (engine.ArithRef, "__rmod__"): lambda b, a: left(a, b),
                   (engine.ArithRef, "__pow__"): raised, (engine.ArithRef, "__rpow__"): lambda b, a: raised(a, b)}
        kept = {key: vars(key[0]).get(key[1]) for key in changes}
        for (kind, name), method in changes.items():
            setattr(kind, name, method)
        try:
            yield made
        finally:
            for (kind, name), method in kept.items():
                if method is None:
                    delattr(kind, name)
                else:
                    setattr(kind, name, method)

    # The words the code may use.
    def _ready(self):
        ctx = self.ctx

        def boolean(value):
            if isinstance(value, engine.BoolRef):
                return value
            if type(value) is bool:
                return engine.BoolVal(value, ctx)
            raise ValueError("A condition must be a comparison or a fact, such as seen == 6")

        def If(condition, a, b):
            return engine.If(boolean(condition), self.term(a), self.term(b))

        def And(*items):
            return engine.And([boolean(item) for item in _flat(items)] or [engine.BoolVal(True, ctx)])

        def Or(*items):
            return engine.Or([boolean(item) for item in _flat(items)] or [engine.BoolVal(False, ctx)])

        def Distinct(*items):
            items = [self.term(item) for item in _flat(items)]
            return engine.Distinct(*items) if len(items) > 1 else engine.BoolVal(True, ctx)

        def least(*items):
            items = _flat(items)
            if all(map(_plain, items)):
                return builtins.min(items)
            found = self.term(items[0])
            for item in items[1:]:
                found = engine.If(self.term(item) < found, self.term(item), found)
            return found

        def most(*items):
            items = _flat(items)
            if all(map(_plain, items)):
                return builtins.max(items)
            found = self.term(items[0])
            for item in items[1:]:
                found = engine.If(self.term(item) > found, self.term(item), found)
            return found

        def size(value):
            return builtins.abs(value) if _plain(value) else engine.If(value >= 0, value, -value)

        def every(items):
            items = list(items)
            return builtins.all(items) if all(map(_plain, items)) else self._eager(And(items))  # Python builds the list whole.

        def some(items):
            items = list(items)
            return builtins.any(items) if all(map(_plain, items)) else self._eager(Or(items))

        def root(value):
            if _plain(value):
                return math.sqrt(value)
            found = engine.FreshReal("root", ctx)
            self.rooted[found.get_id()] = (found, value, len(self.defs))
            self.defs += [value >= 0, found >= 0, found * found == value]
            self.needs |= {need.get_id(): "root" for need in self.defs[-3:]}
            return found

        def floor(value):
            if _plain(value):
                return math.floor(value)
            return value if engine.is_int(value) else engine.ToInt(value)

        def ceil(value):
            return math.ceil(value) if _plain(value) else -floor(-value)

        def numbers_only(name, work):
            def given(*values):
                if not all(map(_plain, values)):
                    raise ValueError(f"Z3 cannot work out {name} of an unknown. Leave it to the formula, or use a power")
                return work(*values)
            return given

        def mean(items):
            items = list(items)
            return sum(items) / len(items)

        def state(kind):
            def add(words, condition):
                if not isinstance(words, str) or not 0 < len(words.strip()) <= 60:
                    raise ValueError("Give each statement words of 1 to 60 letters")
                if self.kinds.setdefault(words, kind) != kind:
                    raise ValueError(f"“{words}” is both said and a rule. Make it one of them")
                if len(self.kinds) > NAMED:
                    raise ValueError(f"Make up to {NAMED} statements")
                self.parts.setdefault(words, []).append(boolean(condition))
            return add

        def unknown(make, bounded=True):
            def made(name, low=None, high=None):
                if not isinstance(name, str) or not 0 < len(name) <= 60 or name in self.own or name in self.known:
                    raise ValueError("Give each unknown its own name of 1 to 60 letters, other than a quantity's")
                term = self.own[name] = make(name, ctx)
                for end, side in ((low, "low"), (high, "high")):
                    if end is not None and bounded:
                        if not _plain(end):
                            raise ValueError(f"The ends of {name} must be numbers")
                        self.defs.append(term >= self.value(end) if side == "low" else term <= self.value(end))
                        self.needs[self.defs[-1].get_id()] = ("ends", name)
                return term
            return made

        def several(make):
            def made(name, count, low=None, high=None):
                if type(count) is not int or not 0 < count <= 200:
                    raise ValueError("Make lists of 1 to 200 unknowns")
                if not isinstance(name, str) or name in self.lists:
                    raise ValueError("Give each list of unknowns its own name")
                self.lists[name] = [make(f"{name} {i + 1}", low, high) for i in range(count)]
                return list(self.lists[name])
            return made

        number, whole = unknown(engine.Real), unknown(engine.Int)
        ready = {name: getattr(builtins, name) for name in _PYTHON}
        return ready | dict(
            min=least, max=most, abs=size, all=every, any=some, sqrt=root, floor=floor, ceil=ceil, mean=mean, pi=math.pi,
            exp=numbers_only("exp", math.exp), log=numbers_only("log", math.log), sin=numbers_only("sin", math.sin),
            cos=numbers_only("cos", math.cos), If=If, And=And, Or=Or, Not=lambda item: engine.Not(boolean(item)),
            Implies=lambda a, b: engine.Implies(boolean(a), boolean(b)), Distinct=Distinct, said=state("said"), rule=state("rule"),
            number=number, whole=whole, numbers=several(number), wholes=several(whole),
            fact=unknown(lambda name, context: engine.Bool(name, context), bounded=False))

    def value(self, number):
        return engine.RealVal(str(Fraction(repr(float(number)))), self.ctx) if type(number) is float else engine.RealVal(number, self.ctx)

    def term(self, value):
        if isinstance(value, engine.BoolRef):
            return engine.If(value, engine.RealVal(1, self.ctx), engine.RealVal(0, self.ctx))
        if _plain(value):
            return self.value(float(value) if type(value) is bool else value)
        return value

    def _joined(self, words):
        parts = self.parts[words]
        return parts[0] if len(parts) == 1 else engine.And(parts)

    def _defined(self, roots, made):
        """Every divisor in the code must not be zero: a case that divides by zero is no case. So is one where Python has
        no number for a power: 0 to a power below zero, or a number below zero to a fraction. z3 would give 0 there. So
        is a square root of a number below zero. Each is needed only where the code reaches it. The branch an If does not
        take needs nothing, nor does what Implies says once its condition fails. And and Or read their parts left to
        right, as Python's and and or do: a part after one that settles the answer needs nothing. all() and any() work
        out every part, as Python builds their list whole. One that nothing reaches is needed in every case, as Python
        works it out all the same."""
        where = self._where([*roots, *made, *(found for found, _, _ in self.rooted.values())], len(roots))
        seen, todo, found = set(), [*roots, *made], []
        while todo:
            node = todo.pop()
            if not engine.is_app(node) or node.get_id() in seen:
                continue
            seen.add(node.get_id())
            needs = []
            if (engine.is_div(node) or engine.is_idiv(node) or engine.is_mod(node)) and not engine.is_rational_value(node.arg(1)) \
                    and not engine.is_int_value(node.arg(1)):
                needs.append(("zero", node.arg(1) != 0))
            if engine.is_app_of(node, engine.Z3_OP_POWER):
                base, exponent = node.arg(0), node.arg(1)
                needs.append(("power", engine.Or(base != 0, exponent >= 0)))
                needs += [("power", engine.Or(base >= 0, engine.IsInt(exponent)))] if engine.is_real(exponent) else []
                needs = [(kind, need) for kind, need in needs if not engine.is_true(engine.simplify(need))]
            for kind, need in needs:
                found.append(_under(where.get(node.get_id(), True), need))
                self.needs[found[-1].get_id()] = kind
            todo += [node.arg(i) for i in range(node.num_args())]
        for key, (_, _, at) in self.rooted.items():  # A square root's needs stay where it was made, under its own condition.
            self.defs[at:at + 3] = [_under(where.get(key, True), need) for need in self.defs[at:at + 3]]
            self.needs |= {need.get_id(): "root" for need in self.defs[at:at + 3]}
        self.defs += found

    def _eager(self, node):
        """An And or Or whose every part counts wherever it is reached, as Python works out the whole list that all() and
        any() are given."""
        self.eager[node.get_id()] = node
        return node

    def _where(self, starts, main):
        """Where the code reaches each of its parts: True for one it reaches in every case, else the condition. The first
        main starts are the result and each call of a statement. Each start after them, a division, power or square root
        that was made, is reached in every case unless one of the main starts reaches it. Each part is met once, after
        every part that holds it, so that the conditions grow with the code and no faster."""
        def parts(node):
            if engine.is_app_of(node, engine.Z3_OP_ITE):
                return [(node.arg(0), None), (node.arg(1), node.arg(0)), (node.arg(2), engine.Not(node.arg(0)))]
            if engine.is_app_of(node, engine.Z3_OP_IMPLIES):
                return [(node.arg(0), None), (node.arg(1), node.arg(0))]
            if (engine.is_and(node) or engine.is_or(node)) and node.get_id() not in self.eager:  # Left to right, as Python's
                # and and or: a part is reached only where the parts before it leave the answer open, all holding for And
                # and all failing for Or.
                items = [node.arg(i) for i in range(node.num_args())]
                left = items if engine.is_and(node) else [engine.Not(item) for item in items]
                return [(item, None if i == 0 else left[0] if i == 1 else engine.And(left[:i])) for i, item in enumerate(items)]
            if node.get_id() in self.rooted:  # A square root's own unknown holds the number it is the root of.
                return [(self.rooted[node.get_id()][1], None)]
            return [(node.arg(i), None) for i in range(node.num_args())]

        met, holders, after, first = {}, {}, [], set()
        for number, start in enumerate(starts):
            if not engine.is_app(start) or start.get_id() in met and number >= main:
                continue
            first.add(start.get_id())
            if start.get_id() in met:
                continue
            met[start.get_id()] = start
            todo = [(start, iter(parts(start)))]
            while todo:
                node, rest = todo[-1]
                for part, condition in rest:
                    if engine.is_app(part):
                        holders.setdefault(part.get_id(), []).append((node.get_id(), condition))
                        if part.get_id() not in met:
                            met[part.get_id()] = part
                            todo.append((part, iter(parts(part))))
                            break
                else:
                    todo.pop()
                    after.append(node.get_id())
        where = {}
        for key in reversed(after):
            if key in first:
                where[key] = True
                continue
            found = {}
            for holder, condition in holders[key]:
                above = where[holder]
                found = True if above is True and condition is None else found
                if found is True:
                    break
                term = above if condition is None else condition if above is True else engine.And(above, condition)
                found[term.get_id()] = term
            where[key] = found if found is True else engine.Or(list(found.values())) if len(found) > 1 else next(iter(found.values()))
        return where

    def nowhere(self):
        """Words for code that has no value in any case it allows, from what it needs there that cannot hold: a divisor
        that is zero in every case, say."""
        needs = [(self.needs.get(need.get_id(), "zero"), need) for need in self.defs]
        kinds = {kind for kind, _ in self.core(needs, []) or needs}
        for kind, words, example in (("zero", "divides by zero", ""), ("root", "takes the square root of a number below zero", ""),
                                     ("power", "has a power with no number",
                                      ", such as 0 to a power below zero or a number below zero to a fraction")):
            if kind in kinds:
                return f"The code {words} in every case it allows{example}"
        names = sorted(kind[1] for kind in kinds if isinstance(kind, tuple))
        whole = [name for name in names if engine.is_int(self.own[name])]  # Ends such as 2.2 and 2.8 hold no whole number.
        words = " and ".join(f"the ends of {_joined(group)} leave no {kind} between them"
                             for group, kind in (([name for name in names if name not in whole], "number"), (whole, "whole number")) if group)
        return words[0].upper() + words[1:]

    # Questions to Z3, each within LIMIT and all within BUDGET.
    def check(self, conditions, marks=()):
        """sat, unsat or open, with the solver that answered."""
        if self.spent >= BUDGET:
            return "open", None
        solver = engine.Solver(ctx=self.ctx)
        solver.set("rlimit", LIMIT)
        solver.add(*conditions)
        answer = solver.check(*marks)
        self.spent = _counted(solver)
        return ("sat" if answer == engine.sat else "unsat" if answer == engine.unsat else "open"), solver

    def failing(self, op=None, limit=None):
        fm = self.fm
        return engine.Not(COMPARE[op or fm.op](self.result, self.value(fm.limit if limit is None else limit)))

    def claim(self):
        return COMPARE[self.fm.op](self.result, self.value(self.fm.limit))

    def everything(self):
        return [condition for _, condition in self.said + self.rules] + self.defs

    def fixed(self, point):
        return [self.terms[name] == self.value(value) for name, value in point.items() if name in self.terms]

    def search(self, share, center=None, op=None, limit=None):
        box = _around(self.w, center or self.w.best(), share)
        inside = [condition for name, (low, high) in box.items() for condition in (self.terms[name] >= self.value(low), self.terms[name] <= self.value(high))]
        answer, solver = self.check([*inside, *self.everything(), self.failing(op, limit)])
        if answer != "sat":
            return ("none" if answer == "unsat" else "open"), None
        found = solver.model()
        return "case", {name: _number(found.eval(self.terms[name], model_completion=True)) for name in self.w.free}

    def at(self, values):
        """The result at a point, in a case that fits what was said and where the claim fails if there is one. nan where
        no case fits."""
        key = tuple(float(values[name]) for name in self.w.free)
        if key not in self.cache:
            point = {name: values[name] for name in self.w.free}
            found = math.nan
            for goal in ([self.failing()], []):
                answer, solver = self.check([*self.fixed(point), *self.everything(), *goal])
                if answer == "sat":
                    found = _number(solver.model().eval(self.result, model_completion=True))
                    break
            self.cache[key] = found
        return np.float64(self.cache[key])

    def fails_at(self, point):
        """Whether some case at this point that fits what was said fails the claim: True, False, or None where Z3
        cannot tell."""
        answer, _ = self.check([*self.fixed(point), *self.everything(), self.failing()])
        return True if answer == "sat" else False if answer == "unsat" else None

    def completion(self, point, goal=()):
        """The code's own unknowns in a case at this point, as a person would write them down."""
        answer, solver = self.check([*self.fixed(point), *self.everything(), *goal])
        if answer != "sat":
            return {}
        return self.own_values(solver.model())

    # The fewest statements that cannot stand together, and the smallest change that frees them.
    def _unsat(self, soft, hard):
        """The statements of soft that Z3 needed to show they cannot stand with hard. None if they can, or it cannot tell."""
        marks = [engine.Bool(f"#{i}", self.ctx) for i in range(len(soft))]
        conditions = [*hard, *(engine.Implies(mark, condition) for mark, (_, condition) in zip(marks, soft))]
        answer, solver = self.check(conditions, marks)
        if answer != "unsat":
            return None
        named = {str(mark) for mark in solver.unsat_core()}
        return [item for mark, item in zip(marks, soft) if str(mark) in named]

    def core(self, soft, hard):
        """A list of the statements in soft that cannot stand together with hard, none of which can be left out. None if
        they can stand together, or Z3 cannot tell."""
        found = self._unsat(soft, hard)
        for item in list(found or []):  # Leave out each one the clash does not need.
            if len(found) > 1 and item in found:
                smaller = self._unsat([other for other in found if other is not item], hard)
                if smaller is not None:
                    found = smaller
        return found

    def shortest(self, soft, hard, found):
        """A clash with as few statements as there can be, trying the smaller sets in turn while TRIES allows. Whether it
        is the shortest: only where Z3 settled every smaller set."""
        tried, unsettled = 0, False
        for count in range(1, len(found)):
            smaller = unsettled  # A smaller set Z3 could not settle.
            for chosen in combinations(soft, count):
                tried += 1
                if tried > TRIES:
                    return found, False
                answer = self.check([*hard, *(condition for _, condition in chosen)])[0]
                if answer == "unsat":
                    return list(chosen), not smaller
                unsettled = unsettled or answer == "open"
        return found, not unsettled

    def frees(self, soft, hard, found):
        """The fewest statements to give up so that the rest stand together: any one of these, or else two together."""
        def stands(left):
            return self.check([*hard, *(condition for key, condition in soft if key not in left)])[0] == "sat"

        keys, inside = [key for key, _ in soft], [key for key, _ in found]
        ones = [[key] for key in inside if stands({key})]
        if ones:
            return ones
        twos, tried = [], 0
        for key in inside:
            for other in keys:
                if other == key or other in inside and keys.index(other) < keys.index(key):
                    continue
                tried += 1
                if tried > TRIES:
                    return twos
                if stands({key, other}):
                    twos.append([key, other])
        return twos

    def moved(self, key, soft, hard):
        """The number a statement must take instead, so that it stands with the others: for an equality the nearest one,
        else the most or least the others allow. None where no number would do, or none is nearest, as next to a value
        the others rule out."""
        condition = dict(soft)[key]
        parsed = _comparison(condition)
        if parsed is None or parsed[1] in ("<", ">") or self.spent >= BUDGET:
            return None
        expression, op, number = parsed
        solver = engine.Optimize(ctx=self.ctx)
        solver.set("rlimit", LIMIT)
        solver.add(*hard, *(other for name, other in soft if name != key))
        if op == "==":
            gap = engine.FreshReal("gap", self.ctx)
            solver.add(gap >= expression - number, gap >= number - expression)
            handle = solver.minimize(gap)
        else:
            handle = solver.maximize(expression) if op == ">=" else solver.minimize(expression)
        answer = solver.check()
        self.spent = _counted(solver)
        if answer != engine.sat:
            return None
        end = handle.upper() if op == ">=" else handle.lower()
        if not (engine.is_rational_value(end) or engine.is_int_value(end) or engine.is_algebraic_value(end)):
            return None
        # z3's optimizer can answer outside what it was given, as with a power. The case it found must fit everything else,
        # and the plain solver must rule out a number nearer than the one it names.
        kept, found = [*hard, *(other for name, other in soft if name != key)], solver.model()
        value = found.eval(expression, model_completion=True)
        if op == "==":
            gap = engine.If(value >= number, value - number, number - value)
            nearer = engine.And(expression - number < gap, number - expression < gap)
        else:
            nearer = expression > value if op == ">=" else expression < value
        fits = found.eval(engine.And([*kept, engine.BoolVal(True, self.ctx)]), model_completion=True)
        if not engine.is_true(fits) or self.check([*kept, nearer])[0] != "unsat":
            return None
        return _number(number), _number(value)

    # Words.
    def quoted(self, keys):
        return [f"“{key}”" if isinstance(key, str) else f"“{key[1]}”" if len(key) == 3 else _end_words(self.w, *key) for key in keys]

    def change(self, options, soft, hard):
        """The smallest change that frees a clash, in words, and as the form needs it."""
        shown, words = [], []
        for keys in options[:3]:
            if len(keys) == 1 and (moved := self.moved(keys[0], soft, hard)) and (not isinstance(keys[0], str) or _visible(moved[0], keys[0])):
                old, new = moved
                key = keys[0]
                if isinstance(key, str):
                    words.append(f"{show(new, 6)} in place of {show(old, 6)} in “{key}”")
                else:
                    words.append(f"{_end_words(self.w, *key, value=new)} in place of {show(old, 6)}")
                shown.append(dict(give=[self._key(key)], old=old, new=new))
            else:
                words.append(f"giving up {_joined(self.quoted(keys))}")
                shown.append(dict(give=[self._key(key) for key in keys]))
        return (_joined(words, "or") if words else None), shown

    @staticmethod
    def _key(key):
        return dict(words=key) if isinstance(key, str) else dict(name=key[0], side=key[1])

    def case_words(self, point, extra=0, own=None):
        w = self.w
        own = (self.completion(point, [self.failing()]) or self.completion(point)) if own is None else own
        parts = [_named(w, point, extra)] if w.free else []
        def shown(value):
            if isinstance(value, list):
                return ", ".join(map(shown, value))
            return ("yes" if value else "no") if type(value) is bool else show(value, 6)

        # At most eight of the code's own unknowns and two short lists, and how many more there are.
        single = [(name, value) for name, value in own.items() if not isinstance(value, list)]
        short = [(name, value) for name, value in own.items() if isinstance(value, list) and len(value) <= 12]
        kept = dict(single[:8] + short[:2])
        parts += [f"{name} {shown(value)}" for name, value in kept.items()]
        more = len(own) - len(kept)
        return ", ".join(parts) + (f" and {more} more" if more else ""), kept

    # The answer.
    def answer(self):
        w, fm, rules = self.w, self.fm, self.rules
        soft = [(words, condition) for words, condition in self.said] + self.walls
        hard = [condition for _, condition in rules] + self.defs
        shows = dict(kind="statements", result=fm.result, unit=fm.unit, op=fm.op, limit=fm.limit,
                     ranges={name: [row["low"], row["best"], row["high"]] for name, row in w.quantities.items()},
                     units={name: row["unit"] for name, row in w.quantities.items() if row.get("unit")},
                     statements=[dict(words=words, kind=kind) for words, kind in self.kinds.items()])
        if self.check(self.defs)[0] == "unsat":  # Before the rules, which are not to blame where the code has no value anywhere.
            return dict(error=self.nowhere())
        answer, _ = self.check(self.defs + [condition for _, condition in rules])
        if answer == "unsat":
            clash = self.core([(words, condition) for words, condition in rules], self.defs)
            return dict(error=f"The rules cannot all hold at once: {_joined(self.quoted([key for key, _ in clash or rules]))}")
        answer, _ = self.check([*hard, *(condition for _, condition in soft)])
        if answer == "unsat":
            return self.clash(soft, hard, shows)
        if answer == "open":
            return dict(status="inconclusive", says="Z3 could not tell whether what was said can all be true at once." + self.hard_for_z3(),
                        shows=shows)
        everything = [*hard, *(condition for _, condition in soft)]
        possible, _ = self.check([*everything, self.claim()])
        if possible == "unsat":
            return self.never(soft, hard, shows)
        exception, _ = self.check([*everything, self.failing()])
        if exception == "unsat":
            return self.proof(soft, hard, shows)
        if exception == "open":
            return dict(status="inconclusive", says="No failing case turned up in what was said, but one cannot be ruled out." +
                        self.hard_for_z3(), shows=shows)
        return self.case(shows)

    def hard_for_z3(self):
        """Why Z3 may not settle it: one unknown multiplied by another, which it cannot always settle."""
        todo, seen = [*self.defs, *(c for _, c in self.rules), *(c for _, c in self.said), self.result], set()
        while todo:
            node = todo.pop()
            if not engine.is_expr(node) or node.get_id() in seen:
                continue
            seen.add(node.get_id())
            numbers = (engine.is_int_value, engine.is_rational_value, engine.is_algebraic_value)
            if engine.is_mul(node) and sum(not any(test(child) for test in numbers) for child in node.children()) > 1:
                return " The code multiplies one unknown by another, which Z3 cannot always settle."
            todo.extend(node.children())
        return ""

    def clash(self, soft, hard, shows):
        found = self.core(soft, hard)
        if found is None:
            return dict(status="inconclusive", says="What was said cannot all be true at once, but Z3 could not tell why." +
                        self.hard_for_z3(), shows=shows)
        found, shortest = self.shortest(soft, hard, found)
        needs = self.core([(words, condition) for words, condition in self.rules], [*self.defs, *(condition for _, condition in found)]) or []
        change, moves = self.change(self.frees(soft, hard, found), soft, hard)
        says = f"What was said cannot all be true at once: {_joined(self.quoted([key for key, _ in found]))} cannot stand together"
        says += f", given that {_joined(self.quoted([key for key, _ in needs]))}." if needs else "."
        if not shortest:
            says += " Z3 could not rule out a shorter list."
        if change:
            says += f" The smallest change that frees it is {change}."
        shows |= dict(clash=[self._key(key) for key, _ in found], shortest=shortest, needs=[key for key, _ in needs], frees=moves)
        return dict(status="inconclusive", says=says, shows=shows, formula=self.formula(None))

    def never(self, soft, hard, shows):
        """The claim cannot hold in any case that fits what was said."""
        hard = [*hard, self.claim()]
        found = self.core(soft, hard) or []
        found, shortest = self.shortest(soft, hard, found) if found else (found, False)
        needs = self.core([(words, condition) for words, condition in self.rules],
                          [*self.defs, self.claim(), *(condition for _, condition in found)]) or []
        change, moves = self.change(self.frees(soft, hard, found), soft, hard) if found else (None, [])
        says = f"That {self.fm.claimed} cannot be true with what was said"
        if found:
            says += f": it clashes with {_joined(self.quoted([key for key, _ in found]))}"
            says += f", given that {_joined(self.quoted([key for key, _ in needs]))}." if needs else "."
            if not shortest:
                says += " Z3 could not rule out a shorter list."
        else:
            says += "."
        if change:
            says += f" The smallest change that frees it is {change}."
        point, value, case = self.nearest()
        if point is not None:
            words, own = self.case_words(point, self.extra)
            says += f" One case that fits what was said is {words}, where {label(self.fm.result)} is {_value(self.w, value)}."
        shows |= dict(clash=[self._key(key) for key, _ in found], shortest=shortest, needs=[key for key, _ in needs], frees=moves, claimed=True)
        return dict(status="counterexample", says=says, shows=self.spread(shows, point, 0.0), case=case, formula=self.formula(point, value))

    def proof(self, soft, hard, shows):
        w, fm = self.w, self.fm
        tracked = soft + [(("rule", words, 0), condition) for words, condition in self.rules]
        rests = self.core(tracked, [*self.defs, self.failing()]) or []
        closest, reached, never, own, settled, extra = self.closest(soft, hard)
        # Name the ends of the ranges the closest case lies on. An end it keeps away from is not what holds the claim up.
        touched = set(_touched(w, closest))
        said = [key for key, _ in rests if isinstance(key, str) or len(key) == 2 and key in touched]
        needs = [key[1] for key, _ in rests if isinstance(key, tuple) and len(key) == 3]
        hard_failing = [*hard, self.failing()]
        kept = [item for item in rests if item[0] in said]
        change, moves = self.change(self.frees(soft, hard_failing, kept), soft, hard_failing) if kept else (None, [])
        words, own = self.case_words(closest, extra, own)
        says = "No case that fits what was said fails."
        if said:
            says += f" It rests on {_joined(self.quoted(said))}"
            says += f", given that {_joined([f'“{rule}”' for rule in needs])}." if needs else "."
        elif needs:
            says += f" It rests on {_joined([f'“{rule}”' for rule in needs])}."
        if words:
            says += f" {'It comes closest at' if settled else 'The closest case Z3 found is'} {words}, where {label(fm.result)} is "
            says += f"{w.reading(reached)}."
        if change:
            says += f" The smallest change that lets it fail is {change}."
        whole = _box_shown(w, {name: (row["low"], row["high"]) for name, row in w.quantities.items()})
        shows |= dict(kind="proof", proved="all", starts=[dict(at={}, share=1.0) | (dict(box=_listed(w, whole)) if whole else {})] if w.free else [],
                      left=0,
                      closest=dict(**_closest_shown(closest), value=reached, never=_level(w, never), own=own),
                      rests=[dict(name=key[0], side=key[1]) for key in said if isinstance(key, tuple)],
                      said=[key for key in said if isinstance(key, str)], needs=needs, frees=moves,
                      beyond=_beyond(w, self.further) if w.free else None)
        return dict(status="supported", says=says, shows=shows, formula=self.formula(closest, reached, proved=True))

    def own_values(self, found):
        listed = {term.get_id() for terms in self.lists.values() for term in terms}
        own = {name: _number(found.eval(term, model_completion=True)) for name, term in self.own.items() if term.get_id() not in listed}
        return own | {name: [_number(found.eval(term, model_completion=True)) for term in terms] for name, terms in self.lists.items()}

    def closest(self, soft, hard):
        """Where a proved claim comes closest to failing: a case whose result lies as near the limit as twelve halvings
        find, the level Z3 proved the result never reaches, and the code's own unknowns in that case. Where the result
        reaches the limit itself, as an at most claim allows, the case is there and no such level is named. Then whether
        Z3 settled every halving: where it could not, the case is only the closest it found. Last, the extra digits that
        print the case, or None for every digit: Z3's own case stands where its rounding comes less near. Then whether a
        case lies nearer the limit by a digit the sentence shows: where one does, the case is only the closest found."""
        w, fm = self.w, self.fm
        op = "<" if fm.op in ("<", "<=") else ">"
        everything = [*hard, *(condition for _, condition in soft)]
        answer, solver = self.check(everything)
        if answer != "sat":
            return {}, None, fm.limit, {}, True, None
        found, never, settled = solver.model(), fm.limit, True
        reached = _number(found.eval(self.result, model_completion=True))
        for _ in range(12):
            middle = (reached + never) / 2
            answer, solver = self.check([*everything, engine.Not(COMPARE[op](self.result, self.value(middle)))])
            if answer == "sat":
                found = solver.model()
                reached = _number(found.eval(self.result, model_completion=True))
            elif answer == "unsat":
                never = middle
            else:
                settled = False
                break
        if never == fm.limit and fm.op in ("<=", ">="):  # It never passes the limit. Does it reach it?
            answer, solver = self.check([*everything, engine.Not(COMPARE[op](self.result, self.value(fm.limit)))])
            if answer == "sat":
                found = solver.model()
                reached = _number(found.eval(self.result, model_completion=True))
            if answer != "unsat":
                never = None
        point = {name: _number(found.eval(self.terms[name], model_completion=True)) for name in w.free}
        rounded = {name: min(max(w.snap(name, value, 1), w.quantities[name]["low"]), w.quantities[name]["high"]) for name, value in point.items()}
        for name, side in _touched(w, rounded):
            rounded[name] = w.quantities[name][side]
        if rounded != point:  # Rounded as a person would write it down, if the case stays as close.
            answer, solver = self.check([*self.fixed(rounded), *everything, engine.Not(COMPARE[op](self.result, self.value(reached)))])
            if answer == "sat":
                found, point = solver.model(), rounded
                reached = _number(found.eval(self.result, model_completion=True))
        extra = next((more for more in range(1, 12) if _printed(w, point, more)), None) if point == rounded else None
        nearer = _nearer(w, reached, never, op) if settled else None  # Where the halvings left a wide gap, a case nearer the limit
        if nearer is not None and self.check([*everything, engine.Not(COMPARE[op](self.result, self.value(nearer)))])[0] != "unsat":
            settled = False  # by a digit the sentence shows, or a question left open, means the case named is only the closest found.
        return point, reached, never, self.own_values(found), settled, extra

    def nearest(self):
        """The nearest case from the best guess where the claim fails: the point the sentence names, the value there and
        the case as the evidence keeps it. The evidence and the page keep it in six digits that still fail, self.written,
        and no case where none do; the sentence then names it with the digits it needs, self.extra."""
        w = self.w
        self.written, self.extra = None, 0
        if not w.free:
            answer, solver = self.check([*self.everything(), self.failing()])
            if answer != "sat":
                return None, None, None
            return {}, _number(solver.model().eval(self.result, model_completion=True)), dict(assignments={})
        best = w.best()
        if math.isfinite(w.at(best)) and not w.holds(float(w.at(best))):
            point, safe = {name: best[name] for name in w.free}, 0.0
            self.safe, self.first = 0.0, True
            self.written, self.extra = _readable(w, point, own=True)
            point, self.extra = (self.written, self.extra) if self.written else (point, None)  # Else every digit it has.
        else:
            found, point = self.search(1.0)
            if found != "case":
                return None, None, None
            safe, point = _bisect(self.further, w, point, None, 8)
            self.written, extra = _readable(w, point, away=_around(w, best, safe), near=2 * _reach(w, point))
            point, self.extra = (self.written, extra) if self.written else _said(w, point)
            self.safe, self.first = safe, False
        value = float(w.at({**best, **point}))
        return point, value, dict(assignments=point, value=value) if self.written else None

    def further(self, share, center=None, op=None, limit=None):
        return self.search(share, center, op, limit)

    def case(self, shows):
        w, fm = self.w, self.fm
        point, value, case = self.nearest()
        if point is None:
            return dict(status="inconclusive", says="No failing case turned up in what was said, but one cannot be ruled out." +
                        self.hard_for_z3(), shows=shows)
        words, own = self.case_words(point, self.extra)
        if w.free and self.first:
            says = f"It can fail even at your best guess, as at {words}, where {label(fm.result)} is {w.reading(value)}."
        else:
            says = f"The nearest case where it fails is {words}, where {label(fm.result)} is {_value(w, value)}."
            if len(w.free) > 1 and self.safe > 0.005:
                says += f" It is safe while each quantity moves less than {math.floor(self.safe * 100)}% of the way to its limits."
        if not self.first and len(w.free) + len(self.own) > 1:
            says += " It counts every mix of values that fits what was said as possible."
        shows |= dict(kind="proof", proved="some")
        return dict(status="counterexample", says=says, shows=self.spread(shows, point, self.safe), case=case and case | dict(own=own),
                    formula=self.formula(point, value))

    def spread(self, shows, point, safe):
        """The ranges proved from other starting points, with a failing case just outside each. The best guess's own row
        keeps the case as the evidence does."""
        w = self.w
        if not w.free or point is None:
            return shows | dict(starts=[], left=0)
        best = w.best()
        rows, left = _spread(w, self.further, _start_shown(w, best, safe, self.written, rounded=True), [point], lambda: BUDGET - self.spent)
        return shows | dict(starts=rows, left=left)

    # The formula beside the code.
    def formula(self, point, value=None, proved=False):
        """What the formula alone finds, and whether the two answers disagree."""
        fm, w = self.fm, self.w
        reading = _exact(engine, fm, self.ctx)
        if reading is None:
            return dict(says="Z3 cannot read the formula exactly, so it is not compared.", disagree=False)
        fm.exactly, best = reading.fails_at, fm.best()
        answer, found = reading.search(1.0) if fm.holds(float(fm.at(best))) else ("best", None)
        if answer == "best":
            alone = f"The formula alone already fails at your best guess, where {label(fm.result)} is {fm.reading(float(fm.at(best)))}."
            found = {name: best[name] for name in fm.free}
        elif answer == "case":
            safe, found = _bisect(lambda share, center: reading.search(share), fm, found, None, 8)
            found, extra = _said(fm, found)
            alone = f"The formula alone fails at {_named(fm, found, extra)}, where {label(fm.result)} is {_value(fm, float(fm.at({**best, **found})))}."
        elif answer == "none":
            alone = "The formula alone finds no exception inside your ranges."
        else:
            alone = "The formula alone cannot be settled exactly."
        result = dict(says=alone, disagree=False)
        if proved and found is not None:
            # The code holds everywhere it allows. Does it allow the formula's failing case?
            shared = {name: value for name, value in found.items() if name in self.terms}
            allowed, _ = self.check([*self.fixed(shared), *self.everything(), *(condition for _, condition in self.walls)])
            if allowed == "sat":
                point, value = shared, float(w.at({**w.best(), **shared}))
                if math.isfinite(value):
                    result["says"] += f" The code allows that case and gives {w.reading(value)} there."
            else:
                soft = [(words, condition) for words, condition in self.said]
                out = self.core(soft + [(("rule", words), condition) for words, condition in self.rules], [*self.defs, *self.fixed(shared)])
                if out:
                    keys = [key[1] if isinstance(key, tuple) else key for key, _ in out]
                    result["says"] += f" What was said rules that case out: {_joined([f'“{key}”' for key in keys])}."
                return result
        if point is None or value is None or not math.isfinite(value):
            return result
        box = {name: (fm.quantities[name]["low"], fm.quantities[name]["high"]) for name in fm.free}
        points = _points(fm, box, best)
        values = np.asarray(np.broadcast_to(fm.at({**best, **dict(zip(fm.free, points.T))}), len(points)), float)
        values = values[np.isfinite(values)]
        if not values.size:
            return result
        slack = 0.01 * fm.scale
        low, high = float(values.min()), float(values.max())
        if not low - slack <= value <= high + slack:
            there = float(fm.at({**best, **{name: point[name] for name in point if name in fm.quantities}}))
            result["says"] += (f" There the code gives {w.reading(value)}, outside anything the formula gives in your ranges"
                               f"{f', which is {fm.reading(there)} at that case' if math.isfinite(there) else ''}. "
                               "The two disagree, so this counts as undecided.")
            result["disagree"] = True
        return result


def work(job):
    """Run the code once in Z3 and answer. Errors come back in words, with the line they are on."""
    try:
        code = _Code(job)
    except Stopped:
        return dict(error=f"Stopped after {STEPS:,} steps. Look for a loop that never ends")
    except engine.Z3Exception as error:
        text = str(error)
        if "cast to concrete Boolean" in text:
            text = "if, while, and, or, not, in and a chain such as a < b < c cannot look at an unknown. Use If, And, Or and Not"
        return dict(error=f"{_line(error)}{text}"[:300])
    except (ValueError, TypeError, ZeroDivisionError, KeyError, IndexError, NameError) as error:
        return dict(error=f"{_line(error)}{error}"[:300])
    found = code.answer()
    if "error" in found:
        return found
    formula = found.pop("formula", None) or code.formula(None)
    says = f"{found['says']} {formula['says']}"
    status = "inconclusive" if formula["disagree"] else found["status"]
    details = dict(method="exact", units=code.spent, shows=found.get("shows", {}))
    if "case" in found and found["case"]:
        details["case"] = found["case"]
    return dict(status=status, says=says, details=details)
