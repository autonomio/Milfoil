"""Bounded ordinal searches within ordered rows of an exact experiment."""

from collections import deque
from copy import deepcopy
from itertools import pairwise
from math import isfinite
from operator import eq, lt


def _compile(ranks, width):
    if not isinstance(ranks, list) or not 2 <= len(ranks) <= min(32, width):
        raise ValueError("A pattern needs 2 to 32 slots and must fit within one grid row")
    fixed = [rank for rank in ranks if rank is not None]
    if len(fixed) < 2 or any(type(r) is not int for r in fixed):
        raise ValueError("Use integer ranks or null with at least two fixed slots")
    levels = set(fixed)
    if levels != set(range(len(levels))):
        raise ValueError("Pattern ranks must be consecutive from zero")

    # Adjacent comparisons in rank order suffice, including ties. Negative
    # offsets align different pattern lengths to the end of one shared window.
    slots = sorted((r, i - len(ranks)) for i, r in enumerate(ranks) if r is not None)
    return [(i, j, eq if a == b else lt) for (a, i), (b, j) in pairwise(slots)]


class Patterns:
    """Count overlapping matches along the fastest varying axis in declared order."""

    def __init__(self, patterns, displays, cardinalities, *, regular, retain):
        if not isinstance(patterns, dict) or len(patterns) > 32:
            raise ValueError("Declare at most 32 named patterns")
        if patterns and not regular:
            raise ValueError("Patterns require an exact, uncompressed grid")
        if type(retain) is not int or not 0 <= retain <= 10_000:
            raise ValueError("Retain between 0 and 10000 matches per pattern")
        axis = next((k for k, n in reversed(cardinalities.items()) if n > 1), None)
        self._width = cardinalities.get(axis, 0)
        self._retain = retain
        self._rules, self._results = {}, {}
        self._next = 0
        for name, spec in patterns.items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(spec, dict)
                    or spec.keys() != {"display", "ranks"}):
                raise ValueError("Each named pattern requires display and ranks")
            key, ranks = spec["display"], spec["ranks"]
            if not isinstance(key, str) or key not in displays:
                raise ValueError(f"Unknown pattern display {key!r}")
            tests = _compile(ranks, self._width)
            self._rules[name] = (key, len(ranks), tests)
            self._results[name] = dict(display=key, axis=axis, count=0, matches=[])
        self._keys = {key for key, _, _ in self._rules.values()}
        self._window = deque(maxlen=max((size for _, size, _ in self._rules.values()), default=0))

    def add(self, index, controls, outputs):
        if not self._rules:
            return
        if type(index) is not int or index != self._next:
            raise ValueError("Supply consecutive zero-based points for pattern search")
        values = {key: outputs.get(key) for key in self._keys}
        if any(type(x) is not int and (type(x) is not float or not isfinite(x)) for x in values.values()):
            raise ValueError("Pattern displays require finite numeric observations")
        if index % self._width == 0:
            self._window.clear()
        point = dict(index=index, controls=controls.copy())
        self._window.append((point, values))
        self._next += 1
        for name, (key, length, tests) in self._rules.items():
            if len(self._window) < length:
                continue
            if all(op(self._window[i][1][key], self._window[j][1][key]) for i, j, op in tests):
                result = self._results[name]
                result["count"] += 1
                if result["count"] <= self._retain:
                    result["matches"].append(dict(start=self._window[-length][0], end=point))

    def report(self):
        return deepcopy(self._results)


def match_series(values, ranks, *, retain=64):
    """Use the same ordinal query on a finite observation sequence in sample order."""
    query = {"series": {"display": "value", "ranks": ranks}}
    search = Patterns(query, ["value"], {"sample": len(values)}, regular=True, retain=retain)
    for i, value in enumerate(values):
        search.add(i, {"sample": i}, {"value": value})
    return search.report()["series"]
