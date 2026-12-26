"""SciPy asks what is the best you can do. On the shared model it holds one quantity at a time at 15 settings, searches
the rest for the best and the worst result, and finds from where even the worst it found will do. Code beside the model
says what the person can change, what binds them and what they want, and SciPy searches for the best plan."""

import ast
from decimal import Decimal
from importlib import import_module
import json
import math

import numpy as np

from ..fuller_run import _LISTS, _MATHS, _PYTHON
from ..small_model import DRAWS, SEED, _after, _name, _number, _object, _unit, between, label, sentence, show, snap, tidy
from ..solver_minimums import RUNS, _box, _listed, _places, _solver
from ..solver_numeric import scipy as _binding
from . import Card, Code


REACH = 15
CHECKS = 200  # Held searches between and round the settings: midpoints first, then halving, nearest the best guess first.
FINE = 1e-3  # Halving stops at a thousandth of the range: finer than the words ever say an edge.
SPREAD = 500  # Draws of one held search that fail the claim, kept to guide the searches between the settings, spread evenly.
BINS = 1 << 20  # Every point that fails bars its bin of each range, about a millionth of it wide, from every stretch.
# Work is counted in points tried, each weighed by what the formula and its conditions cost, an addition as 1. A dear
# formula tries fewer points, so that the largest claim the binding allows still costs a few seconds.
WORK = 5_000_000  # One held search, both ends: the even draws and the clouds round the most extreme.
SPEND = 600_000_000  # Every search between and round the settings together, as well as at most CHECKS of them.
OVERALL = 400_000_000  # The search over every range, at each end.
DEAR = 600  # What one point may cost before the clouds thin out.
_COST = {"**": 32, "log": 24, "sin": 16, "cos": 16, "exp": 8, "/": 4, "sqrt": 4}  # Against an addition, as measured on numpy.
_FAILS = {"<": "reaches", "<=": "goes above", ">": "goes no higher than", ">=": "falls below"}  # Settings of each quantity held, as a bar each on the page.
_WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}


def _worst_sign(m):
    """+1 where a larger result is worse for the claim, -1 where a smaller one is."""
    return 1 if m.op in ("<", "<=") else -1


def _cost(m):
    """What working out one point costs, counted from the formula and its conditions, with an addition as 1."""
    def walk(node):
        kind, *rest = node
        return (0 if kind in ("num", "name", "pi") else _COST.get(kind, 1)) + sum(walk(part) for part in rest if isinstance(part, tuple))
    return 2 + walk(m.formula) + sum(walk(left) + walk(right) + 1 for left, _, right in m.conditions)


def _refine(cost, points, scores, moving, low, high, per=16):
    """Clouds that shrink round the eight best points so far, for many held settings at once. points (I, N, k) and
    scores (I, N) are each setting's own; moving (I, k) marks the columns a setting searches. Each setting gets the same
    clouds from one fixed seed as it would alone, so a repeat, or a setting searched with others, finds the same."""
    count, _, k = points.shape
    order = np.argpartition(scores, 7, axis=1)[:, :8] if scores.shape[1] > 8 else np.tile(np.arange(scores.shape[1]), (count, 1))
    order = np.take_along_axis(order, np.lexsort((order, np.take_along_axis(scores, order, axis=1)), axis=1), axis=1)
    centres = np.take_along_axis(points, order[..., None], axis=1)
    best = np.take_along_axis(scores, order, axis=1)
    columns = [np.flatnonzero(row) for row in moving]
    rng, span = np.random.default_rng(SEED), high - low
    for step in range(25):
        drawn = rng.standard_normal((centres.shape[1], per, len(columns[0])))
        noise = np.zeros((count, centres.shape[1], per, k))
        for i, own in enumerate(columns):
            noise[i][..., own] = drawn
        cloud = np.clip(centres[:, :, None, :] + noise * (0.25 * 0.7**step) * span, low, high)
        tried = cost(cloud)
        pick = tried.argmin(axis=2)
        found = np.take_along_axis(tried, pick[..., None], axis=2)[..., 0]
        better = found < best
        centres = np.where(better[..., None], np.take_along_axis(cloud, pick[..., None, None], axis=2)[:, :, 0, :], centres)
        best = np.where(better, found, best)
    point = centres[np.arange(count), best.argmin(axis=1)]
    # A value within a hundred-thousandth of an end is that end, so a corner reads as the corner.
    snapped = np.where(moving & (abs(point - low) < 1e-5 * span), low, np.where(moving & (abs(point - high) < 1e-5 * span), high, point))
    return np.where((cost(snapped[:, None, :])[:, 0] <= best.min(axis=1))[:, None], snapped, point)


class _Tried:
    """Every point SciPy works out, by every search, as it bears on each quantity: with every other choice at what is
    leant to. For each quantity, the bins of its range where a point failed the claim, and at each setting watched the
    worst point found there. The 15 settings and what is leant to are watched from the first point, and for each it also
    keeps whether a point that failed lies in its bin below it or above it. Also the worst point found, and the worst
    with every choice at what is leant to."""

    def __init__(self, m):
        self.m, self.sign, names, lean = m, _worst_sign(m), m.free, m.best()
        self.low = np.array([m.quantities[name]["low"] for name in names], float)
        self.high = np.array([m.quantities[name]["high"] for name in names], float)
        self.step = BINS / np.where(self.high > self.low, self.high - self.low, 1.0)
        # For each quantity, the bins where a point failed, and the bins that hold a setting watched.
        self.bins, self.near = np.zeros((len(names), BINS), bool), np.zeros((len(names), BINS), bool)
        self.choices = [names.index(name) for name in m.choices]
        self.leant = np.array([lean[name] for name in m.choices], float)
        self.found = {name: {} for name in names}  # Each setting watched, with the worst failing point found there.
        self.watched = {name: np.empty(0) for name in names}
        self.worst = self.leaning = None
        self.first = {name: np.unique([*np.linspace(m.quantities[name]["low"], m.quantities[name]["high"], REACH), lean[name]])
                      for name in names}
        self.homes = {name: self._bins(k, self.first[name]) for k, name in enumerate(names)}
        # Where no other setting shares the bin of an end of the range, a point at that end changes no side.
        self.alone = [len(self.homes[name]) < 2 or self.homes[name][1] != 0 and self.homes[name][-2] != BINS - 1 for name in names]
        self.sides = {name: np.zeros((len(values), 2), bool) for name, values in self.first.items()}
        for name, values in self.first.items():
            self.watch([(name, value) for value in values])

    def watch(self, items):
        for name, value in items:
            self.found[name].setdefault(float(value), None)
        for name in {name for name, _ in items}:
            k = self.m.free.index(name)
            self.watched[name] = np.array(sorted(self.found[name]), float)
            self.near[k, self._bins(k, self.watched[name])] = True

    def _bins(self, k, values):
        return np.clip(((np.asarray(values, float) - self.low[k]) * self.step[k]).astype(np.intp), 0, BINS - 1)

    def clean(self, name, value):
        """Whether no point that failed lies in the bin of value below it, at it, and above it. Where value is not
        watched from the first point, a point anywhere in its bin counts on every side."""
        k = self.m.free.index(name)
        i = int(np.searchsorted(self.first[name], value))
        if i < len(self.first[name]) and self.first[name][i] == value:
            below, above = self.sides[name][i]
            return not below, self.found[name][float(value)] is None, not above
        whole = not self.bins[k, self._bins(k, value)]
        return whole, whole, whole

    def between(self, name, low, high):
        """Whether a point that failed lies in a bin between two settings, or in their one bin where they share it."""
        k = self.m.free.index(name)
        a, b = self._bins(k, [low, high])
        return bool(self.bins[k, a]) if a == b else bool(self.bins[k, a + 1:b].any())

    def _keep(self, name, value, i, results, points):
        """Point i at a setting watched, kept where it is worse than the worst found there so far."""
        old = self.found[name][value]
        if old is None or self.sign * (old[0] - results[i]) < 0:
            self.found[name][value] = (float(results[i]), dict(zip(self.m.free, map(float, points[i]))))

    def __call__(self, points, results):
        """points (P, k) in the order of the free quantities, results (P,): keeps what each failing point bars. Only a
        point in the bin of a setting watched is looked at more closely, and a run of points at one value only once."""
        bad = np.isfinite(results) & ~np.asarray(self.m.holds(results), bool)
        if not bad.any():
            return
        points, results, names = points[bad], results[bad], self.m.free
        at = points[:, self.choices] == self.leant
        count = at.sum(axis=1)
        whole = count == len(self.choices)
        score = self.sign * results
        # The worst found, and the worst with every choice at what is leant to, the first of them where several tie.
        i = int(np.argmax(score))
        if self.worst is None or self.sign * (self.worst[0] - results[i]) < 0:
            self.worst = (float(results[i]), dict(zip(names, map(float, points[i]))))
        if whole.any():
            i = int(np.flatnonzero(whole)[np.argmax(score[whole])])
            if self.leaning is None or self.sign * (self.leaning[0] - results[i]) < 0:
                self.leaning = (float(results[i]), dict(zip(names, map(float, points[i]))))
        where = np.clip(((points - self.low) * self.step).astype(np.intp), 0, BINS - 1)
        for k, name in enumerate(names):
            if k in self.choices:  # A point bears on a choice where every other choice is at what is leant to.
                mine = np.flatnonzero(count - at[:, self.choices.index(k)] == len(self.choices) - 1)
            else:
                mine = None if whole.all() else np.flatnonzero(whole)
            home = where[:, k] if mine is None else where[mine, k]
            if not len(home):
                continue
            self.bins[k, home] = True
            close = np.flatnonzero(self.near[k, home])
            if not len(close):
                continue
            rows = close if mine is None else mine[close]
            column, home = points[rows, k], home[close]
            if self.alone[k]:  # Clouds that reach an end of a range stop there: at an end only the worst point counts.
                for end in (self.low[k], self.high[k]):
                    if (there := column == end).any():
                        self._keep(name, float(end), rows[there][np.argmax(score[rows[there]])], results, points)
                        rows, column, home = rows[~there], column[~there], home[~there]
                if not len(rows):
                    continue
            starts = np.r_[0, np.flatnonzero(column[1:] != column[:-1]) + 1]  # A held search's points come in runs.
            value, base = column[starts], home[starts]
            first, sides, homes = self.first[name], self.sides[name], self.homes[name]
            place = np.searchsorted(first, value)  # Each value lies between the settings place - 1 and place.
            above, below = np.minimum(place, len(first) - 1), np.maximum(place - 1, 0)
            for i, side, near in ((above, 0, value < first[above]), (below, 1, value > first[below])):
                sides[i[near & (base == homes[i])], side] = True
            watched = self.watched[name]
            spot = np.minimum(np.searchsorted(watched, value), len(watched) - 1)
            if not (hit := watched[spot] == value).any():
                continue
            # The worst point of each run at a setting watched, then of each setting, the first of them where several tie.
            mark = score[rows]
            top = np.maximum.reduceat(mark, starts)
            tops = np.flatnonzero(mark == np.repeat(top, np.diff(np.r_[starts, len(mark)])))
            firsts, slot, top = rows[tops[np.searchsorted(tops, starts[hit])]], spot[hit], top[hit]
            best = np.full(len(watched), -np.inf)
            np.maximum.at(best, slot, top)
            winners = np.flatnonzero(top == best[slot])
            for i in winners[np.unique(slot[winners], return_index=True)[1]]:
                self._keep(name, float(watched[slot[i]]), firsts[i], results, points)


class _Reach:
    """How far the result can still go with one quantity held: the best and the worst a search finds there. Every other
    choice stays at what the person leans to, and every unknown is searched across its range: every corner and up to
    20,000 even draws first, then clouds that shrink round the most extreme. Every held search is counted."""

    def __init__(self, m, extremes, tried):
        self.m, self.sign, self.tried = m, _worst_sign(m), tried
        self.unknown = [name for name in m.free if name not in m.choices]
        cost, places = _cost(m), _places(m)
        self.per = 16 if cost <= DEAR else max(1, 16 * DEAR // cost)
        self.draws = places[:min(len(places), max(64, WORK // cost - 2 * 25 * 8 * self.per))]
        self.checks = int(min(CHECKS, SPEND // (cost * (len(self.draws) + 25 * 8 * self.per))))
        self.seeds = [row["at"] for row in extremes.values()]
        self.low = np.array([m.quantities[name]["low"] for name in m.free], float)
        self.high = np.array([m.quantities[name]["high"] for name in m.free], float)
        self.searched, self.found = 0, []  # Every held search, and each end it found with the point where.

    def meets(self, value):
        return bool(math.isfinite(value) and self.m.holds(value))

    def at(self, name, value, ends=("best", "worst")):
        return self.search([(name, value)], ends)[0]

    def search(self, items, ends=("best", "worst")):
        """For each (quantity, setting): the best and the worst found with it held there, each with the point where."""
        out = {}
        # Settings that search as many unknowns go together, as many at a time as two million values of points allow.
        # Each is worked out on its own, so how many go together changes nothing found.
        together = max(16, 2_000_000 // ((len(self.draws) + len(self.seeds)) * len(self.m.free)))
        for size in sorted({len(self.unknown) - (name in self.unknown) for name, _ in items}):
            same = [i for i, (name, _) in enumerate(items) if len(self.unknown) - (name in self.unknown) == size]
            for start in range(0, len(same), together):
                part = same[start:start + together]
                out |= dict(zip(part, self._held([items[i] for i in part], ends)))
        return [out[i] for i in range(len(items))]

    def _held(self, items, ends):
        m, names = self.m, self.m.free
        self.searched += len(items)
        self.tried.watch(items)
        lean = m.best()
        fixed = np.array([[other not in self.unknown or other == name for other in names] for name, _ in items])
        values = np.array([[float(value) if other == name else lean[other] for other in names] for name, value in items])

        def result(points):
            flat = points.reshape(-1, len(names))
            got = np.broadcast_to(m.at(lean | dict(zip(names, flat.T))), len(flat))
            self.tried(flat, got)
            return got.reshape(points.shape[:-1])

        def said(point, value):
            return (float(value) if math.isfinite(value) else math.nan), dict(zip(names, map(float, point)))

        if fixed.all():  # Nothing left to search: the formula there is both ends, and it counts like every end found.
            out = [{end: said(point, value) for end in ends} for point, value in zip(values, result(values))]
            self.found += [(end, *row[end]) for row in out for end in ends if math.isfinite(row[end][0])]
            return out
        base = self.draws
        if self.seeds:
            base = np.concatenate([base, np.array([[seed[name] for name in names] for seed in self.seeds], float)])
        points = np.where(fixed[:, None, :], values[:, None, :], base[None])
        tried, out = result(points), [{} for _ in items]
        # Draws found failing, as many as SPREAD spread evenly, guide the searches between the settings as the ends do.
        failing = np.argwhere(np.isfinite(tried) & ~np.asarray(m.holds(tried), bool))
        failing = failing[np.linspace(0, len(failing) - 1, min(len(failing), SPREAD)).astype(int)] if len(failing) else failing
        self.found += [("worst", float(tried[i, j]), dict(zip(names, map(float, points[i, j])))) for i, j in failing]
        for end in ends:
            sign = -self.sign if end == "best" else self.sign  # +1 looks for the largest result, -1 for the smallest.

            def cost(points, sign=sign):
                return np.where(np.isfinite(y := -sign * result(points)), y, np.inf)

            scores = np.where(np.isfinite(tried), -sign * tried, np.inf)
            point = _refine(cost, points, scores, ~fixed, self.low, self.high, self.per)
            for i, (here, value) in enumerate(zip(point, result(point))):
                out[i][end] = said(here, value) if np.isfinite(scores[i]).any() else (math.nan, {})
                if math.isfinite(out[i][end][0]):
                    self.found.append((end, *out[i][end]))
        return out

    def rows(self):
        """Each quantity held at 15 settings across its range."""
        settings = [(name, float(value)) for name in self.m.free
                    for value in np.linspace(self.m.quantities[name]["low"], self.m.quantities[name]["high"], REACH)]
        rows = {name: [] for name in self.m.free}
        for (name, value), found in zip(settings, self.search(settings)):
            rows[name].append((value, found))
        return rows

    def bears(self, point, name):
        """Whether a point counts for one quantity held at its value: every other choice there is at what is leant to."""
        lean = self.m.best()
        return name in point and all(point.get(other) == lean[other] for other in self.m.choices if other != name)

    def stretches(self, rows, failing, settings=()):
        """Where even the worst found meets the claim, as stretches of each range. The failing points the run kept count
        as settings that fail, and settings held besides the 15 count as settings. Between each two neighbouring
        settings that meet the midpoint is searched too, and each edge is halved to a thousandth of the range, nearest
        the best guess first. What is left of the CHECKS held searches goes between the settings that meet, the widest
        gaps first and among them nearest the best guess, each edge it finds halved before the next. No stretch holds a
        bin where any point SciPy worked out failed, and each setting keeps the worst point found there by any search.
        Returns the stretches, and the quantities with a first midpoint unsearched or an edge left coarser than a
        thousandth of the range."""
        m = self.m
        known = self.known = {name: {} for name in m.free}  # Each value held, with the worst found there and the point where.

        def note(name, value, worst, point):
            here = known[name].get(value)
            if here is None or not math.isfinite(here[0]) or math.isfinite(worst) and self.sign * (worst - here[0]) > 0:
                known[name][value] = (worst, point)

        def spread(worst, point):
            for name in m.free:
                if self.bears(point, name):
                    note(name, point[name], worst, point)

        for name, row in rows.items():
            for value, found in row:
                note(name, value, *found["worst"])
        for (name, value), found in settings:
            note(name, value, *found["worst"])
        for worst, point in failing:
            spread(worst, point)

        def check(items):
            for (name, value), found in zip(items, self.search(items, ("worst",))):
                note(name, value, *found["worst"])
                if not self.meets(found["worst"][0]) and found["worst"][1]:
                    spread(*found["worst"])

        def pairs(name):
            seen = sorted((value, self.meets(worst)) for value, (worst, _) in known[name].items())
            return list(zip(seen, seen[1:]))

        guess, width = m.best(), {name: m.quantities[name]["high"] - m.quantities[name]["low"] for name in m.free}

        def nearest(between):
            """Midpoints of the neighbouring pairs between says: the widest gaps first, as each halving makes them, and
            among them nearest the best guess."""
            return sorted((_level(b - a, width[name]), abs((a + b) / 2 - guess[name]) / width[name], i, (a + b) / 2, name)
                          for i, name in enumerate(m.free) for (a, ok), (b, also) in pairs(name)
                          if between(ok, also) and b - a > FINE * width[name])

        def meeting(ok, also):
            return ok and also

        def edge(ok, also):
            return ok != also

        middles = nearest(meeting)
        check([(name, middle) for *_, middle, name in middles[:self.checks]])
        left, unchecked = self.checks - min(len(middles), self.checks), {name for *_, name in middles[self.checks:]}
        while left:
            # Each edge halved first; then the next midpoints between settings that meet, breadth-first.
            take = nearest(edge)[:min(left, 16)] or nearest(meeting)[:min(left, 16)]
            if not take:
                break
            check([(name, middle) for *_, middle, name in take])
            left -= len(take)
        edges = nearest(edge)
        for name, found in self.tried.found.items():  # The worst point found at each setting, by whichever search.
            for value, worst in found.items():
                if worst is not None:
                    note(name, value, *worst)
        holds = {}
        for name in m.free:
            runs, start = [], None
            for value, ok in sorted((value, self.meets(worst)) for value, (worst, _) in known[name].items()):
                below, here, above = self.tried.clean(name, value)
                ok = ok and here
                if start is not None and (not ok or not (after and below) or self.tried.between(name, last, value)):
                    runs.append([start, last])
                    start = None
                if ok:
                    start, last, after = value if start is None else start, value, above
            holds[name] = runs + ([[start, last]] if start is not None else [])
        # Each setting's bar keeps the worst found there: its own search's, or a worse point another search found.
        for name, row in rows.items():
            for i, (value, found) in enumerate(row):
                worst, own = known[name][value][0], found["worst"][0]
                if math.isfinite(worst) and (not math.isfinite(own) or self.sign * (worst - own) > 0):
                    row[i] = (value, found | {"worst": known[name][value]})
        return holds, sorted(unchecked | {name for *_, name in edges}, key=m.free.index)

    def ends(self, extremes):
        """The best and the worst found across the run: the search over every range and every held search, and the
        worst of every point worked out where one failed."""
        out = {key: dict(row) for key, row in extremes.items()}
        for end, value, point in self.found + ([("worst", *self.tried.worst)] if self.tried.worst else []):
            sign = self.sign if end == "worst" else -self.sign
            if math.isfinite(value) and (not math.isfinite(out[end]["value"]) or sign * (value - out[end]["value"]) > 0):
                out[end] = dict(value=value, at=point)
        return out

    def leaning(self):
        """The worst found with every choice at what is leant to, from every held search that kept them there and every
        failing point worked out there."""
        lean, worst = self.m.best(), None
        for end, value, point in self.found + ([("worst", *self.tried.leaning)] if self.tried.leaning else []):
            if end == "worst" and all(point.get(name) == lean[name] for name in self.m.choices):
                if worst is None or self.sign * (value - worst[0]) > 0:
                    worst = (value, point)
        return worst or (math.nan, {})


def _level(gap, width):
    """How many halvings of its range a gap between two settings is: a wider gap is searched before a narrower one."""
    return math.floor(math.log2(width / gap) + 1e-9)


def _inward(row, value, up, extra=0):
    """An edge as its range is shown, with extra digits more, rounded up or down towards the side where the claim still
    holds. An edge that sits on a step a tenth as fine, as 6,250 does in a range of 10,000, is shown as it is."""
    if row.get("whole"):
        return float(math.ceil(value - 1e-9) if up else math.floor(value + 1e-9))
    if (exact := _exact(row, value, extra)) is not None:
        return exact
    digits = 2 + extra - math.floor(math.log10(row["high"] - row["low"]))
    scale = 10.0 ** digits
    return (math.ceil(value * scale - 1e-6) if up else math.floor(value * scale + 1e-6)) / scale


def _exact(row, value, extra=0):
    """The value itself, where it sits on the step its range is shown at, with extra digits more, or one a tenth as
    fine; else None."""
    digits = 2 + extra - math.floor(math.log10(row["high"] - row["low"]))
    for more in (0, 1):
        scale = 10.0 ** (digits + more)
        if abs(value * scale - round(value * scale)) < 1e-3:
            return round(value * scale) / scale + 0.0
    return None


def _ends(row, low, high):
    """A stretch's ends as words can show them, each rounded inwards: at the step its range is shown at, or with up to
    three digits more where a narrow stretch needs them to keep its ends apart, or off the end of the range. Narrower
    than that, the settings themselves, which were searched."""
    first, last = low <= row["low"], high >= row["high"]
    for extra in range(4):
        up, down = _inward(row, low, True, extra), _inward(row, high, False, extra)
        if down > row["low"] if first else up < row["high"] if last else up < down:
            return up, down
    return low, high


def _stretch(m, name, low, high):
    """Where even the worst found holds, as a condition on one quantity: at most, at least, between or at. None where it
    is the whole range."""
    row = m.quantities[name]
    unit = f" {row['unit']}" if 0 < len(row["unit"]) <= 24 else ""
    first, last = low <= row["low"], high >= row["high"]
    if first and last:
        return None
    up, down = _ends(row, low, high)
    if first:
        return f"at most {down:,.12g}{unit}"
    if last:
        return f"at least {up:,.12g}{unit}"
    # Two settings whose twelve digits are the same are one setting to the words.
    return f"between {up:,.12g} and {down:,.12g}{unit}" if f"{up:,.12g}" != f"{down:,.12g}" else f"at {up:,.12g}{unit}"


def _where(m, name, low, high):
    """Where one stretch of a quantity lies, as the words write it, each end rounded inwards: up to 7 EUR, from 5 EUR on,
    from 5 to 7 EUR, or at 6 EUR, the one setting SciPy tried there. None where it is the whole range. The page is handed
    this, as the words write it: its own numbers are cut to six digits."""
    row = m.quantities[name]
    unit = f" {row['unit']}" if 0 < len(row["unit"]) <= 24 else ""
    first, last = low <= row["low"], high >= row["high"]
    if first and last:
        return None
    up, down = _ends(row, low, high)
    # One setting, or two whose twelve digits are the same: "from 0.0714285714286 to 0.0714285714286" says nothing more.
    if not (first or last) and f"{up:,.12g}" == f"{down:,.12g}":
        return f"at {up:,.12g}{unit}"
    return f"up to {down:,.12g}{unit}" if first else f"from {up:,.12g}{unit} on" if last else f"from {up:,.12g} to {down:,.12g}{unit}"


def _scope(m, name, low, high, again=False):
    """The settings of one quantity a stretch rests on, said first, as a record: at every price SciPy tried from 5 to 7 EUR.
    With again, for a second stretch of the same quantity, only where. None where it is the whole range."""
    where = _where(m, name, low, high)
    if where is None:
        return None
    if where.startswith("at "):
        return f"at {label(name)} {where[3:]}, the only {label(name)} SciPy tried there that holds"
    return where if again else f"at every {label(name)} SciPy tried {where}"


def _scopes(m, stretches):
    """Several stretches, said first: a second of the same quantity gives only where, and one of another quantity, held
    alone, is another way."""
    said = ""
    for i, (name, low, high) in enumerate(stretches):
        again = i > 0 and name == stretches[i - 1][0]
        said += (", and " if again else ", or " if i else "") + _scope(m, name, low, high, again)
    return "A" + said[1:]  # Every scope starts with at.


def _places_said(m, at, names=None):
    names = [name for name in (m.free if names is None else names) if name in at]
    if not names:
        return ""
    if len(names) > 4:
        names = sorted(names, key=m.swing, reverse=True)
        more = f" and {len(names) - 4} more"
        names = names[:4]
    else:
        more = ""
    parts = [m.say_one(name, at[name]) for name in names]
    return "with " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + more


def _order(m, holds):
    """The quantities in the order the form shows them: choices first, then the nearest stretch where even the worst
    found will do, as the sentence names them."""
    def far(name):
        row, guess = m.quantities[name], m.best()[name]
        stretches = [pair for pair in holds[name] if pair != [row["low"], row["high"]]]
        return min((0.0 if low <= guess <= high else min(abs(guess - low), abs(guess - high)) / (row["high"] - row["low"])
                    for low, high in stretches), default=math.inf)
    return sorted(m.free, key=lambda name: (name not in m.choices, far(name), m.free.index(name)))


def _overall(m, search, tried=None):
    """The best and the worst result over every range, choices included: what SciPy has always found."""
    best, extremes = m.best(), {}
    ends, places = list(_box(m, 1.0).values()), _places(m)
    low, high = np.array(ends).T

    def result(points):
        got = np.broadcast_to(m.at({**best, **dict(zip(m.free, points))}), points.shape[1])
        if tried:
            tried(np.asarray(points, float).T, got)
        return got

    def pick(points, sign):
        cost = sign * result(points.T)
        return points[np.argmin(np.where(np.isfinite(cost), cost, np.inf))]

    worst, scores, dear = -_worst_sign(m), result(places.T), _cost(m)  # The sign of the cost the search makes smallest.
    for key, sign in (("best", -worst), ("worst", worst)):
        cost = sign * scores
        first = places[np.argsort(np.where(np.isfinite(cost), cost, np.inf), kind="stable")[:10]]
        population = np.concatenate([first, places[np.isfinite(cost)][:20 * len(ends) + 30]])
        rounds = int(min(300, max(30, OVERALL // (dear * len(population)))))  # Counted: a dear formula searches fewer rounds.
        found = search(lambda x: np.where(np.isfinite(y := sign * result(x)), y, 1e300), ends, init=population, seed=SEED,
                       maxiter=rounds, tol=1e-10, vectorized=True, updating="deferred", polish=False).x
        near = np.where(abs(found - low) < 1e-5 * (high - low), low, np.where(abs(found - high) < 1e-5 * (high - low), high, found))
        point = pick(np.array([found, near, *first]), sign)
        extremes[key] = dict(value=float(m.at({**best, **dict(zip(m.free, point))})), at=dict(zip(m.free, map(float, point))))
    return extremes


def _choice_said(m, reach, rows, holds, worst, status):
    """The best choice next to what the person leans to: from where even the worst found will do, or how close any
    setting comes, and whether only the end of the range stops it. Where what is leant to holds but the claim fails
    elsewhere in the ranges of the choices, the worst found there and where, which is why it fails."""
    claim = f"{_WORDS[m.op]} {m.limit:,.12g}{m.suffix}"
    anyway = reach.leaning()
    leaning = ", ".join(m.say_one(name, m.best()[name]) for name in m.choices)
    subject, places = label(m.result), _places_said(m, anyway[1], reach.unknown)
    said = (f"With what you lean to, {leaning}, the worst {subject} a search found is {m.reading(anyway[0])}"
            f"{', ' + places if places else ''}." if math.isfinite(anyway[0]) else
            f"With what you lean to, {leaning}, a search found no case where the formula applies.")
    if status == "counterexample" and reach.meets(anyway[0]):
        said += (f" Across your whole range{'s' if len(m.choices) > 1 else ''} of {_listed(m.choices)}, the worst {subject} a search "
                 f"found is {m.reading(worst['value'])}, {_places_said(m, worst['at'])}.")

    def effect(name):
        worst = [found["worst"][0] for _, found in rows[name] if math.isfinite(found["worst"][0])]
        return max(worst) - min(worst) if worst else 0.0

    # The choice to speak of: one that can make even the worst found do, nearest to what is leant to, else the one that moves it most.
    def distance(name):
        row, best = m.quantities[name], m.best()[name]
        return min(0.0 if low <= best <= high else min(abs(best - low), abs(best - high)) / (row["high"] - row["low"])
                   for low, high in holds[name])

    able = [name for name in m.choices if holds[name]]
    name = min(able, key=distance) if able else max(m.choices, key=effect)
    tried = sorted(reach.known[name].items())  # Every setting of it SciPy searched, each with the worst found there.
    words = None
    if holds[name]:
        low, high = min(holds[name], key=lambda pair: abs(pair[0] + pair[1] - 2 * m.best()[name]))
        words = _stretch(m, name, low, high)
        if words:
            inside = low <= m.best()[name] <= high
            said += (f" {_scopes(m, [(name, low, high)])}, even the worst {subject} it found was {claim}"
                     f"{', as with what you lean to' if inside else ''}.")
    else:
        safest = max(tried, key=lambda item: -reach.sign * item[1][0] if math.isfinite(item[1][0]) else -math.inf)
        if math.isfinite(safest[1][0]):
            said += (f" At no {label(name)} SciPy tried was even the worst {subject} it found {claim}: the closest is "
                     f"{m.say_one(name, safest[0])}, at {m.reading(safest[1][0])}.")
    # Where the worst found at every setting searched, checks included, never gets worse towards one end of the range.
    worst = [found for _, (found, _) in tried]
    if all(map(math.isfinite, worst)) and len(set(worst)) > 1:
        steps = -reach.sign * np.diff(worst)
        end = "high" if (steps >= -1e-12 * (1 + max(map(abs, worst)))).all() else "low" if (steps <= 1e-12 * (1 + max(map(abs, worst)))).all() else None
        if end:
            said += (f" Across the settings of {label(name)} SciPy tried, the worst {subject} it found never got worse as {label(name)} went "
                     f"{'up' if end == 'high' else 'down'}: it was best at the end of your range, "
                     f"{m.say_one(name, m.quantities[name][end])}.")
    return said, [name] if words else []


def _zero(value, scale):
    """A value within a millionth of a millionth of its scale is 0: a last bit that another computer may round apart."""
    return 0.0 if abs(value) <= 1e-12 * scale else value


def _digits(value):
    """Every number to 12 significant digits, so that no last bit reaches the evidence."""
    if isinstance(value, dict):
        return {key: _digits(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_digits(item) for item in value]
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.12g}") + 0.0
    return value


def _text(value):
    """A number as text, which the rounding of details leaves as it is: a whole number whole, any other to the 12 digits
    _digits keeps."""
    return str(int(value)) if isinstance(value, (int, np.integer)) else repr(float(f"{value:.12g}") + 0.0)


def _sided(m, value):
    """A result as the page's six digits will hold it, on the side of the limit it is on. Where the nearest six digits
    would carry it across the limit, or onto it from the other side, it comes as text with as many digits as it takes to
    land on its own side, up to the 12 _digits keeps: 7.7777704 beside "at most 7.77777" stays 7.7777704, never 7.77777,
    which keeps the claim, nor a made-up 7.77778. So the page never puts a result on the wrong side of the claim."""
    if not isinstance(value, float) or not math.isfinite(value) or value == 0:
        return value
    if bool(m.holds(tidy(float(f"{value:.12g}") + 0.0))) == bool(m.holds(value)):
        return value
    for digits in range(7, 13):
        if bool(m.holds(shown := float(f"{value:.{digits}g}") + 0.0)) == bool(m.holds(value)):
            return _short(shown)
    return _short(float(_text(value)))


def _short(value):
    """A number as the shortest text that reads back as it: a whole one below 1e16 without its point, and a power of ten
    without the zeros before its digits, as -1.23456789012e-5. From 1e-9 to below 1e100 it is no longer than the 19
    characters, with its quotes, that a number the page's six digits write takes at the most."""
    if value == int(value) and abs(value) < 1e16:
        return str(int(value))
    sign, digits, power = Decimal(repr(value)).normalize().as_tuple()
    digits = "".join(map(str, digits))
    spelled = f"{'-' if sign else ''}{digits[0]}{'.' + digits[1:] if len(digits) > 1 else ''}e{power + len(digits) - 1}"
    mantissa, _, given = repr(value).partition("e")
    return min(f"{mantissa}e{int(given)}" if given else mantissa, spelled, key=len)


def _cut(low, high):
    """Whether the six digits the page's numbers are cut to would move a setting of this range: an end they cannot
    write, or a range so far from 0 against its width that they cannot write its hundredths with a digit to spare. A
    price from 1,000,000 to 1,000,100 EUR is one: six digits write 1,000,071.43 as 1,000,070."""
    if any(isinstance(end, float) and float(f"{float(f'{end:.12g}'):.6g}") != float(f"{end:.12g}") for end in (low, high)):
        return True
    return high > low and math.floor(math.log10(max(abs(low), abs(high)))) - math.floor(math.log10(high - low)) >= 3


@_solver("simulation")
def scipy(_, model):
    """Find how far the result can go with each quantity held, and from where even the worst found will do."""
    search = import_module("scipy.optimize").differential_evolution
    m = model.narrowed()
    if not m.free:
        value = float(m.at(m.best()))
        return ("supported" if m.holds(value) else "counterexample", f"{sentence(label(m.result))} is {m.reading(value)}.",
                [], dict(best=value, worst=value))
    tried = _Tried(m)
    extremes = _overall(m, search, tried)
    reach = _Reach(m, extremes, tried)
    rows = reach.rows()
    if m.choices:
        reach.at(m.choices[0], m.best()[m.choices[0]], ("worst",))  # What they lean to, every choice there.
    # Each quantity held at the best point found so far too, where the claim has its best chance: a narrow stretch that
    # keeps it lies round there, between the settings.
    top = reach.ends(extremes)["best"]["at"]
    held = [(name, float(top[name])) for name in m.free if name in top and all(float(top[name]) != value for value, _ in rows[name])]
    settings = list(zip(held, reach.search(held, ("worst",)))) if held else []
    # Every point the run found failing, so that no stretch can hold one.
    failing = [(value, point) for end, value, point in reach.found if end == "worst" and not reach.meets(value)]
    if math.isfinite(extremes["worst"]["value"]) and not reach.meets(extremes["worst"]["value"]):
        failing.append((extremes["worst"]["value"], extremes["worst"]["at"]))
    holds, rough = reach.stretches(rows, failing, settings)
    width = {name: m.quantities[name]["high"] - m.quantities[name]["low"] for name in m.free}

    def settled(name, value):
        """An end of a stretch as the words and the page both read it: the range's own end, or to 12 digits."""
        row = m.quantities[name]
        return row["low"] if value <= row["low"] else row["high"] if value >= row["high"] else _digits(_zero(value, width[name]))

    holds = {name: [[settled(name, low), settled(name, high)] for low, high in pairs] for name, pairs in holds.items()}
    extremes = reach.ends(extremes)  # The worst and the best found across the whole run, not the search over every range alone.
    status = "supported" if m.holds(extremes["worst"]["value"]) else "counterexample"
    subject, claim = label(m.result), f"{_WORDS[m.op]} {m.limit:,.12g}{m.suffix}"
    worst, best = extremes["worst"], extremes["best"]
    token = m.reading(worst["value"])
    named = []  # The quantities whose stretches the sentence speaks of.
    if m.choices:
        says, named = _choice_said(m, reach, rows, holds, worst, status)
        anyway = reach.leaning()[0]
        token = m.reading(anyway) if math.isfinite(anyway) else None
    elif status == "supported":
        says = (f"The worst {subject} a search of your ranges found is {m.reading(worst['value'])}, {_places_said(m, worst['at'])}, "
                f"so even then it is {claim}.")
    elif not m.holds(best["value"]):
        says = (f"Even the best {subject} a search of your ranges found, {m.reading(best['value'])} {_places_said(m, best['at'])}, "
                f"is not {claim}.")
        token = m.reading(best["value"])
    else:
        says = f"The worst {subject} a search of your ranges found is {m.reading(worst['value'])}, {_places_said(m, worst['at'])}."
        # From where even the worst found will do, nearest the best guess first.
        found = []
        for name in m.free:
            for low, high in holds[name]:
                row, guess = m.quantities[name], m.best()[name]
                far = 0.0 if low <= guess <= high else min(abs(guess - low), abs(guess - high)) / (row["high"] - row["low"])
                if _stretch(m, name, low, high):
                    found.append((far, name, low, high))
        found.sort(key=lambda item: item[0])
        if found:
            says += f" {_scopes(m, [(name, low, high) for _, name, low, high in found[:2]])}, even the worst {subject} it found was {claim}."
            named = [name for _, name, _, _ in found[:2]]
        else:
            says += f" At no setting SciPy tried, holding one quantity at a time, was even the worst {subject} it found {claim}."
    if short := [name for name in m.free if name in rough and name in named]:
        says += (f" SciPy ran out of its {reach.checks} searches between the settings, so some points between the settings "
                 f"of {_listed(short)} went unsearched.")
    size = max([abs(value) for _, value, _ in reach.found] + [abs(worst["value"]), abs(best["value"]), abs(m.limit)])
    cut = {name: _cut(m.quantities[name]["low"], m.quantities[name]["high"]) for name in m.free}

    def place(at):
        return {name: _zero(value, width[name]) for name, value in at.items()}

    def kept(name, value):
        """A setting as the page is handed it: as text where the page's six digits would move it."""
        return _text(value) if cut[name] and isinstance(value, float) else value

    extremes = {key: dict(value=_zero(row["value"], size), at=place(row["at"])) for key, row in extremes.items()}
    shows = _digits(dict(
        # The limit as text, which the page's six digits leave as the claim gives it. Cut to six, "at most 1.88417038536"
        # would read "at most 1.88417": another claim, which a worst found of 1.884170385 breaks while it keeps this one.
        result=dict(name=m.result, unit=m.unit, claim=[m.op, _text(m.limit)]),
        quantities={name: dict(low=kept(name, row["low"]), high=kept(name, row["high"]), best=kept(name, row["best"]), unit=row["unit"],
                               choice=row["choice"]) for name, row in m.quantities.items() if name in m.free},
        reach={name: [[kept(name, _zero(value, width[name])), _sided(m, _zero(found["best"][0], size)), _sided(m, _zero(found["worst"][0], size))]
                      for value, found in row] for name, row in rows.items()},
        meets={name: [reach.meets(found["worst"][0]) for _, found in row] for name, row in rows.items()},
        # Each stretch's ends as text, which the page's six digits leave whole: cut, they could put a setting inside a
        # stretch it lies outside, and the chart's labels apart from the words.
        holds_at={name: [[_text(low), _text(high)] for low, high in pairs] for name, pairs in holds.items()},
        # Where each stretch lies, as the words write it, from the same ends.
        holds_said={name: [_where(m, name, low, high) for low, high in pairs] for name, pairs in holds.items()},
        worst=extremes["worst"], best=extremes["best"], token=token, order=_order(m, holds), rough=rough))
    limits = ["The worst is the worst a search found. It cannot prove that nothing worse lies inside the ranges.",
              "Every value inside a range can happen together with every other, and nothing outside a range was searched."]
    # Beside the status, the worst and the best found are on the side of the limit they are on, as the page's are.
    return status, says, limits, _digits({key: dict(row, value=_sided(m, row["value"])) for key, row in extremes.items()}) | dict(shows=shows)


# Code beside the model: what the person can really change, what binds them and what they want.
FORMAT = (
    '{"code":"...","decide":{...},"quantities":{...}}. code defines one function, the plan. Its arguments are what the person '
    'can really change, and it returns the result of the model for that plan, the number the claim is about. The claim says which '
    'way is better: at least or above wants more, at most or below wants less. Inside the plan, need(...) says what binds them, as '
    'need(hours <= 40) or need(flour_used <= flour_kg, "the flour in the cupboard"): its words name the limit itself, to follow "breaks" or "keeps". The last line calls the plan with what they '
    'would do anyway, as profit = plan(loaves=40, stall="market"). decide gives each argument its range, as '
    '{"loaves":{"low":0,"high":120,"whole":true,"unit":"loaves"}}, or its options, as {"stall":{"options":["market","street"]}}. '
    'The quantities of the model are ready by name, and they are the unknowns: SciPy searches their ranges for the best and the '
    'worst, so never make one an argument. A choice of the model may be an argument, called on the last line with its best value. '
    'quantities adds unknowns the formula left out, in the same format. The code takes one value of each quantity, so leave '
    'each_time out of those it reads: the search of a range already holds its heaviest occasion. Functions, loops, if, lists, dicts, min, max, sum, round, '
    'sqrt, exp and log work as in Python, and norm, binom and poisson have cdf, sf, pmf, pdf and ppf as in scipy.stats. Leave out '
    'imports, classes, lambda, f-strings, print and global, and never change anything outside the plan. One plan may take 20,000 '
    'steps. For example:\n'
    'def plan(loaves, cakes):\n    need(0.5 * loaves + 0.3 * cakes <= flour_kg, "the flour there is")\n'
    '    need(loaves / 12 + cakes / 6 <= oven_hours, "the hours the oven is free")\n'
    '    sold = min(loaves, loaf_demand)\n    return 3.5 * sold + 9 * cakes - 1.2 * loaves - 2.5 * cakes\n'
    'profit = plan(loaves=40, cakes=10)')
_CHANGES = {"append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort"}
NEEDS = 12  # Needs in one plan.
PAGE = 64 << 10  # The most the page's data may take, worked out before anything runs.
_SAY = {"Lt": "below", "LtE": "at most", "Gt": "above", "GtE": "at least", "Eq": "equal to"}


def _and(parts):
    parts = list(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0] if parts else ""


def _decisions(rows):
    """What the person can change: a range, whole or not, or a few options."""
    if not isinstance(rows, dict) or not 1 <= len(rows) <= 6:
        raise ValueError('decide gives each argument of the plan its range or its options, as {"loaves":{"low":0,"high":120,'
                         '"whole":true}} or {"stall":{"options":["market","street"]}}, 1 to 6 of them')
    found, combinations = {}, 1
    for name, row in rows.items():
        _name(name)
        if isinstance(row, dict) and "options" in row:
            _object(row, name, ("options",), ("unit",))
            options = row["options"]
            if (not isinstance(options, list) or not 2 <= len(options) <= 12 or len({str(option) for option in options}) < len(options)
                    or not all(type(option) in (int, float) and abs(option) < 1e15 or isinstance(option, str) and 0 < len(option) <= 40
                               for option in options)):
                raise ValueError(f"{name} options must list 2 to 12 different numbers or short names")
            found[name] = dict(options=options, unit=_unit(row.get("unit", ""), name))
            combinations *= len(options)
        else:
            _object(row, name, ("low", "high"), ("unit", "whole"))
            low, high, whole = _number(row["low"], f"{name} low"), _number(row["high"], f"{name} high"), row.get("whole", False)
            if type(whole) is not bool or not low < high:
                raise ValueError(f"{name} needs low below high, and whole true or false")
            if whole and (low != int(low) or high != int(high)):
                raise ValueError(f"{name} is whole, so give it a whole low and high")
            found[name] = dict(low=int(low) if whole else low, high=int(high) if whole else high, unit=_unit(row.get("unit", ""), name),
                               whole=whole)
    if combinations > 32:
        raise ValueError("The options give more than 32 plans to compare. Keep fewer options")
    return found


def _given(node, name, row):
    """What they would do anyway with one choice: a number or an option, written out."""
    try:
        value = ast.literal_eval(node)
    except ValueError:
        value = None
    if "options" in row:
        if value not in row["options"] or type(value) is bool:
            raise ValueError(f"Call the plan with {name} as one of its options: {', '.join(map(str, row['options']))}")
        return value
    if type(value) not in (int, float) or not row["low"] <= value <= row["high"] or row["whole"] and value != int(value):
        raise ValueError(f"Call the plan with {name} as a {'whole ' if row['whole'] else ''}number from {row['low']:,.12g} to {row['high']:,.12g}")
    return int(value) if row["whole"] else float(value)


def _need_words(node):
    """A need in words: its own name, or its comparison read out, or its line where that would run past 60 characters,
    as long as a name of its own may be."""
    if len(node.args) == 2:
        return node.args[1].value
    condition = node.args[0]
    if isinstance(condition, ast.Compare) and len(condition.ops) == 1 and type(condition.ops[0]).__name__ in _SAY:
        words = f"{label(ast.unparse(condition.left))} {_SAY[type(condition.ops[0]).__name__]} {label(ast.unparse(condition.comparators[0]))}"
    else:
        words = label(ast.unparse(condition))
    return words if len(words) <= 60 else f"the need on line {node.lineno}"


# What keeps a straight line straight: adding, subtracting, and multiplying or dividing by what no choice touches.
_SAME = {"float", "sum", "mean"}
# What gives a number, a truth or a text: nothing that holds a list, dict or set.
_ONE = {"abs", "all", "any", "bool", "ceil", "cos", "exp", "float", "floor", "int", "len", "log", "mean", "need", "range", "round", "sin", "sqrt"}
_READS = {"cdf", "count", "index", "pdf", "pmf", "ppf", "sf"}
_COPIES = {"dict", "enumerate", "list", "max", "min", "reversed", "set", "sorted", "sum", "tuple", "zip"}  # What they give holds what they are handed.
_VIEWS = {"copy", "get", "items", "keys", "pop", "values"}  # What these give holds the items of what they are called on.


def _parts(node):
    """The values an operation, and/or, if-else or tuple is made of."""
    return [node.left, node.right] if isinstance(node, ast.BinOp) else node.values if isinstance(node, ast.BoolOp) else (
        [node.body, node.orelse] if isinstance(node, ast.IfExp) else node.elts)


def _inside(node):
    """Every value one part of the code is made of, named arguments too."""
    return [part for part in ast.iter_child_nodes(node) if isinstance(part, ast.expr)] + [key.value for key in getattr(node, "keywords", [])]


def _givers(root):
    """Each name with every part of the code that gives it a value: an =, a loop, an argument or a def, anywhere."""
    found = {}
    for node in ast.walk(root):
        name = node.id if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) else node.arg if isinstance(node, ast.arg) else (
            node.name if isinstance(node, (ast.FunctionDef, ast.ExceptHandler)) else None)
        if name:
            found.setdefault(name, []).append(node)
    return found


def _top_givers(root):
    """Each name with every part of the top of the code that gives it a value, where the last line looks the plan up: an
    =, a loop or a def outside every function and comprehension. An argument, a function's own name and a comprehension's
    are their own, and leave the top's alone. The code takes no global, walrus, import, class, with or match, so nothing
    else at the top gives a name."""
    found, todo = {}, list(reversed(root.body))
    while todo:
        node = todo.pop()
        if isinstance(node, ast.FunctionDef):
            found.setdefault(node.name, []).append(node)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            found.setdefault(node.id, []).append(node)
        todo.extend(reversed(list(ast.iter_child_nodes(node))))
    return found


def _straight(root, function, decide):
    """Whether the plan's result and every need are straight lines in its numeric choices, read from the code alone. A
    branch, loop or comparison on a choice bends it, and so do min, max, abs, rounding, sorting, powers and every other
    function of one, and a product of two. Options are fixed for each combination, so they bend nothing.

    The reading never trusts the order of the lines: a name keeps the highest level any line gives it, and the code is read
    again until nothing changes. A list, dict or set changed in place changes for every name that may reach it: a second
    name, a loop over it, a list it went into, or a function of the code it was handed. Anything the reading cannot follow,
    such as a function written inside another, bends the plan, so that the search takes over."""
    # A function is read only where its own def, outside every other line, is the one thing that gives its name a value.
    givers = _givers(root)
    functions = {node.name: node for node in root.body if isinstance(node, ast.FunctionDef) and givers[node.name] == [node]}
    calls = {name: {node.func.id for node in ast.walk(each) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in functions} for name, each in functions.items()}
    # The functions that change a list, dict or set in place, themselves or through one they call.
    changing = {name for name, each in functions.items() if any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _CHANGES
        or isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load) or isinstance(node, ast.AugAssign) for node in ast.walk(each))}
    while more := {name for name in functions if name not in changing and calls[name] & changing}:
        changing |= more
    bent, memo = [], {}

    def read(each, given, kinds, together, depth, path):
        """The level of what one function returns, 0 untouched by a choice, 1 a straight line in the choices, 2 bent, and
        what it did to its arguments: the level of each once it is done, those whose items may now reach a list, dict or
        set, and those it may have put one into another. given holds the levels it is handed; kinds, for each argument,
        whether it may reach a list, dict or set, and whether its items may; together, those that may reach the same one."""
        levels, parent, returns, changed = dict(given), {}, [0], [0]
        holders = {name for name, (holds, _) in kinds.items() if holds}  # Names that may reach a list, dict or set.
        deep = {name for name, (_, inside) in kinds.items() if inside}  # Names whose items may.

        def find(name):
            while parent.get(name, name) != name:
                name = parent[name]
            return name

        def join(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[max(a, b)] = min(a, b)
                changed[0] += 1

        def lift(name, level, every=True):
            """Raise a name's level; with every, that of each name that may reach the same list, dict or set too."""
            root = find(name)
            for other in {name, *parent, *parent.values()} if every else {name}:
                if (other == name or find(other) == root) and levels.get(other, 0) < level:
                    levels[other] = level
                    changed[0] += 1

        def mark(name, where):
            if name not in where:
                where.add(name)
                changed[0] += 1

        def inert(node):
            """Whether a value reaches no list, dict or set: a number, a truth, a text, or a tuple of them."""
            if isinstance(node, (ast.Constant, ast.UnaryOp, ast.Compare)):
                return True
            if isinstance(node, ast.Name):
                return node.id not in holders
            if isinstance(node, (ast.BinOp, ast.BoolOp, ast.IfExp, ast.Tuple)):
                return all(map(inert, _parts(node)))
            if isinstance(node, ast.Subscript):
                return flat(node.value)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name, arguments = node.func.id, node.args
                if name in ("max", "min"):
                    return flat(arguments[0]) if len(arguments) == 1 else all(map(inert, arguments))
                return name in _ONE or name == "sum" and len(arguments) == 1 or name == "tuple" and all(map(flat, arguments))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                return node.func.attr in _READS or node.func.attr in ("get", "pop") and flat(node.func.value) and all(map(inert, node.args[1:]))
            return False

        def flat(node):
            """Whether a value's items reach no list, dict or set."""
            if isinstance(node, (ast.Constant, ast.UnaryOp, ast.Compare)):
                return True
            if isinstance(node, ast.Name):
                return node.id not in deep
            if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                return all(map(inert, node.values if isinstance(node, ast.Dict) else node.elts))
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                return inert(node.value if isinstance(node, ast.DictComp) else node.elt)
            if isinstance(node, (ast.Subscript, ast.BinOp, ast.BoolOp, ast.IfExp)):
                return all(map(flat, [node.value] if isinstance(node, ast.Subscript) else _parts(node)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                return node.func.id in _ONE or node.func.id in _COPIES and all(map(flat, [*node.args, *(key.value for key in node.keywords)]))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                return node.func.attr in _READS or node.func.attr in _VIEWS and flat(node.func.value) and all(map(flat, node.args[1:]))
            return False

        def reaches(node):
            """The names whose list, dict or set a value may be, or hold."""
            if isinstance(node, ast.Name):
                return {node.id} & holders
            if isinstance(node, (ast.Constant, ast.UnaryOp, ast.Compare)):
                return set()
            if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.BoolOp, ast.IfExp)):
                return set().union(*map(reaches, node.values if isinstance(node, (ast.Dict, ast.BoolOp)) else _parts(node) if isinstance(node, ast.IfExp) else node.elts))
            if isinstance(node, ast.BinOp):
                return items(node.left) | items(node.right)  # Lists or tuples joined or repeated hold the items of each.
            if isinstance(node, ast.Subscript):
                return items(node.value)
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                return reaches(node.value if isinstance(node, ast.DictComp) else node.elt)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ONE:
                return set()
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _COPIES:
                # max and min of several give back one of them; the rest, and max or min of one, hold the items of each.
                several = node.func.id in ("max", "min") and len(node.args) > 1
                return set().union(*map(reaches if several else items, [*node.args, *(key.value for key in node.keywords)]))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in _READS:
                    return set()
                return items(node.func.value) | set().union(*map(reaches, node.args[1:] if node.func.attr in _VIEWS else node.args))
            # Anything else, such as a function of the code, may give back whatever it is handed.
            return set().union(*map(reaches, _inside(node)))

        def items(node):
            """The names whose list, dict or set an item of a value may be, or hold."""
            return set() if flat(node) else reaches(node)

        def bind(target, level, value, apart):
            """A name given a value, or with apart, each item of it: it may now reach whatever the value reaches."""
            if isinstance(target, ast.Name):
                lift(target.id, level, every=False)
                if not (flat(value) if apart else inert(value)):
                    mark(target.id, holders)
                    for name in items(value) if apart else reaches(value):
                        join(target.id, name)
                if not flat(value):
                    mark(target.id, deep)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for part in target.elts:
                    bind(part, level, value, True)
            elif isinstance(target, ast.Subscript):
                changes(target, level, value, apart)
            else:
                bent.append(target)

        def changes(target, level, value, apart=False):
            """A list, dict or set changed in place, through a name or an item of one: every name that may reach it rises."""
            base, places = target, []
            while isinstance(base, ast.Subscript):
                places.append(base.slice)
                base = base.value
            if not isinstance(base, ast.Name) or any(level_of(place) for place in places):
                bent.append(target)  # Which one changes, or where in it, turns on something the reading cannot follow.
                return
            mark(base.id, holders)
            lift(base.id, level)
            if value is not None and not (flat(value) if apart else inert(value)):
                mark(base.id, deep)
                for name in items(value) if apart else reaches(value):
                    join(base.id, name)

        def method(node):
            arguments = [*node.args, *(key.value for key in node.keywords)]
            taken, whole = max((level_of(item) for item in arguments), default=0), level_of(node.func.value)
            attr = node.func.attr
            if attr not in _CHANGES:
                return 2 if taken or whole else 0
            if attr == "insert" and node.args and level_of(node.args[0]):
                bent.append(node)  # Where it goes turns on a choice.
                return 2
            # What stays, or its order, can turn on a value: pop, remove, sort, reverse and clear bend a list a choice touches.
            level = taken if attr in ("append", "extend", "insert") else 2 if taken or whole else 0
            value = node.args[-1] if attr in ("append", "extend", "insert") and node.args else None
            changes(node.func.value, level, value, attr == "extend")
            return max(whole, level) if attr == "pop" else 0

        def own(node):
            """A function of the code, read with what it is handed. What it changes in place changes for the caller."""
            callee = functions[node.func.id]
            spec = callee.args
            if depth >= 8 or callee.name in path:
                bent.append(node)
                return 2
            names = [argument.arg for argument in [*spec.posonlyargs, *spec.args]]
            handed = {}
            for name, value in zip(names, node.args):
                handed.setdefault(name, []).append(value)
            if len(node.args) > len(names):
                if not spec.vararg:
                    bent.append(node)
                    return 2
                handed.setdefault(spec.vararg.arg, []).extend(node.args[len(names):])
            for key in node.keywords:
                if key.arg in {*names, *(argument.arg for argument in spec.kwonlyargs)}:
                    handed.setdefault(key.arg, []).append(key.value)
                elif spec.kwarg:
                    handed.setdefault(spec.kwarg.arg, []).append(key.value)
                else:
                    bent.append(node)
                    return 2
            # The tuple of what is left over, or the dict of what is named past the arguments, holds each value as an item.
            packed = {spec.vararg.arg if spec.vararg else None, spec.kwarg.arg if spec.kwarg else None}
            levels_in = {name: max(map(level_of, values)) for name, values in handed.items()}
            kinds = {name: (spec.kwarg is not None and name == spec.kwarg.arg or not all(map(inert, values)),
                            not all(map(inert if name in packed else flat, values))) for name, values in handed.items()}
            reach = {name: set().union(*map(reaches, values)) for name, values in handed.items()}
            roots = {name: {find(other) for other in found} for name, found in reach.items()}
            holds = [name for name in sorted(handed) if reach[name]]
            together = frozenset(frozenset(other for other in holds if roots[name] & roots[other]) for name in holds)
            key = (callee.name, tuple(sorted(levels_in.items())), tuple(sorted(kinds.items())), together)
            if key not in memo:
                memo[key] = read(callee, levels_in, kinds, together, depth + 1, (*path, callee.name))
            level, after, inside, joined = memo[key]
            if callee.name in changing:
                # What it changed in place changes for the caller too: its level, what it now holds, and what went into what.
                for group in joined:
                    found = sorted(set().union(*(reach[name] for name in group)))
                    for other in found[1:]:
                        join(found[0], other)
                for name in holds:
                    for other in reach[name]:
                        lift(other, after.get(name, 0))
                        if name in inside:
                            mark(other, deep)
            return level

        def level_of(node):
            """The level of a value. Every part is read before the level is decided, so that what a part changes in place is
            never left unread."""
            if isinstance(node, ast.Constant):
                return 0
            if isinstance(node, ast.Name):
                return levels.get(node.id, 0)
            if isinstance(node, ast.BinOp):
                a, b = level_of(node.left), level_of(node.right)
                if isinstance(node.op, (ast.Add, ast.Sub)):
                    return max(a, b)
                if isinstance(node.op, ast.Mult):
                    return 2 if a and b else max(a, b)
                if isinstance(node.op, ast.Div):
                    return 2 if b else a
                return 2 if a or b else 0
            if isinstance(node, ast.UnaryOp):
                found = level_of(node.operand)
                return 2 if found and isinstance(node.op, ast.Not) else found
            if isinstance(node, ast.IfExp):
                test, body, orelse = level_of(node.test), level_of(node.body), level_of(node.orelse)
                return 2 if test else max(body, orelse)
            if isinstance(node, (ast.List, ast.Tuple)):
                return max([level_of(item) for item in node.elts], default=0)
            if isinstance(node, ast.Set):
                return 2 if any([level_of(item) for item in node.elts]) else 0  # Equal values become one.
            if isinstance(node, ast.Dict):
                keys, values = [level_of(key) for key in node.keys if key is not None], [level_of(item) for item in node.values]
                return 2 if any(keys) else max(values, default=0)
            if isinstance(node, ast.Subscript):
                where, whole = level_of(node.slice), level_of(node.value)
                return 2 if where else whole
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "need":
                    condition = node.args[0] if node.args else None
                    if isinstance(condition, ast.Compare) and all(type(op).__name__ in ("Lt", "LtE", "Gt", "GtE", "Eq") for op in condition.ops):
                        sides = [level_of(condition.left), *map(level_of, condition.comparators)]
                        if max(sides) > 1:
                            bent.append(node)
                        return 2 if max(sides) else 0
                    if condition is not None and level_of(condition):
                        bent.append(node)
                    return 0
                if isinstance(node.func, ast.Name) and node.func.id in functions:
                    return own(node)
                if isinstance(node.func, ast.Attribute):
                    return method(node)
                taken = max((level_of(item) for item in [*node.args, *(key.value for key in node.keywords)]), default=0)
                if isinstance(node.func, ast.Name) and node.func.id in _SAME:
                    return taken
                if isinstance(node.func, ast.Name) and node.func.id in _PYTHON | _MATHS:
                    return 2 if taken else 0
                bent.append(node)  # A function the reading cannot see into, such as one written inside another.
                return 2
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                # Which items there are, and how many, turn on a choice that touches what is looped over or a test. Each
                # name looped with is still given its items, and the element read, for what it changes in place.
                touched = 0
                for part in node.generators:
                    over = level_of(part.iter)
                    bind(part.target, over, part.iter, True)
                    touched = max(touched, over, *[level_of(test) for test in part.ifs])
                if isinstance(node, ast.DictComp):
                    key, found = level_of(node.key), level_of(node.value)
                    return 2 if touched or key else found
                found = level_of(node.elt)
                return 2 if touched or found and isinstance(node, ast.SetComp) else found
            # Comparisons, and/or and everything else: straight only where no choice touches them.
            return 2 if any([level_of(part) for part in ast.iter_child_nodes(node) if isinstance(part, ast.expr)]) else 0

        def steps(statements):
            for statement in statements:
                if isinstance(statement, ast.Assign):
                    found = level_of(statement.value)
                    for target in statement.targets:
                        bind(target, found, statement.value, False)
                elif isinstance(statement, ast.AugAssign):
                    target = statement.target
                    found = level_of(ast.BinOp(ast.Name(target.id, ast.Load()) if isinstance(target, ast.Name) else target, statement.op, statement.value))
                    if not isinstance(target, ast.Name):
                        changes(target, found, statement.value)
                    elif target.id in holders or not inert(statement.value):
                        # A list added to in place: every name that reaches it rises, and it holds what was added.
                        mark(target.id, holders)
                        lift(target.id, found)
                        if not flat(statement.value):
                            mark(target.id, deep)
                            for name in items(statement.value):
                                join(target.id, name)
                    else:
                        lift(target.id, found, every=False)
                elif isinstance(statement, ast.Return):
                    returns.append(level_of(statement.value) if statement.value else 0)
                elif isinstance(statement, ast.Expr):
                    value = statement.value
                    if level_of(value) > 1 and not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "need"):
                        bent.append(statement)  # Its result is dropped, but whatever it did may bend what follows.
                elif isinstance(statement, (ast.If, ast.While, ast.For)):
                    if level_of(statement.iter if isinstance(statement, ast.For) else statement.test):
                        bent.append(statement)
                    if isinstance(statement, ast.For):
                        bind(statement.target, 0, statement.iter, True)
                    steps(statement.body)
                    steps(statement.orelse)
                elif not isinstance(statement, (ast.Pass, ast.Break, ast.Continue)):
                    bent.append(statement)  # A function inside another, or anything else the reading cannot follow.

        for group in together:
            members = sorted(group)
            for name in members[1:]:
                join(members[0], name)
        while not bent:
            before = changed[0]
            steps(each.body)
            if changed[0] == before:
                break
        joined = {find(name) for name in given}
        return (max(returns), {name: levels.get(name, 0) for name in given}, frozenset(deep & set(given)),
                frozenset(frozenset(name for name in given if find(name) == root) for root in joined) - {frozenset()})

    numeric = {argument.arg: int("options" not in decide[argument.arg]) for argument in function.args.args}
    found, *_ = read(function, numeric, {}, frozenset(), 0, (function.name,))
    return not bent and found <= 1


def _prepare(spec, m, job, nodes, drawn):
    """Check the plan and write down what SciPy's process needs. Nothing runs yet."""
    from ._scipy_run import sites

    root, decide = nodes[0], _decisions(spec.get("decide"))
    last = root.body[-1]
    if not (isinstance(last, ast.Assign) and len(last.targets) == 1 and isinstance(last.targets[0], ast.Name)
            and last.targets[0].id == m.result and isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name)):
        raise ValueError(f"End the code with {m.result} = plan(...), calling the plan with what they would do anyway")
    call, functions = last.value, {node.name: node for node in root.body if isinstance(node, ast.FunctionDef)}
    if call.func.id not in functions:
        raise ValueError(f"{call.func.id} must be the plan, a function written in the code")
    function = functions[call.func.id]
    # The run calls what the plan's name holds at the top when the setup ends. The reading still counts every part that gives
    # a name anywhere, so a helper whose name the plan gives again is left to the search.
    if others := [node for node in _top_givers(root)[function.name] if node is not function]:
        raise ValueError(f"Line {others[0].lineno}: {function.name} is the plan, so nothing else may take its name. Give this another name")
    arguments = function.args
    if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.posonlyargs or arguments.defaults:
        raise ValueError("Give the plan one plain argument for each thing the person can change")
    params = [argument.arg for argument in arguments.args]
    if set(params) != set(decide) or len(params) != len(decide):
        raise ValueError(f"decide must give exactly the plan's arguments: {', '.join(params)}")
    given = dict(zip(params, call.args)) | {key.arg: key.value for key in call.keywords}
    if len(call.args) > len(params) or set(given) != set(params) or any(key.arg is None for key in call.keywords):
        raise ValueError(f"Call the plan on the last line with every argument: {', '.join(params)}")
    decide = {name: decide[name] for name in params}
    anyway = {name: _given(given[name], name, decide[name]) for name in params}
    for name in params:
        row = m.quantities.get(name)
        if row and row["low"] < row["high"]:
            raise ValueError(f"{name} is unknown in the model, so it is not the person's to choose. Mark it choice in the model, "
                             "or leave it out of decide")
        if row and anyway[name] != row["low"]:
            raise ValueError(f"{name} is {row['low']:,.12g} in the model, as what they lean to. Call the plan with {name}={row['low']:,.12g}")
    inside = {id(node) for function in ast.walk(root) if isinstance(function, ast.FunctionDef) for node in ast.walk(function)}
    if len(sites(root)) > NEEDS:
        raise ValueError(f"The code has {len(sites(root))} needs. Keep the {NEEDS} that bind the plan most")
    for node in sites(root):
        if id(node) not in inside:
            raise ValueError(f"Line {node.lineno}: call need inside the plan, where the choices are")
        if node.keywords or not 1 <= len(node.args) <= 2 or len(node.args) == 2 and not (
                isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            raise ValueError(f'Line {node.lineno}: write need(condition) or need(condition, "what it is")')
    # A method kept as a value, or list, dict or set kept as one, would reach what the code made before the plan past its
    # freeze: each is used only by calling it where it is named.
    called = {id(node.func) for node in ast.walk(root) if isinstance(node, ast.Call)}
    for node in ast.walk(root):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError(f"Line {node.lineno}: the plan may not change anything outside itself")
        if isinstance(node, ast.Attribute) and id(node) not in called:
            raise ValueError(f"Line {node.lineno}: call {ast.unparse(node)}(...) where you name it. Kept as a value, it could change "
                             "what the code made before the plan")
        if isinstance(node, ast.Name) and node.id in ("dict", "list", "set") and id(node) not in called:
            raise ValueError(f"Line {node.lineno}: call {node.id}(...) where you name it. Kept as a value, its methods could change "
                             "what the code made before the plan")
    for each in (node for node in ast.walk(root) if isinstance(node, ast.FunctionDef)):
        own = {argument.arg for argument in each.args.args} | {
            node.id for node in ast.walk(each) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        for node in ast.walk(each):
            target = (node.func.value if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _CHANGES
                      else node.value if isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load) else None)
            if isinstance(target, ast.Name) and target.id not in own:
                raise ValueError(f"Line {node.lineno}: {each.name} changes {target.id}, which lies outside it. Make a copy inside")
    narrowed = m.narrowed()
    unknown = {name: narrowed.quantities.get(name, row) for name, row in drawn.items() if name not in decide}
    # Where the unknowns are read only inside functions, a new value needs no new run of the whole code.
    fast = not any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in unknown
                   for statement in root.body[:-1]
                   for part in ([*statement.args.defaults, *filter(None, statement.args.kw_defaults)] if isinstance(statement, ast.FunctionDef) else [statement])
                   for node in ast.walk(part))
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)  # The small model's own draws, for the common check.
    draws = {name: (np.asarray(m.draws[name])[chosen] if name in m.free else rng.uniform(row["low"], row["high"], RUNS)).tolist()
             for name, row in unknown.items()}
    # The small model's own worst case, which every search of the unknowns tries too: what it gives under the code is never
    # better than a search of the code finds.
    worst = _overall(narrowed, import_module("scipy.optimize").differential_evolution)["worst"]["at"] if narrowed.free else {}
    job = job | dict(decide=decide, plan=function.name, anyway=anyway, needs=[_need_words(node) for node in sites(root)], fast=fast,
                     unknown={name: [row["low"], row["high"], row["best"]] for name, row in unknown.items()},
                     units={name: row["unit"] for name, row in unknown.items()}, claim=[m.op, m.limit], scale=m.scale, draws=draws,
                     linear=_straight(root, function, decide), small_worst={name: worst[name] for name in unknown if name in worst})
    if (size := _bound(m, job)[0]) > PAGE:
        raise ValueError(f"The page for this plan could take {size / 1024:,.0f} KB, more than the {PAGE >> 10} KB it may. Give it fewer "
                         "needs, unknowns or options, or shorter names and units")
    return job


def _work(job):
    from ._scipy_run import work

    return work(job)


def _setting_said(job, name, value, extra=0):
    """The setting of one choice as the words write it, with extra digits more than its range is shown at, or every digit
    where extra is None."""
    from ._scipy_run import written

    row = job["decide"][name]
    if "options" in row:
        return str(value)
    if row.get("whole"):
        return f"{int(round(value)):,}"
    return f"{value if extra is None else written(row, value, extra):,.12g}"


def _choice(job, name, value, extra=0):
    """One choice of a plan in words."""
    return f"{label(name)} {_setting_said(job, name, value, extra)}{_after(job['decide'][name]['unit'])}"


def _unknown(job, name, value):
    low, high, _ = job["unknown"][name]
    return f"{label(name)} {snap(value, high - low):,.12g}{_after(job['units'][name])}"


def _plan_said(job, values, extra=0):
    return _and(_choice(job, name, value, extra) for name, value in zip(job["decide"], values))


def _settled(m, job, got):
    """What the code's process found, with every result within a millionth of a millionth of the scale of the results at
    0, every setting likewise against its range, and every number kept to 12 digits: no last bit that another computer
    may round apart reaches the words or the page."""
    width = {name: high - low for name, (low, high, _) in job["unknown"].items()} | {
        name: row["high"] - row["low"] for name, row in job["decide"].items() if "options" not in row}
    results = [got["value"][0], got["anyway"][0], *(row[0] for ends in (got["worst"], got["best"]) for row in ends.values()),
               *(cell[k] for rows in (got["reach"], got["anyway_reach"]) for row in rows.values() for cell in row for k in (1, 2))]
    size = max([abs(job["scale"]), abs(m.limit), *(abs(value) for value in results if isinstance(value, float))])

    def result(value):
        return _zero(value, size) if isinstance(value, float) else value

    def setting(name, value):
        return _zero(value, width[name]) if isinstance(value, float) and name in width else value

    def cells(rows):
        return {name: [[setting(name, cell[0]), result(cell[1]), result(cell[2]), cell[3], cell[4]] for cell in row] for name, row in rows.items()}

    out = dict(got, value=[result(got["value"][0]), got["value"][1]], anyway=[result(got["anyway"][0]), got["anyway"][1]],
               plan=[setting(name, value) for name, value in zip(job["decide"], got["plan"])], reach=cells(got["reach"]),
               anyway_reach=cells(got["anyway_reach"]),
               holds={name: [[setting(name, end) for end in pair] if isinstance(pair, list) else pair for pair in pairs]
                      for name, pairs in got["holds"].items()})
    for key in ("worst", "best"):
        out[key] = {whose: [result(row[0]), row[1], {name: setting(name, value) for name, value in row[2].items()}]
                    for whose, row in got[key].items()}
    return _digits(out)


def _apart(m, one, other):
    """Two results in words, each with enough digits to tell it from the limit, and from the other where the two differ
    by more than a last bit. Returns both, and the digits they take where the limit alone would not need so many."""
    a, b = m.reading(one), m.reading(other)
    if a != b or abs(one - other) <= 1e-9 * (1 + abs(one)):
        return a, b, None
    for n in range(5, 13):
        if show(one, n) != show(other, n) and all(m.holds(float(f"{value:.{n}g}")) == m.holds(value) for value in (one, other)):
            return show(one, n) + m.suffix, show(other, n) + m.suffix, n
    return a, b, None


def _written_digits(m, got, key, said, apart_from=None, job=None, misses=None):
    """The fewest extra digits at which a plan, as the words write it, gives all that is said of it: the needs it breaks,
    its result as expected in words, and at the worst point found for it. None, every digit, where no fewer do. With
    apart_from, the words must also tell it from that plan's; with misses, how far it misses each need it breaks, in words."""
    (value, broken), worst = got["value" if key == "plan" else "anyway"], got["worst"][key]

    def alike(a, b, words):
        return (a is None) == (b is None) and (a is None or words(a) == words(b))

    def missing(written):
        return misses is None or all(alike(written[i], misses[i], lambda miss: show(miss, 3)) for i in broken)

    for extra, expected, there in got["written"][key]:
        if expected is not None and not (expected[1] == list(broken) and there[1] == list(worst[1]) and alike(expected[0], value, said)
                                         and alike(there[0], worst[0], m.reading) and missing(expected[2])):
            continue
        if apart_from is not None and _plan_said(job, got["plan"], extra) == apart_from:
            continue
        return extra
    return None


def _shows(m, job, got, value, mine):
    """What the page draws, already worked out. A setting the page's six digits would move comes as text, as each end of
    a stretch always does: the words read every one of them whole."""
    order, best, anyway = list(job["decide"]), got["plan"], [job["anyway"][name] for name in job["decide"]]
    numeric = {name: (row["low"], row["high"]) for name, row in job["decide"].items() if "options" not in row} | {
        name: (low, high) for name, (low, high, _) in job["unknown"].items()}
    cut = {name: _cut(*ends) for name, ends in numeric.items()}

    def kept(name, value):
        return _text(value) if cut.get(name) and isinstance(value, float) else value

    def cells(rows):
        return {name: [[kept(name, cell[0]), _sided(m, cell[1]), _sided(m, cell[2]), *cell[3:]] for cell in row] for name, row in rows.items()}

    def ends(name, row):
        return {} if "options" in row else dict(low=kept(name, row["low"]), high=kept(name, row["high"]))

    return dict(
        result=dict(name=m.result, unit=m.unit, claim=[m.op, _text(m.limit)]),
        decide={name: dict(row, best=kept(name, best[i]), anyway=kept(name, anyway[i]), **ends(name, row))
                for i, (name, row) in enumerate(job["decide"].items())},
        quantities={name: dict(low=kept(name, low), high=kept(name, high), best=kept(name, guess), unit=job["units"][name])
                    for name, (low, high, guess) in job["unknown"].items()},
        plan=dict(value=_sided(m, value), mine=_sided(m, mine), how=got["how"], broken=got["value"][1], digits=got.get("digits", {}), said=got.get("said", {})),
        reach=cells(got["reach"]), anyway_reach=cells(got["anyway_reach"]), anyway_meets=got["anyway_meets"],
        holds={name: pairs for name, pairs in got["holds"].items() if name not in numeric},
        holds_at={name: [[_text(end) for end in pair] for pair in pairs] for name, pairs in got["holds"].items() if name in numeric},
        needs=[dict(text=text) for text in job["needs"]],
        worst=got["worst"], best=got["best"], meets=got["meets_rows"], token=got["token"] if "token" in got else m.reading(value) if value is not None else None,
        order=[*order, *(name for name in job["unknown"] if name in got["reach"])], rough=got["rough"])


def _bound(m, job):
    """The most the page's data can take for this plan, worked out before anything runs: every number at its longest once
    tidied to six digits, or as text, every list at its cap, every need broken everywhere and the longest names shown."""
    from ..solver_minimums import _tidied
    from ._scipy_run import LISTED, REACH, SHOWN, STRETCHES

    # A result may be anything: six digits near 1e15 are written out in full, 19 characters, the longest a tidied number
    # takes. A setting stays inside its range, and below 1e9 no tidied number takes more than 13, as -1.23457e-100 does;
    # below 1e10 one can take 14, as -9999995000 is written -10000000000.0. The needs named last have the longest numbers.
    number, needs = -1234570000000000.0, list(range(len(job["needs"])))
    # A result that six digits would carry across the limit lies within six digits of it, so it comes as text the size of
    # the limit: with 12 digits it is no longer than such a number unless the limit is from 1e100 or below 1e-9.
    sided = number
    if m.limit:
        near = [abs(m.limit) * (1 - 1e-5), abs(m.limit) * (1 + 1e-5)]
        sided = max([number, *(_short(-float(f"1.23456789012e{power}")) for power in range(*(math.floor(math.log10(end)) + k for end, k in zip(near, (0, 1)))))],
                    key=lambda value: len(json.dumps(value)))
    shown = [*job["decide"], *sorted(job["unknown"], key=lambda name: (-len(json.dumps(name)), name))[:SHOWN]]

    def longest(name):
        """The longest setting the page could write for one choice or unknown."""
        row = job["decide"].get(name)
        if row is None or not row.get("whole") and "options" not in row:
            low, high = (row["low"], row["high"]) if row else job["unknown"][name][:2]
            return -1.23456789012e-100 if max(abs(low), abs(high)) < 1e9 else number  # 1e9 leaves room for a search's last bit.
        values = row["options"] if "options" in row else [row["low"], row["high"]]
        return max(values, key=lambda value: len(json.dumps(_tidied([value]))))  # As the page will write it.

    def bars(name):
        row = job["decide"].get(name, {})
        return len(row["options"]) if "options" in row else REACH

    def end(name):
        """The longest end of a stretch the page could write, as text, for one choice or unknown: a whole number whole."""
        row = job["decide"].get(name, {})
        if not row.get("whole"):
            return longest(name)
        return max((kind(value) for value in (row["low"], row["high"]) for kind in (float, lambda value: int(round(value)))),
                   key=lambda value: len(_text(value)))

    def written(name):
        """The longest setting the words could write for one choice, with every digit."""
        row = job["decide"][name]
        values = row["options"] if "options" in row else [row["low"], row["high"]] if row.get("whole") else [-1.23456789012e-100]
        return max((_setting_said(job, name, value, None) for value in values), key=lambda text: len(json.dumps(text)))

    def cells(names):
        return {name: [[longest(name), sided, sided, needs[-LISTED:], len(needs)]] * bars(name) for name in names}

    unknown = [name for name in shown if name not in job["decide"]]
    ends = [number, needs, {name: longest(name) for name in job["unknown"]}]
    got = dict(
        plan=[longest(name) for name in job["decide"]], value=[number, needs], how="branches", digits=dict(plan=None, anyway=None),
        said={key: {name: written(name) for name in job["decide"]} for key in ("plan", "anyway")},
        reach=cells(shown), anyway_reach=cells(unknown), anyway_meets={name: [False] * bars(name) for name in unknown},
        meets_rows={name: [False] * bars(name) for name in shown}, rough=shown,
        holds={name: list(row["options"]) if "options" in row else [[end(name)] * 2] * STRETCHES
               for name, row in ((name, job["decide"].get(name, {})) for name in shown)},
        worst=dict(plan=ends, anyway=ends), best=dict(plan=ends, anyway=ends), token="-1.23456789012e-100" + m.suffix)
    job = dict(job, anyway={name: longest(name) for name in job["decide"]})
    return len(json.dumps(_tidied(_digits(_shows(m, job, got, sided, sided))))), got


def _read(model, m, job, got):
    """What the search of the plan found, in words, with the shared model as the common check."""
    from ..fuller_model import _allowed, _chance

    got = _settled(m, job, got)
    order, needs = list(job["decide"]), job["needs"]
    best, anyway = got["plan"], [job["anyway"][name] for name in order]
    (value, broken), (mine, mine_broken) = got["value"], got["anyway"]
    claim, subject = f"{_WORDS[m.op]} {m.limit:,.12g}{m.suffix}", label(m.result)
    searched = "" if got["how"] in ("every", "proved") else " a search found"  # Only trying every plan, or milp's proof, makes it the best.
    named = f"the best plan{searched}"
    if value is None:
        raise ValueError(f"The plan gives no number for {m.result} anywhere in the ranges of its choices")
    same = list(best) == list(anyway)
    ours, theirs, digits = _apart(m, value, mine) if mine is not None else (m.reading(value), "no number", None)

    def said(result):
        return show(result, digits) + m.suffix if digits else m.reading(result)

    # Each plan named as the words write it: with as many digits as it needs to give all that is said of it. Where no plan
    # keeps every need, that is how far the closest misses each it breaks.
    misses = [need.get("miss") for need in got["needs"]] if broken else None
    extra = dict(anyway=_written_digits(m, got, "anyway", m.reading, misses=misses if same else None))
    extra["plan"] = extra["anyway"] if same else _written_digits(m, got, "plan", said, _plan_said(job, anyway, extra["anyway"]), job, misses)
    got["digits"] = extra
    # The page writes each plan as the words do: a number tidied for the page could round to a setting that breaks a need.
    got["said"] = {key: {name: _setting_said(job, name, setting, extra[key]) for name, setting in zip(order, values)}
                   for key, values in (("plan", best), ("anyway", anyway))}
    says = []
    if broken:
        # The needs no plan keeps together, not just those one plan breaks: another may keep each of them alone.
        scope, together = " in your ranges" if got["how"] == "every" else " a search found", got.get("together") or list(broken)
        says.append(f"No plan{scope} keeps {_and(needs[i] for i in together)}{' together' if len(together) > 1 else ''}, "
                    "even if things go as you expect.")
        misses = [f"misses {needs[i]} by {show(got['needs'][i]['miss'], 3)}" if got["needs"][i].get("miss") is not None else f"breaks {needs[i]}"
                  for i in broken]
        closest = f"what you would do anyway, {_plan_said(job, anyway, extra['anyway'])}" if same else _plan_said(job, best, extra["plan"])
        says.append(f"The closest{scope} is {closest}, which {_and(misses)}.")
    elif same:
        says.append(f"If things go as you expect, what you would do anyway, {_plan_said(job, anyway, extra['anyway'])}, is already {named}, "
                    f"for {subject} {m.reading(value)}.")
    else:
        says.append(f"If things go as you expect, {named} is {_plan_said(job, best, extra['plan'])}, for {subject} {ours}, "
                    f"against {theirs} for what you would do anyway, {_plan_said(job, anyway, extra['anyway'])}"
                    f"{', which breaks ' + _and(needs[i] for i in mine_broken) if mine_broken else ''}.")
        if mine is not None and not mine_broken and abs(value - mine) <= 1e-9 * (1 + abs(value)):
            low, high = got["worst"]["plan"][0], got["worst"]["anyway"][0]
            # Better the way the claim wants the result to go: more for at least or above, less for at most or below.
            if low is not None and high is not None and _worst_sign(m) * (high - low) > 1e-9 * (1 + abs(value)):
                says.append(f"The two tie if things go as you expect; {named} does better at the worst a search found, "
                            f"{m.reading(low)} against {m.reading(high)}.")
    if job["unknown"] and not broken:
        # What "as you expect" takes for granted: the best guesses, which the person may never have said.
        says.append(f"As you expect means {_and(_unknown(job, name, guess) for name, (_, _, guess) in job['unknown'].items())}.")
    if not broken and not got["meets"]["expected"]:
        says.append(f"No plan{'' if got['how'] in ('every', 'proved') else ' a search found'} reaches {claim}, even then.")
    elif not broken and (forgiven := _forgiven(job, got, best, claim, named)):
        says.append(forgiven)
    if job["unknown"] and not broken:
        says.append(_worst_said(m, job, got, same, claim, named))
        if held := _held_said(job, got, best, claim, named, subject):
            says.append(held)
            kept = [name for i, (name, row) in enumerate(job["decide"].items()) if "options" not in row and got["holds"].get(name)]
            if short := [name for name in kept if name in got["rough"]]:
                says.append(f"SciPy ran out of its {got['checks']} searches between the settings, so some points between the settings of "
                            f"{_and(label(name) for name in short)} went unsearched.")
    turns = sorted(((abs(turn["at"] - job["unknown"][name][2]) / (job["unknown"][name][1] - job["unknown"][name][0]), name, turn)
                    for name, flip in got["flips"].items() for turn in flip["turns"]), key=lambda item: item[:2])
    if turns and not broken:
        _, name, turn = turns[0]
        changed = [i for i, key in enumerate(order) if "options" in job["decide"][key] and turn["before"][i] != turn["after"][i]]
        side = "above" if job["unknown"][name][2] < turn["at"] else "below"
        if changed:
            says.append(f"With {label(name)} {side} about {_unknown(job, name, turn['at']).split(' ', len(label(name).split()))[-1]}, "
                        f"{label(order[changed[0]])} {turn['after'][changed[0]] if side == 'above' else turn['before'][changed[0]]} becomes the best choice.")
        else:
            fails = turn["meets"][0] == (side == "above")
            says.append(f"With {label(name)} {side} about {_unknown(job, name, turn['at']).split(' ', len(label(name).split()))[-1]}, "
                        f"{'even ' + named + ' ' + _FAILS[m.op] if fails else named + ' is ' + _WORDS[m.op]} {m.limit:,.12g}{m.suffix}.")
    elif job["unknown"] and not broken:
        # The unknowns checked, those that move the result most first, while SciPy had best plans left to work out: at the
        # settings it tried, which is all it rests on.
        checked, every = list(got["flips"]), len(job["unknown"])
        says.append(f"At every setting SciPy tried across the range of every unknown, {named} stays the same." if len(checked) == every else
                    f"At every setting SciPy tried across the range of {_listed(checked)}, {named} stays the same; SciPy checked "
                    f"{len(checked)} of the {every} unknowns, those that move the result most." if checked else
                    f"SciPy had no searches left to find where {named} flips.")
    costs = sorted(((need["cost"], need["text"]) for need in got["needs"] if need["cost"] and need["cost"] > 1e-9 * (1 + abs(value))), reverse=True)
    if costs and not broken:
        says.append(f"Keeping {costs[0][1]} costs {show(costs[0][0], 3)}{m.suffix} of {subject}.")
    for name in got["edges"][:1]:
        says.append(f"Nothing in the code holds {label(name)} back but the end of its range, {_choice(job, name, best[order.index(name)], None)}: "
                    "find out what really limits it.")
    status = "counterexample" if mine_broken or not got["meets"]["anyway"] else "supported"
    results = np.array([math.nan if result is None else result for result in got["results"]], float)
    results, compared = results[np.isfinite(results)], None
    if results.size:
        compared, _ = _allowed(m, results, _chance(m, results))
        low, high = compared["allowed"]
        alone = f"{between(low, high, 'to')}{m.suffix} in 95 of 100 draws" if low < high else f"{show(low)}{m.suffix}"
        typical = f"{show(compared['typical'], 3)}{m.suffix}"
        if compared["outside"]:
            says.append(f"For what you would do anyway, the formula alone gives {alone}, but the code's typical result is {typical}. "
                        "The two disagree, so this counts as undecided: find out whether the formula or the code is wrong.")
            status = "inconclusive"
        else:
            says.append(f"For what you would do anyway, the formula alone gives {alone}, and the code's typical result, {typical}, lies inside it.")
    shows = _digits(_shows(m, job, got, value, mine))
    leans = dict(expected={name: guess for name, (_, _, guess) in job["unknown"].items()}, worst=got["worst"]["plan"][2])
    details = dict(best=dict(zip(order, best)), anyway=dict(zip(order, anyway)), value=_sided(m, value), mine=_sided(m, mine), leans=leans,
                   worst=_sided(m, got["worst"]["anyway"][0]), shows=shows) | ({"compared": compared} if compared else {})
    return status, " ".join(says), details, None, False


def _named_stretch(job, name, low, high):
    """A stretch of one choice in words, each end rounded inwards as far as words can show it: from, at most, at least, or
    the one setting. Narrower than words can show, the settings themselves, which were tried."""
    row = job["decide"][name]
    up, down = _ends(row, low, high)
    shown = [f"{end:,.12g}{_after(row['unit'])}" for end in (up, down)]
    return shown, shown[0] == shown[1] or up >= down


def _forgiven(job, got, best, claim, named):
    """How forgiving the least forgiving choice is, with the others at the best plan."""
    narrow = []
    for i, (name, row) in enumerate(job["decide"].items()):
        stretches = got["forgiving"][name]
        if "options" in row:
            others = [option for option in stretches if option != best[i]]
            if len(stretches) < len(row["options"]):
                narrow.append((len(stretches) / len(row["options"]), f"{_and(f'{label(name)} {option}' for option in others)} would also give {claim}"
                               if others else f"only {label(name)} {best[i]} gives {claim}"))
            continue
        held = False
        for low, high in stretches:
            tol = 1e-9 * (1 + abs(row["high"] - row["low"]))
            if low - tol <= best[i] <= high + tol:
                held = True
            if low - tol <= best[i] <= high + tol and high - low < row["high"] - row["low"]:
                shown, one = _named_stretch(job, name, low, high)
                reasons = [f"{'below' if outside < end else 'above'} {'it' if one else shown[0] if outside < end else shown[1]} it breaks "
                           f"{_and(job['needs'][k] for k in broken)}" for end, broken, outside in got["why"].get(name, [])
                           if broken and end in (low, high)]
                reasons = [reason.replace(" it it breaks", " it breaks") for reason in reasons]
                # What it rests on: the settings SciPy tried, the middles between them, and the edges it halved to.
                said = (f"of all SciPy tried, only {label(name)} {shown[0]} gives {claim}" if one and shown[0] == shown[1] else
                        f"of all SciPy tried, only {label(name)} from {shown[0]} to {shown[1]} gives {claim}" if one else
                        f"every setting of {label(name)} SciPy tried from {shown[0]} to {shown[1]} gives {claim}")
                said += ": " + ", and ".join(reasons) if reasons else ""
                if name in got["short"]:
                    said += ", though SciPy ran out of runs before it had tried every point it would between the settings"
                narrow.append(((high - low) / (row["high"] - row["low"]), said))
        if not held:
            narrow.append((math.inf, ""))
    if narrow and all(not said for _, said in narrow):
        return ""
    narrow = [item for item in narrow if item[1]]
    if not narrow:
        # Every choice holds across its range, with the rest as in the best plan: at the plans SciPy tried, which is what it
        # rests on, the settings and the middles between them.
        (name, row), more = next(iter(job["decide"].items())), len(job["decide"]) > 1
        said = (f"Every plan SciPy tried, one choice at a time across its range with the rest as in {named}, gives {claim} "
                "if things go as you expect" if more else f"Every option for {label(name)} gives {claim} if things go as you expect"
                if "options" in row else f"Every setting of {label(name)} SciPy tried across its range gives {claim} if things go as you expect")
        return said + (", though SciPy ran out of runs before it had tried every point it would between the settings." if got["short"] else ".")
    return f"If things go as you expect{' and the rest stays as in ' + named if len(job['decide']) > 1 else ''}, {min(narrow)[1]}."


def _held_scope(job, name, low, high, again=False):
    """One choice's stretch where even the worst found will do, as the words say it, each end rounded inwards so that they
    never reach a setting the search did not find holds: from … to, up to, from … on, or the one setting SciPy tried there.
    With again, for a second stretch of the same choice, as the form names one, only where."""
    row = job["decide"][name]
    shown, one = _named_stretch(job, name, low, high)
    if shown[0] == shown[1]:
        return f"at {label(name)} {shown[0]}, the only {label(name)} SciPy tried there that holds"
    tol = 1e-9 * (1 + abs(row["high"] - row["low"]))
    where = (f"from {shown[0]} to {shown[1]}" if one else f"up to {shown[1]}" if low <= row["low"] + tol
             else f"from {shown[0]} on" if high >= row["high"] - tol else f"from {shown[0]} to {shown[1]}")
    return where if again else f"at every {label(name)} SciPy tried {where}"


def _held_said(job, got, best, claim, named, subject):
    """Where even the best plan misses the claim at the worst found: how far one choice must go, the rest as in the best
    plan, for even the worst a search found to meet it. The settings it rests on come first."""
    if got["meets"]["plan"]:
        return ""
    found = []
    for i, (name, row) in enumerate(job["decide"].items()):
        stretches = [] if "options" in row else got["holds"].get(name) or []
        if not stretches:
            continue
        low, high = min(stretches, key=lambda s: 0 if s[0] <= best[i] <= s[1] else min(abs(s[0] - best[i]), abs(s[1] - best[i])))
        found.append(_held_scope(job, name, low, high))
    if not found:
        return ""
    rest = f", with the rest as in {named}" if len(job["decide"]) > 1 else ""
    return f"A{', or '.join(found)[1:]}{rest}, even the worst {subject} it found was {claim}."  # Every scope starts with at.


def _worst_said(m, job, got, same, claim, named):
    """The worst a search of the unknowns found, for the best plan and for what they would do anyway."""
    def one(key, whose, first):
        value, breaks, at = got["worst"][key]
        top = got["best"][key][0]
        where = _and(_unknown(job, name, number) for name, number in at.items())
        held = f", so even then it is {claim}" if got["meets"][key] else ""
        if value is not None and top is not None and abs(top - value) <= 1e-9 * (1 + abs(value)) and not breaks:
            return (f"A search of your ranges found nothing that moves {whose}{m.reading(value)}{held}." if first else
                    f"Nothing it found moves {whose}{m.reading(value)}{held}.")
        said = m.reading(value) if value is not None else "no number"
        lead = (f"For {whose.rstrip(', ')}, the worst a search of your ranges found is {said}" if first and whose else
                f"The worst a search of your ranges found is {said}" if first else f"For {whose.rstrip(', ')}, the worst it found is {said}")
        return (f"{lead}{', with ' + where if where else ''}{', where it breaks ' + _and(job['needs'][i] for i in breaks) if breaks else ''}"
                f"{held}.")
    if same:
        return one("plan", "", True)
    return f"{one('plan', named + ', ', True)} {one('anyway', 'what you would do anyway, ', False)}"


CARD = Card(
    name="scipy", kind="simulation", order=3, library="SciPy", asks="What is the best plan or choice?",
    always="Always brings back the best choice next to what you would do anyway, how forgiving it is and where it flips.",
    cannot="Can't say what you should want, only what each wish costs, and can't prove that nothing worse exists.",
    model=scipy, run=_binding,
    guide='Find out first what the person can really change, what binds them and what they want. Mark what they can change as '
          'a choice with the room they really have, and give each unknown the range they can defend: SciPy holds each quantity at '
          '15 settings and searches the rest for the best and the worst, so invented ranges give invented corners. Go as deep as '
          'the best choice staying best when the shakiest unknown goes to either end of its range, or the point where it flips. '
          'Bring back the best choice next to what they would do anyway, how forgiving it is and where it flips. Calling the '
          'corners of invented ranges best and worst is going through the motions. Where PyMC reads the same model, SciPy '
          'answers the decision: where the choice flips and the worst plausible case, never the posterior again. It cannot '
          'say what to want, only what each wish costs.',
    code=Code(
        format=FORMAT, also="Can also search a plan written out as code: what you can change, what binds you and what you want.",
        guide='Write code beside the model when the person has several things to decide, limits that bind them or options to pick '
              'between: the choices as the arguments of a plan, each limit as a need, what they want as the number it returns, and '
              'what they would do anyway on the last line. Send it in the same claim as "fuller":{"scipy":{"code":"...","decide":{...}}}.',
        words=frozenset(_PYTHON | _MATHS | {"binom", "need", "norm", "poisson"}),
        parts=frozenset(_LISTS | {"cdf", "pdf", "pmf", "ppf", "sf"}),
        keys=frozenset({"loc", "mu", "n", "p", "reverse", "scale"}),
        prepare=_prepare, work=_work, read=_read, fields=("quantities", "decide"),
        limits=("The worst is the worst a search found. It cannot prove that nothing worse lies inside the ranges.",
                "The plan follows the code. It cannot show that the code matches real life.")),
    packages=("scipy",))
