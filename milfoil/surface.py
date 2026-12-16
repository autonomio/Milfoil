"""Streaming summaries of one hypothesis on a declared experiment design."""

from bisect import bisect_left, bisect_right
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, islice
from math import inf, ulp
from operator import neg


# Bound pair storage even if the caller declares many controls.
_MAX_PAIRS = 64


def _delta(*terms):
    """Avoid intermediate overflow and use JSON null for an unrepresentable result."""
    if all(type(term) is int for term in terms):
        return sum(terms)
    value = sum(map(Fraction, terms))
    try:
        return float(value)
    except OverflowError:
        return None


def meets_targets(predictions, targets):
    """Apply the same inclusive limits to every case, including zero-prior cases."""
    return all((bound.min is None or value[key] >= bound.min)
               and (bound.max is None or value[key] <= bound.max)
               for key, bound in targets.items() for value in predictions.values())


class Comparison:
    """Compare hypotheses across the full evaluated grid, including unretained rows."""

    def __init__(self, cases, displays, targets):
        self.groups = {display: [list(cases)] for display in displays}
        self.targets = targets
        self.hits = 0 if targets else None
        self.example = None

    def add(self, index, controls, predictions, weight):
        if self.targets and meets_targets(predictions, self.targets):
            self.hits += weight
            if self.example is None:
                self.example = dict(index=index, controls=controls.copy())
        # Refine equivalence classes instead of scoring every pair or assuming a prior.
        for display, groups in self.groups.items():
            if not groups:
                continue
            remaining = []
            for group in groups:
                by_value = {}
                for name in group:
                    by_value.setdefault(predictions[name][display], []).append(name)
                remaining.extend(names for names in by_value.values() if len(names) > 1)
            self.groups[display] = remaining

    def report(self):
        return dict(scope="Numerical predictions on evaluated settings only",
                    common_hits=self.hits, common_example=self.example,
                    identical_by_display=self.groups)


class Surface:
    """Consume validated points in grid order, with the last axis varying fastest.

    Only extrema, bounded examples, and selected factorial corners survive.
    Regions are runs in declared order within a row, with no interpolation.
    """

    def __init__(self, displays, targets, cardinalities, *, regular, retain):
        self._displays = tuple(displays)
        self._bounds = {key: (target.get("min", -inf), target.get("max", inf))
                        for key, target in targets.items()}
        self._retain = retain
        self._count = self._hits = 0
        self._ranges = {}
        self._boundaries = []
        self._regions = []
        self._boundary_count = self._region_count = 0
        self._previous = None
        self._run = 0
        self._shortest = None

        # A main effect changes one coordinate of point zero to its last level.
        # Offsets add for two-factor corners. Never enumerate intermediate levels.
        self._regular = regular
        self._offsets = {}
        stride = 1
        if regular:
            for axis, size in reversed(cardinalities.items()):
                if size > 1:
                    self._offsets[axis] = (size - 1) * stride
                    stride *= size
        self._axis = None
        if regular and targets and cardinalities:
            self._axis = next(iter(self._offsets), next(reversed(cardinalities)))
        self._width = cardinalities[self._axis] if self._axis is not None else None
        self._axes = tuple(reversed(self._offsets))
        self._row_width = cardinalities[self._axes[-1]] if self._axes else 0
        self._last = {}
        self._changes = {k: dict(rises=0, falls=0, ties=0, reversals=0) for k in displays}
        self._near = {}
        self._ordered_levels = None
        self._levels = {key: Counter() for key in self._displays}
        self._pairs = tuple(islice(combinations(self._axes, 2), _MAX_PAIRS))
        self._watch = {index: axis for axis, index in self._offsets.items()}
        for a, b in self._pairs:
            self._watch[self._offsets[a] + self._offsets[b]] = None
        if self._axes:
            self._watch[0] = None
        self._corners = {}
        self._reference = None
        self._endpoints = {}

    def add(self, index, controls, outputs, multiplicity):
        """Add one evaluation, counting all settings it represents."""
        point = dict(index=index, controls=controls.copy())
        self._count += multiplicity
        for key in self._displays:
            value = outputs[key]
            levels = self._levels[key]
            if levels is not None:
                levels[value] += multiplicity
                # Bound memory on large, nearly continuous sweeps. Explicit
                # cutoff grids run independently of this exploratory summary.
                if len(levels) > 100_000:
                    self._levels[key] = None
            # Count directional changes in declared order only. Never connect
            # separate rows, compressed representatives or sampled points.
            if self._row_width:
                direction = 0
                if index % self._row_width:
                    previous, prior = self._last[key]
                    direction = (value > previous) - (value < previous)
                    changes = self._changes[key]
                    changes["rises" if direction > 0 else "falls" if direction < 0 else "ties"] += 1
                    if direction * prior < 0:
                        changes["reversals"] += 1
                    direction = direction or prior
                self._last[key] = value, direction
            # Preserve strict comparisons. Expose a near miss instead of silently
            # moving a target or claiming that floating-point equality is exact.
            if key in self._bounds and key not in self._near and isinstance(value, float):
                for bound in self._bounds[key]:
                    if bound not in (inf, -inf) and 0 < abs(value - bound) <= 4 * ulp(value):
                        self._near[key] = dict(value=value, bound=bound, **point)
                        break
            if key not in self._ranges:
                witness = dict(value=value, **point)
                self._ranges[key] = {"min": witness, "max": witness}
            else:
                bounds = self._ranges[key]
                if value < bounds["min"]["value"]:
                    bounds["min"] = dict(value=value, **point)
                if value > bounds["max"]["value"]:
                    bounds["max"] = dict(value=value, **point)

        if index in self._watch:
            self._corners[index] = {key: outputs[key] for key in self._displays}
            axis = self._watch[index]
            if index == 0:
                self._reference = point
            elif axis is not None:
                self._endpoints[axis] = controls[axis]

        if self._bounds:
            hit = all(lo <= outputs[key] <= hi for key, (lo, hi) in self._bounds.items())
            if hit:
                self._hits += multiplicity
            if self._axis is not None:
                self._scan(point, hit)

    def ordered(self, display, values, count, controls_at, value_at):
        """Find only the retained witnesses in a verified monotone column."""
        n = len(values)
        self._count = n
        ascending = values[0] <= values[-1]
        key = None if ascending else neg
        sign = 1 if ascending else -1

        def first_at(i):
            if i and values[i - 1] == values[i]:
                return bisect_left(values, sign * values[i], hi=i, key=key)
            return i

        def after(i):
            if i + 1 < n and values[i + 1] == values[i]:
                return bisect_right(values, sign * values[i], lo=i + 1, key=key)
            return i + 1

        end = first_at(n - 1)
        first, last = (0, end) if ascending else (end, 0)

        def point(i):
            return dict(index=i, controls=controls_at(i))

        self._ranges[display] = dict(min=dict(value=value_at(first), **point(first)),
                                     max=dict(value=value_at(last), **point(last)))
        self._reference = point(0)
        axis, = self._axes
        self._endpoints[axis] = controls_at(n - 1)[axis]
        self._corners = {i: {display: value_at(i)} for i in (0, n - 1)}
        changes = self._changes[display]
        changes["rises" if ascending else "falls"] = count - 1
        changes["ties"] = n - count
        # Descending levels need only the retained prefix, even at zero retention.
        self._levels[display] = None
        if count <= 100_000:
            levels = []
            i = n if ascending else 0
            for _ in range(min(self._retain, count)):
                if ascending:
                    i = first_at(i - 1)
                    levels.append(dict(threshold=value_at(i), hits=n - i))
                else:
                    threshold = value_at(i)
                    i = after(i)
                    levels.append(dict(threshold=threshold, hits=i))
            self._ordered_levels = dict(count=count, levels=levels, omitted=count - len(levels))

        if display not in self._bounds:
            return None
        lo, hi = self._bounds[display]
        left, right = (lo, hi) if ascending else (-hi, -lo)
        start = bisect_left(values, left, key=key)
        stop = bisect_right(values, right, key=key)
        self._hits = stop - start
        if self._hits:
            self._region_count = 1
            self._shortest = self._hits
            if self._retain:
                self._regions.append(dict(start=point(start), end=point(stop - 1), size=self._hits))
            for i, entering in ((start, True), (stop, False)):
                if 0 < i < n:
                    self._boundary_count += 1
                    if self._boundary_count <= self._retain:
                        self._boundaries.append({"from": point(i - 1), "to": point(i), "entering": entering})

        for bound in (lo, hi):
            if bound in (-inf, inf) or bound < -1 or bound > 2:
                continue  # These columns are probabilities.
            # Across a power of two, spacing may double. Check the original four-ULP rule.
            radius = 8 * ulp(bound)
            i = bisect_left(values, sign * bound - radius, key=key)
            while i < n and sign * values[i] <= sign * bound + radius:
                v = value_at(i)
                if (isinstance(v, float) and 0 < abs(v - bound) <= 4 * ulp(v)
                        and (display not in self._near or i < self._near[display]["index"])):
                    self._near[display] = dict(value=v, bound=bound, **point(i))
                i = after(i)
        return start, stop

    def _thresholds(self, levels):
        if self._ordered_levels is not None:
            return self._ordered_levels
        """Sweep every distinct predicted value as an inclusive lower bound."""
        if levels is None:
            return dict(reason="More than 100000 distinct outputs. Specify a cutoff grid.")
        hits = 0
        rows = []
        for threshold in sorted(levels, reverse=True):
            hits += levels[threshold]
            if len(rows) < self._retain:
                rows.append(dict(threshold=threshold, hits=hits))
        return dict(count=len(levels), levels=rows, omitted=len(levels) - len(rows))

    def _minimum_run(self):
        if self._run:
            return min(self._shortest or self._run, self._run)
        return self._shortest

    def _scan(self, point, hit):
        index = point["index"]
        adjacent = (index % self._width != 0 and self._previous is not None
                    and self._previous["index"] + 1 == index)
        if adjacent and bool(self._run) != hit:
            self._boundary_count += 1
            if self._boundary_count <= self._retain:
                self._boundaries.append({"from": self._previous, "to": point, "entering": hit})
        if not adjacent or not hit:
            self._shortest = self._minimum_run()
            self._run = 0
        if hit:
            if not self._run:
                self._region_count += 1
                if self._region_count <= self._retain:
                    self._regions.append(dict(start=point))
            self._run += 1
            if self._region_count <= self._retain:
                self._regions[-1].update(end=point, size=self._run)
        self._previous = point

    def _effects(self):
        sensitivity, interactions = {}, []
        if self._reference is not None:
            base = self._corners[0]
            for axis in self._axes:
                if axis in self._endpoints:
                    high = self._corners[self._offsets[axis]]
                    sensitivity[axis] = {
                        "from": self._reference["controls"][axis], "to": self._endpoints[axis],
                        "delta": {k: _delta(high[k], -base[k]) for k in self._displays},
                    }
            for a, b in self._pairs:
                i, j = self._offsets[a], self._offsets[b]
                if a in sensitivity and b in sensitivity and i + j in self._corners:
                    both, left, right = self._corners[i + j], self._corners[i], self._corners[j]
                    delta = {k: _delta(both[k], -left[k], -right[k], base[k]) for k in self._displays}
                    interactions.append(dict(axes=[a, b], delta=delta))
        return sensitivity, interactions

    def report(self):
        """Return an independent JSON snapshot. Null counts indicate no applicable scan."""
        return deepcopy(self.summary())

    def summary(self):
        """Borrow the final data for immediate receipt serialization."""
        sensitivity, interactions = self._effects()
        n = len(self._axes)
        return dict(
            count=self._count, hits=self._hits if self._bounds else None, ranges=self._ranges,
            scan_basis="declared_order_within_row" if self._axis is not None else None,
            scan_axis=self._axis, boundary_count=self._boundary_count if self._axis is not None else None,
            boundaries=self._boundaries, region_count=self._region_count if self._axis is not None else None,
            regions=self._regions, minimum_region_size=self._minimum_run(),
            observed_cutoffs={k: self._thresholds(v) for k, v in self._levels.items()},
            near_target=self._near, trend_axis=self._axes[-1] if self._axes else None,
            trends=self._changes if self._row_width else {},
            effect_basis="first_to_last_at_first_point" if self._axes else None,
            reference=self._reference, sensitivity=sensitivity, interactions=interactions,
            omitted_pairs=n * (n - 1) // 2 - len(interactions) if self._regular else None,
        )
