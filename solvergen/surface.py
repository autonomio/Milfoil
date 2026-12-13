"""Streaming summaries of one hypothesis on a declared experiment design."""

from copy import deepcopy
from fractions import Fraction
from itertools import combinations, islice
from math import inf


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
        sensitivity, interactions = self._effects()
        n = len(self._axes)
        return deepcopy(dict(
            count=self._count, hits=self._hits if self._bounds else None, ranges=self._ranges,
            scan_basis="declared_order_within_row" if self._axis is not None else None,
            scan_axis=self._axis, boundary_count=self._boundary_count if self._axis is not None else None,
            boundaries=self._boundaries, region_count=self._region_count if self._axis is not None else None,
            regions=self._regions, minimum_region_size=self._minimum_run(),
            effect_basis="first_to_last_at_first_point" if self._axes else None,
            reference=self._reference, sensitivity=sensitivity, interactions=interactions,
            omitted_pairs=n * (n - 1) // 2 - len(interactions) if self._regular else None,
        ))
