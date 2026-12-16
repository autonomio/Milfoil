"""Lazy exact rational grids with explicit affine input bindings."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from math import comb, copysign, gcd, inf, isfinite, lcm, prod, ulp
from random import Random


def _names(mapping, label):
    if not isinstance(mapping, dict) or any(
        not isinstance(key, str) or not key or key != key.strip() for key in mapping
    ):
        raise ValueError(f"{label} must be a mapping with nonblank names")
    return tuple(sorted(mapping))


def _fraction(value):
    if type(value) in (str, int, float):
        try:
            # Fraction accepts compact strings like 1e1000000000. Bound both
            # literal size and exponent before constructing powers of ten.
            text = str(value).strip().lower()
            if len(text) <= 4096 and ("e" not in text or abs(int(text.split("e", 1)[1])) <= 4096):
                return Fraction(text)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    raise ValueError("expected a finite integer, decimal or rational")


def _number(value):
    """Preserve integers, and round rationals only at the numeric interface."""
    try:
        result = value.numerator if value.denominator == 1 else float(value)
        if isfinite(result) and (result or not value):
            return result
    except OverflowError:
        pass
    raise ValueError("value outside finite numeric range")


@dataclass(frozen=True)
class _Axis:
    count: int
    start: Fraction
    step: Fraction | None
    values: tuple[Fraction, ...] = ()
    numbers: tuple[int | float, ...] = ()
    indices: dict | None = None

    def at(self, tick):
        return self.values[tick] if self.values else self.start + tick * self.step

    def tick(self, value):
        if type(value) is int or (type(value) is float and isfinite(value)):
            if self.indices is not None:
                if value in self.indices:
                    return self.indices[value]
            else:
                index = round((Fraction(value) - self.start) / self.step)
                if 0 <= index < self.count and _number(self.at(index)) == value:
                    return index
        raise ValueError("control value is outside the grid")


def _axis(spec):
    if isinstance(spec, list) and spec:
        values = tuple(map(_fraction, spec))
        # Direct model inputs retain JSON numeric types, including 1.0 and -0.0.
        # Affine expressions operate on the exact rational values above.
        numbers = tuple(v if type(v) is float else _number(q) for v, q in zip(spec, values))
        indices = {v: i for i, v in enumerate(numbers)}
        if len(indices) != len(values) or len(set(values)) != len(values):
            raise ValueError("control values must be distinct at numeric precision")
        count, start = len(values), values[0]
        step = values[1] - start if count > 1 else Fraction(1)
        if any(value != start + i * step for i, value in enumerate(values)):
            step = None
        return _Axis(count, start, step, values, numbers, indices)
    if not isinstance(spec, dict) or spec.keys() != {"start", "step", "count"}:
        raise ValueError("control requires a nonempty list or start, step, count")
    count = spec["count"]
    start, step = _fraction(spec["start"]), _fraction(spec["step"])
    if type(count) is not int or count < 1 or not step:
        raise ValueError("expected positive integer count and nonzero step")

    end = start + (count - 1) * step
    spacing = max(ulp(_number(start)), ulp(_number(end)))
    if count > 1 and (start.denominator != 1 or step.denominator != 1):
        if abs(step) < spacing or (abs(step) == spacing and (start / step).denominator == 2):
            raise ValueError("control step is finer than numeric precision")
    return _Axis(count, start, step)


def _bindings(axes, projections):
    remaining = set(axes)
    bindings = {}
    for name in _names(projections, "projections"):
        spec = projections[name]
        if not isinstance(spec, dict) or spec.keys() - {"offset", "terms"} or "terms" not in spec:
            raise ValueError("projection requires terms and an optional offset")
        terms = spec["terms"]
        names = _names(terms, "projection terms")
        if not axes.keys() >= terms.keys():
            raise ValueError(f"unknown control in projection {name}")
        remaining.difference_update(names)
        bindings[name] = (_fraction(spec.get("offset", 0)), {k: _fraction(terms[k]) for k in names})
    if remaining.intersection(bindings):
        raise ValueError("projection collides with an unconsumed control")
    for name in sorted(remaining):
        bindings[name] = (Fraction(0), {name: Fraction(1)})
    return bindings


@dataclass(frozen=True)
class _Group:
    count: int
    decode: Callable[[int], tuple[dict[str, int], int]]


def _single(name, count, constant=False):
    return _Group(1 if constant else count, lambda i: ({name: i}, count if constant else 1))


def _pair(a, b, m, n, ratio):
    """For coprime p,q, classes of p*i + q*j run along (+q,-p)."""
    p, q = abs(ratio.numerator), ratio.denominator
    # A class starts where a backward step would leave the rectangle.
    # Enumerate just those two nonoverlapping strips, without scanning m*n.
    first = min(m, q) * n
    width = min(n, p)

    def decode(index):
        if index < first:
            i, j = divmod(index, n)
        else:
            row, col = divmod(index - first, width)
            i, j = q + row, n - width + col
        weight = 1 + min((m - i - 1) // q, j // p)
        return {a: i, b: j if ratio > 0 else n - 1 - j}, weight

    return _Group(first + max(m - q, 0) * width, decode)


# Cap each inclusion-exclusion calculation at 2**8 terms. Larger families
# split into independent exact components, each with its own multiplicity.
_MAX_SUM_AXES = 8


def _equal_sum(axes, members):
    """Count bounded compositions by the coefficients of ∏((1-z^n)/(1-z))."""
    sign = members[0][1] > 0
    limits = [(k, axes[k].count - 1, (step > 0) != sign) for k, step in members]
    last = sum(limit for _, limit, _ in limits)
    degree = len(members) - 1
    numerator = Counter({0: 1})
    for _, limit, _ in limits:
        numerator.subtract({s + limit + 1: v for s, v in numerator.items()})

    def decode(index):
        # Reflect the upper half, since all the factors are symmetric.
        pos = min(index, last - index)
        weight = sum(v * comb(pos - s + degree, degree)
                     for s, v in numerator.items() if s <= pos)
        ticks = {}
        for k, limit, flip in reversed(limits):
            used = min(index, limit)
            ticks[k] = limit - used if flip else used
            index -= used
        return ticks, weight

    return _Group(last + 1, decode)


def _groups(axes, bindings):
    # Compare complete columns. A second input can distinguish controls
    # whose contribution to the first input is identical.
    columns = {k: [] for k in axes}
    for target, (_, terms) in bindings.items():
        for name, coeff in terms.items():
            if coeff:
                columns[name].append((target, coeff))

    groups, directions = {}, {}
    for name, axis in axes.items():
        column = columns[name]
        groups[name] = _single(name, axis.count, not column)
        if not column or axis.step is None or axis.count == 1:
            continue
        pivot = column[0][1]
        direction = tuple((target, v / pivot) for target, v in column)
        scale = pivot * axis.step
        family = directions.setdefault(direction, {})
        family.setdefault(abs(scale), []).append((name, scale))

    def combine(members):
        (a, x), (b, y) = members[:2]
        if len(members) == 2:
            group = _pair(a, b, axes[a].count, axes[b].count, x / y)
            if group.count == axes[a].count * axes[b].count:
                return
        else:
            group = _equal_sum(axes, members)
        groups[a] = group
        for other, _ in members[1:]:
            del groups[other]

    for family in directions.values():
        singles = []
        for members in family.values():
            for i in range(0, len(members), _MAX_SUM_AXES):
                chunk = members[i:i + _MAX_SUM_AXES]
                if len(chunk) == 1:
                    singles.extend(chunk)
                else:
                    combine(chunk)
        for i in range(0, len(singles) - 1, 2):
            combine(singles[i:i + 2])
    return tuple(groups.values())


def _gap(axes, offset, terms):
    """Lower bound on distinct projected spacings. Integers never round."""
    numerator, denominator = 0, 1
    for name, coeff in terms.items():
        axis = axes[name]
        offset += coeff * axis.start
        if not coeff or axis.count == 1:
            continue
        deltas = (axis.step,) if axis.step else (v - axis.start for v in axis.values)
        for delta in deltas:
            step = coeff * delta
            numerator = gcd(numerator, step.numerator)
            denominator = lcm(denominator, step.denominator)
            if denominator.bit_length() > 1074:
                return 0
    if not numerator or denominator == offset.denominator == 1:
        return inf
    return min(numerator, denominator) / denominator


def _sample(count, budget, seed):
    """Sparse Fisher-Yates shuffle, even when len(range(count)) overflows."""
    rng, swaps = Random(seed), {}
    for last in range(count - 1, count - budget - 1, -1):
        chosen = rng.randrange(last + 1)
        yield swaps.get(chosen, chosen)
        swaps[chosen] = swaps.pop(last, last)


class Sweep:
    """Plan a Cartesian sweep. A profile is available even above the exact budget.

    Equal projected inputs may share an evaluation with integer multiplicity.
    If sampling is needed, draw logical points uniformly without replacement.
    """

    def __init__(self, controls: dict, projections: dict, *, budget: int,
                 mode: str = "exact", seed: int = 0):
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        if mode not in ("exact", "sample") or type(seed) is not int or seed < 0:
            raise ValueError("expected mode 'exact' or 'sample' and a nonnegative integer seed")
        self.control_names = _names(controls, "controls")
        self._axes = {k: _axis(controls[k]) for k in self.control_names}
        self._bindings = _bindings(self._axes, projections)
        self.input_names = tuple(self._bindings)
        self._direct = self._bindings.keys() - projections.keys()
        self._groups = _groups(self._axes, self._bindings)
        self._logical = prod(axis.count for axis in self._axes.values())
        self._exact = prod(group.count for group in self._groups)
        self._sampled = mode == "sample" and self._exact > budget
        self._budget, self._mode, self._seed = budget, mode, seed

    def profile(self) -> dict:
        return {
            "cardinalities": {k: axis.count for k, axis in self._axes.items()},
            "logical_points": self._logical,
            "exact_evaluations": self._exact,
            "evaluations": self._budget if self._sampled else self._exact,
            "covered_points": self._budget if self._sampled else self._logical,
            "coverage": "sampled" if self._sampled else "exact",
            "budget": self._budget, "mode": self._mode, "seed": self._seed,
        }

    def linear_input(self):
        """One varying control bound to one input, with all offsets still rational."""
        varying = [key for key, axis in self._axes.items() if axis.count > 1]
        if len(varying) != 1 or len(self._bindings) != 1 or self._exact != self._logical:
            return None
        control, = varying
        axis = self._axes[control]
        name, = self._bindings
        offset, terms = self._bindings[name]
        if (axis.step is None or not terms.get(control)
                or any(x == 0 and copysign(1, x) < 0 for x in axis.numbers)):
            return None
        first = offset + sum(self._axes[k].start * v for k, v in terms.items())
        step = terms[control] * axis.step
        return control, name, first, step, axis.count

    def controls_at(self, control, index):
        """Recover a witness on a linear sweep without advancing a Python iterator."""
        def value(axis, i):
            return axis.numbers[i] if axis.numbers else _number(axis.at(i))
        return {key: value(axis, index if key == control else 0) for key, axis in self._axes.items()}

    def lattice(self, name):
        """Return the exact origin, optional spacing and count of a declared axis."""
        axis = self._axes[name]
        return axis.start, axis.step, axis.count

    def witness(self, controls: dict) -> dict[str, int]:
        """Recover zero-based ticks from a representative, including after JSON round-trip."""
        if _names(controls, "controls") != self.control_names:
            raise ValueError("expected a value for every control")
        return {k: axis.tick(controls[k]) for k, axis in self._axes.items()}

    def points(self) -> Iterator[tuple[dict, dict, int]]:
        if self._sampled:
            groups = tuple(_single(k, a.count) for k, a in self._axes.items())
            return self._points(groups, _sample(self._logical, self._budget, self._seed))
        if self._exact > self._budget:
            raise ValueError(f"{self._exact} exact evaluations exceed budget {self._budget}")
        return self._points(self._groups, range(self._exact))

    def _points(self, groups, ranks):
        # Distinct exact values on a rational lattice stay distinct when
        # its minimum spacing exceeds the local ULP. Check only risky values.
        gaps = {k: _gap(self._axes, *binding) for k, binding in self._bindings.items()}
        seen = {k: {} for k in self.input_names}
        for rank in ranks:
            ticks, weight = {}, 1
            for group in reversed(groups):
                rank, digit = divmod(rank, group.count)
                part, size = group.decode(digit)
                ticks.update(part)
                weight *= size
            values = {k: axis.at(ticks[k]) for k, axis in self._axes.items()}
            controls = {k: axis.numbers[ticks[k]] if axis.numbers else _number(values[k])
                        for k, axis in self._axes.items()}
            inputs = {}
            for name, (offset, terms) in self._bindings.items():
                if name in self._direct:
                    inputs[name] = controls[name]
                    continue
                exact = sum((v * values[k] for k, v in terms.items()), offset)
                number = _number(exact)
                if ulp(number) >= gaps[name] and seen[name].setdefault(number, exact) != exact:
                    raise ValueError(f"projection {name} loses values at numeric precision")
                inputs[name] = number
            yield controls, inputs, weight


_MAX_BREAKS = 100_000


class Thresholds:
    """Stream weighted values against an ascending grid of inclusive cutoffs."""

    def __init__(self, grid: dict, *, retain: int):
        if type(retain) is not int or retain < 0:
            raise ValueError("retain must be a nonnegative integer")
        if not isinstance(grid, dict) or (axis := _axis(grid)).step <= 0:
            raise ValueError("thresholds require an ascending grid")
        self._axis, self._retain = axis, retain
        self._drops = Counter()
        self._near = {}
        self._more_near = False
        self._covered = self._initial = self._pairs = 0

    def add(self, value: int | float, multiplicity: int):
        if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
            raise ValueError("threshold value must be finite")
        if type(multiplicity) is not int or multiplicity < 1:
            raise ValueError("multiplicity must be a positive integer")

        # Hits form a prefix. A rational tick like 1/3 may round onto
        # the observed float. Only the boundary tick can change sides.
        axis = self._axis
        stop = min(axis.count, max(0, (Fraction(value) - axis.start) // axis.step + 1))
        if stop < axis.count and _number(axis.at(stop)) <= value:
            stop += 1
        elif stop and _number(axis.at(stop - 1)) > value:
            stop -= 1
        if 0 < stop < axis.count:
            if len(self._drops) >= _MAX_BREAKS and stop not in self._drops:
                raise ValueError(f"threshold grid exceeds {_MAX_BREAKS} distinct breaks")
            self._drops[stop] += multiplicity
        # Inspect only the two adjacent ticks, even on billion-point grids.
        # Preserve numeric membership. Bound the number of distinct witnesses.
        if not self._more_near and isinstance(value, float):
            for index in (stop, stop - 1):
                if 0 <= index < axis.count and index not in self._near:
                    bound = _number(axis.at(index))
                    if 0 < abs(value - bound) <= 4 * ulp(value):
                        if len(self._near) == 64:
                            self._more_near = True
                            break
                        self._near[index] = dict(index=index, bound=bound, value=value)
        self._covered += multiplicity
        self._pairs += stop * multiplicity
        if stop:
            self._initial += multiplicity

    def report(self) -> dict:
        count, total = self._axis.count, len(self._drops) + 1
        ranges, first, hits = [], 0, self._initial
        for stop in sorted(self._drops) + [count]:
            if len(ranges) >= self._retain:
                break
            ranges.append({"first": first, "last": stop - 1, "hits": hits})
            first = stop
            hits -= self._drops[stop]
        return {
            "thresholds": count, "covered_points": self._covered, "hit_pairs": self._pairs,
            "range_count": total, "ranges": ranges, "omitted_ranges": total - len(ranges),
            **({"near_cutoffs": [row.copy() for row in self._near.values()],
                "more_near_cutoffs": self._more_near} if self._near else {}),
        }
