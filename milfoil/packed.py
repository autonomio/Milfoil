"""Plan validated regular sweeps over one input of a scalar probability model."""

from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isfinite, lcm, ulp

from formalgen import kernels, numerics, phenomena


# The one output of each model that the kernels compute.
OUTPUTS = dict(renewal="event", extremes="exceedance", percolation="connected")


@dataclass
class _Constant:
    """Expose one invariant prediction at every position without copying it."""
    value: float
    count: int

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not -self.count <= i < self.count:
            raise IndexError(i)
        return self.value


@dataclass
class Packed:
    control: str
    name: str
    count: int
    start: int
    step: int
    den: int
    spans: list
    certain: int | None
    direct: bool
    simple: bool

    @property
    def constant(self):
        begin, end, kernel, axis, _ = self.spans[0]
        return begin == 0 and end == self.count and axis == kernel.arity

    def profile(self):
        points = 1 if self.constant else sum(b - a for a, b, *_ in self.spans)
        return dict(batches=len(self.spans), batch_points=points)

    def _column(self):
        constant = self.constant
        values = array("d", [0.0]) * (1 if constant else self.count)
        for begin, end, kernel, axis, args in self.spans:
            numerics.series.fill(values, begin, 1 if constant else end - begin, kernel, axis, args,
                                 self.start + begin * self.step, self.step, self.den)
        if constant:
            if not isfinite(values[0]):
                raise ValueError("Non-finite model prediction at point 0")
            return _Constant(values[0], self.count), 1
        if self.certain is not None:
            values[self.certain] = 1
        return values, numerics.series.ordered_levels(values)

    def execute(self, grid, surface, display, retain, crossing):
        values, levels = self._column()

        def at(i):
            numerator = self.start + i * self.step
            return numerator // self.den if numerator % self.den == 0 else numerator / self.den

        def controls(i):
            return {self.control: at(i)} if self.simple else grid.controls_at(self.control, i)

        def prediction(i):
            return 1 if i == self.certain else values[i]

        if levels:
            interval = surface.ordered(display, values, levels, controls, prediction)
            if crossing:
                crossing.observe_ordered(values, *interval)
        else:
            # Even a theoretically monotone model may reverse under floating-point rounding.
            for i, value in enumerate(values):
                if not isfinite(value):
                    raise ValueError(f"Non-finite model prediction at point {i}")
                surface.add(i, controls(i), {display: prediction(i)}, 1)
                if crossing:
                    crossing.observe(value)
        rows = []
        for i in range(min(retain, self.count)):
            point = controls(i)
            ticks = {key: i if key == self.control else 0 for key in point}
            x = point[self.name] if self.direct else at(i)
            rows.append(dict(index=i, controls=point, ticks=ticks, inputs={self.name: x},
                             multiplicity=1, predictions={"baseline": {display: prediction(i)}}))
        return rows


def compile_series(m, model, grid):
    if (numerics.series is None or m.steps or m.hypotheses or m.cutoffs or m.patterns or m.design
            or m.sweep.mode != "exact" or m.displays != [OUTPUTS.get(model)]):
        return None
    linear = grid.linear_input()
    if not linear:
        return None
    control, name, first, spacing, count = linear
    # The kernels leave out inputs a model gained later, so each of those must keep its neutral value.
    later = phenomena.neutral(model)
    if name in later or any(m.fixed.get(key, value) != value for key, value in later.items()):
        return None
    # Keep the single temporary column bounded to 8 MiB.
    if not 16 <= count <= 2**20 or spacing <= 0:
        return None
    den = lcm(first.denominator, spacing.denominator)
    start, step = int(first * den), int(spacing * den)
    last = start + (count - 1) * step
    if start < 0 or max(den, last) > 2**53 or step / den <= ulp(last / den):
        return None
    if name in {"draws", "length", "paths"} and den != 1:
        return None
    # With one varying coordinate the domain restrictions of all three models
    # hold across the interval if they hold at both endpoints. Let the usual
    # point evaluator locate errors for invalid grids.
    module = phenomena.model(model)
    try:
        if any(not isfinite(x) or (type(x) is int and abs(x) > 2**53) for x in m.fixed.values()):
            return None
        for x in (start / den, last / den):
            module.validate(**m.fixed, **{name: x})
    except (ValueError, OverflowError):
        return None
    spans = []
    certain = None

    def span(kernel, fields, begin=0, end=count):
        if begin < end:
            axis = fields.index(name) if name in fields else len(fields)
            args = tuple(m.fixed.get(key, 0) for key in fields)
            spans.append((begin, end, kernel, axis, args))

    if model == "renewal":
        fields = ("age", "horizon", "scale", "shape")
        # Split once at the stable-formula switch, preserving the inclusive side.
        def at(i):
            return (start + step * i) / den

        if m.fixed.get("shape") == 1:
            span(kernels.memoryless, ("horizon", "scale"))
        elif name == "age":
            split = bisect_right(range(count), m.fixed["horizon"], key=at)
            span(kernels.wide_window, fields, 0, split)
            span(kernels.short_window, fields, split)
        elif name == "horizon":
            split = bisect_left(range(count), m.fixed["age"], key=at)
            span(kernels.short_window, fields, 0, split)
            span(kernels.wide_window, fields, split)
        else:
            kernel = kernels.wide_window if m.fixed["horizon"] >= m.fixed["age"] else kernels.short_window
            if name == "shape" and start <= den <= last and (den - start) % step == 0:
                i = (den - start) // step
                span(kernel, fields, 0, i)
                span(kernels.memoryless, ("horizon", "scale"), i, i + 1)
                span(kernel, fields, i + 1)
            else:
                span(kernel, fields)
    else:
        probability = "tail" if model == "extremes" else "p"
        if m.fixed.get(probability) == 1:
            return None
        if name == probability and last == den:
            certain = count - 1  # Avoid log1p(-1), and preserve integer 1 in receipts.
        if model == "extremes":
            span(kernels.any_success, ("tail", "draws"), end=certain or count)
        else:
            span(kernels.connected, ("p", "length", "paths"), end=certain or count)
    direct = name not in m.projections
    simple = direct and len(m.controls) == 1 and not isinstance(m.controls[control], list)
    return Packed(control, name, count, start, step, den, spans, certain, direct, simple)
