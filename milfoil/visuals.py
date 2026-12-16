"""Portable, inert figure descriptions shared by the canvas and research agents."""

from bisect import bisect_left
from decimal import Decimal
from math import isfinite
import re
from typing import Literal

from formalgen.phenomena.catalog import FAMILIES

from .manifest import Record

# These are the domains of the built-in equations. The agent chooses initial
# conditions, never executable expressions or markup. Rates and durations are
# per the model's time unit, which the answer names in labels.
TIME = ". labels: [time unit] such as min, h or day, or [] for seconds"
LAB = {
    "balance": ("Net flow over time, volume floored at zero" + TIME, True, [
        ("Initial volume", 0, 100, .1, 12), ("Inflow per time unit", 0, 20, .05, 4),
        ("Outflow per time unit", 0, 20, .05, 2), ("Duration · time units", 0, 60, .1, 4)]),
    "queue": ("M/M/1 mean delay, unstable when arrivals reach service" + TIME, False, [
        ("Arrivals per time unit", 0, 2000, 1, 950), ("Service per time unit", .01, 2000, .01, 1000)]),
    "oscillator": ("Damped cosine over a few cycles" + TIME, True, [
        ("Amplitude", 0, 100, .1, 1), ("Cycles per time unit", .1, 5, .01, 1.5),
        ("Decay rate per time unit", 0, 3, .01, .4)]),
    "cooling": ("Newton cooling toward ambient" + TIME, True, [
        ("Initial temperature", -100, 300, .5, 90), ("Ambient temperature", -100, 300, .5, 20),
        ("Cooling rate per time unit", 0, 1, .01, .25)]),
    "sampling": ("One time unit of a sampled sinusoid and its alias" + TIME, True, [
        ("Signal cycles per time unit", 0, 30, .1, 7), ("Samples per time unit", 1, 60, 1, 10)]),
    "growth": ("Logistic population toward capacity" + TIME, True, [
        ("Initial population", 0, 1000, 1, 5), ("Growth rate per time unit", 0, 2, .01, .8),
        ("Capacity", 1, 1000, 1, 100)]),
    "bayes": ("Posterior probability after a positive test", False, [
        ("Prevalence", 0, 1, .001, .1), ("Sensitivity", 0, 1, .001, .9), ("Specificity", 0, 1, .001, .95)]),
    "threshold": ("Linear response against a limit for x from zero to ten. labels: [\"below\"] when falling under"
                  " the limit is the breach, or [] when rising over it is", True, [
        ("Intercept", -100, 100, .1, 12), ("Slope", -20, 20, .1, 2), ("Limit", -100, 100, .1, 19)]),
    "diffusion": ("One-dimensional Gaussian spreading with variance 2Dt" + TIME, True, [
        ("Diffusivity", 0, 10, .01, 1), ("Elapsed · time units", 0, 20, .1, 4)]),
    "tradeoff": ("Weighted ranking. Each item has [score A,score B] in 0..100, higher is better."
                 " labels: the names of A and B", False, [("Weight of A", 0, 1, .01, .5)]),
}
TIMED = [form for form, (purpose, _, _) in LAB.items() if purpose.endswith(TIME)]
# Seven models drew, with a hand-written equation, what a lens computes. An
# experiment on the lens draws the same curve, each value with a receipt, and
# the reader reruns it with other givens, so new answers plot that instead.
# Saved answers still open the models, and their stamp names the lens. The
# oscillator stays: its free decay is not the driven steady state the
# oscillation lens computes.
SKETCHES = dict(balance="balance", queue="congestion", cooling="heat", sampling="sampling", growth="growth",
                bayes="inference", diffusion="diffusion")
# Two forms were named like lenses. Saved answers keep the old names, which
# draw the same figures.
RENAMED = dict(decision="choices", allocation="budget")

# Each purpose says when to use the form, the shape of its item values and
# what the shared fields mean for it. Errors quote it, so it names the shape.
DATA = {
    "bars": "Compare one signed magnitude across items [value]",
    "slope": "Each item's change between two moments [before,after]. labels: the two moments, or []",
    "waterfall": "Signed effects that add up to a net change, in order [signed change]",
    "interval": "Estimates with their uncertainty, such as confidence intervals [low,estimate,high]",
    "scorecard": "A lens against its rival, source by source, lower error better, one item per source"
                 " [lens error,rival error], or [lens error,rival error,1 if held back else 0] for every item"
                 " with the held-back sources last. labels: the two names, lens then rival, or []. x_label: the"
                 " error measure. unit: its unit",
    "box": "Distributions compared by quartiles [min,q1,median,q3,max]",
    "scatter": "How two measures relate across items [x,y]. x_label and y_label: the two measures",
    "line": "Series over ordered positions, one item per series of 2..64 aligned y values."
            " labels: one name per position, such as years, or []. Labels that are all ascending numbers"
            " space the positions as those numbers",
    "heatmap": "A matrix, one item per row of 1..16 aligned values. labels: the column names."
               " x_label: what the columns are. y_label: what the rows are. unit: of the cells",
    "regime": "Two or more regimes over two parameters, one item per regime from the bottom up with its upper"
              " boundary at each x. The last regime's boundary is the top of the map; the floor is zero, or a little under the"
              " lowest boundary when that is far from zero. labels: the x positions, ascending numbers."
              " x_label and y_label: the two parameters",
    "histogram": "How one measure is distributed, non-overlapping ordered bins [low,high,count]."
                 " x_label: the measure. unit: its unit",
    "pareto": "Options by cost and gain [cost,gain], the frontier joining those no other option beats."
              " x_label: the cost. y_label: the gain",
    "calibration": "Forecast reliability [predicted probability,observed frequency], both 0..1,"
                   " or [predicted,observed,number of forecasts] for every item",
    "band": "A central value and its range across successive settings, one item per setting [low,central,high]."
            " To set a forecast against its outcome, give the settings observed so far"
            " [low,central,high,observed]; now is the last of them. Item labels that are all ascending numbers"
            " space the settings as those numbers",
    "dots": "A count out of a total, one mark per unit. One item [highlighted,total], integers, total 1..400."
            " unit: what is counted",
    "treemap": "Shares of a whole by area [positive weight]",
    "funnel": "How many remain through successive stages [count], decreasing or level. unit: what is counted",
    "budget": "Parts of one budget [nonnegative amount]",
}

DIAGRAMS = {
    "sequence": "An ordered process or argument, one item per stage",
    "cycle": "A closed feedback loop in item order. Optionally [polarity] for every item: 1 when the next item"
             " moves the same way, -1 when it moves the opposite way",
    "tree": "A hierarchy in parent-first order. Root links=[], each other item links=[index of parent]."
            " Optionally [value] for every item, in unit",
    "choices": "Paths from a question, one item per choice with its consequence in detail",
    "timeline": "A chronology, optionally [position] for every item, ascending, such as a year",
    "venn": "Two overlapping sets. Three items in order: left only, shared, right only."
            " labels: the two set names, left then right",
}
for old, new in RENAMED.items():
    group = DATA if new in DATA else DIAGRAMS
    group[old] = group[new]

# What every form of a group has in common, ahead of its forms in the guide.
INTRO = {
    "data": "Data charts show values measured, reported by a named source or derived from this turn's results,"
            " never invented. x_label and y_label name the axes and may end in \" · unit\". unit is the unit of"
            " the values unless a form says otherwise. Leave labels [] unless a form names them. Points, lines,"
            " bands, histograms, intervals, boxes, scorecards and regime maps read on a log axis where its values"
            " are all positive and span a thousandfold or more. references are up to four guide lines, each"
            " {axis,value,label}: on y a level such as a target or limit, on x a position such as an event. Bars,"
            " waterfalls, intervals, boxes and scorecards hold their values on x and take x only. Lines, bands,"
            " histograms, scatters, pareto fronts, calibrations and regime maps take both. An event on a line,"
            " band, histogram or regime map lies within its positions, which a line or band gives as ascending"
            " numbers, and a level on a regime map within its boundaries. Every other form takes references [].",
    "diagram": "Diagrams show structure and reasoning, basis conceptual unless the items come from a named source."
               " Each item's detail is what the reader sees on selecting it.",
    "model": "Models are built-in equations the reader can move, basis illustrative. parameters hold the"
             " answer's starting values in the order given; each slider spans the neighbourhood of its value."
             " For what a lens computes, such as a stock over time, a queue's delay, cooling, aliasing, growth"
             " toward capacity, a posterior or spreading, run an experiment on that lens and plot it: each value"
             " carries a receipt and the reader reruns it with other givens.",
}

FORMS = {**DATA, **DIAGRAMS, **{k: v[0] for k, v in LAB.items()}}
# What a new answer uses instead of a form that only saved answers still use.
RETIRED = {**{form: f"Run an experiment on the {lens} lens and plot it, so the reader can rerun it"
              for form, lens in SKETCHES.items()},
           **{old: f'Use form "{new}"' for old, new in RENAMED.items()}}
OFFERED = [form for form in FORMS if form not in RETIRED]
LIMITS = dict(line=16, scatter=64, histogram=32, band=32, dots=1, venn=3, treemap=12, funnel=12, budget=12,
              regime=6)
# A number as the figures read a position from a label.
NUMBER = re.compile(r"[−-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


# The axes each data chart takes reference lines on. Ranked rows hold their
# values on x.
REFERENCED = dict(bars="x", waterfall="x", interval="x", box="x", scorecard="x", line="xy", band="xy",
                  histogram="xy", scatter="xy", pareto="xy", calibration="xy", regime="xy")
# A figure's own choices and flags are not readings: a histogram's bin edges,
# a scorecard's held-back flag and a cycle's loop polarity.
CHOSEN = dict(histogram=(0, 1), scorecard=(2,), cycle=(0,))
PERCENT = {"%", "pp"}


def _half(value):
    """Half a unit in the last digit a number shows, from its shortest form."""
    shown = Decimal(repr(float(value))).normalize()
    digits = shown.as_tuple()
    exponent = digits.exponent if len(digits.digits) <= 12 else shown.adjusted() - 11
    return 5 * 10.0 ** (exponent - 1)


def ascending(labels):
    """Whether labels are all numbers, each above the one before."""
    if not all(NUMBER.fullmatch(s.strip()) for s in labels):
        return False
    xs = [float(s.strip().replace("−", "-")) for s in labels]
    return all(isfinite(x) for x in xs) and all(b > a for a, b in zip(xs, xs[1:]))
LENGTHS = dict(bars=1, slope=2, waterfall=1, interval=3, box=5, scatter=2, histogram=3, pareto=2,
               calibration=2, band=3, tradeoff=2, dots=2, treemap=1, funnel=1, budget=1)


def catalog():
    """The same control metadata drives the browser, API and model instructions."""
    result = {}
    for key, purpose in FORMS.items():
        _, motion, parameters = LAB.get(key, (None, key == "line", []))
        controls = [dict(label=label, min=low, max=high, step=step, initial=initial)
                    for label, low, high, step, initial in parameters]
        limit = 0 if key in LAB and key != "tradeoff" else LIMITS.get(RENAMED.get(key, key), 16 if key in DATA else 12)
        lens = SKETCHES.get(key)
        result[key] = dict(group="model" if key in LAB else "data" if key in DATA else "diagram",
                           purpose=purpose, controls=controls, motion=motion, max_items=limit,
                           offered=key not in RETIRED, lens=lens, sketches=FAMILIES[lens]["name"] if lens else None)
    return result


CATALOG = catalog()
GUIDE = "\n".join(
    "\n".join([intro] + [f"{key} ({info['max_items']} items max) {info['purpose']}"
                         + (". parameters in order: " + ", ".join(f"{c['label']} {c['min']}..{c['max']}"
                                                                 for c in info["controls"]) if info["controls"] else "")
                         for key, info in CATALOG.items() if info["group"] == group and info["offered"]])
    for group, intro in INTRO.items())


class Item(Record):
    label: str
    detail: str
    values: list[float]
    links: list[int]


class Reference(Record):
    """A guide line across a data chart: a level on y, a position on x."""
    axis: Literal["x", "y"]
    value: float
    label: str


def check_parameters(form, params):
    controls = CATALOG[form]["controls"]
    if len(controls) != len(params) or any(not c["min"] <= p <= c["max"] for c, p in zip(controls, params)):
        raise ValueError(f"Expected {form} parameters in order: " + ", ".join(
            f"{c['label']} {c['min']}..{c['max']}" for c in controls))


class Visual(Record):
    kind: Literal["visual"]
    form: Literal[*FORMS]
    title: str
    description: str
    basis: Literal["conceptual", "illustrative", "reported", "derived"]
    x_label: str
    y_label: str
    unit: str
    labels: list[str]
    items: list[Item]
    parameters: list[float]
    # A derived figure names the checks of its turn whose results it reads, and
    # a reported one the sources read this turn whose text gives its values.
    checks: list[int] = []
    sources: list[int] = []
    references: list[Reference] = []

    def span(self):
        """The first and last of a figure's ordered positions on x, or None where they are not numbers."""
        if self.form == "histogram":
            return min(item.values[0] for item in self.items), max(item.values[1] for item in self.items)
        labels = [item.label for item in self.items] if self.form == "band" else self.labels
        if self.form in ("line", "band", "regime") and len(labels) > 1 and ascending(labels):
            return tuple(float(labels[j].strip().replace("−", "-")) for j in (0, -1))
        return None

    def readings(self):
        """Each value the figure reads from results, as (item, value): not its own choices or flags."""
        chosen = CHOSEN.get(self.form, ())
        return [(i, v) for i, item in enumerate(self.items) for j, v in enumerate(item.values) if j not in chosen]

    def unread(self, numbers):
        """The readings that no number gives at the precision the figure shows them.

        A value shows its digits: 0.12 is any number from 0.115 to 0.125, and 300
        anything from 250 to 350. A zero is read at the finest step the figure
        shows elsewhere. On a percentage scale a value may also read a fraction."""
        pool, readings = sorted(n for n in numbers if isfinite(n)), self.readings()
        units = {self.unit.strip(), *(label.rsplit("·", 1)[1].strip() for label in (self.x_label, self.y_label)
                                       if "·" in label)}
        finest = min((_half(v) for _, v in readings if v), default=5e-13)

        def given(v, half):
            at = bisect_left(pool, v - half * (1 + 1e-9))
            return at < len(pool) and pool[at] <= v + half * (1 + 1e-9)

        return [(i, v) for i, v in readings if not any(
            given(v / scale, (_half(v) if v else finest) / scale) for scale in ((1, 100) if units & PERCENT else (1,)))]

    def check(self):
        form, items = RENAMED.get(self.form, self.form), self.items
        limit = CATALOG[form]["max_items"]
        if not self.title.strip() or not self.description.strip():
            raise ValueError("Give each visual a title and an explanation of its basis")
        if (len(items) > limit or (limit and not items) or (form == "venn" and len(items) != 3)
                or form == "regime" and len(items) < 2):
            raise ValueError(f"Invalid item count for {form}. {FORMS[form]}, maximum {limit}")
        check_parameters(form, self.parameters)
        if form in LAB and self.basis != "illustrative":
            raise ValueError("Built-in interactive models are illustrative")
        if len(self.labels) > 64 or any(len(label) > 160 for label in self.labels):
            raise ValueError("Use up to 64 short column labels")
        if form in ("line", "heatmap") and self.labels and len(self.labels) != len(items[0].values):
            raise ValueError("Provide one column label per value or leave labels empty")
        if form == "venn" and self.labels and len(self.labels) != 2:
            raise ValueError("Name the two sets in labels, left then right, or leave labels empty")
        if form in TIMED and (len(self.labels) > 1 or any(not 0 < len(u.strip()) <= 12 for u in self.labels)):
            raise ValueError(f"Give the {form} model one short time unit in labels, such as [\"min\"], or [] for seconds")
        if form == "tradeoff" and self.labels and len(self.labels) != 2:
            raise ValueError("Name the two criteria in labels, A then B, or leave labels empty")
        if form == "scorecard" and self.labels and len(self.labels) != 2:
            raise ValueError("Name the lens and its rival in labels, or leave labels empty")
        if form == "regime" and not (2 <= len(self.labels) <= 64 and ascending(self.labels)):
            raise ValueError(f"Give the x positions in labels, ascending numbers. {FORMS[form]}")
        axes = REFERENCED.get(form, "")
        if len(self.references) > 4 or any(r.axis not in axes for r in self.references):
            raise ValueError(f"Use up to four references on {' or '.join(axes)} for {form}" if axes
                             else f"A {form} takes no references. Use references []")
        for r in self.references:
            if not r.label.strip() or len(r.label) > 48 or not isfinite(r.value) or abs(r.value) > 1e15:
                raise ValueError("Give each reference a finite value and a label of up to 48 characters")
            span = self.span() if r.axis == "x" and form in ("line", "band", "histogram", "regime") else None
            if span is None and r.axis == "x" and form in ("line", "band") or span and not span[0] <= r.value <= span[1]:
                raise ValueError(f"Put an event on a {form} within its positions, given as ascending numbers")
            if form == "calibration" and not 0 <= r.value <= 1:
                raise ValueError("A calibration reference is a probability from 0 to 1")
            if form == "regime" and r.axis == "y" and not min(items[0].values) <= r.value <= max(items[-1].values):
                raise ValueError("Put a level on a regime map within its boundaries")
        if form == "threshold" and self.labels not in ([], ["above"], ["below"]):
            raise ValueError('Give a threshold labels ["below"] when falling under the limit is the breach, else []')
        for i, item in enumerate(items):
            v = item.values
            length = LENGTHS.get(form, 0)
            if form in ("line", "heatmap", "timeline", "cycle", "tree", "calibration", "scorecard"):
                length = len(items[0].values)
                if (form == "line" and not 2 <= length <= 64 or form == "heatmap" and not 1 <= length <= 16
                        or form in ("timeline", "cycle", "tree") and length > 1
                        or form in ("calibration", "scorecard") and length not in (2, 3)):
                    raise ValueError(FORMS[form])
            if form == "regime":
                length = len(self.labels)
            # The observed outcome is a fourth value, from the first setting on.
            if form == "band" and len(v) == 4 and (not i or len(items[i - 1].values) == 4):
                length = 4
            if not item.label.strip() or len(v) != length or any(abs(x) > 1e15 for x in v):
                raise ValueError(f"Invalid {form} item {i}. {FORMS[form]}")
            if form == "tree" and i:
                if len(item.links) != 1 or not 0 <= item.links[0] < i:
                    raise ValueError(FORMS[form])
            elif item.links:
                raise ValueError("Only child nodes in a tree need links")
            if form in ("box", "interval", "band") and v[:LENGTHS[form]] != sorted(v[:LENGTHS[form]]):
                raise ValueError("Put bounds in ascending order")
            if form == "cycle" and v and v[0] not in (-1, 1):
                raise ValueError(FORMS[form])
            if form == "calibration" and not (all(0 <= n <= 1 for n in v[:2])
                                              and all(n >= 0 and n.is_integer() for n in v[2:])):
                raise ValueError(FORMS[form])
            if form == "tradeoff" and not all(0 <= n <= 100 for n in v):
                raise ValueError(FORMS[form])
            if form == "scorecard" and (min(v[:2]) < 0 or v[2:] and (v[2] not in (0, 1)
                                                                   or i and v[2] < items[i - 1].values[2])):
                raise ValueError(FORMS[form])
            if form == "regime" and i and any(b < a for a, b in zip(items[i - 1].values, v)):
                raise ValueError(f"Each regime's boundary stays at or above the one under it. {FORMS[form]}")
            if form == "dots" and not (0 <= v[0] <= v[1] <= 400 and v[1] >= 1 and all(n.is_integer() for n in v)):
                raise ValueError(FORMS[form])
            if form == "histogram" and (v[0] >= v[1] or v[2] < 0
                                        or not isfinite(v[2] / (v[1] - v[0]))
                                        or i and v[0] < items[i-1].values[1]):
                raise ValueError(FORMS[form])
            if form in ("budget", "funnel", "treemap") and (v[0] < 0 or form == "treemap" and v[0] == 0):
                raise ValueError(FORMS[form])
            if i and v and (form == "funnel" and v[0] > items[i-1].values[0]
                            or form == "timeline" and v[0] < items[i-1].values[0]):
                raise ValueError(FORMS[form])
        if form in ("budget", "funnel") and not any(item.values[0] for item in items):
            raise ValueError("A part-to-whole figure needs a positive total")


def complete_visual(answer):
    """For text-only replies, draw the argument's steps, never invented numbers.

    The choices already stand as buttons under every answer, so the figure traces
    the sections that lead to them: the titled sections, or else the finding and
    the question it leaves."""
    if any(element["kind"] != "text" for element in answer["elements"]):
        return
    entries = [(e["title"], e["text"]) for e in answer["elements"] if e["title"].strip()]
    if len(entries) < 2:
        entries = [(answer["title"], answer["insight"])]
        if answer["question"].strip():
            entries.append((answer["question"], ""))
    visual = Visual(kind="visual", form="sequence", title="The argument, step by step",
                    description="The steps of this answer, in the order it argues them.", basis="conceptual",
                    x_label="", y_label="", unit="", labels=[], parameters=[],
                    items=[Item(label=k, detail=v, values=[], links=[]) for k, v in entries[:12]])
    visual.check()
    answer["elements"].append(visual.model_dump())
