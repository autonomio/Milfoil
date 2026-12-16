"""Portable, inert figure descriptions shared by the canvas and research agents."""

from math import isfinite
from typing import Literal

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

DIAGRAMS = {
    "sequence": "Ordered process or argument, one item per stage",
    "cycle": "Closed feedback loop in item order. Optionally [polarity] for every item: 1 when the next item"
             " moves the same way, -1 when it moves the opposite way",
    "tree": "Hierarchy in parent-first order. Root links=[], each other item links=[index of parent]."
            " Optionally [value] for every item",
    "decision": "Paths from a question, one item and consequence per choice",
    "timeline": "Chronology, optionally [position] for every item, ascending",
    "venn": "Three items in order: left only, shared, right only. labels: the two set names, left then right",
    "dots": "Unit grid. One item [highlighted,total], integers, total 1..400",
    "treemap": "Relative sizes, each [positive weight]",
    "funnel": "Successive stages, [count] decreasing or level",
    "allocation": "Parts of one budget, each [nonnegative amount]",
}

DATA = {
    "bars": "Compare signed magnitudes [value]",
    "slope": "Paired changes [before,after]",
    "waterfall": "Cumulative effects [signed change]",
    "interval": "Bounds [low,estimate,high]",
    "box": "Distribution [min,q1,median,q3,max]",
    "scatter": "Pairs [x,y]",
    "line": "One item per series of 2..64 aligned y values",
    "heatmap": "One item per matrix row of 1..16 aligned values",
    "histogram": "Non-overlapping ordered bins [low,high,count]",
    "pareto": "Non-dominated options [cost,gain]",
    "calibration": "Reliability [predicted probability,observed frequency], both 0..1",
    "band": "Uncertainty across successive settings [low,central,high]",
}

FORMS = {**DATA, **DIAGRAMS, **{k: v[0] for k, v in LAB.items()}}
LIMITS = dict(line=16, scatter=64, histogram=32, band=32, dots=1, venn=3)
LENGTHS = dict(bars=1, slope=2, waterfall=1, interval=3, box=5, scatter=2, histogram=3, pareto=2,
               calibration=2, band=3, tradeoff=2, dots=2, treemap=1, funnel=1, allocation=1)


def catalog():
    """The same control metadata drives the browser, API and model instructions."""
    result = {}
    for key, purpose in FORMS.items():
        _, motion, parameters = LAB.get(key, (None, key == "line", []))
        controls = [dict(label=label, min=low, max=high, step=step, initial=initial)
                    for label, low, high, step, initial in parameters]
        limit = 0 if key in LAB and key != "tradeoff" else LIMITS.get(key, 16 if key in DATA else 12)
        result[key] = dict(group="model" if key in LAB else "data" if key in DATA else "diagram",
                           purpose=purpose, controls=controls, motion=motion, max_items=limit)
    return result


CATALOG = catalog()
GUIDE = "\n".join(
    f"{key} ({info['max_items']} items max) {info['purpose']}"
    + (". parameters in order: " + ", ".join(f"{c['label']} {c['min']}..{c['max']}"
                                            for c in info["controls"]) if info["controls"] else "")
    for key, info in CATALOG.items())


class Item(Record):
    label: str
    detail: str
    values: list[float]
    links: list[int]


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

    def check(self):
        form, items = self.form, self.items
        limit = CATALOG[form]["max_items"]
        if not self.title.strip() or not self.description.strip():
            raise ValueError("Give each visual a title and an explanation of its basis")
        if len(items) > limit or (limit and not items) or (form == "venn" and len(items) != 3):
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
        if form == "threshold" and self.labels not in ([], ["above"], ["below"]):
            raise ValueError('Give a threshold labels ["below"] when falling under the limit is the breach, else []')
        for i, item in enumerate(items):
            v = item.values
            length = LENGTHS.get(form, 0)
            if form in ("line", "heatmap", "timeline", "cycle", "tree"):
                length = len(items[0].values)
                if (form == "line" and not 2 <= length <= 64 or form == "heatmap" and not 1 <= length <= 16
                        or form in ("timeline", "cycle", "tree") and length > 1):
                    raise ValueError(FORMS[form])
            if not item.label.strip() or len(v) != length or any(abs(x) > 1e15 for x in v):
                raise ValueError(f"Invalid {form} item {i}. {FORMS[form]}")
            if form == "tree" and i:
                if len(item.links) != 1 or not 0 <= item.links[0] < i:
                    raise ValueError(FORMS[form])
            elif item.links:
                raise ValueError("Only child nodes in a tree need links")
            if form in ("box", "interval", "band") and v != sorted(v):
                raise ValueError("Put bounds in ascending order")
            if form == "cycle" and v and v[0] not in (-1, 1):
                raise ValueError(FORMS[form])
            if form == "calibration" and not all(0 <= n <= 1 for n in v):
                raise ValueError(FORMS[form])
            if form == "tradeoff" and not all(0 <= n <= 100 for n in v):
                raise ValueError(FORMS[form])
            if form == "dots" and not (0 <= v[0] <= v[1] <= 400 and v[1] >= 1 and all(n.is_integer() for n in v)):
                raise ValueError(FORMS[form])
            if form == "histogram" and (v[0] >= v[1] or v[2] < 0
                                        or not isfinite(v[2] / (v[1] - v[0]))
                                        or i and v[0] < items[i-1].values[1]):
                raise ValueError(FORMS[form])
            if form in ("allocation", "funnel", "treemap") and (v[0] < 0 or form == "treemap" and v[0] == 0):
                raise ValueError(FORMS[form])
            if i and v and (form == "funnel" and v[0] > items[i-1].values[0]
                            or form == "timeline" and v[0] < items[i-1].values[0]):
                raise ValueError(FORMS[form])
        if form in ("allocation", "funnel") and not any(item.values[0] for item in items):
            raise ValueError("A part-to-whole figure needs a positive total")


def complete_visual(answer):
    """For text-only replies, illustrate the actual decision or argument, never invented numbers."""
    if any(element["kind"] != "text" for element in answer["elements"]):
        return
    choices = [c for c in answer["choices"] if c.strip()]
    decision = len(choices) >= 2
    entries = [(c, "") for c in choices] if decision else [
        (e["title"], e["text"]) for e in answer["elements"] if e["title"].strip()]
    if len(entries) < 2:
        entries = [(answer["title"], answer["insight"])]
        if answer["question"].strip():
            entries.append((answer["question"], ""))
    visual = Visual(kind="visual", form="decision" if decision else "sequence",
                    title=(answer["question"].strip() if decision else "") or answer["title"],
                    description=answer["insight"], basis="conceptual", x_label="", y_label="", unit="",
                    labels=[], parameters=[], items=[Item(label=k, detail=v, values=[], links=[]) for k, v in entries[:12]])
    visual.check()
    answer["elements"].append(visual.model_dump())
