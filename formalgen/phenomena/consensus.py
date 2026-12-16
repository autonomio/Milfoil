"""Consensus, polarization and alignment."""

from math import isfinite, sqrt
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Consensus, polarization and alignment",
    "native": "Two agents simultaneously replace fractions of their estimates with the other agent’s "
              "preceding estimate. They can hold on to where they started, and stop listening or back away when too far apart.",
    "relation": "x′ = x + a(y−x), y′ = y + b(x−y). The signed gap is multiplied by 1−a−b each round. Beyond the tolerance a and "
                "b count times −repulsion. An anchor c mixes in the start, x′ = c x₀ + (1−c)(x + a(y−x)).",
    "inputs": {
        "left": "estimate",
        "right": "estimate in the same units",
        "a": "left weight on right",
        "b": "right weight on left",
        "rounds": "simultaneous updates",
        "anchor": "weight c on one's own first estimate",
        "tolerance": "largest gap across which they listen, 0 for no limit",
        "repulsion": "how strongly they back away beyond it",
    },
    "outputs": {"left": "final estimate", "right": "final estimate", "gap": "absolute final difference"},
    "domain": "Weights, anchor and repulsion in [0,1], nonnegative tolerance and integer rounds from 0 to 10000. Estimates have "
              "to stay representable. No external evidence, noise or asynchronous updates.",
    "example": {"left": 1, "right": 9, "a": 0.25, "b": 0.25, "rounds": 3, "anchor": 0, "tolerance": 0, "repulsion": 0},
    "transfers": [{
        "target": "Distributed temperature estimates",
        "mapping": "Two sensor nodes repeatedly average their initial temperature estimates.",
        "limit": "Communication updates estimates, not the physical temperatures. Agreement alone "
                 "cannot establish accuracy.",
    }, {
        "target": "Revising a guess after seeing others",
        "mapping": "The left estimate is one's own, the right one the mean of the others. a is how much one listens.",
        "limit": "One weight per person, whatever the question and however far the others are off.",
    }],
    "sources": [
        "https://ora.ox.ac.uk/objects/uuid%3A6418f526-5cda-41a2-9eb5-842ab40ca5f2/files/m7380f043d977beb2189cd14f6ded794c#page=14",
    ],
}


@finite_inputs(SPEC)
def predict(left, right, a, b, rounds, anchor=0, tolerance=0, repulsion=0):
    if (not all(0 <= v <= 1 for v in (a, b, anchor, repulsion)) or tolerance < 0
            or not 0 <= rounds <= 10000 or int(rounds) != rounds):
        raise ValueError(SPEC["domain"])
    start = left, right
    for _ in range(int(rounds)):
        listens = 1 if not tolerance or abs(left - right) <= tolerance else -repulsion
        p, q = listens * a, listens * b
        left, right = (1 - p) * left + p * right, (1 - q) * right + q * left
        if anchor:
            left, right = (anchor * first + (1 - anchor) * now for first, now in zip(start, (left, right)))
    if not isfinite(left) or not isfinite(right):
        raise ValueError(SPEC["domain"])
    return dict(left=left, right=right, gap=abs(left - right))


def sample(r):
    return dict(left=r.uniform(-10, 10), right=r.uniform(-10, 10), a=r.random(), b=r.random(), rounds=r.randint(0, 12),
                anchor=r.choice([0, r.random()]), tolerance=r.choice([0, r.uniform(1, 20)]), repulsion=r.choice([0, r.random()]))


def own_test():
    def gap(**more):
        return predict(1, 9, .25, .25, 40, **more)["gap"]

    return [
        shows("Mutual trust closes the gap", gap(), "<", 1e-9),
        shows("Cutting one link of trust moves the meeting point, not the agreement", predict(1, 9, .25, 0, 80)["left"], ">", 8.99),
        shows("Holding on to the start leaves a gap", gap(anchor=.2), ">", 2),
        shows("Listening only to the like-minded keeps two camps", gap(tolerance=4), "=", 8),
        shows("Backing away drives them apart", gap(tolerance=4, repulsion=.1), ">", 8),
    ]


def invariants():
    def inside(x):
        out = predict(**x | dict(repulsion=0))
        low, high = sorted((x["left"], x["right"]))
        return sum(min(max(out[side], low), high) for side in ("left", "right")), out["left"] + out["right"]

    def middle(x):
        out = predict(**x)
        return x["b"] * out["left"] + x["a"] * out["right"], x["b"] * x["left"] + x["a"] * x["right"]

    def scaled(x):
        out = predict(**x | dict(left=5 - 3 * x["left"], right=5 - 3 * x["right"], tolerance=3 * x["tolerance"]))
        return out["left"], 5 - 3 * predict(**x)["left"]

    return [holds("Convex combinations stay in the initial range", sample, inside),
            holds("The middle weighted by trust never moves", sample, middle),
            holds("Another unit or zero point of the scale changes nothing", sample, scaled)]


def evidence():
    """People estimate, see others' estimates and revise. Each one's weight in the early rounds forecasts the late ones."""
    rivals = ["each person either keeping the estimate or taking over the others', whichever fit them before",
              "one weight for everybody"]
    groups, data = {}, table("consensus")
    for row in data["rows"]:
        total = [0, 0, 0, 0]
        common = sum(player[0] for player in row["players"]) / sum(player[1] for player in row["players"])
        for shift, pull, later_shift, later_pull, moved, rounds in row["players"]:
            # A small early gap tells little about the player's weight. Add 0.8 units of squared gap at the group weight.
            pooled = (shift + .8 * common) / (pull + .8)
            revised = predict(0, 1, min(1, max(0, 1.05 * pooled)), 0, 1)["left"]
            for i, step in enumerate((revised, *_steps(shift / pull if pull else 0), common)):
                total[i] += (moved - 2 * step * later_shift + step ** 2 * later_pull) / rounds
        groups[row["group"]] = [[100 * sqrt(max(t, 0) / len(row["players"])) for t in total]]
    papers, advice = {}, table("advice")
    for row in advice["rows"]:
        common = mean(min(1, max(0, early)) for early in row["early"])
        # Mean squared distance between the move made and a share of the gap, in units of the squared gap.
        off = [[100 * sqrt(max(0, moved - 2 * step * late + step ** 2)) for step in (*_steps(early), common)]
               for early, late, moved in zip(row["early"], row["late"], row["moved"], strict=True)]
        papers.setdefault(row["paper"], []).append([mean(e) for e in zip(*off)])
    return [versus(groups, rivals=["each player's early weight alone", *rivals], unit="groups", error="points off the revised guess", source=data["source"],
                   locator=data["locator"],
                   scope="Twelve players guess a correlation. Pool each early weight towards the group's with 0.8 units of "
                         "squared gap, then increase by 5 % up to one. Both constants come from development groups."),
            versus({paper: [[mean(e) for e in zip(*experiments)]] for paper, experiments in papers.items()}, rivals=rivals, unit="papers",
                   error="% of the gap off", source=advice["source"], locator=advice["locator"],
                   scope="The same step in other tasks, with advice from people or machines. One weight per person, applied to the late "
                         "half of the questions. Errors count by their squares, which favors going part of the way over all or "
                         "nothing. Trust that depends on the adviser or the distance is not tested.")]


def _steps(share):
    """Where one revision ends on the way from 0 to 1, by the lens and by its rival."""
    share = min(1, max(0, share))
    return predict(0, 1, share, 0, 1)["left"], round(share)


def checks():
    return [
        compare("Gap halves each round", predict(1, 9, 0.25, 0.25, 3)["gap"], 1,
                method="eight divided by two three times"),
        compare("Swapping without consensus", predict(1, 9, 1, 1, 3)["left"], 9,
                method="odd number of exchanges"),
        compare("Sensor average", predict(15, 25, 0.5, 0.5, 1)["right"], 20,
                method="arithmetic mean of the two measurements"),
        compare("Gap left by holding on", predict(1, 9, .25, .25, 500, anchor=.2)["gap"], 8 / 3,
                method="steady gap c g₀ / (1 − (1 − c)(1 − a − b))"),
        compare("Backing away", predict(0, 8, .25, .25, 2, tolerance=4, repulsion=1)["gap"], 18,
                method="eight times 1.5 twice"),
    ]
