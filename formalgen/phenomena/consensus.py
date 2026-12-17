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


def _ordering(group, ranks, weights):
    """Least squares projection onto a reported ordering, pooling ties and adjacent reversals."""
    import numpy as np

    labels, ids, counts = np.unique(np.stack([group, ranks]), axis=1, return_inverse=True, return_counts=True)
    ids = ids.ravel()
    mass = np.bincount(ids, weights)
    first = np.arange(len(mass))

    def project(values):
        total = np.bincount(ids, weights * values)
        size, start = mass, first
        while True:
            level = total / size
            merge = (np.diff(level) < 0) & (np.diff(labels[0, start]) == 0)
            if not merge.any():
                return np.repeat(level, np.diff(np.append(start, len(mass))))[ids]
            keep = np.flatnonzero(np.r_[True, ~merge])
            total, size = np.add.reduceat(total, keep), np.add.reduceat(size, keep)
            start = start[keep]

    return project, ids, counts


def _reconstruct(groups):
    """Estimate one weight per gap. Batch unrelated people together, with separate constraints for each."""
    from statistics import NormalDist

    import numpy as np

    gaps, ranks, moves, means, spreads, distances, limits = zip(*groups)
    count = np.array(list(map(len, gaps)))
    group = np.repeat(np.arange(len(groups)), count)
    gap = np.concatenate(gaps, dtype=float)
    mean_w, sd, distance, limit = (np.asarray(v)[group] for v in (means, spreads, distances, limits))
    scale = np.maximum.reduceat(gap, count.cumsum() - count)[group]
    gap, distance = gap / scale, distance / scale
    by_weight, ids, ties = _ordering(group, np.concatenate(ranks), np.ones_like(gap))
    # A displacement error is a weight error multiplied by the gap.
    by_move, _, _ = _ordering(group, np.concatenate(moves), gap ** -2)
    mid = (ties.cumsum() - ties / 2)[ids] - (count.cumsum() - count)[group]
    rank = mid / count[group]

    def average(v):
        return (np.bincount(group, v) / count)[group]

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(b), where=b > 1e-14)

    # The mean weight and mean move fix the constant and gap components. Average the gaps at tied weights.
    center = average(gap)
    h = (np.bincount(ids, gap) / ties)[ids] - center
    variance = average(h * h)
    shift = ratio(distance - center * mean_w, variance) * h
    base = mean_w + shift
    remaining = np.sqrt(np.maximum(0, sd ** 2 - average(shift ** 2)))

    def restore(v, spread=True, movement=True):
        residual = v - average(v)
        if movement:
            residual -= ratio(average(residual * h), variance) * h
        if spread:
            residual *= ratio(remaining if movement else sd, np.sqrt(average(residual ** 2)))
        return (base if movement else mean_w) + residual

    probabilities, index = np.unique(rank, return_inverse=True)
    normal = np.array(list(map(NormalDist().inv_cdf, probabilities)))[index]

    def fit(scores, *, rounds=64, projection=by_move, spread=True, movement=True, bounded=True,
            order=True, amount=True):
        v = restore(scores)
        for _ in range(rounds):
            if bounded:
                v = np.clip(v, 0, limit)
            if amount:
                v = projection(gap * v) / gap
            if order:
                v = by_weight(v)
            v = restore(v, spread, movement)
        return np.clip(v, 0, 1)

    yield fit(normal)
    equal, _, _ = _ordering(group, np.concatenate(moves), np.ones_like(gap))
    yield fit(rank)
    yield fit(np.log(rank / (1 - rank)))
    yield fit(np.zeros_like(rank))
    yield fit(normal, rounds=1)
    yield fit(normal, projection=equal)
    yield fit(normal, amount=False)
    yield fit(normal, order=False)
    yield fit(normal, spread=False)
    yield fit(normal, movement=False)
    yield fit(normal, bounded=False)
    yield np.clip(mean_w, 0, 1)
    yield np.clip(distance / center, 0, 1)


def ranked_weights(gaps, weight_ranks, move_ranks, mean_weight, sd_weight, mean_move, *, away=False):
    """Reconstruct unsigned one-step weights for partial moves or moves away. Ranks ascend with ties.

    Use absolute gaps and moves, one unit throughout and population SD. For moves away, recorded magnitudes
    can reach three times the gap. Return the usable weights capped at one for predict with repulsion=1.
    """
    import numpy as np

    limit = 3 if away else 1
    x, w, m = (np.asarray(v, dtype=float) for v in (gaps, weight_ranks, move_ranks))
    if (x.ndim != 1 or not x.size or x.shape != w.shape or x.shape != m.shape or not np.isfinite([x, w, m]).all()
            or min(x) <= 0 or min(x) / max(x) < 1e-150 or not 0 <= mean_weight <= limit
            or not 0 <= sd_weight <= sqrt(mean_weight * (limit - mean_weight)) + 1e-12
            or not 0 <= mean_move <= limit * mean(x) * (1 + 1e-11)):
        raise ValueError("Give finite equal-length ranks and positive gaps, with summaries inside the weight bounds.")
    return next(_reconstruct([(x, w, m, mean_weight, sd_weight, mean_move, limit)])).tolist()


_RANK_RIVALS = ["evenly spaced ranks", "log odds of ranks", "a flat start", "one pass", "equal weight on moves",
                "only enforcing weight order", "only enforcing move order", "restoring just the means",
                "restoring only weight moments", "no intermediate bounds", "the mean weight", "the ratio of mean move to mean gap"]


def _advice_errors(people):
    """Keep actual responses out of the fit. No change and full acceptance need no interpolation."""
    import numpy as np

    groups, owners, actual = [], [], []
    for i, (_, toward, away) in enumerate(people):
        for part, limit in ((toward, 1), (away, 3)):
            if part:
                inputs, found = part
                groups.append((*inputs, limit))
                actual.extend(found)
                owners.extend([i] * len(found))
    fixed = np.array([miss for miss, _, _ in people])
    if not groups:
        return [100 * np.sqrt(fixed).mean()] * (1 + len(_RANK_RIVALS))
    gap = np.concatenate([g[0] for g in groups])
    errors = []
    for j, weights in enumerate(_reconstruct(groups)):
        if j == 0:
            # One step toward the advice or one step away. Score both by the magnitude of the move.
            away = np.repeat([g[-1] == 3 for g in groups], [len(g[0]) for g in groups])
            moves = [abs(predict(0, x, w, 0, 1, tolerance=x / 2 if backs else 0, repulsion=1)["left"])
                     for x, w, backs in zip(gap, weights, away)]
        else:
            moves = gap * weights
        total = fixed + np.bincount(owners, (moves - gap * actual) ** 2, minlength=len(people))
        errors.append(100 * np.sqrt(total).mean())
    return errors


def evidence():
    """Forecast later group estimates and reconstruct individual revisions from summaries."""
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
    revisions = table("revisions")
    for row, record in zip(advice["rows"], revisions["rows"], strict=True):
        if (row["paper"], row["source"], len(row["early"])) != (record["paper"], record["source"], len(record["people"])):
            raise ValueError("Revision summaries must match the original experiment.")
        common = mean(min(1, max(0, early)) for early in row["early"])
        # Mean squared distance between the move made and a share of the gap, in units of the squared gap.
        off = [[100 * sqrt(max(0, moved - 2 * step * late + step ** 2)) for step in (*_steps(early), common)]
               for early, late, moved in zip(row["early"], row["late"], row["moved"], strict=True)]
        papers.setdefault(row["paper"], []).append(_advice_errors(record["people"]) + [mean(e) for e in zip(*off)])
    return [versus(groups, rivals=["each player's early weight alone", *rivals], unit="groups", error="points off the revised guess", source=data["source"],
                   locator=data["locator"],
                   scope="Twelve players guess a correlation. Pool each early weight towards the group's with 0.8 units of "
                         "squared gap, then increase by 5 % up to one. Both constants come from development groups."),
            versus({paper: [[mean(e) for e in zip(*experiments)]] for paper, experiments in papers.items()},
                   rivals=[*_RANK_RIVALS, "each person's early weight", *rivals], unit="papers with ranked revisions",
                   error="% of the gap off", source=advice["source"], locator=revisions["locator"],
                   scope="Reconstruct late revisions given direction, full acceptance, two orderings and three summaries per "
                         "person and direction. The comparison using early responses alone remains inconclusive.")]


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
