"""Sorting and segregation."""

from math import sqrt
from random import Random
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "rule",
    "title": "Sorting and segregation",
    "native": "An agent considers one vacant site. It moves only if dissatisfied now and satisfied there. A crowd of two equal "
              "groups on a square grid can follow the same rule, one agent after another.",
    "relation": "Move when current similar share < threshold ≤ candidate similar share. The crowd starts at random with one site "
                "in ten empty, and each agent in turn takes the first vacancy that passes the rule.",
    "inputs": {
        "current_like": "similar occupied neighbors now",
        "current_total": "occupied neighbors now",
        "new_like": "similar neighbors after relocation",
        "new_total": "occupied neighbors after relocation",
        "threshold": "required similar fraction",
        "side": "sites along one side of the crowd's grid, 0 for no crowd",
        "rounds": "times every agent of the crowd decides",
        "seed": "picks the crowd's starting layout",
    },
    "outputs": {"move": "0 or 1", "final_share": "similar neighbor fraction after decision",
                "crowd_before": "mean similar share in the crowd at the start, 0 without one",
                "crowd_after": "mean similar share in the crowd at the end"},
    "domain": "Integer occupied counts 1 to 1000000, similar counts from zero to total, threshold in "
              "[0,1]. One feasible move with given neighborhoods. Side 0 or an integer from 4 to 40, integer rounds up to 100 and "
              "seed up to 1000000. Each crowd site has eight neighbors and opposite edges meet.",
    "example": {"current_like": 1, "current_total": 4, "new_like": 3, "new_total": 4, "threshold": 0.35, "side": 20, "rounds": 30,
                "seed": 1},
    "transfers": [{
        "target": "Seating choice",
        "mapping": "Sites become seats and similar neighbors are familiar people.",
        "limit": "An individual rule. Aggregate segregation requires repeated updates of a spatial "
                 "layout and a mixing baseline.",
    }, {
        "target": "Tipping of neighborhoods",
        "mapping": "Sites become homes. Below a share of similar neighbors people leave.",
        "limit": "One threshold for all. Prices, income and discrimination in housing also separate groups.",
    }],
    "sources": [
        "https://doi.org/10.1080/0022250X.1971.9989794",
        "https://ccl.northwestern.edu/netlogo/models/Segregation",
    ],
}


def _moves(before, after, threshold):
    return before < threshold <= after


def _around(side):
    """The eight neighbors of every site, with opposite edges joined."""
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    return [[(y + a) % side * side + (x + b) % side for a, b in steps] for y in range(side) for x in range(side)]


def _layout(side, source):
    """Two equal groups, 1 and 2, at random with one site in ten empty."""
    sites = side * side
    group = (sites - sites // 10) // 2
    grid = [1] * group + [2] * group + [0] * (sites - 2 * group)
    source.shuffle(grid)
    return grid


def _settle(grid, side, threshold, rounds, source):
    """Let every agent decide in turn. Agents without neighbors are content anywhere."""
    grid, near = list(grid), _around(side)

    def share(site, kind):
        seen = [grid[n] for n in near[site] if grid[n]]
        return sum(v == kind for v in seen) / len(seen) if seen else 1

    for _ in range(rounds):
        moved = False
        for site in source.sample(range(len(grid)), len(grid)):
            kind = grid[site]
            if not kind or share(site, kind) >= threshold:
                continue
            before, grid[site] = share(site, kind), 0
            vacant = [s for s, v in enumerate(grid) if not v and s != site]
            for place in source.sample(vacant, len(vacant)):
                if _moves(before, share(place, kind), threshold):
                    grid[place], moved = kind, True
                    break
            else:
                grid[site] = kind
        if not moved:
            break
    shares = [share(site, kind) for site, kind in enumerate(grid) if kind and any(grid[n] for n in near[site])]
    return grid, mean(shares)


@finite_inputs(SPEC)
def predict(current_like, current_total, new_like, new_total, threshold, side=0, rounds=0, seed=0):
    for like, total in ((current_like, current_total), (new_like, new_total)):
        if not (1 <= total <= 1_000_000 and 0 <= like <= total and int(like) == like and int(total) == total):
            raise ValueError(SPEC["domain"])
    if (not 0 <= threshold <= 1 or any(int(v) != v for v in (side, rounds, seed)) or not (side == 0 or 4 <= side <= 40)
            or not 0 <= rounds <= 100 or not 0 <= seed <= 1_000_000):
        raise ValueError(SPEC["domain"])
    before, after = current_like / current_total, new_like / new_total
    move = _moves(before, after, threshold)
    crowd = [0, 0]
    if side:
        source = Random(int(seed))
        grid = _layout(int(side), source)
        crowd = [_settle(grid, int(side), threshold, n, source)[1] for n in (0, int(rounds))]
    return dict(move=int(move), final_share=after if move else before, crowd_before=crowd[0], crowd_after=crowd[1])


def sample(r):
    one, other = r.randint(1, 8), r.randint(1, 8)
    return dict(current_like=r.randint(0, one), current_total=one, new_like=r.randint(0, other), new_total=other,
                threshold=r.random(), side=r.choice([0, r.randint(4, 8)]), rounds=r.randint(0, 5), seed=r.randint(0, 1000))


def own_test():
    def crowd(threshold):
        out = predict(1, 4, 3, 4, threshold, side=20, rounds=30, seed=1)
        return out["crowd_before"], out["crowd_after"]

    mixed, sorted_ = crowd(.35)
    return [
        shows("At random about half of one's neighbors are alike", abs(mixed - .5), "<", .05),
        shows("When everyone asks for only a third, the crowd still ends up far more separated", sorted_, ">", mixed + .15),
        shows("That is more than anyone asked for", sorted_, ">", 2 * .35),
        shows("When no one asks for anything, nothing changes", crowd(0)[1], "=", mixed),
    ]


def invariants():
    def counts(x):
        side, source = max(4, x["side"]), Random(x["seed"])
        grid = _layout(side, source)
        after, _ = _settle(grid, side, x["threshold"], x["rounds"], source)
        return grid.count(1) + 1000 * grid.count(2), after.count(1) + 1000 * after.count(2)

    def renamed(x):
        side = max(4, x["side"])
        grid = _layout(side, Random(x["seed"]))
        other = [(0, 2, 1)[v] for v in grid]
        return tuple(_settle(g, side, x["threshold"], x["rounds"], Random(7))[1] for g in (grid, other))

    def content(x):
        out = predict(**x)
        return max(out["final_share"], x["threshold"] * out["move"]), out["final_share"]

    return [holds("Relocation preserves group membership", sample, counts),
            holds("Renaming the two groups changes nothing", sample, renamed),
            holds("Nobody moves to a place they would not accept", sample, content)]


def evidence():
    """Neighborhoods of U.S. regions, 2000 to 2010. Do those below a share of white residents lose more of them?"""
    errors, data = {}, table("sorting")
    for row in data["rows"]:
        classes = [(share, part[:3], part[3:]) for share, *part in row["classes"]]
        total = [sum(v) for v in zip(*(first for _, first, _ in classes))]
        same = total[1] / total[0]
        best = total[2] - 2 * same * total[1] + same ** 2 * total[0], 0, same, same
        for share in [k / 10 for k in range(1, 10)]:
            below, above = ([sum(v) for v in zip(*(first for at, first, _ in classes if (at < share) == low))] or [0]
                            for low in (True, False))
            if min(below[0], above[0]) < 3:
                continue
            falls = [part[1] / part[0] for part in (below, above)]
            if falls[0] < falls[1]:
                left = sum(part[2] - 2 * f * part[1] + f * f * part[0] for part, f in zip((below, above), falls))
                best = min(best, (left, share, *falls))
        _, share, low, high = best
        off, count = [0, 0], 0
        for at, _, (n, change, square) in classes:
            count += n
            # Leaving needs a share below the threshold, which is the lens's rule with a better place elsewhere.
            for i, guess in enumerate((low if _moves(at, 1, share) else high, same)):
                off[i] += square - 2 * guess * change + guess ** 2 * n
        errors[row["zone"]] = [[sqrt(max(v, 0) / count) for v in off]]
    return [versus(errors, rivals=["the same change everywhere"], unit="U.S. regions", error="points off the change in share",
                   source=data["source"], locator=data["locator"],
                   scope="One threshold and two mean changes per region from every other tract, judged on the rest. The gain is small. "
                         "It shows leaving below a threshold, not why people left, and not the crowd's separation.")]


def checks():
    return [
        compare("Satisfied at equality", predict(2, 4, 3, 4, 0.5)["move"], 0,
                method="two of four meets the requirement"),
        compare("Unacceptable vacancy", predict(0, 4, 1, 4, 0.5)["move"], 0,
                method="still fewer than two similar neighbors"),
        compare("Seat with familiar neighbors", predict(1, 4, 2, 3, 0.5)["final_share"], 2 / 3,
                method="relocate from a minority to a majority of familiar people"),
        compare("Random crowd", mean(predict(1, 4, 3, 4, 0, side=30, seed=s)["crowd_before"] for s in range(8)), 404 / 809,
                atol=.01, method="of the 809 others, 404 are in the same group"),
    ]
