"""Branching and extinction."""

from math import comb

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Branching and extinction",
    "native": "Each individual independently has a brood of m offspring with probability p, two unless set otherwise, and none "
              "if not.",
    "relation": "Extinction solves q = 1 − p + pqᵐ using the smallest root in [0,1]. Independent "
                "founders have extinction probability qⁿ. Within g generations the chance follows the same rule, "
                "qg+1 = 1 − p + p qgᵐ from q0 = 0.",
    "inputs": {"p": "probability of offspring", "founders": "initial lineages", "litter": "offspring m in one brood",
               "generations": "generations to look ahead"},
    "outputs": {"mean": "expected offspring per individual", "extinction": "probability of eventual extinction",
                "extinct_by": "probability that no one is left in that generation"},
    "domain": "0 ≤ p ≤ 1, integer founders from 0 to 1000000, litter from 1 to 1000, whole unless it stands for an average, "
              "integer generations from 0 to 10000. Independent generations with no shared resource limit.",
    "example": {"p": 0.6, "founders": 2, "litter": 2, "generations": 0},
    "transfers": [{
        "target": "Binary search tree expansion",
        "mapping": "A node expands to two new nodes with probability p, otherwise the branch stops.",
        "limit": "Unbounded random exploration with no repeated states or forced depth cutoff. Not a "
                 "complexity bound.",
    }, {
        "target": "Chains of infection",
        "mapping": "p is the share of cases that infect anyone and m how many they infect on average.",
        "limit": "Early cases only, before immunity or tracing changes the odds. Broods of very different size are averaged.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/14-15j-networks-spring-2018/3c4dd8f345d41e28fb246ee18fcb4ba5_MIT14_15JS18_lec21.pdf#page=12",
    ],
}


def _forever(p, litter):
    """Smallest root of q = 1 − p + p q^litter in [0, 1]."""
    if p * litter <= 1:
        return 0 if p == 1 else 1
    if litter == 2:
        return (1 - p) / p
    q = 0.0
    for _ in range(200):
        # Newton's steps climb to the smallest root from below and never pass it.
        step = (1 - p + p * q ** litter - q) / (1 - p * litter * q ** (litter - 1))
        if step <= 1e-16:
            break
        q += step
    return min(q, 1)


@finite_inputs(SPEC)
def predict(p, founders, litter=2, generations=0):
    if (not 0 <= p <= 1 or not 0 <= founders <= 1_000_000 or int(founders) != founders or not 1 <= litter <= 1000
            or not 0 <= generations <= 10_000 or int(generations) != generations):
        raise ValueError(SPEC["domain"])
    soon = 0.0
    for _ in range(int(generations)):
        soon = 1 - p + p * soon ** litter
    return dict(mean=litter * p, extinction=_forever(p, litter) ** int(founders), extinct_by=min(soon, 1) ** int(founders))


def sample(r):
    return dict(p=r.random(), founders=r.randint(0, 8), litter=r.choice([2, r.randint(1, 10)]), generations=r.randint(0, 12))


def own_test():
    pairs, broods = predict(.6, 1), predict(.12, 1, litter=10)
    return [
        shows("Both kinds of family grow by a fifth per generation", pairs["mean"], "=", broods["mean"]),
        shows("Rare large broods die out more often", broods["extinction"], ">", pairs["extinction"]),
        shows("Even a growing line can end", pairs["extinction"], ">", 0),
        shows("A shrinking one always does", predict(.45, 1)["extinction"], "=", 1),
    ]


def invariants():
    def nobody(x):
        none = predict(**x | dict(founders=0))
        return none["extinct_by"], 1

    def together(x):
        more = predict(**x | dict(founders=x["founders"] + 3))
        here, three = predict(**x), predict(**x | dict(founders=3))
        return (more["extinction"] + more["extinct_by"],
                here["extinction"] * three["extinction"] + here["extinct_by"] * three["extinct_by"])

    def children(x):
        later = predict(**x | dict(founders=1, generations=x["generations"] + 1))["extinct_by"]
        brood = predict(**x | dict(founders=x["litter"]))["extinct_by"]
        return later, 1 - x["p"] + x["p"] * brood

    return [holds("Zero population is absorbing", sample, nobody),
            holds("Founders' lines end independently of each other", sample, together),
            holds("A line ends in time if its first member has no offspring or all their lines end one generation sooner", sample,
                  children)]


def _occupancy(h, n, s):
    """Allocate s continuing children uniformly to n broods of h slots, without replacement.

    Return the expected number of occupied broods, mean and variance of the number of continuing
    sibling pairs, and its covariance with the number of empty broods.
    """
    m = n * h
    empty = n * (comb(m - s, h) / comb(m, h))
    if m < 2:
        return n - empty, 0, 0, 0
    pairs = s * (s - 1) * (h - 1) / (2 * (m - 1))
    # Two distinct slot pairs can share one slot or none. Summing their indicator covariances gives
    # the variance below. Conditional on an empty brood, the same s children occupy m-h slots.
    variance = pairs * (m - h) * (m - s) * (m - s - 1) / ((m - 1) * (m - 2) * (m - 3)) if m >= 4 else 0
    covariance = empty * pairs * h / (m - h - 1) if m - h >= 2 else 0
    return n - empty, pairs, variance, covariance


def _brood_counts(broods, pairs):
    """Summaries of the parents that have grandchildren. No observed count of those parents enters here."""
    total = links = parents = active = least = most = fewest_pairs = most_pairs = 0
    independent = occupied = expected = variance = covariance = 0.
    sizes = set()
    for h, n, s in broods:
        if (not all(type(v) is int for v in (h, n, s)) or h < 0 or n < 1 or h in sizes or not 0 <= s <= n * h):
            raise ValueError("Give each brood size once, with its parent count and the number of continuing children.")
        sizes.add(h)
        total += n
        if not h:
            continue
        parents += n
        links += n * h
        active += s
        least += (s + h - 1) // h
        most += min(n, s)
        # Fewest pairs when spread evenly, most when filling one brood at a time.
        q, r = divmod(s, n)
        fewest_pairs += n * comb(q, 2) + r * q
        q, r = divmod(s, h)
        most_pairs += q * comb(h, 2) + comb(r, 2)
        independent += n * (1 - (1 - s / (n * h)) ** h)
        count, mu, var, cov = _occupancy(h, n, s)
        occupied += count
        expected += mu
        variance += var
        covariance += cov
    if not total or (parents and not 1 <= parents - active <= total - links):
        raise ValueError("The counts must include all nodes of the forest, including leaves.")
    if type(pairs) is not int or not fewest_pairs <= pairs <= most_pairs:
        raise ValueError("Supply nonempty brood counts and a consistent number of continuing sibling pairs.")
    if active:
        # For a brood with b continuing children, (b-j)(b-j-1) >= 0. Sum over occupied broods
        # and take the strongest consecutive-integer bound. Also b(b-1) <= max(h) (b-1).
        j = 1 + 2 * pairs // active
        least = max(least, -((2 * pairs - 2 * j * active) // (j * (j + 1))))
        most = min(most, active + (-2 * pairs) // max(sizes))
        if least > most:
            raise ValueError("Sibling pairs contradict the brood counts.")
    excess = pairs - expected
    adjust = excess * covariance / variance if variance else 0
    return total, parents, links, least, most, independent, occupied, excess, adjust


def _estimates(counts, training):
    """Fit the correction and remaining bias per node, using only other development forests of this kind."""
    import numpy as np

    n, _, _, low, high, independent, occupied, excess, adjust = counts
    width = high - low
    raw = occupied - adjust
    design = np.array([[(b - a) / size, delta / size, extra / size, (size - ended - base) / size]
                       for (size, _, _, a, b, _, base, extra, delta), ended in training if b > a])
    if not len(design):
        raise ValueError("No development forests of this kind.")
    x, y = design[:, :3], design[:, 3]

    features = np.array([width, adjust, excess])

    def fitted(*cols):
        slope = np.linalg.lstsq(x[:, cols], y, rcond=None)[0]
        return occupied + features[list(cols)] @ slope

    estimate, scaled, linear = fitted(0, 1), fitted(1), fitted(0, 2)
    guesses = (round(estimate), estimate, low, high, (low + high) / 2, independent, round(independent), occupied,
               round(occupied), raw, round(raw), scaled, round(scaled), fitted(0), fitted(2), linear, round(linear))
    return [n - min(high, max(low, v)) for v in guesses]


def _forests(rows):
    return {row["source"]: (_brood_counts(row["broods"], row["pairs"]), row["ended"]) for row in rows}


def _training(forests, omit=None):
    return [item for key, item in forests.items() if key != omit and not held_back(key)]


def ended_chains(broods, pairs, kind):
    """Estimate how many nodes have no grandchildren from child counts and one sibling-pair count.

    Supply (brood size, node count, children with children) for every size including zero, and the total
    number of unordered same-parent pairs of children who both have children. Use school, forum or word
    for the kind of forest used for calibration.
    """
    counts = _brood_counts(broods, pairs)
    known = _forests(row for row in table("broods")["rows"] if row["kind"] == kind)
    return _estimates(counts, _training(known))[0]


def _forest_errors(rows):
    errors = {}
    for kind in sorted({row["kind"] for row in rows}):
        forests = _forests(row for row in rows if row["kind"] == kind)
        rates = {key: ended / counts[0] for key, (counts, ended) in forests.items()}
        for key, (counts, ended) in forests.items():
            n, parents, links = counts[:3]
            guesses = _estimates(counts, _training(forests, key))
            direct = predict(parents / n, 1, links / parents, 2)["extinct_by"]
            estimates = [guesses[0] / n, direct, 1 - parents / n, usual(rates, key), *(v / n for v in guesses[1:])]
            errors[key] = [[100 * abs(guess - ended / n) for guess in estimates]]
    return errors


def evidence():
    """Reconstruct two-generation endings from counts. Preserve the earlier forecasts on published trees."""
    data, broods = table("branching"), table("broods")
    errors = _forest_errors(broods["rows"])
    direct = "one chance and mean brood size for all nodes"
    alternatives = ["the unrounded estimate", "the fewest continuing families allowed by the bounds",
                    "the most allowed", "the middle of the bounds", "independent children of each brood size",
                    "rounding the independent estimate", "filling slots at random", "rounding that allocation",
                    "adjusting only for excess sibling pairs", "rounding that adjustment", "fitting its strength alone",
                    "a rounded correction fitted to sibling pairs alone", "fitting only the distance between the bounds",
                    "fitting only the excess pair count", "fitting both without the covariance", "rounding that fit"]
    ended = {row["paper"]: row["other_without_grandchildren"] / row["other_cases"] for row in data["rows"]}
    for row in data["rows"]:
        paper, p, brood = row["paper"], row["first_spreaders"] / row["first_cases"], row["first_infected"] / row["first_spreaders"]
        original = predict(p, 1, brood, 2)["extinct_by"]
        # No sibling counts here. Keep the same forecast in every column requiring those extra measurements.
        guesses = [original, original, 1 - p, usual(ended, paper)] + [original] * len(alternatives)
        errors[paper] = [[100 * abs(guess - ended[paper]) for guess in guesses]]
    return [versus(errors, rivals=[direct, "ending in one step", "the usual share in similar sources", *alternatives],
                   unit="tree collections", error="points off the share without grandchildren",
                   source=broods["source"], locator=broods["locator"] + ". " + data["source"] + ". " + data["locator"],
                   gives="extinct_by", times=(.01,), variants={direct: {}},
                   scope="The gain needs counts from both generations, including continuing sibling pairs. Estimate the number "
                         "of lines ending within two steps, fitting the pair correction and bias by forest type. The range "
                         "covers the direct equation across sources. The original 49 papers alone remain level. Tracing and "
                         "observation cutoffs can end lines on paper.")]


def checks():
    return [
        compare("Critical branching", predict(0.5, 1)["extinction"], 1,
                method="the fixed point polynomial has a double root at one"),
        compare("Independent founders", predict(0.75, 2)["extinction"], 1 / 9,
                method="single-lineage root 1/3 squared"),
        compare("Certain tree expansion", predict(1, 1)["extinction"], 0,
                method="every node has children"),
        compare("Broods of three", predict(.5, 1, 3)["extinction"], (5 ** .5 - 1) / 2,
                method="q³ − 2q + 1 factors into (q − 1)(q² + q − 1)"),
        compare("Mean offspring", predict(.5, 1, 3)["mean"], 1.5, method="three children half of the time"),
        compare("Gone within two generations", predict(.5, 1, 2, 2)["extinct_by"], 5 / 8,
                method="no children, or two children without any"),
    ]
