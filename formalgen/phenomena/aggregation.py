"""Aggregation and fragmentation."""

from math import comb, exp, fsum, lgamma, log

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Aggregation and fragmentation",
    "native": "Single units join each other or a group, and members leave groups. Compute the instantaneous rates and the "
              "counts by size that settle.",
    "relation": "Pairs form at k n(n−1)/2 and split at b d. A single joins a group at k/2 per group, and each member leaves "
                "at b/2. Settled counts of size m then follow λᵐ/m! with λ = k × singles / b.",
    "inputs": {
        "singles": "count",
        "pairs": "count",
        "join": "1/s per unordered pair of singles",
        "split": "1/s per existing pair",
        "largest": "units in the largest group allowed",
    },
    "outputs": {
        "singles_rate": "expected singles per second signed",
        "pairs_rate": "expected pairs per second signed",
        "triples_rate": "expected triples per second",
        "units": "conserved building blocks",
        "settled_singles": "expected count once joining and leaving balance",
        "settled_pairs": "expected count once joining and leaving balance",
        "settled_groups": "expected count of all sizes, singles included",
    },
    "domain": "Integer counts between 0 and 1000000, nonnegative rates, largest group an integer from 2 to 100. Well "
              "mixed. Rates are conditional on the counts, and settled counts are those of a large crowd.",
    "example": {"singles": 4, "pairs": 2, "join": 0.5, "split": 1, "largest": 2},
    "transfers": [{
        "target": "Formation and breakup of two-person teams",
        "mapping": "Singles form teams at the given per-pair rate. Each existing team can disband.",
        "limit": "All pairs equally eligible. No larger teams or arrivals. Rates describe a "
                 "hypothetical random matching model.",
    }, {
        "target": "Households by size",
        "mapping": "With size-specific joining factors fixed, changing λ by a factor r multiplies the weight of size m "
                   "by r to the power m. Start from an earlier survey and choose r to match the new mean size.",
        "limit": "One earlier distribution and the current mean are required. The last class, six or more, counts as "
                 "6.5 people. This estimates a distribution, not the reasons for moving.",
    }],
    "sources": [
        "https://www.sciencedirect.com/science/article/pii/S0167278906003022",
    ],
}


def _sizes(x, largest):
    """Counts of groups of 1, 2, … units per single unit, once joining and leaving balance."""
    return [exp(m * log(x) - lgamma(m + 2)) if x else float(not m) for m in range(int(largest))]


def _settle(units, join, split, largest):
    """Find λ where the groups of every size hold all units, as a root in its logarithm."""
    target = log(units * join / split)
    low, high = target - units * join / split, target
    for _ in range(200):
        middle = (low + high) / 2
        steps = [m * middle - lgamma(m + 1) for m in range(int(largest))]
        top = max(steps)
        low, high = (low, middle) if middle + top + log(fsum(exp(s - top) for s in steps)) > target else (middle, high)
    return exp((low + high) / 2)


@finite_inputs(SPEC)
def predict(singles, pairs, join, split, largest=2):
    if min(join, split) < 0 or any(int(n) != n or not 0 <= n <= 1_000_000 for n in (singles, pairs)) or not (
            2 <= largest <= 100 and int(largest) == largest):
        raise ValueError(SPEC["domain"])
    net = join * comb(int(singles), 2) - split * pairs
    grown = join / 2 * singles * pairs if largest > 2 else 0
    units = singles + 2 * pairs
    if not units * join or not split:
        # Nothing joins, nothing leaves, or both. Only the last keeps the counts as they are.
        alone, twos, groups = ((singles, pairs, singles + pairs) if not join and not split else
                               (units, 0, units) if split or not units else (0, units / 2 * (largest == 2), units / largest))
    else:
        x = _settle(units, join, split, largest)
        alone = x * split / join
        sizes = _sizes(x, largest)
        twos, groups = alone * sizes[1], alone * fsum(sizes)
    return dict(singles_rate=-2 * net - grown, pairs_rate=net - grown, triples_rate=grown, units=units,
                settled_singles=alone, settled_pairs=twos, settled_groups=groups)


def sample(r):
    return dict(singles=r.randint(0, 60), pairs=r.randint(0, 40), join=r.uniform(.01, 2), split=r.uniform(.05, 5),
                largest=r.choice([2, r.randint(3, 40)]))


def own_test():
    calm, busy = (predict(4, 2, .5, split, largest=20) for split in (1, 3))
    return [
        shows("The units stay the same", calm["units"], "=", busy["units"]),
        shows("Faster breakup leaves more of them alone", busy["settled_singles"], ">", calm["settled_singles"]),
        shows("And in more, smaller groups", busy["settled_groups"], ">", calm["settled_groups"]),
    ]


def invariants():
    def units(x):
        y = predict(**x)
        return y["singles_rate"] + 2 * y["pairs_rate"] + 3 * y["triples_rate"], 0

    def steady(x):
        y = predict(**x)
        return x["join"] * y["settled_singles"] ** 2 / 2, x["split"] * y["settled_pairs"]

    return [holds("Units in singles, pairs and triples fixed", sample, units),
            holds("Once settled, as many pairs form as split", sample, steady)]


_PEOPLE = (1, 2, 3, 4, 5, 6.5)


def _shares(counts):
    total = sum(counts)
    return [c / total for c in counts]


def _adjust(prior, average):
    """The ratio of two settled distributions cancels each size's fixed propensity and factorial."""
    low, high = -10., 10.
    for _ in range(50):
        shift = (low + high) / 2
        share = _shares([p * exp(shift * m) for p, m in zip(prior, _PEOPLE, strict=True)])
        if sum(m * p for m, p in zip(_PEOPLE, share)) < average:
            low = shift
        else:
            high = shift
    return share


def evidence():
    """Estimate the latest distribution from one earlier survey and the latest mean. Try every available earlier year."""
    errors, data = {}, table("aggregation")
    centered = [m - sum(_PEOPLE) / len(_PEOPLE) for m in _PEOPLE]
    for row in data["rows"]:
        alike = sorted((other for other in data["rows"] if other is not row and not held_back(other["country"])),
                       key=lambda other: abs(other["average"] - row["average"]))
        low, high = 1e-9, 50.
        for _ in range(80):
            x = (low + high) / 2
            sizes = _sizes(x, 100)
            average = sum(m * c for m, c in enumerate(sizes, 1)) / sum(sizes)
            low, high = (low, x) if average > row["average"] else (x, high)
        more = 1 - 1 / row["average"]
        found = _shares(row["shares"])

        def miss(share):
            return 50 * sum(abs(g - s) for g, s in zip(share[:5] + [sum(share[5:])], found))

        nearest = [_shares(other["shares"]) for other in alike[:3]]
        fixed = [miss(_shares(sizes)), miss(_shares([more ** m for m in range(400)])), miss(nearest[0]),
                 miss([sum(part) / len(nearest) for part in zip(*nearest)])]
        cases = []
        for _, *counts in row["earlier"]:
            prior = _shares(counts)
            gap = row["average"] - sum(m * p for m, p in zip(_PEOPLE, prior))
            slope = gap / sum(x * x for x in centered)
            linear = _shares([max(0, p + slope * x) for p, x in zip(prior, centered)])
            cases.append([miss(_adjust(prior, row["average"])), *fixed, miss(prior), miss(linear)])
        # Without a previous survey every history-based method falls back to the original equilibrium.
        errors[row["country"]] = cases or [[fixed[0], *fixed, fixed[0], fixed[0]]]
    return [versus(errors, rivals=["the same joining rule for all sizes", "the same chance of one more member at every size",
                                   "the country with the nearest average", "the three nearest averages",
                                   "the earlier shares unchanged", "a linear adjustment to the earlier shares"],
                   unit="countries", error="% of households off", source=data["source"], locator=data["locator"],
                   scope="Estimate sizes 1 to 6+ from the latest mean and one earlier distribution, weighting each country "
                         "equally across all earlier surveys. Count 6+ as 6.5. The gain does not hold reliably for the "
                         "most recent survey alone. The comparison cannot identify how households formed.")]


def checks():
    return [
        compare("Three possible pairings", predict(3, 0, 1, 0)["pairs_rate"], 3,
                method="enumerate AB, AC and BC"),
        compare("No self-pairing", predict(1, 2, 1, 0.5)["singles_rate"], 2,
                method="one pair splits per second in expectation"),
        compare("Balanced team flows", predict(4, 3, 0.5, 1)["pairs_rate"], 0,
                method="three expected formations and three expected breakups per second"),
        compare("Members of all groups", predict(4, 3, 1, 1)["units"], 10, method="four singles and three pairs"),
        compare("Settled pairs only", predict(12, 0, 1, 1)["settled_singles"], 3,
                method="three singles and nine paired units balance, 3²/2 = 4.5"),
        compare("Groups once settled", predict(12, 0, 1, 1)["settled_groups"], 7.5, method="three singles and four and a half pairs"),
        compare("Settled groups of any size", predict(10, 0, 0.1, 1, largest=100)["settled_singles"], 5.671432904097838,
                method="ten times the omega constant, the root of x eˣ = 1"),
    ]
