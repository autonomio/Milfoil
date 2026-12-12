"""Aggregation and fragmentation."""

from math import comb

from . import compare, finite_inputs


SPEC = {
    "title": "Aggregation and fragmentation",
    "native": "Single units join in pairs and pairs split. Compute the instantaneous rates of both counts.",
    "relation": "Join rate = k n(n−1)/2. Split rate = b d. Each net pair formed removes two singles.",
    "inputs": {
        "singles": "count",
        "pairs": "count",
        "join": "1/s per unordered pair of singles",
        "split": "1/s per existing pair",
    },
    "outputs": {
        "singles_rate": "expected singles per second signed",
        "pairs_rate": "expected pairs per second signed",
        "units": "conserved building blocks",
    },
    "domain": "Integer counts between 0 and 1000000, nonnegative rates. Well mixed, only singles and "
              "pairs. Instantaneous conditional rates.",
    "example": {"singles": 4, "pairs": 2, "join": 0.5, "split": 1},
    "transfers": [{
        "target": "Formation and breakup of two-person teams",
        "mapping": "Singles form teams at the given per-pair rate. Each existing team can disband.",
        "limit": "All pairs equally eligible. No larger teams or arrivals. Rates describe a "
                 "hypothetical random matching model.",
    }],
    "sources": [
        "https://www.sciencedirect.com/science/article/pii/S0167278906003022",
    ],
}


@finite_inputs(SPEC)
def predict(singles, pairs, join, split):
    if min(join, split) < 0 or any(int(n) != n or not 0 <= n <= 1_000_000 for n in (singles, pairs)):
        raise ValueError(SPEC["domain"])
    net = join * comb(int(singles), 2) - split * pairs
    return dict(singles_rate=-2 * net, pairs_rate=net, units=singles + 2 * pairs)


def checks():
    return [
        compare("Three possible pairings", predict(3, 0, 1, 0)["pairs_rate"], 3,
                method="enumerate AB, AC and BC"),
        compare("No self-pairing", predict(1, 2, 1, 0.5)["singles_rate"], 2,
                method="one pair splits per second in expectation"),
        compare("Balanced team flows", predict(4, 3, 0.5, 1)["pairs_rate"], 0,
                method="three expected formations and three expected breakups per second"),
    ]
