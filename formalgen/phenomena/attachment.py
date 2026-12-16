"""Network formation and rewiring."""

from math import sqrt
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Network formation and rewiring",
    "native": "A new link chooses an existing node in an undirected network in proportion to degree "
              "plus an initial weight. How often the node is seen and its age can raise or lower its weight, and old links can "
              "disappear.",
    "relation": "Weightᵢ = exposure × age^(−ageing) × (degreeᵢ + offset), with exposure and age 1 for all others. "
                "Pr(node i chosen) = weightᵢ/total weight, which is (degreeᵢ + offset)/(2 edges + nodes × offset) when all are "
                "alike. Expected degree = (1 − loss) × degreeᵢ + Pr.",
    "inputs": {
        "degree": "degree of focal node",
        "edges": "undirected edge count",
        "nodes": "existing nodes",
        "offset": "nonnegative baseline weight",
        "exposure": "how often the node is seen, against the others",
        "age": "age of the node, against the others",
        "ageing": "power by which weight falls with age",
        "loss": "share of the node's links that disappear meanwhile",
    },
    "outputs": {
        "probability": "chance of receiving the new link",
        "expected_degree": "degree after one new edge in expectation",
    },
    "domain": "Simple graph with 1 to 1000000 nodes, feasible integer counts, offset up to 1000000 "
              "and positive total weight. Exposure up to 1000000, age from 0.000001 to 1000000, ageing from 0 to 10 and loss "
              "from 0 to 1. One external newcomer.",
    "example": {"degree": 2, "edges": 4, "nodes": 5, "offset": 0.5, "exposure": 1, "age": 1, "ageing": 0, "loss": 0},
    "transfers": [{
        "target": "New collaborators",
        "mapping": "Use undirected collaborations as links. One newcomer chooses their first collaborator.",
        "limit": "Equal exposure and one initial partnership. Excludes team arrivals and directed citations.",
    }],
    "sources": [
        "https://networksciencebook.com/translations/en/partials/ch-5.html",
        "https://networksciencebook.com/translations/en/partials/chapter.html",
    ],
}


def _weight(degree, offset, exposure=1, age=1, ageing=0):
    return exposure * age ** -ageing * (degree + offset)


@finite_inputs(SPEC)
def predict(degree, edges, nodes, offset, exposure=1, age=1, ageing=0, loss=0):
    if (any(int(x) != x for x in (nodes, edges, degree)) or not 1 <= nodes <= 1_000_000
            or not 0 <= degree < nodes or not 0 <= offset <= 1_000_000
            or not degree <= edges <= degree + (nodes - 1) * (nodes - 2) // 2
            or not 0 <= exposure <= 1_000_000 or not 1e-6 <= age <= 1_000_000 or not 0 <= ageing <= 10 or not 0 <= loss <= 1):
        raise ValueError(SPEC["domain"])
    weight = _weight(degree, offset, exposure, age, ageing)
    total = 2 * edges + nodes * offset + (weight - _weight(degree, offset))
    if total <= 0:
        raise ValueError(SPEC["domain"])
    p = weight / total
    return dict(probability=p, expected_degree=(1 - loss) * degree + p)


def _network(r):
    """Degrees in a random simple graph."""
    nodes = r.randint(2, 12)
    degrees = [0] * nodes
    for i in range(nodes):
        for j in range(i):
            if r.random() < .4:
                degrees[i] += 1
                degrees[j] += 1
    return degrees


def sample(r):
    degrees = _network(r)
    return dict(degree=r.choice(degrees), edges=sum(degrees) // 2, nodes=len(degrees), offset=r.uniform(.1, 3),
                exposure=r.choice([1, r.uniform(.1, 5)]), age=r.choice([1, r.uniform(.1, 10)]), ageing=r.choice([0, r.uniform(0, 2)]),
                loss=r.choice([0, r.random()]))


def own_test():
    def grown(degree, offset):
        """Expected degree of one node of a three-node path after 30 newcomers."""
        chances = {degree: 1}
        for step in range(30):
            following = {}
            for k, chance in chances.items():
                p = predict(k, 2 + step, 3 + step, offset)["probability"]
                following[k] = following.get(k, 0) + chance * (1 - p)
                following[k + 1] = following.get(k + 1, 0) + chance * p
            chances = following
        return sum(k * chance for k, chance in chances.items())

    young, old = (predict(4, 30, 20, 0, age=age, ageing=1)["probability"] for age in (1, 5))
    return [
        shows("Twice the links draw twice the newcomers", predict(8, 30, 20, 0)["probability"], "=",
              2 * predict(4, 30, 20, 0)["probability"]),
        shows("At equal degree and exposure an older node can draw fewer", old, "<", young),
        shows("A lead of one link grows when newcomers follow links", grown(2, 0) - grown(1, 0), ">", 2),
        shows("It stays one link when every node is equally likely", grown(2, 1_000_000) - grown(1, 1_000_000), "<", 1.001),
    ]


def invariants():
    def ends(degrees):
        edges = sum(degrees) // 2
        after = sum(predict(k, edges, len(degrees), .5)["expected_degree"] for k in degrees)
        # The newcomer holds the other end of the new link.
        return after + 1, 2 * (edges + 1)

    def odds(x):
        once, twice = (predict(**x | dict(exposure=times * x["exposure"]))["probability"] for times in (1, 2))
        return twice * (1 - once), 2 * once * (1 - twice)

    def older(x):
        # Doubling the age divides the odds by two to the power of ageing.
        once, twice = (predict(**x | dict(age=times * x["age"]))["probability"] for times in (1, 2))
        return once * (1 - twice), 2 ** x["ageing"] * twice * (1 - once)

    return [holds("Sum of degrees equals twice the edge count", _network, ends),
            holds("A node seen twice as often has twice the odds", sample, odds),
            holds("Age divides the odds by the same factor at every degree", sample, older)]


def evidence():
    """Growing networks with dated links. Where do new links land, by the degree their target already has?"""
    errors, data = {}, table("attachment")
    split = {row["network"]: {(low, high): hits / sum(c[2] for c in row["classes"]) for low, high, hits, _ in row["classes"]}
             for row in data["rows"]}
    for row in data["rows"]:
        network = row["network"]
        seen = list(split[network].values())
        guesses = ([waiting * _weight(sqrt(low * high), 0) for low, high, _, waiting in row["classes"]],
                   [waiting for *_, waiting in row["classes"]],
                   [usual({other: shares.get(degrees, 0) for other, shares in split.items()}, network, mean)
                    for degrees in split[network]])
        # Half the summed difference between two sets of shares is the share that landed elsewhere.
        errors[network] = [[50 * sum(abs(g / sum(guess) - s) for g, s in zip(guess, seen)) for guess in guesses]]
    return [versus(errors, rivals=["every node being equally likely", "the usual split over degrees elsewhere"],
                   unit="growing networks", error="% of new links off",
                   source=data["source"], locator=data["locator"],
                   scope="Links to nodes that already have some, with weight in proportion to degree and nothing fitted. A third "
                         "of the networks are Wikipedia talk pages. Popular nodes may also be better nodes, which this cannot "
                         "tell apart.")]


def checks():
    return [
        compare("Center of a star", predict(3, 3, 4, 0)["probability"], 0.5,
                method="center owns three of six edge ends"),
        compare("Uniform start", predict(0, 0, 4, 1)["probability"], 0.25,
                method="four equally weighted isolated nodes"),
        compare("New collaborator", predict(2, 2, 4, 0)["expected_degree"], 2.5,
                method="central collaborator is an endpoint of both existing partnerships"),
        compare("Seen three times as often", predict(1, 1, 2, 0, exposure=3)["probability"], 3 / 4,
                method="two nodes of one link with weights three and one"),
        compare("Lost links", predict(2, 2, 4, 0, loss=.5)["expected_degree"], 1.5,
                method="one of two links left, plus half a new one"),
    ]
