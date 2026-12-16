"""Connectivity and percolation."""

from math import exp, log
from statistics import mean

from .. import numerics
from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Connectivity and percolation",
    "native": "Equal-length parallel paths connect two terminals through independently open bonds. In a very large random "
              "network with the same bonds, one connected piece suddenly spans a share of all nodes.",
    "relation": "P(connection) = 1 − (1 − p^length)^paths. The largest piece holds a share S = 1 − exp(−p × links × S) of the "
                "nodes, which is zero until p × links passes 1.",
    "inputs": {"p": "probability each edge is open", "length": "edges per path", "paths": "edge-disjoint paths",
               "links": "mean links per node in the large network, 0 for none"},
    "outputs": {"connected": "probability of at least one open path", "largest": "share of the large network in one piece"},
    "domain": "0 ≤ p ≤ 1, integer path counts and lengths from 1 to 1000000 and links from 0 to 1000000. No other connections "
              "or shared edges. The large network links nodes at random.",
    "example": {"p": 0.5, "length": 2, "paths": 2, "links": 4},
    "transfers": [{
        "target": "Redundant transport links",
        "mapping": "Treat each path as a delivery route and an open bond as a usable link.",
        "limit": "Independent link availability. No common disruptions, load limits or congestion. A "
                 "finite network has no sharp infinite-size threshold.",
    }, {
        "target": "How much of a network hangs together",
        "mapping": "Links is the mean number of ties per node. The largest piece is what a message could reach.",
        "limit": "Ties placed at random. Hubs and tight groups shift the threshold.",
    }],
    "sources": [
        "https://users.cms.caltech.edu/~schulman/Courses/18cs150/lec5.pdf#page=1",
        "https://networksciencebook.com/translations/en/partials/chapter.html",
        "https://networksciencebook.com/translations/en/partials/ch-3.html",
    ],
}


def _largest(links):
    """Share S of a large random network in one piece, from S = 1 − exp(−links × S)."""
    if links <= 1:
        return 0
    share = 1.0
    for _ in range(200):
        # Newton's steps fall to the root from above and never pass it.
        rest = exp(-links * share)
        step = (share - 1 + rest) / (1 - links * rest)
        share -= step
        if step < 1e-15:
            break
    return share


def validate(p, length, paths, links=0):
    if (not 0 <= p <= 1 or any(int(v) != v or not 1 <= v <= 1_000_000 for v in (length, paths))
            or not 0 <= links <= 1_000_000):
        raise ValueError(SPEC["domain"])


@finite_inputs(SPEC)
def predict(p, length, paths, links=0):
    validate(p, length, paths, links)
    single = p ** length
    return dict(connected=1 if single == 1 else numerics.any_success(single, paths), largest=_largest(p * links))


def sample(r):
    return dict(p=r.random(), length=r.randint(1, 8), paths=r.randint(1, 300), links=r.choice([0, r.uniform(0, 6)]))


def own_test():
    # Twice as many paths for every further step, so p = 1/2 is the edge in the limit.
    below, above = ([predict(p, n, 2 ** n)["connected"] for n in (4, 16)] for p in (.45, .55))
    pieces = [predict(p, 1, 1, 2)["largest"] for p in (.45, .55, .75)]
    return [
        shows("Just below the edge a larger network connects less often", below[1], "<", below[0]),
        shows("Just above it, more often", above[1], ">", above[0]),
        shows("With less than one open link per node no large piece forms", pieces[0], "=", 0),
        shows("With slightly more one does", pieces[1], ">", .1),
        shows("It then grows much faster than the links", pieces[2] / pieces[1], ">", 2),
    ]


def invariants():
    def groups(x):
        first, rest, all_ = (predict(**x | dict(paths=n))["connected"] for n in (x["paths"], 40, x["paths"] + 40))
        return 1 - all_, (1 - first) * (1 - rest)

    def longer(x):
        one = [predict(**x | dict(paths=1, length=n))["connected"] for n in (x["length"], 3, x["length"] + 3)]
        return one[2], one[0] * one[1]

    def thinned(x):
        return predict(**x | dict(p=x["p"] / 2))["largest"], predict(**x | dict(links=x["links"] / 2))["largest"]

    def balanced(x):
        share = predict(**x)["largest"]
        return share, 1 - exp(-x["p"] * x["links"] * share)

    return [holds("Groups of paths can be combined in any order", sample, groups),
            holds("A longer path multiplies the chances of its parts", sample, longer),
            holds("Closing half of all links equals having half as many", sample, thinned),
            holds("A node is outside the largest piece only if all its links lead outside", sample, balanced)]


def evidence():
    """Real networks. The mean number of links per node forecasts the share of nodes that hang together."""
    errors, data = {}, table("percolation")
    share = {row["collection"]: mean(seen for _, seen in row["networks"]) for row in data["rows"]}
    for row in data["rows"]:
        # With links at random, a node has at least one with chance 1 - exp(-links).
        errors[row["collection"]] = [[100 * abs(guess - seen) for guess in (
            predict(1, 1, 1, links)["largest"], 1, 1 - exp(-links), usual(share, row["collection"]))] for links, seen in row["networks"]]
    return [versus(errors, rivals=["every network hanging together", "all nodes with a link hanging together",
                                   "the usual share elsewhere"], unit="network collections",
                   error="points off the largest piece", source=data["source"], locator=data["locator"],
                   gives="largest", times=(.01,),
                   scope="Undirected networks with one kind of node, nothing fitted. Links are taken as random, which real "
                         "networks are not. Unconnected nodes are often dropped before publication.")]


def checks():
    return [
        compare("Two-by-two diamond", predict(0.5, 2, 2)["connected"], 7 / 16,
                method="seven of sixteen bond configurations connect the endpoints"),
        compare("Three links in series", predict(0.5, 3, 1)["connected"], 0.125,
                method="only one of eight configurations works"),
        compare("Redundant routes", predict(0.75, 1, 2)["connected"], 0.9375,
                method="both routes down in one of sixteen equiprobable outcomes"),
        compare("Half of a random network in one piece", predict(1, 1, 1, 2 * log(2))["largest"], .5,
                method="half the nodes are outside exactly when links × ½ = ln 2"),
    ]
