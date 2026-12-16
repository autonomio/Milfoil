"""Irreversible threshold adoption on a ring lattice."""

from itertools import combinations

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "rule",
    "title": "Network cascades",
    "native": "Each person has r neighbors on each side of a ring, and can know one more person far away on each side. "
              "Initial adopters start at node 0.",
    "relation": "In each round, a person adopts permanently if the fraction of neighbors already "
                "active at the start of the round meets or exceeds the threshold.",
    "inputs": {"nodes": "people", "radius": "neighbors per side (r)", "seeds": "initial adopters",
               "spacing": "steps between successive seeds", "threshold": "active neighbor fraction",
               "far": "steps to one extra neighbor on each side, 0 for none"},
    "outputs": {"active": "final adopter count including seeds", "rounds": "rounds with new adopters"},
    "domain": "Integer counts with 3 <= nodes <= 1024, 1 <= radius < nodes/2, 0 <= seeds <= nodes, "
              "1 <= spacing < nodes and (seeds - 1) * spacing < nodes. Threshold in (0, 1]. Far is 0 or an integer with "
              "radius < far < nodes/2.",
    "example": {"nodes": 24, "radius": 2, "seeds": 2, "spacing": 1, "threshold": 0.5, "far": 0},
    "transfers": [
        {"target": "Network service failures",
         "mapping": "Adoption means failure. If a node requires k live peers, set the failure "
                    "threshold to (2r - k + 1)/(2r). The surviving nodes form the k-core after seed removal.",
         "limit": "Model only. Identical local support requirements, 1 <= k <= 2r, no repair or rerouting."},
        {"target": "Policies spreading between states",
         "mapping": "Adoption means passing the law. Neighbors are the states that share a border.",
         "limit": "Neighboring states are also alike, so moving together does not prove that one follows the other."},
    ],
    "sources": ["https://doi.org/10.1073/pnas.082090499", "https://doi.org/10.1103/PhysRevE.99.022311"],
}


def _ready(active, neighbors, threshold):
    """Whether enough neighbors are active."""
    return active / neighbors >= threshold


@finite_inputs(SPEC)
def predict(nodes, radius, seeds, spacing, threshold, far=0):
    counts = nodes, radius, seeds, spacing, far
    if not (3 <= nodes <= 1024 and 1 <= radius < nodes / 2 and 0 <= seeds <= nodes
            and 1 <= spacing < nodes and (seeds - 1) * spacing < nodes and 0 < threshold <= 1
            and (far == 0 or radius < far < nodes / 2) and all(int(x) == x for x in counts)):
        raise ValueError(SPEC["domain"])
    nodes, radius, seeds, spacing, far = map(int, counts)
    near = [step for step in range(-radius, radius + 1) if step] + [-far, far] * bool(far)
    frontier = list(range(0, seeds * spacing, spacing))
    active = set(frontier)
    exposure = [0] * nodes
    rounds = 0
    while frontier:
        # Count each new adopter once. Newly eligible neighbors act only in the next round.
        following = []
        for i in frontier:
            for step in near:
                peer = (i + step) % nodes
                if peer in active:
                    continue
                exposure[peer] += 1
                if _ready(exposure[peer], len(near), threshold):
                    active.add(peer)
                    following.append(peer)
        frontier = following
        if frontier:
            rounds += 1
    return {"active": len(active), "rounds": rounds}


def sample(r):
    nodes = r.randint(5, 40)
    radius = r.randint(1, min(4, (nodes - 1) // 2))
    seeds = r.randint(1, 6)
    spacing = r.randint(1, max(1, (nodes - 1) // seeds))
    far = [0, *range(radius + 1, (nodes + 1) // 2)]
    return dict(nodes=nodes, radius=radius, seeds=min(seeds, nodes), spacing=spacing, threshold=r.uniform(.05, 1), far=r.choice(far))


def own_test():
    def spread(spacing, threshold, seeds=2, far=0):
        return predict(48, 2, seeds, spacing, threshold, far)

    clustered, scattered = spread(1, .5), spread(24, .5)
    return [
        shows("Two neighboring seeds carry everyone when half the neighbors must agree", clustered["active"], "=", 48),
        shows("The same two seeds far apart carry no one else", scattered["active"], "=", 2),
        shows("When one neighbor is enough, seeds far apart finish sooner", spread(24, .25)["rounds"], "<", spread(1, .25)["rounds"]),
        shows("Long ties speed up what one neighbor can pass on", spread(1, .15, far=20)["rounds"], "<", spread(1, .15)["rounds"]),
        shows("They can stop what needs several", spread(1, .5, far=20)["active"], "<", clustered["active"]),
    ]


def invariants():
    def kept(x):
        return min(x["seeds"], predict(**x)["active"]), x["seeds"]

    def seeded(x):
        x = x | dict(spacing=1, seeds=min(x["seeds"], x["nodes"] - 1))
        fewer, more = (predict(**x | dict(seeds=n))["active"] for n in (x["seeds"], x["seeds"] + 1))
        return max(fewer, more), more

    def eased(x):
        strict, easy = (predict(**x | dict(threshold=t))["active"] for t in (x["threshold"], x["threshold"] / 2))
        return max(strict, easy), easy

    def one(x):
        ties = 2 * x["radius"] + 2 * bool(x["far"])
        return predict(**x | dict(threshold=.9 / ties))["active"], x["nodes"]

    return [holds("Active count cannot decrease", sample, kept),
            holds("One more seed never shrinks the reach", sample, seeded),
            holds("Asking for half as many neighbors never shrinks the reach", sample, eased),
            holds("If one neighbor is enough everyone is reached", sample, one)]


def evidence():
    """State laws. When half of the adopters are in, which states come next?"""
    errors, data = {}, table("cascade")
    borders = {row["state"]: row["neighbours"].split() for row in table("borders")["rows"]}
    laws = {row["policy"]: (set(row["early"].split()), set(row["next"].split())) for row in data["rows"]}
    often = {s: sum(s in early for law, (early, _) in laws.items() if not held_back(law)) for s in borders}
    for law, (early, following) in laws.items():
        left = [s for s in borders if s not in early]
        ready = [s for s in left if _ready(sum(n in early for n in borders[s]), len(borders[s]), .5)] or left
        # As many states as the rule picks, taken from those that were early most often with other laws.
        usual = sorted(left, key=lambda s: -often[s])[:len(ready)]
        errors[law] = [100 - 100 * sum(s in following for s in guess) / len(guess) for guess in (ready, usual)]
    return [versus(errors, rival="states that are usually early", unit="state laws", error="% of picks that were not next",
                   source=data["source"], locator=data["locator"],
                   scope="The rule picks states where at least half of the neighbors have the law. All laws share one map, and "
                         "neighbors are alike in other ways too.")]


def checks():
    def distance(i, j):
        gap = abs(i - j)
        return min(gap, 8 - gap)

    # One active neighbor suffices. The last arrival is at the most distant node.
    wave = predict(31, 4, 1, 1, 1 / 8)
    cases = [compare("Last adoption round", wave["rounds"], 4, atol=0,
                     method="15 ring steps to the farthest node at 4 steps per round")]
    # Enumerate feasible survivor sets on an eight-node ring after failures at 0, 2 and 4.
    for radius, k in ((1, 1), (2, 2), (2, 3)):
        failures = predict(8, radius, 3, 2, (2 * radius - k + 1) / (2 * radius))["active"]
        largest = 0
        for size in range(1, 6):
            for group in combinations((1, 3, 5, 6, 7), size):
                if all(sum(0 < distance(i, j) <= radius for j in group) >= k for i in group):
                    largest = size
        cases.append(compare(f"Surviving nodes at r={radius}, k={k}", 8 - failures, largest,
                             method="largest subset meeting every live peer requirement", atol=0))
    return cases
