"""Irreversible threshold adoption on a ring lattice."""

from itertools import combinations

from . import compare


SPEC = {
    "title": "Network cascades",
    "native": "Each person has r neighbors on each side of a ring. Initial adopters start at node 0.",
    "relation": "In each round, a person adopts permanently if the fraction of neighbors already "
                "active at the start of the round meets or exceeds the threshold.",
    "inputs": {"nodes": "people", "radius": "neighbors per side (r)", "seeds": "initial adopters",
               "spacing": "steps between successive seeds", "threshold": "active neighbor fraction"},
    "outputs": {"active": "final adopter count including seeds", "rounds": "rounds with new adopters"},
    "domain": "Integer counts with 3 <= nodes <= 1024, 1 <= radius < nodes/2, 0 <= seeds <= nodes, "
              "1 <= spacing < nodes and (seeds - 1) * spacing < nodes. Threshold in (0, 1].",
    "example": {"nodes": 24, "radius": 2, "seeds": 2, "spacing": 1, "threshold": 0.5},
    "transfers": [
        {"target": "Network service failures",
         "mapping": "Adoption means failure. If a node requires k live peers, set the failure "
                    "threshold to (2r - k + 1)/(2r). The surviving nodes form the k-core after seed removal.",
         "limit": "Model only. Identical local support requirements, 1 <= k <= 2r, no repair or rerouting."},
    ],
    "sources": ["https://doi.org/10.1073/pnas.082090499", "https://doi.org/10.1103/PhysRevE.99.022311"],
}


def predict(nodes, radius, seeds, spacing, threshold):
    counts = nodes, radius, seeds, spacing
    if not (3 <= nodes <= 1024 and 1 <= radius < nodes / 2 and 0 <= seeds <= nodes
            and 1 <= spacing < nodes and (seeds - 1) * spacing < nodes and 0 < threshold <= 1
            and all(int(x) == x for x in counts)):
        raise ValueError(SPEC["domain"])
    nodes, radius, seeds, spacing = map(int, counts)
    frontier = list(range(0, seeds * spacing, spacing))
    active = set(frontier)
    exposure = [0] * nodes
    rounds = 0
    while frontier:
        # Count each new adopter once. Newly eligible neighbors act only in the next round.
        following = []
        for i in frontier:
            for j in range(i - radius, i + radius + 1):
                peer = j % nodes
                if peer in active:
                    continue
                exposure[peer] += 1
                if exposure[peer] / (2 * radius) >= threshold:
                    active.add(peer)
                    following.append(peer)
        frontier = following
        if frontier:
            rounds += 1
    return {"active": len(active), "rounds": rounds}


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
