"""Network formation and rewiring."""

from . import compare, finite_inputs


SPEC = {
    "title": "Network formation and rewiring",
    "native": "A new link chooses an existing node in an undirected network in proportion to degree "
              "plus an initial weight.",
    "relation": "Pr(node i chosen) = (degreeᵢ + offset)/(2 edges + nodes × offset).",
    "inputs": {
        "degree": "degree of focal node",
        "edges": "undirected edge count",
        "nodes": "existing nodes",
        "offset": "nonnegative baseline weight",
    },
    "outputs": {
        "probability": "chance of receiving the new link",
        "expected_degree": "degree after one new edge in expectation",
    },
    "domain": "Simple graph with 1 to 1000000 nodes, feasible integer counts, offset up to 1000000 "
              "and positive total weight. One external newcomer.",
    "example": {"degree": 2, "edges": 4, "nodes": 5, "offset": 0.5},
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


@finite_inputs(SPEC)
def predict(degree, edges, nodes, offset):
    if (any(int(x) != x for x in (nodes, edges, degree)) or not 1 <= nodes <= 1_000_000
            or not 0 <= degree < nodes or not 0 <= offset <= 1_000_000
            or not degree <= edges <= degree + (nodes - 1) * (nodes - 2) // 2):
        raise ValueError(SPEC["domain"])
    total = 2 * edges + nodes * offset
    if total <= 0:
        raise ValueError(SPEC["domain"])
    p = (degree + offset) / total
    return dict(probability=p, expected_degree=degree + p)


def checks():
    return [
        compare("Center of a star", predict(3, 3, 4, 0)["probability"], 0.5,
                method="center owns three of six edge ends"),
        compare("Uniform start", predict(0, 0, 4, 1)["probability"], 0.25,
                method="four equally weighted isolated nodes"),
        compare("New collaborator", predict(2, 2, 4, 0)["expected_degree"], 2.5,
                method="central collaborator is an endpoint of both existing partnerships"),
    ]
