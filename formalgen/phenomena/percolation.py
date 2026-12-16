"""Connectivity and percolation."""

from .. import numerics
from . import compare, finite_inputs


SPEC = {
    "title": "Connectivity and percolation",
    "native": "Equal-length parallel paths connect two terminals through independently open bonds.",
    "relation": "P(connection) = 1 − (1 − p^length)^paths.",
    "inputs": {"p": "probability each edge is open", "length": "edges per path", "paths": "edge-disjoint paths"},
    "outputs": {"connected": "probability of at least one open path"},
    "domain": "0 ≤ p ≤ 1 and integer path counts and lengths from 1 to 1000000. No other connections "
              "or shared edges.",
    "example": {"p": 0.5, "length": 2, "paths": 2},
    "transfers": [{
        "target": "Redundant transport links",
        "mapping": "Treat each path as a delivery route and an open bond as a usable link.",
        "limit": "Independent link availability. No common disruptions, load limits or congestion. A "
                 "finite network has no sharp infinite-size threshold.",
    }],
    "sources": [
        "https://users.cms.caltech.edu/~schulman/Courses/18cs150/lec5.pdf#page=1",
        "https://networksciencebook.com/translations/en/partials/chapter.html",
    ],
}


def validate(p, length, paths):
    if not 0 <= p <= 1 or any(int(v) != v or not 1 <= v <= 1_000_000 for v in (length, paths)):
        raise ValueError(SPEC["domain"])


@finite_inputs(SPEC)
def predict(p, length, paths):
    validate(p, length, paths)
    single = p ** length
    return dict(connected=1 if single == 1 else numerics.any_success(single, paths))


def checks():
    return [
        compare("Two-by-two diamond", predict(0.5, 2, 2)["connected"], 7 / 16,
                method="seven of sixteen bond configurations connect the endpoints"),
        compare("Three links in series", predict(0.5, 3, 1)["connected"], 0.125,
                method="only one of eight configurations works"),
        compare("Redundant routes", predict(0.75, 1, 2)["connected"], 0.9375,
                method="both routes down in one of sixteen equiprobable outcomes"),
    ]
