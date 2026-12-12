"""Branching and extinction."""

from . import compare


SPEC = {
    "title": "Branching and extinction",
    "native": "Each individual independently has two offspring with probability p, otherwise none.",
    "relation": "Extinction solves q = 1 − p + pq² using the smallest root in [0,1]. Independent "
                "founders have extinction probability qⁿ.",
    "inputs": {"p": "probability of two offspring", "founders": "initial lineages"},
    "outputs": {"mean": "expected offspring per individual", "extinction": "probability of eventual extinction"},
    "domain": "0 ≤ p ≤ 1 and integer founders from 1 to 1000000. Independent generations with no "
              "shared resource limit.",
    "example": {"p": 0.6, "founders": 2},
    "transfers": [{
        "target": "Binary search tree expansion",
        "mapping": "A node expands to two new nodes with probability p, otherwise the branch stops.",
        "limit": "Unbounded random exploration with no repeated states or forced depth cutoff. Not a "
                 "complexity bound.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/14-15j-networks-spring-2018/3c4dd8f345d41e28fb246ee18fcb4ba5_MIT14_15JS18_lec21.pdf#page=12",
    ],
}


def predict(p, founders):
    if not 0 <= p <= 1 or not 1 <= founders <= 1_000_000 or int(founders) != founders:
        raise ValueError(SPEC["domain"])
    q = 1 if p <= 0.5 else (1 - p) / p
    return dict(mean=2 * p, extinction=q**int(founders))


def checks():
    return [
        compare("Critical branching", predict(0.5, 1)["extinction"], 1,
                method="the fixed point polynomial has a double root at one"),
        compare("Independent founders", predict(0.75, 2)["extinction"], 1 / 9,
                method="single-lineage root 1/3 squared"),
        compare("Certain tree expansion", predict(1, 1)["extinction"], 0,
                method="every node has children"),
    ]
