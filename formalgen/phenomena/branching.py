"""Branching and extinction."""

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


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


def evidence():
    """Published outbreaks. How many cases infect anyone, and how many, forecasts how many have no one two steps on."""
    errors, data = {}, table("branching")
    ended = {row["paper"]: row["other_without_grandchildren"] / row["other_cases"] for row in data["rows"]}
    for row in data["rows"]:
        paper, p, brood = row["paper"], row["first_spreaders"] / row["first_cases"], row["first_infected"] / row["first_spreaders"]
        errors[paper] = [[100 * abs(guess - ended[paper])
                          for guess in (predict(p, 1, brood, 2)["extinct_by"], 1 - p, usual(ended, paper))]]
    return [versus(errors, rivals=["chains that end only at their first case", "the usual share in other papers"],
                   unit="outbreak papers", error="points off the share of ended chains", source=data["source"],
                   locator=data["locator"], gives="extinct_by", times=(.01,),
                   scope="Cases without anyone infected two steps on, in the half of each paper not used for the numbers. A "
                         "random spread with the same mean does worse than all of these. Tracing stops at some point, which ends "
                         "chains on paper, and outbreaks of one case are never published.")]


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
