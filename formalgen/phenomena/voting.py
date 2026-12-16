"""Collective choice and institutional rules."""

from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "rule",
    "title": "Collective choice and institutional rules",
    "native": "Compare plurality, Borda and pairwise majority voting on identical complete rankings of three alternatives.",
    "relation": "Each ranking gives 1 to first place under plurality and 2,1,0 points in order under "
                "Borda. Add the scores for each option. In a pair the option ranked higher on more ballots wins.",
    "inputs": {
        "abc": "A over B over C",
        "acb": "A over C over B",
        "bac": "B over A over C",
        "bca": "B over C over A",
        "cab": "C over A over B",
        "cba": "C over B over A",
    },
    "outputs": {
        "plurality_a": "votes",
        "plurality_b": "votes",
        "plurality_c": "votes",
        "borda_a": "points",
        "borda_b": "points",
        "borda_c": "points",
        "a_over_b": "ballots that prefer A to B minus the rest",
        "b_over_c": "ballots that prefer B to C minus the rest",
        "c_over_a": "ballots that prefer C to A minus the rest",
    },
    "domain": "Inputs are integer ballot counts from 0 to 1000000, at least one ballot total. Equal "
              "voter weights. A highest-score tie is retained.",
    "example": {"abc": 4, "acb": 0, "bac": 0, "bca": 3, "cab": 0, "cba": 2},
    "transfers": [{
        "target": "Panel rankings",
        "mapping": "Replace ballots by reviewers’ strict rankings of three proposals and compare "
                   "aggregation rules.",
        "limit": "Scores only. Neither truth, consensus nor the strength of preferences follows from a winner.",
    }, {
        "target": "Two-round elections",
        "mapping": "Plurality drops the last of three. The pair that is left is settled by its majority.",
        "limit": "Voters rank the same way in both rounds. Nobody votes strategically or stays home.",
    }],
    "sources": [
        "https://plato.stanford.edu/archives/fall2025/entries/voting-methods/",
        "https://plato.stanford.edu/archives/spr2024/entries/social-choice/index.html",
    ],
}


@finite_inputs(SPEC)
def predict(abc, acb, bac, bca, cab, cba):
    counts = (abc, acb, bac, bca, cab, cba)
    if any(int(n) != n or not 0 <= n <= 1_000_000 for n in counts) or not any(counts):
        raise ValueError(SPEC["domain"])
    a, b, c = abc + acb, bac + bca, cab + cba
    return dict(plurality_a=a, plurality_b=b, plurality_c=c,
                borda_a=2 * a + bac + cab, borda_b=2 * b + abc + cba, borda_c=2 * c + acb + bca,
                a_over_b=a + cab - b - cba, b_over_c=b + abc - c - acb, c_over_a=c + bca - a - bac)


def sample(r):
    return {key: r.randint(0, 12) for key in SPEC["inputs"]} | dict(abc=r.randint(1, 12))


def own_test():
    split = predict(4, 0, 0, 3, 0, 2)
    circle = predict(1, 0, 0, 1, 1, 0)
    return [
        shows("Counting first choices puts A ahead of B", split["plurality_a"], ">", split["plurality_b"]),
        shows("Counting points puts B ahead on the same ballots", split["borda_b"], ">", split["borda_a"]),
        shows("and so does a vote between the two", split["a_over_b"], "<", 0),
        shows("Majorities can run in a circle", min(circle[k] for k in ("a_over_b", "b_over_c", "c_over_a")), ">", 0),
    ]


def invariants():
    from random import Random

    def weighed(y):
        return sum(weight * value for weight, value in zip((1, 3, 7, 11, 13, 17, 19, 23, 29), y.values()))

    def reordered(x):
        ballots = [key for key, n in x.items() for _ in range(n)]
        Random(sum(x.values())).shuffle(ballots)
        total = dict.fromkeys(SPEC["outputs"], 0)
        for ballot in ballots:
            for key, value in predict(**dict.fromkeys(x, 0) | {ballot: 1}).items():
                total[key] += value
        return weighed(total), weighed(predict(**x))

    def renamed(x):
        here = predict(**x)
        there = predict(**{key: x[key.translate(str.maketrans("ab", "ba"))] for key in x})
        return (here["plurality_a"] + 3 * here["borda_a"] + 7 * here["a_over_b"] + 11 * here["b_over_c"],
                there["plurality_b"] + 3 * there["borda_b"] - 7 * there["a_over_b"] - 11 * there["c_over_a"])

    def paired(x):
        y, n = predict(**x), sum(x.values())
        return y["borda_a"], (n + y["a_over_b"]) / 2 + (n - y["c_over_a"]) / 2

    return [holds("Voter order never changes scores", sample, reordered),
            holds("Renaming two options swaps their scores", sample, renamed),
            holds("Points are the ballots won against each other option", sample, paired)]


def evidence():
    """Elections that drop the last option until one has a majority, forecast from the orders of the three leading options."""
    errors, data = {}, table("elections")
    for row in data["rows"]:
        # Ballots that name one option are split between its two orders, so count in halves.
        y = predict(**{key: 2 * row[key] + row[key[0]] for key in SPEC["inputs"]})
        last = min("abc", key=lambda option: y[f"plurality_{option}"])
        ahead = {"c": y["a_over_b"], "a": y["b_over_c"], "b": y["c_over_a"]}[last]
        one, other = {"c": "ab", "a": "bc", "b": "ca"}[last]
        errors.setdefault(row["place"], []).append([100 * (guess != row["winner"]) for guess in (one if ahead > 0 else other, "a")])
    return [versus({place: [mean(e) for e in zip(*votes)] for place, votes in errors.items()},
                   rival="the option with most first choices winning", unit="places that vote", error="% wrong winners",
                   source=data["source"], locator=data["locator"],
                   scope="The winner comes from the full count of the same ballots. Tells that a few rankings carry the outcome of the "
                         "rule, not why people rank as they do.")]


def checks():
    return [
        compare("First-place leader", predict(4, 0, 0, 3, 0, 2)["plurality_a"], 4,
                method="four A firsts beat three B and two C firsts"),
        compare("Borda reversal", predict(4, 0, 0, 3, 0, 2)["borda_b"], 12,
                method="B ranks above A on five ballots and above C on seven"),
        compare("Symmetric panel", predict(1, 1, 1, 1, 1, 1)["borda_c"], 6,
                method="one third of eighteen total points by permutation symmetry"),
        compare("Majority against the leader", predict(4, 0, 0, 3, 0, 2)["a_over_b"], -1, method="four ballots for A, five for B"),
    ]
