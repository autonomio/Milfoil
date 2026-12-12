"""Collective choice and institutional rules."""

from . import compare, finite_inputs


SPEC = {
    "title": "Collective choice and institutional rules",
    "native": "Compare plurality and Borda voting on identical complete rankings of three alternatives.",
    "relation": "Each ranking gives 1 to first place under plurality and 2,1,0 points in order under "
                "Borda. Add the scores for each option.",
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
    },
    "domain": "Inputs are integer ballot counts from 0 to 1000000, at least one ballot total. Equal "
              "voter weights. A highest-score tie is retained.",
    "example": {"abc": 4, "acb": 0, "bac": 0, "bca": 3, "cab": 0, "cba": 2},
    "transfers": [{
        "target": "Panel rankings",
        "mapping": "Replace ballots by reviewers’ strict rankings of three proposals and compare "
                   "aggregation rules.",
        "limit": "Scores only. Neither truth, consensus nor the strength of preferences follows from a winner.",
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
                borda_a=2 * a + bac + cab, borda_b=2 * b + abc + cba, borda_c=2 * c + acb + bca)


def checks():
    return [
        compare("First-place leader", predict(4, 0, 0, 3, 0, 2)["plurality_a"], 4,
                method="four A firsts beat three B and two C firsts"),
        compare("Borda reversal", predict(4, 0, 0, 3, 0, 2)["borda_b"], 12,
                method="B ranks above A on five ballots and above C on seven"),
        compare("Symmetric panel", predict(1, 1, 1, 1, 1, 1)["borda_c"], 6,
                method="one third of eighteen total points by permutation symmetry"),
    ]
