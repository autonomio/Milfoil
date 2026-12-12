"""Strategic interaction and cooperation."""

from math import isfinite

from . import compare, finite_inputs


SPEC = {
    "title": "Strategic interaction and cooperation",
    "native": "Two players cooperate until a defection, then defect forever in a repeated prisoner’s dilemma.",
    "relation": "Compare normalized cooperation value R with one deviation worth (1−δ)T + δP. The "
                "threshold is (T−R)/(T−P).",
    "inputs": {
        "temptation": "unilateral defector payoff",
        "reward": "mutual cooperation payoff",
        "punishment": "mutual defection payoff",
        "sucker": "unilateral cooperator payoff",
        "discount": "discount factor",
    },
    "outputs": {
        "threshold": "minimum discount supporting cooperation",
        "margin": "normalized cooperation minus deviation payoff",
    },
    "domain": "Strict T > R > P > S. Discount in [0,1). Infinite horizon with perfect observation, "
              "public histories and credible permanent punishment.",
    "example": {"temptation": 5, "reward": 3, "punishment": 1, "sucker": 0, "discount": 0.75},
    "transfers": [{
        "target": "Repeated supply agreement",
        "mapping": "Use the same stage payoffs for two suppliers choosing whether to honor a "
                   "reciprocal agreement.",
        "limit": "A participation incentive under this strategy. It cannot establish what strategy "
                 "people actually choose.",
    }],
    "sources": [
        "https://eml.berkeley.edu/~fechenique/lecture_notes/game_theory.pdf#page=123",
        "https://www.core-econ.org/te2-0-micro-and-macro-guide/",
    ],
}


@finite_inputs(SPEC)
def predict(temptation, reward, punishment, sucker, discount):
    if not temptation > reward > punishment > sucker or not 0 <= discount < 1:
        raise ValueError(SPEC["domain"])
    span = temptation - punishment
    if not isfinite(span):
        raise ValueError(SPEC["domain"])
    return dict(threshold=(temptation - reward) / span,
                margin=reward - ((1 - discount) * temptation + discount * punishment))


def checks():
    return [
        compare("No future", predict(5, 3, 1, 0, 0)["margin"], -2,
                method="immediate gain from defection is two"),
        compare("Break even", predict(5, 3, 1, 0, 0.5)["threshold"], 0.5,
                method="equal weighting of payoffs five and one gives three"),
        compare("Honoring deliveries", predict(5, 3, 1, 0, 0.75)["margin"], 1,
                method="cooperation pays three versus a normalized deviation payoff of two"),
    ]
