"""Sequential choice and exploration."""

from math import isfinite
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Sequential choice and exploration",
    "native": "Choose between a known payoff and a Bernoulli option with a Beta belief. Only the "
              "unknown option reveals evidence.",
    "relation": "V(α,β,n) = max(n·sure, m(1 + V(α+1,β,n−1)) + (1−m)V(α,β+1,n−1)) with mean m = α/(α+β) and n plays left. Compare the "
                "unknown first with the known first, each followed by the best choices.",
    "inputs": {
        "sure": "known payoff per play",
        "alpha": "positive Beta success parameter",
        "beta": "positive Beta failure parameter",
        "plays": "remaining decisions",
    },
    "outputs": {
        "try_unknown": "1 if strictly better to sample, else 0",
        "value": "expected total reward",
        "advantage": "reward difference, unknown first minus known first",
    },
    "domain": "Sure payoff in [0,1]. Positive finite Beta parameters with finite sum. One to 200 "
              "undiscounted plays. Fixed unknown probability.",
    "example": {"sure": 0.55, "alpha": 1, "beta": 1, "plays": 2},
    "transfers": [{
        "target": "Trial of a new provider",
        "mapping": "Use a fixed expected utility for the incumbent and observe success or failure "
                   "when the new provider is tried.",
        "limit": "No switching cost, shared risks or learning about the incumbent. A tie favors the incumbent.",
    }],
    "sources": [
        "https://web.stanford.edu/class/msande235a/files/lectures/syllabus.pdf#page=1",
        "https://web.stanford.edu/class/cs234/index.html",
    ],
}


def _try(sure, alpha, beta, plays):
    """Expected total when the unknown option goes first. Once the known one is better it stays better."""
    total, ahead = alpha + beta, [0.0] * (plays + 1)
    for tried in reversed(range(plays)):
        left = plays - tried - 1
        first = []
        for won in range(tried + 1):
            chance = (alpha + won) / (total + tried)
            after = [max(left * sure, v) for v in (ahead[won + 1], ahead[won])]
            first.append(chance * (1 + after[0]) + (1 - chance) * after[1])
        ahead = first
    return ahead[0]


@finite_inputs(SPEC)
def predict(sure, alpha, beta, plays):
    if (not 0 <= sure <= 1 or min(alpha, beta) <= 0 or not isfinite(alpha + beta) or int(plays) != plays
            or not 1 <= plays <= 200):
        raise ValueError(SPEC["domain"])
    plays = int(plays)
    trial = _try(sure, alpha, beta, plays)
    known = sure + (max((plays - 1) * sure, _try(sure, alpha, beta, plays - 1)) if plays > 1 else 0)
    return dict(try_unknown=int(trial > known), value=max(known, trial), advantage=trial - known)


def sample(r):
    return dict(sure=r.random(), alpha=r.uniform(.2, 8), beta=r.uniform(.2, 8), plays=r.randint(1, 12))


def own_test():
    def tries(sure, plays, seen=1):
        return predict(sure, seen, seen, plays)["try_unknown"]

    return [
        shows("On the last play the better known payoff wins", tries(.6, 1), "=", 0),
        shows("With ten plays left the same payoffs favor a try", tries(.6, 10), "=", 1),
        shows("With a hundred left even a far better known payoff is worth risking", tries(.8, 100), "=", 1),
        shows("An option already tried often is not worth it", tries(.6, 10, seen=100), "=", 0),
    ]


def invariants():
    def last(x):
        x = x | dict(plays=1)
        return predict(**x)["advantage"], predict(**x | dict(alpha=9 * x["alpha"], beta=9 * x["beta"]))["advantage"]

    def useless(x):
        return predict(**x | dict(sure=0))["value"], x["plays"] * x["alpha"] / (x["alpha"] + x["beta"])

    def ahead(x):
        # One step of looking ahead, done by hand.
        out, chance = predict(**x), x["alpha"] / (x["alpha"] + x["beta"])
        if x["plays"] == 1:
            return out["value"], max(x["sure"], chance)
        rest = x | dict(plays=x["plays"] - 1)
        won, lost = (predict(**rest | change)["value"] for change in (dict(alpha=x["alpha"] + 1), dict(beta=x["beta"] + 1)))
        return out["value"], max(x["sure"] + predict(**rest)["value"], chance * (1 + won) + (1 - chance) * lost)

    return [holds("Last choice depends only on current expected payoffs", sample, last),
            holds("Learning is worth nothing when it cannot change the choice", sample, useless),
            holds("The best plan stays best after every step", sample, ahead)]


def evidence():
    """The Horizon Task. How often people take the option they know less, with one and with six choices left."""
    data = table("horizons")
    short, long = ({row["sample"]: 100 * row[name] for row in data["rows"]} for name in ("one_left", "six_left"))
    # The theorem gives the direction. How far people go is the average rise of the samples not held back.
    more = predict(.6, 1, 1, 6)["advantage"] > predict(.6, 1, 1, 1)["advantage"]
    rise = mean(long[k] - short[k] for k in short if not held_back(k)) if more else 0
    errors = {k: [[abs(guess - long[k]) for guess in (short[k] + rise, short[k], usual(long, k))]] for k in short}
    return [versus(errors, rivals=["the same share however many choices are left", "the usual share elsewhere with six left"],
                   unit="groups of people", error="points off the share with six left", source=data["source"], locator=data["locator"],
                   scope="The theorem gives the direction only. The size is set on the groups not held back. Payoffs in the task are "
                         "points and not wins, and many groups come from one circle of laboratories.")]


def checks():
    return [
        compare("One decision", predict(0.55, 1, 1, 1)["try_unknown"], 0,
                method="choose 0.55 over one half"),
        compare("Value of information", predict(0.55, 1, 1, 2)["value"], 133 / 120,
                method="half the sum of success branch 1+2/3 and failure branch 11/20"),
        compare("Advantage of the trial", predict(0.55, 1, 1, 2)["advantage"], 1 / 120, method="133/120 less 132/120"),
        compare("Provider trial", predict(0.55, 1, 1, 2)["try_unknown"], 1,
                method="trial yields 133/120 versus incumbent value 132/120"),
        compare("Three decisions", predict(0.5, 1, 1, 3)["value"], 5 / 3,
                method="½ for a first win worth 1 + 4/3, ½ for a first loss and two sure plays worth 1"),
    ]
