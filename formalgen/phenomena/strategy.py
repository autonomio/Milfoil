"""Strategic interaction and cooperation."""

from math import isfinite
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Strategic interaction and cooperation",
    "native": "Two players meet again and again in a prisoner’s dilemma. One either defects from the start or cooperates until "
              "noticing a defection, then defects forever. The other does the same.",
    "relation": "If the other starts out cooperating with chance p, the margin is p(R − V) − (1−p)(P − W). A defector gets "
                "V = ((1−δ)T + δqP)/(1 − δ(1−q)) from a cooperator who notices each defection with chance q. W is the same with S "
                "in place of T. The margin turns positive at p = (P−W)/(P−W + R−V). With p = q = 1 it does so at "
                "δ = (T−R)/(T−P).",
    "inputs": {
        "temptation": "unilateral defector payoff",
        "reward": "mutual cooperation payoff",
        "punishment": "mutual defection payoff",
        "sucker": "unilateral cooperator payoff",
        "discount": "discount factor, or the chance of another round",
        "trust": "chance that the other starts out cooperating",
        "detection": "chance per round that a defection is noticed",
    },
    "outputs": {
        "threshold": "minimum discount supporting cooperation between two who trust each other fully",
        "margin": "payoff per round of cooperating minus that of defecting",
        "needed_trust": "least trust at which cooperating pays, 1 if none is enough",
    },
    "domain": "Strict T > R > P > S. Discount in [0,1). Trust and detection in [0,1]. Infinite horizon and credible "
              "permanent punishment.",
    "example": {"temptation": 5, "reward": 3, "punishment": 1, "sucker": 0, "discount": 0.75, "trust": 1, "detection": 1},
    "transfers": [{
        "target": "Repeated supply agreement",
        "mapping": "Use the same stage payoffs for two suppliers choosing whether to honor a "
                   "reciprocal agreement.",
        "limit": "A participation incentive under this strategy. It cannot establish what strategy "
                 "people actually choose.",
    }, {
        "target": "Secret price cuts",
        "mapping": "Two firms keep a high price. A cut is the defection, and detection is the chance that the rival learns of it "
                   "before the next order.",
        "limit": "No errors. A firm that loses orders for another reason would start a price war too.",
    }],
    "sources": [
        "https://doi.org/10.1257/jel.20160980",
        "https://eml.berkeley.edu/~fechenique/lecture_notes/game_theory.pdf#page=123",
        "https://www.core-econ.org/te2-0-micro-and-macro-guide/",
    ],
}


@finite_inputs(SPEC)
def predict(temptation, reward, punishment, sucker, discount, trust=1, detection=1):
    if (not temptation > reward > punishment > sucker or not 0 <= discount < 1 or not 0 <= trust <= 1
            or not 0 <= detection <= 1):
        raise ValueError(SPEC["domain"])
    span = temptation - punishment - (1 - detection) * (reward - punishment)
    if not isfinite(span):
        raise ValueError(SPEC["domain"])

    def until_noticed(payoff):
        unseen = 1 - discount * (1 - detection)
        return ((1 - discount) * payoff + discount * detection * punishment) / unseen

    gain, loss = reward - until_noticed(temptation), punishment - until_noticed(sucker)
    return dict(threshold=(temptation - reward) / span, margin=trust * gain - (1 - trust) * loss,
                needed_trust=loss / (loss + gain) if gain > 0 else 1.0)


def sample(r):
    sucker, punishment, reward, temptation = sorted(r.uniform(-5, 10) for _ in range(4))
    return dict(temptation=temptation + .03, reward=reward + .02, punishment=punishment + .01, sucker=sucker,
                discount=r.uniform(0, .95), trust=r.choice([1, r.random()]), detection=r.choice([1, r.uniform(.05, 1)]))


def own_test():
    game = dict(temptation=5, reward=3, punishment=1, sucker=0)
    return [
        shows("With little chance of meeting again defecting pays", predict(**game, discount=.2)["margin"], "<", 0),
        shows("With the same rewards and more future cooperating pays", predict(**game, discount=.75)["margin"], ">", 0),
        shows("Expecting a defector turns the same choice around", predict(**game, discount=.75, trust=.1)["margin"], "<", 0),
        shows("Defections that go unnoticed do too", predict(**game, discount=.75, detection=.1)["margin"], "<", 0),
        shows("The more betrayal costs, the more trust it takes", predict(5, 3, 1, -3, .75)["needed_trust"], ">",
              predict(**game, discount=.75)["needed_trust"]),
    ]


def invariants():
    def rescaled(x):
        other = x | {k: 2.5 * x[k] - 7 for k in ("temptation", "reward", "punishment", "sucker")}
        here, there = predict(**x), predict(**other)
        return here["threshold"] + here["needed_trust"], there["threshold"] + there["needed_trust"]

    def balanced(x):
        needed = predict(**x)["needed_trust"]
        return (predict(**x | dict(trust=needed))["margin"] if needed < 1 else 0), 0

    def played(x):
        # Add up the rounds. A defection is still unnoticed after n rounds with chance (1-q)^n.
        value = {"temptation": 0, "sucker": 0}
        weight, unseen = 1 - x["discount"], 1
        for _ in range(800):
            for key in value:
                value[key] += weight * (unseen * x[key] + (1 - unseen) * x["punishment"])
            weight, unseen = weight * x["discount"], unseen * (1 - x["detection"])
        together = x["trust"] * x["reward"] + (1 - x["trust"]) * value["sucker"]
        return predict(**x)["margin"], together - x["trust"] * value["temptation"] - (1 - x["trust"]) * x["punishment"]

    return [holds("Positive rescaling preserves threshold", sample, rescaled),
            holds("At the needed trust both choices pay the same", sample, balanced),
            holds("Adding up the rounds gives the same margin", sample, played)]


def second_round(opening, mutual, detection=.5):
    """Forecast the next share cooperating from two opening shares of the whole group.

    Count both partners in a mutually cooperating pair. Of the cooperators who met a defector,
    a fraction detection switch to defection. Defectors never switch.
    """
    if (not all(map(isfinite, (opening, mutual, detection))) or not 0 <= detection <= 1
            or not 0 <= opening <= 1 or not 0 <= mutual <= opening or 2 * opening - mutual > 1 + 1e-12):
        raise ValueError("Supply feasible shares of complete pairs and a detection probability from zero to one.")
    return opening - detection * (opening - mutual)


def _rounds(rows):
    groups, history = {}, {}
    for row in rows:
        key = row["study"]
        trust = 1 - predict(1 + row["gain"], 1, 0, -row["loss"], row["discount"])["needed_trust"]
        by_game = history[row["treatment"]] = {}
        sessions = {}
        for session, game, n, start, both, total, second in row["games"]:
            by_game.setdefault(game, []).append((n, start))
            past = sessions.setdefault(session, [])
            p, c = start / n, both / n
            if total:
                recent = mean(past[-3:]) if past else p
                last = past[-1] if past else p
                groups.setdefault(key, []).append((p, c, trust, last, recent, second / total))
            past.append(p)
    return groups, history


def _second_errors(groups):
    import numpy as np

    typical = {k: mean(r[-1] for r in cases) for k, cases in groups.items()}
    errors = {}
    for key, cases in groups.items():
        # Estimate common response rates only from other development papers.
        train = [records for k, records in groups.items() if k != key and not held_back(k)]
        x, both, _, _, _, y = np.concatenate(train).T
        mixed = x - both
        q = mixed @ (x - y) / (mixed @ mixed)
        drop = (x - y).mean()
        ratio = y.mean() / x.mean()
        # A multiplier minimizing mean absolute error, with each paper carrying equal weight.
        rates = sorted((end / start, start / len(rows)) for rows in train for start, *_, end in rows if start)
        values, weights = zip(*rates)
        multiplier = values[np.searchsorted(np.cumsum(weights), sum(weights) / 2)]
        slope, intercept = np.polyfit(x, y, 1)
        a, b, d = np.linalg.lstsq(np.column_stack([x, both, np.ones(len(x))]), y, rcond=None)[0]
        other = usual(typical, key)
        for p, c, trust, last, recent, observed in cases:
            f = p - c
            guesses = (second_round(p, c), trust, other, p, last, recent, c, p * p, 1 - 2 * f,
                       c + p * f, p - p * f, p - .5 * p * (1 - p), .9 * p, (last + c) / 2, (recent + c) / 2,
                       p - q * f, p - drop, p * ratio, slope * p + intercept, a * p + b * c + d,
                       (p * c) ** .5, p * multiplier)
            errors.setdefault(key, []).append([100 * abs(observed - max(0, min(1, v))) for v in guesses])
    return errors


def evidence():
    """Forecast cooperation with opening records alone. Keep the 25 original opening forecasts."""
    data, rounds = table("strategy"), table("second_rounds")
    groups, history = _rounds(rounds["rows"])
    errors = _second_errors(groups)
    direct = "trust uniformly distributed and no update"
    rivals = [direct, "the usual share that cooperates elsewhere", "the latest opening share", "the preceding opening",
              "the last three openings", "only mutual cooperators", "independent pairs with full detection",
              "switching after a mismatch", "continuing after betrayal at the opening rate",
              "noticing betrayal at the opening rate", "independent pairs with half detection",
              "keeping nine in ten cooperators", "averaging the prior opening and mutual cooperation",
              "averaging three prior openings and mutual cooperation", "a fitted detection rate",
              "a typical drop", "a typical multiplier", "a line on the opening share", "a plane on both opening shares",
              "the geometric mean of the opening and mutual shares", "a multiplier fitted by absolute error"]
    original = {}
    for row in data["rows"]:
        original.setdefault(row["study"], []).append(row["cooperate"])
    averages = {k: mean(v) for k, v in original.items()}
    for row in data["rows"]:
        key = row["study"]
        trust = 1 - predict(1 + row["gain"], 1, 0, -row["loss"], row["discount"])["needed_trust"]
        games = history[row["treatment"]]
        # Forecast the last three openings before any of the three is observed.
        past = []
        for game in sorted(games)[:-3]:
            sizes, starts = zip(*games[game])
            past.append(sum(starts) / sum(sizes))
        recent = mean(past[-3:])
        guesses = [recent, trust, usual(averages, key), past[-1], past[-1], recent] + [recent] * (len(rivals) - 5)
        errors[key].append([100 * abs(row["cooperate"] - v) for v in guesses])
    return [versus(errors, rivals=rivals, unit="cooperation studies", error="points off the cooperation share",
                   source=rounds["source"], locator=rounds["locator"] + " " + data["source"] + ". " + data["locator"],
                   gives="needed_trust", times=(.01,), variants={direct: {}},
                   scope="The gain is for round two given first-round records alone. Half of unmatched cooperators "
                         "switch. This is an assumption, not a measured detection probability. With earlier second "
                         "rounds available the advantage disappears. The range uses uniform trust without updating "
                         "across both rounds. The opening comparison alone remains inconclusive.")]


def checks():
    return [
        compare("No future", predict(5, 3, 1, 0, 0)["margin"], -2,
                method="immediate gain from defection is two"),
        compare("Break even", predict(5, 3, 1, 0, 0.5)["threshold"], 0.5,
                method="equal weighting of payoffs five and one gives three"),
        compare("Honoring deliveries", predict(5, 3, 1, 0, 0.75)["margin"], 1,
                method="cooperation pays three versus a normalized deviation payoff of two"),
        compare("Needed trust", predict(5, 3, 1, 0, 0.75)["needed_trust"], 0.2,
                method="a quarter lost for good against one gained, 0.25/1.25"),
        compare("Cuts seen half the time", predict(5, 3, 1, 0, 0.5, detection=0.5)["threshold"], 2 / 3,
                method="break even at δ = (T−R)/(T−R + q(R−P)) = 2/(2 + 1)"),
    ]
