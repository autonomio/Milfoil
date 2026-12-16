"""Strategic interaction and cooperation."""

from math import isfinite
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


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


def evidence():
    """Laboratory games. If every degree of trust is equally common, the share that cooperates is one minus the trust needed."""
    found, data = {}, table("strategy")
    for row in data["rows"]:
        needed = predict(1 + row["gain"], 1, 0, -row["loss"], row["discount"])["needed_trust"]
        found.setdefault(row["study"], []).append((1 - needed, row["cooperate"]))
    average = {study: mean(seen for _, seen in games) for study, games in found.items()}
    errors = {study: [[100 * abs(guess - seen) for guess in (lens, usual(average, study))] for lens, seen in games]
              for study, games in found.items()}
    return [versus(errors, rivals=["the usual share that cooperates elsewhere"], unit="cooperation experiments",
                   error="points off the share that cooperates", source=data["source"], locator=data["locator"],
                   gives="needed_trust", times=(.01,),
                   scope="First rounds, after people have played several games. Tests what payoffs and the chance of meeting again do "
                         "to trust. Nothing here varies how well defections are noticed.")]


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
