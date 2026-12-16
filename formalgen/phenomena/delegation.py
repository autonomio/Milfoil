"""Delegation and hidden effort."""

from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Delegation and hidden effort",
    "native": "An owner hands a task to a worker and sees whether it succeeds, but not how hard the worker tried. Only success can be paid for.",
    "relation": "The worker tries when bonus × (p₁−p₀) ≥ cost. The least bonus is cost/(p₁−p₀). It leaves the worker p₀ × least bonus "
                "above the cost, and the owner p(value−bonus).",
    "inputs": {
        "success_tried": "probability of success with effort",
        "success_idle": "probability of success without effort",
        "cost": "cost of effort to the worker, money units",
        "value": "worth of success to the owner, money units",
        "bonus": "money paid on success",
    },
    "outputs": {"tries": "1 if the worker makes the effort, else 0", "least_bonus": "money units that make effort worthwhile",
                "rent": "money the worker keeps above the cost at the least bonus", "owner": "expected money left to the owner",
                "surplus": "expected money that effort adds for both together"},
    "domain": "0 ≤ success_idle < success_tried ≤ 1. Cost, value and bonus finite and at least 0. One task and two effort levels. The worker "
              "weighs expected money only, cannot be fined, and tries when indifferent.",
    "example": {"success_tried": 0.8, "success_idle": 0.4, "cost": 10, "value": 100, "bonus": 30},
    "transfers": [{
        "target": "Paying a supplier for uptime",
        "mapping": "Success is a month without an outage, effort is maintenance nobody sees.",
        "limit": "Assumes the supplier is indifferent to risk and cares for nothing but pay. A poor measure of success invites gaming.",
    }],
    "sources": [
        "https://en.wikipedia.org/wiki/Principal%E2%80%93agent_problem",
        "https://doi.org/10.2307/3003320",
        "https://www.nobelprize.org/uploads/2018/06/advanced-economicsciences2016.pdf",
    ],
}


@finite_inputs(SPEC)
def predict(success_tried, success_idle, cost, value, bonus):
    if not 0 <= success_idle < success_tried <= 1 or min(cost, value, bonus) < 0:
        raise ValueError(SPEC["domain"])
    gap = success_tried - success_idle
    least = cost / gap
    # A bonus equal to the least one is enough, whatever the last digit of the division.
    tries = bonus >= least * (1 - 1e-12)
    return dict(tries=int(tries), least_bonus=least, rent=success_idle * least,
                owner=(success_tried if tries else success_idle) * (value - bonus), surplus=gap * value - cost)


def sample(r):
    idle = r.uniform(0, .8)
    return dict(success_tried=r.uniform(idle + .05, 1), success_idle=idle, cost=r.uniform(.1, 20), value=r.uniform(0, 200), bonus=r.uniform(0, 100))


def own_test():
    x = SPEC["example"]
    paid, short = predict(**x), predict(**x | dict(bonus=20))
    poor = predict(.8, .4, 10, 40, 25)
    return [
        shows("A bonus that covers the cost of trying brings effort", paid["tries"], "=", 1),
        shows("A smaller one is paid for nothing", short["tries"], "=", 0),
        shows("Effort can be worth more than it costs", poor["surplus"], ">", 0),
        shows("And still not pay the owner, who would rather offer nothing", poor["owner"], "<", predict(.8, .4, 10, 40, 0)["owner"]),
    ]


def _worker(x, bonus, tries):
    """What the worker expects, counted over both outcomes."""
    p = x["success_tried"] if tries else x["success_idle"]
    return p * bonus - tries * x["cost"]


def invariants():
    def indifferent(x):
        least = predict(**x)["least_bonus"]
        return _worker(x, least, 1), _worker(x, least, 0)

    def currency(x):
        y, z = predict(**x), predict(**x | {k: 7 * x[k] for k in ("cost", "value", "bonus")})
        return 7 * (y["least_bonus"] + y["owner"] + y["surplus"]), z["least_bonus"] + z["owner"] + z["surplus"]

    def shared(x):
        y = predict(**x | dict(bonus=predict(**x)["least_bonus"]))
        idle = x["success_idle"] * x["value"]
        return y["owner"] + y["rent"], y["surplus"] + idle

    def choice(x):
        return predict(**x)["tries"], int(_worker(x, x["bonus"], 1) >= _worker(x, x["bonus"], 0))

    def needless(x):
        return predict(**x | dict(success_idle=0))["rent"], 0

    return [holds("At the least bonus trying and not trying pay the worker the same", sample, indifferent),
            holds("Counting in another currency changes no choice", sample, currency),
            holds("What effort adds is split between owner and worker", sample, shared),
            holds("The worker does what pays more", sample, choice),
            holds("If success proves effort, the worker keeps nothing extra", sample, needless)]


def _level(costs, chances, bonus):
    """The level of effort that no other level beats, from 0 to 1. Each step up is one choice to try or not."""
    best = 0
    if bonus is None:  # The paper only says that it is enough.
        bonus = predict(chances[-1], chances[0], costs[-1] - costs[0], 0, 0)["least_bonus"]
    for k in range(1, len(costs)):
        if predict(chances[k], chances[best], costs[k] - costs[best], 0, bonus)["tries"]:
            best = k
    return best / (len(costs) - 1)


def evidence():
    """Experiments that pay a worker by a chance outcome. The rival is the mean effort in the papers not held back, whatever the pay."""
    data, papers = table("contracts"), {}
    for row in data["rows"]:
        papers.setdefault(row["paper"], []).append((_level(row["costs"], row["chances"], row["bonus"]), row["effort"]))
    usual = mean(mean(found for _, found in cases) for paper, cases in papers.items() if not held_back(paper))
    study = versus({paper: [100 * mean(abs(guess - found) for guess, found in pairs) for pairs in (cases, [(usual, f) for _, f in cases])]
                     for paper, cases in papers.items()},
                    rival="the same effort whatever the pay", unit="papers", error="points of the effort scale off",
                    source=data["source"], locator=data["locator"],
                    scope="Effort found, as the share that tried or the mean level, against the level that pays the worker most.")
    # Only two of the fourteen papers fell in the half that judges. They favored the lens and most of the others did not.
    return [study | dict(verdict="too few")]


def checks():
    x = dict(success_tried=.8, success_idle=.4)
    return [
        compare("Least bonus", predict(**x, cost=10, value=100, bonus=0)["least_bonus"], 25, method="25 × 0.8 − 10 equals 25 × 0.4"),
        compare("Kept by the worker", predict(**x, cost=10, value=100, bonus=0)["rent"], 10, method="0.8 × 25 less the cost of 10"),
        compare("Exactly enough", predict(.3, .1, .1, 1, .5)["tries"], 1, method="a fifth of one half is a tenth"),
        compare("Left to the owner", predict(**x, cost=10, value=100, bonus=30)["owner"], 56, method="70 in four of five cases"),
        compare("Added by effort", predict(**x, cost=10, value=100, bonus=30)["surplus"], 30, method="0.4 × 100 less 10"),
    ]
