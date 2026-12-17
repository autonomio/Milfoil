"""Delegation and hidden effort."""

from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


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


def _terms(chances, prizes):
    """The easy task earns one displayed unit on the same draw."""
    import numpy as np

    extra = [predict(p, 0, 0, reward - 1, 0)["surplus"] for p, reward in zip(chances, prizes, strict=True)]
    return np.column_stack([chances, np.subtract(prizes, 1), extra, np.arange(len(extra))])


def _offers(rows):
    sequence = max(rows, key=lambda row: len(row["probability"]))
    return _terms(sequence["probability"], sequence["reward"])


def _fit(x, choices, baseline, penalty):
    """One regularized logistic response per person. Missing choices make no contribution."""
    import numpy as np

    observed = np.isfinite(choices)
    coefficients = np.zeros((len(choices), x.shape[1]))
    products = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    for _ in range(12):
        p = 1 / (1 + np.exp(-baseline - coefficients @ x.T))
        curvature = (observed * p * (1 - p)) @ products
        information = penalty * np.eye(x.shape[1]) + curvature.reshape(len(choices), x.shape[1], x.shape[1])
        gradient = np.where(observed, choices - p, 0) @ x - penalty * coefficients
        step = np.linalg.solve(information, gradient[:, :, None])[:, :, 0]
        coefficients += step
        if np.max(abs(step)) < 1e-9:
            break
    return coefficients


def _profiles(features, choices):
    """Fit one logistic response per development participant, shrinking the coefficients toward zero."""
    import numpy as np

    rate = (choices.sum(axis=0) + .5) / (len(choices) + 1)
    baseline = np.log(rate / (1 - rate))
    x = np.column_stack([np.ones(len(rate)), (features - features.mean(0)) / features.std(0)])
    coefficients = _fit(x, choices, baseline, 1)
    # Keep the average chance of accepting each offer at its observed, smoothed rate.
    shift = coefficients @ x.T
    for _ in range(10):
        p = 1 / (1 + np.exp(-baseline - shift))
        baseline += (rate - p.mean(0)) / (p * (1 - p)).mean(0)
    return 1 / (1 + np.exp(-baseline - shift))


def _next(profiles, history):
    """Every profile starts equally likely. Score a choice before using it to update the weights."""
    import numpy as np

    weights = np.ones(len(profiles)) / len(profiles)
    for accepted, rates in zip(history, profiles.T):
        yield float(weights @ rates)
        weights *= rates if accepted else 1 - rates
        weights /= weights.sum()
    if len(history) < profiles.shape[1]:
        yield float(weights @ profiles[:, len(history)])


def next_effort(history):
    """Chance of choosing the harder task next, in the published 43-offer sequence."""
    import numpy as np

    rows = table("hard_task")["rows"]
    if len(history) >= len(rows[0]["hard"]) or any(choice not in (0, 1) for choice in history):
        raise ValueError("Give 0 for easy and 1 for hard on each earlier offer, at most 42 choices.")
    train = np.array([r["hard"] for r in rows if not held_back(r["participant"])])
    return list(_next(_profiles(_offers(rows), train), history))[-1]


def _hard_task():
    """Each worker faces the same offers. Compare the full set of probability forecasts once per worker."""
    import numpy as np

    data, errors, fits = table("hard_task"), {}, {}
    rows = data["rows"]
    features = _offers(rows)
    columns = [(0, 1, 2, 3), (0, 1, 2), (0, 1, 3), (0, 1), (2,), (0,), (1,), ()]
    for row in rows:
        who, choices = row["participant"], np.array(row["hard"])
        omit = None if held_back(who) else who
        if omit not in fits:
            train = np.array([r["hard"] for r in rows if not held_back(r["participant"]) and r["participant"] != omit])
            fits[omit] = [_profiles(features[:, use], train) for use in columns]
        forecasts = [list(_next(model, choices)) for model in fits[omit]]
        forecasts.extend([fits[omit][0].mean(0), np.r_[.5, choices[:-1]],
                          (1 + np.r_[0, choices[:-1].cumsum()]) / (2 + np.arange(len(choices)))])
        errors[who] = [np.sqrt(np.mean((np.array(forecasts) - choices) ** 2, axis=1))]
    return versus(errors, rivals=["ignoring trial order", "ignoring expected extra pay",
                                  "separate effects of chance and prize", "extra pay alone",
                                  "chance alone", "prize alone", "a personal offset", "the usual rate at that offer",
                                  "the last choice", "the earlier share of hard choices"],
                  unit="participants", error="root mean square error in choice probability", source=data["source"],
                  locator=data["locator"], scope="One choice ahead, using earlier choices to update how the participant "
                  "responds to chance, prize, the expected extra pay and trial order. The easy task earns one displayed "
                  "dollar on the same draw. Participants were offered 10% of winnings. This measures the choice to work.")


def _trials(rows):
    """Keep short sessions short. An unreached trial is not a choice of easy work."""
    import numpy as np

    terms = _offers(rows)
    choices = np.full((len(rows), len(terms)), np.nan)
    for i, row in enumerate(rows):
        choices[i, :len(row["hard"])] = row["hard"]
    train = np.flatnonzero([not held_back(row["participant"]) for row in rows])
    return terms, choices, train


def _new_profiles(terms, train, omit, query):
    """Never use the take-up of the requested offer. Only the displayed schedule sets the units."""
    import numpy as np

    def design(features):
        return np.column_stack([np.ones(len(features)), (features - terms.mean(0)) / terms.std(0)])

    choices = train.copy()
    choices[:, omit] = np.nan
    coefficients = _fit(design(terms), choices, 0, .25)
    return 1 / (1 + np.exp(-coefficients @ design(query).T))


def offer_chance(history, probability, reward):
    """Chance of choosing hard work. History contains (probability, displayed hard prize, chose hard) triples."""
    import numpy as np

    terms, choices, train = _trials(table("effort_offers")["rows"])
    history = list(history)
    offers = [(p, r) for p, r, _ in history] + [(probability, reward)]
    past = [hard for _, _, hard in history]
    if (len(offers) > len(terms) or any(choice not in (0, 1) for choice in past)
            or any(p not in (.12, .5, .88) or not 1.24 <= r <= 4.21 for p, r in offers)):
        raise ValueError("Use up to 69 earlier choices (0 or 1), chances .12, .5 or .88 and prizes from 1.24 to 4.21.")
    query = _terms(*zip(*offers, strict=True))
    omit = np.all(terms[:, :2] == query[-1, :2], axis=1)
    profiles = _new_profiles(terms, choices[train], omit, query)
    return list(_next(profiles, past))[-1]


def _unseen(terms, choices, train):
    """Predict each choice with its offer absent from every profile and its participant absent from the pool."""
    import numpy as np

    predictions = np.full_like(choices, np.nan)
    for j in range(len(terms)):
        rates = _new_profiles(terms, choices[train], j, terms[:j + 1])
        past = choices[:, :j]
        log_weight = (past == 1) @ np.log(rates[:, :j]).T + (past == 0) @ np.log1p(-rates[:, :j]).T
        log_weight[train, np.arange(len(train))] = -np.inf
        weights = np.exp(log_weight - log_weight.max(1, keepdims=True))
        predictions[:, j] = (weights @ rates[:, j]) / weights.sum(1)
    return predictions


def _effort_offers():
    """Can the offer's terms predict take-up without knowing its usual acceptance rate?"""
    import numpy as np

    data = table("effort_offers")
    terms, choices, train = _trials(data["rows"])
    # A separate indicator for the middle chance lets the three chances have independent thresholds.
    chance, extra, expected, _ = terms.T
    extended = np.column_stack([terms, chance == .5, np.log(extra), chance + expected])
    columns = [(0, 1, 2, 3), (0, 1, 3), (0, 4, 1, 3), (0, 4, 5, 3), (0, 1, 2), (2, 3), (6, 3), (0, 3), (1, 3)]
    forecasts = [_unseen(extended[:, use], choices, train) for use in columns]
    previous = np.column_stack([np.full(len(choices), .5), choices[:, :-1]])
    forecasts.extend([previous, (.5 + previous.cumsum(1)) / (2 + np.arange(len(terms)))])
    misses = np.sqrt(np.mean((np.array(forecasts) - choices) ** 2, axis=2, where=np.isfinite(choices)))
    errors = {row["participant"]: [miss] for row, miss in zip(data["rows"], misses.T, strict=True)}
    return versus(errors, rivals=["separate effects of chance and prize", "a threshold per chance and a shared prize effect",
                                  "a threshold per chance and the log of the extra prize", "a forecast without trial order",
                                  "expected extra pay and trial order", "expected gross pay and trial order",
                                  "chance and trial order", "prize and trial order", "the last choice",
                                  "the earlier share of hard choices"],
                  unit="participants", error="root mean square error in choice probability on unseen offers",
                  source=data["source"], locator=data["locator"], scope="One choice ahead in two timed tasks. Every fit excludes "
                  "the participant and all responses to the current offer. Each person counts once regardless of session length.")


def evidence():
    """Experiments that pay a worker by a chance outcome. How much effort do they get?"""
    data, papers = table("contracts"), {}
    for row in data["rows"]:
        papers.setdefault(row["paper"], []).append((_level(row["costs"], row["chances"], row["bonus"]), row["effort"]))
    average = {paper: mean(found for _, found in cases) for paper, cases in papers.items()}
    errors = {paper: [[100 * abs(guess - found) for guess in (level, usual(average, paper))] for level, found in cases]
              for paper, cases in papers.items()}
    return [versus(errors, rivals=["the usual effort elsewhere, whatever the pay"], unit="papers", error="points of the effort scale off",
                   source=data["source"], locator=data["locator"],
                   scope="Effort found, as the share that tried or the mean level, against the level that pays the worker most."),
            _hard_task(), _effort_offers()]


def checks():
    x = dict(success_tried=.8, success_idle=.4)
    return [
        compare("Least bonus", predict(**x, cost=10, value=100, bonus=0)["least_bonus"], 25, method="25 × 0.8 − 10 equals 25 × 0.4"),
        compare("Kept by the worker", predict(**x, cost=10, value=100, bonus=0)["rent"], 10, method="0.8 × 25 less the cost of 10"),
        compare("Exactly enough", predict(.3, .1, .1, 1, .5)["tries"], 1, method="a fifth of one half is a tenth"),
        compare("Left to the owner", predict(**x, cost=10, value=100, bonus=30)["owner"], 56, method="70 in four of five cases"),
        compare("Added by effort", predict(**x, cost=10, value=100, bonus=30)["surplus"], 30, method="0.4 × 100 less 10"),
    ]
