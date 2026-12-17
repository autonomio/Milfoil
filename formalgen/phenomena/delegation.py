"""Delegation and hidden effort."""

from itertools import groupby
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

    rate = (np.nansum(choices, axis=0) + .5) / (np.isfinite(choices).sum(axis=0) + 1)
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
        if not np.isfinite(accepted):
            continue
        weights *= rates if accepted else 1 - rates
        weights /= weights.sum()
    if len(history) < profiles.shape[1]:
        yield float(weights @ profiles[:, len(history)])


def effort_warning(history):
    """Flag elevated forecast error on offers 18–34 from the shared first 17 choices alone."""
    if len(history) != 17 or any(choice not in (0, 1) for choice in history):
        raise ValueError("Give the first 17 choices in order, 0 for easy and 1 for hard.")
    row = table("hard_task")["rows"][0]
    return _warning(row["probability"], row["reward"], history)


def _warning(chances, rewards, history):
    pairs = reversals = 0
    for i in range(17):
        for j in range(17):
            if (chances[i] >= chances[j] and rewards[i] >= rewards[j]
                    and (chances[i] > chances[j] or rewards[i] > rewards[j])):
                pairs += 1
                reversals += int(history[i] < history[j])
    return dict(pairs=pairs, reversals=reversals, elevated=10 * reversals >= pairs)


def _load(past):
    """Hard minus easy choices in the preceding three trials. Missing positions count as zero."""
    import numpy as np

    load = np.column_stack([np.zeros(len(past)), np.nancumsum(2.0 * past - 1, axis=1)])
    load[:, 3:] -= load[:, :-3]
    return load


_STRENGTH = (.5, 1, 1.5, 2)
_EFFECT = (-1 / 3, 0, 1 / 3)
_ADAPTIVE_RIVALS = ["the earlier forecast", "adapting to recent workload alone", "adapting response strength alone",
                    "adapting only during a warning"]


def _logits(profiles):
    import numpy as np

    return np.array(_STRENGTH)[:, None, None] * np.log(profiles / (1 - profiles))


def _mix(totals):
    """Return full, original, workload-only and strength-only forecasts from the same weighted votes."""
    import numpy as np

    # Each entry carries total weight and the weight voting for hard, by case and response strength.
    all_loads, no_load = sum(totals), totals[_EFFECT.index(0)]
    unit = _STRENGTH.index(1)
    mass, hard = np.stack([all_loads.sum(2), no_load[:, :, unit], all_loads[:, :, unit], no_load.sum(2)], axis=1)
    return hard / mass


def _sequence(profiles, history):
    """Score one person's choices in order, updating the weight of each response after each choice."""
    import numpy as np

    end = min(len(history) + 1, profiles.shape[1])
    base = _logits(profiles[:, :end])
    load = _load(np.array([history]))[0, :end]
    totals = []
    for effect in _EFFECT:
        chance = 1 / (1 + np.exp(-base - effect * load))
        observed = np.where(history[:end - 1], chance[:, :, :-1], 1 - chance[:, :, :-1])
        weight = np.ones_like(chance)
        weight[:, :, 1:] = np.where(np.isfinite(history[:end - 1]), observed, 1).cumprod(2)
        totals.append(np.stack([weight.sum(1).T, (weight * chance).sum(1).T]))
    return _mix(totals)


def _adaptive(profiles, past, omit):
    """Batch version of the last step of _sequence, excluding each person's own profile."""
    import numpy as np

    load = _load(past)
    base = _logits(profiles).reshape(-1, profiles.shape[1])
    earlier = base[:, :-1]
    linear = past @ earlier.T
    worked = (past * load[:, :-1]).sum(1, keepdims=True)
    totals = []
    for effect in _EFFECT:
        # Sum log likelihood by the seven possible loads instead of building a person × profile × trial array.
        score = linear + effect * worked
        if effect == 0:
            score -= np.logaddexp(0, earlier).sum(1)
        else:
            for level in range(-3, 4):
                matches = load[:, :-1] == level
                if matches.any():
                    score -= matches @ np.logaddexp(0, earlier + effect * level).T
        weight = np.exp(score)
        weight.reshape(len(past), len(_STRENGTH), -1)[omit[0], :, omit[1]] = 0
        chance = 1 / (1 + np.exp(-base[:, -1] - effect * load[:, -1:]))
        totals.append(np.stack([weight, weight * chance]).reshape(2, len(past), len(_STRENGTH), -1).sum(3))
    return _mix(totals)


def _response_design(terms, choices, simple=False):
    """Offer terms and earlier workload, one design per participant. The full schedule is known in advance."""
    import numpy as np

    p, extra, pay, time = terms.T
    columns = [p, extra, pay, time]
    if not simple:
        columns.extend([p == .5, np.log(extra), p * time, extra * time])
    x = np.column_stack(columns)
    x = (x - x.mean(0)) / x.std(0)
    lag = [_load(choices)[:, :-1] / 2]
    if not simple:
        signed = np.nan_to_num(2 * choices - 1)
        lag.extend(np.pad(signed[:, :-k], ((0, 0), (k, 0))) for k in (1, 2))
    return np.concatenate([np.ones((*choices.shape, 1)), np.broadcast_to(x, (*choices.shape, x.shape[1])),
                           np.stack(lag, axis=2)], axis=2)


def _local_odds(choices, train):
    """Log odds for the offer among other development participants."""
    import numpy as np

    hard = np.zeros_like(choices)
    easy = np.zeros_like(choices)
    hard[train] = choices[train] == 1
    easy[train] = choices[train] == 0
    return np.log((.5 + hard.sum(0) - hard) / (.5 + easy.sum(0) - easy))


def _donors(rows, simple=False):
    """One regularized logistic adjustment per external development participant, using only the first 43 offers."""
    import numpy as np

    terms, choices, train = _trials(rows)
    baseline = _local_odds(choices[:, :43], train)[train]
    y = choices[train, :43]
    x = _response_design(terms[:43], y, simple)
    xt = x.transpose(0, 2, 1)
    coefficients = np.zeros((len(y), x.shape[2], 1))
    for _ in range(10):
        p = 1 / (1 + np.exp(-baseline - (x @ coefficients)[:, :, 0]))
        residual = np.where(np.isfinite(y), y - p, 0)
        curvature = np.where(np.isfinite(y), p * (1 - p), 0)
        hessian = xt @ (x * curvature[:, :, None]) + np.eye(x.shape[2])
        step = np.linalg.solve(hessian, xt @ residual[:, :, None] - coefficients)
        coefficients += np.clip(step, -1, 1)
    return coefficients[:, :, 0].T


def _transfer(terms, choices, baseline, donors, simple=False):
    """Apply the external responses at local offer rates. Only earlier answers can change a donor's weight."""
    import numpy as np

    x = _response_design(terms, choices, simple)
    weights = np.ones((len(choices), donors.shape[1]))
    forecasts = np.empty_like(choices)
    for j, choice in enumerate(choices.T):
        p = 1 / (1 + np.exp(-baseline[:, j, None] - x[:, j] @ donors))
        forecasts[:, j] = (weights * p).sum(1) / weights.sum(1)
        weights *= np.where(choice[:, None] == 1, p, np.where(choice[:, None] == 0, 1 - p, 1))
    return forecasts


def next_effort(history, *, schedule="geaney", transfer=False):
    """Chance of hard work on the next of 43 offers. Optionally average with responses learned in Ohmann."""
    import numpy as np

    if schedule not in ("geaney", "shared"):
        raise ValueError("Choose the geaney or shared offer schedule.")
    rows = table("hard_task")["rows"] if schedule == "geaney" else table("familiar_offers")["rows"]
    if len(history) >= len(rows[0]["hard"]) or any(choice not in (0, 1, None) for choice in history):
        raise ValueError("Give 0 for easy, 1 for hard or None for a missed offer, at most 42 choices.")
    terms, choices, train = _trials(rows)
    profiles = _profiles(terms, choices[train])
    local = float(_sequence(profiles, np.asarray(history, dtype=float))[0, -1])
    if not transfer:
        return local
    past = np.full((1, len(terms)), np.nan)
    past[0, :len(history)] = history
    baseline = _local_odds(np.vstack([choices, past]), train)[-1:]
    external = _transfer(terms, past, baseline, _donors(table("effort_offers")["rows"]))[0, len(history)]
    return float((local + external) / 2)


def _choice_test(data, forecasts, rivals, error, scope, transfer=None, external=None):
    """Keep every choice in the grade. Assess the advance warning separately on the next 17 choices."""
    import numpy as np

    rows = data["rows"]
    _, choices, train = _trials(rows)
    adaptive, original = forecasts[:2]
    alerted = np.array([np.isfinite(history[:17]).all() and _warning(r["probability"], r["reward"], history)["elevated"]
                        for r, history in zip(rows, choices)])
    gated = original.copy()
    gated[alerted, 17:34] = adaptive[alerted, 17:34]
    predictions = np.insert(forecasts, 4, gated, axis=0)
    names = [*_ADAPTIVE_RIVALS, *rivals]
    if external is not None:
        full, simple = external
        predictions = np.concatenate([[(adaptive + full) / 2, full, (adaptive + simple) / 2], predictions])
        names = ["external responses alone", "sharing only offer terms and recent workload", "the local forecast alone", *names]
        adaptive = predictions[0]
    misses = np.sqrt(np.mean((predictions - choices) ** 2, axis=2, where=np.isfinite(choices)))
    errors = {row["participant"]: [miss] for row, miss in zip(rows, misses.T, strict=True)}
    study = versus(errors, rivals=names, unit="participants", error=error,
                   source=data["source"], locator=data["locator"], scope=scope)
    later = np.sqrt(np.mean((adaptive[:, 17:34] - choices[:, 17:34]) ** 2, axis=1))
    eligible = np.isfinite(choices[:, :34]).all(1)
    calibration = np.sort(later[train][eligible[train]])
    unseen = eligible.copy()
    unseen[train] = False

    def warning(cutoff):
        difficult = unseen & (later > cutoff)
        return dict(through=17, until=34, cutoff=float(cutoff), eligible=int(unseen.sum()),
                    flagged=int(sum(unseen & alerted)), high_error=int(sum(difficult)), caught=int(sum(difficult & alerted)))

    study["warning"] = warning(calibration[int(np.ceil(.9 * len(calibration))) - 1])
    if transfer is not None:
        study["transfer"] = warning(transfer)
    return study


def _familiar(rows, *, local_only=False):
    """Fit one familiar sequence. Never learn from a skipped offer."""
    import numpy as np

    predictions = []
    features, answers, train = _trials(rows)
    columns = [(0, 1, 2, 3), (0, 1, 2), (0, 1, 3), (0, 1), (2,), (0,), (1,), ()]

    def fit(indices):
        pool = answers[indices]
        return [_profiles(features[:, use], pool) for use in (columns[:1] if local_only else columns)]

    shared = fit(train)
    for i, choices in enumerate(answers):
        profiles, *others = fit(train[train != i]) if i in train else shared
        forecasts = list(_sequence(profiles, choices))
        if local_only:
            predictions.append(forecasts[:1])
            continue
        forecasts.extend(list(_next(model, choices)) for model in others)
        past = choices[:-1]
        count = np.r_[0, np.isfinite(past).cumsum()]
        previous = np.r_[.5, past[np.isfinite(past)]][count]
        forecasts.extend([profiles.mean(0), previous, (1 + np.r_[0, np.nancumsum(past)]) / (2 + count)])
        predictions.append(forecasts)
    return np.stack(predictions, axis=1)


def _external(data, source):
    import numpy as np

    terms, choices, train = _trials(data["rows"])
    baseline = _local_odds(choices, train)
    return np.array([_transfer(terms, choices, baseline, _donors(source["rows"], simple), simple)
                     for simple in (False, True)])


def _hard_task():
    """Each person counts once. Keep the original result and the replication visible separately."""
    import numpy as np

    original, fresh = table("hard_task"), table("familiar_offers")
    cohorts = groupby(fresh["rows"], key=lambda row: row["participant"].split(":")[0])
    before = _familiar(original["rows"])
    after = np.concatenate([_familiar(list(group)) for _, group in cohorts], axis=1)
    combined = dict(rows=original["rows"] + fresh["rows"], source=original["source"],
                    locator=original["locator"] + " " + fresh["source"] + " " + fresh["locator"])
    options = dict(rivals=["ignoring trial order", "ignoring expected extra pay",
                           "separate effects of chance and prize", "extra pay alone",
                           "chance alone", "prize alone", "a personal offset", "the usual rate at that offer",
                           "the last choice", "the earlier share of hard choices"],
                   error="root mean square error in choice probability",
                   scope="One choice ahead on up to 43 scheduled offers. Fit separately within each cohort. "
                         "Earlier choices update response strength and the effect of recent workload.")
    study = _choice_test(combined, np.concatenate([before, after], axis=1), **options)
    study["original"] = _choice_test(original, before, **options)
    # Freeze the earlier Ohmann development cutoff for the same opening schedule.
    cutoff = .4356536672152738
    study["replication"] = _choice_test(fresh, after, transfer=cutoff, **options)

    # Follow-up on the same split. Share profiles only when all 43 offers match, for every rival too.
    pooled = _familiar(fresh["rows"])
    options["rivals"].append("fitting each cohort separately")
    options["scope"] = "One choice ahead, sharing profiles across cohorts with the same 43 offers. Repeat comparison."
    joint = np.concatenate([before, pooled], axis=1)
    separate = np.concatenate([before[:1], after[:1]], axis=1)
    study["pooled"] = _choice_test(combined, np.concatenate([joint, separate]), **options)
    study["pooled"]["replication"] = _choice_test(fresh, np.concatenate([pooled, after[:1]]), transfer=cutoff, **options)
    # Reverse the transfer on Ohmann, retaining short sessions. Never fit a participant on their own responses.
    other = table("effort_offers").copy()
    other["rows"] = [dict(r, **{k: r[k][:43] for k in ("probability", "reward", "hard")}) for r in other["rows"]]
    groups = groupby(other["rows"], key=lambda row: row["participant"].split(":")[0])
    by_group = np.concatenate([_familiar(list(group), local_only=True) for _, group in groups], axis=1)
    reverse = np.concatenate([_familiar(other["rows"]), by_group])
    forward = np.concatenate([joint, separate])
    shared = _external(fresh, other)
    outward = np.concatenate([_external(original, other), shared], axis=1)
    inward = _external(other, fresh)
    options["scope"] = ("One choice ahead through offer 43. Average local responses with those learned in other studies. "
                        "Each person counts once. Ohmann participants also face a separate unseen-offer test.")
    all_rows = dict(rows=combined["rows"] + other["rows"], source=combined["source"],
                    locator=" ".join([combined["locator"], other["source"], other["locator"]]))
    result = _choice_test(all_rows, np.concatenate([forward, reverse], axis=1),
                          external=np.concatenate([outward, inward], axis=1), **options)
    result["forward"] = _choice_test(combined, forward, external=outward, **options)
    result["replication"] = _choice_test(fresh, np.concatenate([pooled, after[:1]]), external=shared, **options)
    result["reverse"] = _choice_test(other, reverse, external=inward, **options)
    result["previous"] = study
    return result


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
    return float(_sequence(profiles, past)[0, -1])


def _unseen(terms, choices, train, *, adaptive=False):
    """Predict each choice with its offer absent from every profile and its participant absent from the pool."""
    import numpy as np

    predictions = np.full((4, *choices.shape) if adaptive else choices.shape, np.nan)
    for j in range(len(terms)):
        rates = _new_profiles(terms, choices[train], j, terms[:j + 1])
        if adaptive:
            active = np.flatnonzero(np.isfinite(choices[:, j]))
            omit = np.where(active[:, None] == train)
            predictions[:, active, j] = _adaptive(rates, choices[active, :j], omit)
            continue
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
    columns = [(0, 1, 3), (0, 4, 1, 3), (0, 4, 5, 3), (0, 1, 2), (2, 3), (6, 3), (0, 3), (1, 3)]
    forecasts = list(_unseen(terms, choices, train, adaptive=True))
    forecasts.extend(_unseen(extended[:, use], choices, train) for use in columns)
    previous = np.column_stack([np.full(len(choices), .5), choices[:, :-1]])
    forecasts.extend([previous, (.5 + previous.cumsum(1)) / (2 + np.arange(len(terms)))])
    return _choice_test(data, np.array(forecasts),
                        rivals=["separate effects of chance and prize", "a threshold per chance and a shared prize effect",
                                "a threshold per chance and the log of the extra prize", "a forecast without trial order",
                                "expected extra pay and trial order", "expected gross pay and trial order",
                                "chance and trial order", "prize and trial order", "the last choice",
                                "the earlier share of hard choices"],
                        error="root mean square error in choice probability on unseen offers",
                        scope="One choice ahead in two timed tasks, adapting to response strength and recent workload. "
                        "Each fit omits the person and all responses to the current offer. Each person counts once.")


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
