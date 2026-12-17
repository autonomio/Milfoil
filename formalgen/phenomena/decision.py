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


def _sigmoid(z):
    import numpy as np

    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def _fit(x, y, starts, center):
    """Ridge logistic fits, one per contiguous block. Shrink the four log odds coefficients toward center."""
    import numpy as np

    weights = np.broadcast_to(center, (len(starts), x.shape[1])).copy()
    people = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(y))))
    pairs = x[:, :, None] * x[:, None, :]
    for _ in range(25):
        p = _sigmoid((x * weights[people]).sum(1))
        grad = np.add.reduceat((y - p)[:, None] * x, starts) - 2 * (weights - center)
        if np.max(abs(grad)) < 1e-8:
            return weights
        info = np.add.reduceat((p * (1 - p))[:, None, None] * pairs, starts) + 2 * np.eye(x.shape[1])
        step = np.linalg.solve(info, grad[:, :, None])[:, :, 0]
        weights += step / np.maximum(1, np.max(abs(step), axis=1, keepdims=True))
    raise ValueError("The choice fit did not converge.")


def _features(rows):
    import numpy as np

    last, gap, excess, recent = rows[:, :4].T
    return np.column_stack([last, np.tanh(gap / 10), excess / 3, np.tanh(recent / 10)])


def _policy(x, y, sizes, v, counts):
    import numpy as np

    start = np.cumsum([0, *sizes[:-1]])
    pooled = _fit(x, y, [0], np.zeros(x.shape[1]))[0]
    personal = _fit(x, y, start, pooled)
    return _sigmoid((np.repeat(personal, counts, axis=0) * v).sum(1)), _sigmoid(v @ pooled)


def next_choice(history, situations):
    """Estimate the chance of A on the next play for each player, in the same order as their histories.

    A row gives the last pick (+1 for A, -1 for B), mean points on A minus B, free picks of A minus B,
    and the last reward minus the other option's mean, signed by the last pick. Append 1 for choosing
    A next or 0 for B in the training rows only. Include forced rewards in the means. This empirical
    policy is for choices two through six in the Horizon Task, with A the option initially shown once.
    """
    import numpy as np

    if len(history) == 0 or len(history) != len(situations) or any(not len(rows) for rows in history):
        raise ValueError("Give each player a nonempty history and a current situation.")
    train, now = np.concatenate(history, dtype=float), np.asarray(situations, dtype=float)
    for a, length in ((train, 5), (now, 4)):
        if (a.ndim != 2 or a.shape[1] != length or not np.isfinite(a).all() or not np.isin(a[:, 0], [-1, 1]).all()
                or not np.isin(a[:, 2], range(-5, 6)).all()):
            raise ValueError("Give finite rows, a signed last pick and an integer pick difference from -5 to 5.")
    if not np.isin(train[:, 4], [0, 1]).all():
        raise ValueError("Observed choices must be zero or one.")
    rates, _ = _policy(_features(train), train[:, 4], list(map(len, history)), _features(now), [1] * len(now))
    return rates.tolist()


def _next_rates(histories, cells, elsewhere):
    """Mean of the one-step probabilities within each observed situation, before looking at its outcome."""
    from itertools import combinations
    import numpy as np

    train, test = zip(*histories)
    early, late = np.concatenate(train), np.concatenate(test)
    x, v = _features(early), _features(late)
    y = early[:, 4]
    sizes, counts = list(map(len, train)), list(map(len, test))
    labels, index, n = np.unique(late[:, 4], return_inverse=True, return_counts=True)
    ids, actual, b, a = np.asarray(cells).T
    if not np.array_equal(ids, labels):
        raise ValueError("The reported cells must match the test situations.")

    def rates(values):
        return np.bincount(index, values) / n

    earlier = np.add.reduceat(y, np.cumsum([0, *sizes[:-1]])) / sizes
    personal, pooled = _policy(x, y, sizes, v, counts)
    rivals = {
        "one policy for the whole group": rates(pooled),
        "repeating the last pick": rates((1 + v[:, 0]) / 2),
        "the higher sample mean": rates((1 + np.sign(v[:, 1])) / 2),
        "the player's earlier rate": rates(np.repeat(earlier, counts)),
        "the earlier rate in this situation": a / np.maximum(a + b, 1) + .5 * (a + b == 0),
        "the usual rate in this situation elsewhere": elsewhere,
        "shrinking earlier counts toward other groups": (a + 10 * elsewhere) / (a + b + 10),
        "an even split": np.full(len(n), .5),
    }
    names = ["last pick", "bounded mean advantage", "free pick difference", "bounded last reward",
             "mean advantage", "last reward"]
    # All smaller subsets, also allowing either reward contrast to enter linearly.
    train = np.column_stack([x, early[:, 1] / 10, early[:, 3] / 10])
    test = np.column_stack([v, late[:, 1] / 10, late[:, 3] / 10])
    for design in ((0, 1, 2, 3), (0, 4, 2, 3), (0, 1, 2, 5), (0, 4, 2, 5)):
        for size in (1, 2, 3):
            for cols in combinations(design, size):
                label = ", ".join(names[j] for j in cols)
                if cols == (1, 2, 3):
                    label = "the same policy without the last pick"
                if label in rivals:
                    continue
                each, all_players = _policy(train[:, cols], y, sizes, test[:, cols], counts)
                rivals[label] = rates(each)
                rivals[label + " pooled"] = rates(all_players)
    return actual / n, rates(personal), rivals


def evidence():
    """The Horizon Task. Forecast opening choices and the rates on the next five decisions."""
    import numpy as np

    data, steps = table("horizons"), table("horizon_steps")
    short, long = ({row["sample"]: 100 * row[name] for row in data["rows"]} for name in ("one_left", "six_left"))
    more = predict(.6, 1, 1, 6)["advantage"] > predict(.6, 1, 1, 1)["advantage"]
    rise = mean(long[k] - short[k] for k in short if not held_back(k)) if more else 0
    previous = ["the same share however many choices are left", "the usual share elsewhere with six left"]
    original = {k: [[abs(guess - long[k]) for guess in (short[k] + rise, short[k], usual(long, k))]] for k in short}
    unit = "Horizon Task groups"
    opening = versus(original, rivals=previous, unit=unit, error="points off the share with six left",
                     source=data["source"], locator=data["locator"], scope="Only the direction comes from the theorem. "
                     "Development groups set the size of the rise. Payoffs in the task are points.")
    priors = {r["sample"]: {i: (a + 1) / (a + b + 2) for i, _, b, a in r["cells"]}
              for r in steps["rows"] if not held_back(r["sample"])}
    errors = {k: [] for k in short}
    methods = []
    for r in steps["rows"]:
        k = r["sample"]
        elsewhere = np.array([mean(v.get(i, .5) for j, v in priors.items() if j != k) for i, *_ in r["cells"]])
        actual, lens, rivals = _next_rates(r["histories"], r["cells"], elsewhere)
        if not methods:
            methods = list(rivals)
        guesses = np.column_stack([lens, *(rivals[name] for name in methods)]) * 100
        for y, row in zip(actual * 100, guesses):
            errors[k].append([abs(value - y) for value in (row[0], short[k] + rise, short[k], usual(long, k), *row[1:])])
    # Each source keeps its original opening forecast, including all six without further choices.
    for k, cases in errors.items():
        first, same, other = original[k][0]
        cases.append([first, first, same, other] + [first] * len(methods))
    study = versus(errors, rivals=["the original opening forecast", *previous, *methods], unit=unit,
                   error="points off the share choosing the option initially shown once", source=data["source"],
                   locator=data["locator"] + ". " + steps["locator"],
                   scope="The gain needs later choices in the same game and a calibration half for each player. "
                         "The policy is empirical. It predicts one choice ahead given the observed history, with "
                         "errors scored by group and situation. The opening forecast alone remains inconclusive. "
                         "Many groups come from the same laboratories.")
    return [study | dict(cases="choice rates", opening=opening, calibrated="each player’s earlier games")]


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
