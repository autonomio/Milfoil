"""Reaction and conversion."""

from math import exp, expm1, log
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Reaction and conversion",
    "native": "A closed vessel converts A into B with a constant first-order rate. B may also turn back into A.",
    "relation": "dA/dt = −kA + rB with A + B fixed. One way, A(t) = A₀ exp(−kt) and B(t) = B₀ + A₀(1 − exp(−kt)). "
                "With a way back both settle where kA = rB.",
    "inputs": {"initial_a": "mol", "initial_b": "mol", "rate": "1/s", "time": "s", "reverse": "1/s"},
    "outputs": {"a": "mol", "b": "mol", "converted": "mol"},
    "domain": "All inputs nonnegative. One product per reactant and constant volume.",
    "example": {"initial_a": 8, "initial_b": 1, "rate": 0.2, "time": 5, "reverse": 0},
    "transfers": [{
        "target": "Outstanding and completed tasks",
        "mapping": "Initial tasks become completed with an independent, constant hazard per second. "
                   "Outputs are expected counts.",
        "limit": "No new arrivals, blocking, rework or shared limit on the number of workers.",
    }],
    "sources": [
        "https://openstax.org/books/chemistry/pages/12-4-integrated-rate-laws",
    ],
}


@finite_inputs(SPEC)
def predict(initial_a, initial_b, rate, time, reverse=0):
    if min(initial_a, initial_b, rate, time, reverse) < 0:
        raise ValueError(SPEC["domain"])
    if not reverse:
        exponent = -rate * time
        converted = -initial_a * expm1(exponent)
        return dict(a=initial_a * exp(exponent), b=initial_b + converted, converted=converted)
    both = rate + reverse
    gap = (initial_a * rate - initial_b * reverse) / both  # Distance of A from its balance.
    converted = -gap * expm1(-both * time)
    return dict(a=initial_a - converted, b=initial_b + converted, converted=converted)


def sample(r):
    return dict(initial_a=r.uniform(0, 10), initial_b=r.uniform(0, 10), rate=r.uniform(0, 2), time=r.uniform(0, 10),
                reverse=r.choice([0, r.uniform(0, 2)]))


def own_test():
    one, two = (predict(a, 0, .2, 5) for a in (8, 16))
    late = [predict(8, 1, .2, 500, reverse=r) for r in (0, .1)]
    return [
        shows("Twice the reactant gives twice the product", two["b"], "=", 2 * one["b"]),
        shows("One way, no reactant is left in the end", late[0]["a"], "<", 1e-30),
        shows("With a way back the two settle at a fixed ratio", late[1]["b"] / late[1]["a"], "=", 2),
    ]


def invariants():
    def total(x):
        y = predict(**x)
        return y["a"] + y["b"], x["initial_a"] + x["initial_b"]

    def halves(x):
        half = x | dict(time=x["time"] / 2)
        y = predict(**half)
        return predict(**half | dict(initial_a=y["a"], initial_b=y["b"]))["a"], predict(**x)["a"]

    return [holds("Sum of amounts fixed", sample, total),
            holds("Two half intervals equal one whole interval", sample, halves)]


def _profiles(before, high, middle, low, after, tick=0):
    """Infer a week from its endpoints, the mean in between and two bordering readings."""
    import numpy as np

    drop = high - low
    share = np.clip((middle - low) / drop, 0, 1)
    back = share > .5 + 1e-10
    r = np.where(back, 1 - share, share)
    left, right = (before - high) / drop, (low - after) / drop
    left, right = np.where(back, right, left), np.where(back, left, right)

    # Daily losses are proportional to 1, p, ..., p^5 where p = exp(-rate).
    # A loss on transition j (zero based) leaves j interior days above the minimum.
    # Work backwards for late losses. After weighting the ends the ratio
    # may exceed one, equivalent to a decay in the opposite direction.
    def curve(weights):
        lo, hi = np.zeros_like(r), np.full_like(r, 2.)
        for _ in range(36):
            p = (lo + hi) / 2
            losses = weights * p ** np.arange(6)
            late = (losses * np.arange(6)).sum(1, keepdims=True) > 5 * r * losses.sum(1, keepdims=True)
            lo, hi = np.where(late, lo, p), np.where(late, p, hi)
        return p, 1 - losses.cumsum(axis=1)[:, :-1] / losses.sum(1, keepdims=True)

    p, plain = curve(1.)
    # Compare each bordering drop with one more day at the same rate.
    def gap(actual, expected):
        return np.tanh(np.arcsinh(actual / .05) - np.arcsinh(expected / .05))

    first, last = (1 - plain[:, :1]) / np.maximum(.02, p), p * plain[:, -1:]
    a, b = gap(left, first), gap(right, last)
    # A change smaller than two gauge steps gives only weak evidence of a rate change.
    def weight(signal, expected):
        strength = np.minimum(1, expected / np.maximum(2 * tick / drop, 1e-10))
        return np.exp(.5 * signal * strength)

    weights = np.ones((len(r), 6))
    weights[:, :1], weights[:, -1:] = weight(a, first), weight(b, last)
    _, adjusted = curve(weights)

    t = np.arange(1, 6) / 6
    arc = 1 - t - (.5 - r) * t * (1 - t) / (t * (1 - t)).mean()
    features = np.column_stack((r, .025 * drop / high, .025 * a, .025 * b, .2 * back, .025 * (low == 0)))
    return features, (adjusted, plain, arc, np.broadcast_to(r, plain.shape), np.zeros_like(plain))


def _restore(values, share):
    """Project onto the five bounded values with the given mean."""
    import numpy as np

    for _ in range(5):
        values = np.clip(values, 0, 1)
        gap = 5 * share - values.sum(1, keepdims=True)
        free = np.where(gap > 0, values < 1, values > 0)
        values = values + free * gap / np.maximum(1, free.sum(1, keepdims=True))
    return np.clip(values, 0, 1)


def _gauge(before, high, volume, low, after):
    """One litre per second is .0864 ML per day. Use only the five reported quantities."""
    import numpy as np

    units = np.column_stack((before, high, volume, low, after)) / .0864
    whole = np.all(abs(units - np.rint(units)) < 1e-5, axis=1, keepdims=True)
    return .0864 * (whole & (np.rint(units[:, 1:2]) > np.rint(units[:, 3:4])))


def _round_week(values, tick, drop):
    """If the readings fit a whole number of steps, round while preserving their sum."""
    import numpy as np

    steps = values * drop / np.where(tick > 0, tick, 1)
    whole = np.floor(steps)
    extra = np.rint((steps - whole).sum(1, keepdims=True))
    order = np.argsort(whole - steps, axis=1, kind="stable")
    take = np.argsort(order, axis=1) < extra
    return np.where(tick > 0, (whole + take) * tick / drop, values)


def _weeks(rows):
    import numpy as np

    region = np.repeat([row["region"] for row in rows], [len(row["weeks"]) for row in rows])
    flow = np.concatenate([row["weeks"] for row in rows])
    before, high, low, after = np.hsplit(flow[:, [0, 1, -2, -1]], 4)
    seen = flow[:, 2:-2]
    volume = flow[:, 1:-1].sum(1, keepdims=True)
    tick = _gauge(before, high, volume, low, after)
    features, curves = _profiles(before, high, (volume - high - low) / 5, low, after, tick)
    fraction = (seen - low) / (high - low)
    truth = np.where(features[:, 4:5] > 0, 1 - fraction[:, ::-1], fraction)
    return region, features, curves, truth, (high - low) / high, tick, high - low


def _neighbors(inputs, bank):
    """The 160 closest development weeks, in small batches to bound memory."""
    import numpy as np

    if len(bank) < 160:
        raise ValueError("Need at least 160 reference weeks.")
    # A difference in either the mean or the direction bounds the distance from below.
    order = np.lexsort((inputs[:, 0], inputs[:, 4]))
    for start in range(0, len(inputs), 128):
        batch = order[start:start + 128]
        group = inputs[batch]
        radius = .025
        while True:
            eligible = np.flatnonzero((bank[:, 0] >= group[:, 0].min() - radius)
                                      & (bank[:, 0] <= group[:, 0].max() + radius)
                                      & (bank[:, 4] >= group[:, 4].min() - radius)
                                      & (bank[:, 4] <= group[:, 4].max() + radius))
            distances = sum((x[:, None] - ref) ** 2 for x, ref in zip(group.T, bank[eligible].T))
            if len(eligible) >= 160 and np.all((distances < radius ** 2).sum(1) >= 160):
                break
            radius *= 2
        # Break ties at the cutoff by the order of the reference weeks.
        limit = np.partition(distances, 159, axis=1)[:, 159:160]
        closer = distances < limit
        tied = distances == limit
        take = closer | (tied & (tied.cumsum(1) <= 160 - closer.sum(1, keepdims=True)))
        ids = np.nonzero(take)[1].reshape(len(batch), 160)
        weights = (.001 + np.sqrt(np.take_along_axis(distances, ids, axis=1))) ** -2
        yield batch, eligible[ids], weights


def _calibrate(features, curves, bank, residuals):
    """Add the weighted median miss for each day, then restore the weekly volume."""
    import numpy as np

    results = [np.empty_like(curve) for curve in curves]
    for batch, ids, weights in _neighbors(features, bank):
        for result, curve, misses in zip(results, curves, residuals):
            values = misses[ids].transpose(0, 2, 1).copy()
            order = values.argsort()
            w = np.take_along_axis(weights[:, None, :], order, axis=2)
            rank = np.argmax(w.cumsum(2) >= .5 * w.sum(2, keepdims=True), axis=2)
            index = np.take_along_axis(order, rank[:, :, None], axis=2)
            correction = np.take_along_axis(values, index, axis=2)[:, :, 0]
            result[batch] = _restore(curve[batch] + correction, features[batch, :1])
    return results


def recession_week(before, high, volume, low, after):
    """Return seven daily volumes in ML from a dry week's total, Monday high, Sunday low and adjacent days."""
    import numpy as np

    readings = np.array([before, high, volume, low, after], dtype=float)
    if readings.shape != (5,) or not np.isfinite(readings).all() or readings.min() < 0:
        raise ValueError("Supply finite nonnegative volumes in ML.")
    before, high, volume, low, after = readings.tolist()
    if high <= low or not high + 6 * low <= volume <= 6 * high + low:
        raise ValueError("Supply nonnegative daily volumes, a higher Monday than Sunday and a compatible weekly total.")
    if max(readings) > np.finfo(float).max / 100 * min(1., high - low):
        raise ValueError("Volumes too large relative to the weekly decline.")
    rows = [row for row in table("recessions")["rows"] if row["since_2000"] and not held_back(row["region"])]
    _, bank, profiles, truth, *_ = _weeks(rows)
    tick = _gauge(*readings)
    known = np.array([before, high, (volume - high - low) / 5, low, after])[:, None, None]
    features, curves = _profiles(*known, tick)
    middle, = _calibrate(features, curves[:1], bank, [truth - profiles[0]])
    middle = _restore(_round_week(middle, tick, high - low), features[:, :1])
    if features[0, 4]:
        middle = 1 - middle[:, ::-1]
    return [high, *(low + (high - low) * middle[0]).tolist(), low]


def _recessions(rows):
    """Keep a whole river region together when estimating the day-by-day correction."""
    from hashlib import sha256
    import numpy as np

    names, features, curves, seen, delta, tick, drop = _weeks(rows)
    # Earlier decades test transfer back in time. Never use them for calibration.
    recent = np.repeat([row["since_2000"] for row in rows], [len(row["weeks"]) for row in rows])
    folds = np.array([5 if held_back(k) else sha256(("fit" + k).encode()).digest()[0] % 5 for k in names])
    estimates = [np.empty_like(seen) for _ in curves]
    for fold in range(6):
        ref, test = recent & (folds < 5) & (folds != fold), folds == fold
        results = _calibrate(features[test], [q[test] for q in curves], features[ref],
                             [seen[ref] - q[ref] for q in curves])
        for column, result in zip(estimates, results):
            column[test] = result

    # Measure the direct one-rate output separately, in forward time.
    t = np.arange(1, 6) / 6
    remaining = (1 - delta) ** t
    actual = 1 - delta + delta * np.where(features[:, 4:5] > 0, 1 - seen[:, ::-1], seen)
    misses = [delta * abs(seen - _restore(_round_week(q, tick, drop), features[:, :1])) for q in estimates]
    values = np.stack([misses[0], abs(remaining - actual), abs(1 - t * delta - actual),
                       misses[-1], *misses[1:-1], delta * abs(seen - _round_week(curves[1], tick, drop))], axis=-1)
    errors = {}
    for name, days in zip(names, 100 * values):
        errors.setdefault(str(name), []).extend(days.tolist())
    return errors


def evidence():
    """Keep the original concentration forecasts and compare daily flows in the same units of peak loss."""
    import numpy as np

    errors, data = {}, table("conversion")
    single = "one rate for the entire amount"

    def mixture(rate, time):
        return predict(.8, 0, rate, time)["a"] + predict(.2, 0, .3 * rate, time)["a"]

    # Time since the first measurement and the share of it that is left.
    curves = {row["person"]: ([t - row["time"][0] for t in row["time"]], [c / row["concentration"][0] for c in row["concentration"]])
              for row in data["rows"]}
    for person, (t, c) in curves.items():
        middle = (len(t) - 1) // 2
        if c[middle] >= 1:
            continue
        alike = [curve for other, curve in curves.items()
                 if other != person and other.rsplit(" ", 1)[0] == person.rsplit(" ", 1)[0] and not held_back(other)]
        rate, slope = log(1 / c[middle]) / t[middle], (1 - c[middle]) / t[middle]
        lo, hi = rate, rate / .3
        for _ in range(50):
            mid = (lo + hi) / 2
            if mixture(mid, t[middle]) > c[middle]:
                lo = mid
            else:
                hi = mid
        errors[person] = [[100 * abs(guess - left) for guess in (
            mixture(mid, s), predict(1, 0, rate, s)["a"], max(0, 1 - slope * s), mean(float(np.interp(s, *curve)) for curve in alike))]
            for s, left in zip(t[middle + 1:], c[middle + 1:])]
        # A change in the weekly profile leaves the concentration estimate unchanged.
        for case in errors[person]:
            case.extend([case[0]] * 4)
    rivers = table("recessions")
    errors.update(_recessions(rivers["rows"]))
    return [versus(errors, rivals=[single, "a straight decline", "similar observations elsewhere",
                                   "the same rate at both edges of the week", "a quadratic with the same volume",
                                   "a flat profile for the five missing days", "a fixed rate without local correction"],
                   unit="people or river regions", variants={single: {}}, error="% of the peak off",
                   source=data["source"] + " and " + rivers["source"], locator=data["locator"] + ". " + rivers["locator"],
                   gives="a", times=(.01, "initial_a"),
                   scope="Late concentrations for four drugs still use an 80/20 mixture with rate ratio 0.3. "
                         "The gain needs river reconstruction from weekly extrema, total and both adjacent days. "
                         "Use similar weeks in 2000–21 development regions. No advance river forecast. "
                         "The direct range uses the single rate alone.")]


def checks():
    return [
        compare("Two half-lives", predict(8, 0, log(2), 2)["a"], 2,
                method="halve eight twice"),
        compare("Conserved amount", predict(8, 1, log(2), 2)["b"], 7,
                method="nine total less two unconverted"),
        compare("Expected completions", predict(100, 0, log(2), 1)["converted"], 50,
                method="one half of the tasks finish by their median time"),
        compare("Balance of a two-way reaction", predict(0, 9, 2, 1e3, reverse=1)["a"], 3,
                method="one third of nine moles where 2A = B"),
    ]
