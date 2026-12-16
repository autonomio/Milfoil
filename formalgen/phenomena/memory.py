"""Fading memory and persistence."""

from math import exp, log, log1p

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Fading memory and persistence",
    "native": "Stress relaxes through fast and slow modes, down to a floor that never fades. A second step can follow the first.",
    "relation": "R(t) = floor + (1 − floor)[w exp(−t/τ₁) + (1 − w) exp(−t/τ₂)]. Residual = R(t) + repeat × R(t − repeat_s) "
                "once the second step has come. For power p > 0 replace each exponential by (1 + t/τ)^−p.",
    "inputs": {"fast_weight": "initial fraction", "fast_s": "s", "slow_s": "s", "time_s": "s",
               "floor": "fraction that never fades", "repeat": "size of a second step relative to the first, signed",
               "repeat_s": "s from the first step to the second", "power": "decay exponent, 0 for exponential modes"},
    "outputs": {"residual": "fraction of the stress right after the first step", "stress_rate": "normalized change per second"},
    "domain": "Weight and floor in [0,1], 0 < fast_s ≤ slow_s, time_s and repeat_s ≥ 0, repeat at most 1000 in size. "
              "Nonnegative power. Steps add up without changing the fading itself.",
    "example": {"fast_weight": 0.4, "fast_s": 1, "slow_s": 5, "time_s": 3, "floor": 0, "repeat": 0, "repeat_s": 0, "power": 0},
    "transfers": [{
        "target": "Memory retention",
        "mapping": "For power decay, multiply the last share remembered by the ratio of the later to the earlier residual.",
        "limit": "Testable forgetting hypothesis only. No rehearsal, reinforcement or individual calibration.",
    }],
    "sources": [
        "https://cts-d10resmod-prd.oit.umn.edu/pdf/mndot-2007-43.pdf#page=53",
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(fast_weight, fast_s, slow_s, time_s, floor=0, repeat=0, repeat_s=0, power=0):
    if (not 0 <= fast_weight <= 1 or not 0 < fast_s <= slow_s or min(time_s, repeat_s) < 0 or not 0 <= floor <= 1
            or abs(repeat) > 1000 or power < 0):
        raise ValueError(SPEC["domain"])

    def trace(t):
        if power:
            a = fast_weight * exp(-power * log1p(t / fast_s))
            b = (1 - fast_weight) * exp(-power * log1p(t / slow_s))
            return floor + (1 - floor) * (a + b), -(1 - floor) * power * (a / (fast_s + t) + b / (slow_s + t))
        a = fast_weight * exp(-t / fast_s)
        b = (1 - fast_weight) * exp(-t / slow_s)
        return floor + (1 - floor) * (a + b), -(1 - floor) * (a / fast_s + b / slow_s)

    residual, rate = trace(time_s)
    if repeat and time_s >= repeat_s:
        second = trace(time_s - repeat_s)
        residual, rate = residual + repeat * second[0], rate + repeat * second[1]
    return dict(residual=residual, stress_rate=rate)


def sample(r):
    fast = r.uniform(.1, 5)
    return dict(fast_weight=r.random(), fast_s=fast, slow_s=fast * r.uniform(1, 20), time_s=r.uniform(0, 20),
                floor=r.choice([0, r.uniform(0, .5)]), repeat=r.choice([0, r.uniform(-1, 1)]), repeat_s=r.uniform(0, 10),
                power=r.choice([0, r.uniform(.05, 2)]))


def own_test():
    def loses(age, **modes):
        """Share lost over the next second by a trace of this age."""
        now, then = (predict(time_s=t, **modes)["residual"] for t in (age, age + 1))
        return 1 - then / now

    two, one = dict(fast_weight=.4, fast_s=1, slow_s=5), dict(fast_weight=.4, fast_s=2, slow_s=2)
    return [
        shows("Of two equally strong traces the older fades more slowly", loses(3, **two), "<", loses(0, **two)),
        shows("With a single time scale age makes no difference", loses(3, **one), "=", loses(0, **one)),
    ]


def invariants():
    def start(x):
        return predict(**x | dict(time_s=0, repeat=0))["residual"], 1

    def separate(x):
        first = predict(**x | dict(repeat=0))["residual"]
        gone = x["time_s"] - x["repeat_s"]
        second = predict(**x | dict(repeat=0, time_s=gone))["residual"] if gone >= 0 else 0
        return predict(**x)["residual"], first + x["repeat"] * second

    def unit(x):
        return (predict(**x | {k: 60 * x[k] for k in ("fast_s", "slow_s", "time_s", "repeat_s")})["residual"],
                predict(**x)["residual"])

    return [holds("Initial normalized stress equals one", sample, start),
            holds("The effects of separate steps add", sample, separate),
            holds("Measuring every time in another unit changes no fraction", sample, unit)]


def _forecast(times, shares, at, two):
    """Fit the start and one or two fading traces by least squares over a grid of time scales. Read them off at `at`."""
    import numpy as np

    times, shares = np.array(times), np.array(shares)
    scales = np.geomspace(max(times[times > 0].min() / 3, 1e-3), 30 * times[-1], 39)
    fade = np.exp(-times / scales[:, None])
    fast, slow = np.triu_indices(39, 1) if two else (np.arange(39),) * 2
    aa, bb = ((fade[i] ** 2).sum(1) for i in (fast, slow))
    ab, ay, by = (fade[fast] * fade[slow]).sum(1), fade[fast] @ shares, fade[slow] @ shares
    alone, best = [(ay / np.where(aa > 0, aa, 1), 0 * ay), (0 * by, by / np.where(bb > 0, bb, 1))], None
    if two:
        area = aa * bb - ab ** 2
        safe = np.where(area > 1e-12 * aa * bb, area, np.inf)
        a, b = (bb * ay - ab * by) / safe, (aa * by - ab * ay) / safe
        alone.append((np.where(np.minimum(a, b) >= 0, a, 0), np.where(np.minimum(a, b) >= 0, b, 0)))
    for a, b in alone:
        off = ((a[:, None] * fade[fast] + b[:, None] * fade[slow] - shares) ** 2).sum(1)
        i = int(off.argmin())
        if best is None or off[i] < best[0]:
            best = off[i], float(a[i]), float(b[i]), float(scales[fast[i]]), float(scales[slow[i]])
    _, a, b, quick, lasting = best
    return (a + b) * predict(a / (a + b), quick, lasting, at)["residual"] if a + b else 0


def evidence():
    """Predict the last share remembered from the previous share and the elapsed delays in seconds."""
    def retained(time):
        return predict(1, 1, 1, time, power=.08)["residual"]

    two_modes = "two fitted exponential traces"
    errors, data = {}, table("memory")
    for row in data["rows"]:
        errors[row["paper"]] = [
            [100 * abs(guess - shares[-1]) for guess in (
                shares[-2] * retained(times[-1]) / retained(times[-2]),
                *(_forecast(times[:-1], shares[:-1], times[-1], two) for two in (True, False)), shares[-2])]
            for times, shares in row["curves"]]
    return [versus(errors, rivals=[two_modes, "one trace with a single time scale", "the share at the delay before"],
                   variants={"lens": dict(power=.08, fast_s=1, slow_s=1, floor=0, repeat=0), two_modes: dict(power=0)},
                   unit="memory studies",
                   error="points off the share remembered", source=data["source"], locator=data["locator"], gives="residual", times=(.01,),
                   scope="Human memory. Development papers set a common exponent of 0.08 with a one-second scale. From the "
                         "last known share the power law forecasts the share at the final delay.")]


def checks():
    return [
        compare("Initial rate", predict(0.5, 1, 2, 0)["stress_rate"], -0.75,
                method="two initial rates in equal proportions"),
        compare("Single time scale", predict(0.25, 2, 2, 2)["residual"], 0.36787944117144233,
                method="one e-fold independent of mixture weights"),
        compare("Two retention half-lives", predict(0.5, 1, 2, 2 * log(2))["residual"], 0.375,
                method="mean of one quarter and one half"),
        compare("Floor and a second step", predict(1, 1, 1, 2 * log(2), floor=.2, repeat=.5, repeat_s=log(2))["residual"], .7,
                method="two tenths plus a quarter of eight tenths, and half of two tenths plus half of eight tenths"),
    ]
