"""A sampled two-state transition with memory."""

from math import log
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


FILM = "https://doi.org/10.1038/s41598-018-23412-4"
SPEC = {
    "basis": "rule",
    "title": "Phase transition and hysteresis",
    "native": "An ideal relay models a jump between two regimes. It does not predict phase equilibria or kinetics. A sensor or "
              "a process that lags behind a moving signal widens the loop.",
    "relation": "Above upper + rate × lag set state to 1. Below lower − rate × lag set it to 0. Otherwise retain previous, "
                "including at equality.",
    "inputs": {"signal": "sample in a common unit", "lower": "signal units", "upper": "signal units",
               "previous": "prior state, 0 or 1", "rate": "speed of the sweep, signal units/s", "lag_s": "s of lag"},
    "outputs": {"state": "new regime, 0 or 1", "switched": "1 for a transition, 0 otherwise",
                "width": "signal units between switching up and switching down"},
    "domain": "lower ≤ upper, previous in {0, 1}, nonnegative rate and lag. Supply each sample in order, carrying state forward.",
    "example": {"signal": 55, "lower": 52.8, "upper": 57.6, "previous": 1, "rate": 0, "lag_s": 0},
    "transfers": [
        {"target": "Heating thermostat", "mapping": "Use heat.temperature_K and limits in K. State 0 powers the heater.",
         "limit": "Model only. The heater holds constant power between samples. No sensor delay."},
        {"target": "asyncio write flow control",
         "mapping": "Use buffered bytes, lower = low watermark + 1 byte and upper = high watermark. State 1 pauses writes.",
         "limit": "Model only. Integer byte counts with nonnegative watermarks at least two bytes apart. No timing model."},
    ],
    "sources": [FILM, "https://build.openmodelica.org/Documentation/Modelica.Blocks.Logical.Hysteresis.html",
                "https://docs.python.org/3/library/asyncio-protocol.html#asyncio.BaseProtocol.pause_writing"],
}


@finite_inputs(SPEC)
def predict(signal, lower, upper, previous, rate=0, lag_s=0):
    if lower > upper or previous not in (0, 1) or min(rate, lag_s) < 0:
        raise ValueError(SPEC["domain"])
    late = rate * lag_s
    state = 1 if signal > upper + late else 0 if signal < lower - late else int(previous)
    return {"state": state, "switched": int(state != previous), "width": upper - lower + 2 * late}


def sample(r):
    lower = r.uniform(-10, 10)
    return dict(signal=r.uniform(-15, 20), lower=lower, upper=lower + r.choice([0, r.uniform(0, 8)]), previous=r.randint(0, 1),
                rate=r.choice([0, r.uniform(0, 2)]), lag_s=r.uniform(0, 2))


def own_test():
    above, below = (predict(55, 52.8, 57.6, previous)["state"] for previous in (1, 0))
    real, lagging = (dict(lower=a, upper=b) for a, b in ((52.8, 57.6), (55, 55)))
    fast, slow = ([predict(55, **loop, previous=0, rate=speed, lag_s=1)["width"] for loop in (real, lagging)]
                  for speed in (2, .01))
    return [
        shows("Held at the same point, the two approaches stay in different states", above, ">", below),
        shows("A loop made by lag alone all but closes in a slow sweep", slow[1], "<", .1 * fast[1]),
        shows("A real one stays open", slow[0], ">", .5 * fast[0]),
    ]


def invariants():
    def between(x):
        inside = x["lower"] + (x["upper"] - x["lower"]) * (x["signal"] + 15) / 35
        return predict(**x | dict(signal=inside))["state"], x["previous"]

    def mirror(x):
        other = x | dict(signal=-x["signal"], lower=-x["upper"], upper=-x["lower"], previous=1 - x["previous"])
        return predict(**other)["state"], 1 - predict(**x)["state"]

    def still(x):
        once = predict(**x)["state"]
        return predict(**x | dict(previous=once))["state"], once

    return [holds("State persists between thresholds", sample, between),
            holds("Exchanging the two regimes and the sign of the signal exchanges the answer", sample, mirror),
            holds("Holding the signal still changes nothing further", sample, still)]


def evidence():
    """Shape memory alloys change on heating and change back on cooling. Half of each paper's alloys give the loop width."""
    errors, data = {}, table("hysteresis")
    papers = {row["paper"]: [((a + b) / 2, c, (c + d) / 2) for a, b, c, d in row["alloys"]] for row in data["rows"]}
    wide = {paper: mean(warm - cold for cold, _, warm in turns) for paper, turns in papers.items()}
    offsets = {paper: mean(start - cold for cold, start, _ in turns) for paper, turns in papers.items()}
    for paper, turns in papers.items():
        half = len(turns) // 2
        width = mean(warm - cold for cold, _, warm in turns[:half])
        own = mean(start - cold for cold, start, _ in turns[:half])
        offset = .4 * own + .6 * usual(offsets, paper)
        errors[paper] = [[abs(guess - cold) for guess in (start - offset, warm - width, warm, warm - usual(wide, paper))]
                         for cold, start, warm in turns[half:]]
    return [versus(errors, rivals=["the paper's mean width", "one switching point in both directions",
                                   "the usual loop width of other papers"], unit="papers",
                   error="°C off",
                   source=data["source"], locator=data["locator"],
                   scope="Cooling midpoint from heating onset. The width includes half of the heating span. The remaining "
                         "offset gives 40 % weight to the first half of the paper and 60 % to other development papers.")]


def observations():
    # Reported transmittance derivative peaks anchor an idealized two-state relay.
    example = SPEC["example"]
    return dict(kind="calibration", source=FILM, locator="Table 1, VO2 film V-A",
                scope="Calibration only. The states at 55 °C are predictions, not measurements.",
                cooling_C=example["lower"], heating_C=example["upper"], reported_width_K=4.8,
                at_55_C_after_heating=predict(**dict(example, previous=0))["state"],
                at_55_C_after_cooling=predict(**example)["state"])


def checks():
    from . import heat

    film = observations()
    cases = [compare("Film V-A transition width in K", film["heating_C"] - film["cooling_C"],
                     film["reported_width_K"], method="heating minus cooling peaks in Table 1")]
    for prior, expected in enumerate(((0, 0, 0, 0, 1), (0, 1, 1, 1, 1))):
        states = [predict(x, -1, 1, prior)["state"] for x in range(-2, 3)]
        errors = sum(a != b for a, b in zip(states, expected, strict=True))
        cases.append(compare(f"Relay mismatches from state {prior}", errors, 0,
                             method="Modelica truth table at both thresholds and in each region", atol=0))

    cases.append(compare("Switch above the upper threshold", predict(60, 52.8, 57.6, 0)["switched"], 1, method="off turns on", atol=0))
    cases.append(compare("Width in K at 2 K/s with half a second of lag", predict(55, 52.8, 57.6, 1, 2, .5)["width"], 6.8,
                         method="both thresholds are passed one kelvin late"))

    # One half-life per sample moves T halfway toward 298 K with heat or 290 K without.
    temp, state = 290, 1
    for step, expected in enumerate((294, 296, 293, 291.5, 294.75, 296.375), 1):
        state = predict(temp, 292, 295, state)["state"]
        temp = heat.predict(temp, 290, 1, 1, 8 * (1 - state), log(2))["temperature_K"]
        cases.append(compare(f"Thermostat sample {step} in K", temp, expected,
                             method="Half-life recurrence with heater on, on, off, off, on, on"))

    paused = 0
    for size, expected in ((8, 0), (9, 1), (5, 1), (4, 0)):
        paused = predict(size, 4 + 1, 8, paused)["state"]
        cases.append(compare(f"Writer paused at {size} bytes", paused, expected,
                             method="asyncio callback rules with low 4 and high 8 bytes", atol=0))
    return cases
