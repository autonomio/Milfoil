"""A sampled two-state transition with memory."""

from math import log

from . import compare, finite_inputs


FILM = "https://doi.org/10.1038/s41598-018-23412-4"
SPEC = {
    "title": "Phase transition and hysteresis",
    "native": "An ideal relay models a jump between two regimes. It does not predict phase equilibria or kinetics.",
    "relation": "Above upper set state to 1. Below lower set it to 0. Otherwise retain previous, including at equality.",
    "inputs": {"signal": "sample in a common unit", "lower": "signal units", "upper": "signal units",
               "previous": "prior state, 0 or 1"},
    "outputs": {"state": "new regime, 0 or 1", "switched": "1 for a transition, 0 otherwise"},
    "domain": "lower < upper and previous in {0, 1}. Supply each sample in order, carrying state forward.",
    "example": {"signal": 55, "lower": 52.8, "upper": 57.6, "previous": 1},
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
def predict(signal, lower, upper, previous):
    if lower >= upper or previous not in (0, 1):
        raise ValueError(SPEC["domain"])
    state = 1 if signal > upper else 0 if signal < lower else int(previous)
    return {"state": state, "switched": int(state != previous)}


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
