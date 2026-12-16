"""Proportional feedback with a one-way actuator."""

from math import log
from statistics import linear_regression, mean

from . import compare, finite_inputs, heat
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "rule",
    "title": "Feedback and regulation",
    "native": "A heater responds to each temperature reading. Heat loss can keep it below target. Follow the loop for some "
              "steps, reacting to each reading or replaying the commands of a run without the disturbance.",
    "relation": "power_W = min(max_power_W, max(0, gain_W_per_K * (target_K - measured_K))). Each step adds "
                "response × power_W + leak × (surroundings_K + shift_K − temperature).",
    "inputs": {"target_K": "K", "measured_K": "K", "gain_W_per_K": "W/K", "max_power_W": "W", "steps": "control steps",
               "response": "K per W in one step", "leak": "share of the gap to the surroundings closed in one step",
               "surroundings_K": "K", "shift_K": "K signed, a lasting disturbance of the surroundings",
               "replay": "1 repeats the commands of the run without the shift, 0 reacts"},
    "outputs": {"power_W": "W", "final_K": "K after the steps"},
    "domain": "All temperatures, gain, cap and response nonnegative. Leak in [0,1], whole steps up to 1000. One reading per "
              "command, no integral action or active cooling.",
    "example": {"target_K": 318, "measured_K": 304, "gain_W_per_K": 20, "max_power_W": 400, "steps": 200, "response": 0.05,
                "leak": 0.1, "surroundings_K": 290, "shift_K": -10, "replay": 0},
    "transfers": [
        {"target": "Tank filling",
         "mapping": "Read temperatures as volumes in L, power and cap as inlet flows in L/s, gain in 1/s.",
         "limit": "Model only. Instantaneous pump response, no drain or overflow, constant flow between samples."},
    ],
    "sources": [
        "https://doc.modelica.org/Modelica%204.0.0/Resources/helpWSM/Modelica/Modelica.Blocks.Continuous.LimPID.html",
    ],
}


@finite_inputs(SPEC)
def predict(target_K, measured_K, gain_W_per_K, max_power_W, steps=0, response=0, leak=0, surroundings_K=0, shift_K=0,
            replay=0):
    if (min(target_K, measured_K, gain_W_per_K, max_power_W, response, surroundings_K, surroundings_K + shift_K) < 0
            or not 0 <= leak <= 1 or not 0 <= steps <= 1000 or int(steps) != steps or replay not in (0, 1)):
        raise ValueError(SPEC["domain"])

    def power(temperature):
        return min(max_power_W, max(0, gain_W_per_K * (target_K - temperature)))

    actual = undisturbed = measured_K
    for _ in range(int(steps)):
        planned = power(undisturbed)
        actual += response * (planned if replay else power(actual)) + leak * (surroundings_K + shift_K - actual)
        undisturbed += response * planned + leak * (surroundings_K - undisturbed)
    return {"power_W": power(measured_K), "final_K": actual}


def sample(r):
    return dict(target_K=r.uniform(250, 400), measured_K=r.uniform(250, 400), gain_W_per_K=r.uniform(0, 20),
                max_power_W=r.uniform(0, 500), steps=r.randint(0, 40), response=r.uniform(0, .05), leak=r.uniform(0, .5),
                surroundings_K=r.uniform(250, 350), shift_K=r.uniform(-30, 30), replay=r.randint(0, 1))


def own_test():
    run = dict(target_K=318, measured_K=304, gain_W_per_K=20, max_power_W=400, steps=200, response=.05, leak=.1,
               surroundings_K=290)
    calm, reacting, replaying = (predict(**run, **x)["final_K"] for x in (
        {}, dict(shift_K=-10), dict(shift_K=-10, replay=1)))
    return [
        shows("Replayed commands let the whole disturbance through", calm - replaying, "=", 10),
        shows("Reacting to the reading holds most of it off", calm - reacting, "<", calm - replaying),
        shows("Some of it remains without integral action", calm - reacting, ">", 0),
    ]


def invariants():
    def same_error(x):
        return (predict(**x)["power_W"],
                predict(**x | dict(target_K=x["target_K"] + 40, measured_K=x["measured_K"] + 40))["power_W"])

    def offset(x):
        warmer = {k: x[k] + 40 for k in ("target_K", "measured_K", "surroundings_K")}
        return predict(**x | warmer)["final_K"], predict(**x)["final_K"] + 40

    def loop(r):
        leak = r.uniform(.1, .9)
        return dict(target_K=400, measured_K=r.uniform(290, 310), gain_W_per_K=20, max_power_W=1e6, steps=1000,
                    response=r.uniform(0, (1 - leak) / 20), leak=leak, surroundings_K=300, shift_K=r.uniform(-20, 20), replay=0)

    def held_off(x):
        left = predict(**x)["final_K"] - predict(**x | dict(shift_K=0))["final_K"]
        return left, x["shift_K"] / (1 + x["gain_W_per_K"] * x["response"] / x["leak"])

    return [holds("Same error gives same command at fixed gain and cap", sample, same_error),
            holds("Warming target, start and surroundings alike warms the whole run alike", sample, offset),
            holds("An uncapped loop divides a lasting disturbance by 1 + gain × response / leak", loop, held_off)]


def evidence():
    """Central banks move part of the way towards a rate implied by observed inflation each quarter."""
    errors, data = {}, table("feedback")
    for row in data["rows"]:
        rate, inflation = row["rate_pct"], row["inflation_pct"]
        half = len(rate) // 2
        usual, level = mean(rate[:half]), mean(inflation[:half])
        gain = max(0, linear_regression(inflation[:half], rate[:half]).slope)
        # Read inflation as the fall of purchasing power below 1000, so that a higher rate raises the reading.
        forecast = last = rate[half - 1]
        errors[row["country"]] = []
        for now, found in zip(inflation[half:], rate[half:], strict=True):
            target = predict(1000 - level + usual / 1.5, 1000 - now, 1.5, 1e6)["power_W"]
            forecast += .03 * (target - forecast)
            immediate = max(0, usual + gain * (now - level))
            errors[row["country"]].append([abs(guess - found) for guess in (forecast, immediate, usual, last)])
    return [versus(errors, rivals=["an immediate response at the local gain", "a rate that ignores inflation", "the last rate held"],
                   unit="central banks",
                   error="points off the policy rate",
                   source=data["source"], locator=data["locator"],
                   scope="Conditional on observed inflation. The first half sets the local averages and starting rate. The "
                         "development banks set gain 1.5 and adjustment of 3 % per quarter. Later rates never feed back.")]


def checks():
    cases = []
    temperature = 300
    # Each hold spans one thermal half-life. The first command is capped at 16 W.
    # Subsequently T_next = 0.5*T + 150 + 0.25*(318 - T) with fixed point 306 K.
    for step in range(1, 5):
        power = predict(318, temperature, 1, 16)["power_W"]
        temperature = heat.predict(temperature, 300, 2, 20, power, 10 * log(2))["temperature_K"]
        cases.append(compare(f"Controlled temperature in K after sample {step}", temperature,
                             306 - 2 * 0.25 ** (step - 1), method="closed-loop geometric solution"))

    volume = 4
    # Two capped deliveries of 5 L leave a 6 L deficit, then each delivery halves it.
    for _ in range(4):
        flow = predict(20, volume, 0.25, 2.5)["power_W"]
        volume += 2 * flow
    cases.append(compare("Tank volume in L after 8 s", volume, 20 - 6 / 4,
                         method="volume balance and geometric deficit"))
    # The same thermal loop inside the model: half of the gap closes in each step and 1 W adds 1/4 K.
    cases.append(compare("Looped temperature in K after four steps",
                         predict(318, 304, 1, 16, steps=4, response=.25, leak=.5, surroundings_K=300)["final_K"],
                         306 - 2 * .25 ** 4, method="closed-loop geometric solution"))
    return cases
