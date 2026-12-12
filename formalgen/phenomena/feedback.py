"""Proportional feedback with a one-way actuator."""

from math import log

from . import compare, finite_inputs, heat


SPEC = {
    "title": "Feedback and regulation",
    "native": "A heater responds to each temperature reading. Heat loss can keep it below target.",
    "relation": "power_W = min(max_power_W, max(0, gain_W_per_K * (target_K - measured_K))).",
    "inputs": {"target_K": "K", "measured_K": "K", "gain_W_per_K": "W/K", "max_power_W": "W"},
    "outputs": {"power_W": "W"},
    "domain": "All inputs nonnegative. One reading per command, no integral action or active cooling.",
    "example": {"target_K": 318, "measured_K": 304, "gain_W_per_K": 1, "max_power_W": 16},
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
def predict(target_K, measured_K, gain_W_per_K, max_power_W):
    if min(target_K, measured_K, gain_W_per_K, max_power_W) < 0:
        raise ValueError(SPEC["domain"])
    demand = gain_W_per_K * (target_K - measured_K)
    return {"power_W": min(max_power_W, max(0, demand))}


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
    return cases
