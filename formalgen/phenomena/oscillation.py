"""Steady response of a driven linear oscillator after transients decay."""

from math import atan2, cos, hypot, isfinite, sin, sqrt, tau

from . import compare, finite_inputs


STUDY = "https://arxiv.org/pdf/1908.01891#page=6"
SPEC = {
    "title": "Forced oscillation and resonance",
    "native": "A sinusoidal force drives a mass on a linear spring with viscous damping.",
    "relation": "m x'' + b x' + k x = F cos(w t). Displacement lags the drive. Speed peaks at sqrt(k/m).",
    "inputs": {"mass_kg": "kg", "damping": "N s/m", "stiffness": "N/m", "force_N": "N peak", "drive": "rad/s"},
    "outputs": {"amplitude_m": "m", "lag_rad": "rad", "speed_m_s": "m/s peak", "speed_peak_rad_s": "rad/s"},
    "domain": "Positive mass, damping, stiffness and force amplitude. Nonnegative drive. Steady state only.",
    "example": {"mass_kg": 2, "damping": 1, "stiffness": 8, "force_N": 3, "drive": 2},
    "transfers": [
        {"target": "Series RLC circuit",
         "mapping": "Map m to L, b to R, k to 1/C, force to voltage, displacement to charge and velocity to current.",
         "limit": "Linear lumped components with constant values. Current and charge can peak at different frequencies."},
    ],
    "sources": ["https://math.mit.edu/~djk/calculus_beginners/chapter17/section04.html", STUDY],
}


@finite_inputs(SPEC)
def predict(mass_kg, damping, stiffness, force_N, drive):
    if min(mass_kg, damping, stiffness, force_N) <= 0 or drive < 0:
        raise ValueError(SPEC["domain"])
    elastic = stiffness - mass_kg * drive * drive
    loss = damping * drive
    scale = hypot(elastic, loss)
    if not isfinite(scale) or (drive and not loss):
        raise ValueError("Dynamic stiffness outside numerical range")
    amplitude = force_N / scale
    peak = sqrt(stiffness) / sqrt(mass_kg)
    speed = amplitude * drive
    if not all(map(isfinite, (amplitude, peak, speed))) or amplitude == 0 or (drive and speed == 0):
        raise ValueError("Response outside numerical range")
    return dict(amplitude_m=amplitude, lag_rad=atan2(loss, elastic), speed_m_s=speed, speed_peak_rad_s=peak)


def checks():
    # Substitution gives x(t) = 1.5 cos(t) + sin(t) for a 13 N drive.
    result = predict(2, 4, 8, 13, 1)
    amplitude, lag = result["amplitude_m"], result["lag_rad"]
    cases = [
        compare("Displacement at 0 s in m", amplitude * cos(lag), 1.5, method="exact particular solution"),
        compare("Displacement at pi/2 s in m", amplitude * sin(lag), 1, method="exact particular solution"),
    ]
    inductance, resistance, capacitance, voltage = 2, 3, 0.125, 6
    for w in (1, 2, 4):
        response = predict(inductance, resistance, 1 / capacitance, voltage, w)
        impedance = resistance + 1j * w * inductance + 1 / (1j * w * capacitance)
        cases.append(compare(f"RLC current in A at {w} rad/s", response["speed_m_s"], abs(voltage / impedance),
                             method="complex series impedance"))
    return cases


def observations():
    """Compare the frequency of maximum current with one reported series RLC sweep."""
    # A unit drive suffices because the peak frequency is independent of voltage.
    predicted = predict(4.83e-3, 20, 1 / 4.7e-6, 1, 0)["speed_peak_rad_s"] / tau
    observed = 1044
    return dict(kind="comparison", source=STUDY, locator="Section 3 and Table 1, 20 ohm column",
                scope="Peak current frequency only, using nominal inductance and capacitance.",
                observed_Hz=observed, predicted_Hz=predicted, error_pct=100 * (predicted / observed - 1))
