"""Steady response of a driven linear oscillator after transients decay."""

from math import atan2, cos, hypot, isfinite, sin, sqrt, tau
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


STUDY = "https://arxiv.org/pdf/1908.01891#page=6"
SPEC = {
    "basis": "law",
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
        {"target": "Stretching bond",
         "mapping": "m is the reduced mass of the two atoms and k the bond stiffness. Light absorbed at the speed peak shows "
                    "where it sits.",
         "limit": "The one-bond estimate ignores neighboring motion and anharmonicity. For isotope shifts, use the light "
                  "stretch assignment to estimate central motion and softening."},
    ],
    "sources": ["https://math.mit.edu/~djk/calculus_beginners/chapter17/section04.html", STUDY,
                "https://webbook.nist.gov/chemistry/guide/",
                "https://escholarship.org/content/qt4vc09283/qt4vc09283.pdf#page=58"],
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


def sample(r):
    return dict(mass_kg=r.uniform(.1, 10), damping=r.uniform(.05, 5), stiffness=r.uniform(.5, 50), force_N=r.uniform(.1, 10),
                drive=r.uniform(.1, 5))


def own_test():
    system = dict(mass_kg=2, damping=1, stiffness=8, force_N=3)

    def sweep(key, **change):
        """Drive with the largest response, on a fine grid around the natural frequency."""
        return max((predict(**system | change, drive=d / 1000) for d in range(1000, 3001)), key=lambda x: x[key])[key]

    at = {d: predict(**system, drive=d) for d in (1, 2, 4)}
    return [
        shows("The speed is largest at the natural frequency", at[2]["speed_m_s"], "=", sweep("speed_m_s")),
        shows("The displacement peaks at a slower drive", at[2]["amplitude_m"], "<", sweep("amplitude_m")),
        shows("A slow drive is followed in step", at[1]["lag_rad"], "<", tau / 4),
        shows("A fast one is opposed", at[4]["lag_rad"], ">", tau / 4),
        shows("Heavy damping leaves no peak in displacement above rest", sweep("amplitude_m", damping=6), "<", 3 / 8),
    ]


def invariants():
    def stronger(x):
        return predict(**x)["lag_rad"], predict(**x | dict(force_N=7 * x["force_N"]))["lag_rad"]

    def quarter(x):
        return predict(**x | dict(drive=sqrt(x["stiffness"] / x["mass_kg"])))["lag_rad"], tau / 4

    def power(x):
        out = predict(**x)
        return x["force_N"] * out["speed_m_s"] * sin(out["lag_rad"]) / 2, x["damping"] * out["speed_m_s"] ** 2 / 2

    return [holds("Scaling drive amplitude preserves phase", sample, stronger),
            holds("At the speed peak the response lags a quarter turn whatever the damping", sample, quarter),
            holds("The drive puts in as much power as the damper takes out", sample, power)]


MASSES = dict(H=1.00782503, D=2.01410178, Li=7.0160034, C=12, N=14.003074, O=15.9949146, F=18.9984032, Cl=34.9688527,
              Br=78.9183376, I=126.904473, S=31.9720711, P=30.973762, Si=27.9769265)


def _participation(molecule, stretch):
    """Approximate central-atom motion from the light mode. For m equal in-phase bonds use 1 + (m−1) cos θ."""
    if stretch in ("Deg str", "Anti str") or "a-str" in stretch or "d-str" in stretch:
        return 4 / 3  # Out of phase, approximating the bond angle by a tetrahedral one.
    if stretch == "Sym str":
        # Rounded bond-angle factors. In a tetrahedral symmetric stretch the central atom stays still.
        return {"CH4": 0, "SiH4": 0, "H2O": .75, "H2S": 1, "NH3": .4, "PH3": .9}[molecule]
    if "H3" in stretch:
        return 1 / 3
    return 2 / 3 if "H2" in stretch else 1


def _isotope_ratio(atom, participation):
    """The same spring constant in both modes. H2 becomes D2 at both ends."""
    def mass(end):
        other = end if atom == "H" else atom
        return 1 / (1 / MASSES[end] + participation / MASSES[other])

    return predict(mass("D"), 1, mass("H"), 1, 0)["speed_peak_rad_s"]


def evidence():
    """Each mode of the same molecule stays on the same side of the split."""
    data, groups, first = table("oscillation"), {}, {}
    for row in data["rows"]:
        name, mode = row["molecule"], row["stretch"]
        ratio = row["deuterium_per_cm"] / row["hydrogen_per_cm"]
        first.setdefault(name, ratio)
        groups.setdefault(mode == "diatomic", {}).setdefault(name, []).append(ratio)
    typical = {key: {k: mean(v) for k, v in g.items()} for key, g in groups.items()}
    errors = {}
    for row in data["rows"]:
        name, atom, mode = row["molecule"], row["other_atom"], row["stretch"]
        single = _isotope_ratio(atom, 1)
        shape = _isotope_ratio(atom, _participation(name, mode))
        # The harmonic frequency scales as r and the first anharmonic correction as r².
        loss = 0 if mode == "diatomic" else .05

        def softened(r):
            return r * (1 - loss * r) / (1 - loss)

        guesses = (softened(shape), single ** 2, usual(first, name), single, usual(typical[mode == "diatomic"], name),
                   sqrt(MASSES["H"] / MASSES["D"]), softened(single), shape)
        errors.setdefault(name, []).append([100 * abs(r * row["hydrogen_per_cm"] / row["deuterium_per_cm"] - 1)
                                            for r in guesses])
    simple = "one harmonic bond"
    return [versus(errors, rivals=["a frequency inversely proportional to the moving mass", "the usual ratio of other molecules",
                                   simple, "the usual ratio for this kind of molecule", "a stationary central atom",
                                   "one bond with softening", "central motion alone"],
                   unit="molecules", error="% off the deuterium frequency", source=data["source"], locator=data["locator"],
                   gives="speed_peak_rad_s", variants={simple: {}},
                   scope="Hydrogen to deuterium substitution. Use harmonic constants for diatomics and matched stretches for "
                         "larger molecules. Approximate central motion from the mode and allow 5% softening of the light "
                         "fundamental, set on development molecules. The first modes alone remain inconclusive. The direct "
                         "range is for one harmonic bond. Damping and driven amplitudes are untested here.")]


def checks():
    # Substitution gives x(t) = 1.5 cos(t) + sin(t) for a 13 N drive.
    result = predict(2, 4, 8, 13, 1)
    amplitude, lag = result["amplitude_m"], result["lag_rad"]
    cases = [
        compare("Displacement at 0 s in m", amplitude * cos(lag), 1.5, method="exact particular solution"),
        compare("Displacement at pi/2 s in m", amplitude * sin(lag), 1, method="exact particular solution"),
        compare("Drive of the largest speed in rad/s", result["speed_peak_rad_s"], 2, method="spring and mass cancel where 2ω² = 8"),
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
