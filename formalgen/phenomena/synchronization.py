"""Synchronization and entrainment."""

from math import log, sin, sqrt, tau
from statistics import mean, median

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Synchronization and entrainment",
    "native": "Two oscillators interact through a sinusoidal phase difference. Test stable locking in "
              "the reduced phase model. A crowd of oscillators with spread frequencies locks partly.",
    "relation": "δ′ = Δω − K sin δ with δ the difference between two phases. Strict locking requires |Δω| < K. Otherwise mean "
                "slip is signed sqrt(Δω² − K²). A crowd with Lorentzian spread γ reaches order r = sqrt(1 − 2γ/K) above K = 2γ.",
    "inputs": {"detuning": "rad/s signed", "coupling": "rad/s", "phase": "rad, the driven clock", "reference": "rad, the other clock",
               "spread": "rad/s, half width of the frequencies in a crowd"},
    "outputs": {"locked": "1 for a stable locked phase, else 0", "mean_slip": "rad/s signed",
                "drift": "rad/s, change of the phase difference now", "order": "agreement of phases in a large crowd, 0 to 1"},
    "domain": "Nonnegative coupling and spread, fixed frequencies, no noise. Equality at the threshold is "
              "marginal, with zero mean slip. Phases at most one million radians.",
    "example": {"detuning": 5, "coupling": 3, "phase": 0, "reference": 0, "spread": 0},
    "transfers": [{
        "target": "Injection locking",
        "mapping": "Detuning is the free oscillator rate relative to an external reference. Coupling "
                   "sets the pull toward it.",
        "limit": "Phase reduction only. No amplitude dynamics or frequency drift.",
    }, {
        "target": "Double stars",
        "mapping": "Detuning is a star's own spin minus the orbital frequency. Tides pull the spin toward the orbit.",
        "limit": "Tides also drain energy and stars slow down by themselves. Only the final state is compared.",
    }],
    "sources": [
        "https://doi.org/10.1016/S0167-2789(00)00094-4",
        "https://www.scholarpedia.org/article/Arnold_tongue",
    ],
}


@finite_inputs(SPEC)
def predict(detuning, coupling, phase=0, reference=0, spread=0):
    if min(coupling, spread) < 0 or max(abs(phase), abs(reference)) > 1e6:
        raise ValueError(SPEC["domain"])
    gap = abs(detuning)
    crowd = dict(drift=detuning - coupling * sin((phase - reference) % tau),
                 order=sqrt(1 - 2 * spread / coupling) if coupling > 2 * spread else 0)
    if gap <= coupling:
        return dict(locked=int(gap < coupling), mean_slip=0, **crowd)
    ratio = coupling / gap
    return dict(locked=0, mean_slip=detuning * sqrt((1 - ratio) * (1 + ratio)), **crowd)


def sample(r):
    return dict(detuning=r.uniform(-5, 5), coupling=r.uniform(0, 5), phase=r.uniform(-10, 10), reference=r.uniform(-10, 10),
                spread=r.uniform(0, 3))


def _follow(detuning, coupling, time, step=.001):
    """Phase difference after integrating its drift with a midpoint rule."""
    phase = 0
    for _ in range(round(time / step)):
        half = phase + step / 2 * predict(detuning, coupling, phase)["drift"]
        phase += step * predict(detuning, coupling, half)["drift"]
    return phase


def own_test():
    return [
        shows("Strong coupling holds the phase difference within one turn", abs(_follow(2, 3, 40)), "<", tau),
        shows("Weak coupling lets it slip turn after turn", _follow(2, 1, 40), ">", 10 * tau),
        shows("Like clocks in a crowd agree", predict(0, 3, spread=.5)["order"], ">", .5),
        shows("A crowd spread wider than the coupling does not", predict(0, 3, spread=2)["order"], "=", 0),
    ]


def invariants():
    def together(x):
        return (predict(**x)["drift"],
                predict(**x | dict(phase=x["phase"] + 1.3, reference=x["reference"] + 1.3))["drift"])

    def mirrored(x):
        other = x | dict(detuning=-x["detuning"], phase=-x["phase"], reference=-x["reference"])
        here, there = predict(**x), predict(**other)
        return here["drift"] + 10 * here["mean_slip"], -there["drift"] - 10 * there["mean_slip"]

    def faster(x):
        quick = predict(**x | {k: 4 * x[k] for k in ("detuning", "coupling", "spread")})
        here = predict(**x)
        return quick["mean_slip"] + quick["order"], 4 * here["mean_slip"] + here["order"]

    return [holds("Common phase shift cancels", sample, together),
            holds("Exchanging fast and slow reverses drift and slip", sample, mirrored),
            holds("Only the ratio of detuning to coupling decides", sample, faster)]


_CADENCE = .020434  # Kepler long cadence in days


def _spot_window(x, orbit):
    """The strongest Fourier period, its double and the orbit. Also keep a separate autocorrelation estimate."""
    import numpy as np

    freq = np.fft.rfftfreq(65536, _CADENCE)
    height = abs(np.fft.rfft(x, 65536))
    peaks = np.flatnonzero((height[1:-1] >= height[:-2]) & (height[1:-1] > height[2:])) + 1
    peaks = peaks[(freq[peaks] > 1 / 50) & (freq[peaks] < 3)]
    period = 1 / freq[peaks[height[peaks].argmax()]] if len(peaks) else orbit
    corr = np.fft.irfft(abs(np.fft.rfft(x, 2 * len(x))) ** 2)[:len(x)]
    kernel = np.exp(-.5 * (np.arange(-10, 11) / 3) ** 2)
    corr = np.convolve(corr / max(corr[0], 1e-12), kernel / kernel.sum(), mode="same")
    peaks = np.flatnonzero((corr[1:-1] >= corr[:-2]) & (corr[1:-1] > corr[2:])) + 1
    peaks = peaks[peaks * _CADENCE > .33]
    best = peaks[corr[peaks].argmax()] * _CADENCE if len(peaks) else orbit
    y = x / max(np.mean(x ** 2) ** .5, 1e-15)

    def measure(days):
        # Drop a partial final turn. Use one partial turn when the period exceeds the record.
        cycles = np.arange(len(x)) * _CADENCE / days
        use = cycles < max(1, int(len(x) * _CADENCE / days))
        index = cycles[use].astype(int)
        base = np.exp(-2j * np.pi * cycles[use])
        stats = []
        for factor in (base, base ** 2):
            wave = y[use] * factor
            z = (np.bincount(index, wave.real) + 1j * np.bincount(index, wave.imag)) / np.bincount(index)
            power = np.mean(abs(z) ** 2)
            lag = z[1:] * z[:-1].conj()
            aligned = np.mean(lag.real) / (power + .001) if len(lag) else 0
            equal = np.mean(lag.real / (abs(lag) + .001)) if len(lag) else 0
            stats.extend([power ** .5, aligned, equal, np.mean(abs(z))])
        stats.append(np.interp(days, np.arange(len(corr)) * _CADENCE, corr, right=0))
        return np.round(stats, 3)

    return [period, best, *(measure(v) for v in (period, 2 * period, orbit))]


def _spot_estimates(orbit, depth, window):
    """Choose among the leading peak, a double wave and rotation with the orbit."""
    peak, acf, *records = window
    candidates = (peak, 2 * peak, orbit)
    near = [abs(log(p / orbit)) < .25 for p in candidates]
    short = orbit < 12
    # The depth cut is empirical. Missing depths keep the ordinary short-orbit preference.
    use = short and not 0 < depth < .002

    def choose(scores):
        return candidates[max(range(3), key=scores.__getitem__)]

    def scores(a, x, u, m, b, y, v, n, corr):
        # For each harmonic the measurements are RMS amplitude, normalized in-phase correlation
        # on adjacent cycles, equal-cycle alignment and mean amplitude. The last entry is the flux autocorrelation.
        amplitude = 4 * (a + b)
        return (amplitude + x + y, amplitude, x + y, 4 * a + x, 4 * b + y, amplitude + x, amplitude + y,
                amplitude + u + v, 4 * (m + n) + x + y, amplitude + corr, 4 * a + x + y, 4 * b + x + y, corr,
                4 * (a * a + b * b) + x + y)

    joint, *others = zip(*(scores(*row) for row in records))
    rules = ["amplitude alone", "phase agreement alone", "the fundamental alone", "the second harmonic alone",
             "only the first phase", "only the second phase", "equal weight for bright and faint cycles",
             "mean amplitude", "autocorrelation with amplitude", "only the fundamental amplitude",
             "only the second amplitude", "autocorrelation alone", "power instead of amplitude"]

    def pick(values, bonus):
        return choose([s + extra for s, extra in zip(values, bonus)])

    preference = [close and use for close in near]
    rivals = {"the strongest Fourier peak": peak, "twice the peak period": 2 * peak, "the strongest autocorrelation lag": acf,
              "the same score ignoring eclipse depth": pick(joint, [close and short for close in near]),
              "no orbital preference": choose(joint), "favoring every orbit": pick(joint, near),
              "favoring only the exact orbit": pick(joint, [0, 0, use]),
              "always favoring the exact orbit": pick(joint, [0, 0, 1]),
              "exact short orbits regardless of depth": pick(joint, [0, 0, short]),
              "every orbit except shallow eclipses": pick(joint, [c and not 0 < depth < .002 for c in near]),
              "choosing the orbit on short cycles": orbit if use else choose(joint),
              "choosing the orbit whenever it is short": orbit if short else choose(joint),
              "the stronger of the two photometric candidates": candidates[int(joint[1] > joint[0])]}
    for name, values in zip(rules, others):
        rivals[name] = pick(values, preference)
        rivals[name + " without orbital preference"] = choose(values)
        rivals[name + " ignoring depth"] = pick(values, [close and short for close in near])
    return pick(joint, preference), rivals


def spot_period(orbit_days, depth, flux):
    """Estimate a spin period in days from a uniformly sampled, detrended Kepler light curve.

    Give the fractional primary eclipse depth (zero if unavailable) and one record of at most
    90 days sampled every 0.020434 day. Mask both eclipses and fill gaps before calling.
    This identifies a period in observed light. It cannot establish the cause of locking.
    """
    import numpy as np

    x = np.asarray(flux, dtype=float)
    if (not .1 <= orbit_days <= 10000 or not 0 <= depth <= 1 or x.ndim != 1
            or not 500 <= len(x) <= 4405 or not np.isfinite(x).all() or x.max() == x.min()):
        raise ValueError("Give an orbit of 0.1 to 10000 days, a depth from 0 to 1 and 500 to 4405 finite, varying samples.")
    window = _spot_window(x / np.max(abs(x)), orbit_days)
    return float(_spot_estimates(orbit_days, depth, window)[0])


def evidence():
    """Compare rotation estimates with and without a short record of the star’s brightness."""
    data = table("synchronization")
    stars = {f"KIC {row['star']}": (1 / row["orbit_days"], 1 / row["spin_days"]) for row in data["rows"]}
    known = [turns for star, turns in stars.items() if not held_back(star)]
    own = median(spin for orbit, spin in known if orbit < 1 / 30)

    def turns(orbit, longest):
        """Spin in turns per day. Tides weaken with the fourth power of the orbital frequency."""
        pull = abs(own - 1 / longest) * (orbit * longest) ** 4
        return orbit + predict(own - orbit, pull)["mean_slip"]

    longest = min(range(4, 21), key=lambda days: mean(abs(log(turns(orbit, days) / spin)) for orbit, spin in known))

    def either(orbit, cut):
        return orbit if orbit > 1 / cut else own

    cut = min(range(4, 41), key=lambda days: mean(abs(log(either(orbit, days) / spin)) for orbit, spin in known))
    original = {star: [[100 * abs(log(guess / spin)) for guess in (turns(orbit, longest), orbit, either(orbit, cut))]]
                for star, (orbit, spin) in stars.items()}
    previous = ["every pair turning in step", f"stars in step up to orbits of {cut} days and on their own beyond"]
    unit = "double stars"
    error = "% off the spin, in logarithms"
    forecast = versus(original, rivals=previous, unit=unit, error=error, source=data["source"], locator=data["locator"],
                      scope=f"The development stars give a spin of {1 / own:.0f} days without a companion "
                            f"and locking up to orbits of {longest} days.")
    windows = table("spot_windows")
    errors, methods = {}, []

    def miss(days, spin):
        return 100 * abs(log(days * spin))

    for row in windows["rows"]:
        key = f"KIC {row['star']}"
        orbit, spin = stars[key]
        errors[key] = []
        for record in row["windows"]:
            period, rivals = _spot_estimates(1 / orbit, row["depth"], record)
            if not methods:
                methods = list(rivals)
            errors[key].append([miss(period, spin), *original[key][0], *(miss(rivals[m], spin) for m in methods)])
    study = versus(errors, rivals=["the original tidal forecast", *previous, *methods], unit=unit, error=error,
                   source=data["source"], locator=data["locator"] + ". " + windows["source"] + ". " + windows["locator"],
                   scope="Recover the catalogued spin from each 90-day record of the same photometry. "
                         "The empirical gain is exploratory. Records of 60 or 120 days were inconclusive. "
                         "The comparison cannot validate tidal locking as the mechanism. Orbit alone remains inconclusive.")
    return [study | dict(cases="records", reconstruction="Kepler brightness records", forecast=forecast)]


def _turn(detuning, coupling, n=2000):
    """Time one full slip takes: the integral of 1/drift, by equal steps, which is exact for a smooth periodic function."""
    return tau / n * sum(1 / (detuning - coupling * sin(tau * i / n)) for i in range(n))


def checks():
    return [
        compare("Stable phase", predict(1, 2)["locked"], 1,
                method="phase π/6 has zero drift and a negative slope"),
        compare("Marginal phase", predict(2, 2)["locked"], 0,
                method="slope vanishes at π/2"),
        compare("Uncoupled reference", predict(-3, 0)["mean_slip"], -3,
                method="free phase drift"),
        compare("Drifting source", predict(5, 3)["mean_slip"], 4,
                method="one phase cycle takes π/2 seconds by integration"),
        compare("Crowd at twice its threshold", predict(0, 4, spread=1)["order"], sqrt(.5),
                method="self-consistent mean field of a Lorentzian crowd"),
        compare("Slip by quadrature", predict(2.5, 1.5)["mean_slip"], tau / _turn(2.5, 1.5), atol=1e-6,
                method="time for one turn, integrated over the phase"),
    ]
