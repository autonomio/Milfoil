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


def evidence():
    """Close double stars turn in step with their orbit. Wide ones keep a spin of their own."""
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
    errors = {star: [[100 * abs(log(guess / spin)) for guess in (turns(orbit, longest), orbit, either(orbit, cut))]]
              for star, (orbit, spin) in stars.items()}
    return [versus(errors, rivals=["every pair turning in step", f"stars in step up to orbits of {cut} days and on their own beyond"],
                   unit="double stars", error="% off the spin, in logarithms", source=data["source"], locator=data["locator"],
                   scope=f"Two numbers come from the half not judged: a spin of {1 / own:.0f} days without a companion and locking "
                         f"up to orbits of {longest} days. A spin that ignores the companion does far worse than all of these.")]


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
