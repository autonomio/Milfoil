"""Instability, bifurcation and multiple equilibria."""

from math import acos, cbrt, cos, sqrt

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Instability, bifurcation and multiple equilibria",
    "native": "A pitchfork models loss of stability of a straight configuration. A bias, such as a slight bend, favors one side.",
    "relation": "dx/dt = h + μx − x³. Without bias the stable equilibria at μ > 0 are ±sqrt(μ). With bias there are three "
                "equilibria while 4μ³ > 27h² and one otherwise.",
    "inputs": {"mu": "dimensionless control parameter", "state": "dimensionless displacement", "bias": "dimensionless push h"},
    "outputs": {
        "drift": "displacement per normalized time",
        "stable_amplitude": "magnitude of the stable equilibrium farthest from zero",
        "equilibria": "distinct real roots",
    },
    "domain": "Normalized supercritical pitchfork. The origin at μ = h = 0 has zero linear restoring rate. Inputs at most one "
              "million in size.",
    "example": {"mu": 4, "state": 1, "bias": 0},
    "transfers": [{
        "target": "Symmetric choices",
        "mapping": "Read x as signed preference, with zero representing indifference.",
        "limit": "Only a local model for symmetric alternatives. The normal form supplies no "
                 "probability of choosing a branch.",
    }, {
        "target": "Liquid and vapor below the critical point",
        "mapping": "For relative distance t below the critical temperature use μ = (t / 0.05)^0.692. Multiply the stable "
                   "amplitude by the measured density difference at t = 0.05.",
        "limit": "An effective exponent fitted over t = 0.01 to 0.10. It does not describe the limiting behavior at t = 0.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/12-006j-nonlinear-dynamics-chaos-fall-2022/pages/lecture-notes/",
    ],
}


def _outermost(mu, push):
    """Largest real root of x³ − μx = push for a nonnegative push."""
    if push == 0:
        return sqrt(max(mu, 0))
    if 4 * mu ** 3 >= 27 * push ** 2:
        return 2 * sqrt(mu / 3) * cos(acos(min(1, push / (2 * (mu / 3) ** 1.5))) / 3)
    root = sqrt(push ** 2 / 4 - mu ** 3 / 27)
    # The two cube roots multiply to μ/3, which avoids subtracting nearly equal numbers.
    large = cbrt(push / 2 + root)
    return large + mu / (3 * large)


@finite_inputs(SPEC)
def predict(mu, state, bias=0):
    if max(abs(mu), abs(state), abs(bias)) > 1e6:
        raise ValueError(SPEC["domain"])
    inside, edge = 4 * mu ** 3, 27 * bias ** 2
    roots = 1 if mu <= 0 or inside < edge else 2 if inside == edge else 3
    return dict(drift=bias + state * (mu - state * state), stable_amplitude=_outermost(mu, abs(bias)), equilibria=roots)


def sample(r):
    return dict(mu=r.uniform(-5, 5), state=r.uniform(-3, 3), bias=r.choice([0, r.uniform(-4, 4)]))


def _settle(mu, start, bias=0):
    """Follow the drift until it stops."""
    x = start
    for _ in range(4000):
        x += .01 * predict(mu, x, bias)["drift"]
    return x


def own_test():
    below = [_settle(-1, side) for side in (-.01, .01)]
    above = [_settle(1, side) for side in (-.01, .01)]
    return [
        shows("Below the threshold both nudges die out", abs(below[0] - below[1]), "<", 1e-9),
        shows("Above it the nudge up ends at the upper state", above[1], "=", 1),
        shows("And the nudge down at the lower one", above[0], "=", -1),
        shows("The number of states changes with it", predict(-1, 0)["equilibria"], "<", predict(1, 0)["equilibria"]),
        shows("A strong enough bias leaves one state", predict(1, 0, .5)["equilibria"], "=", 1),
    ]


def invariants():
    def mirrored(x):
        return predict(**x)["drift"], -predict(**x | dict(state=-x["state"], bias=-x["bias"]))["drift"]

    def rests(x):
        side = -1 if x["bias"] < 0 else 1
        return predict(**x | dict(state=side * predict(**x)["stable_amplitude"]))["drift"], 0

    def rescaled(x):
        wider = dict(mu=4 * x["mu"], state=2 * x["state"], bias=8 * x["bias"])
        return predict(**wider)["drift"], 8 * predict(**x)["drift"]

    return [holds("Sign reversal reverses drift", sample, mirrored),
            holds("Nothing moves at the stable state", sample, rests),
            holds("μ, x and h scaled by the powers 2, 1 and 3 give the same picture", sample, rescaled)]


def evidence():
    """Liquid and vapor become one at the critical point. One point 5% below it sets the scale for the rest."""
    errors, data, known = {}, table("bifurcation"), 4  # All fluids have the same ten distances, the fifth is 5%.
    others = [{row["fluid"]: row["gap"][i] / row["gap"][known] for row in data["rows"]} for i in range(10)]
    for row in data["rows"]:
        fluid, below, gap = row["fluid"], row["below"], row["gap"]
        # A pitchfork opens as sqrt(μ). The fluid's control need not be linear in temperature.
        unit = gap[known]
        errors[fluid] = [[100 * abs(guess / gap[i] - 1) for guess in (
            unit * predict(ratio ** .692, 0)["stable_amplitude"], unit * sqrt(ratio), unit * ratio,
            unit * usual(others[i], fluid))]
            for i, t in enumerate(below) if i != known for ratio in [t / below[known]]]
    return [versus(errors, rivals=["a square root of the distance", "a gap that closes in proportion to the distance",
                                   "the usual ratio in other fluids"],
                   unit="fluids", error="% off the gap", source=data["source"], locator=data["locator"], gives="stable_amplitude",
                   scope="1 to 10% below the critical temperature. The densities come from equations of state fitted to "
                         "measurements. The development fluids set one exponent, 0.346, for the gap relative to its value at 5 %.")]


def checks():
    return [
        compare("Restoring drift", predict(-3, 1)["drift"], -4,
                method="linear and cubic terms both pull toward zero"),
        compare("Coincident roots", predict(0, 0)["equilibria"], 1,
                method="x cubed has one distinct zero"),
        compare("Two choice branches", predict(9, -3)["stable_amplitude"], 3,
                method="factor the equilibrium polynomial as x(3−x)(3+x)"),
        compare("Negative branch is stationary", predict(9, -3)["drift"], 0,
                method="opposite forces cancel"),
        compare("Biased outer state", predict(7, 0, 6)["stable_amplitude"], 3,
                method="x³ − 7x − 6 factors into (x − 3)(x + 1)(x + 2)"),
        compare("Single biased state", predict(-1, 0, 10)["stable_amplitude"], 2,
                method="x³ + x − 10 factors into (x − 2)(x² + 2x + 5)"),
        compare("States at the edge of the fold", predict(3, 0, 2)["equilibria"], 2,
                method="x³ − 3x − 2 factors into (x − 2)(x + 1)²"),
    ]
