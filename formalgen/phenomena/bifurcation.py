"""Instability, bifurcation and multiple equilibria."""

from math import sqrt

from . import compare, finite_inputs


SPEC = {
    "title": "Instability, bifurcation and multiple equilibria",
    "native": "A symmetric pitchfork models loss of stability of a straight configuration.",
    "relation": "dx/dt = μx − x³. At μ > 0 the stable equilibria are ±sqrt(μ).",
    "inputs": {"mu": "dimensionless control parameter", "state": "dimensionless displacement"},
    "outputs": {
        "drift": "displacement per normalized time",
        "stable_amplitude": "equilibrium magnitude",
        "equilibria": "distinct real roots",
    },
    "domain": "Normalized supercritical pitchfork without bias. The origin at μ = 0 has zero linear "
              "restoring rate.",
    "example": {"mu": 4, "state": 1},
    "transfers": [{
        "target": "Symmetric choices",
        "mapping": "Read x as signed preference, with zero representing indifference.",
        "limit": "Only a local model for symmetric alternatives. The normal form supplies no "
                 "probability of choosing a branch.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/12-006j-nonlinear-dynamics-chaos-fall-2022/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(mu, state):
    return dict(drift=state * (mu - state * state), stable_amplitude=sqrt(max(mu, 0)),
                equilibria=3 if mu > 0 else 1)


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
    ]
