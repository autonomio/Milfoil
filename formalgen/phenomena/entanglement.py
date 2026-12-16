"""Entanglement and nonclassical correlations."""

from math import cos, pi, sin, sqrt
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Entanglement and nonclassical correlations",
    "native": "Predict the CHSH statistic for an isotropically noisy singlet and symmetric "
              "measurement settings. Without coherence the pair is only an even mixture of opposite spins, agreed beforehand.",
    "relation": "E(a, b) = −V (cos a cos b + c sin a sin b). For coplanar spin axes 0, 2θ and θ, −θ and full coherence "
                "S = V |3 cos θ − cos 3θ|. Local bound 2.",
    "inputs": {"angle": "rad between adjacent spin axes", "visibility": "singlet weight in white noise",
               "rotation": "rad, turns all four axes together", "coherence": "c from 0, mixture, to 1, singlet"},
    "outputs": {"chsh": "absolute CHSH value", "margin": "signed excess over local bound"},
    "domain": "Angle in [0,π], rotation at most one million radians, visibility and coherence in [0,1]. Ideal correlators for "
              "the stated state and axes. No inference from finite counts.",
    "example": {"angle": 0.7853981633974483, "visibility": 0.97, "rotation": 0, "coherence": 1},
    "transfers": [{
        "target": "Polarization pairs",
        "mapping": "Spin angle θ equals twice the polarizer angle. Treat a uniform loss of contrast as V.",
        "limit": "No violation does not imply separability. Detector, sampling and locality "
                 "assumptions require experimental checks.",
    }],
    "sources": [
        "https://plato.stanford.edu/entries/bell-theorem/index.html",
        "https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/pages/video-lectures/part-1/",
        "https://arxiv.org/pdf/quant-ph/9810080",
    ],
}


@finite_inputs(SPEC)
def predict(angle, visibility, rotation=0, coherence=1):
    if not 0 <= angle <= pi or not 0 <= visibility <= 1 or abs(rotation) > 1e6 or not 0 <= coherence <= 1:
        raise ValueError(SPEC["domain"])
    s = abs(3 * cos(angle) - cos(3 * angle))
    if coherence < 1:
        # What the mixture lacks is the part of each correlation that lies across the agreed axis.
        here, there = (sin(rotation + turn) for turn in (0, 2 * angle))
        near, far = (sin(rotation + turn) for turn in (angle, -angle))
        s = abs(3 * cos(angle) - cos(3 * angle) - (1 - coherence) * (here * (near + far) + there * (near - far)))
    s *= visibility
    return dict(chsh=s, margin=s - 2)


def sample(r):
    return dict(angle=r.uniform(0, pi), visibility=r.random(), rotation=r.uniform(-4, 4), coherence=r.choice([1, r.random()]))


def own_test():
    def best(coherence):
        """Largest value over a grid of angles and rotations."""
        turns = [pi * i / 48 for i in range(49)]
        return max(predict(a, 1, b, coherence)["chsh"] for a in turns for b in turns)

    return [
        shows("Some settings beat what any local agreement allows", best(1), ">", 2),
        shows("The best reach 2√2", best(1), "=", 2 * sqrt(2)),
        shows("Pairs agreed beforehand never pass 2 at any setting", best(0), "<", 2 + 1e-9),
    ]


def invariants():
    def turned(x):
        return predict(**x | dict(coherence=1))["chsh"], predict(**x | dict(coherence=1, rotation=0))["chsh"]

    def direct(x):
        def agree(a, b):
            return -x["visibility"] * (cos(a) * cos(b) + x["coherence"] * sin(a) * sin(b))
        a, t = x["angle"], x["rotation"]
        return predict(**x)["chsh"], abs(agree(t, t + a) + agree(t, t - a) + agree(t + 2 * a, t + a) - agree(t + 2 * a, t - a))

    def mirrored(x):
        return predict(**x | dict(coherence=1))["chsh"], predict(**x | dict(coherence=1, angle=pi - x["angle"]))["chsh"]

    return [holds("Joint rotation of all axes preserves S", lambda r: sample(r) | dict(coherence=1), turned),
            holds("S is the sum of four pair correlations, whatever the coherence", sample, direct),
            holds("Reversing one side's axes preserves S", sample, mirrored)]


def evidence():
    """Bell tests. The contrast of each, measured separately, forecasts its CHSH value."""
    data, found = table("entanglement"), {}
    for row in data["rows"]:
        # An ideal pair weakened by white noise has fidelity (1 + 3V)/4.
        contrast = row["contrast"] if row["kind"] == "V" else (4 * row["contrast"] - 1) / 3
        found.setdefault(row["source"], []).append((predict(pi / 4, contrast)["chsh"], row["chsh"]))
    average = {source: mean(seen for _, seen in runs) for source, runs in found.items()}
    errors = {source: [[abs(guess - seen) for guess in (forecast, 2, usual(average, source))] for forecast, seen in runs]
              for source, runs in found.items()}
    return [versus(errors, rivals=["pairs that agreed beforehand, at most 2", "the usual value elsewhere"], unit="entanglement experiments",
                   error="off the measured value", source=data["source"], locator=data["locator"], gives="chsh", times=(1,),
                   scope="Photons, ions, atoms and spins at their best settings. Experiments are published because they pass 2, "
                         "so this tests the size of the excess, not how often it happens.")]


def checks():
    return [
        compare("Aligned axes", predict(0, 1)["chsh"], 2,
                method="identical local axes give four perfectly correlated magnitudes"),
        compare("Ideal singlet", predict(pi / 4, 1)["chsh"], 2 * sqrt(2),
                method="maximal quantum CHSH value"),
        compare("Beyond any prior agreement", predict(pi / 4, 1)["margin"], 2 * sqrt(2) - 2, method="that value less two"),
        compare("Unpolarized mixture", predict(pi / 4, 0)["chsh"], 0,
                method="all four joint distributions factorize uniformly"),
        compare("Half contrast at 22.5 degrees", predict(pi / 4, 0.5)["chsh"], sqrt(2),
                method="four equal signed contributions at half ideal contrast"),
    ]


def observations():
    expected = predict(pi / 4, 0.97)["chsh"]
    return dict(kind="comparison", source="https://arxiv.org/pdf/quant-ph/9810080",
                locator="Weihs et al. (1998), pp. 3–4, visibility and CHSH measurement",
                scope="Same experiment, approximate visibility and ideal alignment. No independent fit or loophole test.",
                visibility=0.97, predicted=expected, observed=2.73, reported_uncertainty=0.02,
                difference=expected - 2.73)
