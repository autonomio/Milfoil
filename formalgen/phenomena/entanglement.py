"""Entanglement and nonclassical correlations."""

from math import cos, pi, sqrt

from . import compare


SPEC = {
    "title": "Entanglement and nonclassical correlations",
    "native": "Predict the CHSH statistic for an isotropically noisy singlet and symmetric "
              "measurement settings.",
    "relation": "For coplanar spin axes 0, 2θ and θ, −θ, S = V |3 cos θ − cos 3θ|. Local bound 2.",
    "inputs": {"angle": "rad between adjacent spin axes", "visibility": "singlet weight in white noise"},
    "outputs": {"chsh": "absolute CHSH value", "margin": "signed excess over local bound"},
    "domain": "Angle in [0,π], visibility in [0,1]. Ideal correlators for the stated state and axes. "
              "No inference from finite counts.",
    "example": {"angle": 0.7853981633974483, "visibility": 0.97},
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


def predict(angle, visibility):
    if not 0 <= angle <= pi or not 0 <= visibility <= 1:
        raise ValueError(SPEC["domain"])
    s = visibility * abs(3 * cos(angle) - cos(3 * angle))
    return dict(chsh=s, margin=s - 2)


def checks():
    return [
        compare("Aligned axes", predict(0, 1)["chsh"], 2,
                method="identical local axes give four perfectly correlated magnitudes"),
        compare("Ideal singlet", predict(pi / 4, 1)["chsh"], 2 * sqrt(2),
                method="maximal quantum CHSH value"),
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
