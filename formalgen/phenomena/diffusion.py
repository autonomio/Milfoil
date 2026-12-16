"""Spatial diffusion."""

from math import cos, exp, pi, sqrt
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Spatial diffusion",
    "native": "A Gaussian pulse spreads along a line with no sources or drift, freely or between two reflecting walls.",
    "relation": "Free variance s² = s₀² + 2Dt with density = mass × exp(−x²/(2s²)) / sqrt(2πs²). Walls at ±w fold "
                "the tails back, and the variance levels off at w²/3.",
    "inputs": {"mass": "kg", "sigma": "m initial standard deviation", "D": "m²/s", "time": "s", "x": "m from center",
               "confinement": "1/m inverse distance to each wall"},
    "outputs": {"variance": "m²", "density": "kg/m"},
    "domain": "Nonnegative mass, time, confinement and constant diffusivity. Positive initial width. One spatial "
              "dimension with the pulse centered, read between the walls. Zero confinement means no walls.",
    "example": {"mass": 2, "sigma": 1, "D": 0.5, "time": 3, "x": 0, "confinement": 0},
    "transfers": [{
        "target": "Thermal pulse in a uniform rod",
        "mapping": "Replace mass by deposited energy and density by excess energy per unit length.",
        "limit": "Constant material properties. Boundaries and heat loss must be negligible.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/d5a72d6dea5a6c7bb24520939052812b_lec_08.pdf#page=4",
    ],
}


@finite_inputs(SPEC)
def predict(mass, sigma, D, time, x, confinement=0):
    if min(mass, D, time, confinement) < 0 or sigma <= 0 or abs(x) * confinement > 1:
        raise ValueError(SPEC["domain"])
    variance = sigma * sigma + 2 * D * time
    if variance <= 0:
        raise ValueError(SPEC["domain"])
    s = sqrt(variance)
    reach = s * confinement  # Width of the free pulse in units of the distance to a wall.
    if reach < 0.1:  # Both walls are over ten widths away.
        z = x / s
        return dict(variance=variance, density=mass * exp(-0.5 * z * z) / (sqrt(2 * pi) * s))
    if reach > 1:  # Cosine modes between the walls.
        modes = [(k, exp(-0.5 * (k * pi * reach) ** 2)) for k in range(1, 4)]
        density = mass * confinement * (0.5 + sum(a * cos(k * pi * x * confinement) for k, a in modes))
    else:  # Mirror images of the pulse in both walls.
        density = mass / (sqrt(2 * pi) * s) * sum(
            exp(-0.5 * ((x * confinement - 2 * n) / reach) ** 2) for n in range(-5, 6))
    folded = sum((-1) ** k * exp(-0.5 * (k * pi * reach) ** 2) / k ** 2 for k in range(1, 31))
    return dict(variance=(1 / 3 + 4 / pi ** 2 * folded) / confinement ** 2, density=density)


def sample(r):
    confinement = r.choice([0, r.uniform(.05, 1)])
    return dict(mass=r.uniform(.1, 5), sigma=r.uniform(.3, 3), D=r.uniform(.05, 2), time=r.uniform(0, 5),
                x=r.uniform(-1, 1) * min(4, 1 / confinement if confinement else 4), confinement=confinement)


def own_test():
    pulse = dict(mass=2, sigma=1, D=.5, x=0)
    grown = [predict(**pulse, time=t)["variance"] - 1 for t in (3, 300)]
    return [
        shows("On an open line variance grows by 2Dt without limit", grown[1], "=", 100 * grown[0]),
        shows("Between walls it levels off instead", predict(**pulse, time=300, confinement=.25)["variance"], "=", 16 / 3),
    ]


def invariants():
    import numpy as np

    def content(x):
        free = sqrt(x["sigma"] ** 2 + 2 * x["D"] * x["time"])
        wall = 1 / x["confinement"] if x["confinement"] else np.inf
        # Gauss nodes on panels of one width resolve the bump and its folded tails.
        edge = min(wall, 12 * free)
        nodes, weights = np.polynomial.legendre.leggauss(16)
        edges = np.linspace(-edge, edge, 2 + 2 * int(np.ceil(edge / free)))
        half = np.diff(edges) / 2
        places = (edges[:-1] + half)[:, None] + half[:, None] * nodes
        density = np.array([predict(**x | dict(x=float(np.clip(p, -edge, edge))))["density"] for p in places.ravel()])
        return float(np.sum(density.reshape(places.shape) * weights * half[:, None])), x["mass"]

    def widths(x):
        free = {k: v for k, v in x.items() if k != "confinement"}
        half = free | dict(time=x["time"] / 2)
        return predict(**half | dict(sigma=sqrt(predict(**half)["variance"])))["variance"], predict(**free)["variance"]

    return [holds("Integral of density equals mass", sample, content, settings=24),
            holds("Two half intervals equal one whole interval", sample, widths)]


def evidence():
    """Dye clouds in rivers. The second station sets the spread, and the last one is forecast."""
    errors, data = {}, table("rivers")
    for river, dye in data_by_dye(data["rows"]).items():
        off = []
        for stations in dye:
            t, last = stations[1]["peak_h"], stations[-1]["peak_h"]
            early, late = (s["last_h"] - s["first_h"] for s in (stations[1], stations[-1]))
            # Durations stand for widths, because the cloud passes each station at its own speed.
            spread = predict(1, early * 1e-6, early ** 2 / (2 * t), last, 0)["variance"] ** .5
            off.append([100 * abs(guess / late - 1) for guess in (spread, early * last / t)])
        errors[river] = [mean(e) for e in zip(*off)]
    return [versus(errors, rival="a width growing in step with time", unit="rivers", error="% of passing time off",
                   source=data["source"], locator=data["locator"],
                   scope="How long a dye cloud takes to pass the last station, for rivers with three or more stations.")]


def data_by_dye(rows):
    rivers = {}
    for row in rows:
        rivers.setdefault(row["river"], {}).setdefault(row["injection"], []).append(row)
    return {river: list(dyes.values()) for river, dyes in rivers.items()}


def checks():
    return [
        compare("Second moment", predict(1, 3, 2, 4, 1)["variance"], 25,
                method="add independent displacements with variances 9 and 16"),
        compare("Initial peak", predict(1, 1, 0.2, 0, 0)["density"], 0.3989422804014327,
                method="unit normal density at the origin"),
        compare("Rod energy at 2 m", predict(2, 1, 0.5, 3, 2)["density"], 0.24197072451914337,
                method="width doubled and evaluated one standard deviation from center"),
        compare("Evenly mixed between walls", predict(6, 1, 1, 1e3, 1.5, confinement=0.5)["density"], 1.5,
                method="six kilograms over four meters"),
        compare("Variance of an even spread", predict(6, 1, 1, 1e3, 0, confinement=0.5)["variance"], 4 / 3,
                method="uniform distribution on ±2 m"),
    ]
