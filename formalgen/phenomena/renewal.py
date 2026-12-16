"""Event timing and renewal."""

from .. import numerics
from . import compare, finite_inputs


SPEC = {
    "title": "Event timing and renewal",
    "native": "Time between renewals follows a Weibull law. Condition on survival to the current age.",
    "relation": "Pr(event in next h given age a) = 1 − exp((a/s)^k − ((a+h)/s)^k).",
    "inputs": {
        "age": "s since last event",
        "horizon": "s",
        "scale": "s Weibull scale",
        "shape": "dimensionless Weibull shape",
    },
    "outputs": {"event": "probability of at least one event during horizon"},
    "domain": "Age and horizon between 0 and one million scale units, positive scale and shape from "
              "0.1 to 10. Independent intervals.",
    "example": {"age": 4, "horizon": 2, "scale": 10, "shape": 2},
    "transfers": [{
        "target": "Waiting for equipment replacement",
        "mapping": "Time since installation becomes age, and an event means replacement.",
        "limit": "Identically distributed lifetimes after full renewal. Repairs that retain age need "
                 "a different rule.",
    }],
    "sources": [
        "https://www.itl.nist.gov/div898/handbook/apr/section1/apr162.htm?trk=article-ssr-frontend-pulse_little-text-block",
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


def validate(age, horizon, scale, shape):
    if scale <= 0 or min(age, horizon) < 0 or max(age, horizon) / scale > 1e6 or not 0.1 <= shape <= 10:
        raise ValueError(SPEC["domain"])


@finite_inputs(SPEC)
def predict(age, horizon, scale, shape):
    validate(age, horizon, scale, shape)
    if shape == 1:
        probability = numerics.memoryless(horizon, scale)
    elif horizon >= age:
        probability = numerics.wide_window(age, horizon, scale, shape)
    else:
        probability = numerics.short_window(age, horizon, scale, shape)
    return dict(event=probability)


def checks():
    return [
        compare("Memoryless interval", predict(20, 1, 1, 1)["event"], 0.6321205588285577,
                method="one exponential mean regardless of age"),
        compare("Increasing hazard", predict(1, 1, 1, 2)["event"], 0.950212931632136,
                method="integral of 2t from one to two equals three"),
        compare("No replacement window", predict(4, 0, 2, 4)["event"], 0,
                method="a zero-length interval has zero event probability"),
    ]
