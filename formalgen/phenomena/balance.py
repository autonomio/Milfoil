"""Accumulation and conservation."""

from . import compare, finite_inputs


SPEC = {
    "title": "Accumulation and conservation",
    "native": "Liquid enters and leaves a tank at constant rates. Reject an interval crossing either "
              "capacity limit.",
    "relation": "V(t) = V(0) + (inflow − outflow)t.",
    "inputs": {"initial": "L", "inflow": "L/s", "outflow": "L/s", "duration": "s", "capacity": "L"},
    "outputs": {"volume": "L", "change": "L"},
    "domain": "Nonnegative volumes, rates and duration. Positive capacity. Both initial and final "
              "volumes must fit.",
    "example": {"initial": 12, "inflow": 3, "outflow": 2, "duration": 4, "capacity": 20},
    "transfers": [{
        "target": "Warehouse stock",
        "mapping": "Use items for liters and deliveries and shipments for the two rates.",
        "limit": "Continuous stock only. No lost shipments or intervening stockouts.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(initial, inflow, outflow, duration, capacity):
    if min(initial, inflow, outflow, duration) < 0 or capacity <= 0 or initial > capacity:
        raise ValueError(SPEC["domain"])
    change = (inflow - outflow) * duration
    volume = initial + change
    if not 0 <= volume <= capacity:
        raise ValueError(SPEC["domain"])
    return dict(volume=volume, change=change)


def checks():
    return [
        compare("Closed vessel", predict(12, 0, 0, 30, 20)["volume"], 12,
                method="no boundary flow"),
        compare("Full after filling", predict(4, 3, 1, 3, 10)["volume"], 10,
                method="three increments of two liters"),
        compare("Stock after dispatch", predict(30, 1, 4, 10, 40)["change"], -30,
                method="ten deliveries less forty shipments"),
    ]
