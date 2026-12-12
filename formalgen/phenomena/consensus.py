"""Consensus, polarization and alignment."""

from . import compare, finite_inputs


SPEC = {
    "title": "Consensus, polarization and alignment",
    "native": "Two agents simultaneously replace fractions of their estimates with the other agent’s "
              "preceding estimate.",
    "relation": "x′ = x + a(y−x), y′ = y + b(x−y). The signed gap is multiplied by 1−a−b each round.",
    "inputs": {
        "left": "estimate",
        "right": "estimate in the same units",
        "a": "left weight on right",
        "b": "right weight on left",
        "rounds": "simultaneous updates",
    },
    "outputs": {"left": "final estimate", "right": "final estimate", "gap": "absolute final difference"},
    "domain": "Weights in [0,1] and integer rounds from 0 to 10000. No external evidence, noise or "
              "asynchronous updates.",
    "example": {"left": 1, "right": 9, "a": 0.25, "b": 0.25, "rounds": 3},
    "transfers": [{
        "target": "Distributed temperature estimates",
        "mapping": "Two sensor nodes repeatedly average their initial temperature estimates.",
        "limit": "Communication updates estimates, not the physical temperatures. Agreement alone "
                 "cannot establish accuracy.",
    }],
    "sources": [
        "https://ora.ox.ac.uk/objects/uuid%3A6418f526-5cda-41a2-9eb5-842ab40ca5f2/files/m7380f043d977beb2189cd14f6ded794c#page=14",
    ],
}


@finite_inputs(SPEC)
def predict(left, right, a, b, rounds):
    if not (0 <= a <= 1 and 0 <= b <= 1 and 0 <= rounds <= 10000 and int(rounds) == rounds):
        raise ValueError(SPEC["domain"])
    for _ in range(int(rounds)):
        left, right = (1 - a) * left + a * right, (1 - b) * right + b * left
    return dict(left=left, right=right, gap=abs(left - right))


def checks():
    return [
        compare("Gap halves each round", predict(1, 9, 0.25, 0.25, 3)["gap"], 1,
                method="eight divided by two three times"),
        compare("Swapping without consensus", predict(1, 9, 1, 1, 3)["left"], 9,
                method="odd number of exchanges"),
        compare("Sensor average", predict(15, 25, 0.5, 0.5, 1)["right"], 20,
                method="arithmetic mean of the two measurements"),
    ]
