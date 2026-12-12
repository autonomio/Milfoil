"""Damage, fatigue and fracture."""

from . import compare


SPEC = {
    "title": "Damage, fatigue and fracture",
    "native": "Two blocks of repeated loading contribute linearly to a fatigue damage index.",
    "relation": "Palmgren–Miner sum D = n₁/N₁ + n₂/N₂. Report whether D reaches one.",
    "inputs": {
        "cycles_a": "cycles",
        "life_a": "cycles to reference failure",
        "cycles_b": "cycles",
        "life_b": "cycles to reference failure",
    },
    "outputs": {"damage": "dimensionless", "threshold_reached": "1 at or above the nominal threshold, else 0"},
    "domain": "Nonnegative integer counts and positive integer reference lives up to 10¹². Fixed load "
              "levels and no sequence effects.",
    "example": {"cycles_a": 20, "life_a": 100, "cycles_b": 30, "life_b": 50},
    "transfers": [{
        "target": "Wear budget for a replaceable component",
        "mapping": "Map reference lives to the number of cycles at each operating condition.",
        "limit": "Illustrative additive wear index only. No reliability guarantee, safety decision or "
                 "prediction of individual failure.",
    }],
    "sources": [
        "https://apps.peer.berkeley.edu/publications/peer_reports/reports_2004/0407.pdf#page=168",
        "https://ocw.mit.edu/courses/3-032-mechanical-behavior-of-materials-fall-2007/pages/lecture-notes/",
    ],
}


def predict(cycles_a, life_a, cycles_b, life_b):
    counts = (cycles_a, life_a, cycles_b, life_b)
    if min(life_a, life_b) <= 0 or any(not 0 <= n <= 10**12 or int(n) != n for n in counts):
        raise ValueError(SPEC["domain"])
    a, la, b, lb = map(int, counts)
    # Decide threshold equality with integers before rounding the reported fraction.
    numerator, denominator = a * lb + b * la, la * lb
    return dict(damage=numerator / denominator, threshold_reached=int(numerator >= denominator))


def checks():
    return [
        compare("Equal load blocks", predict(10, 100, 20, 100)["damage"], 0.3,
                method="thirty of one hundred reference cycles"),
        compare("Exactly exhausted", predict(1, 3, 4, 6)["threshold_reached"], 1,
                method="one third and two thirds"),
        compare("Remaining wear allowance", predict(2, 10, 3, 5)["threshold_reached"], 0,
                method="four fifths of nominal life used"),
    ]
