"""Damage, fatigue and fracture."""

from math import log10

from . import compare
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Damage, fatigue and fracture",
    "native": "Two blocks of repeated loading add to a fatigue damage index. The first block may weigh more or less "
              "than its share of life when the second runs at another load.",
    "relation": "D = (n₁/N₁)^((N₁/N₂)^sequence) + n₂/N₂. Sequence 0 is the Palmgren–Miner sum, 0.4 the Manson–Halford "
                "curve for metals. Report whether D reaches one and the cycles left at the second load.",
    "inputs": {
        "cycles_a": "cycles",
        "life_a": "cycles to reference failure",
        "cycles_b": "cycles",
        "life_b": "cycles to reference failure",
        "sequence": "exponent of the sequence effect",
    },
    "outputs": {"damage": "dimensionless", "threshold_reached": "1 at or above the nominal threshold, else 0",
                "remaining": "cycles left at load b"},
    "domain": "Nonnegative integer counts and positive integer reference lives up to 10¹². Two fixed load levels, "
              "a then b. Sequence exponent in [0,1].",
    "example": {"cycles_a": 20, "life_a": 100, "cycles_b": 30, "life_b": 50, "sequence": 0},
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


def predict(cycles_a, life_a, cycles_b, life_b, sequence=0):
    counts = (cycles_a, life_a, cycles_b, life_b)
    if min(life_a, life_b) <= 0 or not 0 <= sequence <= 1 or any(not 0 <= n <= 10**12 or int(n) != n for n in counts):
        raise ValueError(SPEC["domain"])
    a, la, b, lb = map(int, counts)
    if sequence and a and la != lb:
        weight = (la / lb) ** sequence
        used = min(1e300, 10 ** min(300, weight * log10(a / la)))
        damage = used + b / lb
        return dict(damage=damage, threshold_reached=int(damage >= 1), remaining=max(0, lb * (1 - used) - b))
    # Decide threshold equality with integers before rounding the reported fraction.
    numerator, denominator = a * lb + b * la, la * lb
    return dict(damage=numerator / denominator, threshold_reached=int(numerator >= denominator),
                remaining=max(0, denominator - numerator) / la)


def sample(r):
    a, b = (round(10 ** r.uniform(1, 6)) for _ in range(2))
    return dict(cycles_a=r.randint(0, a), life_a=a, cycles_b=r.randint(0, b), life_b=b,
                sequence=r.choice([0, r.uniform(0, .6)]))


def own_test():
    fresh, used = (predict(n, 100, 0, 50)["remaining"] for n in (0, 20))
    severe, mild = dict(cycles_a=20, life_a=100, cycles_b=0, life_b=1000), dict(cycles_a=200, life_a=1000, cycles_b=0, life_b=100)
    left = [predict(**x, sequence=s)["damage"] for s in (0, .4) for x in (severe, mild)]
    return [
        shows("Mild cycles leave less life than a fresh specimen has", used, "<", fresh),
        shows("In the plain sum a fifth of life counts the same either way", left[0], "=", left[1]),
        shows("With a sequence effect a severe start costs more", left[2], ">", left[3]),
    ]


def invariants():
    def order(x):
        x = x | dict(sequence=0)
        swapped = dict(cycles_a=x["cycles_b"], life_a=x["life_b"], cycles_b=x["cycles_a"], life_b=x["life_a"], sequence=0)
        return predict(**x)["damage"], predict(**swapped)["damage"]

    def one_load(x):
        n = x["life_a"]
        y = predict(**x | dict(life_b=n, cycles_b=x["cycles_b"] % n))
        return y["damage"], (x["cycles_a"] + x["cycles_b"] % n) / n

    return [holds("Load order immaterial without a sequence effect", sample, order),
            holds("Two blocks at one load count as one block", sample, one_load)]


def evidence():
    """Published two-level tests. The exponent 0.4 is the one Manson and Halford published, not one fitted here."""
    metals, data = {}, table("fatigue")
    for row in data["rows"]:
        counts = [round(row[k]) for k in ("cycles_first", "life_first")] + [0, round(row["life_second"])]
        left = row["cycles_left"] / row["life_second"]
        metals.setdefault(row["metal"], []).append(
            [100 * abs(predict(*counts, sequence=s)["remaining"] / counts[3] - left) for s in (.4, 0)])
    linear = "the plain Palmgren–Miner sum"
    return [versus(metals, rivals=[linear], unit="metals", error="% of life off",
                   variants={"lens": dict(sequence=.4), linear: dict(sequence=0)},
                   source=data["source"], locator=data["locator"], gives="remaining", times=(.01, "life_b"),
                   scope="Life left at a second load after part of the life was spent at a first one, with sequence 0.4.")]


def checks():
    return [
        compare("Equal load blocks", predict(10, 100, 20, 100)["damage"], 0.3,
                method="thirty of one hundred reference cycles"),
        compare("Exactly exhausted", predict(1, 3, 4, 6)["threshold_reached"], 1,
                method="one third and two thirds"),
        compare("Remaining wear allowance", predict(2, 10, 3, 5)["threshold_reached"], 0,
                method="four fifths of nominal life used"),
        compare("Severe block first", predict(4, 16, 0, 256, sequence=0.25)["remaining"], 128,
                method="a quarter of life to the power one half leaves half of the second life"),
    ]
