"""Scaling with size."""

from math import exp, log
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Scaling with size",
    "native": "The same kind of thing comes in many sizes. Some amount grows with size, but not in proportion, so a large one is not a "
              "small one multiplied.",
    "relation": "Y₂ = Y₁(M₂/M₁)^b. Surfaces of one shape follow its volume with b = 2/3, metabolism follows body mass with b near 3/4, "
                "and the output of cities follows their people with b near 1.15. At b = 1 size does not matter per unit.",
    "inputs": {
        "amount": "amount at the known size",
        "size": "size units",
        "new_size": "size units",
        "exponent": "dimensionless",
    },
    "outputs": {"new_amount": "amount at the new size", "per_unit": "amount per unit of size, new over known",
                "per_doubling": "factor on the amount for every doubling of size"},
    "domain": "Positive finite amount and sizes, exponent in [−5,5]. One exponent over the whole range, things of one kind.",
    "example": {"amount": 6, "size": 1, "new_size": 8, "exponent": 2 / 3},
    "transfers": [{
        "target": "Cost of a larger plant",
        "mapping": "Size is capacity and the amount is building cost. An exponent near 0.6 is the engineers' rule of thumb.",
        "limit": "The exponent needs plants of the same design. A change of technology, site or material breaks the line.",
    }, {
        "target": "Support work in a growing company",
        "mapping": "Size is customers and the amount is requests. Compare the fitted exponent with 1.",
        "limit": "Differences between companies of different size are not the path of one company as it grows.",
    }],
    "sources": [
        "https://doi.org/10.1126/science.276.5309.122",
        "https://doi.org/10.1073/pnas.0610172104",
        "https://en.wikipedia.org/wiki/Square%E2%80%93cube_law",
    ],
}


@finite_inputs(SPEC)
def predict(amount, size, new_size, exponent):
    if min(amount, size, new_size) <= 0 or abs(exponent) > 5:
        raise ValueError(SPEC["domain"])
    steps = log(new_size) - log(size)
    if abs(steps * exponent) + abs(steps) + abs(log(amount)) > 600:
        raise ValueError(SPEC["domain"])
    return dict(new_amount=amount * exp(exponent * steps), per_unit=exp((exponent - 1) * steps), per_doubling=2 ** exponent)


def sample(r):
    return dict(amount=r.uniform(.1, 10), size=10 ** r.uniform(-2, 3), new_size=10 ** r.uniform(-2, 3), exponent=r.uniform(-.5, 1.5))


def own_test():
    small, large = predict(6, 1, 8, 2 / 3), predict(6, 1, 8, 1)
    return [
        shows("Eight times the volume has less surface for each unit", small["per_unit"], "<", 1),
        shows("In proportion, size makes no difference for each unit", large["per_unit"], "=", 1),
        shows("Above one, each unit brings more in a larger whole", predict(6, 1, 8, 1.15)["per_unit"], ">", 1),
    ]


def invariants():
    def units(x):
        return predict(**x)["new_amount"], predict(**x | dict(size=1000 * x["size"], new_size=1000 * x["new_size"]))["new_amount"]

    def in_steps(x):
        half = (x["size"] * x["new_size"]) ** .5
        way = predict(**x | dict(new_size=half))["new_amount"]
        return predict(way, half, x["new_size"], x["exponent"])["new_amount"], predict(**x)["new_amount"]

    def shares(x):
        y = predict(**x)
        return y["per_unit"] * x["amount"] / x["size"], y["new_amount"] / x["new_size"]

    def doubled(x):
        y = predict(**x | dict(new_size=2 * x["size"]))
        return y["new_amount"], x["amount"] * y["per_doubling"]

    return [holds("Only the ratio of the sizes matters", sample, units),
            holds("Two steps in size give what one step gives", sample, in_steps),
            holds("Amount per unit is the amount over the size", sample, shares),
            holds("Every doubling multiplies the amount alike", sample, doubled)]


def _larger_half(sizes, amounts, exponent):
    """Forecast the larger half from the smaller, both as geometric means. Returns forecast over found."""
    half = len(sizes) // 2
    (m, y), (big, found) = ([exp(mean(map(log, v[part]))) for v in (sizes, amounts)] for part in (slice(half), slice(half, None)))
    return predict(y, m, big, exponent)["new_amount"] / found


def evidence():
    """The exponents 3/4 and 1.15 were published before these data were put together. Nothing is fitted here."""
    animals, cities = table("metabolism"), table("cities")
    return [
        versus({row["family"]: [abs(log(_larger_half(row["mass_g"], row["basal_rate"], b), 2)) for b in (3 / 4, 1)] for row in animals["rows"]},
               rival="metabolism in proportion to mass", unit="families of mammals", error="doublings off",
               source=animals["source"], locator=animals["locator"],
               scope="Basal metabolic rate of the heavier half of the species of a family from the lighter half, with exponent 3/4."),
        versus({row["country"]: [100 * abs(_larger_half(row["people"], row["gdp_million_euro"], b) - 1) for b in (1.15, 1)]
                for row in cities["rows"]},
               rival="output in proportion to people", unit="countries", error="% off the output of the larger cities",
               source=cities["source"], locator=cities["locator"],
               scope="GDP of the larger half of the metropolitan regions of a country from the smaller half, with exponent 1.15."),
    ]


def checks():
    return [
        compare("Surface of a larger cube", predict(6, 1, 8, 2 / 3)["new_amount"], 24, method="a side of two has six faces of four"),
        compare("Surface per volume", predict(6, 1, 8, 2 / 3)["per_unit"], .5, method="24/8 against 6/1"),
        compare("Sixteen times the mass", predict(1, 1, 16, 3 / 4)["new_amount"], 8, method="the fourth root of sixteen, cubed"),
        compare("A doubling", predict(5, 3, 7, 2)["per_doubling"], 4, method="two squared"),
    ]
