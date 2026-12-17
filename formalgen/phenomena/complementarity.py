"""Complements and substitutes."""

from math import exp, expm1, isfinite, log, log1p, sqrt
from statistics import mean, pvariance

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Complements and substitutes",
    "native": "Two ingredients make one product. They may replace each other, or each may be worth more the more there is of the other.",
    "relation": "Y = (wA^r + (1−w)B^r)^(1/r). At r = 1 they replace each other at a fixed rate. At r = 0 it is A^w B^(1−w). Far below 0 the "
                "scarcer one sets the output. One more of each together adds (1−r)Y_A Y_B/Y beyond one more of either alone.",
    "inputs": {
        "amount_a": "ingredient units",
        "amount_b": "ingredient units",
        "weight_a": "weight of A, between 0 and 1",
        "substitution": "r, at most 1. The elasticity of substitution is 1/(1−r)",
    },
    "outputs": {"output": "product units", "worth_a": "product per further unit of A", "worth_b": "product per further unit of B",
                "boost": "rise in the worth of A for each further unit of B"},
    "domain": "Positive finite amounts, weight strictly between 0 and 1, substitution in [−100,1]. Twice of both makes twice the product.",
    "example": {"amount_a": 4, "amount_b": 1, "weight_a": 0.5, "substitution": 0},
    "transfers": [{
        "target": "Staff and software",
        "mapping": "A is hours of work, B licences. Find r from what each brings alone and together.",
        "limit": "One fixed r over the whole range. Learning, fixed costs and limits of scale are excluded.",
    }, {
        "target": "Two nutrients and the growth of a meadow",
        "mapping": "A and B are the nitrogen and phosphorus the plants can reach. A trial adds neither, one, the other and both.",
        "limit": "Says nothing about a third shortage, such as water, which can hold growth back whatever is added.",
    }, {
        "target": "Combined efficiency of two generating units",
        "mapping": "A and B are gross efficiencies from separate samples. Set w to A's share of the remaining "
                   "electricity output and r to −1. Heat inputs add, so reciprocals of efficiency average by output.",
        "limit": "Reconstruction with a known output mix. Each sample must represent its unit at the remaining loads.",
    }],
    "sources": [
        "https://doi.org/10.2307/1927286",
        "https://en.wikipedia.org/wiki/Constant_elasticity_of_substitution",
        "https://doi.org/10.1111/j.1461-0248.2011.01651.x",
        "https://www.eia.gov/tools/faqs/faq.php?id=107&t=1",
    ],
}


@finite_inputs(SPEC)
def predict(amount_a, amount_b, weight_a, substitution):
    if min(amount_a, amount_b) <= 0 or not 0 < weight_a < 1 or not -100 <= substitution <= 1:
        raise ValueError(SPEC["domain"])
    r, w = substitution, weight_a
    apart = log(amount_a) - log(amount_b)
    if abs(r * apart) > 600 or max(abs(log(amount_a)), abs(log(amount_b))) > 200:
        raise ValueError(SPEC["domain"])
    # In logarithms, so that r = 0 is the limit of its neighbours and not a division by zero.
    above = log1p(w * expm1(r * apart)) / r if r else w * apart
    output = amount_b * exp(above)
    worth_a, worth_b = w * exp((1 - r) * (above - apart)), (1 - w) * exp((1 - r) * above)
    return dict(output=output, worth_a=worth_a, worth_b=worth_b, boost=(1 - r) * worth_a * worth_b / output)


def sample(r):
    return dict(amount_a=r.uniform(.2, 10), amount_b=r.uniform(.2, 10), weight_a=r.uniform(.1, .9), substitution=r.choice([0, 1, r.uniform(-3, 1)]))


def own_test():
    def more(r):
        base, a, b, both = (predict(x, y, .5, r)["output"] for x, y in ((1, 1), (2, 1), (1, 2), (2, 2)))
        return (a - base) + (b - base), both - base
    (replaced, together), (apart, paired) = more(1), more(-2)
    return [
        shows("Substitutes bring together what they bring apart", together, "=", replaced),
        shows("Complements bring more together", paired, ">", apart),
        shows("Nearly fixed proportions leave more of one almost useless", predict(8, 1, .5, -20)["worth_a"], "<", 1e-9),
    ]


def invariants():
    def twice(x):
        return 2 * predict(**x)["output"], predict(**x | dict(amount_a=2 * x["amount_a"], amount_b=2 * x["amount_b"]))["output"]

    def paid_out(x):
        y = predict(**x)
        return y["worth_a"] * x["amount_a"] + y["worth_b"] * x["amount_b"], y["output"]

    def renamed(x):
        y = predict(x["amount_b"], x["amount_a"], 1 - x["weight_a"], x["substitution"])
        return predict(**x)["worth_a"], y["worth_b"]

    def slope(x):
        h = 1e-5 * x["amount_b"]
        up, down = (predict(**x | dict(amount_b=x["amount_b"] + d))["worth_a"] for d in (h, -h))
        return predict(**x)["boost"], (up - down) / (2 * h)

    return [holds("Twice of both makes twice the product", sample, twice),
            holds("Each unit paid its worth uses up the product", sample, paid_out),
            holds("Exchanging the names of the ingredients changes nothing", sample, renamed),
            holds("The boost is how fast the worth of one rises with the other", sample, slope, rtol=1e-6)]


def _reach(gain, r):
    """How many times as much of one nutrient there must be if adding it multiplies growth by `gain`, with equal weights."""
    if not r:
        return gain ** 2
    inside = 2 * gain ** r - 1
    # With complements no amount of one explains a gain this large. Take a great deal of it.
    return min(1e6, max(1e-6, inside ** (1 / r))) if inside > 0 else (1e6 if gain > 1 else 1e-6)


def _both(row, r):
    a, b = (_reach(row[k] / row["neither"], r) for k in ("nitrogen", "phosphorus"))
    return row["neither"] * predict(a, b, .5, r)["output"]


def _contrast(control, first, second, interaction, within_ss):
    n = len(control)
    if (not n or len(first) != n or len(second) != n
            or not all(isfinite(x) and x >= 0 for group in (control, first, second) for x in group)
            or not isfinite(interaction) or not isfinite(within_ss) or within_ss < 0):
        raise ValueError("Give three equal, nonempty groups of nonnegative measurements, a finite contrast and nonnegative scatter.")
    a, b, c = [[sqrt(x) for x in group] for group in (control, first, second)]
    # At r = 1/2 the additive scale is square-root output. The interaction is the departure on this scale.
    root = mean(b) + mean(c) - mean(a) + interaction
    variances = list(map(pvariance, (a, b, c)))
    # Allow for half a unit in the second decimal of rounding in the two summaries.
    remaining = within_ss - n * sum(variances)
    limit = n * (n - 1) * (root + .005) * (root + .005)
    if not isfinite(root * root) or root < -.005 or remaining < -.005 or remaining > limit + .005:
        raise ValueError("The summaries are inconsistent with the three supplied groups.")
    return max(0., root), variances, within_ss / n if n > 1 else 0.


def factorial_output(control, first, second, interaction, within_ss):
    """Recover a missing fourth mean in a balanced two-by-two factorial summary.

    Give the three observed groups in original units. On square roots, interaction is the difference
    between the effect of the first input with and without the second. Supply the total within-cell
    sum of squares on that same scale, including block variation. Rounding can affect the result.
    """
    root, variances, total = _contrast(control, first, second, interaction, within_ss)
    # Squared mean plus variance on the root scale gives the original arithmetic mean.
    result = root * root + max(0., total - sum(variances))
    if not isfinite(result):
        raise ValueError("The recovered mean is outside the supported numeric range.")
    return result


def _factorial_guesses(row):
    x, y, z, delta, ss = (row[k] for k in ("control", "first", "second", "interaction", "within_ss"))
    root, variances, total = _contrast(x, y, z, delta, ss)
    a, b, c = map(mean, (x, y, z))
    v0, v1, v2 = variances
    fitted = root * root
    return (factorial_output(x, y, z, delta, ss), fitted, fitted + total / 4, fitted + mean(variances),
            fitted + v0, fitted + (v1 + v2) / 2, fitted + min(variances), fitted + max(variances),
            fitted + max(0., total - v1 - v2), max(0., sqrt(b) + sqrt(c) - sqrt(a) + delta) ** 2,
            fitted * (1 + total / (a + b + c + fitted)))


def _meadows(data):
    """Reconstruct joint growth and retain the original pooled forecast as a comparison."""

    def off(row, guess):
        return 100 * abs(guess / row["both"] - 1)

    r = .5
    gains = {key: {row["site"]: row[key] / row["neither"] for row in data["rows"]} for key in ("nitrogen", "phosphorus")}

    def pooled(row):
        site = row["site"]
        estimates = {k: row["neither"] * sqrt(g[site] * usual(g, site)) for k, g in gains.items()}
        return _both(row | estimates, r)

    added = {row["site"]: row["nitrogen"] + row["phosphorus"] - row["neither"] for row in data["rows"]}
    extra = {row["site"]: row["both"] / added[row["site"]] for row in data["rows"]}
    summary = table("growth_contrasts")
    plots = {r["site"]: r for r in summary["rows"]}
    errors = {}
    for row in data["rows"]:
        site = row["site"]
        estimate, *alternatives = _factorial_guesses(plots[site])
        guesses = [estimate, pooled(row), _both(row, r), added[site],
                   row["nitrogen"] * row["phosphorus"] / row["neither"],
                   max(row["nitrogen"], row["phosphorus"]), added[site] * usual(extra, site), *alternatives]
        errors[site] = [[off(row, guess) for guess in guesses]]
    direct = "the original pooled single-treatment gains"
    previous = ["the site's own gains alone", "gains that simply add up", "gains that multiply",
                "the better of the two alone", "the usual extra elsewhere"]
    settings = {"weight_a": .5, "substitution": .5}
    former = versus({site: [cases[0][1:7]] for site, cases in errors.items()}, rivals=previous, unit="grasslands",
                    error="% off the growth with both", source=data["source"], locator=data["locator"], gives="output",
                    variants={"lens": settings},
                    scope="Growth with both nutrients from the pooled single-treatment gains at r = 0.5.")
    study = versus(errors, rivals=[direct, *previous, "the squared root mean",
                                  "pooled scatter", "the mean of the three known variances", "control variance",
                                  "average single-treatment variance", "the smallest known variance", "the largest known variance",
                                  "subtracting only single-treatment scatter", "applying the contrast to roots of means",
                                  "sharing total scatter in proportion to output"],
                  unit="grasslands", error="% off the growth with both",
                  source=data["source"], locator=data["locator"] + ". " + summary["locator"], gives="output",
                  variants={direct: settings},
                  scope="Reconstruct the mean from two rounded square-root summaries computed with the joint treatment. "
                        "The direct range uses the previous geometric pooling of local and typical single-treatment "
                        "gains at r = 0.5. Those forecasts alone remain inconclusive.")
    return study | dict(reconstruction="an interaction and scatter measured with the joint treatment", forecast=former)


def _efficiencies(rows):
    """Only sample heat is known when predicting the efficiency over the other hours."""
    found = {}
    for row in rows:
        if held_back(row["site"]):
            continue
        output = row["first"][-1] + row["second"][-1]
        found.setdefault(row["site"], []).append(3.412 * output / row["remaining_heat"])
    rates = {site: mean(values) for site, values in found.items()}
    typical = {site: usual(rates, site) for site in {row["site"] for row in rows}}
    errors = {}
    for row in rows:
        site = row["site"]
        _, na, pa, ha, ga = row["first"]
        _, nb, pb, hb, gb = row["second"]
        a, b = 3.412 * pa / ha, 3.412 * pb / hb
        w, hours = ga / (ga + gb), na / (na + nb)
        linear = w * a + (1 - w) * b
        variance = w * (1 - w) * (a - b) ** 2
        guesses = (
            predict(a, b, w, -1)["output"], (w * sqrt(a) + (1 - w) * sqrt(b)) ** 2,
            linear, a**w * b**(1 - w), max(a, b), typical[site],
            2 * a * b / (a + b), 3.412 * (pa + pb) / (ha + hb), min(a, b),
            max(min(a, b), linear - variance / linear), (w / sqrt(a) + (1 - w) / sqrt(b)) ** -2,
            hours * a + (1 - hours) * b, 1 / (hours / a + (1 - hours) / b),
        )
        observed = 3.412 * (ga + gb) / row["remaining_heat"]
        errors.setdefault(site, []).append([100 * abs(guess / observed - 1) for guess in guesses])
    return errors


def evidence():
    units = table("unit_efficiencies")
    efficiency = ["square root mean squared", "arithmetic mean", "geometric mean", "higher efficiency",
                  "usual efficiency at other plants", "equal output shares", "combined sample efficiency",
                  "lower efficiency", "arithmetic mean less variance over mean", "power mean at −0.5",
                  "arithmetic mean by hours", "harmonic mean by hours"]
    plant = versus(_efficiencies(units["rows"]), rivals=efficiency, unit="power plants", error="% off combined gross efficiency",
                    source=units["source"], locator=units["locator"], gives="output",
                    variants={"lens": {"substitution": -1}},
                    scope="Gross efficiency of two units outside 100 metered hours per unit, given their remaining "
                          "electricity output shares. All pairs and years at one plant count together.")
    return [_meadows(table("grasslands")), plant]


def checks():
    return [
        compare("A square root of each", predict(4, 1, .5, 0)["output"], 2, method="the root of four times one"),
        compare("Plain substitutes", predict(4, 2, .25, 1)["output"], 2.5, method="a quarter of four and three quarters of two"),
        compare("Harmonic mean", predict(1, 3, .5, -1)["output"], 1.5, method="two over one plus a third"),
        compare("Worth of A", predict(4, 1, .5, 0)["worth_a"], .25, method="slope of the square root at four"),
        compare("Worth of B", predict(1, 3, .5, -1)["worth_b"], .125, method="half of (1.5/3) squared"),
        compare("Boost", predict(1, 1, .5, -1)["boost"], .5, method="twice a half times a half"),
    ]
