"""Allocation under scarcity."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import exp, isclose, log, log1p
from statistics import linear_regression, mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Allocation under scarcity",
    "native": "Allocate a divisible budget across two activities. The first has a need that comes before everything else, and a cap. "
              "Each further unit is worth less than the one before.",
    "relation": "A further unit is worth w₁(x−n)^−t in the first activity and w₂y^−s in the second, with x+y = B and x ≤ cap. "
                "Equal worth gives x = n + (B−n)a/(a+b) with a = w₁^(1/s) and b = w₂^(1/s) when t = s. "
                "When t > s the first activity takes a declining share of each further unit.",
    "inputs": {
        "budget": "resource units",
        "weight_a": "positive utility weight",
        "weight_b": "positive utility weight",
        "cap_a": "resource units",
        "need_a": "resource units that A takes before anything is weighed",
        "curvature": "how fast further units lose worth, 1 for logarithms",
        "curvature_a": "curvature t for A alone, 0 to use the common curvature s",
    },
    "outputs": {
        "amount_a": "resource units",
        "amount_b": "resource units",
        "binding": "1 if cap strictly reduces allocation to A, else 0",
        "worth": "worth of one more unit of budget",
    },
    "domain": "Positive finite budget, weights, cap and curvature. Need at least 0 and below both budget and cap. Divisible goods "
              "and positive final allocations.",
    "example": {"budget": 12, "weight_a": 2, "weight_b": 1, "cap_a": 6, "need_a": 0, "curvature": 1, "curvature_a": 0},
    "transfers": [{
        "target": "Compute budget",
        "mapping": "Use divisible compute hours and a limit on the first workload. Weights represent "
                   "assumed benefit per log hour.",
        "limit": "Assumed diminishing returns require calibration. Fixed start-up costs, discrete "
                 "jobs and interactions are excluded.",
    }, {
        "target": "Food in a household budget",
        "mapping": "Food is A. With s = 1 and t = 1/0.325, set w₁/w₂ = food^t / (budget − food) at the middle income fifth.",
        "limit": "Prices are the same for all. When curvatures differ the weights depend on the units of the budget.",
    }],
    "sources": [
        "https://en.wikipedia.org/wiki/Stone%E2%80%93Geary_utility_function",
        "https://web.stanford.edu/~boyd/papers/pdf/resource_alloc.pdf#page=7",
    ],
}


@finite_inputs(SPEC)
def predict(budget, weight_a, weight_b, cap_a, need_a=0, curvature=1, curvature_a=0):
    if min(budget, weight_a, weight_b, cap_a, curvature) <= 0 or curvature_a < 0 or not 0 <= need_a < min(budget, cap_a):
        raise ValueError(SPEC["domain"])
    if curvature_a and curvature_a != curvature:
        # Solve equal marginal worth in log odds so even a very small share survives subtraction.
        free = budget - need_a
        target = log(weight_a) - log(weight_b) + (curvature - curvature_a) * log(free)
        lo, hi = -1500., 1500.
        for _ in range(65):
            odds = (lo + hi) / 2
            scale = log1p(exp(-abs(odds)))
            if curvature_a * (min(0, odds) - scale) - curvature * (min(0, -odds) - scale) < target:
                lo = odds
            else:
                hi = odds

        def amount(log_share):
            return free * exp(log_share) if log_share > -700 else exp(log(free) + log_share)

        first = need_a + amount(min(0, odds) - scale)
        second = amount(min(0, -odds) - scale)
        binding = first > cap_a
        if cap_a < budget and isclose(first, cap_a, rel_tol=1e-12):
            # At the cap, compare marginal values before rounding the unconstrained split.
            with localcontext() as context:
                context.prec = 64
                a = Decimal(cap_a) - Decimal(need_a)
                b = Decimal(budget) - Decimal(cap_a)
                # Take a common root for extreme powers so the comparison stays representable.
                root = Decimal(max(curvature, curvature_a)) if max(curvature, curvature_a) > 1000 else Decimal(1)
                ratio = (Decimal(weight_a) / Decimal(weight_b)) ** (1 / root)
                binding = ratio * b ** (Decimal(curvature) / root) > a ** (Decimal(curvature_a) / root)
            first = min(first, cap_a)
    else:
        if curvature == 1:
            a, b = Fraction(weight_a), Fraction(weight_b)
        else:
            a, b = (Fraction((weight / max(weight_a, weight_b)) ** (1 / curvature)) for weight in (weight_a, weight_b))
        # Decide strict inequality on the supplied values before rounding either share.
        unit = (Fraction(budget) - Fraction(need_a)) / (a + b)
        first, second = Fraction(need_a) + unit * a, unit * b
        binding = first > cap_a
    if binding:
        first, second = cap_a, budget - cap_a
    else:
        first, second = float(first), float(second)
    if min(first - need_a, second) <= 0:
        raise ValueError(SPEC["domain"])
    return dict(amount_a=first, amount_b=second, binding=int(binding), worth=weight_b * second ** -curvature)


def sample(r):
    budget = r.uniform(5, 50)
    need = r.choice([0, r.uniform(0, .6) * budget])
    return dict(budget=budget, weight_a=r.uniform(.2, 5), weight_b=r.uniform(.2, 5), cap_a=need + r.uniform(.1, 1.5) * budget,
                need_a=need, curvature=r.choice([1, r.uniform(.4, 4)]), curvature_a=r.choice([0, r.uniform(.4, 4)]))


def own_test():
    poor, rich = predict(12, 1, 3, 100, need_a=6), predict(60, 1, 3, 100, need_a=6)
    return [
        shows("Loosening a cap that binds moves the split", predict(12, 2, 1, 7)["amount_a"], ">", predict(12, 2, 1, 6)["amount_a"]),
        shows("Loosening one that does not changes nothing", predict(12, 2, 1, 20)["amount_a"], "=", predict(12, 2, 1, 10)["amount_a"]),
        shows("Another unit is worth more where the budget is tight", predict(6, 2, 1, 100)["worth"], ">", predict(12, 2, 1, 100)["worth"]),
        shows("A need takes a larger share of a smaller budget", poor["amount_a"] / 12, ">", rich["amount_a"] / 60),
    ]


def _total(x, amount):
    """Worth of everything when the first activity gets this amount."""
    s = x["curvature"]

    def value(z, power):
        return log(z) if power == 1 else z ** (1 - power) / (1 - power)
    return x["weight_a"] * value(amount - x["need_a"], x.get("curvature_a") or s) + x["weight_b"] * value(x["budget"] - amount, s)


def invariants():
    def spent(x):
        y = predict(**x)
        return y["amount_a"] + y["amount_b"], x["budget"]

    def best(x):
        chosen = _total(x, predict(**x)["amount_a"])
        most = min(x["budget"], x["cap_a"]) - x["need_a"]
        others = [_total(x, x["need_a"] + most * k / 400) for k in range(1, 400)]
        return max(0, max(others) - chosen), 0

    def reweighted(x):
        return predict(**x)["amount_a"], predict(**x | dict(weight_a=7 * x["weight_a"], weight_b=7 * x["weight_b"]))["amount_a"]

    def rescaled(x):
        larger = x | {k: 3 * x[k] for k in ("budget", "cap_a", "need_a")}
        if x["curvature_a"]:
            larger["weight_a"] *= 3 ** (x["curvature_a"] - x["curvature"])
        larger = predict(**larger)
        return 3 * predict(**x)["amount_a"], larger["amount_a"]

    return [holds("Allocations sum to budget", sample, spent),
            holds("No other split is worth more", sample, best),
            holds("Only the ratio of the weights matters", sample, reweighted),
            holds("Changing budget units and weights together preserves the split", sample, rescaled)]


def _two_missing(budgets, amounts, intercept, slope):
    from math import isfinite

    if (len(budgets) != 5 or len(amounts) != 3 or not all(isfinite(b) and b > 0 for b in budgets)
            or not all(0 < a < b for a, b in zip(amounts, budgets)) or budgets[3] >= budgets[4]
            or not isfinite(intercept) or not isfinite(slope) or slope <= 0):
        raise ValueError("Give five positive budgets with the fourth below the fifth, three interior allocations, "
                         "a finite intercept and a positive slope.")
    scale = budgets[2]
    x = [b / scale for b in budgets]
    z = [a / scale for a in amounts]
    if not all(isfinite(b) and b > 0 for b in x) or not all(0 < a < b for a, b in zip(z, x)):
        raise ValueError("The normalized amounts must be finite and strictly inside the budget.")
    other = [log(b - a) for b, a in zip(x, z)]
    errors = [log(a) - intercept - slope * t for a, t in zip(z, other)]
    # In a fit with an intercept both the sum of residuals and their product sum with log B vanish.
    total = -sum(errors)
    product = -sum(e * t for e, t in zip(errors, other))

    def split(corrections):
        if not all(-700 < intercept + c < 700 for c in corrections):
            raise ValueError("The implied weights are outside the supported numeric range.")
        return [predict(b, exp(intercept + c), 1, b, curvature=slope, curvature_a=1)["amount_a"]
                for b, c in zip(x[3:], corrections)]

    def adjust(left):
        if min(left) <= 0:
            raise ValueError("The implied split leaves no second allocation.")
        a, b = map(log, left)
        if b - a <= 1e-8:
            raise ValueError("The two remaining amounts must be distinct and increasing.")
        last = (product - a * total) / (b - a)
        return total - last, last

    return scale, x[3:], z[-1], split, adjust


def recover_pair(budgets, amounts, intercept, slope):
    """Estimate the last two allocations from an unweighted fit on all five, including the missing pair.

    Regress log(A / scale) on log((budget - A) / scale), with scale the third budget. Supply only
    the first three A amounts. This local solution assumes increasing spending on B in the last pair.
    Rounded coefficients and close budgets can make recovery unreliable or impossible.
    """
    scale, x, _, split, adjust = _two_missing(budgets, amounts, intercept, slope)
    current = split((0, 0))
    for _ in range(32):
        correction = adjust([b - a for b, a in zip(x, current)])
        new = split(correction)
        if all(isclose(v, w, rel_tol=1e-11) for v, w in zip(new, current)):
            return [a * scale for a in new]
        current = new
    raise ValueError("The fitted split did not converge.")


def _curve_guesses(budgets, amounts, intercept, slope):
    scale, x, middle, split, adjust = _two_missing(budgets, amounts, intercept, slope)
    base = split((0, 0))
    out = [recover_pair(budgets, amounts, intercept, slope), [scale * v for v in base],
           [scale * exp(intercept + slope * log(b)) for b in x]]
    for left in ([b - a for b, a in zip(x, base)], x, [b - min(.9 * b, middle) for b in x],
                 [b * (1 - middle) for b in x]):
        d = adjust(left)
        for guess in (split(d), [v * exp(e) for v, e in zip(base, d)],
                      [v * (1 + e / (1 + slope * v / (b - v))) for b, v, e in zip(x, base, d)],
                      [exp(intercept + e + slope * log(t)) for t, e in zip(left, d)]):
            out.append([scale * min(b, max(0, v)) for b, v in zip(x, guess)])
    return out


def evidence():
    """Reconstruct two allocations and compare with forecasts from the first three fifths alone."""
    power = 1 / .325
    fixed = "a need and a fixed share of the rest"
    data, surveys = table("budgets"), {}
    for row in data["rows"]:
        food = [amount * share / 1000 for amount, share in zip(row["spending"], row["food_per_mille"])]
        surveys.setdefault(row["country"], []).append((row["spending"], food))
    more = [{country: mean(food[fifth] / food[2] for _, food in each) for country, each in surveys.items()} for fifth in (3, 4)]
    original = "the original fixed-curvature allocation"
    previous = [fixed, "the same amount of food whatever the budget", "the same step up from fifth to fifth",
                "the usual ratio to the middle fifth elsewhere"]
    fitted = ["the fitted curve alone", "using the whole budget in the curve"]
    for left in ("the fitted remainder", "the whole budget", "the middle food amount", "the middle food share"):
        fitted.extend(f"{method} using {left}" for method in (
            "one allocation step", "multiplying by the residual factor", "a linear correction", "a direct power"))
    raw, errors = {}, {}
    for country, each in surveys.items():
        raw[country], errors[country] = [], []
        for spending, food in each:
            same = mean(food[:3])
            share = min(max(linear_regression(spending[:3], food[:3]).slope, 1e-9), 1 - 1e-9)
            need = max(0, (same - share * mean(spending[:3])) / (1 - share))
            weight = food[2] ** power / (spending[2] - food[2])
            # Simulate reported coefficients. These use both of the allocations being recovered.
            scale = spending[2]
            fit = linear_regression([log((b - a) / scale) for b, a in zip(spending, food)], [log(a / scale) for a in food])
            intercept, slope = round(fit.intercept, 4), round(fit.slope, 4)
            guesses = _curve_guesses(spending, food[:3], intercept, slope) if slope > 0 else None
            for i, (budget, eaten) in enumerate(zip(spending[3:], food[3:])):
                old = [100 * abs(guess / eaten - 1) for guess in (
                    predict(budget, weight, 1, budget, curvature_a=power)["amount_a"],
                    predict(budget, share, 1 - share, budget, need)["amount_a"], same, food[2] + (i + 1) * (food[2] - food[1]),
                    food[2] * usual(more[i], country))]
                raw[country].append(old)
                # A nonpositive slope cannot represent two diminishing marginal returns. Keep that survey in the score.
                new = [100 * abs(g[i] / eaten - 1) for g in guesses] if guesses else [old[0]] * (1 + len(fitted))
                errors[country].append([new[0], *old, *new[1:]])
    description = dict(unit="countries' household budgets", error="% off the spending on food", source=data["source"],
                       locator=data["locator"], gives="amount_a")
    direct = dict(curvature_a=power, curvature=1, need_a=0)
    simple = dict(curvature_a=0)
    forecast = versus(raw, rivals=previous, variants={"lens": direct, fixed: simple}, **description,
                      scope="The middle fifth anchors unequal curvatures. The two richer fifths test them.")
    study = versus(errors, rivals=[original, *previous, *fitted], variants={original: direct, fixed: simple}, **description,
                   scope="Recover the top two fifths from log food on log other spending fitted to all five, normalized "
                         "by the middle budget and rounded to four decimals. A nonpositive slope uses the old split. "
                         "The direct ranges apply only to the original equations. Forecasts alone remain inconclusive.")
    return [study | dict(cases="reconstructions", reconstruction="a curve fitted using both missing amounts", forecast=forecast)]


def checks():
    return [
        compare("Equal weights", predict(10, 1, 1, 10)["amount_a"], 5,
                method="symmetry and strict concavity"),
        compare("Equal marginal returns", predict(12, 2, 1, 12)["amount_b"], 4,
                method="marginal values 2/8 and 1/4 coincide"),
        compare("Capped compute hours", predict(12, 2, 1, 6)["amount_b"], 6,
                method="at equal hours A still has higher marginal value but cannot receive more"),
        compare("Cap reached", predict(12, 2, 1, 6)["binding"], 1, method="without the cap A would get eight", atol=0),
        compare("A need first", predict(12, 2, 1, 20, need_a=3)["amount_a"], 9, method="three, and two thirds of the other nine"),
        compare("Worth of another unit", predict(12, 2, 1, 20, 3, 2)["worth"],
                (_total(dict(weight_a=2, weight_b=1, need_a=3, curvature=2, budget=12 + 1e-5), predict(12 + 1e-5, 2, 1, 20, 3, 2)["amount_a"])
                 - _total(dict(weight_a=2, weight_b=1, need_a=3, curvature=2, budget=12 - 1e-5), predict(12 - 1e-5, 2, 1, 20, 3, 2)["amount_a"]))
                / 2e-5, atol=1e-7, method="total worth just above and just below this budget"),
    ]
