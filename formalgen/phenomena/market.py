"""Exchange and price formation."""

from math import isfinite
from statistics import linear_regression, mean, median

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Exchange and price formation",
    "native": "Find the intersection of upward supply and downward demand with nonnegative price and quantity. A tax per unit can "
              "stand between what buyers pay and sellers get.",
    "relation": "Supply = a + b(p − t), demand = c − dp, clearing price p = (c − a + bt)/(b + d).",
    "inputs": {
        "supply_base": "units at zero price",
        "supply_slope": "units per price",
        "demand_base": "units at zero price",
        "demand_slope": "units lost per price",
        "tax": "currency per unit, between buyer and seller",
    },
    "outputs": {"price": "currency per unit, paid by buyers", "quantity": "units",
                "seller_price": "currency per unit, kept by sellers",
                "lost": "currency, gains from the trades that the tax prevents"},
    "domain": "demand_base ≥ supply_base and positive slope magnitudes. supply_base is below zero where sellers need a least "
              "price. Nonnegative tax that leaves a nonnegative quantity and seller price.",
    "example": {"supply_base": 2, "supply_slope": 1, "demand_base": 14, "demand_slope": 2, "tax": 0},
    "transfers": [{
        "target": "Compute capacity market",
        "mapping": "Use a price per compute hour and scheduled supply and demand in compute hours.",
        "limit": "Divisible hours, no rationing, indivisibility, reserve prices or strategic bids.",
    }, {
        "target": "Who pays a fee",
        "mapping": "The fee is the tax. The side that reacts less to price carries the larger part, whoever hands it over.",
        "limit": "Straight schedules close to the old price. A single large seller sets prices differently.",
    }, {
        "target": "Repeated auctions",
        "mapping": "In the laboratory, start at the first price, move three quarters of the way to each later observation, "
                   "then add a quarter of the change in clearing price for the next round. In classes carry forward 30% of "
                   "the last gap from clearing at the midpoint.",
        "limit": "Requires earlier prices. The returned price itself is immediate clearing. Recent prices alone did about "
                 "as well in the laboratory.",
    }],
    "sources": [
        "https://www.core-econ.org/wp-content/uploads/2018/01/L8.6.1-Shifts-in-demand-and-supply.pdf#page=1",
    ],
}


@finite_inputs(SPEC)
def predict(supply_base, supply_slope, demand_base, demand_slope, tax=0):
    if supply_base > demand_base or min(supply_slope, demand_slope) <= 0 or tax < 0:
        raise ValueError(SPEC["domain"])
    scale = max(supply_slope, demand_slope)
    fraction = (supply_slope / scale) / (supply_slope / scale + demand_slope / scale)
    gap = demand_base - supply_base
    untaxed = (gap / (supply_slope / scale + demand_slope / scale)) / scale
    fewer = fraction * demand_slope * tax
    quantity, seller = supply_base + fraction * gap - fewer, untaxed - (1 - fraction) * tax
    if min(quantity, seller) < 0:
        raise ValueError(SPEC["domain"])
    return dict(price=untaxed + fraction * tax, quantity=quantity, seller_price=seller, lost=tax * fewer / 2)


def sample(r):
    while True:
        x = dict(supply_base=r.uniform(-10, 10), supply_slope=r.uniform(.2, 5), demand_base=r.uniform(10, 60),
                 demand_slope=r.uniform(.2, 5), tax=r.choice([0, r.uniform(0, 5)]))
        try:
            predict(**x)
        except ValueError:
            continue
        return x


def own_test():
    before, scarcer = predict(2, 1, 14, 2), predict(-1, 1, 14, 2)
    return [
        shows("Scarcer supply raises the price", scarcer["price"], ">", before["price"]),
        shows("and lowers the volume", scarcer["quantity"], "<", before["quantity"]),
        shows("Stronger demand raises both", predict(2, 1, 17, 2)["quantity"], ">", before["quantity"]),
        shows("Buyers who react less carry most of a tax", predict(2, 4, 14, 1, 1)["price"] - predict(2, 4, 14, 1)["price"], ">", .5),
    ]


def invariants():
    def cleared(x):
        y = predict(**x)
        return x["supply_base"] + x["supply_slope"] * y["seller_price"], x["demand_base"] - x["demand_slope"] * y["price"]

    def handed_over(x):
        # Buyers who pay the tax themselves offer that much less.
        lower = x | dict(tax=0, demand_base=x["demand_base"] - x["demand_slope"] * x["tax"])
        return predict(**x)["seller_price"], predict(**lower)["price"]

    def recounted(x):
        cents = x | dict(supply_slope=x["supply_slope"] / 100, demand_slope=x["demand_slope"] / 100, tax=100 * x["tax"])
        here, there = predict(**x), predict(**cents)
        return here["quantity"] + here["price"], there["quantity"] + there["price"] / 100

    return [holds("Quantity supplied equals quantity demanded", sample, cleared),
            holds("It makes no difference which side hands over the tax", sample, handed_over),
            holds("Counting in cents changes no quantity", sample, recounted)]


def next_price(prices, previous_clearing, clearing):
    """Estimate the next laboratory round from completed rounds and the two schedules' clearing prices."""
    prices = tuple(prices)
    if not prices or not all(isfinite(x) and x >= 0 for x in (*prices, previous_clearing, clearing)):
        raise ValueError("Supply earlier prices and both clearing prices as finite nonnegative numbers.")
    recent = prices[0]
    for price in prices[1:]:
        recent = .25 * recent + .75 * price
    return max(0, recent + .25 * (clearing - previous_clearing))


def evidence():
    """Where prices settle in double auctions, in the laboratory and in classes."""
    found = []
    crossing = "immediate clearing"
    for data, unit, keep, scope in (
        (table("auctions"), "laboratory markets", .8,
         "Forecast each later round using only completed rounds and the scheduled change in clearing price. Give the most "
         "recent price 75% weight and pass on 25% of a schedule change. Count each trade once at the price paid by the buyer."),
        (table("classes"), "classroom markets", .3,
         "Keep 30 % of the gap on one teaching platform. Seven countries, mostly the U.S. and Canada."),
    ):
        sources, errors = {}, {}
        laboratory = unit == "laboratory markets"
        rivals = [crossing, "the average of all values and costs", "the last price of the first half",
                  "the mean price of the first half"]
        if laboratory:
            rivals[:0] = ["80% of the last first-half gap carried forward from clearing", "the last completed round",
                          "the mean of the last two rounds", "the mean of the last three rounds", "the median of the last three rounds",
                          "recent prices without the schedule change"]
        for row in data["rows"]:
            guesses = _settles(row["values"], row["costs"]), mean(row["values"] + row["costs"])
            sources.setdefault(row[data["columns"][0]], []).extend((*guesses, price) for price in row["prices"])
        for source, rounds in sources.items():
            half = len(rounds) // 2
            if not half:
                continue
            old, _, last = rounds[half - 1]
            gap = keep * (last - old)
            prices = [p for _, _, p in rounds[:half]]
            average = mean(prices)
            errors[source] = []
            for target, middle, price in rounds[half:]:
                frozen = max(0, target + gap)
                estimates = [frozen]
                if laboratory:
                    estimates = [next_price(prices, old, target), frozen, prices[-1], mean(prices[-2:]),
                                 mean(prices[-3:]), median(prices[-3:]), next_price(prices, old, old)]
                    old = target
                    prices.append(price)
                errors[source].append([100 * abs(guess / price - 1) for guess in (*estimates, target, middle, last, average)])
        found.append(versus(errors, rivals=rivals, unit=unit,
                            error="% off the price", source=data["source"], locator=data["locator"], gives="price",
                            variants={crossing: {}}, scope=scope + " Weights come from development markets. The price "
                            "output itself and its range describe immediate clearing."))
    return found


def _settles(values, costs):
    """Price from straight schedules through the three units on either side of the crossing."""
    values, costs = sorted(values, reverse=True), sorted(costs)
    both = list(zip(values, costs))
    traded = sum(v >= c for v, c in both)
    units = [(i + .5, v, c) for i, (v, c) in enumerate(both) if traded - 3 <= i < traded + 3]
    count, near_values, near_costs = zip(*units)
    if min(len(set(near_values)), len(set(near_costs))) > 1:
        demand, supply = linear_regression(near_values, count), linear_regression(near_costs, count)
        return predict(supply.intercept, supply.slope, demand.intercept, -demand.slope)["price"]
    # Level schedules meet along a range of prices. Take its middle.
    most = min([values[traded - 1], *costs[traded:traded + 1]])
    least = max([costs[traded - 1], *values[traded:traded + 1]])
    return (most + least) / 2


def checks():
    return [
        compare("Clearing price", predict(2, 1, 14, 2)["price"], 4,
                method="supply and demand both equal six at price four"),
        compare("Equal intercepts", predict(5, 2, 5, 4)["price"], 0,
                method="the schedules already coincide at zero price"),
        compare("Hours after capacity expansion", predict(5, 1, 14, 2)["quantity"], 8,
                method="price three makes eight hours demanded and eight offered"),
        compare("Tax of three", predict(2, 1, 14, 2, 3)["price"], 5, method="at five buyers want four, at two sellers offer four"),
        compare("Trades lost to it", predict(2, 1, 14, 2, 3)["lost"], 3, method="triangle of two units times a tax of three"),
    ]
