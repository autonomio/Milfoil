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
    }, {
        "target": "Recover payments from an order log",
        "mapping": "Match each incoming unit to the best compatible standing quote on the other side. Apply the auction's "
                   "payment rule. Average the reconstructed buyer payments.",
        "limit": "Requires the ordered submissions for the completed round. Ten-second quotes, one active quote per trader. "
                 "A random price can only be estimated in expectation.",
    }],
    "sources": [
        "https://www.core-econ.org/wp-content/uploads/2018/01/L8.6.1-Shifts-in-demand-and-supply.pdf#page=1",
        "https://github.com/ikicab/Trading-in-a-Black-Box/blob/master/Data%20overview.pdf",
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


def replay_orders(orders, rule="first"):
    """Reconstruct buyer payments from (second, signed trader number, limit) in submission order.

    Positive numbers buy, negative numbers sell. None takes the best opposite quote or lapses.
    First pays the resting price, bid pays the buyer's bid, random returns the expected midpoint.
    """
    if rule not in ("first", "bid", "random"):
        raise ValueError("Choose first, bid or random.")
    previous, clean = None, []
    for second, trader, limit in orders:
        if (type(second) is not int or second < 0 or (previous and second < previous[0])
                or type(trader) is not int or not trader
                or (limit is not None and (type(limit) not in (int, float) or not isfinite(limit) or limit < 0))):
            raise ValueError("Use ordered nonnegative integer seconds, nonzero signed trader numbers and nonnegative limits.")
        order = second, trader, limit
        if order != previous:
            clean.append(order)
            previous = order
    return _match(clean, rule)


def _match(orders, rule, *, lifetime=10, replace=True, best=True):
    book, prices = {}, []
    for index, (second, trader, limit) in enumerate(orders):
        key = trader if replace else index
        book.pop(key, None)
        book = {k: quote for k, quote in book.items() if second - quote[0] < lifetime}
        side = 1 if trader > 0 else -1
        possible = [k for k, (_, other, price) in book.items()
                    if side * other < 0 and (limit is None or side * (limit - price) >= 0)]
        if not possible:
            if limit is not None:
                book[key] = second, trader, limit
            continue
        # Dictionary order breaks equal-price ties in favor of the earlier submission.
        partner = min(possible, key=lambda k: side * book[k][2]) if best else possible[0]
        resting = book.pop(partner)[2]
        incoming = resting if limit is None else limit
        bid, ask = (incoming, resting) if side > 0 else (resting, incoming)
        prices.append({"first": resting, "bid": bid, "random": bid / 2 + ask / 2, "ask": ask, "last": incoming}[rule])
    return prices


def _reconstructions(orders, rule, prior):
    prices = replay_orders(orders, rule)
    alternatives = {
        "the oldest compatible quote": _match(orders, rule, best=False),
        "keeping every order for ten seconds": _match(orders, rule, replace=False),
        "quotes that never expire": _match(orders, rule, lifetime=float("inf")),
        "nine-second quotes": _match(orders, rule, lifetime=9),
        "eleven-second quotes": _match(orders, rule, lifetime=11),
        "always the standing price": _match(orders, "first"),
        "always the incoming price": _match(orders, "last"),
        "always the midpoint": _match(orders, "random"),
        "always the bid": _match(orders, "bid"),
        "always the ask": _match(orders, "ask"),
    }
    estimates = {name: mean(values) if values else prior for name, values in alternatives.items()}
    estimates["the median reconstructed payment"] = median(prices) if prices else prior
    estimates["the next-round forecast"] = prior
    return mean(prices) if prices else prior, estimates


def evidence():
    """Where prices settle in double auctions, in the laboratory and in classes."""
    found, books = [], {}
    logs = table("auction_orders")
    for record in logs["rows"]:
        books.setdefault(record["session"], []).append(record)
    crossing = "immediate clearing"
    for data, unit, keep, scope in (
        (table("auctions"), "laboratory markets", .8,
         "Reconstruct the mean paid per trade from the completed round's order log. Match the best compatible quote before "
         "it expires and use the stated price rule. No sale prices or matches enter the replay. The advance forecast "
         "alone did about as well as recent prices."),
        (table("classes"), "classroom markets", .3,
         "Keep 30 % of the gap on one teaching platform. Seven countries, mostly the U.S. and Canada."),
    ):
        sources, errors, others = {}, {}, {}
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
            if laboratory and len(books[source]) != len(rounds) - half:
                raise ValueError("Need one order log per later round.")
            for index, (target, middle, price) in enumerate(rounds[half:]):
                frozen = max(0, target + gap)
                estimates = [frozen]
                if laboratory:
                    record = books[source][index]
                    replay, others = _reconstructions(record["orders"], record["rule"], next_price(prices, old, target))
                    estimates = [replay, *others.values(), frozen, prices[-1], mean(prices[-2:]),
                                 mean(prices[-3:]), median(prices[-3:]), next_price(prices, old, old)]
                    old = target
                    prices.append(price)
                    # Preserve the previously published price history. Score against the unrounded mean.
                    price = record["paid"] / record["trades"]
                errors[source].append([100 * abs(guess / price - 1) for guess in (*estimates, target, middle, last, average)])
        found.append(versus(errors, rivals=[*others, *rivals], unit=unit,
                            error="% off the price using completed order logs" if laboratory else "% off the price",
                            source=data["source"], locator=logs["locator"] if laboratory else data["locator"], gives="price",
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
