"""Exchange and price formation."""

from . import compare, finite_inputs


SPEC = {
    "title": "Exchange and price formation",
    "native": "Find the intersection of upward supply and downward demand with nonnegative price and quantity.",
    "relation": "Supply = a + bp, demand = c − dp, clearing price p = (c − a)/(b + d).",
    "inputs": {
        "supply_base": "units at zero price",
        "supply_slope": "units per price",
        "demand_base": "units at zero price",
        "demand_slope": "units lost per price",
    },
    "outputs": {"price": "currency per unit", "quantity": "units"},
    "domain": "Nonnegative intercepts with demand_base ≥ supply_base and positive slope magnitudes. "
              "Interior linear schedules or a zero-price intersection.",
    "example": {"supply_base": 2, "supply_slope": 1, "demand_base": 14, "demand_slope": 2},
    "transfers": [{
        "target": "Compute capacity market",
        "mapping": "Use a price per compute hour and scheduled supply and demand in compute hours.",
        "limit": "Divisible hours, no rationing, indivisibility, reserve prices or strategic bids.",
    }],
    "sources": [
        "https://www.core-econ.org/wp-content/uploads/2018/01/L8.6.1-Shifts-in-demand-and-supply.pdf#page=1",
    ],
}


@finite_inputs(SPEC)
def predict(supply_base, supply_slope, demand_base, demand_slope):
    if not 0 <= supply_base <= demand_base or min(supply_slope, demand_slope) <= 0:
        raise ValueError(SPEC["domain"])
    scale = max(supply_slope, demand_slope)
    fraction = (supply_slope / scale) / (supply_slope / scale + demand_slope / scale)
    gap = demand_base - supply_base
    return dict(price=(gap / (supply_slope / scale + demand_slope / scale)) / scale,
                quantity=supply_base + fraction * gap)


def checks():
    return [
        compare("Clearing price", predict(2, 1, 14, 2)["price"], 4,
                method="supply and demand both equal six at price four"),
        compare("Equal intercepts", predict(5, 2, 5, 4)["price"], 0,
                method="the schedules already coincide at zero price"),
        compare("Hours after capacity expansion", predict(5, 1, 14, 2)["quantity"], 8,
                method="price three makes eight hours demanded and eight offered"),
    ]
