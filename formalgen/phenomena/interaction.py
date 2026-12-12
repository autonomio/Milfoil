"""Interdependence and resource coupling."""

from . import compare, finite_inputs


SPEC = {
    "title": "Interdependence and resource coupling",
    "native": "A resource supports consumers. Encounters remove resource and increase consumer numbers.",
    "relation": "Encounter rate = aRC. Resource change = rR − aRC. Consumer change = yaRC − mC.",
    "inputs": {
        "resource": "resource units",
        "consumers": "consumer units",
        "growth": "1/day",
        "contact": "1/(consumer day)",
        "yield_factor": "consumers per resource",
        "loss": "1/day",
    },
    "outputs": {"resource_rate": "resource units/day", "consumer_rate": "consumer units/day"},
    "domain": "Nonnegative quantities and rates. Instantaneous well-mixed mass action without "
              "saturation or carrying capacity.",
    "example": {"resource": 10, "consumers": 2, "growth": 0.4, "contact": 0.1, "yield_factor": 0.5, "loss": 0.3},
    "transfers": [{
        "target": "Attention and content creators",
        "mapping": "Unspent attention is a resource and encounters support new creators proportional "
                   "to attention spent.",
        "limit": "Hypothesis about local rates only. Replenishment, departure and conversion rates "
                 "require independent estimates.",
    }],
    "sources": [
        "https://learn.mit.edu/?resource=9878&resource_title=the-logistic-equation",
        "https://oyc.yale.edu/ecology-and-evolutionary-biology/eeb-122",
    ],
}


@finite_inputs(SPEC)
def predict(resource, consumers, growth, contact, yield_factor, loss):
    if min(resource, consumers, growth, contact, yield_factor, loss) < 0:
        raise ValueError(SPEC["domain"])
    encounters = contact * resource * consumers
    return dict(resource_rate=growth * resource - encounters,
                consumer_rate=yield_factor * encounters - loss * consumers)


def checks():
    return [
        compare("Resource balance", predict(10, 4, 0.4, 0.1, 0.5, 0.5)["resource_rate"], 0,
                method="four units replenished and four removed"),
        compare("Consumer balance", predict(10, 4, 0.4, 0.1, 0.5, 0.5)["consumer_rate"], 0,
                method="two units gained and two lost"),
        compare("No remaining attention", predict(0, 10, 1, 0.1, 0.5, 0.2)["consumer_rate"], -2,
                method="only departures remain"),
    ]
