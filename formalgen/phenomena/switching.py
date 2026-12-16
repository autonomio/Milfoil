"""Stochastic switching."""

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Stochastic switching",
    "native": "A system switches between two states with fixed conditional probabilities each step.",
    "relation": "pₜ₊₁ = pₜ(1 − leave) + (1 − pₜ)enter, where p is the probability of being active.",
    "inputs": {
        "initial": "active probability",
        "enter": "inactive to active probability",
        "leave": "active to inactive probability",
        "steps": "integer observation intervals",
    },
    "outputs": {"active": "probability after the requested steps",
                "entries": "expected number of inactive to active transitions per person over all steps",
                "exits": "expected number of active to inactive transitions per person over all steps"},
    "domain": "Probabilities in [0,1]. Markov transitions and integer steps from 0 to 10000.",
    "example": {"initial": 0, "enter": 0.2, "leave": 0.1, "steps": 10},
    "transfers": [{
        "target": "Practice after a lapse",
        "mapping": "Enter means practice after a miss. Leave means a miss after practice. Count starts and lapses "
                   "separately, even when the final practice rate is unchanged. See behavior for the four right efforts.",
        "limit": "Compare like opportunities with fixed rates. Measure withdrawal and context changes separately.",
    }, {
        "target": "Equipment availability",
        "mapping": "Use working as active and repair and fault as the two transitions.",
        "limit": "Each interval uses the same repair and failure probabilities regardless of age or "
                 "earlier history.",
    }, {
        "target": "Wet and dry spells",
        "mapping": "Active means a day with rain. Enter is the chance of rain after a dry day, leave that of a dry day after rain.",
        "limit": "One pair of chances for the whole year. Seasons and weather systems lasting several days are left out.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(initial, enter, leave, steps):
    if not (0 <= initial <= 1 and 0 <= enter <= 1 and 0 <= leave <= 1
            and int(steps) == steps and 0 <= steps <= 10000):
        raise ValueError(SPEC["domain"])
    p = initial
    entries = exits = 0.0
    for _ in range(int(steps)):
        starting = (1 - p) * enter
        entries += starting
        exits += p * leave
        p = min(1.0, p * (1 - leave) + starting)
    return dict(active=p, entries=entries, exits=exits)


def sample(r):
    return dict(initial=r.random(), enter=r.random(), leave=r.random(), steps=r.randint(0, 30))


def own_test():
    def again(chains):
        """Chance of staying active, after two active steps and after one, in a mix of equally common chains."""
        share = []
        for before in (1, 0):
            # Every chain starts active or inactive, is active one step later, and may stay so for another.
            now = [predict(before, *rates, 1)["active"] for rates in chains]
            stay = [a * predict(1, *rates, 1)["active"] for a, rates in zip(now, chains)]
            share.append(sum(stay) / sum(now))
        return share

    one, mixed = again([(.2, .1)]), again([(.2, .1), (.2, .6)])
    return [
        shows("In one chain the step before the present one does not matter", one[0], "=", one[1]),
        shows("In a mix of steady and fickle chains it does", mixed[0], ">", mixed[1]),
    ]


def invariants():
    def whole(x):
        other = dict(initial=1 - x["initial"], enter=x["leave"], leave=x["enter"], steps=x["steps"])
        return predict(**x)["active"] + predict(**other)["active"], 1

    def chained(x):
        first = predict(**x)["active"]
        return predict(**x | dict(steps=x["steps"] + 7))["active"], predict(**x | dict(initial=first, steps=7))["active"]

    def fading(x):
        gap = predict(**x | dict(initial=1))["active"] - predict(**x | dict(initial=0))["active"]
        return gap, (1 - x["enter"] - x["leave"]) ** x["steps"]

    def net(x):
        y = predict(**x)
        return y["entries"] - y["exits"], y["active"] - x["initial"]

    return [holds("Probabilities sum to one", sample, whole),
            holds("Entries minus exits equal the change in active share", sample, net),
            holds("Looking ahead in two stretches gives the same as in one", sample, chained),
            holds("What the start still says fades by the same factor each step", sample, fading)]


def evidence():
    """Wet and dry days at one station per country. Daily chances from 15 years forecast two and three days ahead."""
    errors, data = {}, table("rain")
    for row in data["rows"]:
        if row["first_spells"]:
            dry, dry_wet, wet, wet_wet, days, wet_days = row["first_spells"]
            errors[row["station"]] = [[100 * abs(guess - seen / n) for guess in (
                predict(start, dry_wet / dry, 1 - wet_wet / wet, lag)["active"], wet_days / days,
                wet_wet / wet if start else dry_wet / dry)] for start, lag, n, seen in row["later_spells"]]
    return [versus(errors, rivals=["the usual share of wet days", "the same chance as one day ahead"], unit="weather stations",
                   error="points off the chance of rain", source=data["source"], locator=data["locator"],
                   gives="active", times=(.01,),
                   scope="Chance of rain two and three days after a wet and after a dry day, in the following 15 years. Seasons "
                         "are left out of both.")]


def checks():
    return [
        compare("Alternating states", predict(1, 1, 1, 7)["active"], 0,
                method="odd number of flips"),
        compare("Invariant distribution", predict(0.75, 0.3, 0.1, 8)["active"], 0.75,
                method="detailed balance at three to one odds"),
        compare("Two repair opportunities", predict(0, 0.5, 0, 2)["active"], 0.75,
                method="only two consecutive missed repairs leave it down"),
    ]


def observations():
    """Bell et al., Drink Less dataset A. Pair adjacent evenings within each user."""
    inputs = dict(initial=23 / 349, enter=489 / 5913, leave=533 / 718)
    forecasts = [predict(**inputs, steps=day)["active"] for day in range(1, 11)]
    return dict(kind="comparison", source="https://osf.io/w3szp/",
                locator="FINAL Dataset_A.rds, ID, days_since_download, primary_outcome. Bell et al. (2023), doi:10.2196/38342.",
                scope="Opening the app between 8 and 9 pm. Pool notification conditions. Days 1–20 give 489 entries in "
                      "5,913 inactive evenings and 533 exits in 718 active evenings. Start with 23 of 349 active on day 20. "
                      "Compare mean activity on days 21–30 in the same users. An exploratory forecast, not a treatment effect.",
                inputs=inputs, forecast_mean=sum(forecasts) / len(forecasts), observed_mean=203 / 3490)
