"""Single-cue Rescorla-Wagner learning with a binary outcome."""

from fractions import Fraction
from math import expm1

from . import compare, heat
from ..equation_catalog import check_equation, lookup
from ..inference import change, score
from ..relationships import references


TRUST = "relationships/trust-update"
SPEC = {
    "title": "Learning and adaptation",
    "native": "After one cue, the learner corrects a fraction of the error in its reward prediction.",
    "relation": "prediction_error = outcome - prior. next_expectation = prior + rate * prediction_error.",
    "inputs": {"prior": "normalized cue strength before the trial (dimensionless)",
               "rate": "fraction of error corrected this trial (dimensionless)",
               "outcome": "observed reward present (1) or absent (0)"},
    "outputs": {"prediction_error": "signed error before updating (dimensionless)",
                "next_expectation": "normalized cue strength after the trial (dimensionless)"},
    "domain": "Prior and rate in [0, 1]. One observed outcome of 0 or 1. No competing cues.",
    "example": {"prior": 0.25, "rate": 0.4, "outcome": 1},
    "transfers": [
        {"target": "Repetition in one context",
         "mapping": "For behavior/habit, substitute observed action for reward and read the update as a repetition trace.",
         "limit": "Update only on observed opportunities in this context. The trace alone cannot identify automaticity."},
        {"target": "Partner reciprocation",
         "mapping": "Prior is the probability assigned to a partner returning a benefit. Outcome records return.",
         "limit": "One observed trial per update. Rates can change. A missing observation cannot count as zero."},
        {"target": "Passive cooling",
         "mapping": "Prior is normalized excess temperature. Use outcome 0 and rate 1 - exp(-G dt / C).",
         "limit": "Model only. One uniform mass above a fixed bath with constant G and C and no heater."},
    ],
    "sources": ["https://www.columbia.edu/~rk566/Session4/Theory%20of%20Pavlovian%20Conditioning.pdf#page=7",
                TRUST, "https://doi.org/10.1111/desc.70205", heat.CONDUCTOR],
}


def predict(prior, rate, outcome):
    if not (0 <= prior <= 1 and 0 <= rate <= 1 and outcome in (0, 1)):
        raise ValueError(SPEC["domain"])
    error = outcome - prior
    # Preserve the small remaining expectation when a reward is omitted and rate approaches one.
    updated = prior + rate * error if outcome else (1 - rate) * prior
    return {"prediction_error": error, "next_expectation": updated}


def information(inputs, outputs):
    """Score only the Bernoulli interpretation of cue strength."""
    def law(p):
        return {"absent": 1 - p, "present": p}

    before = law(inputs["prior"])
    after = law(outputs["next_expectation"])
    outcome = "present" if inputs["outcome"] else "absent"
    return dict(scope="Interpreting reward expectation as a Bernoulli probability.",
                forecast=score(before, outcome), change=change(before, after))


def checks():
    cases = []
    strength = 0
    for outcome in (1, 1, 1, 0, 0):
        strength = predict(strength, 0.25, outcome)["next_expectation"]
    cases.append(compare("Three rewards followed by two omissions", strength, (1 - 0.75**3) * 0.75**2,
                         method="geometric acquisition and extinction"))

    box = {"prior": ["1/4"] * 2, "rate": ["0.31"] * 2, "reciprocated": [0, 1]}
    bounds = check_equation(lookup(TRUST), box, [0, 1])["checks"][0]["details"]["enclosure"]
    for outcome, bound in enumerate(bounds):
        cases.append(compare(f"Partner return {outcome}", predict(0.25, 0.31, outcome)["next_expectation"],
                             float(Fraction(bound)), method="exact trust-update interval endpoints"))

    excess = 1
    for _ in range(5):
        excess = predict(excess, -expm1(-2 * 3 / 20), 0)["next_expectation"]
    temperature = heat.predict(320, 300, 2, 20, 0, 15)["temperature_K"]
    cases.append(compare("Cooling after five 3 s trials in K", 300 + 20 * excess, temperature,
                         method="continuous thermal balance over 15 s"))
    return cases


def observations():
    study = references()["trust-learning"]
    cases = []
    for row in study["observations"]:
        rate = float(row["rate"])
        cases.append(dict(ages=row["ages"], n=row["n"], fitted_rate=rate, se=float(row["se"]),
                          if_returned=predict(0.5, rate, 1)["next_expectation"],
                          if_withheld=predict(0.5, rate, 0)["next_expectation"]))
    return dict(kind="calibration", source=study["source"], locator=study["locator"], cases=cases,
                scope=study["scope"] + " Both outcomes are model scenarios at a common prior of 0.5. "
                      "Only the fitted rates and their standard errors come from the study estimates.")
