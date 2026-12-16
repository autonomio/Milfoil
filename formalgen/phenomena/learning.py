"""Rescorla-Wagner learning of one cue, alone or next to others, with a binary outcome."""

from fractions import Fraction
from math import expm1, log1p, sqrt
from statistics import mean

from . import compare, finite_inputs, heat
from .evidence import holds, shows, table, versus
from ..equation_catalog import check_equation, lookup
from ..inference import change, score
from ..relationships import references


TRUST = "relationships/trust-update"
SPEC = {
    "basis": "model",
    "title": "Learning and adaptation",
    "native": "After each trial the learner corrects a fraction of the error in its reward prediction. What other cues already "
              "predict leaves less to learn.",
    "relation": "prediction_error = outcome - prior - other. next_expectation = prior + prediction_error * (1 - (1 - rate)^trials), "
                "which is prior + rate * prediction_error after one trial.",
    "inputs": {"prior": "normalized cue strength before the trial (dimensionless)",
               "rate": "fraction of error corrected this trial (dimensionless)",
               "outcome": "observed reward present (1) or absent (0), the same on every trial",
               "trials": "number of trials",
               "other": "strength that other cues present on these trials carry and keep (dimensionless)"},
    "outputs": {"prediction_error": "signed error before updating (dimensionless)",
                "next_expectation": "normalized cue strength after the trials (dimensionless)",
                "expected_all": "reward expected from all cues together after the trials (dimensionless)"},
    "domain": "Prior, rate and other in [0, 1] with prior + other at most 1. Outcome 0 or 1. One to a million trials. A cue shown "
              "unrewarded next to another can end below zero.",
    "example": {"prior": 0.25, "rate": 0.4, "outcome": 1, "trials": 1, "other": 0},
    "transfers": [
        {"target": "Repetition in one context",
         "mapping": "Run once with observed reward for expectation and again with action for a repetition trace. "
                    "When an unrewarded action repeats, expectation falls while the trace rises.",
         "limit": "Set other=0 for behavior/habit. Only count observed opportunities in this context. "
                  "Identical signals cannot distinguish these mechanisms at equal rates and priors."},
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


@finite_inputs(SPEC)
def predict(prior, rate, outcome, trials=1, other=0):
    if not (0 <= prior <= 1 and 0 <= rate <= 1 and outcome in (0, 1) and 0 <= other <= 1 and prior + other <= 1
            and 1 <= trials <= 1e6 and int(trials) == trials):
        raise ValueError(SPEC["domain"])
    error = outcome - prior - other
    learned = rate if trials == 1 or rate == 1 else -expm1(trials * log1p(-rate))
    # Preserve the small remaining expectation when a reward is omitted and rate approaches one.
    updated = prior + learned * error if outcome or other else (1 - rate) ** trials * prior
    return {"prediction_error": error, "next_expectation": updated, "expected_all": updated + other}


def sample(r):
    prior = r.random()
    return dict(prior=prior, rate=r.random(), outcome=r.randint(0, 1), trials=r.choice([1, r.randint(2, 30)]),
                other=r.choice([0, r.random() * (1 - prior)]))


def own_test():
    def trials_to_reverse(rate):
        strength, n = predict(0, rate, 1, 50)["next_expectation"], 0
        while strength > .5:
            strength, n = predict(strength, rate, 0)["next_expectation"], n + 1
        return n

    alone, blocked = predict(0, .2, 1, 10), predict(0, .2, 1, 10, other=1)
    return [
        shows("After the reward stops a fast learner turns around sooner", trials_to_reverse(.5), "<", trials_to_reverse(.1)),
        shows("A new cue shown alone with the reward is learned", alone["next_expectation"], ">", .8),
        shows("Next to a cue that already predicts it, it is not", blocked["next_expectation"], "=", 0),
        shows("Left out next to such a cue, the reward makes it a warning", predict(0, .2, 0, 10, other=1)["next_expectation"], "<", 0),
    ]


def invariants():
    def bounded(x):
        total = predict(**x)["expected_all"]
        return total, min(1, max(0, total))

    def stepwise(x):
        strength = x["prior"]
        for _ in range(x["trials"]):
            strength += x["rate"] * (x["outcome"] - x["other"] - strength)
        return predict(**x)["next_expectation"], strength

    def mirrored(x):
        x = x | dict(other=0)
        other = x | dict(prior=1 - x["prior"], outcome=1 - x["outcome"])
        return predict(**x)["next_expectation"], 1 - predict(**other)["next_expectation"]

    return [holds("Expectation remains in the unit interval", sample, bounded),
            holds("Many trials at once equal the same trials one by one", sample, stepwise),
            holds("Expecting reward and expecting none are learned alike", sample, mirrored)]


def evidence():
    """People predict, see the outcome and predict again. The early half of their trials gives the share of the gap they close."""
    papers, data = {}, table("learning")
    for row in data["rows"]:
        off, common = [], mean(min(1, max(0, early)) for early in row["early"])
        for early, late, moved in zip(row["early"], row["late"], row["moved"], strict=True):
            closed = predict(0, min(1, max(0, early)), 1)["next_expectation"]
            # Mean squared distance between the move made and a share of the gap, in units of the squared gap.
            off.append([100 * sqrt(max(0, moved - 2 * share * late + share**2)) for share in (closed, round(closed), common)])
        papers.setdefault(row["paper"], []).append([mean(e) for e in zip(*off)])
    errors = {paper: [[mean(e) for e in zip(*experiments)]] for paper, experiments in papers.items()}
    return [versus(errors, rivals=["each person either keeping the prediction or taking over the last outcome, whichever fit them before",
                                   "one share for everybody"],
                   unit="papers", error="% of the gap off", source=data["source"], locator=data["locator"],
                   scope="One share per person, applied to the late half of the trials. Errors count by their squares, which favors a "
                         "share over all or nothing. Blocking and a share that changes with surprise are not tested.")]


def information(inputs, outputs):
    """Score only the Bernoulli interpretation of the expectation from all cues."""
    def law(p):
        return {"absent": 1 - p, "present": p}

    before = law(min(1, inputs["prior"] + inputs["other"]))
    after = law(min(1, max(0, outputs["expected_all"])))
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

    cases.append(compare("Cue pretrained to three quarters", predict(0, 0.25, 1, 2, other=0.75)["next_expectation"], 7 / 64,
                         method="a quarter of 1/4, then a quarter of 3/16"))

    cases.append(compare("Error left by a second cue", predict(0.25, 0.4, 1, other=0.5)["prediction_error"], 0.25,
                         method="one less a quarter and a half"))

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
