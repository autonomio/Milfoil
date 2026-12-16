"""Inference and belief updating."""

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Inference and belief updating",
    "native": "Update the probability of a binary hypothesis after one observed event with known likelihoods, or after several "
              "reports of it that may copy the first.",
    "relation": "Posterior = πa/(πa + (1−π)b), with likelihoods a under the hypothesis and b under "
                "the alternative. Of n reports each later one copies the first with chance c and is new otherwise, so a becomes "
                "a(c + (1−c)a)ⁿ⁻¹ and b likewise.",
    "inputs": {
        "prior": "hypothesis probability",
        "likelihood": "event probability given hypothesis",
        "alternative": "event probability otherwise",
        "repeats": "reports of the event, all positive",
        "copied": "chance that a later report only copies the first",
    },
    "outputs": {"posterior": "updated hypothesis probability", "evidence": "marginal probability of all the reports"},
    "domain": "All probabilities in [0,1]. Integer reports from 1 to 1000. The reports must have positive marginal probability.",
    "example": {"prior": 0.2, "likelihood": 0.8, "alternative": 0.1, "repeats": 1, "copied": 0},
    "transfers": [{
        "target": "Machine fault indication",
        "mapping": "Use the prior failure fraction and the true and false indication frequencies.",
        "limit": "Rates must apply to the operating population. No causal inference or reliability guarantee.",
    }, {
        "target": "The same story in many papers",
        "mapping": "Reports are the papers, copied the chance that a paper took the story from the first one.",
        "limit": "The chance of copying is hard to know, and every paper has to report the event.",
    }],
    "sources": [
        "https://sites.stat.columbia.edu/gelman/book/chap1.pdf#page=1",
        "https://oncology.wisc.edu/mstat/help/help/Notes-01.html",
    ],
}


@finite_inputs(SPEC)
def predict(prior, likelihood, alternative, repeats=1, copied=0):
    if (any(not 0 <= p <= 1 for p in (prior, likelihood, alternative, copied))
            or int(repeats) != repeats or not 1 <= repeats <= 1000):
        raise ValueError(SPEC["domain"])
    again = [copied + (1 - copied) * p for p in (likelihood, alternative)]
    # Both sides are scaled by the larger factor per report, so that a thousand reports do not underflow.
    largest = max(again) if repeats > 1 else 1
    if largest == 0:
        raise ValueError(SPEC["domain"])
    positive, negative = (share * p * (g / largest) ** (repeats - 1)
                          for share, p, g in zip((prior, 1 - prior), (likelihood, alternative), again))
    if positive + negative == 0:
        raise ValueError(SPEC["domain"])
    return dict(posterior=positive / (positive + negative), evidence=(positive + negative) * largest ** (repeats - 1))


def sample(r):
    return dict(prior=r.uniform(.01, .99), likelihood=r.uniform(.05, 1), alternative=r.uniform(.05, 1), repeats=r.randint(1, 6),
                copied=r.choice([0, r.random(), 1]))


def own_test():
    once = predict(.2, .8, .1)["posterior"]
    copies, fresh = (predict(.2, .8, .1, 5, copied)["posterior"] for copied in (1, 0))
    return [
        shows("Five copies of one report are worth one report", copies, "=", once),
        shows("Five independent reports settle the matter", fresh, ">", .999),
        shows("Reports that copy half of the time lie between", predict(.2, .8, .1, 5, .5)["posterior"], "<", fresh),
    ]


def invariants():
    def swapped(x):
        other = x | dict(prior=1 - x["prior"], likelihood=x["alternative"], alternative=x["likelihood"])
        return predict(**x)["posterior"] + predict(**other)["posterior"], 1

    def stepwise(x):
        belief = x["prior"]
        for _ in range(x["repeats"]):
            belief = predict(belief, x["likelihood"], x["alternative"])["posterior"]
        return predict(**x | dict(copied=0))["posterior"], belief

    def balanced(x):
        a, b = .9 * x["likelihood"], .9 * x["alternative"]
        seen, unseen = predict(x["prior"], a, b), predict(x["prior"], 1 - a, 1 - b)
        return seen["evidence"] * seen["posterior"] + unseen["evidence"] * unseen["posterior"], x["prior"]

    return [holds("Posterior and its complement sum to one", sample, swapped),
            holds("Independent reports can be taken in one by one", sample, stepwise),
            holds("On average over what may be seen, belief stays where it was", sample, balanced)]


def evidence():
    """Medical tests. How often a positive result is right in one study, from the test's error rates in all the others."""
    errors, data = {}, table("diagnoses")
    for row in data["rows"]:
        total = [sum(column) for column in zip(*row["studies"])]
        errors[row["review"]] = []
        for study in row["studies"]:
            tp, fp, fn, tn = study
            others = [a - b for a, b in zip(total, study)]
            found, alarmed = ((others[i] + .5) / (others[i] + others[i + 2] + 1) for i in (0, 1))
            right = tp / (tp + fp)
            bayes = predict((tp + fn) / sum(study), found, alarmed)["posterior"]
            errors[row["review"]].append([100 * abs(guess - right) for guess in (bayes, others[0] / max(1, others[0] + others[1]))])
    return [versus(errors, rivals=["a positive result that means the same everywhere"], unit="medical tests",
                   error="points off the share of positives that are right", source=data["source"], locator=data["locator"],
                   gives="posterior", times=(.01,),
                   scope="One report at a time. Repeated and copied reports are not tested. Error rates vary between hospitals, which "
                         "the theorem cannot know.")]


def checks():
    return [
        compare("Uninformative event", predict(0.25, 0.8, 0.8)["posterior"], 0.25,
                method="equal likelihoods leave the odds unchanged"),
        compare("Marginal event", predict(0.5, 0.8, 0.2)["evidence"], 0.5,
                method="equal mixture of complementary likelihoods"),
        compare("Fault signal", predict(0.2, 0.8, 0.1)["posterior"], 2 / 3,
                method="16 affected machines among 24 signals per 100 machines"),
        compare("Two reports, copied half of the time", predict(0.5, 0.8, 0.2, 2, 0.5)["posterior"], 6 / 7,
                method="0.8 × 0.9 against 0.2 × 0.6"),
    ]
