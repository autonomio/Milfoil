"""Inference and belief updating."""

from . import compare


SPEC = {
    "title": "Inference and belief updating",
    "native": "Update the probability of a binary hypothesis after one observed event with known likelihoods.",
    "relation": "Posterior = πa/(πa + (1−π)b), with likelihoods a under the hypothesis and b under "
                "the alternative.",
    "inputs": {
        "prior": "hypothesis probability",
        "likelihood": "event probability given hypothesis",
        "alternative": "event probability otherwise",
    },
    "outputs": {"posterior": "updated hypothesis probability", "evidence": "marginal event probability"},
    "domain": "All probabilities in [0,1]. The event must have positive marginal probability. No "
              "reuse of dependent observations as independent.",
    "example": {"prior": 0.2, "likelihood": 0.8, "alternative": 0.1},
    "transfers": [{
        "target": "Machine fault indication",
        "mapping": "Use the prior failure fraction and the true and false indication frequencies.",
        "limit": "Rates must apply to the operating population. No causal inference or reliability guarantee.",
    }],
    "sources": [
        "https://sites.stat.columbia.edu/gelman/book/chap1.pdf#page=1",
        "https://oncology.wisc.edu/mstat/help/help/Notes-01.html",
    ],
}


def predict(prior, likelihood, alternative):
    if any(not 0 <= p <= 1 for p in (prior, likelihood, alternative)):
        raise ValueError(SPEC["domain"])
    positive = prior * likelihood
    evidence = positive + (1 - prior) * alternative
    if evidence == 0:
        raise ValueError(SPEC["domain"])
    return dict(posterior=positive / evidence, evidence=evidence)


def checks():
    return [
        compare("Uninformative event", predict(0.25, 0.8, 0.8)["posterior"], 0.25,
                method="equal likelihoods leave the odds unchanged"),
        compare("Marginal event", predict(0.5, 0.8, 0.2)["evidence"], 0.5,
                method="equal mixture of complementary likelihoods"),
        compare("Fault signal", predict(0.2, 0.8, 0.1)["posterior"], 2 / 3,
                method="16 affected machines among 24 signals per 100 machines"),
    ]
