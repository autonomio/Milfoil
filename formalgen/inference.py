"""Information in finite forecasts and observations, in bits. No solver verdicts."""

import math
import sys


def _positive_number(value):
    return type(value) in (float, int) and 0 < value <= sys.float_info.max


def _names(values):
    return isinstance(values, dict) and values and all(isinstance(k, str) and k.strip() for k in values)


def distribution(weights):
    """Validate a named probability law, correcting only roundoff at unit mass."""
    if not _names(weights) or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in weights.values()):
        raise ValueError("Provide named probabilities between zero and one.")
    total = math.fsum(weights.values())
    if abs(total - 1) > 1e-12:
        raise ValueError("Probabilities must sum to one.")
    return {key: p / total for key, p in weights.items()}


def entropy_bits(weights):
    return math.fsum(-p * math.log2(p) for p in distribution(weights).values() if p)


def score(forecast, outcome):
    """Score only the probability assigned before seeing an outcome."""
    law = distribution(forecast)
    if not isinstance(outcome, str) or outcome not in law:
        raise ValueError("Outcome missing from forecast.")
    p = law[outcome]
    return dict(probability=p, entropy_bits=entropy_bits(law),
                surprise_bits=-math.log2(p) if p else "infinity")


def change(before, after):
    """Separate signed entropy reduction from KL movement of a predictive law."""
    p, q = distribution(before), distribution(after)
    if p.keys() != q.keys():
        raise ValueError("Use the same outcomes before and after the observation.")
    h0, h1 = entropy_bits(p), entropy_bits(q)
    kl = "infinity" if any(q[k] and not p[k] for k in p) else max(0., math.fsum(
        q[k] * (math.log2(q[k]) - math.log2(p[k])) for k in p if q[k]))
    return dict(before_bits=h0, after_bits=h1, reduction_bits=h0 - h1, kl_bits=kl)


def information_rate(gain, cost):
    if not _positive_number(cost) or not math.isfinite(gain / cost):
        raise ValueError("Use a positive finite cost with a representable information rate.")
    return gain / cost


def trial_information(supported, tested, cost):
    """Information about a Bernoulli support rate, starting with a uniform Beta prior."""
    if type(supported) is not int or type(tested) is not int or not 0 <= supported <= tested:
        raise ValueError("Expected 0 <= supported <= tested counts.")
    a, b = 1 + supported, 1 + tested - supported
    n = a + b
    chance = {"supported": a / n, "counterexample": b / n}
    # E[H(Bernoulli(theta))] for integer Beta shapes, using psi(n+1)-psi(k+1).
    noise = math.fsum(k / n * math.fsum(1 / i for i in range(k + 1, n + 1))
                      for k in (a, b)) / math.log(2)
    entropy = entropy_bits(chance)
    gain = max(0., entropy - noise)
    return dict(forecast=chance, entropy_bits=entropy, expected_bits=gain, cost=cost,
                bits_per_cost=information_rate(gain, cost))


def _predict(prior, likelihoods):
    outcomes = next(iter(likelihoods.values()))
    joint = {y: {h: p * likelihoods[h][y] for h, p in prior.items()} for y in outcomes}
    predictions = {y: math.fsum(row.values()) for y, row in joint.items()}
    posteriors = {y: {h: p / predictions[y] for h, p in row.items()}
                  for y, row in joint.items() if predictions[y]}
    # I(H;Y) = E_y D(P(H|y) || P(H)). Zero-mass outcomes never contribute.
    gain = math.fsum(predictions[y] * change(prior, posterior)["kl_bits"]
                     for y, posterior in posteriors.items())
    if all(len({row[y] for h, row in likelihoods.items() if prior[h]}) == 1 for y in outcomes):
        gain = 0.
    return predictions, posteriors, gain


def _log_sum(logs):
    """Add masses given by their logarithms, including those too small for a float."""
    top = max(logs)
    return top + math.log(math.fsum(math.exp(x - top) for x in logs)) if top > -math.inf else top


class Investigation:
    """Outcomes are conditionally independent given a hypothesis. Observe each test once unless it is repeatable."""

    def __init__(self, prior, tests, cost_unit, *, repeatable=False):
        self.prior = self.current = distribution(prior)
        # Long agreement can push a rival below the smallest float. Its logarithm survives for later evidence.
        self._logs = {h: math.log(p) if p else -math.inf for h, p in self.prior.items()}
        self.repeatable = repeatable
        if not isinstance(cost_unit, str) or not cost_unit.strip() or not _names(tests):
            raise ValueError("Supply named tests and a common cost unit.")
        self.cost_unit = cost_unit
        self.tests = {}
        self.history = []
        self.conflict = None
        for name, spec in tests.items():
            if not isinstance(spec, dict) or set(spec) != {"cost", "likelihoods"}:
                raise ValueError(f"{name} needs a cost and likelihoods.")
            cost, rows = spec["cost"], spec["likelihoods"]
            if not _positive_number(cost) or not isinstance(rows, dict) or rows.keys() != prior.keys():
                raise ValueError(f"{name} needs positive finite cost and one law per hypothesis.")
            laws = {h: distribution(row) for h, row in rows.items()}
            if len({frozenset(row) for row in laws.values()}) != 1:
                raise ValueError(f"{name} requires common outcomes across hypotheses.")
            self.tests[name] = dict(cost=cost, likelihoods=laws)

    def estimate(self, name):
        if not isinstance(name, str) or name not in self.tests:
            raise ValueError(f"Unknown or repeated test {name!r}.")
        spec = self.tests[name]
        predictions, _, gain = _predict(self.current, spec["likelihoods"])
        rate = information_rate(gain, spec["cost"])
        return dict(test=name, cost=spec["cost"], forecast=predictions,
                    expected_bits=gain, bits_per_cost=rate)

    def rank(self, names=None):
        """Stable ordering preserves the supplied order on equal utility."""
        if self.conflict:
            return []
        rows = [self.estimate(n) for n in (self.tests if names is None else names)]
        return sorted(rows, key=lambda row: -row["bits_per_cost"])

    def observe(self, name, outcome, count=1):
        """Record one outcome, or a count of identical independent outcomes of a repeatable test.

        The forecast and expected information describe one trial. The probability and surprise cover the count.
        """
        if self.conflict:
            raise ValueError("The previous observation invalidated this model.")
        if type(count) is not int or count < 1 or (count > 1 and not self.repeatable):
            raise ValueError("Count independent outcomes of a repeatable test.")
        estimate = self.estimate(name)
        event = dict(estimate, outcome=outcome)
        if count > 1:
            event["count"] = count
        if outcome is None:
            event["status"] = "missing"
        else:
            event.update(score(estimate["forecast"], outcome))
            laws = self.tests[name]["likelihoods"]
            logs = {h: w + count * math.log(laws[h][outcome]) if laws[h][outcome] else -math.inf
                    for h, w in self._logs.items()}
            evidence = _log_sum(logs.values())
            if evidence == -math.inf:
                self.conflict = "Outcome has zero probability under every remaining hypothesis."
                event["status"] = "impossible"
            else:
                self._logs = {h: w - evidence for h, w in logs.items()}
                posterior = {h: math.exp(w) for h, w in self._logs.items()}
                # Keep the direct product where nothing vanished, so earlier single results stay identical.
                direct = _predict(self.current, laws)[1].get(outcome, {})
                if count == 1 and all(direct.get(h) or not p for h, p in posterior.items()):
                    posterior = direct
                else:
                    event.update(probability=min(1., math.exp(evidence)),
                                 surprise_bits=max(0., -evidence / math.log(2)))
                event.update(status="observed", posterior=posterior, change=change(self.current, posterior))
                self.current = posterior
        if not self.repeatable:
            del self.tests[name]
        self.history.append(event)
        return event

    def report(self):
        return dict(prior=self.prior, posterior=None if self.conflict else self.current, conflict=self.conflict,
                    entropy_bits=None if self.conflict else entropy_bits(self.current),
                    cost_unit=self.cost_unit, history=self.history, ranking=self.rank(),
                    assumption="Test outcomes are independent conditional on the hypothesis.")


def investigate(prior, tests, cost_unit, observations=(), *, policy=None):
    study = Investigation(prior, tests, cost_unit)
    if policy is not None:
        from .policy import replay

        if observations:
            raise ValueError("Use policy replay for the first decision of an independent study.")
        if not isinstance(policy, dict):
            raise ValueError("Supply validation likelihoods and matched episodes for policy replay.")
        return study.report() | {"policy": replay(study, **policy)}
    if not isinstance(observations, (list, tuple)):
        raise ValueError("Provide an ordered list of observations.")
    for observation in observations:
        if not isinstance(observation, dict) or observation.keys() != {"test", "outcome"}:
            raise ValueError("Supply test and outcome for each observation.")
        study.observe(observation["test"], observation["outcome"])
    return study.report()
