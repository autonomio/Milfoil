"""Learn which first observation helped predict a separate measurement in comparable studies."""

from collections import deque
from math import fsum, isfinite

from .inference import Investigation, distribution, information_rate, score


def replay(study, validation, episodes, window=None):
    """Compare first-test strategies on matched, independent repetitions of the same experiment."""
    if study.history or not isinstance(episodes, list):
        raise ValueError("Replay requires a fresh investigation and an ordered list of completed episodes.")
    if window is None:
        window = max(2, len(episodes))
    if type(window) is not int or window < 2:
        raise ValueError("The policy window must cover at least two completed episodes.")
    if not isinstance(validation, dict) or validation.keys() != study.prior.keys():
        raise ValueError("Use the same hypotheses for the later validation measurement.")
    target = {h: distribution(law) for h, law in validation.items()}
    if not all(p > 0 for row in target.values() for p in row.values()):
        raise ValueError("Use full support for validation so log losses are finite.")

    def forecast(weights):
        probe = Investigation(weights, {"later": dict(likelihoods=target, cost=1)}, study.cost_unit)
        return probe.estimate("later")["forecast"]

    prior_forecast = forecast(study.prior)
    rows = [r for r in study.rank() if r["expected_bits"] > 0]
    if not rows:
        raise ValueError("No informative first test.")
    choices = {"per_cost": rows[0], "gain": max(rows, key=lambda r: r["expected_bits"]),
               "cheapest": min(rows, key=lambda r: r["cost"])}
    recent = deque(maxlen=window)

    def rates():
        if not recent:
            return dict.fromkeys(choices, 0.)
        return {k: information_rate(fsum(row[k] for row in recent) / len(recent), v["cost"])
                for k, v in choices.items()}

    def choose():
        values = rates()
        best = max(values, key=values.get)
        return best if len(recent) >= 2 and values[best] > 0 else "per_cost"

    seen, history = set(), []
    for episode in episodes:
        if not isinstance(episode, dict) or episode.keys() != {"id", "outcomes", "validation"}:
            raise ValueError("Each episode needs a unique id, matched outcomes and later validation.")
        name, outcomes, actual = episode["id"], episode["outcomes"], episode["validation"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Each independent episode needs a unique id.")
        seen.add(name)
        if not isinstance(outcomes, dict) or outcomes.keys() != study.tests.keys():
            raise ValueError("Match each experiment menu exactly. Use null for missing results.")
        # Freeze the action and each counterfactual forecast before scoring the later measurement.
        action = choose()
        forecasts = {}
        for test, outcome in outcomes.items():
            probe = Investigation(study.prior, {test: study.tests[test]}, study.cost_unit)
            result = probe.observe(test, outcome)
            if result["status"] == "impossible":
                raise ValueError("An episode contradicts the supplied observation model.")
            if result["status"] == "observed":
                forecasts[test] = forecast(probe.current)
        if actual is None or forecasts.keys() != study.tests.keys():
            history.append(dict(id=name, status="incomplete", strategy=action))
            continue
        base = score(prior_forecast, actual)["surprise_bits"]
        saved = {k: base - score(forecasts[v["test"]], actual)["surprise_bits"] for k, v in choices.items()}
        history.append(dict(id=name, status="scored", strategy=action, prior_loss_bits=base,
                            saved_bits=saved, chosen_test=choices[action]["test"]))
        recent.append(saved)

    def evaluation(strategy=None):
        decisions = [(r, strategy or r["strategy"]) for r in history if r["status"] == "scored"]
        total = fsum(choices[k]["cost"] for r, k in decisions)
        saved = fsum(r["saved_bits"][k] for r, k in decisions)
        if not isfinite(total):
            raise ValueError("Rescale the common cost unit.")
        return dict(saved_bits=saved, cost=total, bits_per_cost=information_rate(saved, total) if total else None)

    chosen = choose()
    return dict(strategy=chosen, next_test=choices[chosen]["test"], window=window, scored_in_window=len(recent),
                tests={k: v["test"] for k, v in choices.items()}, recent_bits_per_cost=rates(), history=history,
                adaptive=evaluation(), fixed={k: evaluation(k) for k in choices},
                assumption="Matched independent episodes, identical prior, likelihoods and costs. "
                           "Validation is a separate measurement independent of probes given the hypothesis.")
