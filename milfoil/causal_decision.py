"""Choose a displayed action for one future binary outcome in the same world."""

from fractions import Fraction

from formalgen.inference import information_rate

from .causal_sensitivity import sensitivity
from .experiment_design import recommend


def _lowest(values):
    best = min(values.values())
    return [name for name, value in values.items() if value == best]


def decision(outcomes, study, worlds):
    """Compare regret across possible worlds and the value of one more reading."""
    if study and study["conflict"]:
        return None

    if study:
        outcomes = {w: row for w, row in outcomes.items() if study["posterior"][w] > 0}
    actions = sorted(next(iter(outcomes.values())))
    best = {w: max(row.values()) for w, row in outcomes.items()}
    regret = {a: {w: best[w] - row[a] for w, row in outcomes.items()} for a in actions}
    worst = {a: max(losses.values()) for a, losses in regret.items()}
    winners = [{a for a in actions if row[a] == best[w]} for w, row in outcomes.items()]
    scores = {a: dict(worst_regret=float(worst[a]), optimal_worlds=sum(a in group for group in winners),
                      unique_best_worlds=winners.count({a})) for a in actions}
    report = dict(world_count=len(outcomes), actions=scores, robust=[a for a in actions if not worst[a]],
                  minimax_regret=_lowest(worst))
    if not study:
        report["sensitivity"] = sensitivity(worlds, outcomes, report["minimax_regret"])
        return report

    weights = {w: Fraction(str(study["posterior"][w])) for w in outcomes}
    total = sum(weights.values())
    weights = {w: p / total for w, p in weights.items()}

    def losses(mass):
        return {a: sum(p * regret[a][w] for w, p in mass.items()) for a in actions}

    expected = losses(weights)
    means = {a: sum(weights[w] * row[a] for w, row in outcomes.items()) for a in actions}
    for a in actions:
        scores[a].update(expected_success=float(means[a]), expected_regret=float(expected[a]))
    # Perfect information eliminates the entire regret of the best current choice.
    perfect = min(expected.values())
    # Learning one missing rate reveals its group of worlds, including any
    # correlations with the other actions under the current posterior.
    values = {}
    for a in actions:
        groups = {}
        for w, row in outcomes.items():
            groups.setdefault(row[a], {})[w] = weights[w]
        remaining = sum(min(losses(group).values()) for group in groups.values())
        values[a] = perfect - remaining
    report["assumption_values"] = [dict(assumption=a, value=float(values[a]))
                                   for a in sorted(actions, key=lambda a: -values[a])]
    report["sensitivity"] = sensitivity(worlds, outcomes, _lowest(expected), means)
    ranking = []
    for probe in study["ranking"]:
        test = probe["test"]
        readout = study["tests"][test]["readout"]
        success = {w: p * outcomes[w][readout] for w, p in weights.items()}
        failure = {w: p - success[w] for w, p in weights.items()}
        # Joint masses already weight each branch by its probability. In each
        # branch we can choose again, conditional on that observation.
        yes, no = losses(success), losses(failure)
        value = float(perfect - min(yes.values()) - min(no.values()))
        ranking.append(dict(test=test, value=value, value_per_cost=information_rate(value, probe["cost"]),
                            best_if_1=_lowest(yes) if any(success.values()) else [],
                            best_if_0=_lowest(no) if any(failure.values()) else []))
    tried = {event["test"] for event in study["history"]}
    ranking.sort(key=lambda row: (-row["value_per_cost"], row["test"] in tried, row["test"]))
    advice = recommend(ranking, "value_per_cost", tried)
    if advice["next_test"] is None:
        # One trial can be too weak to change the choice when many would. Enough of them reveal the rate.
        probes = {study["tests"][row["test"]]["readout"]: row["test"] for row in ranking}
        batches = [probes[row["assumption"]] for row in report["assumption_values"]
                   if row["value"] > 0 and row["assumption"] in probes]
        if batches:
            advice["batch_test"] = batches[0]
    return dict(report, best_expected=_lowest(expected), perfect_information_value=float(perfect),
                ranking=ranking, **advice)
