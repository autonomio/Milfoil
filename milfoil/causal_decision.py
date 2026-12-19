"""Choose a displayed action for one future binary outcome in the same world."""

from fractions import Fraction

from formalgen.inference import information_rate


def _lowest(values):
    best = min(values.values())
    return [name for name, value in values.items() if value == best]


def decision(surfaces, study):
    """Compare regret across possible worlds and the value of one more reading."""
    if study and study["conflict"]:
        return None

    # A worlds experiment has one setting. Its ranges survive zero row retention.
    # Use exact arithmetic on the reported numbers so ties and zero gains stay exact.
    posterior = study["posterior"] if study else None
    outcomes = {world: {a: Fraction(str(span["min"]["value"])) for a, span in surface["ranges"].items()}
                for world, surface in surfaces.items() if posterior is None or posterior[world] > 0}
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
        return report

    weights = {w: Fraction(str(posterior[w])) for w in outcomes}
    total = sum(weights.values())
    weights = {w: p / total for w, p in weights.items()}

    def losses(mass):
        return {a: sum(mass[w] * loss for w, loss in regret[a].items()) for a in actions}

    expected = losses(weights)
    for a in actions:
        scores[a].update(expected_success=float(sum(weights[w] * row[a] for w, row in outcomes.items())),
                         expected_regret=float(expected[a]))
    # Perfect information eliminates the entire regret of the best current choice.
    perfect = min(expected.values())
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
    ranking.sort(key=lambda row: (-row["value_per_cost"], row["test"]))
    next_test = ranking[0]["test"] if ranking and ranking[0]["value_per_cost"] > 0 else None
    return dict(report, best_expected=_lowest(expected), perfect_information_value=float(perfect),
                ranking=ranking, next_test=next_test)
