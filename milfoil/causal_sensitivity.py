"""Challenge one action by varying one missing success rate at a time."""

from fractions import Fraction
from math import ceil, floor


def _reversal(worlds, rows, chosen):
    """Find the nearest strict loss in a supported world or in the fixed-weight mean."""
    _, total = worlds.counts()
    actions = sorted(next(iter(rows.values())))
    rivals = [a for a in actions if a != chosen]
    if not rivals:
        return []
    nearest = {}
    for world, row in rows.items():
        strongest = max(rivals, key=row.get)
        if row[strongest] > row[chosen]:
            # A supported world already contradicts universal optimality.
            return [dict(world=world, rival=strongest, distance=0, chosen_success=float(row[chosen]),
                         rival_success=float(row[strongest]))]
        for action in actions:
            lower = action == chosen
            rival = strongest if lower else action
            group = worlds.actions[action]
            missing = total - group.total
            # Solve (successes + missing * q) / total = the other action's probability.
            other = row[rival] if lower else row[chosen]
            boundary = (total * other - group.successes) / missing
            if (lower and boundary <= 0) or (not lower and boundary >= 1):
                continue  # Even the endpoint cannot produce a strict loss.
            current = (total * row[action] - group.successes) / missing
            distance = abs(current - boundary)
            endpoint = 0 if lower else 1
            downside = abs(endpoint - boundary) * missing / total
            key = (distance, -downside, action, world)
            if action in nearest and nearest[action][0] <= key:
                continue
            # Equality still ties. Cross it on the next percentage point, avoiding
            # a deterministic rate when the boundary is very close to an endpoint.
            step = ceil(100 * boundary) - 1 if lower else floor(100 * boundary) + 1
            rate = Fraction(step, 100) if 0 < step < 100 else (boundary + endpoint) / 2
            changed = (group.successes + missing * rate) / total
            nearest[action] = key, dict(
                world=world, assumption=action, rival=rival, direction="below" if lower else "above",
                current=float(current), boundary=float(boundary), distance=float(distance),
                max_regret=float(downside), counterexample_rate=float(rate),
                chosen_success=float(changed if lower else other), rival_success=float(other if lower else changed))
    return [entry for _, entry in sorted(nearest.values())]


def sensitivity(worlds, rows, choices, means=None):
    """Retain every tied recommendation. A mean change holds the posterior fixed."""
    result = {}
    for action in choices:
        test = dict(robustness=_reversal(worlds, rows, action))
        if means is not None:
            test["expected"] = _reversal(worlds, {None: means}, action)
        result[action] = test
    return result
