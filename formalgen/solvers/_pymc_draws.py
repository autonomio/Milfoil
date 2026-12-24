"""What a page or a program may do with PyMC's draws in details.shows: unpack them, count each draw by how well it fits a
measurement or what is usual, and say when too few still fit. Nothing here draws anything new.

The living form in milfoil/web/solvers/pymc.js does the same in the browser. The push uses it to put a stranger's answer
in without running PyMC again, as long as the stranger's values lie inside the range PyMC drew from."""

import base64

import numpy as np

from .pymc import _picked

_LEVELS = np.array([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])


def unpack(shows):
    """Each draw's value of every column, by name, and whether the claim holds in it."""
    columns, count = shows["columns"], shows["count"]
    steps = np.frombuffer(base64.b64decode(shows["draws"]), "<u2").reshape(count, len(columns))
    values = {column["name"]: column["low"] + steps[:, i] / 65535 * (column["high"] - column["low"]) for i, column in enumerate(columns)}
    holds = np.unpackbits(np.frombuffer(base64.b64decode(shows["holds"]), np.uint8), count=count, bitorder="little").astype(bool)
    return values, holds


def ring(values, value, give):
    """How well each draw fits a measurement of value, give or take give."""
    return np.exp(-0.5 * ((np.asarray(values, float) - value) / give) ** 2)


def _ends(five):
    """The values at 0, 5, 25, 50, 75, 95 and 100 percent, with tails as the stranger's spread suggests. A spread that
    starts at exactly 0 stays there, and one of values that cannot go below 0 does not go below it."""
    five = np.asarray(five, float)
    ends = np.maximum.accumulate(np.concatenate([[2 * five[0] - five[1] if five[0] != 0 else five[0]], five, [2 * five[4] - five[3]]]))
    return np.maximum(ends, 0) if five.min() >= 0 else ends


def usual(values, five):
    """How likely each draw is by what is usual: five values, at 5, 25, 50, 75 and 95 percent."""
    ends = _ends(five)
    density = np.diff(_LEVELS) / np.maximum(np.diff(ends), 1e-9 * max(1.0, float(np.ptp(ends))))
    place = np.searchsorted(ends, values, side="right") - 1
    return np.where((place >= 0) & (place < len(density)), density[np.clip(place, 0, len(density) - 1)], 0.0)


def covered(five, low, high):
    """How much of what is usual lies inside a range."""
    ends = _ends(five)
    return float(np.interp(high, ends, _LEVELS) - np.interp(low, ends, _LEVELS))


def weigh(shows, weight):
    """The odds with each draw counted by its weight, how many draws' worth fit, and the 100 to show. No odds, and no draws
    to show, once fewer than shows["enough"] draws' worth fit: PyMC then has to draw again."""
    values, holds = unpack(shows)
    weight = np.broadcast_to(np.asarray(weight, float), holds.shape)
    weight = weight / weight.max() if weight.max() > 0 else weight  # Draws' worth stays the same, and nothing underflows.
    total = weight.sum()
    worth = float(shows["worth"] * total**2 / np.sum(weight**2)) if total > 0 else 0.0
    if not worth >= shows["enough"]:
        return dict(odds=None, worth=worth, show=None)
    result = values[shows["columns"][-1]["name"]]
    return dict(odds=float(weight @ holds / total), worth=worth, show=_picked(result, weight).tolist())


def room(shows):
    """The lowest and the highest odds when one unknown is in the low, middle or high third of its draws."""
    values, holds = unpack(shows)
    found = [float(holds.mean())]
    for column in shows["columns"][:-1]:
        seen = values[column["name"]]
        a, b = np.quantile(seen, [1 / 3, 2 / 3])
        found += [float(holds[part].mean()) for part in (seen <= a, (seen > a) & (seen < b), seen >= b) if part.sum() > 50]
    return [min(found), max(found)]
