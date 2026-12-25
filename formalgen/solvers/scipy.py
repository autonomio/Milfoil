"""SciPy searches the ranges for the best and the worst result."""

from importlib import import_module

import numpy as np

from ..small_model import SEED, label, sentence
from ..solver_minimums import _box, _places, _solver
from ..solver_numeric import scipy as _binding
from . import Card


@_solver("simulation")
def scipy(_, model):
    """Find the best and the worst result."""
    search = import_module("scipy.optimize").differential_evolution
    m = model.narrowed()
    best, extremes = m.best(), {}
    if not m.free:
        value = float(m.at(best))
        return ("supported" if m.holds(value) else "counterexample", f"{sentence(label(m.result))} is {m.reading(value)}.",
                [], dict(best=value, worst=value))
    ends, places = list(_box(m, 1.0).values()), _places(m)
    low, high = np.array(ends).T

    def result(points):
        return np.broadcast_to(m.at({**best, **dict(zip(m.free, points))}), points.shape[1])

    def pick(points, sign):
        cost = sign * result(points.T)
        return points[np.argmin(np.where(np.isfinite(cost), cost, np.inf))]

    worst = -1 if m.op in ("<", "<=") else 1
    for key, sign in (("best", -worst), ("worst", worst)):
        cost = sign * result(places.T)
        first = places[np.argsort(np.where(np.isfinite(cost), cost, np.inf), kind="stable")[:10]]
        population = np.concatenate([first, places[np.isfinite(cost)][:20 * len(ends) + 30]])
        found = search(lambda x: np.where(np.isfinite(y := sign * result(x)), y, 1e300), ends, init=population, seed=SEED,
                       maxiter=300, tol=1e-10, vectorized=True, updating="deferred", polish=False).x
        near = np.where(abs(found - low) < 1e-5 * (high - low), low, np.where(abs(found - high) < 1e-5 * (high - low), high, found))
        point = pick(np.array([found, near, *first]), sign)
        extremes[key] = dict(value=float(m.at({**best, **dict(zip(m.free, point))})), at=dict(zip(m.free, map(float, point))))
    says = " ".join(f"At {key}, {label(m.result)} is {m.reading(row['value'])}, with {m.say(row['at'])}." for key, row in extremes.items())
    status = "supported" if m.holds(extremes["worst"]["value"]) else "counterexample"
    return status, says, ["A search found these extremes. It cannot prove that nothing lies beyond them."], extremes


CARD = Card(
    name="scipy", kind="simulation", order=3, library="SciPy", asks="What is the best plan or choice?",
    always="Always finds the best and worst result.", cannot="Can't prove those are the extremes.",
    model=scipy, run=_binding, packages=("scipy",))
