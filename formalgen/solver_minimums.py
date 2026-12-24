"""What the solvers that read one small model share. Each solver's own steps are in its module in formalgen/solvers.

Limits count steps, never seconds, so a repeat gives the same answer.
"""

from importlib import import_module
import math

import numpy as np

from .small_model import DRAWS, SEED, Model, label, sentence, tidy
from .solver_evidence import Claim, Evidence


RUNS = 1000
_EVEN = "Every value inside a range counts as equally likely."


class _Unreadable(Exception):
    """This engine has no exact reading of the formula."""


def _tidied(value):
    if isinstance(value, dict):
        return {key: _tidied(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tidied(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return tidy(value) if math.isfinite(value) else None
    return value


def _solver(kind):
    """Turn a function of the small model into an evidence backend."""
    def wrap(solve):
        name = solve.__name__

        def run(claim: Claim) -> Evidence:
            try:
                engine = import_module(name)
            except Exception as error:
                return Evidence(name, claim.id, kind, "unavailable", {"dependency": name, "reason": str(error)})
            status, says, limits, details, *case = solve(engine, Model(claim.parameters))
            return Evidence(name, claim.id, kind, status, {"says": says, **_tidied(details)}, tuple(limits),
                            _tidied(case[0]) if case else None)
        run.__name__, run.__doc__, run.__module__ = name, solve.__doc__, solve.__module__
        return run
    return wrap


def _start(m):
    return "the middle of what your results allow" if m.data else "your best guess"


def _box(m, share):
    """The ranges shrunk towards the best values."""
    return {name: (row["best"] - share * (row["best"] - row["low"]), row["best"] + share * (row["high"] - row["best"]))
            for name, row in m.quantities.items() if name in m.free}


def _places(m, share=1.0):
    """The best guess, every corner and even draws from the ranges."""
    ends = list(_box(m, share).values())
    corners = np.array(np.meshgrid(*ends)).reshape(len(ends), -1).T
    draws = np.random.default_rng(SEED).uniform(*np.array(ends).T, (DRAWS, len(ends)))
    return np.concatenate([[[m.quantities[name]["best"] for name in m.free]], corners, draws])


def _odds(chance):
    """A chance in words. Draws can never show certainty."""
    return "under 1%" if chance < 0.005 else "over 99%" if chance >= 0.995 else f"{chance:.0%}"


def _listed(names):
    """Name up to three, then count the rest."""
    *others, last = [label(name) for name in names[:3]] + ([f"{len(names) - 3} more"] if len(names) > 3 else [])
    return f"{', '.join(others)} and {last}" if others else last


def _given(m, text):
    """Open with what was kept at its best value because someone decides it."""
    return f"With {m.chosen}, {text}" if m.choices else text[0].upper() + text[1:]


def _steer(m, start, share):
    """The odds as one choice at a time moves across its range, in words and numbers."""
    odds = {}
    for name in sorted(m.choices, key=m.swing, reverse=True)[:3]:
        row = m.quantities[name]
        steps = [step for step in map(float, np.linspace(row["low"], row["high"], 11)) if step != row["best"]]
        found = [(chance, -abs(step - row["best"]), step) for step in steps if (chance := share({name: step})) is not None]
        if found:  # Of equal odds, the best is the smallest move and the worst the largest.
            found.append((start, 0.0, row["best"]))
            odds[name] = {key: dict(value=step, chance=chance) for key, (chance, _, step) in (("best", max(found)), ("worst", min(found)))}
    return (" " + _steered(m, odds), dict(choices=odds)) if odds else ("", {})


def _steered(m, odds, by=""):
    """The value of a choice with the best odds and the one with the worst, in words. A source to go by may come first."""
    name = max(odds, key=lambda name: odds[name]["best"]["chance"] - odds[name]["worst"]["chance"])
    best, worst = odds[name]["best"], odds[name]["worst"]
    if best["chance"] - worst["chance"] < 0.05:
        return f"{f'{by}, no' if by else 'No'} {label(name)} in its range changes the odds much."
    at_best, at_worst = (m.say_one(name, row["value"], extra=2) for row in (best, worst))
    return (f"{f'{by}, {at_best}' if by else sentence(at_best)} gives the best odds, {_odds(best['chance'])}, and {at_worst} the worst, "
            f"{_odds(worst['chance'])}.")


def _share(m, results):
    """How often the claim holds, or nothing where the formula mostly does not apply."""
    known = np.isfinite(results)
    return float(m.holds(results[known]).mean()) if known.mean() > 0.5 else None


def _verdict(chance):
    return "supported" if chance >= 0.95 else "counterexample" if chance <= 0.05 else "inconclusive"
