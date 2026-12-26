"""PyMC says what you believed before your results, what moved it and what to believe now, for this case, or what to
measure first. Code beside the model learns a trend, or how much groups differ, from the results.

Beside its sentence it hands over its draws in details.shows: each draw's value of every unknown and of the result, which
100 to show and the count below which to stop. A measurement the reader rings in counts each draw by how well it fits, and
once fewer than 200 draws' worth still fit, the page says that PyMC has to draw again.
"""

import ast
import base64
from copy import copy
from functools import reduce
from importlib import import_module
from inspect import signature
import math
import operator

import numpy as np

from ..fuller_model import _chance, _settled_chance
from ..fuller_run import STEPS, Stopped, _LISTS, _MATHS, _PYTHON, _compiled, _counter
from ..small_model import COMPARE, DRAWS, SEED, _name, between, coarse, evaluate, label, sentence, show, tidy
from ..solver_minimums import _EVEN, _given, _odds, _share, _solver, _steer, _verdict
from ..solver_numeric import pymc as _binding
from . import Card, Code


SHOWN = 100  # Draws on show: one at each hundredth of the result.
ENOUGH = 200  # Below this many draws' worth the page gives no odds, and says that PyMC has to draw again.
ALONE = 2_000  # Draws' worth behind a result's own odds, which leaves them within about 2 points, 95% of the time.
_ROOM = 40_000  # Characters for the draws. The desk keeps details.shows in the thread, so a claim's stays near 45 KB.
_STEPS = 65535  # Each value goes as a whole step between the ends of its column, in two bytes.


def _settled(chains):
    """R-hat and the effective number of draws, as ArviZ works them out. From its statistics alone: the whole of ArviZ
    loads matplotlib, which on a Mac with a cold font cache can fail while the computer is busy."""
    try:
        stats = import_module("arviz_stats")
    except ImportError:  # Before ArviZ 1 they lived in arviz itself, which loads matplotlib.
        return _diagnosed(chains)
    return float(stats.rhat(chains)), float(stats.ess(chains))


def _diagnosed(chains):
    """Rank-normalised split R-hat and the bulk effective number of draws, worked out as ArviZ 1 does."""
    from scipy import fft, stats

    chains = np.asarray(chains, float)
    half = chains.shape[1] // 2
    split = np.vstack((chains[:, :half], chains[:, -half:]))
    if not np.ptp(split) > np.finfo(float).resolution:
        return math.nan, float(split.size)

    def normal(values):
        ranks = stats.rankdata(values, method="average").reshape(values.shape)
        return stats.norm.ppf((ranks - 3 / 8) / (values.size + 1 / 4))

    def rhat(values):
        n = values.shape[1]
        return float(np.sqrt((n * np.var(values.mean(1), ddof=1) / np.mean(np.var(values, axis=1, ddof=1)) + n - 1) / n))

    z = normal(split)
    count, n = z.shape
    size = fft.next_fast_len(2 * n)
    spectrum = np.fft.rfft(z - z.mean(1, keepdims=True), n=size, axis=1)
    acov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=size, axis=1)[:, :n] / n
    mean_var = np.mean(acov[:, 0]) * n / (n - 1)
    var_plus = mean_var * (n - 1) / n + np.var(z.mean(1), ddof=1)
    rho, even, odd = np.zeros(n), 1.0, 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[0], rho[1] = even, odd
    t = 1
    while t < n - 3 and even + odd > 0:  # Geyer's initial positive sequence, then made monotone.
        even, odd = (1.0 - (mean_var - np.mean(acov[:, t + k])) / var_plus for k in (1, 2))
        if even + odd >= 0:
            rho[t + 1], rho[t + 2] = even, odd
        t += 2
    last = t - 2
    if even > 0:
        rho[last + 1] = even
    t = 1
    while t <= last - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2
        t += 2
    tau = max(-1 + 2 * np.sum(rho[:last + 1]) + np.sum(rho[last + 1:last + 2]), 1 / np.log10(count * n))
    return max(rhat(z), rhat(normal(np.abs(split - np.median(split))))), float(count * n / tau)


@_solver("uncertainty")
def pymc(pm, model):
    """Say what the odds were before the reported results, what moved them and where they stand now, or what to measure first."""
    m, rng = model.decided(), np.random.default_rng(SEED)
    ops = {name: getattr(pm.math, name) for name in ("exp", "log", "sqrt", "abs", "sin", "cos", "floor")} | {
        "num": float, "pi": lambda: math.pi, "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "**": lambda base, exponent, _: base**exponent, "neg": operator.neg, "min": pm.math.minimum, "max": pm.math.maximum,
    }
    steps = {}
    # Compiled code read back from disk rounds differently unless arithmetic is strict, and the odds then shift after a restart.
    with import_module("pytensor").config.change_flags(numba__fastmath=False), pm.Model():
        values = {name: pm.Uniform(name, row["low"], row["high"]) if name in m.free else row["low"] for name, row in m.quantities.items()}
        prior = dict(zip(m.free, pm.draw([values[name] for name in m.free], draws=DRAWS, random_seed=SEED))) if m.free else {}
        before = m.average(values | prior, rng)
        known = np.isfinite(before)
        before, prior = before[known], {name: draws[known] for name, draws in prior.items()}
        held = m.holds(before)
        start = float(held.mean())

        def steer(draws, chance):
            """The same draws at other values of a choice. Fewer of them when each one covers many occasions."""
            some = {name: seen[::1 if m.occasions <= 30 else max(1, len(seen) // 1000)] for name, seen in draws.items()}

            def share(moved):
                found = _share(m, m.average(values | some | moved, np.random.default_rng(SEED)))
                for name, value in moved.items():
                    steps.setdefault(name, []).append([value, found])
                return found
            more, odds = _steer(model, chance, share)
            for name, found in steps.items():
                found.append([model.quantities[name]["best"], chance])
                found.sort()
            return more, odds

        if not m.data:
            status, says, limits, details = _worth(model, m, prior, held, start)
            more, odds = steer(prior, start)
            return status, says + _leans(m) + more, limits, details | odds | dict(shows=_crowd(m, prior, before, start, steps))
        result = evaluate(m.formula, values, ops)
        for i, (left, op, right) in enumerate(m.conditions):
            pm.Potential(f"while_{i}", pm.math.switch(COMPARE[op](evaluate(left, values, ops), evaluate(right, values, ops)), 0.0, -np.inf))
        for i, row in enumerate(m.data):
            of = result if row["of"] == m.result else values[row["of"]]
            if "yes" in row:
                pm.Binomial(f"seen_{i}", n=row["total"], p=of, observed=row["yes"])
            elif "events" in row:
                pm.Poisson(f"seen_{i}", mu=of * row["over"], observed=row["events"])
            elif "freedom" in row:
                pm.StudentT(f"seen_{i}", nu=row["freedom"], mu=of, sigma=row["error"], observed=row["mean"])
            else:
                pm.Normal(f"seen_{i}", mu=of, sigma=row["error"], observed=row["mean"])
        first = [{name: float(m.draws[name][i]) for name in m.free} for i in range(4)]
        trace = pm.sample(1000, tune=1000, chains=4, cores=1, random_seed=SEED, initvals=first,
                          nuts={"target_accept": 0.9, "max_treedepth": 6}, progressbar=False, compute_convergence_checks=False,
                          **({"quiet": True} if "quiet" in signature(pm.sample).parameters else {}))
    after = {name: np.asarray(trace.posterior[name]).reshape(-1) for name in m.free}
    results = m.average(values | after, rng)
    chance, average = float(m.holds(results).mean()), float(results.mean())
    low, high = map(float, np.quantile(results, [0.025, 0.975]))
    # The odds rest on the result alone. Quantities that only trade off against each other need not settle.
    rhat, ess = _settled(results.reshape(4, -1))
    details = dict(before=start, after=chance, average=average, range=[low, high], r_hat=rhat, effective_draws=round(ess) if math.isfinite(ess) else 0)
    believed = _given(model, f"before your results, your ranges put the chance that {m.claimed} at {_odds(start)}. ")
    if not (rhat < 1.02 and ess > 200):
        return "inconclusive", believed + _UNSETTLED, [_EVEN], details
    more, odds = steer(after, chance)
    alone = _alone(m, prior, held)
    says = (believed + _moved(m, alone, start, chance) + f" {sentence(label(m.result))} averages {coarse(average, high - low)}{m.suffix}, "
            f"with a 95% chance that it is between {between(low, high)}{m.suffix}.{_leans(m)}{more}")
    shows = _crowd(m, after, results, chance, steps, ess, before=dict(odds=start, **_beads(before, held)), seen=[_said(row) for row in m.data])
    return (_verdict(chance), says, ["Every value inside a range counts as equally likely before the results."],
            details | odds | dict(each_result_alone=[None if one is None else one[0] for one in alone], shows=shows))


_UNSETTLED = "Learning from your results did not settle, so what to believe after them is left out."


def _worth(model, m, prior, held, start):
    """How sure each measurement would leave you on average."""
    sure, gains = max(start, 1 - start), {}
    for name in m.free:
        if name in m.repeat:
            continue
        cell = np.digitize(prior[name], np.quantile(prior[name], np.linspace(0, 1, 21)[1:-1]))
        gains[name] = float(sum(max(part.mean(), 1 - part.mean()) * len(part) for part in (held[cell == i] for i in range(20)) if len(part)) / len(held))
    top = max(gains, key=gains.get, default=None)
    says = _given(model, f"before any results, your ranges put the chance that {m.claimed} at {_odds(start)}. "
                         "Nothing reported on this case has moved it yet.")
    if top and gains[top] - sure > 0.02:
        says += f" Measure {label(top)} first. Knowing it would leave you {_odds(gains[top])} sure on average, instead of {_odds(sure)}."
    elif m.free:
        says += " Measuring any one quantity would hardly change that."
    return "inconclusive", says, [_EVEN], dict(before=start, sure=sure, sure_after_measuring=gains)


def _said(row):
    """One reported result, in words."""
    if "yes" in row:
        return f"{row['yes']:,} of {row['total']:,} for {label(row['of'])}"
    if "events" in row:
        return f"{row['events']:,} in {show(row['over'])} for {label(row['of'])}"
    return f"{row['count']:,} measurement{'s' * (row['count'] > 1)} of {label(row['of'])} averaging {show(row['mean'])}"


def _joined(parts):
    """Up to three, then a count of the rest."""
    *others, last = parts[:3] + ([f"{len(parts) - 3} more"] if len(parts) > 3 else [])
    return f"{', '.join(others)} and {last}" if others else last


def _alone(m, prior, held):
    """The odds each reported result would leave on its own, and how far off they may be: the draws from before any
    result, each counted by how well it explains that one result. None where fewer than 2,000 draws' worth explain it."""
    cube = np.stack([(prior[name] - m.quantities[name]["low"]) / (m.quantities[name]["high"] - m.quantities[name]["low"]) for name in m.free], 1)
    found = []
    for row in m.data:
        one = copy(m)
        one.data = [row]
        like = one._explain(cube)
        weight = np.exp(like - like.max()) if np.isfinite(like).any() else np.zeros(len(like))
        if not weight.sum() or weight.sum() ** 2 / np.sum(weight**2) < ALONE:
            found.append(None)
            continue
        share = weight / weight.sum()
        odds = float(share @ held)
        found.append((odds, float(np.sqrt(np.sum(share**2 * (held - odds) ** 2)))))
    return found


def _went(start, chance):
    """Where the results took the odds."""
    return f"{'left it at' if abs(chance - start) < 0.02 else 'moved it to'} {_odds(chance)}"


def _moved(m, alone, start, chance):
    """Every result, and where the odds stand now; then how far the results that pulled most would take them on their own.
    Those are named only where the draws give every result's own odds and set them clearly apart from the rest. The ones
    not named are still said, since one may decide the answer together with a named one."""
    seen = [_said(row) for row in m.data]
    went = _went(start, chance)
    if len(seen) == 1:
        return f"Your result on this case, {seen[0]}, {went}."
    plain = f"Your results on this case, {_joined(seen)}, {went}."
    if None in alone:
        return plain
    pulls = sorted(((abs(odds - start), error, i) for i, (odds, error) in enumerate(alone)), reverse=True)

    def apart(k):  # The k-th pulls more than the next by more than the draws can be off, 95% of the time.
        return k + 1 == len(pulls) or pulls[k][0] - pulls[k + 1][0] > 1.96 * math.hypot(pulls[k][1], pulls[k + 1][1])
    named = next((k for k in (2, 1) if all(pull >= 0.02 for pull, _, _ in pulls[:k]) and apart(k - 1)), 0)
    if not named:
        return plain
    first, *other = [i for _, _, i in pulls[:named]] if apart(0) else sorted(i for _, _, i in pulls[:named])
    return (f"{plain} On its own, {seen[first]} would give {_odds(alone[first][0])}"
            + "".join(f", and {seen[i]} would give {_odds(alone[i][0])}" for i in other) + ".")


def _leans(m):
    """What the answer takes for granted that nobody said, in plain words."""
    if not m.free:
        return ""
    if not m.data:
        return " It takes for granted that every value in your ranges is as likely as the next."
    how = {"yes": "each try had the same chance, whatever the others did", "events": "the events came at a steady rate",
           "values": "the measurements scatter around one true value"}
    parts = ["before the results every value in your ranges was as likely as the next", "the results come from this case and none was left out",
             *(how[kind] for kind in dict.fromkeys("yes" if "yes" in row else "events" if "events" in row else "values" for row in m.data))]
    return f" It takes for granted that {', that '.join(parts[:-1])}, and that {parts[-1]}."


def _picked(results, weight=None):
    """One draw at each hundredth of the result, each draw counted by its weight: their places among the draws."""
    order = np.lexsort((np.arange(len(results)), results))
    total = np.cumsum(np.ones(len(results)) if weight is None else np.asarray(weight, float)[order])
    return order[np.minimum(np.searchsorted(total, (np.arange(SHOWN) + 0.5) * total[-1] / SHOWN, side="right"), len(results) - 1)]


def _beads(results, held):
    """The 100 results on show before the reported results, and whether the claim holds in each."""
    picks = _picked(results)
    return dict(results=[tidy(value) for value in results[picks]], holds=[int(value) for value in held[picks]])


def _limit(m):
    """The claim's limit as the page gets it: as text where the six digits details are cut to would change it, so that
    "at most 1.88417038536" never reads "at most 1.88417", another claim."""
    return m.limit if tidy(m.limit) == m.limit else repr(float(f"{m.limit:.12g}") + 0.0)


def _crowd(m, draws, results, odds, steps, effective=None, before=None, seen=(), own=(), tails=False):
    """What the page needs to weigh the draws again. Each draw's value of every unknown that has one value for this case,
    and of the result; whether the claim holds in it; which 100 to show; how much each draw is worth, the count below
    which to stop, and how many PyMC drew. own names the code's own unknowns. tails: code's draws can run far out, so the
    last of them are cut."""
    results = np.asarray(results, float)
    keep = np.isfinite(results)
    names = [name for name in draws if name in own or name in m.free and name not in m.repeat]
    rows = [np.asarray(draws[name], float)[keep] for name in names] + [results[keep]]
    columns = [dict(name=name, own=True) if name in own else {key: m.quantities[name][key] for key in ("low", "high", "best", "unit")} | dict(name=name)
               for name in names] + [dict(name=m.result, unit=m.unit, result=True)]
    for column, values in zip(columns, rows):
        if "low" not in column:  # Without a range, the draws set the ends.
            column["low"], column["high"] = map(tidy, np.quantile(values, [0.0005, 0.9995]) if tails else (values.min(), values.max()))
    if not tails:
        best = m.at(m.best())
        if np.isfinite(best):
            columns[-1]["best"] = tidy(float(best))
    total, held = len(rows[-1]), m.holds(rows[-1])
    pick = np.arange(total)
    if total > (room := _ROOM * 3 // (8 * len(columns))):
        # Fewer draws, evenly spaced among those where the claim holds and among those where it fails, each in its share,
        # so that the draws sent give the odds to within half a draw.
        yes, no = np.flatnonzero(held), np.flatnonzero(~held)
        some = min(len(yes), round(room * len(yes) / total))
        pick = np.sort(np.concatenate([group[np.round(np.linspace(0, len(group) - 1, size)).astype(int)]
                                       for group, size in ((yes, some), (no, min(len(no), room - some))) if size]))
    count, held = len(pick), held[pick]
    steps_of = [np.zeros(count) if not column["high"] > column["low"] else
                np.clip(np.round((values[pick] - column["low"]) / (column["high"] - column["low"]) * _STEPS), 0, _STEPS)
                for column, values in zip(columns, rows)]
    shows = dict(count=count, drawn=total, columns=columns, draws=base64.b64encode(np.stack(steps_of, 1).astype("<u2").tobytes()).decode(),
                 holds=base64.b64encode(np.packbits(held, bitorder="little").tobytes()).decode(), claim=[m.op, _limit(m)], odds=odds,
                 worth=1.0 if effective is None else round(min(1.0, effective / count), 3), enough=ENOUGH,
                 show=[int(i) for i in _picked(steps_of[-1])])  # From the steps sent, so that the page finds the same 100.
    if before:
        shows["before"] = before
    if seen:
        shows["seen"] = list(seen)
    if steps:
        shows["choices"] = steps
    return shows


# Code beside the model. It learns from the results in a process of its own.
_UNKNOWNS = {"Bernoulli", "Beta", "BetaBinomial", "Binomial", "Deterministic", "Exponential", "Gamma", "HalfCauchy", "HalfNormal",
             "LogNormal", "NegativeBinomial", "Normal", "Poisson", "StudentT", "Uniform"}
FORMAT = (
    '{"code":"...","data":{"sales":[82,85,91]}}. data holds reported results as named lists of numbers in the order they came, never '
    'invented ones. It belongs beside code and is separate from the data of the model. code is PyMC that learns the unknowns from '
    'it, as data["sales"], and ends by setting the result of the model. Write the distributions of PyMC with their usual arguments '
    'and without pm. in front: Normal, HalfNormal, StudentT, LogNormal, Exponential, Gamma, HalfCauchy, Beta, Uniform, Bernoulli, '
    'Binomial, BetaBinomial, Poisson and NegativeBinomial. Name every unknown in plain words, because the reader sees them. Choose '
    'starting guesses to suit the size of the numbers, wide enough for the results to decide. Pass every reported list once with '
    'observed=data["sales"]. A trend is level + rise*arange(12). Groups that differ get one typical level and a spread to learn. Draw '
    'what was not seen yet from what was learned, with its own swing. arange, stack, cumsum, dot, where, exp, log, sqrt, sigmoid, '
    'logit, min, max, sum, mean, loops and lists are ready too, and so is every quantity of the model by name, evenly likely over its '
    'range. Leave out imports, with, lambda and sampling. For example, with "data":{"minutes":[31,35,29,44,47,41],"route":[0,0,0,1,1,1]}:\n'
    'typical = Normal("typical_route", 40, 30)\nspread = HalfNormal("spread_between_routes", 20)\n'
    'route = Normal("route", typical, spread, shape=2)\nswing = HalfNormal("daily_swing", 20)\n'
    'Normal("minutes", route[data["route"]], swing, observed=data["minutes"])\nminutes_tomorrow = Normal("tomorrow", route[1], swing)')
_FACTS = ("average", "spread", "lowest value", "highest value", "trend")
_DRAWN = 12  # The code's own unknowns sent back with each draw, at most.


def _reported(data):
    """Named lists of numbers, or tables with rows of one length."""
    if not isinstance(data, dict) or not 1 <= len(data) <= 20:
        raise ValueError('Put the reported numbers beside the code in 1 to 20 named lists, as in "data":{"sales":[82,85,91]}')
    count = 0
    for name, values in data.items():
        rows = values if isinstance(values, list) and values and all(isinstance(row, list) for row in values) else [values]
        if not all(isinstance(row, list) and row and len(row) == len(rows[0]) for row in rows) or not all(
                type(value) in (int, float) and abs(value) < 1e15 for row in rows for value in row):
            raise ValueError(f"{_name(name)} must be a list of reported numbers")
        count += len(rows) * len(rows[0])
    if count > 2000:
        raise ValueError("data holds up to 2,000 numbers")
    return data


def _lists(node):
    """The lists of data a piece of code reads, as data["sales"]."""
    return {part.slice.value for part in ast.walk(node) if isinstance(part, ast.Subscript) and isinstance(part.value, ast.Name)
            and part.value.id == "data" and isinstance(part.slice, ast.Constant)}


def _observed(nodes, data):
    """The lists of data the code passes as results, as observed=data["sales"] or through a name set from them, in the
    order of data. A list that only labels groups or steps is read but never observed."""
    named = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    named.setdefault(target.id, set()).update(_lists(node.value))
    seen = set()
    for node in nodes:
        if isinstance(node, ast.keyword) and node.arg == "observed":
            seen |= _lists(node.value).union(*(named.get(part.id, ()) for part in ast.walk(node.value) if isinstance(part, ast.Name)))
    return [name for name in data if name in seen]


def _prepare(spec, m, job, nodes, drawn):
    """The reported results the code learns from, those it observes, and the range of each quantity it uses."""
    data = _reported(spec.get("data"))
    for node in nodes:
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "data"
                and isinstance(node.slice, ast.Constant) and node.slice.value not in data):
            raise ValueError(f"Line {node.lineno}: data has no {node.slice.value}, only {', '.join(data)}")
    return job | dict(data=data, observed=_observed(nodes, data), ranges={name: [row["low"], row["high"]] for name, row in drawn.items()})


def _learn(job):
    """Learn the unknowns from the reported results, and draw what was not seen yet from what they leave."""
    import builtins
    import logging
    import pymc as pm
    from pymc.model.transform.basic import prune_vars_detached_from_observed
    import pytensor.tensor as pt

    logging.disable(logging.CRITICAL)

    def whole(values):
        return pt.stack(values) if isinstance(values, (list, tuple)) else values

    def extreme(pair, every):
        return lambda first, *rest: reduce(pair, rest, first) if rest else every(whole(first))

    def normal(name, mu=0.0, sigma=1.0, observed=None, shape=None):
        """A bell curve. With an unknown spread it is written as an offset, which means the same and samples far better."""
        if observed is not None or pt.as_tensor(sigma).owner is None:
            return pm.Normal(name, mu, sigma, observed=observed, shape=shape)
        size = shape if shape is not None else pt.broadcast_arrays(pt.as_tensor(mu), pt.as_tensor(sigma))[0].shape
        return pm.Deterministic(name, mu + sigma * pm.Normal(f"{name} offset", 0, 1, shape=size))

    data = {name: np.array(values) for name, values in job["data"].items()}
    for values in data.values():
        values.setflags(write=False)
    ready = {name: getattr(module, name) for module, names in (
        (builtins, _PYTHON), (math, {"pi"}), (pm, _UNKNOWNS), (pm.math, {"logit", "sigmoid"}), (np, {"arange", "ones", "zeros"}),
        (pt, {"abs", "ceil", "cos", "cumsum", "dot", "exp", "floor", "log", "sin", "sqrt", "stack", "where"})) for name in names}
    ready |= dict(Normal=normal, data=data, min=extreme(pt.minimum, pt.min), max=extreme(pt.maximum, pt.max), mean=lambda values: pt.mean(whole(values)),
                  sum=lambda values: pt.sum(values) if hasattr(values, "ndim") else sum(values))
    quiet = dict(random_seed=SEED, progressbar=False)
    with pm.Model() as model:
        space = {"__builtins__": {}, "_step": _counter()} | ready | job["fixed"]
        space |= {name: pm.Uniform(name, *ends) for name, ends in job["ranges"].items()}
        try:
            exec(_compiled(job), space)
        except Stopped:
            return dict(error=f"Stopped after {STEPS:,} steps. Look for a loop that never ends")
        if job["result"] not in space:
            return dict(error=f"Set {job['result']} outside any function")
        result = pt.as_tensor(space[job["result"]])
        if result.ndim:
            return dict(error=f"{job['result']} must end as one number, not a list")
        if not model.observed_RVs:
            return dict(error="The code never uses the results. Pass each list with observed=data[...]")
        pm.Deterministic("the result", result)
        before = pm.draw(result, draws=4000, random_seed=SEED)
    # What was not seen yet teaches nothing, so it is left out here and drawn afterwards.
    with prune_vars_detached_from_observed(model):
        trace = pm.sample(1000, tune=1000, chains=4, cores=1, nuts={"target_accept": 0.95, "max_treedepth": 8},
                          compute_convergence_checks=False, **quiet)
    names = [seen.name for seen in model.observed_RVs]
    # Each draw keeps one value of every single unknown: those the results taught are in the trace, the rest are drawn with
    # the result. Unknowns the code calls by its own name come first, then the quantities of the model it uses.
    single = [rv.name for rv in model.free_RVs + model.deterministics if rv.name not in ("the result", result.name)
              and not rv.name.endswith(" offset") and not rv.ndim]
    single = sorted(single, key=lambda name: (name in job["ranges"], single.index(name)))[:_DRAWN]
    unseen = [name for name in single if name not in trace.posterior]
    with model:
        again = pm.sample_posterior_predictive(trace, var_names=["the result", *names, *unseen], **quiet).posterior_predictive

    def facts(rows):
        """What a wrong model often fails to repeat: the average, spread, ends and order of a list."""
        rows = rows.reshape(len(rows), -1).astype(float)
        order = np.arange(rows.shape[1]) - (rows.shape[1] - 1) / 2
        return np.stack([rows.mean(1), rows.std(1), rows.min(1), rows.max(1), rows @ order / np.maximum(rows.std(1), 1e-12)])

    odd = {}
    for seen in model.observed_RVs:
        real, made = facts(np.asarray(model.rvs_to_values[seen].eval())[None]), facts(np.asarray(again[seen.name]).reshape(4000, -1))
        slack = 1e-9 * (1 + abs(real))
        odd[seen.name] = np.minimum((made <= real + slack).mean(1), (made >= real - slack).mean(1)).tolist()
    learned = {}
    for name in model.named_vars:
        if name in trace.posterior and name != "the result" and not name.endswith(" offset"):
            draws = np.asarray(trace.posterior[name])
            if draws.ndim == 2:
                learned[name] = [float(draws.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))]
    after = np.asarray(again["the result"]).reshape(4, -1)
    rhat, ess = _settled(after)
    drawn = {name: np.asarray((trace.posterior if name in trace.posterior else again)[name]).reshape(-1).tolist() for name in single}
    return dict(before=before.tolist(), after=after.ravel().tolist(), r_hat=rhat, effective_draws=ess, odd=odd, learned=learned,
                drawn=drawn)


def _read(model, m, job, got):
    """What learning from the results shows, as the small model would say it."""
    before, after = (np.array(got[key], float) for key in ("before", "after"))
    if not np.isfinite(after).all():
        raise ValueError(f"{m.result} was no number in {int((~np.isfinite(after)).sum()):,} of {len(after):,} draws. Use narrower starting guesses")
    chance = _chance(m, after)
    held, average = float(m.holds(after).mean()), float(after.mean())
    low, high = map(float, np.quantile(after, [0.025, 0.975]))
    known = np.isfinite(before)
    start = float(m.holds(before[known]).mean())
    effective = got["effective_draws"] if math.isfinite(got["effective_draws"]) else 0
    sizes = {name: len(np.ravel(job["data"][name])) for name in job.get("observed", job["data"])}
    seen = [f"{size:,} number{'s' * (size != 1)} in {label(name)}" for name, size in sizes.items()]
    moved = f"Your result{'s' * (len(seen) > 1 or not seen[0].startswith('1 '))} on this case, {_joined(seen)}, " if seen else "Your results on this case "
    odd = {name: [fact for fact, tail in zip(_FACTS, tails) if tail < 0.005] for name, tails in got["odd"].items()}
    odd = {name: facts for name, facts in odd.items() if facts}
    details = dict(before=start, after=held, average=average, range=[low, high], learned=got["learned"], r_hat=got["r_hat"],
                   effective_draws=round(effective), unlike_the_results=odd)
    guessed = float(before[known].mean())
    believed = _given(model, f"before your results, the starting guesses in the code put {label(m.result)} at {show(guessed, 3)}{m.suffix}. " if chance
                      else f"before your results, the starting guesses in the code put the chance that {m.claimed} at {_odds(start)}. ")
    if not (got["r_hat"] < 1.02 and effective > 200):
        return "inconclusive", believed + _UNSETTLED, details, None, chance
    if chance:
        says = (believed + moved + f"{'left it at' if abs(average - guessed) < 0.02 * max(1.0, abs(guessed)) else 'moved it to'} "
                f"{show(average, 3)}{m.suffix}.")
        status = _settled_chance(m, after, [], effective)
    else:
        says = (believed + moved + f"{_went(start, held)}. " + (
                    f"{sentence(label(m.result))} averages {coarse(average, high - low)}{m.suffix}, with a 95% chance that it is between "
                    f"{between(low, high)}{m.suffix}." if low < high else f"{sentence(label(m.result))} is {show(average)}{m.suffix}."))
        status = _verdict(held)
    learned = [f"{label(name)} at {coarse(mean, last - first)} ({between(first, last, 'to')})"
               for name, (mean, first, last) in got["learned"].items() if first < last]
    if learned:
        says += f" The results put {', '.join(learned[:4])}."
    if odd:
        name, facts = next(iter(odd.items()))
        says += f" But results made this way seldom have the {' or '.join(facts[:2])} of {label(name)}, so this counts as undecided."
        status = "inconclusive"
    says += " It takes for granted the rules and starting guesses in the code, and that no reported number was left out."
    drawn = {name: values for name, values in got.get("drawn", {}).items() if len(values) == len(after)}
    details["shows"] = _crowd(m, drawn, after, held, {}, effective, before=dict(odds=start, **_beads(before[known], m.holds(before[known]))),
                              seen=seen, own=[name for name in drawn if name not in job["ranges"]], tails=True)
    return status, says, details, after, chance


CARD = Card(
    name="pymc", kind="uncertainty", order=4, library="PyMC", asks="What do my results really show?",
    always="Always says what you believed before your results and, once its draws settle, what moved it and what to believe now, for this case.",
    cannot="Can't learn without results.",
    model=pymc, run=_binding,
    guide="PyMC asks what you believed, what you have seen and what to believe now, for this one case. First find out three things: "
          "results on this case itself, how such cases usually go, and how the results reached you. How such cases usually go sets "
          "the ranges: as wide as such cases differ, from figures you read or cases like this one, never narrowed to fit the "
          "results. Put every result on this case in data as it was reported, such as 8 of 10, 14 calls in 3 weeks, or the "
          "measurements themselves. If the measuring has a known error, give it as sd. If results were left out, or picked by "
          "someone with a stake, PyMC cannot tell: say so to the reader. Go on until one more result would not change what anyone "
          "does. PyMC then gives the odds before the results, what moved them and the odds after. Sending no data, so that it can "
          "only hand back the odds of your own ranges, is going through the motions: look for results first, and if there are "
          "none, say so and pass on what it says to measure first. A matter of taste can be counted too, such as how many of those "
          "who tried both liked the new one more. Where people do not agree with themselves from one day to the next, there is "
          "nothing to find.",
    code=Code(
        format=FORMAT, also="Can also learn a trend, or how much groups differ, from your results.",
        guide="Write code beside the model for it when the results hold a trend, or come from groups or from cases like this one "
              "that differ, so that the size of it is learned and need not be guessed. Let the result be this case's own value, "
              "drawn from what was learned with its own swing, not the typical level. Send it in the same claim as "
              '"fuller":{"pymc":{"code":"...","data":{...}}}.',
        words=frozenset(_PYTHON | _MATHS | _UNKNOWNS | {"arange", "cumsum", "data", "dot", "logit", "ones", "sigmoid", "stack", "where",
                                                         "zeros"}),
        parts=frozenset(_LISTS | {"T", "max", "mean", "min", "shape", "size", "std", "sum"}),
        keys=frozenset({"alpha", "axis", "beta", "lam", "logit_p", "lower", "mu", "n", "nu", "observed", "p", "scale", "shape", "sigma",
                        "start", "upper"}),
        prepare=_prepare, work=_learn, read=_read, limits=("The answer rests on the rules and starting guesses in the code.",),
        fields=("quantities", "data"), compares=False, odds=("after", "before")),
    # PyMC switches settings of the whole process while it compiles. Two checks at once can leave them switched,
    # and later checks are then much slower and can give slightly different odds.
    alone=True, packages=("pymc", "arviz"))
