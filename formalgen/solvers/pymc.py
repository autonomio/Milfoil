"""PyMC updates the odds from reported results, or says what to measure first. Code beside the model learns a trend, or
how much groups differ, from the results."""

import ast
from functools import reduce
from importlib import import_module
from inspect import signature
import math
import operator

import numpy as np

from ..fuller_model import _chance, _settled_chance
from ..fuller_run import STEPS, Stopped, _LISTS, _MATHS, _PYTHON, _compiled, _counter
from ..small_model import COMPARE, DRAWS, SEED, _name, between, coarse, evaluate, label, sentence, show
from ..solver_minimums import _EVEN, _given, _odds, _share, _solver, _steer, _verdict
from ..solver_numeric import pymc as _binding
from . import Card, Code


@_solver("uncertainty")
def pymc(pm, model):
    """Update the odds from the reported results, or say what to measure first."""
    m, rng = model.decided(), np.random.default_rng(SEED)
    ops = {name: getattr(pm.math, name) for name in ("exp", "log", "sqrt", "abs", "sin", "cos", "floor")} | {
        "num": float, "pi": lambda: math.pi, "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "**": lambda base, exponent, _: base**exponent, "neg": operator.neg, "min": pm.math.minimum, "max": pm.math.maximum,
    }
    # Compiled code read back from disk rounds differently unless arithmetic is strict, and the odds then shift after a restart.
    with import_module("pytensor").config.change_flags(numba__fastmath=False), pm.Model():
        values = {name: pm.Uniform(name, row["low"], row["high"]) if name in m.free else row["low"] for name, row in m.quantities.items()}
        prior = dict(zip(m.free, pm.draw([values[name] for name in m.free], draws=DRAWS, random_seed=SEED))) if m.free else {}
        before = m.average(values | prior, rng)
        known = np.isfinite(before)
        held = m.holds(before[known])
        start = float(held.mean())

        def steer(draws, chance):
            """The same draws at other values of a choice. Fewer of them when each one covers many occasions."""
            some = {name: seen[::1 if m.occasions <= 30 else max(1, len(seen) // 1000)] for name, seen in draws.items()}
            return _steer(model, chance, lambda moved: _share(m, m.average(values | some | moved, np.random.default_rng(SEED))))

        if not m.data:
            prior = {name: draws[known] for name, draws in prior.items()}
            status, says, limits, details = _worth(model, m, prior, held, start)
            more, odds = steer(prior, start)
            return status, says + more, limits, details | odds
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
    az = import_module("arviz")
    after = {name: np.asarray(trace.posterior[name]).reshape(-1) for name in m.free}
    results = m.average(values | after, rng)
    chance, average = float(m.holds(results).mean()), float(results.mean())
    low, high = map(float, np.quantile(results, [0.025, 0.975]))
    # The odds rest on the result alone. Quantities that only trade off against each other need not settle.
    chains = results.reshape(4, -1)
    rhat, ess = float(az.rhat(chains)), float(az.ess(chains))
    details = dict(before=start, after=chance, average=average, range=[low, high], r_hat=rhat, effective_draws=round(ess) if math.isfinite(ess) else 0)
    if not (rhat < 1.02 and ess > 200):
        return "inconclusive", "The odds did not settle, so they are left out.", [_EVEN], details
    more, odds = steer(after, chance)
    says = (_given(model, f"your results put the chance that {m.claimed} at {_odds(chance)}, from {_odds(start)} before them. ")
            + f"{sentence(label(m.result))} averages {coarse(average, high - low)}{m.suffix}, with a 95% chance that it is between "
              f"{between(low, high)}{m.suffix}.{more}")
    return _verdict(chance), says, ["Every value inside a range counts as equally likely before the results."], details | odds


def _worth(model, m, prior, held, start):
    """How sure each measurement would leave you on average."""
    sure, gains = max(start, 1 - start), {}
    for name in m.free:
        if name in m.repeat:
            continue
        cell = np.digitize(prior[name], np.quantile(prior[name], np.linspace(0, 1, 21)[1:-1]))
        gains[name] = float(sum(max(part.mean(), 1 - part.mean()) * len(part) for part in (held[cell == i] for i in range(20)) if len(part)) / len(held))
    top = max(gains, key=gains.get, default=None)
    says = "No results to learn from. " + _given(model, f"your ranges alone put the chance that {m.claimed} at {_odds(start)}.")
    if top and gains[top] - sure > 0.02:
        says += f" Measure {label(top)} first. Knowing it would leave you {_odds(gains[top])} sure on average, instead of {_odds(sure)}."
    elif m.free:
        says += " Measuring any one quantity would hardly change that."
    return "inconclusive", says, [_EVEN], dict(before=start, sure=sure, sure_after_measuring=gains)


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


def _prepare(spec, m, job, nodes, drawn):
    """The reported results the code learns from, and the range of each quantity it uses."""
    data = _reported(spec.get("data"))
    for node in nodes:
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "data"
                and isinstance(node.slice, ast.Constant) and node.slice.value not in data):
            raise ValueError(f"Line {node.lineno}: data has no {node.slice.value}, only {', '.join(data)}")
    return job | dict(data=data, ranges={name: [row["low"], row["high"]] for name, row in drawn.items()})


def _learn(job):
    """Learn the unknowns from the reported results, and draw what was not seen yet from what they leave."""
    import builtins
    import logging
    import arviz as az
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
    with model:
        again = pm.sample_posterior_predictive(trace, var_names=["the result", *names], **quiet).posterior_predictive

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
    return dict(before=before.tolist(), after=after.ravel().tolist(), r_hat=float(az.rhat(after)), effective_draws=float(az.ess(after)),
                odd=odd, learned=learned)


def _read(model, m, job, got):
    """What learning from the results shows, as the small model would say it."""
    before, after = (np.array(got[key], float) for key in ("before", "after"))
    if not np.isfinite(after).all():
        raise ValueError(f"{m.result} was no number in {int((~np.isfinite(after)).sum()):,} of {len(after):,} draws. Use narrower starting guesses")
    chance = _chance(m, after)
    held, average = float(m.holds(after).mean()), float(after.mean())
    low, high = map(float, np.quantile(after, [0.025, 0.975]))
    start = float(m.holds(before[np.isfinite(before)]).mean())
    effective = got["effective_draws"] if math.isfinite(got["effective_draws"]) else 0
    odd = {name: [fact for fact, tail in zip(_FACTS, tails) if tail < 0.005] for name, tails in got["odd"].items()}
    odd = {name: facts for name, facts in odd.items() if facts}
    details = dict(before=start, after=held, average=average, range=[low, high], learned=got["learned"], r_hat=got["r_hat"],
                   effective_draws=round(effective), unlike_the_results=odd)
    if not (got["r_hat"] < 1.02 and effective > 200):
        return "inconclusive", "Learning from your results did not settle, so its odds are left out.", details, None, chance
    if chance:
        says = _given(model, f"learning from your results, {label(m.result)} comes out at {show(average, 3)}{m.suffix}.")
        status = _settled_chance(m, after, [], effective)
    else:
        says = _given(model, f"learning from your results, the chance that {m.claimed} is {_odds(held)}, from {_odds(start)} before them. ") + (
            f"{sentence(label(m.result))} averages {coarse(average, high - low)}{m.suffix}, with a 95% chance that it is between "
            f"{between(low, high)}{m.suffix}." if low < high else f"{sentence(label(m.result))} is {show(average)}{m.suffix}.")
        status = _verdict(held)
    learned = [f"{label(name)} at {coarse(mean, last - first)} ({between(first, last, 'to')})"
               for name, (mean, first, last) in got["learned"].items() if first < last]
    if learned:
        says += f" The results put {', '.join(learned[:4])}."
    if odd:
        name, facts = next(iter(odd.items()))
        says += f" But results made this way seldom have the {' or '.join(facts[:2])} of {label(name)}, so this counts as undecided."
        status = "inconclusive"
    return status, says, details, after, chance


CARD = Card(
    name="pymc", kind="uncertainty", order=4, library="PyMC", asks="What do my results really show?",
    always="Always updates the odds from your results, or says what to measure first.", cannot="Can't learn without results.",
    model=pymc, run=_binding,
    code=Code(
        format=FORMAT, also="Can also learn a trend, or how much groups differ, from your results.",
        guide='Write code beside the model for it when the reported results hold a trend, or groups that differ, so the size of '
              'it can be learned and need not be guessed. Send it in the same claim as "fuller":{"pymc":{"code":"...","data":{...}}}.',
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
