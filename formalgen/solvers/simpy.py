"""SimPy plays the model out 1,000 times with the uncertain quantities varying. Code beside the model plays out steps
that feed each other, such as a queue, a stock or rivals' prices."""

import ast
import math

import numpy as np

from ..fuller_model import _chance, _settled_chance
from ..fuller_run import STEPS, Stopped, _LISTS, _MATHS, _PYTHON, _compiled, _counter, compare
from ..small_model import DRAWS, SEED, between, coarse, label, show
from ..solver_minimums import RUNS, _EVEN, _given, _listed, _odds, _share, _solver, _steer, _verdict
from . import Card, Code


@_solver("simulation")
def simpy(engine, model):
    """Play the model out 1,000 times with the uncertain quantities varying."""
    m, rng = model.decided(), np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)
    fixed = {name: np.asarray(m.draws[name])[chosen] if name in m.free else row["low"] for name, row in m.quantities.items()}
    seen = {name: np.repeat(fixed[name][:, None], m.occasions, 1) for name in m.repeat}
    fresh = {name: rng.uniform(m.quantities[name]["low"], m.quantities[name]["high"], (RUNS, m.occasions)) for name in m.repeat}

    def play(env, run):
        """What nobody knows stays the same all through a run. What differs each time is drawn again."""
        for occasion in range(m.occasions):
            if occasion:
                for name in m.repeat:
                    seen[name][run, occasion] = fresh[name][run, occasion]
            yield env.timeout(1)

    for run in range(RUNS):
        env = engine.Environment()
        env.process(play(env, run))
        env.run()

    def averaged(moved={}):
        each = np.broadcast_to(m.at({name: value[:, None] if name in m.free else value for name, value in (fixed | moved).items()} | seen),
                               (RUNS, m.occasions))
        count = np.isfinite(each).sum(axis=1)
        return np.where(count > 0, np.nansum(each, axis=1) / np.maximum(count, 1), np.nan)

    results = averaged()
    held = m.holds(results)
    share, average = float(held.mean()), float(np.nanmean(results))
    low, middle, high = map(float, np.quantile(results, [0.05, 0.5, 0.95]))
    # Compare the runs where one unknown was low, in the middle and high. Over many occasions what differs each time has no one value.
    thirds = {name: [float(part.mean()) for part in np.array_split(held[np.argsort(fixed[name], kind="stable")], 3)]
              for name in m.free if m.occasions == 1 or name not in m.repeat}
    apart = {name: float(np.ptp(shares)) for name, shares in thirds.items()}
    top = max(apart, key=apart.get, default=None)
    says = _given(model, f"in {int(held.sum()):,} of {RUNS:,} runs {m.claimed}.")
    if low < high:
        says += f" The runs average {coarse(average, high - low)}{m.suffix}, and nine in ten gave {between(low, high, 'to')}{m.suffix}."
    # Chance alone rarely moves a third of the runs by 15 points, or puts two unknowns that far apart.
    if top and apart[top] > 0.15:
        tied = sorted((name for name in apart if apart[top] - apart[name] < 0.15), key=apart.get, reverse=True)
        at_low, between_them, at_high = map(_odds, thirds[top])
        says += (f" It hinges {'about equally ' if len(tied) > 1 else ''}on {_listed(tied)}. It holds in {at_low} of runs when {label(top)} is low, "
                 f"{between_them} when it is in the middle and {at_high} when it is high.")
    elif top:
        says += " Whether any one unknown is low or high makes little difference to that."
    more, odds = _steer(model, share, lambda moved: _share(m, averaged(moved)))
    limits = [_EVEN if not m.data else "Every value inside a range counts as equally likely before the results.",
              "The runs follow the stated formula. They cannot show that it matches real life."]
    return _verdict(share), says + more, limits, dict(share=share, average=average, spread=[low, middle, high], thirds=thirds) | odds


# Code beside the model. Every run of it is played out in a process of its own.
EVENT = 10  # A SimPy event counts as ten steps, which is about what it costs.
_RESOURCES = {"Container", "Interrupt", "PreemptiveResource", "PriorityResource", "Resource", "Store"}
FORMAT = (
    '{"code":"...","quantities":{...}}. code is SimPy that plays out one run and ends by setting the result of the model. Milfoil '
    'plays it 1,000 times. The quantities of the model are ready, so use them by name. Each run draws one value for each from its '
    'range and keeps it, because an average nobody knows is still the same for every customer. Customers then differ by luck, so '
    'write exponential(minutes_to_serve) and never uniform(1, 2). A quantity with each_time has no single value in a run, so draw it '
    'where it is used, as in sold = uniform(4, 7). quantities adds unknowns the formula left out, in the same '
    'format. Ready are env, with env.process(...), yield env.timeout(...), env.now and env.run(until=...), and Resource(env, 2), '
    'PriorityResource, PreemptiveResource, Container and Store as in SimPy. Luck comes from exponential(mean), normal(mean, sd), '
    'lognormal(mean, sd), uniform(low, high), gamma(shape, scale), poisson(mean), binomial(n, p), chance(p), which is true or '
    'false, and choice(list). Functions, loops, if, lists, dicts, min, max, sum, round, mean, sqrt, exp and log work as in Python. '
    'For steps of one length, such as years, a plain loop without env will do. Leave out imports, classes, lambda, f-strings, print '
    'and seeds. If the result is a chance, set it to 1 in a run where it happens and to 0 where it does not. One run may take '
    '200,000 steps, and an event counts as ten. For example:\n'
    'desks = Resource(env, 2)\nwaits = []\ndef visitor():\n    came = env.now\n    with desks.request() as turn:\n        yield turn\n'
    '        waits.append(env.now - came)\n        yield env.timeout(exponential(minutes_per_visitor))\ndef door():\n    while True:\n'
    '        yield env.timeout(exponential(minutes_between_visitors))\n        env.process(visitor())\nenv.process(door())\n'
    'env.run(until=480)\naverage_wait = mean(waits)')


def _prepare(spec, m, job, nodes, drawn):
    """What each run of the code starts from."""
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)  # The small model's own runs, so that only the steps differ.
    return job | dict(runs=RUNS, drawn={
        name: (np.asarray(m.draws[name])[chosen] if name in m.free else rng.uniform(row["low"], row["high"], RUNS)).tolist()
        for name, row in drawn.items()})


def _mean(values):
    """An average. A run in which nothing happened has none."""
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _luck(r):
    """Random draws, all from one run's own generator."""
    return dict(
        exponential=lambda mean: float(r.exponential(mean)), uniform=lambda low, high: float(r.uniform(low, high)),
        normal=lambda mean, sd: float(r.normal(mean, sd)), lognormal=lambda mean, sd: float(r.lognormal(mean, sd)),
        gamma=lambda shape, scale: float(r.gamma(shape, scale)), poisson=lambda mean: int(r.poisson(mean)),
        binomial=lambda n, p: int(r.binomial(n, p)), chance=lambda p: bool(r.random() < p), choice=lambda items: items[int(r.integers(len(items)))])


def _play(job):
    """Play the code out once for each set of drawn values."""
    import builtins
    import simpy

    class World(simpy.Environment):
        def step(self):
            step(EVENT)
            super().step()

    code, results = _compiled(job), []
    ready = {name: getattr(module, name) for module, names in ((builtins, _PYTHON), (math, _MATHS - {"mean"}), (simpy, _RESOURCES)) for name in names}
    for run, seed in enumerate(np.random.SeedSequence(SEED).spawn(job["runs"])):
        step = _counter()
        space = {"__builtins__": {}, "_step": step, "_compare": compare, "mean": _mean, "env": World()} | ready | _luck(np.random.default_rng(seed))
        space |= job["fixed"] | {name: values[run] for name, values in job["drawn"].items()}
        try:
            exec(code, space)
        except Stopped:
            return dict(error=f"Stopped after {STEPS:,} steps in run {run + 1:,}. Cover less time, or look for a loop that never waits or ends")
        value = space.get(job["result"])
        if type(value) not in (int, float, bool):
            return dict(error=f"{job['result']} must end as one number, set outside any function")
        results.append(float(value) if math.isfinite(value) else None)
    return dict(results=results)


def _read(model, m, job, got):
    """What the runs of the code show, as the small model would say it."""
    results = np.array([math.nan if result is None else result for result in got["results"]])
    known = np.isfinite(results)
    results, runs = results[known], int(known.sum())
    if runs < RUNS / 2:
        raise ValueError(f"{m.result} was no number in {RUNS - runs:,} of {RUNS:,} runs, as when an average has nothing in it")
    chance, held = _chance(m, results), m.holds(results)
    counted = results > 0 if chance else held
    share, average = float(counted.mean()), float(results.mean())
    low, middle, high = map(float, np.quantile(results, [0.05, 0.5, 0.95]))
    order = {name: np.argsort(np.array(values)[known], kind="stable") for name, values in job["drawn"].items()}
    thirds = {name: [float(part.mean()) for part in np.array_split(counted[rows], 3)] for name, rows in order.items()}
    if chance:
        says = _given(model, f"played out step by step, {int(counted.sum()):,} of {runs:,} runs end in a yes, "
                             f"which puts {label(m.result)} at {show(average, 3)}{m.suffix}.")
        whole = results.max() or 1.0
        status = _settled_chance(m, results, [whole * part for parts in thirds.values() for part in parts])
    else:
        says = _given(model, f"played out step by step, {m.claimed} in {int(held.sum()):,} of {runs:,} runs.")
        says += (f" The runs average {coarse(average, high - low)}{m.suffix}, and nine in ten gave {between(low, high, 'to')}{m.suffix}." if low < high
                 else f" {'Every' if results.min() == results.max() else 'Nearly every'} run gives {show(middle)}{m.suffix}.")
        status = _verdict(share)
    # Chance alone rarely moves a third of the runs by 15 points, or puts two unknowns that far apart.
    apart = {name: float(np.ptp(parts)) for name, parts in thirds.items()}
    top = max(apart, key=apart.get, default=None)
    if top and apart[top] > 0.15:
        tied = sorted((name for name in apart if apart[top] - apart[name] < 0.15), key=apart.get, reverse=True)
        at_low, between_them, at_high = map(_odds, thirds[top])
        says += (f" It hinges {'about equally ' if len(tied) > 1 else ''}on {_listed(tied)}. {'The answer is yes' if chance else 'It holds'} in {at_low} "
                 f"of runs when {label(top)} is low, {between_them} when it is in the middle and {at_high} when it is high.")
    return status, says, dict(share=share, average=average, spread=[low, middle, high], thirds=thirds), results, chance


def _idle(m, details):
    """The unknowns that only the formula used."""
    idle = [name for name in m.free if name not in details["thirds"] and name not in m.repeat]
    return f" Only the formula uses {_listed(idle)}." if idle else ""


CARD = Card(
    name="simpy", kind="simulation", order=5, library="SimPy", asks="How does it play out?",
    always="Always plays it out 1,000 times with the key uncertainties varying, and shows what the answer hinges on.",
    cannot="Can't show that its rules match real life.", model=simpy,
    code=Code(
        format=FORMAT, also="Can also play out steps that feed each other, such as a queue, stock or rivals' prices.",
        guide='Write code beside the model for it when one step feeds the next: a queue, a stock, rivals answering each other, '
              'a rule with an "if". Send it in the same claim as "fuller":{"simpy":{"code":"..."}}.',
        words=frozenset(_PYTHON | _MATHS | _RESOURCES | {"binomial", "chance", "choice", "env", "exponential", "gamma", "lognormal",
                                                          "normal", "poisson", "uniform"}),
        parts=frozenset(_LISTS | {"all_of", "any_of", "capacity", "cause", "event", "interrupt", "is_alive", "level", "now", "process",
                                  "processed", "put", "queue", "release", "request", "run", "succeed", "timeout", "triggered", "users",
                                  "value"}),
        keys=frozenset({"capacity", "default", "init", "preempt", "priority", "reverse", "start", "until"}),
        prepare=_prepare, work=_play, read=_read,
        limits=("Every value inside a range counts as equally likely.",
                "The runs follow the steps in the code. They cannot show that these match real life."),
        nodes=(ast.With, ast.withitem, ast.Yield, ast.YieldFrom, ast.BitOr, ast.BitAnd, ast.Try, ast.ExceptHandler),
        catches=frozenset({"Interrupt"}), odds=("share",), remark=_idle),
    packages=("simpy",))
