"""A fuller model of a question: SimPy or PyMC code, written by an agent, for what one formula cannot hold.

The code works out the same result as the small model and runs in a process of its own. Its answer comes first.
When the small model does not allow that answer, the two are shown as undecided until one of them is corrected.
"""

import ast
from dataclasses import replace
from functools import cache
import json
import math
import os
from pathlib import Path
import signal
import site
import subprocess
import sys
import tempfile

import numpy as np

from .fuller_run import check
from .small_model import DRAWS, SEED, Model, _name, _object, _quantity, between, coarse, label, sentence, show
from .solver_minimums import RUNS, _given, _listed, _odds, _steered, _tidied, _verdict


# Reaching either limit is an error, so it never changes an answer.
SECONDS, MEMORY = 240, 3 << 30
FORMAT = {
    "simpy": (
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
        'env.run(until=480)\naverage_wait = mean(waits)'),
    "pymc": (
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
        'Normal("minutes", route[data["route"]], swing, observed=data["minutes"])\nminutes_tomorrow = Normal("tomorrow", route[1], swing)'),
}
_FACTS = ("average", "spread", "lowest value", "highest value", "trend")


def _extra(spec, m):
    """What the code needs beside the small model's quantities, in the same format."""
    rows, extra = spec.get("quantities", {}), {}
    if not isinstance(rows, dict) or len(rows) > 12:
        raise ValueError("Add up to 12 quantities to the code")
    for name in sorted(rows):  # A file that sorts its keys must repeat the same draws.
        row = _quantity(_name(name), _object(rows[name], name, ("low", "high"), ("unit", "best")))
        known = m.quantities.get(name)
        if name == m.result or known and (known["low"], known["high"]) != (row["low"], row["high"]):
            raise ValueError(f"{name} is already in the model. Leave it out of the code's quantities")
        if not known:
            extra[name] = row
    return extra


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


def _job(solver, spec, m):
    """Check the code against the small model and write down what its process needs. Nothing runs yet."""
    _object(spec, f"fuller.{solver}", ("code",), ("quantities", "data") if solver == "pymc" else ("quantities",))
    quantities = m.quantities | _extra(spec, m)
    nodes = list(ast.walk(check(spec["code"], solver, quantities, m.result)))
    names = [node for node in nodes if isinstance(node, ast.Name)]
    read, given = ({node.id for node in names if isinstance(node.ctx, kind)} for kind in (ast.Load, ast.Store))
    for name, row in quantities.items():
        if row["each_time"] and name in read - given:
            raise ValueError(f"{name} differs each time, but a quantity keeps one value through the code. Draw it where it is used")
    used = {name: row for name, row in quantities.items() if name in read and not row["each_time"]}
    fixed = {name: row["low"] for name, row in used.items() if row["low"] == row["high"]}
    job = dict(solver=solver, code=spec["code"], known=list(quantities), result=m.result, fixed=fixed)
    if solver == "pymc":
        data = _reported(spec.get("data"))
        for node in nodes:
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "data"
                    and isinstance(node.slice, ast.Constant) and node.slice.value not in data):
                raise ValueError(f"Line {node.lineno}: data has no {node.slice.value}, only {', '.join(data)}")
        return job | dict(data=data, ranges={name: [row["low"], row["high"]] for name, row in used.items() if name not in fixed})
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)  # The small model's own runs, so that only the steps differ.
    return job | dict(runs=RUNS, drawn={
        name: (np.asarray(m.draws[name])[chosen] if name in m.free else rng.uniform(row["low"], row["high"], RUNS)).tolist()
        for name, row in used.items() if name not in fixed})


def describe(fuller, m):
    """Check every solver's code. Give what it adds to the small model: quantities, and the results it learns from."""
    extra, notes = {}, []
    for solver, spec in fuller.items():
        _job(solver, spec, m)
        extra |= _extra(spec, m)
        for name, values in spec.get("data", {}).items():
            flat = np.ravel(values).tolist()
            shown = ", ".join(map(show, flat)) if len(flat) <= 12 else f"{len(flat):,} values from {show(min(flat))} to {show(max(flat))}"
            notes.append(f"Reported {label(name)}: {shown}")
    return extra, notes


@cache
def _compiled():
    """One folder for compiled models, shared by the code this process starts and gone when it ends."""
    return tempfile.TemporaryDirectory(prefix="milfoil-")


def _memory(pid):
    """What a process holds now, in bytes."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(shown or 0) * 1024


def _isolated(job):
    """Run a job in a process of its own, with none of this one's settings, keys or files."""
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        # A repeat uses models compiled earlier. Fast maths would round those differently, so it stays off.
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTENSOR_FLAGS=f"base_compiledir={_compiled().name},numba__fastmath=False,openmp=False")
        process = subprocess.Popen([sys.executable, "-B", "-P", str(Path(__file__).with_name("fuller_run.py"))], cwd=box, env=env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        given, heavy = json.dumps(job | dict(seconds=SECONDS)), False
        try:
            while True:
                try:
                    out, problem = process.communicate(given, timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    given, heavy = None, heavy or _memory(process.pid) > MEMORY
                    if heavy:
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if heavy:
        raise ValueError(f"The code needed more than {MEMORY >> 30} GB of memory. Keep fewer or shorter lists")
    if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        raise ValueError(f"The code was stopped after {SECONDS} seconds of computing. Cover less time, or learn fewer unknowns")
    if process.returncode:
        raise ValueError(f"The code could not run. {problem.strip()[-300:]}")
    got = json.loads(out)
    if "error" in got:
        raise ValueError(got["error"])
    return got


def _chance(m, results):
    """Whether each run only says yes or no, so that the average is the chance the claim is about."""
    whole = 100.0 if m.unit in ("%", "percent") else 1.0
    return 0 < m.limit < whole and set(np.unique(results)) <= {0.0, whole}


def _luck(results, count=None):
    """How far luck alone could move an average or middle of this many results."""
    return 3 * 1.25 * float(results.std()) / math.sqrt(max(1, count or len(results)))


def _settled_chance(m, results, parts, count=None):
    """The verdict on a chance. It must hold on average, clear of luck, and in every part of the runs."""
    average = float(results.mean())
    if abs(average - m.limit) <= _luck(results, count):
        return "inconclusive"
    held = [bool(m.holds(part)) for part in (average, *parts)]
    return "supported" if all(held) else "inconclusive" if any(held) else "counterexample"


def _allowed(m, results, chance):
    """What the small model allows, and whether the code's typical result lies outside it."""
    small = m.average(m.draws, np.random.default_rng(SEED)) if m.occasions > 1 else np.broadcast_to(m.at(m.draws), DRAWS)
    low, high = map(float, np.nanquantile(small, [0.025, 0.975]))
    typical = float(results.mean() if chance else np.median(results))
    slack = _luck(results) + 0.01 * m.scale
    outside = not low - slack <= typical <= high + slack
    if outside and low == high and not chance:  # A small model without any range is one number. The code's own range need only include it.
        first, last = np.quantile(results, [0.025, 0.975])
        outside = not first - slack <= low <= last + slack
    return dict(allowed=[low, high], typical=typical, outside=bool(outside)), float(np.nanmean(small))


def _simpy(model, m, job, got):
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


def _pymc(model, m, job, got):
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


def work_out(solver, claim):
    """Run the code for a solver and read its answer."""
    model = Model(claim.parameters["model"])
    m = model.decided()
    job = _job(solver, claim.parameters["fuller"][solver], m)
    try:
        return model, m, *dict(simpy=_simpy, pymc=_pymc)[solver](model, m, job, _isolated(job))
    except ValueError as error:
        raise ValueError(f"The {solver} code failed. {str(error).rstrip('.')}. Correct it, or leave it out if it failed before") from None


def beside(small, found):
    """Put what the code found before what the small model found."""
    solver, (model, m, status, says, details, results, chance) = small.solver, found
    alone = small.details.get("share", small.details.get("after", small.details.get("before")))
    if results is not None:
        compared, average = _allowed(m, results, chance)
        details |= compared
        says += f" The formula alone gives {show(average, 3) + m.suffix if chance else _odds(alone)}"
        if compared["outside"]:
            low, high = compared["allowed"]
            says += f", from {between(low, high, 'to') if low < high else show(low)}{m.suffix}. The two disagree, so this counts as undecided"
            status = "inconclusive"
        says += "."
        if solver == "simpy" and (idle := [name for name in m.free if name not in details["thirds"] and name not in m.repeat]):
            says += f" Only the formula uses {_listed(idle)}."
        if "choices" in small.details and not compared["outside"]:
            says += " " + _steered(model, small.details["choices"], "By the formula")
    limits = ("Every value inside a range counts as equally likely.",
              "The runs follow the steps in the code. They cannot show that these match real life.") if solver == "simpy" else (
              "The answer rests on the rules and starting guesses in the code.",)
    return replace(small, status=status, details=dict(says=says, **_tidied(details), small=dict(status=small.status, **small.details)),
                   limitations=limits)
