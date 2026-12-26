"""SimPy plays out who does what, in what order and what waits for what, person by person, 1,000 times with the uncertain
quantities varying. The steps beside the model say it in a strict shape that is parsed and never evaluated, so they run
on every desk. Code beside the model, where code runs, plays out what the steps cannot say, such as a stock or rivals'
prices. Without either, SimPy only draws the formula, and says so."""

import ast
import math

import numpy as np

from ..fuller_model import _chance, _settled_chance
from ..fuller_run import STEPS, Stopped, _LISTS, _MATHS, _PYTHON, _compiled, _counter, compare
from ..small_model import DRAWS, SEED, between, coarse, label, show
from ..solver_minimums import RUNS, _EVEN, _given, _listed, _odds, _share, _solver, _steer, _verdict
from . import Card, Code, Hollow, Plain, _simpy_steps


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
    says = "With no steps to play out, these are draws of the formula. " + _given(model, f"in {int(held.sum()):,} of {RUNS:,} runs {m.claimed}.")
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
    shows = dict(kind="formula", runs=[_digits(m, value) if np.isfinite(value) else None for value in results], claim=_simpy_steps.claim(m))
    return _verdict(share), says + more, limits, dict(share=share, average=average, spread=[low, middle, high], thirds=thirds, shows=shows) | odds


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
    """What each run of the code or the steps starts from."""
    if "steps" in job:
        _simpy_steps.matches(_simpy_steps.parse(job["steps"], job["known"]), m)
    rng = np.random.default_rng(SEED + 1)
    chosen = rng.choice(DRAWS, RUNS, replace=False)  # The small model's own runs, so that only the steps differ.
    return job | dict(runs=RUNS, drawn={
        name: (np.asarray(m.draws[name])[chosen] if name in m.free else rng.uniform(row["low"], row["high"], RUNS)).tolist()
        for name, row in drawn.items()}, best={name: row["best"] for name, row in drawn.items()},
        ranges={name: [row["low"], row["high"]] for name, row in drawn.items()}, claim=[m.op, m.limit], scale=m.scale,
        whole=100.0 if m.given_unit in ("%", "percent") else 1.0)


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


def _logged(kind, places, env):
    """A place in SimPy that notes when each request came, was granted and let go, or left the line without a place. Each
    place it makes notes its own rows, and adds them to places. Nothing it notes changes the run."""
    def gone(request):  # It left the line without a place: by the end of its with block, or taken out of the queue.
        row = getattr(request, "noted", None)
        if row is not None and row[2] is None and not request.triggered:
            row[2] = env.now

    def back(request):  # It is in the line again, as when the line is put in another order.
        row = getattr(request, "noted", None)
        if row is not None and row[1] is None:
            row[2] = None

    class Line(kind.PutQueue):
        """The queue, which code may change as a list. A request it lets go without a place has left the line then."""
        def pop(self, *at):
            request = super().pop(*at)
            gone(request)
            return request

        def remove(self, request):
            super().remove(request)
            gone(request)

        def clear(self):
            out = list(self)
            super().clear()
            for request in out:
                gone(request)

        def __delitem__(self, at):
            out = self[at] if isinstance(at, slice) else [self[at]]
            super().__delitem__(at)
            for request in out:
                gone(request)

        def __setitem__(self, at, value):
            out, value = (self[at], list(value)) if isinstance(at, slice) else ([self[at]], value)
            super().__setitem__(at, value)
            for request in out:
                gone(request)
            for request in value if isinstance(at, slice) else [value]:
                back(request)

        def __imul__(self, times):
            out = list(self) if times < 1 else []
            super().__imul__(times)
            for request in out:
                gone(request)
            return self

        def append(self, request):
            super().append(request)
            back(request)

        def insert(self, at, request):
            super().insert(at, request)
            back(request)

        def extend(self, more):
            more = list(more)
            super().extend(more)
            for request in more:
                back(request)

        def __iadd__(self, more):
            self.extend(more)
            return self

    class Logged(kind):
        PutQueue = Line

        def __init__(self, *args, **kwargs):
            self.noted = []
            places.append(self.noted)
            super().__init__(*args, **kwargs)

        def request(self, *args, **kwargs):
            event = super().request(*args, **kwargs)
            event.noted = row = [env.now, None, None]
            self.noted.append(row)
            event.callbacks.append(lambda _: row.__setitem__(1, env.now))
            return event

        def release(self, request):
            row = getattr(request, "noted", None)
            if row is not None and row[2] is None:
                row[2] = env.now
            return super().release(request)
    Logged.__name__ = Logged.__qualname__ = kind.__name__
    return Logged


def _waited(row, end):
    """When a wait for a place ended: when it was granted, when they gave up and left, or else at the end of the run."""
    asked, granted, left = row
    return granted if granted is not None else left if left is not None else end


def _holds(job, value):
    """The small model's own test of the claim, for a process that has no model."""
    (op, limit), scale = job["claim"], job["scale"]
    if abs(value - limit) <= 1e-9 * scale:
        return op in ("<=", ">=")
    return {"<": value < limit, "<=": value <= limit, ">": value > limit, ">=": value >= limit}[op]


def _play(job):
    """Play the code, or the steps, out once for each set of drawn values."""
    if "steps" in job:
        return _simpy_steps.work(job)
    import builtins
    import simpy

    class World(simpy.Environment):
        def step(self):
            step(EVENT)
            super().step()

    code, results, logs, ends = _compiled(job), [], [], []
    ready = {name: getattr(module, name) for module, names in ((builtins, _PYTHON), (math, _MATHS - {"mean"}), (simpy, _RESOURCES)) for name in names}
    for run, seed in enumerate(np.random.SeedSequence(SEED).spawn(job["runs"])):
        step, env, places = _counter(), World(), []
        kinds = {name: _logged(getattr(simpy, name), places, env) for name in ("Resource", "PriorityResource", "PreemptiveResource")}
        space = {"__builtins__": {}, "_step": step, "_compare": compare, "mean": _mean, "env": env} | ready | kinds | _luck(np.random.default_rng(seed))
        space |= job["fixed"] | {name: values[run] for name, values in job["drawn"].items()}
        try:
            exec(code, space)
        except Stopped:
            return dict(error=f"Stopped after {STEPS:,} steps in run {run + 1:,}. Cover less time, or look for a loop that never waits or ends")
        value = space.get(job["result"])
        if type(value) not in (int, float, bool):
            return dict(error=f"{job['result']} must end as one number, set outside any function")
        results.append(float(value) if math.isfinite(value) else None)
        # As they stand when the run ends, place by place. Python closes the with block of one still waiting later, at no
        # set time, and that takes their request out of the line.
        logs.append([[list(row) for row in rows] for rows in places])
        ends.append(env.now)
    return dict(results=results) | _record(job, results, logs, ends)


def _record(job, results, logs, ends):
    """What the code's runs hand over beside their results: an ordinary run, the biggest miss and how its line formed, and how
    many waited for a place at each eighth of a run, for the early sign. Only code that asks SimPy for places has these. Each
    run's log holds the rows of each place it made."""
    if "claim" not in job or not any(rows for places in logs for rows in places):
        return {}
    known = [run for run, value in enumerate(results) if value is not None]
    if not known:
        return {}
    length = float(np.median([ends[run] for run in known])) or 1.0
    marks = [length * j / 8 for j in range(1, 8)]
    # Who is waiting at each mark, at any place: those who asked by then and were neither granted a place nor gone.
    signs = [[sum(1 for rows in places for row in rows if row[0] <= mark < _waited(row, math.inf)) for mark in marks] for places in logs]
    order = sorted(known, key=lambda run: results[run])
    ordinary = order[(len(order) - 1) // 2]
    failing = [run for run in known if not _holds(job, results[run])]
    worse = (lambda run: results[run]) if job["claim"][0] in ("<", "<=") else (lambda run: -results[run])
    worst = max(failing or known, key=worse)
    return dict(signs=signs, marks=marks, ordinary=ordinary, worst=worst,
                lines={str(run): _kept(logs[run]) for run in (ordinary, worst)}, ends=[ends[ordinary], ends[worst]])


def _kept(places, most=4000):
    """A run's rows, place by place, the first most of them in all."""
    kept = []
    for rows in places:
        kept.append([[a, g, r] for a, g, r in rows[:most - sum(map(len, kept))]])
    return kept


def _read(model, m, job, got):
    """What the runs of the code show, as the small model would say it."""
    if "steps" in job:
        return _simpy_steps.read(model, m, job, got)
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
    told, shows = _told(m, got, results, known, chance)
    return status, says + told, dict(share=share, average=average, spread=[low, middle, high], thirds=thirds, shows=shows), results, chance


def _digits(m, value):
    """A run's result in as few digits as keep the claim's verdict on it, from 4, as text, which the rounding of details
    leaves exact. One rounded onto or past the limit would be marked on the page the other way from the sentence."""
    return next(repr(float(f"{value:.{n}g}")) for n in range(4, 18) if bool(m.holds(float(f"{value:.{n}g}"))) == bool(m.holds(value)))


def _longer(m, results, signs):
    """Whether the runs that miss the claim had more waiting than those that hold it: more waiting at the marks, all told, by
    more than three errors of luck. Code does not say what its result measures, so only its runs can show which way it
    misses."""
    results = np.array([math.nan if value is None else value for value in results])
    known = np.isfinite(results)
    waiting, wrong = np.asarray(signs, float)[known].sum(axis=1), ~m.holds(results[known])
    miss, hold = waiting[wrong], waiting[~wrong]
    if min(len(miss), len(hold)) < 2:
        return False
    return bool(miss.mean() - hold.mean() > 3 * math.sqrt(miss.var(ddof=1) / len(miss) + hold.var(ddof=1) / len(hold)))


def _told(m, got, results, known, chance):
    """The code's ordinary run, its biggest miss and how that one's line formed, and the early sign, where the code asked SimPy
    for places. Said as how unusual each is, never why."""
    shows = dict(kind="code", runs=[None if value is None else _digits(m, value) for value in got["results"]], claim=_simpy_steps.claim(m))
    if "lines" not in got or chance:
        return "", shows
    ordinary, worst = got["ordinary"], got["worst"]
    value = lambda run: got["results"][run]
    said = (f" An ordinary run gives {m.reading(value(ordinary))}; the biggest miss gives {m.reading(value(worst))}." if not m.holds(value(worst)) else
            f" An ordinary run gives {m.reading(value(ordinary))}, and even the closest call {m.reading(value(worst))}.")
    # Code does not say what its result measures. Only where its runs show that those which miss had more waiting is the
    # line behind the biggest miss told, and the lack of an early sign said: the levels of waiting are weighed at or past a
    # level, which cannot show runs that miss with less.
    long = _longer(m, got["results"], got["signs"])
    # A wait ends when a place is granted, or when they give up and leave, and only for those still waiting at the end of
    # the run when it ends. The line goes back as far as everyone before at the same place had to wait.
    places = [sorted(rows, key=lambda row: row[0]) for rows in got["lines"][str(worst)]]
    waits = [(_waited(row, got["ends"][1]) - row[0], p, k) for p, rows in enumerate(places) for k, row in enumerate(rows)]
    longest, p, k = max(waits, default=(0.0, None, None))
    if long and k is not None and longest > 0:
        rows, first = places[p], k
        while first > 0 and _waited(rows[first - 1], got["ends"][1]) > rows[first - 1][0]:
            first -= 1
        start, end, asked = rows[first][0], rows[k][0], k - first + 1
        usual = len(rows) / got["ends"][1] * (end - start) if got["ends"][1] else 0
        said += f" Its longest wait, {show(longest, 3)}, came at the end of a line that formed at {show(start, 3)} on its clock"
        said += f": {asked:,} asked for a place in that stretch, where {show(usual, 2)} is usual." if usual and asked > 1.2 * usual else "."
    hint, early = _simpy_steps.sign(m, np.array([math.nan if v is None else v for v in got["results"]]), got["signs"], got["marks"],
                                    lambda mark: f"at {show(mark, 3)} on the clock", False, toward=long)
    shows |= dict(ordinary=ordinary, worst=worst, lines=got["lines"], sign=early, marks=got["marks"])
    return said + hint, shows


def _idle(m, details):
    """The unknowns that only the formula used."""
    idle = [name for name in m.free if name not in details["thirds"] and name not in m.repeat]
    return f" Only the formula uses {_listed(idle)}." if idle else ""


STEPS_FORMAT = (
    '{"steps":{"unit":"min","run":"day","come":{"who":"customers","every":"minutes_between","until":480},"steps":[{"name":"till",'
    '"takes":"seconds_at_till / 60","places":1,"uneven":0.6}],"measure":{"of":"wait","take":"average"}}}. Any number may be a '
    'formula over the model\'s quantities, written as in the model, and all the formulas together have up to 400 parts. unit is '
    'the unit of every time here: ms, s, min, h, day, week, month or year, or in full, such as minutes. run names one run, such '
    'as day, shift or year. come says how they arrive: {"together":8} when all 8 are there at the start, or every, the average '
    'time between one coming and the next, with until, the time after which nobody comes, or count, how many come. uneven is 0 '
    'for evenly spaced, 1 for at random, the default, and up to 2 for bunched. busier lists up to 6 stretches as [from, to, '
    'times as often]. who names them, such as customers. steps lists up to 6 steps in the order each goes through them. takes is '
    'the average time there. places is how many can be served at once there: 1 by default, which the answer then names, and 0 '
    'for room for everyone. uneven is 0 when it always takes the same, 1 by default, as uneven as pure chance, and up to 2. No '
    'one time or gap goes past 32 times its average. share is the share who go through that step, 1 by default. measure is the '
    'result of one run. of is wait, the time spent waiting for a place, at every step or at one named in at; time in, from '
    'coming to leaving; done, when each one leaves; or gap, the time between one coming and the next. take is average, longest, '
    'shortest, percentile with p from 0 to 100, or share over, share within, count over or count within with than. A share is in '
    'percent when the result is. A run may bring up to 3,000 and play 20,000 events, and all the runs together 4,000,000.')

GUIDE = (
    "It asks what happens, step by step, and what you would see on the way. Find out first who does what, in what order, what "
    "waits for what, and how uneven it all is: how many serve at once, how long each step takes and how much that varies, how "
    "they come and when it gets busier. A time that can be anything from A to B, such as 6 to 9 minutes, is takes (A+B)/2 "
    "with uneven 0.58*(B-A)/(B+A), here 7.5 and 0.12, so that each one has a time of their own in that spread. Send that as "
    "steps beside the model, in the same claim, as "
    '"fuller":{"simpy":{"steps":{...}}} in the format bindings.fuller gives, and let the steps use the model\'s quantities by '
    "name. The measure is the model's result for one run, in the same unit: the wait, the time or the share itself, never "
    "the chance of a yes, because SimPy gives the chance. Let the claim be what is hoped for, such as no wait over 10 "
    "minutes, so that a run which misses it went wrong: how often the bad thing happens is then the share that misses. The formula works out the same result and stays beside the steps "
    "as the one common check. If the two disagree, find "
    "out which is wrong and correct it, or tell the reader why they differ. Before sending, ask the doubter's question yourself: "
    "what does this run take for granted? The answer names it, and what you know better goes into the steps with its source. "
    "Go as deep as the step where bad runs part from good ones. It brings back an ordinary run, the biggest miss and how it began, and "
    "the early sign with its odds where one stands out, from 1,000 runs with the unknowns varying and up to 100 more at your best "
    "guess, each person with their own luck. Going through the motions is one step that restates the formula with nothing said "
    "about how uneven it is, or a measure that is not what the claim is about. Milfoil sends back a model with neither steps "
    "nor code, which SimPy would only draw: where the question has nothing that plays out, pause SimPy with SymPy or SciPy as "
    "its alternative. It says how unusual something is, never why.")


def _reads(steps, quantities):
    """The quantities the steps use. Parsing refuses anything outside their shape, and nothing in them is evaluated."""
    return sorted(_simpy_steps.used(_simpy_steps.parse(steps, quantities)))


def hollow(claim, asked):
    """A model with no steps or code beside it, which SimPy only draws. A formula solver works out the formula itself, and
    where the question has nothing that plays out, a pause may cite it."""
    parameters = claim.get("parameters") or {}
    fuller = parameters.get("fuller")
    if "model" not in parameters or isinstance(fuller, dict) and isinstance(fuller.get("simpy"), dict) and fuller["simpy"]:
        return None
    return Hollow("SimPy plays out steps, and with none beside the model it only draws the formula, which settles nothing "
                  "the formula does not. Send the steps beside the model, as \"fuller\":{\"simpy\":{\"steps\":{...}}} in "
                  "the format bindings.fuller gives: who comes, how often, which steps they go through and how many serve "
                  "at once. To work out the formula itself, choose SymPy or SciPy. Where the question has no steps to play "
                  "out, pause SimPy with one of them as its alternative.",
                  found="found no steps to play out in the claim it was sent")


CARD = Card(
    name="simpy", kind="simulation", order=5, library="SimPy", asks="How does it play out?",
    always=("With steps, it brings back an ordinary run, a bad one and how it began, and the early sign with its odds where one "
            "stands out."),
    cannot="Can't say why something is unusual.", model=simpy, guide=GUIDE,
    code=Code(
        format=FORMAT, also="Can also play out code for what steps cannot say, such as a stock or rivals' prices.",
        guide='Write code in place of the steps only for what they cannot say: a stock, rivals answering each other, a rule '
              'with an "if", people who give up and leave. Send it in the same claim as "fuller":{"simpy":{"code":"..."}}. '
              'Code that asks SimPy for places brings back an ordinary run, the biggest miss and how its line formed, and the early sign.',
        words=frozenset(_PYTHON | _MATHS | _RESOURCES | {"binomial", "chance", "choice", "env", "exponential", "gamma", "lognormal",
                                                          "normal", "poisson", "uniform"}),
        parts=frozenset(_LISTS | {"all_of", "any_of", "capacity", "cause", "event", "interrupt", "is_alive", "level", "now", "process",
                                  "processed", "put", "queue", "release", "request", "run", "succeed", "timeout", "triggered", "users",
                                  "value"}),
        keys=frozenset({"capacity", "default", "init", "preempt", "priority", "reverse", "start", "until"}),
        prepare=_prepare, work=_play, read=_read,
        limits=("Every value inside a range counts as equally likely.",
                "The runs follow the steps or the code as written. They cannot show that these match real life."),
        nodes=(ast.With, ast.withitem, ast.Yield, ast.YieldFrom, ast.BitOr, ast.BitAnd, ast.Try, ast.ExceptHandler),
        catches=frozenset({"Interrupt"}), odds=("share",), remark=_idle, plain=Plain(field="steps", format=STEPS_FORMAT, reads=_reads)),
    packages=("simpy",), hollow=hollow)
