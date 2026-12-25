"""Steps for SimPy: who comes, what they go through in order, what waits for what and how uneven it all is.

An agent writes the steps beside the small model. They are read against a strict shape and never evaluated: their numbers
are formulas of the model's quantities, read as the small model reads its own formula. SimPy plays every run in a process
of its own. Each person keeps their own luck: the gap before them and their time at each step, as multiples of the
average. The same luck and a short rule give every time again, and every run is checked against SimPy.
"""

import base64
from collections import deque
from heapq import heappop, heappush
import math

import numpy as np

from ..small_model import SEED, _NUMERIC, _number, _object, _text, evaluate, label, names, read as formula, size

GRAIN = 2048  # Luck is kept in steps of 1/2048 of the average, up to 32 times the average.
CHUNK = 256  # Luck is drawn for this many people at a time, so a person's luck never depends on how many came.
STEPS = 6
PARTS = 400  # Formula parts in all the steps together, so that the rule the page reads stays small.
PEOPLE = 3000  # In one run.
EVENTS = 20_000  # SimPy events in one run.
BUDGET = 4_000_000  # SimPy events in all the runs of one claim, at the best guess and across the ranges.
DAYS = 100  # Days at the best guess, at most, kept with each person's luck.
KEPT = 20_000  # Luck values kept for the page, at most: 53 KB as base64.
# So no legal steps make details.shows larger than about 90 KB: the luck 53 KB; the rule, PARTS parts of at most 53
# characters, 21 KB; the days, DAYS numbers, 2.4 KB; the quantities with their ranges, at most 24, 4 KB; and the names,
# the measure, the claim and the record of the biggest miss and the early sign, under 3 KB.
MEASURES = ("wait", "time in", "done", "gap")
TAKES = ("average", "longest", "shortest", "share over", "share within", "count over", "count within", "percentile")


def _expression(value, what, known):
    """A number, or a formula of the quantities. Nothing in it is executed."""
    if type(value) in (int, float):
        return ("num", _number(value, what))
    if isinstance(value, str):
        try:
            return formula(value, known)
        except ValueError as error:
            raise ValueError(f"{what}: {error}") from None
    raise ValueError(f"{what} must be a number or a formula of the quantities")


def parse(steps, known):
    """Read the steps against their shape. Give the plan, with each number as a tree to evaluate in every run."""
    if isinstance(steps, dict) and set(steps) == {"steps"} and isinstance(steps["steps"], dict):
        raise ValueError("The steps are written twice over. Send fuller.simpy.steps as one object with unit, come, steps and measure")
    _object(steps, "steps", ("unit", "come", "measure"), ("steps", "run"))
    unit = _text(steps["unit"], "steps unit")
    run = (_text(steps.get("run", "day"), "steps run") or "day").replace("_", " ")
    come = steps["come"]
    who = _text(come.get("who", "people"), "come who") if isinstance(come, dict) else "people"
    if isinstance(come, dict) and "together" in come:
        _object(come, "come", ("together",), ("who",))
        arrive = dict(together=_expression(come["together"], "come together", known))
    else:
        _object(come, "come", ("every",), ("until", "count", "uneven", "busier", "who"))
        if ("until" in come) == ("count" in come):
            raise ValueError("come needs until, the time when no one else comes, or count, how many come")
        arrive = dict(every=_expression(come["every"], "come every", known),
                      uneven=_expression(come.get("uneven", 1), "come uneven", known))
        arrive |= {key: _expression(come[key], f"come {key}", known) for key in ("until", "count") if key in come}
        busier = come.get("busier", [])
        if not isinstance(busier, list) or len(busier) > 6:
            raise ValueError("busier lists up to 6 stretches, each [from, to, times as often]")
        arrive["busier"] = []
        for stretch in busier:
            if not isinstance(stretch, list) or len(stretch) != 3:
                raise ValueError("Write each busier stretch as [from, to, times as often], such as [120, 180, 2]")
            arrive["busier"].append([_expression(part, f"busier {word}", known) for part, word in zip(stretch, ("from", "to", "times"))])
    rows = steps.get("steps", [])
    if not isinstance(rows, list) or len(rows) > STEPS:
        raise ValueError(f"steps lists up to {STEPS} steps, in the order people go through them")
    plan, seen = [], set()
    for row in rows:
        _object(row, "A step", ("name", "takes"), ("places", "uneven", "share"))
        name = _text(row["name"], "A step name").replace("_", " ")
        if not name or name in seen:
            raise ValueError("Give each step a name of its own")
        seen.add(name)
        plan.append(dict(name=name, takes=_expression(row["takes"], f"{name} takes", known),
                         places=_expression(row.get("places", 1), f"{name} places", known),
                         uneven=_expression(row.get("uneven", 1), f"{name} uneven", known),
                         **({"share": _expression(row["share"], f"{name} share", known)} if "share" in row else {})))
    measure = steps["measure"]
    _object(measure, "measure", ("of", "take"), ("than", "p", "at"))
    of, take = measure["of"], measure["take"]
    if of not in MEASURES or take not in TAKES:
        raise ValueError(f"measure of is one of {', '.join(MEASURES)}, and take one of {', '.join(TAKES)}")
    if of == "gap" and "every" not in arrive:
        raise ValueError("A gap is the time between one coming and the next, so it needs come every")
    if of != "gap" and not plan:
        raise ValueError(f"Give the steps people go through, or measure the gap between comings")
    if of == "wait" and not any(step["places"] != ("num", 0) for step in plan):
        raise ValueError("Nobody waits where every step has room for all. Give a step places")
    wanted = dict(of=of, take=take)
    if take in ("share over", "share within", "count over", "count within"):
        _object(measure, "measure", ("of", "take", "than"), ("at",))
        wanted["than"] = _number(measure["than"], "measure than")
    elif take == "percentile":
        _object(measure, "measure", ("of", "take", "p"), ("at",))
        # From 0, the shortest, to 100, the longest, both ends taken.
        if type(measure["p"]) not in (int, float) or not 0 <= measure["p"] <= 100:
            raise ValueError("measure p must be a number from 0 to 100")
        wanted["p"] = float(measure["p"])
    elif {"than", "p"} & set(measure):
        raise ValueError(f"{take} needs no than or p")
    if "at" in measure:
        at = measure["at"].replace("_", " ") if isinstance(measure["at"], str) else None
        if of != "wait" or at not in seen:
            raise ValueError("at names the step whose wait is measured")
        wanted["at"] = [step["name"] for step in plan].index(at)
    parts = sum(size(tree) for tree in [*_trees(arrive), *(tree for step in plan for key, tree in step.items() if key != "name")])
    if parts > PARTS:
        raise ValueError(f"The formulas in the steps have {parts:,} parts in all, more than the {PARTS} they may have together. "
                         "Write shorter formulas")
    silent = [step["name"] for step, row in zip(plan, rows) if "uneven" not in row]
    unplaced = [step["name"] for step, row in zip(plan, rows) if "places" not in row]
    return dict(unit=unit, come=arrive, steps=plan, measure=wanted, run=run, who=who or "people", silent=silent, unplaced=unplaced)


# The ways a unit of time is written, each to one name, so that 5 minutes and 5 min are the same.
_TIMES = {word: name for name, words in {"ms": "ms millisecond milliseconds", "s": "s sec secs second seconds",
                                         "min": "min mins minute minutes", "h": "h hr hrs hour hours", "day": "d day days",
                                         "week": "wk week weeks", "month": "month months", "year": "y yr yrs year years"}.items()
          for word in words.split()}
_NAMES = list(dict.fromkeys(_TIMES.values()))
_KNOWN = f"{', '.join(_NAMES[:-1])} or {_NAMES[-1]}, or in full, such as minutes"


def _time(unit):
    """The one name of a unit of time, or None for a unit the steps do not know. A full stop or (s) at the end changes nothing."""
    return _TIMES.get(unit.strip().lower().removesuffix(".").removesuffix("(s)"))


def matches(plan, m):
    """The steps work out the model's result for one run, so both must be the same kind of number, in the same unit."""
    # The unit as the model gives it: its words leave it out where the result's name says it, as in wait_minutes.
    take, unit, given = plan["measure"]["take"], plan["unit"], m.given_unit
    share = take in ("share over", "share within")
    plain = given in ("", "%", "percent")
    # Every measure reads its times in the steps' unit, and so do the words. A unit the steps do not know could be anything,
    # so a time in it is never taken for a time in another.
    if not _time(unit):
        raise ValueError((f"The steps give a time in {unit}, which is not a unit of time they know" if unit else
                          "The steps give their times in no unit") + f". Write it as {_KNOWN}")
    said = unit.removesuffix(".")
    # A count of people is no share, and no time either: a limit in minutes would be held against a number of people.
    if take.startswith("count") and (given in ("%", "percent") or _time(given)):
        raise ValueError(f"The steps count people, but the result is in {given.removesuffix('.')}. Let the result be the count itself")
    if share and not plain:
        raise ValueError(f"The steps give a share, but the result is in {given.removesuffix('.')}. Let the result be the share, in % or "
                         "with no unit")
    if share or take.startswith("count"):
        return
    if plain:
        raise ValueError(f"The steps give a time in {said}, but the result has no unit of time. Let the result be that time itself, "
                         f"in {said}, never the chance of a yes: SimPy gives the chance")
    if not _time(given):
        raise ValueError(f"The result is in {given}, which the steps do not know as a unit of time. Write the result's unit as {_KNOWN}")
    if _time(unit) != _time(given):
        raise ValueError(f"The steps give a time in {said}, but the result is in {given.removesuffix('.')}. Write the steps and the result "
                         "in the same unit")


def plural(word):
    """The plural of a run's name, such as days or matches."""
    return word + ("es" if word.endswith(("s", "x", "ch", "sh")) else "s")


def used(plan):
    """The quantities the steps read."""
    trees = [*_trees(plan["come"]), *(tree for step in plan["steps"] for key, tree in step.items() if key != "name")]
    return list(dict.fromkeys(name for tree in trees for name in names(tree)))


def _trees(come):
    for key, value in come.items():
        if key == "busier":
            yield from (part for stretch in value for part in stretch)
        else:
            yield value


def _value(tree, values, what):
    with np.errstate(all="ignore"):
        value = float(evaluate(tree, values, _NUMERIC))
    if not math.isfinite(value):
        raise ValueError(f"{what} has no value at {_at(values)}")
    return value


def _at(values):
    return ", ".join(f"{label(name)} {value:.4g}" for name, value in values.items()) or "these values"


def _whole(value, what, low, high):
    if abs(value - round(value)) > 1e-9 or not low <= round(value) <= high:
        raise ValueError(f"{what} must come to a whole number from {low:,} to {high:,}, not {value:.4g}")
    return int(round(value))


def numbers(plan, values):
    """The steps at one set of values: every time, count and share as a number. Values outside the shape stop the run."""
    come, world = plan["come"], {}
    if "together" in come:
        world["together"] = _whole(_value(come["together"], values, "come together"), "come together", 1, PEOPLE)
    else:
        world["every"] = _value(come["every"], values, "come every")
        world["uneven"] = _value(come["uneven"], values, "come uneven")
        if world["every"] <= 0 or not 0 <= world["uneven"] <= 2:
            raise ValueError(f"come every must be above 0 and uneven from 0 to 2, at {_at(values)}")
        if "until" in come:
            world["until"] = _value(come["until"], values, "come until")
            if world["until"] <= 0:
                raise ValueError("come until must be above 0")
        else:
            world["count"] = _whole(_value(come["count"], values, "come count"), "come count", 1, PEOPLE)
        stretches = sorted([_value(part, values, "busier") for part in stretch] for stretch in come["busier"])
        for (start, end, times), after in zip(stretches, [*stretches[1:], None]):
            if not 0 <= start < end or times <= 0 or after and after[0] < end:
                raise ValueError("busier stretches need 0 <= from < to, times above 0, and no overlap")
        world["busier"] = stretches
    world["steps"] = []
    for step in plan["steps"]:
        name = step["name"]
        one = dict(takes=_value(step["takes"], values, f"{name} takes"),
                   places=_whole(_value(step["places"], values, f"{name} places"), f"{name} places", 0, 100),
                   uneven=_value(step["uneven"], values, f"{name} uneven"))
        if one["takes"] < 0 or not 0 <= one["uneven"] <= 2:
            raise ValueError(f"{name} takes must be 0 or more and uneven from 0 to 2, at {_at(values)}")
        if "share" in step:
            one["share"] = _value(step["share"], values, f"{name} share")
            if not 0 <= one["share"] <= 1:
                raise ValueError(f"{name} share must be from 0 to 1, at {_at(values)}")
        world["steps"].append(one)
    return world


def columns(plan):
    """What each person's luck holds, in order: the gap before them, then each step's time and whether they need it."""
    found = [] if "together" in plan["come"] else ["gap"]
    for k, step in enumerate(plan["steps"]):
        found.append(f"takes {k}")
        if "share" in step:
            found.append(f"needs {k}")
    return found


def _uneven(world, column):
    kind, *k = column.split()
    if kind == "gap":
        return world["uneven"]
    return world["steps"][int(k[0])]["uneven"] if kind == "takes" else None


def draw(plan, world, run, people):
    """Each person's luck in one run, as whole numbers. Every column of every chunk has its own stream."""
    return [_drawn(world, run, people, column, name) for column, name in enumerate(columns(plan))]


def _drawn(world, run, people, column, name):
    """One column of each person's luck in one run, the same whether or not the others are drawn."""
    parts, cv = [], _uneven(world, name)
    for chunk in range(-(-people // CHUNK)):
        rng = np.random.default_rng([SEED, 7, run, chunk, column])
        if cv is None:  # Whether a person needs a step: below the share of 65,536 they do.
            parts.append(rng.integers(0, 65536, CHUNK))
        elif cv == 0:
            parts.append(np.full(CHUNK, GRAIN))
        else:
            shape = 1 / cv**2
            parts.append(np.minimum(np.rint(rng.standard_gamma(shape, CHUNK) / shape * GRAIN), 65535))
    return np.concatenate(parts)[:people].astype(np.uint16) if parts else np.zeros(0, np.uint16)


def expected(world, margin=8):
    """How many come, as a bound that a run almost never passes. A run that does draws more."""
    if "together" in world:
        return world["together"]
    if "count" in world:
        return world["count"]
    # A busier stretch brings more only until the door closes.
    until = world["until"]
    rate = until + sum((min(end, until) - min(start, until)) * (times - 1) for start, end, times in world["busier"] if times > 1)
    mean = rate / world["every"]
    return int(min(PEOPLE + 1, math.ceil(mean + margin * math.sqrt(mean) + 2 * margin)))


def _clock(world):
    """Busier stretches turn the steady clock of comings into the day's clock: [start, steady time there, times as often]."""
    pieces, at, steady = [], 0.0, 0.0
    for start, end, times in world.get("busier", []):
        if start > at:
            pieces.append([at, steady, 1.0])
            steady = steady + (start - at)
        pieces.append([start, steady, times])
        steady, at = steady + (end - start) * times, end
    pieces.append([at, steady, 1.0])
    return pieces


def _day_time(pieces, steady):
    piece = pieces[0]
    for one in pieces:
        if one[1] <= steady:
            piece = one
    return piece[0] + (steady - piece[1]) / piece[2]


def _steady(pieces, time):
    """The steady clock at a time of the day: _day_time the other way round."""
    piece = pieces[0]
    for one in pieces:
        if one[0] <= time:
            piece = one
    return piece[1] + (time - piece[0]) * piece[2]


def comings(world, luck):
    """When each person comes, and when the event that brings them was made: the rule SimPy's door follows."""
    if "together" in world:
        n = world["together"]
        return [0.0] * n, [-1.0] * n
    gaps, pieces, every = luck[0], _clock(world), world["every"]
    came, made, steady, before = [], [], 0.0, 0.0
    limit = world.get("count", PEOPLE + 1)
    for i in range(len(gaps)):
        if i == limit:
            break
        steady = steady + int(gaps[i]) / GRAIN * every
        at = _day_time(pieces, steady)
        if "until" in world and at >= world["until"]:
            break
        made.append(before)
        before = before + max(0.0, at - before)  # As SimPy's clock goes on: never back.
        came.append(before)
    else:
        if "until" in world:  # The next one might still have come.
            raise ValueError("Too few people drawn")
    return came, made


def replay(plan, world, luck):
    """Every time again from the luck, by SimPy's own rule: first come, first served at each step, with events at one
    moment taken in the order they were made, and a person's start before anything else at that moment."""
    cols, steps = columns(plan), world["steps"]
    takes = [luck[cols.index(f"takes {k}")] for k in range(len(steps))]
    needs = [luck[cols.index(f"needs {k}")] if f"needs {k}" in cols else None for k in range(len(steps))]
    cut = [math.floor(step.get("share", 1) * 65536 + 0.5) for step in steps]
    events, made = [], [0]
    users, lines = [0] * len(steps), [deque() for _ in steps]
    came, times, reach, start = {}, [dict() for _ in steps], {}, {}
    now = 0.0

    def later(delay, first, what, *who):
        heappush(events, (now + delay, 0 if first else 1, made[0], what, who))
        made[0] += 1

    def ask(k):  # SimPy looks only at the head of the line each time a place may have come free.
        if lines[k] and users[k] < steps[k]["places"]:
            users[k] += 1
            later(0, False, "granted", lines[k].popleft(), k)

    def go(i, k):  # Person i moves on to the first step from k that they need.
        while k < len(steps) and needs[k] is not None and not int(needs[k][i]) < cut[k]:
            k += 1
        if k == len(steps):
            return
        reach[i, k] = now
        if steps[k]["places"]:
            lines[k].append(i)
            ask(k)
        else:
            start[i, k] = now
            later(int(takes[k][i]) / GRAIN * steps[k]["takes"], False, "done", i, k)

    if "together" in world:
        # Where the luck holds fewer than all of them, as the page does.
        if world["together"] > (len(luck[0]) if luck else 0):
            raise ValueError("Too few people drawn")
        for i in range(world["together"]):
            later(0, True, "comes", i)
    else:
        gaps, pieces, steady, door = luck[0], _clock(world), 0.0, iter(range(len(luck[0])))

        def knock():  # The door works out the next coming and waits for it.
            nonlocal steady
            i = next(door, len(gaps))
            if i == len(gaps):  # The luck has run out: too soon, before the door closed or the count came, as the page has it.
                if "until" in world or i < world.get("count", PEOPLE + 1):
                    raise ValueError("Too few people drawn")
                return
            if i == world.get("count", PEOPLE + 1):
                return
            steady = steady + int(gaps[i]) / GRAIN * world["every"]
            at = _day_time(pieces, steady)
            if "until" not in world or at < world["until"]:
                later(max(0.0, at - now), False, "door", i)  # As SimPy's door waits: never back in time.
        later(0, True, "open")
    while events:
        now, _, _, what, who = heappop(events)
        if what == "open":
            knock()
        elif what == "door":
            later(0, True, "comes", who[0])
            knock()
        elif what == "comes":
            came[who[0]] = now
            go(who[0], 0)
        elif what == "granted":
            i, k = who
            start[i, k] = now
            later(int(takes[k][i]) / GRAIN * steps[k]["takes"], False, "done", i, k)
        elif what == "done":
            i, k = who
            times[k][i] = [reach[i, k], start[i, k], now]
            if steps[k]["places"]:
                users[k] -= 1
                later(0, False, "freed", k)
            go(i, k + 1)
        else:
            ask(who[0])
    n = len(came)
    return dict(came=[came[i] for i in range(n)], steps=[[step.get(i) for i in range(n)] for step in times])


def play(engine, plan, world, luck, spent=None):
    """The run in SimPy: a door lets people in, and each person goes through the steps, waiting for a free place. It stops
    past EVENTS events in this run, or past BUDGET in all where spent counts the events of the whole claim."""
    events, spent = [0], [0] if spent is None else spent
    limit = min(EVENTS, BUDGET - spent[0])  # One count for both: this run's cap, or what is left of the claim's budget.

    class World(engine.Environment):
        def step(self):
            events[0] += 1
            if events[0] > limit:
                raise Stopped("claim" if spent[0] + events[0] > BUDGET else "run")
            super().step()

    env, cols = World(), columns(plan)
    places = [engine.Resource(env, step["places"]) if step["places"] else None for step in world["steps"]]
    came, steps = {}, [dict() for _ in world["steps"]]
    luck = [list(map(int, column)) for column in luck]

    def person(i):
        came[i] = env.now
        for k, step in enumerate(world["steps"]):
            if f"needs {k}" in cols and not luck[cols.index(f"needs {k}")][i] < math.floor(step.get("share", 1) * 65536 + 0.5):
                continue
            reach, takes = env.now, luck[cols.index(f"takes {k}")][i] / GRAIN * step["takes"]
            if places[k] is None:
                yield env.timeout(takes)
                steps[k][i] = [reach, reach, env.now]
            else:
                with places[k].request() as turn:
                    yield turn
                    start = env.now
                    yield env.timeout(takes)
                    steps[k][i] = [reach, start, env.now]

    def door():
        gaps, pieces, steady = luck[0], _clock(world), 0.0
        for i in range(len(gaps)):
            if i == world.get("count", PEOPLE + 1):
                return
            steady = steady + gaps[i] / GRAIN * world["every"]
            at = _day_time(pieces, steady)
            if "until" in world and at >= world["until"]:
                return
            # Read from a busier stretch's clock, a time can land one rounding step past the next one, which a gap of 0 then
            # brings at the same moment: never before the clock.
            yield env.timeout(max(0.0, at - env.now))
            env.process(person(i))
        if "until" in world:
            raise ValueError("Too few people drawn")

    if "together" in world:
        for i in range(world["together"]):
            env.process(person(i))
    else:
        env.process(door())
    try:
        env.run()
    finally:
        spent[0] += events[0]  # A run that drew too few people counts too.
    n = len(came)
    return dict(came=[came[i] for i in range(n)], steps=[[step.get(i) for i in range(n)] for step in steps]), events[0]


class Stopped(Exception):
    pass


def _past():
    return ValueError(f"These steps play more than {BUDGET:,} events in all. Play a shorter stretch, such as the busiest hour, "
                      "or fewer people")


def count_events(plan, world, run):
    """How many events SimPy plays in one run, counted from each person's luck before the run is played. The door is two,
    and each one who comes is three more: the door's wait for them, their start and their end. Where all are there at the
    start there is no door, and each is two. Each step they go through is one more, or three where they wait for a place:
    asking for it, the time there, and letting it go. The last step SimPy takes finds nothing left, and counts too. None
    where more than PEOPLE come, as that run is refused for it."""
    door = "together" not in world
    if not door:
        came = world["together"]
    elif "count" in world:
        came = world["count"]
    else:
        # The door's own rule: the steady clock goes on by each gap, and the day's clock is read from it, until the door
        # closes. Where everyone drawn came, more are drawn, as for the run itself.
        people, pieces = expected(world), np.array(_clock(world))
        while True:
            steady = np.cumsum(_drawn(world, run, people, 0, "gap") / GRAIN * world["every"])
            piece = np.searchsorted(pieces[:, 1], steady, side="right") - 1
            late = np.flatnonzero(pieces[piece, 0] + (steady - pieces[piece, 1]) / pieces[piece, 2] >= world["until"])
            if late.size:
                came = int(late[0])
                break
            if people > PEOPLE:
                return None
            people *= 2
    if came > PEOPLE:
        return None
    total, cols = (3 + 3 * came if door else 1 + 2 * came), columns(plan)
    for k, (step, row) in enumerate(zip(plan["steps"], world["steps"])):
        through = came
        if "share" in step:
            needs = _drawn(world, run, came, cols.index(f"needs {k}"), f"needs {k}")
            through = int(np.count_nonzero(needs < math.floor(row["share"] * 65536 + 0.5)))
        total += through * (3 if row["places"] else 1)
    return total


def _past_budget(plan, worlds, spent):
    """Whether the runs to come take the claim past its budget, counted run by run from their luck before any is played.
    The count stops at a run it cannot speak for: one that is no world, brings more than PEOPLE, or meets the cap of one
    run before the budget. That run is played, and refused as before."""
    for run, world in enumerate(worlds):
        played = count_events(plan, world, run) if isinstance(world, dict) else None
        if played is None:
            return False
        left = BUDGET - spent
        if played > min(EVENTS, left):
            return left <= EVENTS
        spent += played
    return False


def _most(world):
    """A rough bound on the events of one run: as many people as a run almost never passes, each through every step."""
    through = sum(3 if step["places"] else 1 for step in world["steps"])
    return expected(world) * (2 + through) if "together" in world else 2 + expected(world) * (3 + through)


def each(plan, world, record):
    """What the measure reads for each person, or each gap between comings."""
    measure, came = plan["measure"], record["came"]
    if measure["of"] == "gap":
        marks = [0.0, *came, world["until"]] if "until" in world else [0.0, *came]
        return [b - a for a, b in zip(marks, marks[1:])]
    steps, found = record["steps"], []
    for i in range(len(came)):
        rows = [step[i] for step in steps if step[i] is not None]
        if measure["of"] == "wait":
            if "at" in measure:
                row = steps[measure["at"]][i]
                if row is not None:
                    found.append(row[1] - row[0])
                continue
            total = 0.0
            for row in rows:
                total = total + (row[1] - row[0])
            found.append(total)
        else:
            done = rows[-1][2] if rows else came[i]
            found.append(done - came[i] if measure["of"] == "time in" else done)
    return found


def taken(plan, values, whole=1.0):
    """The run's one number from what each person or gap gave. Sums go in order, as the page adds them."""
    measure = plan["measure"]
    take, n = measure["take"], len(values)
    if not n:  # Where nobody came, or nobody reached the step, a count is 0, and nothing else has a value.
        return 0 if take.startswith("count") else math.nan
    if take == "average":
        total = 0.0
        for value in values:
            total = total + value
        return total / n
    if take == "longest":
        return max(values)
    if take == "shortest":
        return min(values)
    if take == "percentile":
        ordered = sorted(values)
        return ordered[max(0, math.ceil(measure["p"] / 100 * n) - 1)]
    over = sum(1 for value in values if value > measure["than"])
    count = over if take.endswith("over") else n - over
    return count if take.startswith("count") else count / n * whole


def same(one, other):
    """Whether two runs gave every time alike, to the last bit."""
    return one["came"] == other["came"] and one["steps"] == other["steps"]


def packed(days):
    """Luck as the page reads it: little-endian 16-bit whole numbers, day by day and person by person, in base64."""
    return base64.b64encode(np.stack([np.stack(list(day), 1) for day in days]).astype("<u2").tobytes()).decode()


def unpacked(text, people, width):
    """The page's luck back as columns."""
    flat = np.frombuffer(base64.b64decode(text), "<u2").reshape(-1, people, width)
    return [[flat[day, :, column] for column in range(width)] for day in range(len(flat))]


def _world(plan, values):
    """The steps at these values, or why they are no world, such as a door that closes at 0."""
    try:
        return numbers(plan, values)
    except ValueError as error:
        return error


def _corners(plan, job):
    """The values at the best guess and at every corner of the ranges that decide how many come."""
    deciding = [name for name in dict.fromkeys(n for tree in _trees(plan["come"]) for n in names(tree)) if name in job["drawn"]]
    best = job["fixed"] | job["best"]
    found = [best]
    for corner in range(2 ** min(len(deciding), 6)):
        found.append(best | {name: job["ranges"][name][corner >> bit & 1] for bit, name in enumerate(deciding[:6])})
    return found


def _waiting(plan, world, record, marks):
    """What a run shows at each mark: how many are waiting, or for comings alone the longest gap so far."""
    if plan["measure"]["of"] == "gap" or not any(step["places"] for step in world["steps"]):
        came = np.array([0.0, *record["came"]])
        gaps = np.diff(came)
        return [float(gaps[came[1:] <= mark].max(initial=0.0)) for mark in marks]
    reach = np.array([row[0] for k, step in enumerate(record["steps"]) if world["steps"][k]["places"] for row in step if row], float)
    start = np.array([row[1] for k, step in enumerate(record["steps"]) if world["steps"][k]["places"] for row in step if row], float)
    return [int(((reach <= mark) & (start > mark)).sum()) for mark in marks]


def work(job):
    """Play every run in SimPy and check each against the replay. Keep each person's luck on the days at the best guess."""
    import simpy

    plan, whole = parse(job["steps"], job["known"]), job["whole"]
    cols, called = columns(plan), plan["run"]
    best = numbers(plan, job["fixed"] | job["best"])
    # Each run's own world, read before any is played. One that is no world stops the claim where its run comes, as before.
    worlds = [_world(plan, job["fixed"] | {name: values[run] for name, values in job["drawn"].items()}) for run in range(job["runs"])]
    # The busiest world is looked for at the best guess, at each corner of the ranges that decide how many come, and in each
    # run's own world, as a rate can be busiest inside its range. A corner that is no world, such as a door that closes at
    # 0, is one no run draws: it is passed over. The best guess is among the corners, and is a world, as read above.
    near = [_world(plan, values) for values in _corners(plan, job)]
    # A count, or all at once, brings just its number. Where floor() of it peaks between the worlds drawn, a pull there brings
    # one more than any of them, so one more is kept.
    need = max(expected(world, 3) + ("count" in world or "together" in world) for world in [*near, *worlds] if isinstance(world, dict))
    # As many days as KEPT values hold for the people the busiest world is likely to bring, so that a pulled world nearly
    # always replays. The days that turn out not to fit are let go below.
    days = max(1, min(DAYS, KEPT // (need * len(cols)))) if cols else DAYS
    checked, differ, met, spent = 0, 0, 0, [0]

    def one(world, run, count):
        nonlocal checked, differ, met
        while True:
            luck = draw(plan, world, run, count)
            try:
                record, events = play(simpy, plan, world, luck, spent)
                break
            except ValueError as error:
                if "Too few" not in str(error):
                    raise
                if count > PEOPLE:
                    raise ValueError(f"More than {PEOPLE:,} come in one run. Play a shorter stretch, such as the busiest hour") from None
                count *= 2
            except Stopped as stop:
                if str(stop) == "claim":
                    raise _past() from None
                raise ValueError(f"One run played more than {EVENTS:,} events. Play a shorter stretch, such as the busiest hour, "
                                 "or fewer people") from None
        if len(record["came"]) > PEOPLE:
            raise ValueError(f"More than {PEOPLE:,} come in one run. Play a shorter stretch, such as the busiest hour")
        checked, met = checked + 1, met + len(record["came"])
        differ += not same(record, replay(plan, world, luck))
        return record, luck, taken(plan, each(plan, world, record), whole), events

    at_best, ends, most = [], [], 0
    for day in range(days):
        record, luck, value, events = one(best, day, expected(best))
        if not day and events * (days + job["runs"]) > BUDGET:
            raise ValueError(f"One {called} at your best guess plays {events:,} events, and {days + job['runs']:,} runs like it would "
                             f"play more than {BUDGET:,} in all. Play a shorter stretch, such as the busiest hour, or fewer people")
        at_best.append(value)
        most = max(most, len(record["came"]) + 1)
        rows = [row for step in record["steps"] for row in step if row]
        ends.append(max([row[2] for row in rows] + record["came"] + [0.0]))
    if cols:
        # The page keeps each person's luck for as many days as KEPT values hold, never more.
        days = min(days, KEPT // (most * len(cols)))
        if not days:
            raise ValueError(f"One {called} at your best guess brings {most - 1:,} {plan['who']}, too many to keep each one's luck for the "
                             "page. Play a shorter stretch, such as the busiest hour, or fewer people or steps")
        at_best = at_best[:days]
    # Every day keeps as many people as the busiest of them needed, and more for a pulled world that brings more, as far
    # as the page's share of the evidence allows. A person's luck never depends on how many were drawn.
    people = max(most, min(need, KEPT // (days * len(cols)))) if cols else most
    kept = [draw(plan, best, day, people) for day in range(days)]
    length = best.get("until") or float(np.median(ends))
    marks = [length * j / 8 for j in range(1, 8)]
    # Where the runs to come would take the claim past its budget, it is refused now, in the words the budget would stop it
    # with, rather than after the runs before that. Each run's luck says how many come and so how many events SimPy will
    # play, before it is played. They are counted only where a rough bound puts them past the budget.
    if spent[0] + sum(_most(world) for world in worlds if isinstance(world, dict)) > BUDGET and _past_budget(plan, worlds, spent[0]):
        raise _past()
    results, signs = [], []
    for run, world in enumerate(worlds):
        if not isinstance(world, dict):
            raise world
        record, _, value, _ = one(world, run, expected(world))
        results.append(value if math.isfinite(value) else None)
        signs.append(_waiting(plan, world, record, marks))
    return dict(results=results, signs=signs, marks=marks, days=at_best, best=best, people=people, columns=cols,
                luck=packed(kept) if cols else "", checked=dict(runs=checked, people=met, differ=differ, events=spent[0]))


def _round(value):
    """A time or count as a reader says it."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.2g}" if abs(value) < 10 else f"{value:,.0f}"


def _times(ratio):
    return "twice" if 1.9 <= ratio < 2.1 else f"{ratio:.1f} times"


def _worse(m, values):
    """How far past the limit, in the direction the claim forbids."""
    values = np.asarray(values, float)
    return values - m.limit if m.op in ("<", "<=") else m.limit - values


def began(plan, world, record, unit):
    """Where the run that misses the claim most began to, in words, with how unusual it was. Never why."""
    of, steps = plan["measure"]["of"], world["steps"]
    values = each(plan, world, record)
    if not values:
        return "", {}
    if of == "gap":
        g = int(np.argmax(values))
        at = 0.0 if g == 0 else record["came"][g - 1]
        return (f" Its longest gap began {_round(at)} {unit} in and lasted {_round(values[g])} {unit}, "
                f"{_times(values[g] / world['every'])} the usual."), dict(at=at, gap=values[g])
    # Each value is one person's, but a wait at one step counts only those who reached it, and that step is the one to look at.
    at = plan["measure"].get("at")
    people = range(len(values)) if at is None else [i for i, row in enumerate(record["steps"][at]) if row]
    who = people[int(np.argmax(values)) if plan["measure"]["take"] != "shortest" else int(np.argmin(values))]
    waited = [(record["steps"][k][who][1] - record["steps"][k][who][0], k) for k in (range(len(steps)) if at is None else [at])
              if steps[k]["places"] and record["steps"][k][who]]
    wait, k = max(waited, default=(0.0, None))
    if k is None or wait <= 0:
        rows = [(row[2] - row[1], k) for k, row in enumerate(step[who] for step in record["steps"]) if row]
        if not rows:  # They needed none of the steps, so nothing began there.
            return "", {}
        took, k = max(rows)
        usual = steps[k]["takes"]
        pick = "shortest" if plan["measure"]["take"] == "shortest" else "longest"
        return (f" Its {pick} was one at the {plan['steps'][k]['name']}, who took {_round(took)} {unit}, "
                f"{_times(took / usual)} the usual." if usual else ""), dict(person=who, step=k, took=took)
    line = sorted((row[0], row[1], row[2], i) for i, row in enumerate(record["steps"][k]) if row)
    place = [one[3] for one in line].index(who)
    first = place
    while first > 0 and line[first - 1][1] > line[first - 1][0]:
        first -= 1
    if line[first][1] > line[first][0]:  # The line had already formed before anyone was counted.
        pass
    start, end = line[first][0], line[place][0]
    stretch = line[first:place + 1]
    came = len(stretch)
    # As many as come in that stretch by the steps' own rates, busier stretches and all, and need this step. Whether a
    # person needs one step has nothing to do with the steps before it.
    every = world.get("every")
    usual = (_steady(_clock(world), end) - _steady(_clock(world), start)) / every * steps[k].get("share", 1) if every else None
    longest = max(row[2] - row[1] for row in stretch)
    name, run = plan["steps"][k]["name"], plan["run"]
    said = f" That {run} ran long from the start" if start == 0 and "together" in world else f" On that {run} it began {_round(start)} {unit} in"
    if came == 1:  # A line of one: nobody before them waited, but every place was taken when they came.
        return (said + f", when one waited {_round(wait)} {unit} at the {name}, where every place was taken."), dict(
            at=start, until=end, step=k, came=1, usual=usual, longest=longest)
    parts = []
    if usual and end > start and came > usual * 1.2:
        parts.append(f"{came:,} came to the {name} in {_round(end - start)} {unit}, where {_round(usual)} is usual,")
    if steps[k]["takes"] and longest > 2 * steps[k]["takes"]:
        parts.append(f"one took {_round(longest)} {unit} {'there' if parts else 'at the ' + name}, {_times(longest / steps[k]['takes'])} the usual")
    if not parts:
        parts.append(f"a line formed at the {name} and did not clear for {_round(end - start)} {unit}")
    return said + ", when " + " and ".join(parts).replace(",,", ",").rstrip(",") + ".", dict(at=start, until=end, step=k, came=came, usual=usual, longest=longest)


def claim(m):
    """The claim as the page tests it: its operator, its limit, and the scale below a billionth of which a gap from the
    limit is rounding and counts as the limit, as in the small model's own test. The limit goes as text, which the rounding
    of details leaves exact. Six digits of the scale are plenty for a billionth of it."""
    return [m.op, repr(float(m.limit)), m.scale if math.isfinite(m.scale) else 0.0]


def _exact(measure):
    """The measure as the page reads it, with the time a share or count is over or within, and p, as text, which the
    rounding of details leaves exact."""
    return measure | {key: repr(float(measure[key])) for key in ("than", "p") if key in measure}


def _misses_long(plan, op):
    """Whether the claim misses where times run long: a time, or a count or share over a time, held below a limit; or a share
    within a time, held above one. Only then does more waiting, or a longer gap, go with a miss. A count within a time falls
    when fewer come as well as when they wait longer, so it misses neither way for sure."""
    take = plan["measure"]["take"]
    return take != "count within" and (op in ("<", "<=")) != take.endswith("within")


def sign(m, results, signs, marks, when, gaps, unit="", toward=True):
    """The earliest mark at which a run that will miss the claim already looks different, with its odds. The sign is picked
    on every other run, and its odds are counted on the rest, which had no part in picking it. when(mark) says the time.
    toward says whether more waiting, or a longer gap so far, goes with a miss, the way the levels are weighed."""
    known = np.isfinite(results)
    wrong = ~m.holds(results[known])
    rows = np.asarray(signs, float)[known]
    total, bad = len(wrong), int(wrong.sum())
    if not 0 < bad < total:
        return "", None
    if bad / total >= 0.9:
        return f" Nearly every run misses the claim, {bad:,} of {total:,}, so no early sign is needed to see it coming.", None
    picks = np.arange(total) % 2 == 0
    found, weighed = _picked(m, wrong[picks], rows[picks], gaps)
    if found:
        j, level = found
        held, seen = wrong[~picks], rows[~picks][:, j] >= level
        count, hit, others, failed = int(seen.sum()), int(held[seen].sum()), len(held), int(held.sum())
        if count and hit / count > failed / others:
            mark = marks[j]
            what = (f"{when(mark)}, the longest gap so far already reaches {_round(level)} {unit}" if gaps else
                    f"{int(level):,} or more are waiting {when(mark)}")
            return (f" The early sign: when {what}, the claim fails in {hit:,} of those {count:,} runs, against {failed:,} of all "
                    f"{others:,}. Those {others:,} runs had no part in picking it."), dict(at=mark, level=level, runs=count, failed=hit,
                                                                                         all=others, all_failed=failed)
    # Said only where levels were weighed, and the way the claim misses: levels at or past which runs miss more often
    # cannot show runs that miss with less waiting, or with shorter gaps.
    if weighed and toward:
        return " No early sign stands out: until the last eighth, runs that miss the claim look much like the rest.", None
    return "", None


def _picked(m, wrong, rows, gaps):
    """The earliest mark with a level of waiting, or of the longest gap so far, past which runs miss the claim far more often
    than the rest: the mark's place and the level, or None; and whether any level was weighed at all."""
    total, bad = len(wrong), int(wrong.sum())
    if not 0 < bad < total:
        return None, False
    base, weighed = bad / total, False
    for j in range(rows.shape[1]):
        seen, best = rows[:, j], None
        for level in np.unique(seen):
            # A gap so far that already nears the limit tells nothing the claim does not.
            if level <= 0 or gaps and (m.op not in ("<", "<=") or level > 0.75 * m.limit):
                continue
            weighed = True
            flagged = seen >= level
            count = int(flagged.sum())
            hit = int(wrong[flagged].sum())
            if count < max(20, total // 20) or hit / count < max(0.5, base + (1 - base) / 2):
                continue
            score = (hit / count - base) * math.sqrt(count)
            if not best or score > best[0]:
                best = (score, float(level))
        if best:
            return (j, best[1]), True
    return None, weighed


def granted(plan, world):
    """What the steps take for granted, in words: what nothing in them says otherwise."""
    said = []
    if "together" in world:
        said.append("everyone is there from the start")
    else:
        how = "evenly spaced" if world["uneven"] == 0 else "at random" if world["uneven"] == 1 else "unevenly"
        said.append(f"{plan['who']} come one at a time, {how}, {'busier only where you said' if world['busier'] else 'at one steady rate all through'}")
    silent = [name for name in plan.get("silent", ()) if world["steps"][[step["name"] for step in plan["steps"]].index(name)]["takes"] > 0]
    if silent:
        said.append(f"time at the {_the(silent)} varies as much as pure chance makes it" if len(silent) == 1 else
                    f"times at the {_the(silent)} vary as much as pure chance makes them")
    unplaced = plan.get("unplaced", ())
    if unplaced:
        said.append(f"the {_the(unplaced)} {'has' if len(unplaced) == 1 else 'each have'} one place, as the steps give none")
    if any(one["places"] for one in world["steps"]):
        said.append("each place serves in turn and nobody gives up and leaves")
        said.append("the places stay the same all through")
    return " It takes for granted that " + ("; that ".join(said[:-1]) + "; and that " if len(said) > 1 else "") + said[-1] + "."


def _the(names):
    """Step names in a list, as in the desk, the vaccinator and the observation."""
    return " and the ".join([", the ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _tree(node):
    """A formula tree as the page reads it. Numbers go as text, which the rounding of details leaves exact."""
    if node[0] == "num":
        return ["num", repr(float(node[1]))]
    return [part if not isinstance(part, tuple) else _tree(part) for part in node]


def _rule(plan):
    come = {key: ([[_tree(part) for part in stretch] for stretch in value] if key == "busier" else _tree(value))
            for key, value in plan["come"].items()}
    return dict(come=come, steps=[{key: (value if key == "name" else _tree(value)) for key, value in step.items()} for step in plan["steps"]])


def read(model, m, job, got):
    """What the runs show, the days at the best guess, and the record the page replays."""
    from ..small_model import between, coarse, show
    from ..solver_minimums import _given, _listed, _odds, _start, _verdict

    plan = parse(job["steps"], job["known"])
    unit = plan["unit"].removesuffix(".")  # A unit written min. reads 17 min in, never 17 min. in.
    results = np.array([math.nan if value is None else value for value in got["results"]])
    known = np.isfinite(results)
    runs = int(known.sum())
    if runs < len(results) / 2:
        raise ValueError(f"{m.result} was no number in {len(results) - runs:,} of {len(results):,} runs, as when nobody came")
    held = m.holds(results[known])
    share, average = float(held.mean()), float(results[known].mean())
    low, middle, high = map(float, np.quantile(results[known], [0.05, 0.5, 0.95]))
    run, runs_called = plan["run"], plural(plan["run"])
    # Runs and days with no number: in them nobody came, or nobody reached the step whose wait is measured.
    nobody = f"nobody reached the {plan['steps'][plan['measure']['at']]['name']}" if "at" in plan["measure"] else "nobody came"
    unknown = len(results) - runs
    says = _given(model, f"played out one by one, {m.claimed} in {int(held.sum()):,} of {runs:,} runs"
                  + (f"; in {unknown:,} more, {nobody}, so they give no number." if unknown else "."))
    if low < high:
        says += f" The runs average {coarse(average, high - low)}{m.suffix}, and nine in ten gave {between(low, high, 'to')}{m.suffix}."
    days = np.array([math.nan if value is None else value for value in got["days"]], float)
    count, best = len(days), got["best"]
    given = np.flatnonzero(np.isfinite(days))
    fine, ordinary, worst = m.holds(days[given]), None, None
    if len(given):
        none = count - len(given)
        says += (f" At {_start(m)} it holds on {int(fine.sum()):,} of {len(given):,} {runs_called}"
                 + (f"; on {none:,} more, {nobody}, so they give no number." if none else "."))
        order = given[np.argsort(days[given], kind="stable")]
        ordinary = int(order[(len(given) - 1) // 2])
        failing = given[~fine]
        worst = int(failing[np.argmax(_worse(m, days[failing]))]) if len(failing) else int(given[np.argmax(_worse(m, days[given]))])
        says += (f" An ordinary {run} gives {m.reading(days[ordinary])}; the biggest miss gives {m.reading(days[worst])}." if len(failing) else
                 f" An ordinary {run} gives {m.reading(days[ordinary])}, and even the closest call {m.reading(days[worst])}.")
    else:
        says += f" At {_start(m)} no {run} of {count:,} gives a number: on every one, {nobody}."
    # How the biggest miss began is said only where the claim misses when times run long. Where it misses on short waits or
    # gaps, the line that formed on that run, or its longest gap, is the other way from why it missed.
    long = _misses_long(plan, m.op)
    width = len(got["columns"]) if worst is not None and long else 0
    luck = unpacked(got["luck"], got["people"], width)[worst] if width else []
    told, how = began(plan, best, replay(plan, best, luck), unit) if width else ("", {})
    says += told
    hint, early = sign(m, results, got["signs"], got["marks"], lambda mark: f"{_round(mark)} {unit} in",
                       plan["measure"]["of"] == "gap" or not any(step["places"] for step in best["steps"]), unit, long)
    says += hint
    order = {name: np.argsort(np.array(values)[known], kind="stable") for name, values in job["drawn"].items()}
    thirds = {name: [float(part.mean()) for part in np.array_split(held[rows], 3)] for name, rows in order.items()}
    apart = {name: float(np.ptp(parts)) for name, parts in thirds.items()}
    top = max(apart, key=apart.get, default=None)
    if top and apart[top] > 0.15:
        tied = sorted((name for name in apart if apart[top] - apart[name] < 0.15), key=apart.get, reverse=True)
        at_low, between_them, at_high = map(_odds, thirds[top])
        says += (f" It hinges {'about equally ' if len(tied) > 1 else ''}on {_listed(tied)}. It holds in {at_low} of runs when "
                 f"{label(top)} is low, {between_them} when it is in the middle and {at_high} when it is high.")
    says += granted(plan, best)
    checked = got["checked"]
    if checked["differ"]:
        says += f" The replay rule differs from SimPy in {checked['differ']:,} of {checked['runs']:,} runs."
    shows = dict(kind="steps", unit=unit, run=run, plural=runs_called, who=plan["who"], names=[step["name"] for step in plan["steps"]],
                 measure=_exact(plan["measure"]), whole=job["whole"], claim=claim(m), rule=_rule(plan),
                 world={name: repr(float(job["best"].get(name, job["fixed"].get(name)))) for name in used(plan)}, ranges=job["ranges"],
                 luck=dict(grain=GRAIN, columns=got["columns"], people=got["people"], days=count, data=got["luck"]),
                 days=got["days"], ordinary=ordinary, worst=worst, began=how, sign=early, marks=got["marks"], checked=checked)
    details = dict(share=share, average=average, spread=[low, middle, high], thirds=thirds, shows=shows)
    return _verdict(share), says, details, results[known], False
