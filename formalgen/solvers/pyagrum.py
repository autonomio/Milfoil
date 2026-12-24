"""pyAgrum as a solver: what caused it, or what is it?

The agent draws what can influence what, gives counts or chances, and asks one of three things: what one thing does to
another, what is most likely wrong and which check to do first, or whether to act now or wait. Everything is checked
here, in plain Python, before anything runs. pyAgrum then works it out in a process of its own (`_pyagrum_run.py`, beside
this file), with its memory watched from outside and every limit counted in steps, never seconds. The drawing is a
belief, and every answer says so.
"""

from decimal import Decimal
from importlib.util import find_spec
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import site
import subprocess
import sys
import tempfile

from ..solver_evidence import Claim, Evidence
from . import Card


NAME, KIND, LIBRARY = "pyagrum", "causal", "pyAgrum"
SECONDS, MEMORY = 300, 2 << 30  # Reaching either is an error, so neither can change an answer.
LIMITS = dict(things=12, states=12, arrows=30, hidden=4, affects=6, cells=100_000, table=4_096, rows=4_096, chances=2_000,
              checks=8, fixes=8, periods=12, ranges=6, size=256_000, people=1_000_000)
SHOWN = 256_000  # Most a living form may be sent.

ASKS = "What caused it, or what is it?"
ALWAYS = "Always says whether your numbers can say what caused it, what to hold equal, and which check to do first."
CANNOT = "Can't know that the arrows are right."

FORMAT = (
    'One object. For what one thing does to another, or what is most likely wrong: {"things":{...},"arrows":[...],'
    '"counts":[...] or "chances":[...] or both, and "effect":{...} or "diagnose":{...}}. For whether to act now or wait: '
    '{"wait":{...}} alone. things maps 2 to 12 names (letters, digits and underscores) to their 2 to 12 states in plain '
    'words, as "age":["under 45","45 to 64","65 or more"]. Optional labels gives a thing, or a hidden cause, the words a reader would use: a '
    'noun, as "smokes":"smoking" or "died":"dying within 20 years", or for a check a whether-phrase, as "cable_slow":'
    '"whether the cable is slow too". arrows lists what can influence what, each as "age -> died", with no circle. Draw '
    'every arrow you believe in: a missing arrow says there is none. Optional hidden names a cause nobody measured and the '
    '2 to 6 things it could influence, as "hidden":{"fitness":["exercises","died"]}. A hidden cause of just the two things '
    'compared may instead say how strong it could be, as "fitness":{"affects":["exercises","died"],"strength":2}: at most '
    'how many times as likely it makes each of them, from 1.01 to 100, and the answer is then bounded. counts gives how many '
    'were seen in each combination of the things counted, every combination once, 0 included, adding up to at most '
    '1,000,000, as '
    '[{"age":"under 45","smokes":"yes","died":"no","n":53},...]. A counted thing needs its causes counted too. chances '
    'gives each thing that is not counted its chances, one row per combination of its causes, as {"of":"died","given":'
    '{"smokes":"yes"},"chances":{"no":0.7,"yes":0.3}}, each row adding up to 1, and no given for a thing without causes. '
    'Where you are unsure of a stated chance or cost, write {"low":0.1,"high":0.3} in its place, and optionally "best": up '
    'to 6 ranges in all, and one per row of chances. '
    'effect: {"of":"smokes","doing":"yes","instead":"no","on":"died","outcome":"yes","claim":[">",0]} asks what doing '
    'instead of instead does to the chance of outcome; claim compares that difference, as a share (0.05 is 5 points), with '
    'a number, using <, <=, > or >=. Optional "words":{"doing":"smokers","instead":"non-smokers","outcome":"died within 20 '
    'years"} names the two groups as nouns that read after "of", and what happened to them, so the answer reads well. '
    'diagnose: {"cause":"fault","seen":{"light":"off"},"checks":{"fuse_burnt":2},"fixes":{"replace the fuse":{"takes":5,'
    '"works":{"fuse":1,"wiring":0}}},"if_it_fails":60,"unit":"minutes","claim":["fuse",">",0.5]}. cause is the thing whose '
    'state you want to know; seen what is already known; checks the things you could still look at, with what each '
    'costs; fixes what you could do, each with what it takes and its chance of working for every state of cause; '
    'if_it_fails what a fix that does not work costs on top before it is put right: one number, as pyAgrum plans one check '
    'and one fix, not what to do after a fix fails. fixes and if_it_fails go together and may be left out, and then the '
    'checks are ranked by how much they tell for what they cost. unit names what the costs are counted in. claim compares '
    'the chance of one state of cause with a number. '
    'wait: {"act":"replace the boiler","risk":"it breaks down","periods":["winter 1","winter 2"],"act_cost":2900,'
    '"chance":[0.05,0.12],"wrong_cost":3700,"gain":130,"after":"act anyway","unit":"pounds","claim":[">",0]}. periods are '
    'names that read after "in", as "week 1" or "the second winter". chance is '
    'the chance that the risk happens in each period while you wait; then it costs wrong_cost, and it is done. gain is what '
    'having acted gains in each period. act_cost and wrong_cost are one number or one per period. after is "act anyway" '
    'if you must still act after the last period, or "nothing" if nothing more is paid then. Optional discount is how much '
    'less a cost one period later weighs, as a share. claim compares what the best plan saves against acting now with a '
    'number. Nothing else: no files, no code.')

GUIDE = (
    "Asks: can these numbers say what one thing does to another; what is most likely wrong, and which check to do first; "
    "or whether to act now or wait. "
    "Must find out first: what could influence what, above all a common cause of the two things being compared, such as "
    "age, health, money, season or who chose what. Draw it as an arrow, or as hidden if nobody measured it: a missing arrow "
    "says there is none, and one forgotten common cause makes a wrong answer look solid. Take counts from the person or "
    "from a source read this turn, every combination once. Take chances from the same places or from what is usual, say "
    "which, and give a range where you are unsure. "
    "Goes as deep as: the fair comparison, with the right things held equal, or why these numbers cannot say and what to "
    "measure so that they can; the check after which no answer would change what you do; where acting now and waiting "
    "trade places. "
    "Always brings back: the plain comparison beside the fair one, what to hold equal and what never to, margins from "
    "redrawing the counts 1,000 times, how strong a forgotten cause would have to be to explain the difference away, the "
    "check to do first, how much a failed fix may cost before another comes first, and any check worth nothing. Show the "
    "reader the drawing, so they can correct an arrow. "
    "Going through the motions: drawing only the two things compared, inventing counts, one exact chance for what nobody "
    "knows, or calling the plain comparison the effect. "
    "When the topic resists: where the numbers cannot say what caused it, it says so, why, and what measuring would let "
    "them. Pass that on, not a guess. "
    "Limit: it cannot know that the arrows are right. Read details.says for what it found and details.leans_on for what "
    "it takes for granted.")

_OPS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}
_MARKS = set(" -+.,'()/&%:?!’$€£#")


# ---------------------------------------------------------------- checking what the agent wrote

class _Wrong(ValueError):
    """A binding that cannot run, with what to change."""


def _listed(items, word="and"):
    items = [str(item) for item in items]
    if len(items) < 3:
        return f" {word} ".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def _keys(required, optional):
    return (", ".join(required) or "nothing") + (f", and optionally {', '.join(optional)}" if optional else "")


def _object(value, what, required, optional=()):
    if not isinstance(value, dict):
        raise _Wrong(f"{what} is an object with {_keys(required, optional)}")
    unknown = sorted(str(key)[:40] for key in set(value) - {*required, *optional})
    missing = [key for key in required if key not in value]
    if unknown or missing:
        said = ([f"it needs {_listed(missing)}"] if missing else []) + (
            [f"{_listed(unknown)} {'is' if len(unknown) == 1 else 'are'} not part of it"] if unknown else [])
        raise _Wrong(f"{what}: {' and '.join(said)}. It takes {_keys(required, optional)}")
    return value


def _name(value, what):
    if (not isinstance(value, str) or not 0 < len(value) <= 40 or not value[0].isascii() or not value[0].isalpha()
            or not all(c.isascii() and (c.isalnum() or c == "_") for c in value) or value == "n"):
        raise _Wrong(f"{str(value)[:60]!r} cannot name {what}. Use up to 40 letters, digits and underscores, starting with "
                     "a letter, and not n")
    return value


def _words(value, what, longest=40):
    text = value.strip() if isinstance(value, str) else ""
    if not 0 < len(text) <= longest or not (text[0].isalnum() or text[0] in "$€£(") or not all(
            c.isalnum() or c in _MARKS for c in text):
        raise _Wrong(f"{what} must be plain words of 1 to {longest} characters: letters, digits, spaces and "
                     f"{' '.join(sorted(_MARKS - {' '}))}, starting with a letter or digit")
    return " ".join(text.split())


def _number(value, what, low=-1e12, high=1e12):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise _Wrong(f"{what} must be a number from {low:,g} to {high:,g}")
    return float(value)


class _Ranges:
    """Numbers given as {"low","high"} in place of one value. Each keeps the place in the job it changes."""

    def __init__(self):
        self.found = []

    def read(self, value, what, where, low=0.0, high=1e12):
        if not isinstance(value, dict):
            return _number(value, what, low, high)
        _object(value, what, ("low", "high"), ("best",))
        ends = [_number(value[key], f"{what}, {key},", low, high) for key in ("low", "high")]
        best = _number(value.get("best", sum(ends) / 2), f"{what}, best,", low, high)
        if not ends[0] < ends[1] or not ends[0] <= best <= ends[1]:
            raise _Wrong(f"{what} needs low below high, and best between them")
        self.found.append(dict(where=where, low=ends[0], mid=best, high=ends[1], what=what))
        if len(self.found) > LIMITS["ranges"]:
            raise _Wrong(f"Give at most {LIMITS['ranges']} ranges. Settle the others on one number, the likeliest")
        return best


def _claim(value, what, states=None):
    shape = '["fuse", ">", 0.5]' if states else '[">", 0]'
    if not isinstance(value, list) or len(value) != (3 if states else 2) or value[-2] not in _OPS:
        raise _Wrong(f"Write the claim of {what} as {shape}, with <, <=, > or >=")
    if states and value[0] not in states:
        raise _Wrong(f"The claim names {str(value[0])[:40]!r}, which is not a state of the cause: {_listed(states, 'or')}")
    return [*value[:-1], _number(value[-1], "The number in the claim")]


def _things(value):
    if not isinstance(value, dict) or not 2 <= len(value) <= LIMITS["things"]:
        raise _Wrong(f"things maps 2 to {LIMITS['things']} names to their states, as \"died\":[\"no\",\"yes\"]")
    things, cells = {}, 1
    for name in sorted(value, key=str):
        _name(name, "a thing")
        states = value[name]
        if not isinstance(states, list) or not 2 <= len(states) <= LIMITS["states"]:
            raise _Wrong(f"{name} needs a list of 2 to {LIMITS['states']} states, as [\"no\",\"yes\"]")
        states = [_words(state, f"Each state of {name}") for state in states]
        if len(set(states)) < len(states):
            raise _Wrong(f"{name} lists a state twice")
        things[name], cells = states, cells * len(states)
    if cells > LIMITS["cells"]:
        raise _Wrong(f"All states together make {cells:,} combinations. Keep it to {LIMITS['cells']:,}: fewer things or fewer states")
    return things


def _labels(value, names):
    if not isinstance(value, dict):
        raise _Wrong("labels maps a thing's name to the words a reader would use for it")
    for name in value:
        if name not in names:
            raise _Wrong(f"labels names {str(name)[:40]!r}, which is not a thing or a hidden cause")
    return {name: _words(value[name], f"The label of {name}", 60) for name in sorted(value)}


def _arrows(value, things):
    if not isinstance(value, list) or len(value) > LIMITS["arrows"]:
        raise _Wrong(f"arrows lists up to {LIMITS['arrows']} arrows, each as \"cause -> effect\"")
    arrows = set()
    for text in value:
        ends = [end.strip() for end in text.split("->")] if isinstance(text, str) else []
        if len(ends) != 2:
            raise _Wrong(f"Write each arrow as \"cause -> effect\", as \"age -> died\", not {str(text)[:60]!r}")
        a, b = ends
        for end in ends:
            if end not in things:
                raise _Wrong(f"{end[:40]!r} in {text.strip()[:80]!r} is not one of the things: {_listed(things)}. A cause "
                             "nobody measured goes in hidden")
        if a == b:
            raise _Wrong(f"{a} cannot influence itself")
        if (a, b) in arrows:
            raise _Wrong(f"\"{a} -> {b}\" is drawn twice")
        arrows.add((a, b))
    if circle := _circle(arrows):
        raise _Wrong(f"The arrows go round in a circle: {' -> '.join(circle)}. A cause comes before what it influences, so "
                     "one of these arrows has to go")
    for name in things:
        size = len(things[name]) * math.prod(len(things[a]) for a, b in arrows if b == name)
        if size > LIMITS["table"]:
            raise _Wrong(f"{name} and its causes make a table of {size:,} chances. Keep each to {LIMITS['table']:,}")
    return sorted(map(list, arrows))


def _circle(arrows):
    """One circle among the arrows, if there is any."""
    near = {}
    for a, b in sorted(arrows):
        near.setdefault(a, []).append(b)
    state, path = {}, []

    def visit(node):
        state[node] = "open"
        path.append(node)
        for nxt in near.get(node, []):
            if state.get(nxt) == "open":
                return path[path.index(nxt):] + [nxt]
            if nxt not in state and (found := visit(nxt)):
                return found
        state[node] = "done"
        path.pop()
        return None

    for node in sorted(near):
        if node not in state and (found := visit(node)):
            return found
    return None


def _hidden(value, things):
    if not isinstance(value, dict) or len(value) > LIMITS["hidden"]:
        raise _Wrong(f"hidden maps up to {LIMITS['hidden']} causes nobody measured to the things each could influence")
    hidden = {}
    for name in sorted(value, key=str):
        _name(name, "a hidden cause")
        if name in things:
            raise _Wrong(f"{name} is one of the things. A hidden cause needs a name of its own")
        spec = value[name]
        spec = dict(affects=spec) if isinstance(spec, list) else _object(spec, f"hidden {name}", ("affects",), ("strength",))
        affects = spec["affects"]
        if (not isinstance(affects, list) or not 2 <= len(affects) <= LIMITS["affects"] or len(set(map(str, affects))) < len(affects)
                or any(thing not in things for thing in affects)):
            raise _Wrong(f"hidden {name} lists 2 to {LIMITS['affects']} different things it could influence, from {_listed(things)}")
        strength = spec.get("strength")
        hidden[name] = dict(affects=sorted(affects), strength=None if strength is None else _number(
            strength, f"The strength of {name}, how many times as likely it makes each,", 1.01, 100))
    return hidden


def _counts(value, things, parents):
    if not isinstance(value, list) or not value or len(value) > LIMITS["rows"]:
        raise _Wrong(f"counts lists 1 to {LIMITS['rows']:,} rows, one per combination, as {{\"smokes\":\"yes\",\"died\":\"no\",\"n\":53}}")
    columns = sorted(set(value[0]) - {"n"}, key=str) if isinstance(value[0], dict) else []
    if not columns or any(name not in things for name in columns):
        raise _Wrong(f"Each row of counts gives a state for each thing counted, from {_listed(things)}, and how many as n")
    seen = {}
    for row in value:
        _object(row, "Each row of counts", (*columns, "n"))
        for name in columns:
            if row[name] not in things[name]:
                raise _Wrong(f"{str(row[name])[:40]!r} is not a state of {name}: {_listed(things[name], 'or')}")
        if type(row["n"]) is not int or not 0 <= row["n"] <= 10**9:
            raise _Wrong("Each n is how many were seen, a whole number from 0 to 1,000,000,000")
        key = tuple(row[name] for name in columns)
        if key in seen:
            raise _Wrong(f"{_given(dict(zip(columns, key)))} is counted twice")
        seen[key] = row["n"]
    for key in product(*(things[name] for name in columns)):
        if key not in seen:
            raise _Wrong(f"No count for {_given(dict(zip(columns, key)))}. Give every combination once, 0 where nobody was seen")
    if not (total := sum(seen.values())):
        raise _Wrong("The counts add up to nothing")
    if total > LIMITS["people"]:  # The margins draw each of them again, one by one, 1,000 times.
        raise _Wrong(f"The counts add up to {total:,}. The margins draw everybody counted again, 1,000 times over, so the counts "
                     f"may add up to at most {LIMITS['people']:,}. Give chances worked out from them instead, without margins")
    for name in columns:
        if missing := [cause for cause in parents[name] if cause not in columns]:
            raise _Wrong(f"{name} is counted but its cause {missing[0]} is not. Count {missing[0]} too, or give {name} as chances")
    return columns, [seen[key] for key in product(*(things[name] for name in columns))]


def _given(given, say=lambda name: name):
    return " and ".join(f"{say(name)} {state}" for name, state in given.items()) or "nothing"


def _chances(value, things, parents, needed, ranges):
    """Each stated thing's table, one row per combination of its causes, and where each row sits in the binding."""
    if not isinstance(value, list) or len(value) > LIMITS["chances"]:
        raise _Wrong(f"chances lists up to {LIMITS['chances']:,} rows, as {{\"of\":\"died\",\"given\":{{\"smokes\":\"yes\"}},"
                     "\"chances\":{\"no\":0.7,\"yes\":0.3}}")
    rows = {}
    for i, row in enumerate(value):
        _object(row, "Each row of chances", ("of", "chances"), ("given",))
        name, given = row["of"], row.get("given", {})
        if name not in things:
            raise _Wrong(f"chances of {str(name)[:40]!r}: that is not one of the things")
        if name not in needed:
            raise _Wrong(f"{name} is counted, so it takes no chances. Leave it out of chances")
        if not isinstance(given, dict) or sorted(given, key=str) != parents[name]:
            raise _Wrong(f"Each row of chances of {name} gives the state of exactly its causes in given: "
                         f"{_listed(parents[name]) or 'nothing, so leave given out'}")
        for cause, state in given.items():
            if state not in things[cause]:
                raise _Wrong(f"{str(state)[:40]!r} is not a state of {cause}: {_listed(things[cause], 'or')}")
        key = (name, tuple(given[cause] for cause in parents[name]))
        if key in rows:
            raise _Wrong(f"The chances of {name} given {_given(given)} appear twice")
        if not isinstance(row["chances"], dict) or set(row["chances"]) != set(things[name]):
            raise _Wrong(f"Each row of chances of {name} gives a chance for every state: {_listed(things[name])}")
        rows[key] = (i, row["chances"])
    tables, where = {}, {}
    for name in sorted(needed):
        table = []
        for combination in product(*(things[cause] for cause in parents[name])):
            given = dict(zip(parents[name], combination))
            after = f" given {_given(given)}" if given else ""
            if (name, combination) not in rows:
                raise _Wrong(f"No chances of {name}{after}. Give one row for each combination of its causes")
            i, stated = rows[name, combination]
            where[name, combination] = i
            before = len(ranges.found)
            values = [ranges.read(stated[state], f"The chance of {name} {state}{after}", ["stated", name, len(table), j], 0.0, 1.0)
                      for j, state in enumerate(things[name])]
            if len(ranges.found) - before > 1:
                raise _Wrong(f"The chances of {name}{after} hold more than one range. Give one; the others share what is left")
            if len(ranges.found) > before and ranges.found[-1]["high"] >= 1:
                raise _Wrong(f"{ranges.found[-1]['what']} reaches 1, which leaves nothing for the other states. Keep it below 1")
            if abs(sum(values) - 1) > 1e-3:
                raise _Wrong(f"The chances of {name}{after} add up to {sum(values):.4g}, not 1")
            table.append([v / sum(values) for v in values])
        tables[name] = table
    return tables, where


def _effect(value, things, hidden):
    ask = _object(value, "effect", ("of", "doing", "instead", "on", "outcome", "claim"), ("words",))
    x, y = ask["of"], ask["on"]
    for key in ("of", "on"):
        if ask[key] not in things:
            raise _Wrong(f"effect {key}: {str(ask[key])[:40]!r} is not one of the things: {_listed(things)}")
    if x == y:
        raise _Wrong("effect: of and on must be two different things")
    for key, name in (("doing", x), ("instead", x), ("outcome", y)):
        if ask[key] not in things[name]:
            raise _Wrong(f"effect {key}: {str(ask[key])[:40]!r} is not a state of {name}: {_listed(things[name], 'or')}")
    if ask["doing"] == ask["instead"]:
        raise _Wrong("effect: doing and instead must be two different states")
    for name, spec in hidden.items():
        if spec["strength"] is not None and spec["affects"] != sorted([x, y]):
            raise _Wrong(f"A strength works only for a hidden cause of {x} and {y} alone. Take the strength from {name}, or "
                         "what else it influences")
    words = _object(ask.get("words", {}), "effect words", (), ("doing", "instead", "outcome"))
    return dict(of=x, on=y, doing=ask["doing"], instead=ask["instead"], outcome=ask["outcome"], claim=_claim(ask["claim"], "the effect"),
                words={key: _words(words[key], f"effect words {key}", 60) for key in sorted(words)})


def _diagnose(value, things, ranges):
    ask = _object(value, "diagnose", ("cause", "checks", "claim"), ("seen", "fixes", "if_it_fails", "unit"))
    cause = ask["cause"]
    if cause not in things:
        raise _Wrong(f"diagnose cause: {str(cause)[:40]!r} is not one of the things: {_listed(things)}")
    seen = _object(ask.get("seen", {}), "diagnose seen", (), tuple(name for name in things if name != cause))
    for name, state in seen.items():
        if state not in things[name]:
            raise _Wrong(f"diagnose seen: {str(state)[:40]!r} is not a state of {name}: {_listed(things[name], 'or')}")
    checks = ask["checks"]
    if not isinstance(checks, dict) or not 1 <= len(checks) <= LIMITS["checks"]:
        raise _Wrong(f"diagnose checks maps 1 to {LIMITS['checks']} things you could still look at to what each costs")
    for name in checks:
        if name not in things or name == cause or name in seen:
            raise _Wrong(f"diagnose checks: {str(name)[:40]!r} must be one of the things, not the cause and not already seen")
    if {"fixes", "if_it_fails"} & set(ask) and not {"fixes", "if_it_fails"} <= set(ask):
        raise _Wrong("diagnose takes fixes and if_it_fails together")
    found = dict(cause=cause, seen={name: seen[name] for name in sorted(seen)},
                 unit=_words(ask["unit"], "unit", 24) if "unit" in ask else "", fixes=[], if_it_fails=0.0,
                 checks={name: ranges.read(checks[name], f"The cost of checking {name}", ["question", "checks", name])
                         for name in sorted(checks)})
    if "fixes" in ask:
        fixes = ask["fixes"]
        if not isinstance(fixes, dict) or not 1 <= len(fixes) <= LIMITS["fixes"]:
            raise _Wrong(f"diagnose fixes maps 1 to {LIMITS['fixes']} things you could do to what each takes and when it works")
        for k, name in enumerate(sorted(fixes, key=str)):
            fix = _words(name, "Each fix's name", 60)
            spec = _object(fixes[name], f"The fix {fix}", ("takes", "works"))
            if not isinstance(spec["works"], dict) or set(spec["works"]) != set(things[cause]):
                raise _Wrong(f"The fix {fix} gives its chance of working for every state of {cause}: {_listed(things[cause])}")
            found["fixes"].append(dict(name=fix, takes=ranges.read(spec["takes"], f"What {fix} takes", ["question", "fixes", k, "takes"]),
                                       works=[ranges.read(spec["works"][state], f"The chance that {fix} works if {cause} is {state}",
                                                          ["question", "fixes", k, "works", j], 0.0, 1.0)
                                              for j, state in enumerate(things[cause])]))
        if len({fix["name"] for fix in found["fixes"]}) < len(found["fixes"]):
            raise _Wrong("Two fixes have the same name")
        found["if_it_fails"] = ranges.read(ask["if_it_fails"], "if_it_fails", ["question", "if_it_fails"])
        found["unit"] = _words(ask.get("unit", "units"), "unit", 24)
    found["claim"] = _claim(ask["claim"], "the diagnosis", things[cause])
    if not 0 <= found["claim"][2] <= 1:
        raise _Wrong("The number in the claim of a diagnosis is a chance, from 0 to 1")
    return found


def _wait(value, ranges):
    ask = _object(value, "wait", ("act", "risk", "periods", "act_cost", "chance", "wrong_cost", "gain", "after", "claim"),
                  ("discount", "unit"))
    periods = ask["periods"]
    if not isinstance(periods, list) or not 1 <= len(periods) <= LIMITS["periods"]:
        raise _Wrong(f"wait periods lists 1 to {LIMITS['periods']} periods by name, as [\"winter 1\",\"winter 2\"]")
    periods = [_words(period, "Each period's name") for period in periods]
    if len(set(periods)) < len(periods):
        raise _Wrong("wait periods names a period twice")

    def each(key, low=0.0, high=1e12):
        given = ask[key]
        if not isinstance(given, list):
            return [ranges.read(given, f"wait {key}", ["question", key, "*"], low, high)] * len(periods)
        if len(given) != len(periods):
            raise _Wrong(f"wait {key} gives one number, or one for each of the {len(periods)} periods")
        return [ranges.read(v, f"wait {key} in {period}", ["question", key, t], low, high) for t, (v, period) in enumerate(zip(given, periods))]

    if not isinstance(ask["chance"], list):
        raise _Wrong(f"wait chance lists the chance that the risk happens in each of the {len(periods)} periods")
    if ask["after"] not in ("act anyway", "nothing"):
        raise _Wrong('wait after is "act anyway" if you must still act after the last period, or "nothing" if nothing more is paid')
    return dict(act=_words(ask["act"], "wait act", 80), risk=_words(ask["risk"], "wait risk", 80), periods=periods,
                act_cost=each("act_cost"), chance=each("chance", 0.0, 1.0), wrong_cost=each("wrong_cost"),
                gain=ranges.read(ask["gain"], "wait gain", ["question", "gain"]), after=ask["after"],
                discount=ranges.read(ask.get("discount", 0), "wait discount", ["question", "discount"], 0.0, 0.99),
                unit=_words(ask.get("unit", "units"), "unit", 24), claim=_claim(ask["claim"], "waiting"))


def check(binding):
    """Check a binding before anything runs. The job holds names, labels and numbers only, never a file or code."""
    if not isinstance(binding, dict):
        raise _Wrong("The pyagrum binding is one object")
    try:
        size = len(json.dumps(binding, allow_nan=False))
    except (TypeError, ValueError):
        raise _Wrong("The binding holds only text, numbers, lists and objects, and no NaN or infinity") from None
    if size > LIMITS["size"]:
        raise _Wrong(f"The binding is {size:,} characters. Keep it to {LIMITS['size']:,}")
    asked = [key for key in ("effect", "diagnose", "wait") if key in binding]
    if len(asked) != 1:
        raise _Wrong("Ask exactly one thing: effect, diagnose or wait")
    kind, ranges = asked[0], _Ranges()
    job = dict(kind=kind, things={}, arrows=[], hidden={}, labels={}, counted=[], counts=None, stated={}, rows={}, seconds=SECONDS)
    if kind == "wait":
        _object(binding, "A question of waiting", ("wait",))
        job["question"] = _wait(binding["wait"], ranges)
    else:
        _object(binding, f"A question of {kind}", ("things", "arrows", kind),
                ("labels", "hidden", "counts", "chances") if kind == "effect" else ("labels", "counts", "chances"))
        things = _things(binding["things"])
        arrows = _arrows(binding["arrows"], things)
        hidden = _hidden(binding.get("hidden", {}), things)
        parents = {name: sorted(a for a, b in arrows if b == name) for name in things}
        job.update(things=things, arrows=arrows, hidden=hidden, labels=_labels(binding.get("labels", {}), {*things, *hidden}))
        if "counts" in binding:
            job["counted"], job["counts"] = _counts(binding["counts"], things, parents)
        needed = [name for name in things if name not in job["counted"]]
        if needed and "chances" not in binding:
            raise _Wrong(f"{_listed(needed)} {'is' if len(needed) == 1 else 'are'} neither counted nor given chances")
        job["stated"], rows = _chances(binding.get("chances", []), things, parents, needed, ranges)
        job["rows"] = {"|".join((name, *combination)): i for (name, combination), i in rows.items()}
        job["question"] = _effect(binding[kind], things, hidden) if kind == "effect" else _diagnose(binding[kind], things, ranges)
    job["ranges"] = ranges.found
    return job


# ---------------------------------------------------------------- the process of its own

def _memory(pid):
    """What a process holds now, in bytes."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(shown or 0) * 1024


def _isolated(job):
    """Work the job out in a process of its own, with none of this one's settings, keys or files, its memory watched."""
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=box)
        process = subprocess.Popen([sys.executable, "-B", "-P", str(Path(__file__).with_name("_pyagrum_run.py"))], cwd=box, env=env,
                                   text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
        given, heavy = json.dumps(job), False
        try:
            while True:
                try:
                    out, problem = process.communicate(given, timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    given = None
                    if _memory(process.pid) > MEMORY:
                        heavy = True
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if heavy:
        raise ValueError(f"pyAgrum needed more than {MEMORY >> 20:,} MB of memory and was stopped. Draw fewer things or states")
    if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        raise ValueError(f"pyAgrum was stopped after {SECONDS} seconds of computing. Draw fewer things or states")
    if process.returncode:
        raise ValueError(f"pyAgrum stopped. {' '.join(problem.split())[-300:]}")
    got = json.loads(out)
    if "error" in got:
        raise ValueError(got["error"])
    return got


# ---------------------------------------------------------------- what the reader gets

def tidy(value, digits=6):
    """Six significant digits, so a repeat on another computer reads the same."""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}") + 0.0 if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: tidy(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(item, digits) for item in value]
    return value


def _sayer(job):
    labels = job["labels"]
    return lambda name: labels.get(name) or name.replace("_", " ")


def _pct(share):
    """A share as a reader would say it: 24%, 4.4%, 0.6%, under 0.1%."""
    value = 100 * share
    if value == 0 or abs(value) >= 99.95:
        return f"{value:.0f}%"
    if abs(value) < 0.05:
        return "under 0.1%"
    if abs(value) >= 99.5:
        return f"{value:.1f}%"
    return f"{value:.0f}%" if abs(value) >= 10 else f"{value:.1f}%".replace(".0%", "%")


def _points(share):
    value = abs(100 * share)
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}".removesuffix(".0")


def _counted(shown, noun):
    """A number as shown, with its noun: 1 point, 0.9 points, 12 points."""
    return f"{shown} {noun}" + ("" if shown == "1" else "s")


def _times(value):
    """How many times as much, in two significant digits, or more where two would read as 1, written out in full: 1.3,
    1.04 and 150 times, never 1 times or 1.5e+02 times."""
    for digits in range(2, 7):
        if (shown := f"{Decimal(f'{value:.{digits}g}'):,f}") != "1":
            break
    return shown


def _num(value, unit=""):
    shown = f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.3g}"
    if shown == "1" and unit.endswith("s") and not unit.endswith("ss"):
        unit = unit[:-1]  # 1 minute, 1 pound.
    return shown + (f" {unit}" if unit else "")


def _cap(text):
    return text[:1].upper() + text[1:]


def _holds(value, claim):
    op, limit = claim[-2], claim[-1]
    if abs(value - limit) <= 1e-12 * max(1.0, abs(limit)):
        return op in ("<=", ">=")
    return dict(zip(_OPS, (value < limit, value <= limit, value > limit, value >= limit)))[op]


def _status(value, room, claim):
    """Supported where everything the answer leaves room for meets the claim, a counterexample where nothing does."""
    if value is None:
        return "inconclusive"
    ends = [_holds(end, claim) for end in [value, *(room or [])]]
    return "supported" if all(ends) else "counterexample" if not any(ends) else "inconclusive"


def _room(value, *spans):
    """The lowest and highest the answer allows: its margins, its ranges, a hidden cause's strength."""
    ends = [end for span in spans if span for end in span if end is not None]
    return [min(ends + [value]), max(ends + [value])] if ends and value is not None else None


def _below(arrows, start):
    found, todo = set(), [start]
    while todo:
        node = todo.pop()
        for a, b in arrows:
            if a == node and b not in found:
                found.add(b)
                todo.append(b)
    return found


def _side(gap):
    """A difference in points, as higher or lower."""
    return "no different" if abs(gap) < 5e-4 else f"{_counted(_points(gap), 'point')} {'higher' if gap > 0 else 'lower'}"


def _margin(span, gap, used):
    """The margins in words, said the way the difference itself was."""
    if not span:
        return ""
    low, high = span
    if abs(gap) >= 5e-4 and low * gap > 0 and high * gap > 0:
        ends = sorted((abs(low), abs(high)))
        shown = f"{_points(ends[0])} to {_points(ends[1])}"
    else:
        shown = f"from {_side(low)} to {_side(high)}"
    return f" ({shown} in 95% of {_counted(f'{used:,}', 'redraw')} of the counts)"


def _effect_says(job, found, margins, tip, bound):
    ask, say = job["question"], _sayer(job)
    x, y, d, i = ask["of"], ask["on"], ask["doing"], ask["instead"]
    words = ask["words"]
    group = {d: words.get("doing") or f"those with {say(x)} {d}", i: words.get("instead") or f"those with {say(x)} {i}"}
    outcome = words.get("outcome") or f"had {say(y)} {ask['outcome']}"
    plain, fair = found["plain"], found["fair"]
    if None in plain.values():
        empty = [group[s] for s in (d, i) if plain[s] is None]
        return f"The numbers put nobody among {_listed(empty)}, so there is nothing to compare."
    says = [f"Just comparing, {_pct(plain[d])} of {group[d]} against {_pct(plain[i])} of {group[i]} {outcome}."]
    if not found["identified"]:
        hidden = [say(name) for name, spec in job["hidden"].items() if spec["strength"] is None]
        says.append(f"These numbers cannot say what {say(x)} does to {say(y)}: {_listed(hidden, 'or')} could drive both, and "
                    f"nothing measured gets round {'it' if len(hidden) == 1 else 'them'}." if hidden else
                    f"These numbers cannot say what {say(x)} does to {say(y)}.")
        if found.get("knowable_if_measured"):
            options = [_listed(map(say, names)) for names in found["knowable_if_measured"]]
            says.append(f"Measuring {_listed(options, 'or')} would let them.")
        return " ".join(says)
    if found["unseen"]:
        groups = [_given(row["given"], say) for row in found["unseen"] if row["thing"]][:3]
        says.append(f"These numbers cannot say what {say(x)} does to {say(y)}: nobody was counted with "
                    f"{_listed(groups, 'or') or 'some combinations'}, and what happens there changes the answer.")
        return " ".join(says)
    gap, way = fair[d] - fair[i], found["way"]
    if y not in _below([tuple(arrow) for arrow in job["arrows"]], x):
        says.append(f"In the drawing nothing leads from {say(x)} to {say(y)}, so doing it changes nothing.")
        return " ".join(says)
    if way == "hold" and not found["hold"]:
        how = "Nothing else drawn links them, so that is already the fair comparison"
    elif way == "hold":
        how = f"With {_listed(map(say, found['hold']))} held equal, it is {_pct(fair[d])} against {_pct(fair[i])}"
    elif way == "through":
        how = (f"Going through {_listed(map(say, found['through']))}, the only way {say(x)} reaches {say(y)}, it is "
               f"{_pct(fair[d])} against {_pct(fair[i])}")
    else:
        how = f"Worked out as if everybody were put in each group, it is {_pct(fair[d])} against {_pct(fair[i])}"
    used = margins.get("used", 0) if margins else 0
    difference = "no difference" if abs(gap) < 5e-4 else f"{_side(gap)} for {group[d]}"
    says.append(f"{how}: {difference}{_margin(margins and margins.get('fair'), gap, used)}.")
    if bound:
        says.append(f"If something not drawn made both {say(x)} and {say(y)} {_strength(job)} times as likely, the difference "
                    f"could be anywhere from {_side(bound[0])} to {_side(bound[1])}.")
    elif tip and way == "hold" and abs(gap) >= 5e-4:
        held = f", with {_listed(map(say, found['hold']))} held equal," if found["hold"] else ""
        says.append(f"To explain it away, something not drawn would have to be {_times(tip)} times as common among {group[d]} as "
                    f"among {group[i]}{held} and change the chance that they {outcome} {_times(tip)}-fold.")
    if found.get("spread") and max(high - low for low, high in found["spread"].values()) >= 0.005:
        moved = max(high - low for low, high in found["spread"].values())
        apart = _counted(_points(moved), "point")
        says.append(f"The counts fit the drawing only roughly: the formula gives figures up to {apart} apart "
                    "for things it should not depend on, and this is their average.")
    never = found.get("never_hold") or []
    if caused := [say(row["name"]) for row in never if row["why"] == "caused"][:2]:
        says.append(f"Do not hold {_listed(caused, 'or')} equal: {say(x)} influences {'it' if len(caused) == 1 else 'them'}, and "
                    f"holding {'it' if len(caused) == 1 else 'them'} equal would leave out what {say(x)} does through "
                    f"{'it' if len(caused) == 1 else 'them'}.")
    elif opens := [say(row["name"]) for row in never if row["why"] == "opens"][:2]:
        says.append(f"Do not hold {_listed(opens, 'or')} equal: that would link {say(x)} and {say(y)} where nothing links them.")
    return " ".join(says)


def _strength(job):
    return f"{max(spec['strength'] for spec in job['hidden'].values() if spec['strength'] is not None):g}"


def _diagnose_says(job, found):
    ask, say = job["question"], _sayer(job)
    cause, unit = ask["cause"], ask["unit"]
    states = job["things"][cause]
    ranked = sorted(found["belief"].items(), key=lambda item: (-item[1], states.index(item[0])))
    if ranked[0][1] >= 0.995:
        says = [f"Almost certainly {ranked[0][0]} ({_pct(ranked[0][1])})."]
    else:
        says = [f"Most likely {_listed([f'{state} ({_pct(p)})' for state, p in ranked[:2] if p > 0], 'or')}."]
    checks, now, first = found["checks"], found["now"], found["first"]
    if now and first:
        row = checks[first]
        then = "; ".join(f"if {answer}, {fix}" for answer, fix in row["after"].items())
        says.append(f"First check {say(first)}: then putting it right takes {_num(row['cost'], unit)} on average, against "
                    f"{_num(now['cost'], unit)} if you {now['fix']} at once. {_cap(then)}.")
    elif now:
        says.append(f"No check pays for itself: {now['fix']} at once, {_num(now['cost'], unit)} on average.")
    elif first:
        says.append(f"First check {say(first)}: it tells the most about {say(cause)} for what it costs.")
    if now and found.get("flips"):
        says.append(_turns(ask, first, found["flips"], say))
    if now and (idle := [say(name) for name, row in checks.items() if row["changes_nothing"]]):
        says.append(f"Checking {_listed(idle, 'or')} is worth nothing: no answer would change what you do.")
    elif not now and (idle := [say(name) for name, row in checks.items() if row["bits"] < 1e-9]):
        says.append(f"Checking {_listed(idle, 'or')} tells nothing about {say(cause)}.")
    return " ".join(says)


def _turns(ask, first, flips, say):
    """Where what a failed fix costs would put another check, or acting at once, first."""
    keep = f"Checking {say(first)} first stays best" if first else "Acting at once stays best"
    side = {flip["side"]: flip for flip in flips}

    def cost(flip):
        return _num(ask["if_it_fails"] * flip["scale"], ask["unit"])

    def instead(flip):
        return f"check {say(flip['first'])} first" if flip["first"] else f"{flip['fix']} at once"

    if len(side) == 2:
        return (f"{keep} while a fix that does not work costs between {cost(side['under'])} and {cost(side['over'])} on top: "
                f"with less, {instead(side['under'])}; with more, {instead(side['over'])}.")
    if "under" in side:
        return f"{keep} while a fix that does not work costs over {cost(side['under'])} on top; with less, {instead(side['under'])}."
    return f"{keep} while a fix that does not work costs under {cost(side['over'])} on top; with more, {instead(side['over'])}."


def _wait_says(job, found):
    ask = job["question"]
    plans, unit, act, risk, periods = found["plans"], ask["unit"], ask["act"], ask["risk"], ask["periods"]
    n, plan = len(periods), found["plan"]
    best = plan.index("act") if "act" in plan else n
    if best == 0:
        says = [f"Best to {act} now: {_num(plans[0], unit)} on average, against {_num(min(plans[1:]), unit)} at best by waiting."]
    elif best < n:
        says = [f"Best to wait and {act} in {periods[best]}, unless {risk} first: {_num(plans[best], unit)} on average, against "
                f"{_num(plans[0], unit)} to {act} now."]
    elif ask["after"] == "act anyway":
        says = [f"Best to wait through {periods[-1]} and {act} after it, unless {risk} first: {_num(plans[best], unit)} on average, "
                f"against {_num(plans[0], unit)} to {act} now."]
    else:
        says = [f"Best to wait through {periods[-1]}: {_num(plans[best], unit)} on average, against {_num(plans[0], unit)} to {act} "
                f"now, as long as nothing more is paid after {periods[-1]}."]

    def far(flip):  # Nearest first: max(s, 1/s) orders as the size of log(s) does, without the maths library.
        return max(flip["scale"], 1 / flip["scale"]) if flip["scale"] > 0 else math.inf

    turns = sorted(found["flips"], key=lambda flip: (far(flip), flip["of"]))
    if turns:
        flip, other = turns[0], "acting now" if plan[0] == "wait" else "waiting"
        side = "under" if flip["below"] == ("act" if other == "acting now" else "wait") else "over"
        named = dict(act_cost="the cost of acting", wrong_cost=f"the cost when {risk}", gain="the gain in each period",
                     chance=f"the chance that {risk}")[flip["of"]]
        values = ask[flip["of"]] if isinstance(ask[flip["of"]], list) else [ask[flip["of"]]]
        if len(set(values)) == 1 and flip["of"] != "chance":
            says.append(f"It turns to {other} if {named} were {side} {_num(values[0] * flip['scale'], unit)} instead of "
                        f"{_num(values[0])}.")
        else:
            says.append(f"It turns to {other} if {named} were {_times(flip['scale'])} times what it is in every period.")
    return " ".join(says)


def _leans(job, found):
    """What the answer takes for granted, each as a plain question, with the place in the binding its answer goes."""
    kind, ask, say = job["kind"], job["question"], _sayer(job)
    if kind == "wait":
        worst = max(range(len(ask["periods"])), key=lambda t: (ask["chance"][t], -t))
        return [dict(asks=f"What is still paid after {ask['periods'][-1]}, if it has not been done by then?", path=["wait", "after"],
                     now=ask["after"]),
                dict(asks=f"How likely is it that {ask['risk']} in {ask['periods'][worst]}?", path=["wait", "chance"], now=ask["chance"]),
                dict(asks=f"What does it cost when {ask['risk']}?", path=["wait", "wrong_cost"], now=ask["wrong_cost"]),
                dict(asks="How much less does a cost one period later weigh than one now?", path=["wait", "discount"], now=ask["discount"])]
    drawn = "; ".join(f"{say(a)} -> {say(b)}" for a, b in job["arrows"]) or "none"
    notes = [dict(asks=f"Is each arrow right, and is any missing? Drawn: {drawn}.", path=["arrows"], now=job["arrows"])]
    if kind == "effect":
        x, y = ask["of"], ask["on"]
        notes.insert(0, dict(asks=f"Does something not drawn make both {say(x)} and {say(y)} more likely, and how many times as likely?",
                             path=["hidden", "something_else"], now=None, put={"affects": sorted([x, y]), "strength": "times as likely"}))
    else:
        cause, states = ask["cause"], job["things"][ask["cause"]]
        top = max(states, key=lambda state: (found["belief"][state], -states.index(state)))
        notes.insert(0, dict(asks=f"Could {say(cause)} be something other than {_listed(states, 'or')}?", path=["things", cause], now=states))
        if cause in job["stated"] and not any(b == cause for _, b in job["arrows"]):
            notes.insert(1, dict(asks=f"How often is it {top}, before anything is seen?", path=["chances", job["rows"][cause], "chances", top],
                                 now=job["stated"][cause][0][states.index(top)]))
        if ask["fixes"]:
            notes.append(dict(asks="What does a fix that does not work cost, on top, before it is put right?",
                              path=["diagnose", "if_it_fails"], now=ask["if_it_fails"]))
            fixes = {fix["name"]: dict(takes=fix["takes"], works=dict(zip(states, fix["works"]))) for fix in ask["fixes"]}
            notes.append(dict(asks=f"What does each fix take, and how often does it work when it is {_listed(states, 'or')}?",
                              path=["diagnose", "fixes"], now=fixes))
    if job["counts"] is not None:
        notes.append(dict(asks="Were the people or cases counted like the ones the question is about?", path=["counts"], now=None))
    return notes


def _layout(job):
    """Where each thing sits in the drawing: causes to the left of what they influence, crossings kept few."""
    edges = [tuple(arrow) for arrow in job["arrows"]] + [(h, c) for h, spec in job["hidden"].items() for c in spec["affects"]]
    depth = {}

    def level(node):
        if node not in depth:
            depth[node] = 1 + max((level(a) for a, b in job["arrows"] if b == node), default=-1)
        return depth[node]

    for name in job["things"]:
        level(name)
    for name, spec in job["hidden"].items():  # A hidden cause sits a step before the first thing it influences.
        depth[name] = min(depth[c] for c in spec["affects"]) - 1
    low = min(depth.values())
    columns = {}
    for name in [*job["things"], *job["hidden"]]:
        columns.setdefault(depth[name] - low, []).append(name)
    order = {name: i for column in columns.values() for i, name in enumerate(column)}
    for _ in range(4):  # Each thing moves next to what it is drawn to, so arrows cross less.
        for d in sorted(columns):
            def near(name):
                ends = [order[a] for a, b in edges if b == name] + [order[b] for a, b in edges if a == name]
                return (sum(ends) / len(ends) if ends else order[name], name)

            columns[d].sort(key=near)
            for i, name in enumerate(columns[d]):
                order[name] = i
    wide = max(columns) or 1
    return {name: [round(d / wide, 4), round((i + 1) / (len(column) + 1), 4)]
            for d, column in columns.items() for i, name in enumerate(column)}


def _drawing(job):
    place, say = _layout(job), _sayer(job)
    nodes = [dict(name=name, label=say(name), states=states, hidden=False, at=place[name]) for name, states in job["things"].items()]
    nodes += [dict(name=name, label=say(name), states=[], hidden=True, at=place[name]) for name in job["hidden"]]
    arrows = [dict(a=a, b=b, hidden=False) for a, b in job["arrows"]]
    arrows += [dict(a=h, b=c, hidden=True) for h, spec in job["hidden"].items() for c in spec["affects"]]
    return dict(nodes=nodes, arrows=arrows)


def _effect_evidence(job, got):
    from ._pyagrum_run import bounded, tipping

    ask, found, margins = job["question"], got["found"], got.get("margins")
    d, i = ask["doing"], ask["instead"]
    known = found["fair"] is not None
    value = found["fair"][d] - found["fair"][i] if known else None
    tip = bound = None
    if known:
        p1, p0 = found["fair"][d], found["fair"][i]
        tip = tipping(p1 / p0) if p0 > 0 and p1 > 0 else None
        strong = [spec["strength"] for spec in job["hidden"].values() if spec["strength"] is not None]
        bound = bounded(p1, p0, max(strong)) if strong else None
    grid = [row[0] for row in got.get("grid", []) if row[0] is not None]
    room = _room(value, margins and margins.get("fair"), grid and [min(grid), max(grid)], bound)
    details = dict(says=_effect_says(job, found, margins, tip, bound), question="effect", plain=found["plain"], fair=found["fair"],
                   difference=value, way=found["way"], hold=found.get("hold"), through=found.get("through"),
                   hold_sets=found.get("hold_sets"), never_hold=found.get("never_hold"), cannot=None if known else found["why"],
                   knowable_if_measured=found.get("knowable_if_measured"), unseen=found["unseen"], formula=found.get("formula"),
                   margins=margins, tipping=tip, bounded=bound, room=room, spread=found.get("spread"))
    shows = dict(kind="effect", drawing=_drawing(job), of=ask["of"], on=ask["on"], doing=d, instead=i, outcome=ask["outcome"],
                 words=ask["words"], plain=found["plain"], fair=found["fair"], way=found["way"], hold=found.get("hold"),
                 through=found.get("through"), threads=found["threads"], never_hold=found.get("never_hold"), cannot=not known,
                 measure=found.get("knowable_if_measured"), unseen=found["unseen"], margins=margins and margins.get("fair"),
                 redraws=margins and margins.get("used"), tipping=tip, bounded=bound, pulls=got["pulls"])
    return value, room, details, shows


def _diagnose_evidence(job, got):
    ask, found, margins = job["question"], got["found"], got.get("margins")
    value = found["belief"][ask["claim"][0]]
    grid = got.get("grid", [])
    room = _room(value, margins and margins.get("belief"), grid and [min(r[0] for r in grid), max(r[0] for r in grid)])
    details = dict(says=_diagnose_says(job, found), question="diagnose", belief=found["belief"], now=found["now"], first=found["first"],
                   checks=found["checks"], flips=found["flips"], margins=margins, room=room,
                   first_in_ranges=sorted({r[1] or "none" for r in grid}) if grid else None)
    shows = dict(kind="diagnose", drawing=_drawing(job), cause=ask["cause"], seen=ask["seen"], unit=ask["unit"], belief=found["belief"],
                 now=found["now"], first=found["first"], checks=found["checks"], pulls=got["pulls"])
    return value, room, details, shows


def _wait_evidence(job, got):
    ask, found = job["question"], got["found"]
    value, grid = found["saving"], got.get("grid", [])
    room = _room(value, grid and [min(r[0] for r in grid), max(r[0] for r in grid)])
    details = dict(says=_wait_says(job, found), question="wait", plan=found["plan"], plans=found["plans"], cost=found["cost"],
                   saving=value, flips=found["flips"], room=room, first_in_ranges=sorted({r[1] for r in grid}) if grid else None)
    shows = dict(kind="wait", act=ask["act"], risk=ask["risk"], periods=ask["periods"], chance=ask["chance"], act_cost=ask["act_cost"],
                 wrong_cost=ask["wrong_cost"], gain=ask["gain"], after=ask["after"], discount=ask["discount"], unit=ask["unit"],
                 plans=found["plans"], plan=found["plan"], flips=found["flips"])
    return value, room, details, shows


def _limits(job):
    if job["kind"] == "wait":
        notes = ["The plan follows the chances and costs as given. It cannot know that they are right."]
    elif job["kind"] == "diagnose":
        notes = ["The drawing is a belief: a cause it leaves out can never be found, and a wrong arrow makes a check look worth "
                 "more or less than it is. Check the drawing."]
    else:
        notes = ["The arrows are a belief: one forgotten common cause can make a wrong answer look solid. Check the drawing."]
    if job["counts"] is not None:
        notes.append("Margins come from redrawing the counts 1,000 times. They cannot show what the counts leave out.")
    elif job["kind"] != "wait":
        notes.append("The chances are stated, not counted, so the answer has no margin beyond the ranges given.")
    if job["ranges"]:
        notes.append("Each range was tried at its low, middle and high, with every other range at each of its own.")
    return tuple(notes)


def run(claim: Claim) -> Evidence:
    """Check the binding, work it out in a process of its own, and say what came out."""
    try:
        job = check(claim.parameters)
    except _Wrong as wrong:
        return Evidence(NAME, claim.id, KIND, "error", {"reason": str(wrong)})
    if find_spec("pyagrum") is None:
        return Evidence(NAME, claim.id, KIND, "unavailable", {"reason": "pyAgrum is not installed. It comes with milfoil[solvers]"})
    try:
        got = _isolated(job)
    except ValueError as error:
        return Evidence(NAME, claim.id, KIND, "error", {"reason": str(error)})
    value, room, details, shows = dict(effect=_effect_evidence, diagnose=_diagnose_evidence, wait=_wait_evidence)[job["kind"]](job, got)
    claimed = job["question"]["claim"]
    details |= dict(claim=claimed, leans_on=_leans(job, got["found"]), version=got["version"],
                    ranges=[{key: spec[key] for key in ("what", "low", "mid", "high")} for spec in job["ranges"]])
    # As many digits as the sentence's: the form writes amounts from these, such as where the choice turns.
    shown = json.dumps(tidy(shows), allow_nan=False)
    if len(shown.encode()) > SHOWN:
        shown = json.dumps(tidy(dict(kind=shows["kind"], drawing=shows.get("drawing"), dropped=True)), allow_nan=False)
    return Evidence(NAME, claim.id, KIND, _status(value, room, claimed), tidy(details) | dict(shows=json.loads(shown)), _limits(job))


CARD = Card(name=NAME, kind=KIND, order=70, library=LIBRARY, asks=ASKS, always=ALWAYS, cannot=CANNOT, run=run, binding=FORMAT,
            guide=GUIDE, hosted=False, packages=("pyagrum",))
