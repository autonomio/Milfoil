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
import re
import select
import selectors
import signal
import site
import subprocess
import sys
import tempfile
import time

from ..solver_evidence import Claim, Evidence
from . import Card, Hollow


NAME, KIND, LIBRARY = "pyagrum", "causal", "pyAgrum"
# Faults only. The work is counted before anything runs and kept to WORK, well below what either allows, so reaching one
# is an error and neither can change an answer.
SECONDS, MEMORY = 300, 2 << 30
LIMITS = dict(things=12, states=12, arrows=30, hidden=4, affects=6, cells=100_000, table=4_096, rows=4_096, chances=2_000,
              checks=8, fixes=8, periods=12, ranges=6, size=256_000, people=1_000_000)
SHOWN = 256_000  # Most a living form may be sent.
READ = 32 << 20  # Most read of what the process writes, on each of its two outputs.
USED = 950  # Redraws of the 1,000 that must keep somebody in every group, for an answer from counts to rest on its margins.
# The most work one question may take, in steps of about 25 nanoseconds on a busy computer: 125 seconds counted. For the
# largest questions the count is at least 1.4 times what that computer takes, so none inside takes it more than about
# 90 seconds, under a third of SECONDS, and a computer three times slower still answers each one. What each kind of work
# costs, in steps, weighed against that computer: one solve of pyAgrum's influence diagram before its things and tables;
# one causal model built and its formula found; one network built before its tables; one inference before its things;
# one redraw before its people; one step of a walk along the drawing; one solve of a plan for waiting, for each period;
# each thing one inference goes through, and a diagram eight times over, as it is built anew; and each number of a table
# passed between Python and pyAgrum, read from the network and written into a diagram, or half that written into a
# network, and again for each thing it names, since each is looked up by name.
WORK = 5_000_000_000
SOLVE, MODEL, NETWORK, INFER, REDRAW, WALK, WAITING = 10_000, 500_000, 30_000, 15_000, 10_000, 40, 40_000
THING, NUMBER, NAMED = 1_000, 260, 200

ASKS = "What caused it, or what is it?"
ALWAYS = "Always says whether your numbers can say what caused it, what to hold equal, and which check to do first."
CANNOT = "Can't know that the arrows are right."

FORMAT = (
    'One object. For what one thing does to another, or what is most likely wrong: {"things":{...},"arrows":[...],'
    '"counts":[...] or "chances":[...] or both, and "effect":{...} or "diagnose":{...}}. For whether to act now or wait: '
    '{"wait":{...}} alone. things maps 2 to 12 names (letters, digits and underscores) to their 2 to 12 states in plain '
    'words, as "age":["under 45","45 to 64","65 or more"]. Optional labels gives a thing, or a hidden cause, the words a reader would use: a '
    'noun, as "smokes":"smoking", or for a check a whether-phrase, as "cable_slow":'
    '"whether the cable is slow too". arrows lists what can influence what, each as "age -> died", with no circle. Draw '
    'every arrow you believe in: a missing arrow says there is none. Optional hidden names a cause nobody measured and the '
    '2 to 6 things it could influence, as "hidden":{"fitness":["exercises","died"]}. One hidden cause of just the two things '
    'compared may instead give a strength for everything not drawn that could influence both, as two numbers, never one, '
    'from 1.01 to 100: "fitness":{"affects":["exercises","died"],"strength":{"common":3,"changes":2}}, common at most how '
    'many times as common it is among doing as among instead, or the other way round, and changes how many times it '
    'changes the chance of outcome, both within each group of what is held equal. The ratio of the two chances is then '
    'bounded. counts gives how many '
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
    'years"} names the two groups as nouns that read after "of", and what happened to them. '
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
    'names that read after "in", as "week 1". chance is '
    'the chance that the risk happens in each period while you wait; then it costs wrong_cost, and it is done. gain is what '
    'having acted gains in each period. act_cost and wrong_cost are one number or one per period. after is "act anyway" '
    'if you must still act after the last period, or "nothing" if nothing more is paid then. Optional discount is how much '
    'less a cost one period later weighs, as a share. claim compares what the best wait saves against acting now, below '
    '0 where acting now is best, with a number. Nothing else: no files, no code.')

GUIDE = (
    "Asks: can these numbers say what one thing does to another; what is most likely wrong, and which check to do first; "
    "or whether to act now or wait. "
    "Must find out first: what could influence what, above all a common cause of the two things being compared, such as "
    "age, health, money, season or who chose what. Draw it as an arrow, or as hidden if nobody measured it: a missing arrow "
    "says there is none, and one forgotten common cause makes a wrong answer look solid. A strength is two guesses, asked "
    "apart: how much more common it is in one group, and how much it changes the outcome. Take counts from the person or "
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


def _among(value, names):
    """Whether a value from the binding is one of names. Names are text: a list or an object written in their place never is
    one, and cannot even be looked up among them."""
    return isinstance(value, str) and value in names


def _shown(value, longest=40):
    """A value from the binding as it was written: text in quotes, anything else as JSON."""
    return repr(value[:longest]) if isinstance(value, str) else json.dumps(value)[:longest]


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
    if not isinstance(value, list) or len(value) != (3 if states else 2) or not _among(value[-2], _OPS):
        raise _Wrong(f"Write the claim of {what} as {shape}, with <, <=, > or >=")
    if states and not _among(value[0], states):
        raise _Wrong(f"The claim names {_shown(value[0])}, which is not a state of the cause: {_listed(states, 'or')}")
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
                or not all(_among(thing, things) for thing in affects)):
            raise _Wrong(f"hidden {name} lists 2 to {LIMITS['affects']} different things it could influence, from {_listed(things)}")
        # A strength is read with the question, which names the groups its refusal speaks of.
        hidden[name] = dict(affects=sorted(affects), strength=spec.get("strength"))
    return hidden


def _strength(value, name, groups, outcome):
    """A strength for everything not drawn, in the terms of the sentence on what would explain a difference away: at most how
    many times as common it is in one group as in the other, and how many times it changes the chance of the outcome. Two
    numbers, never one: one would hide two separate assumptions, and a reader should be able to judge each on its own."""
    if not isinstance(value, dict) or set(value) != {"common", "changes"}:
        raise _Wrong(f'The strength of {name} is two numbers, as {{"common":3,"changes":2}}: common is at most how many times as '
                     f"common everything not drawn is among {groups[0]} as among {groups[1]}, or the other way round, and changes "
                     f"is at most how many times it changes the chance that they {outcome}, each from 1.01 to 100. One number "
                     "would hide two separate assumptions, and a reader should be able to judge each on its own")
    return {key: _number(value[key], f"The strength of {name}, {key},", 1.01, 100) for key in ("common", "changes")}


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
            if not _among(row[name], things[name]):
                raise _Wrong(f"{_shown(row[name])} is not a state of {name}: {_listed(things[name], 'or')}")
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
        if not _among(name, things):
            raise _Wrong(f"chances of {_shown(name)}: that is not one of the things: {_listed(things)}")
        if name not in needed:
            raise _Wrong(f"{name} is counted, so it takes no chances. Leave it out of chances")
        if not isinstance(given, dict) or sorted(given, key=str) != parents[name]:
            raise _Wrong(f"Each row of chances of {name} gives the state of exactly its causes in given: "
                         f"{_listed(parents[name]) or 'nothing, so leave given out'}")
        for cause, state in given.items():
            if not _among(state, things[cause]):
                raise _Wrong(f"{_shown(state)} is not a state of {cause}: {_listed(things[cause], 'or')}")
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
        if not _among(ask[key], things):
            raise _Wrong(f"effect {key}: {_shown(ask[key])} is not one of the things: {_listed(things)}")
    if x == y:
        raise _Wrong("effect: of and on must be two different things")
    for key, name in (("doing", x), ("instead", x), ("outcome", y)):
        if not _among(ask[key], things[name]):
            raise _Wrong(f"effect {key}: {_shown(ask[key])} is not a state of {name}: {_listed(things[name], 'or')}")
    if ask["doing"] == ask["instead"]:
        raise _Wrong("effect: doing and instead must be two different states")
    words = _object(ask.get("words", {}), "effect words", (), ("doing", "instead", "outcome"))
    words = {key: _words(words[key], f"effect words {key}", 60) for key in sorted(words)}
    for name, spec in hidden.items():
        if spec["strength"] is not None and spec["affects"] != sorted([x, y]):
            raise _Wrong(f"A strength works only for a hidden cause of {x} and {y} alone. Take the strength from {name}, or "
                         "what else it influences")
    if len(strong := [name for name, spec in hidden.items() if spec["strength"] is not None]) > 1:
        raise _Wrong(f"{_listed(strong)} each give a strength. Give one, on one hidden cause, for everything not drawn that "
                     f"could influence both {x} and {y}: strengths of several causes do not add up, and the largest of them "
                     "is no bound on them together")
    groups = [words.get(key) or f"those with {x} {ask[key]}" for key in ("doing", "instead")]
    for name in strong:
        hidden[name]["strength"] = _strength(hidden[name]["strength"], name, groups,
                                             words.get("outcome") or f"had {y} {ask['outcome']}")
    return dict(of=x, on=y, doing=ask["doing"], instead=ask["instead"], outcome=ask["outcome"], claim=_claim(ask["claim"], "the effect"),
                words=words)


def _diagnose(value, things, ranges):
    ask = _object(value, "diagnose", ("cause", "checks", "claim"), ("seen", "fixes", "if_it_fails", "unit"))
    cause = ask["cause"]
    if not _among(cause, things):
        raise _Wrong(f"diagnose cause: {_shown(cause)} is not one of the things: {_listed(things)}")
    seen = _object(ask.get("seen", {}), "diagnose seen", (), tuple(name for name in things if name != cause))
    for name, state in seen.items():
        if not _among(state, things[name]):
            raise _Wrong(f"diagnose seen: {_shown(state)} is not a state of {name}: {_listed(things[name], 'or')}")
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
    job["work"] = _work(job)
    _too_much(job)
    return job


def _work(job):
    """How much working the job out takes, counted from the sizes in the binding before anything runs, and what it goes on.

    A step is about one number of a table worked through once. What each kind of work costs in steps was weighed once
    against CPU seconds on a busy computer, at about 25 nanoseconds a step, and each is counted at its most: every check,
    fix, turning point, pull, redraw, range and walk, and each word drawn to draw the people again. A word names a person
    only when its top bits do, so just past a power of two nearly half are thrown back: up to two words a person. The same
    binding counts the same on every computer, and nothing about this computer enters it.
    """
    from ._pyagrum_run import HALVINGS, REDRAWS, SCALES, STEPS, TURNS, UNSEEN

    ask, corners = job["question"], 3 ** len(job["ranges"]) if job["ranges"] else 0
    if job["kind"] == "wait":
        n = len(ask["periods"])
        plan = WAITING * n // 2 + WAITING // 4  # One fixed plan.
        best = WAITING * (n + 1) + plan  # Remembering all it has seen, then acting now to weigh against it.
        parts = dict(answer=best + (n + 1) * plan + 4 * (3 + HALVINGS) * best, ranges=corners * (best + (n + 1) * plan))
    else:
        cells, things = math.prod(len(states) for states in job["things"].values()), len(job["things"])
        people = sum(job["counts"]) if job["counts"] is not None else 0
        people = 1 << max(1, (people - 1).bit_length()) if people else 0  # The words drawn for them, at most twice as many.
        redraws = REDRAWS if job["counts"] is not None else 0
        if job["kind"] == "effect":
            model = MODEL + cells * things // 2  # Tables, network, pyAgrum's causal model and its formula.
            formula, walk = cells * (things + 4) // 25 + 2_000, WALK * STEPS
            if any(spec["strength"] for spec in job["hidden"].values()):
                formula += cells // 25 + 2_000  # The shares in each group of what is held equal, and the bound from them.
            parts = dict(answer=model + formula + UNSEEN * (2_000 + cells // 25) + 12 * MODEL + 2 * walk,
                         pulls=(things - 1) * (cells // 25 + walk) + len(job["arrows"]) * (model + formula + walk),
                         redraws=redraws * (REDRAW + formula + people), ranges=corners * (model + formula))
        else:
            k, fixes, causes = len(ask["checks"]), len(ask["fixes"]), len(job["things"][ask["cause"]])
            parents = {name: [a for a, b in job["arrows"] if b == name] for name in job["things"]}
            # Every number of every table, read by its own state and by the state of each thing it is given.
            tables = sum(len(states) * math.prod(len(job["things"][a]) for a in parents[name])
                         * (NUMBER + NAMED * (1 + len(parents[name]))) for name, states in job["things"].items())
            belief = INFER + THING * things + cells
            # And into each diagram, what each fix costs under each cause.
            solve = SOLVE + 8 * THING * things + tables + causes * fixes * (NUMBER + 2 * NAMED) + cells * fixes
            # With one fix or none no diagram is solved: each plan is a few inferences.
            checks = 6 * (1 + k) * solve // 5 if fixes > 1 else 4 * (1 + k) * belief
            network = NETWORK + tables // 2 + cells * things // 2
            answers = sum(len(job["things"][name]) for name in ask["checks"]) + 2 * len(job["things"][ask["cause"]])
            turns = (2 * SCALES + 2 * TURNS + 5) * checks if fixes > 1 and ask["if_it_fails"] > 0 else 0
            parts = dict(answer=network + checks + belief + turns, pulls=answers * (checks + belief),
                         redraws=redraws * (2 * network + belief + (checks if fixes else 0) + people),
                         ranges=corners * (network + checks + belief))
    return dict(steps=sum(parts.values()), most=WORK, parts=parts)


def _too_much(job):
    """Refuse a job whose work counts past WORK, saying what most of it goes on and what to cut."""
    work, kind, ranges = job["work"], job["kind"], len(job["ranges"])
    if work["steps"] <= WORK:
        return
    # Each number of a check's table is worked out once more for each arrow into it.
    heaped = kind == "diagnose" and any(sum(b == check for _, b in job["arrows"]) > 1
                                             for check in job["question"]["checks"])
    goes = dict(redraws="redrawing the counts 1,000 times for the margins",
                ranges=f"every combination of the low, middle and high of the {ranges} ranges, {3 ** ranges:,} in all",
                pulls="each answer of each check, and each cause ruled out or known, worked out in advance",
                answer=dict(effect="the answer, and what holding each thing equal or cutting each arrow would change",
                            diagnose="the answer, and where a failed fix would make another first step best",
                            wait="the answer, and where acting now and waiting would trade places")[kind])
    cuts = dict(redraws="give chances worked out from the counts instead of the counts, which need no redraws" + (
                    ", or fewer checks or fixes, which each redraw works out again" if kind == "diagnose" else ""),
                ranges="settle some ranges on one number, as each one triples the work", pulls="give fewer checks",
                answer=dict(effect="draw fewer things, states or arrows", diagnose="give fewer checks or fixes" + (
                    ", or draw fewer arrows into each check" if heaped else ""), wait="give fewer periods")[kind])
    parts = sorted(((steps, part) for part, steps in work["parts"].items() if steps), reverse=True)
    (top, part), more = parts[0], [other for steps, other in parts[1:] if steps >= work["steps"] / 10]
    raise _Wrong(f"This question takes about {work['steps'] / WORK:.1f} times the most work one question may take. Most of it, "
                 f"{top / work['steps']:.0%}, goes on {goes[part]}. To cut it, {cuts[part]}"
                 + "".join(f"; or {cuts[other]}" for other in more))


# ---------------------------------------------------------------- the process of its own

def _footprint(pid):
    """What macOS counts against a process of ours, in bytes, or None where it cannot be read: its footprint, or what it holds
    resident where that is more, from the system's own library. ps cannot stand in for it. It is set-user-ID, which a sandbox refuses to start, so the watch read
    nothing and never stopped the process; and what it reads, the pages resident now, leaves out what the system has
    compressed, which on macOS is much of a process that grows."""
    import ctypes

    class Usage(ctypes.Structure):  # rusage_info_v0, from <sys/resource.h>.
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
            "phys_footprint", "proc_start_abstime", "proc_exit_abstime")]

    try:
        usage = Usage()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
            return max(usage.phys_footprint, usage.resident_size)
    except (OSError, AttributeError):
        pass
    return None


def _memory(pid):
    """What a process holds now, in bytes."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        pass
    if sys.platform == "darwin" and (held := _footprint(pid)) is not None:
        return held
    shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(shown or 0) * 1024


def _talk(process, given):
    """Send the job, and read what comes back on both outputs, at most READ bytes of each, the memory looked at every half
    second. What was read, and why the process was stopped: "heavy" past MEMORY, "flood" past READ, or None."""
    out, problem, sent = bytearray(), bytearray(), 0
    with selectors.DefaultSelector() as ready:
        ready.register(process.stdin, selectors.EVENT_WRITE)
        ready.register(process.stdout, selectors.EVENT_READ, out)
        ready.register(process.stderr, selectors.EVENT_READ, problem)
        look = time.monotonic() + 0.5
        while ready.get_map():
            for key, _ in ready.select(timeout=0.5):
                if key.fileobj is process.stdin:
                    try:
                        sent += os.write(key.fd, given[sent:sent + select.PIPE_BUF])
                    except BrokenPipeError:
                        sent = len(given)
                    if sent >= len(given):
                        ready.unregister(process.stdin)
                        process.stdin.close()
                elif chunk := os.read(key.fd, 1 << 16):
                    key.data.extend(chunk)
                    if len(key.data) > READ:
                        return out, problem, "flood"
                else:
                    ready.unregister(key.fileobj)
            if time.monotonic() >= look:
                look = time.monotonic() + 0.5
                if _memory(process.pid) > MEMORY:
                    return out, problem, "heavy"
    return out, problem, None


def _isolated(job):
    """Work the job out in a process of its own, with none of this one's settings, keys or files, its memory watched."""
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=box)
        process = subprocess.Popen([sys.executable, "-B", "-P", str(Path(__file__).with_name("_pyagrum_run.py"))], cwd=box, env=env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        stopped = "fault"
        try:
            out, problem, stopped = _talk(process, json.dumps(job).encode())
        finally:
            if stopped:
                os.killpg(process.pid, signal.SIGKILL)
            # Its own CPU seconds, from the system as it ends, tell its own limit from a stop from outside.
            _, status, used = os.wait4(process.pid, 0)
            process.returncode, seconds = os.waitstatus_to_exitcode(status), used.ru_utime + used.ru_stime
            for pipe in (process.stdin, process.stdout, process.stderr):
                pipe.close()
    if stopped == "heavy":
        raise ValueError(f"pyAgrum needed more than {MEMORY >> 20:,} MB of memory and was stopped. Draw fewer things or states")
    if stopped == "flood":
        raise ValueError(f"pyAgrum wrote more than {READ >> 20:,} MB and was stopped")
    code = process.returncode
    limit = _counted(f"{SECONDS:,}", "second")
    if code == -signal.SIGXCPU or code == -signal.SIGKILL and seconds >= SECONDS:
        raise ValueError(f"pyAgrum reached its limit of {limit} of computing and was stopped. The work was counted before it "
                         "ran and needs far less, so this computer is much slower or busier than it should be. Try again later")
    if code < 0:
        raise ValueError(f"pyAgrum was stopped from outside, by {signal.Signals(-code).name}, after "
                         f"{_counted(f'{seconds:.0f}', 'second')} of computing, short of its own limit of {limit}")
    if code:
        raise ValueError(f"pyAgrum stopped. {' '.join(problem.decode(errors='replace').split())[-300:]}")
    try:
        got = json.loads(out)
    except ValueError:
        got = None
    if not isinstance(got, dict) or not ("error" in got or "found" in got):
        raise ValueError("pyAgrum gave back no answer")
    if "error" in got:  # The process's own words, which its own plain sentences never come near.
        raise ValueError(" ".join(str(got["error"]).split())[:1000])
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


def _as_given(value):
    """A number the agent gave, with every digit it has and no .0: what was given, never rounded up to read better."""
    shown = repr(float(value))
    return shown[:-2] if shown.endswith(".0") else shown


def _num(value, unit=""):
    shown = f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.3g}"
    shown = shown.lstrip("-") if float(shown.replace(",", "")) == 0 else shown  # 0 pounds, never -0 pounds.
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


def _span(low, high, start=""):
    """Two ends as shown, or one where both read the same: never 10 to 10."""
    return low if low == high else f"{start}{low} to {high}"


def _margin(span, gap, used):
    """The margins in words, said the way the difference itself was."""
    if not span:
        return ""
    low, high = span
    if abs(gap) >= 5e-4 and low * gap > 0 and high * gap > 0:
        shown = _span(*(_points(end) for end in sorted((abs(low), abs(high)))))
    else:
        shown = _span(_side(low), _side(high), "from ")
    return f" ({shown} in 95% of {_counted(f'{used:,}', 'redraw')} of the counts)"


def _effect_says(job, found, margins, tip, bound, few):
    says, ask, say = _effect_found(job, found, margins, tip, bound, few), job["question"], _sayer(job)
    if (found.get("threads") or {}).get("cut_short"):
        says += (f" The drawing links {say(ask['of'])} and {say(ask['on'])} in too many ways to follow them all, so only the "
                 "shortest are drawn.")
    return says


def _few(job, margins):
    """Whether too few redraws kept somebody in every group the answer needs for it to rest on its margins."""
    return job["counts"] is not None and margins is not None and margins.get("used", 0) < USED


def _too_few(margins):
    return (f"Too few were counted in some groups to say how sure this is: only {margins['used']:,} of the "
            f"{margins['tried']:,} redraws of the counts kept somebody in every group the answer needs.")


def _effect_found(job, found, margins, tip, bound, few):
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
        if any(spec["strength"] for spec in job["hidden"].values()):
            says.append(f"Something not drawn that influences both can make them go together, but cannot make doing it change "
                        f"{say(y)}, so the strength is not needed.")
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
    says.append(f"{how}: {difference}{'' if few else _margin(margins and margins.get('fair'), gap, used)}.")
    if few:
        says.append(_too_few(margins))
    strength = next((spec["strength"] for spec in job["hidden"].values() if spec["strength"]), None)
    if bound:
        low, high = bound
        among = f"among {group[d]} as among {group[i]}"
        then = (f"stay above nothing among {group[d]} and at nothing among {group[i]}" if not math.isfinite(low)
                else f"be at least {_times(low)} times as high {among}" if not math.isfinite(high)
                else f"be {_span(_times(low), _times(high), 'from ')} times as high {among}")
        # Within each group of what is held equal, as the bound needs: read over everybody, a strength bounds nothing.
        held = f", with {_listed(map(say, found['hold']))} held equal," if way == "hold" and found["hold"] else ""
        says.append(f"If{held} everything not drawn were at most {_as_given(strength['common'])} times as common among {group[d]} "
                    f"as among {group[i]}, or the other way round, and changed the chance that they {outcome} at most "
                    f"{_as_given(strength['changes'])}-fold, that chance would {then}"
                    f"{', so it could be the same' if low <= 1 <= high else ''}.")
        if ask["claim"][-1] != 0:
            says.append(f"That bounds only the ratio: how many points apart they are also depends on the chance among "
                        f"{group[i]}, which such a cause could move too.")
    elif strength:
        says.append(f"A strength bounds only an answer worked out by holding things equal or by going through something. This "
                    f"one comes from a longer formula, which something not drawn that influences both {say(x)} and {say(y)} could "
                    "move much further, so the strength cannot settle it.")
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


def _diagnose_says(job, found, margins=None, few=False):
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
    if now and len(ask["fixes"]) > 1 and ask["if_it_fails"] > 0:  # With one fix, or nothing at stake, nothing can turn.
        says.append(_turns(ask, first, found.get("flips") or [], say))
    if now and (idle := [say(name) for name, row in checks.items() if row["changes_nothing"]]):
        says.append(f"Checking {_listed(idle, 'or')} is worth nothing: no answer would change what you do.")
    elif not now and (idle := [say(name) for name, row in checks.items() if row["bits"] < 1e-9]):
        says.append(f"Checking {_listed(idle, 'or')} tells nothing about {say(cause)}.")
    if few:
        says.append(_too_few(margins))
    return " ".join(says)


def _turns(ask, first, flips, say):
    """Where what a failed fix costs would make another first step best: another check first, or another fix at once. Only
    what was tried is said: from nothing to TOP times the cost given."""
    from ._pyagrum_run import TOP

    keep = f"Checking {say(first)} first stays best" if first else "That stays best"
    side = {flip["side"]: flip for flip in flips}

    def cost(scale):
        return _num(ask["if_it_fails"] * scale, ask["unit"])

    def instead(flip):
        return f"check {say(flip['first'])} first" if flip["first"] else f"{flip['fix']} at once"

    under, over = side.get("under"), side.get("over")
    # A turn at the cost given is a tie there, which the first step only breaks by name.
    tied = "".join(f" At the {cost(1)} given, {instead(flip)} costs as much." for flip in (under, over)
                   if flip and abs(flip["scale"] - 1) <= 1e-6)
    tried = f"{keep} at every cost tried for a fix that does not work"
    if under and over and cost(under["scale"]) == cost(over["scale"]):  # Both turns read as one cost: say it once.
        return (f"{keep} for a fix that does not work only at {cost(under['scale'])} on top: with less, {instead(under)}; with "
                f"more, {instead(over)}.{tied}")
    if under and over:
        return (f"{tried}, from {cost(under['scale'])} to {cost(over['scale'])} on top: with less, {instead(under)}; with more, "
                f"{instead(over)}.{tied}")
    if under:
        return (f"{tried}, from {cost(under['scale'])} to {cost(TOP)} on top, the most tried; with less, {instead(under)}."
                f"{tied}")
    if over:
        return f"{tried}, from nothing to {cost(over['scale'])} on top; with more, {instead(over)}.{tied}"
    return f"{tried}, from nothing to {cost(TOP)} on top."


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

    def far(flip):  # Nearest first: max(s, 1/s) orders as the size of log(s) does, without the maths library. To six digits,
        # as the answer gives them, so of two as near the first by name is said, never the one the last bits favour.
        return float(f"{max(flip['scale'], 1 / flip['scale']):.6g}") if flip["scale"] > 0 else math.inf

    turns = sorted(found["flips"], key=lambda flip: (far(flip), flip["of"]))
    if turns:  # What it turns to comes from the same place as what is best now.
        flip, other = turns[0], "acting now" if best > 0 else "waiting"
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
        notes.insert(0, dict(asks=f"Could something not drawn be more common with one state of {say(x)} than the other, and change "
                                  f"the chance of {say(y)}, and how many times over each?", path=["hidden", "something_else"],
                             now=None, put={"affects": sorted([x, y]), "strength": {"common": "times as common",
                                                                                    "changes": "times the chance"}}))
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


def _left_out(job, got):
    """The combinations of the ranges' lows, middles and highs left out, of how many, and why: where what is seen could not
    happen, naming first a sign that could not be seen even on its own at every one of them, or where a group the effect
    needs would be empty. None where none were, or where the answer itself is unknown."""
    grid = got.get("grid", [])
    if job["kind"] == "diagnose":
        out, seen = [row["left_out"] for row in grid if isinstance(row, dict)], job["question"]["seen"]
        left, never = len(out), [name for name in seen if out and all(name in names for names in out)]
        why = (f"{_given({name: seen[name] for name in never}, _sayer(job))} could not be seen" if never else
               f"{_given(seen, _sayer(job))} could not be seen{' together' if len(seen) > 1 else ''}")
    elif job["kind"] == "effect" and got["found"]["fair"] is not None:
        left, why = sum(row[0] is None for row in grid), "a group the answer needs would be empty"
    else:
        return None
    return dict(left=left, tried=len(grid), why=why) if left else None


def _left_out_says(left):
    return (f"At {left['left']:,} of the {left['tried']:,} combinations of the ranges' lows, middles and highs, {left['why']}, so "
            f"{'that one was' if left['left'] == 1 else 'those were'} left out.")


def _effect_evidence(job, got):
    from ._pyagrum_run import _ratio, tipping

    ask, found, margins = job["question"], got["found"], got.get("margins")
    d, i, claim = ask["doing"], ask["instead"], ask["claim"]
    few, known = _few(job, margins), found["fair"] is not None
    value = found["fair"][d] - found["fair"][i] if known else None
    corners = [row for row in got.get("grid", []) if row[0] is not None]
    grid = [row[0] for row in corners]
    room = _room(value, None if few else margins and margins.get("fair"), grid and [min(grid), max(grid)])
    status, tip, bound = _status(value, room, claim), None, None
    strength = next((spec["strength"] for spec in job["hidden"].values() if spec["strength"]), None)
    if known:
        p1, p0 = found["fair"][d], found["fair"][i]
        tip = tipping(p1 / p0) if p0 > 0 and p1 > 0 else None
        if strength and found.get("bounded"):
            # Ding and VanderWeele bound the ratio, so the ratio is what is bounded: at the answer, at its margins and
            # across its ranges, each with its own shares in each group of what is held equal.
            ends = [found["bounded"]] + [row[3] for row in corners]
            if margins and margins.get("bounded") and not few:
                ends.append(margins["bounded"])
            bound = [min(math.inf if low is None else low for low, _ in ends),
                     max(math.inf if high is None else high for _, high in ends)]
            # The difference in points, as far as that ratio takes it with the chance among those instead left free.
            room = _room(value, room, [min(0.0, bound[0] - 1), max(0.0, 1 - 1 / bound[1])])
            # Against 0, a difference is above it just where the ratio is above 1. Against another number, it holds only
            # where it holds whatever the chance among those instead.
            status = _status(_ratio(p1, p0), bound, [claim[0], 1.0]) if claim[-1] == 0 else _status(value, room, claim)
        elif strength and ask["on"] in _below([tuple(arrow) for arrow in job["arrows"]], ask["of"]):
            # Worked out by a longer formula, which a cause of both left out of it can move past any strength. Where
            # nothing leads from x to y the answer is exact, and the strength changes nothing.
            status = "inconclusive"
    left = _left_out(job, got)
    says = _effect_says(job, found, margins, tip, bound, few) + (" " + _left_out_says(left) if left else "")
    if chosen := _chosen_says(job):
        says = f"{chosen} {says}"
    details = dict(says=says, question="effect", plain=found["plain"],
                   fair=found["fair"], difference=value, way=found["way"], hold=found.get("hold"), through=found.get("through"),
                   hold_sets=found.get("hold_sets"), never_hold=found.get("never_hold"), cannot=None if known else found["why"],
                   knowable_if_measured=found.get("knowable_if_measured"), unseen=found["unseen"], formula=found.get("formula"),
                   margins=margins, tipping=tip, bounded=bound, room=room, spread=found.get("spread"))
    shows = dict(kind="effect", drawing=_drawing(job), of=ask["of"], on=ask["on"], doing=d, instead=i, outcome=ask["outcome"],
                 words=ask["words"], plain=found["plain"], fair=found["fair"], way=found["way"], hold=found.get("hold"),
                 through=found.get("through"), threads=found["threads"], never_hold=found.get("never_hold"), cannot=not known,
                 measure=found.get("knowable_if_measured"), unseen=found["unseen"],
                 margins=None if few else margins and margins.get("fair"), redraws=margins and margins.get("used"), few=few,
                 tipping=tip, bounded=bound, pulls=got["pulls"])
    return value, room, details, shows, "inconclusive" if few else status


def _diagnose_evidence(job, got):
    ask, found, margins = job["question"], got["found"], got.get("margins")
    few, value = _few(job, margins), found["belief"][ask["claim"][0]]
    left, grid = _left_out(job, got), [row for row in got.get("grid", []) if not isinstance(row, dict)]
    room = _room(value, None if few else margins and margins.get("belief"),
                 grid and [min(r[0] for r in grid), max(r[0] for r in grid)])
    says = _diagnose_says(job, found, margins, few) + (" " + _left_out_says(left) if left else "")
    details = dict(says=says, question="diagnose", belief=found["belief"], now=found["now"],
                   first=found["first"], checks=found["checks"], flips=found["flips"], margins=margins, room=room,
                   first_in_ranges=sorted({r[1] or "none" for r in grid}) if grid else None)
    shows = dict(kind="diagnose", drawing=_drawing(job), cause=ask["cause"], seen=ask["seen"], unit=ask["unit"], belief=found["belief"],
                 now=found["now"], first=found["first"], checks=found["checks"], pulls=got["pulls"])
    return value, room, details, shows, "inconclusive" if few else _status(value, room, ask["claim"])


def _wait_evidence(job, got):
    ask, found = job["question"], got["found"]
    value, grid = found["saving"], got.get("grid", [])
    room = _room(value, grid and [min(r[0] for r in grid), max(r[0] for r in grid)])
    details = dict(says=_wait_says(job, found), question="wait", plan=found["plan"], plans=found["plans"], cost=found["cost"],
                   saving=value, flips=found["flips"], room=room, first_in_ranges=sorted({r[1] for r in grid}) if grid else None)
    shows = dict(kind="wait", act=ask["act"], risk=ask["risk"], periods=ask["periods"], chance=ask["chance"], act_cost=ask["act_cost"],
                 wrong_cost=ask["wrong_cost"], gain=ask["gain"], after=ask["after"], discount=ask["discount"], unit=ask["unit"],
                 plans=found["plans"], plan=found["plan"], flips=found["flips"])
    return value, room, details, shows, _status(value, room, ask["claim"])


def _rule(job):
    """Whether what an effect is on has a chance of 0 or 1 in every row, stated for each combination of its causes: a rule,
    such as a truth table being tried, and never a measured chance."""
    y = job["question"]["on"] if job["kind"] == "effect" else None
    table = job["stated"].get(y)
    return bool(table and any(b == y for _, b in job["arrows"])
                and all(value in (0.0, 1.0) for row in table for value in row))


def _evened(job):
    """The other causes of what an effect is on, where each is stated as an even split: chances chosen to say nothing."""
    ask = job["question"]
    x, y = ask["of"], ask["on"]
    others = sorted(name for name in job["things"] if name not in (x, y) and y in _below(job["arrows"], name))
    even = others and all(name in job["stated"] and all(max(row) - min(row) < 1e-6 for row in job["stated"][name])
                          for name in others)
    return others if even else []


def _chosen_says(job):
    """That the effect follows from a rule, or from chances chosen beside even splits, and not from anything measured,
    with which chances would give it a size. Empty where neither holds."""
    ask, say = job["question"], _sayer(job)
    y, others, rule = ask["on"], _evened(job), _rule(job)
    names, one = _listed(map(say, others)), len(others) == 1
    split = f"{'is an even split' if one else 'are even splits'}"
    size = (f"give {'it' if one else 'them'} the chance the question, a source read this turn or what is usual puts on it "
            "to size it.")
    if rule:
        says = (f"Every chance of {say(y)} given its causes is 0 or 1: a rule, not a measured chance, so what follows is what "
                "that rule makes of the other numbers given, not a measured effect.")
        return says + (f" {_cap(names)} {split}, so the size is chosen too: {size}" if others else "")
    if others and job["counts"] is None:
        return (f"Nothing was counted and {names} {split}, so the size of what follows comes from the chances stated for "
                f"{say(y)} and from numbers chosen to say nothing, not a measured effect: {size}")
    return ""


def _limits(job, got):
    if job["kind"] == "wait":
        notes = ["The plan follows the chances and costs as given. It cannot know that they are right."]
    elif job["kind"] == "diagnose":
        notes = ["The drawing is a belief: a cause it leaves out can never be found, and a wrong arrow makes a check look worth "
                 "more or less than it is. Check the drawing."]
    else:
        notes = ["The arrows are a belief: one forgotten common cause can make a wrong answer look solid. Check the drawing."]
    if _rule(job):
        notes.append(f"The chances of {_sayer(job)(job['question']['on'])} are all 0 or 1, a rule stated rather than measured: "
                     "the effect follows from that rule, and holds only as far as the rule does.")
    if job["counts"] is not None:
        margins = got.get("margins") or dict(used=0, tried=1000)
        notes.append(f"Margins come from redrawing the counts {margins['tried']:,} times, of which {margins['used']:,} kept "
                     "somebody in every group the answer needs and were used. They cannot show what the counts leave out.")
    elif job["kind"] != "wait":
        notes.append("The chances are stated, not counted, so the answer has no margin beyond the ranges given.")
    if job["ranges"]:
        left = _left_out(job, got)
        notes.append("Each range was tried at its low, middle and high, with every other range at each of its own." + (
            f" At {left['left']:,} of those {left['tried']:,} combinations, {left['why']}, and "
            f"{'it was' if left['left'] == 1 else 'they were'} left out." if left else ""))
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
    evidence = dict(effect=_effect_evidence, diagnose=_diagnose_evidence, wait=_wait_evidence)[job["kind"]]
    value, room, details, shows, status = evidence(job, got)
    details |= dict(claim=job["question"]["claim"], leans_on=_leans(job, got["found"]), version=got["version"], work=job["work"],
                    ranges=[{key: spec[key] for key in ("what", "low", "mid", "high")} for spec in job["ranges"]])
    # As many digits as the sentence's: the form writes amounts from these, such as where the choice turns.
    shown = json.dumps(tidy(shows), allow_nan=False)
    if len(shown.encode()) > SHOWN:
        shown = json.dumps(tidy(dict(kind=shows["kind"], drawing=shows.get("drawing"), dropped=True)), allow_nan=False)
    return Evidence(NAME, claim.id, KIND, status, tidy(details) | dict(shows=json.loads(shown)), _limits(job, got))


# Words any made-up cause would carry, which never show that the question or a source named it.
_GENERIC = frozenset("""a an and any background both but by can cause causes common confounder confounders confounding
could drive driver drives effect else factor factors for from hidden in influence influences it latent of on or other
shared signal something that the third thing to unknown unmeasured unnamed unobserved unseen variable what which
""".split())


def _named(name, label, told):
    """Whether the question or a source read this turn names a cause: by any word of its name or of the reader's words
    for it that a made-up cause would not carry anyway, plurals and endings aside."""
    said = set(re.findall(r"[a-z]+", told.lower()))
    for word in set(re.findall(r"[a-z]+", f"{name.replace('_', ' ')} {label}".lower())) - _GENERIC:
        stem = word[:max(3, len(word) - 2)]
        if len(word) >= 3 and any(seen.startswith(stem) for seen in said):
            return True
    return False


def _even(row):
    """Whether a row of chances is an even split, each state as likely as the next, any range sitting at its middle."""
    chances = row.get("chances") if isinstance(row, dict) else None
    if not isinstance(chances, dict) or not chances:
        return False
    for value in chances.values():
        if isinstance(value, dict):
            low, high = value.get("low"), value.get("high")
            if not all(type(end) in (int, float) for end in (low, high)):
                return False
            best = value.get("best", (low + high) / 2)
            if type(best) not in (int, float) or abs(best - (low + high) / 2) > 1e-6:
                return False
            value = best
        if type(value) not in (int, float) or abs(value - 1 / len(chances)) > 1e-6:
            return False
    return True


def hollow(claim, asked):
    """An effect asked with nothing counted, of chances that are all even splits or beside a cause nobody measured that
    neither the question nor a source read this turn names. Its answer follows from how it was built: even splits say
    nothing, and an unnamed cause of both things makes the effect impossible to tell. A strength bounds the effect, so
    it answers either way, and so does the same drawing without the cause beside it, which shows what the cause
    changes."""
    binding = (claim.get("parameters") or {}).get(NAME)
    effect = binding.get("effect") if isinstance(binding, dict) else None
    if not isinstance(effect, dict) or "counts" in binding:
        return None
    chances = binding.get("chances")
    if isinstance(chances, list) and chances and all(map(_even, chances)):
        return Hollow("Every chance in this pyAgrum binding is an even split and nothing was counted, so what it finds "
                      "about the effect follows from numbers chosen to say nothing. Give each chance the value the "
                      "question, a source read this turn or what is usual puts on it, saying which, with a range where "
                      "you are unsure, or give counts. If nobody knows them, look them up before you bind.")
    hidden, labels = binding.get("hidden"), binding.get("labels")
    labels = labels if isinstance(labels, dict) else {}
    beside = [(other.get("parameters") or {}).get(NAME) for other in asked.claims if other is not claim]
    beside = [other for other in beside if isinstance(other, dict) and isinstance(other.get("effect"), dict)
              and (other["effect"].get("of"), other["effect"].get("on")) == (effect.get("of"), effect.get("on"))]
    for name, spec in (hidden.items() if isinstance(hidden, dict) else ()):
        label = labels.get(name) if isinstance(labels.get(name), str) else ""
        if ((isinstance(spec, dict) and spec.get("strength") is not None) or _named(str(name), label, asked.told)
                or any(name not in (other.get("hidden") or {}) for other in beside)):
            continue
        return Hollow(f"pyAgrum's hidden cause {label or str(name).replace('_', ' ')} is named neither in the question nor "
                      "in a source read this turn, and nothing was counted, so its finding that the effect cannot be told "
                      "is built in. Keep it only with a source that names it, read this turn, or with a strength, or send "
                      "beside this claim the same drawing without it, so the reader sees what it changes.")
    return None


CARD = Card(name=NAME, kind=KIND, order=70, library=LIBRARY, asks=ASKS, always=ALWAYS, cannot=CANNOT, run=run, binding=FORMAT,
            guide=GUIDE, hosted=False, packages=("pyagrum",), hollow=hollow)
