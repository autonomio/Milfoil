"""AEON: why does it keep happening? What keeps itself going, and which one lasting change ends it.

The agent draws arrows from the story: this pushes that up (->), this holds it down (-|), each with who said so. Where the
person knows how the arrows into one thing combine, a rule says so. The rest is left open, and AEON tries every way the
arrows could combine that fits their signs. It finds where things can come to rest, and what holding one thing on or off
for good does to that. Every number it returns counts ways the arrows could combine. None of them is a chance.

Milfoil checks the binding and writes the AEON text itself, then runs AEON in a process of its own (_aeon_run.py).
"""

import contextlib
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from importlib import metadata, util
from itertools import product
import json
from math import comb, cos, pi, sin
import os
from pathlib import Path
import re
import selectors
import signal
import site
import subprocess
import sys
import tempfile
import time

from .. import usage
from ..solver_evidence import Claim, Evidence
from . import Card, Hollow


ENGINE = "biodivine_aeon"
VERSION = "1.4.2"  # The version this solver was built and tested against. pyproject.toml and constraints.txt pin it.
KIND = "dynamics"

# Size limits, found by test (see tests/test_solver_aeon.py). Beyond them the binding is refused before anything runs.
THINGS = 14
ARROWS = 40
INTO = 4  # Arrows into one thing whose rule is left open. Five would allow 6,894 rules for that thing alone.
WAYS = 1 << 20
# Reaching either limit stops the process and returns an error, so neither ever changes an answer. Inputs within the
# size limits stay far below both.
SECONDS, MEMORY = 120, 2 << 30
# A process that ignores the first stop is stopped GRACE seconds of computing later: by the system where it enforces the
# hard limit, and from here where it does not, as on macOS.
GRACE = 5
# For faults only, so that neither ever changes an answer either. What AEON writes is read up to ANSWER bytes: its
# answers within the size limits stay under 0.2 MB. A process that for IDLE seconds neither computes nor waits for its
# turn to is blocked, and taken to be stuck. One that computes or waits to, however slowly on a busy machine, is never
# cut short by the clock; only SECONDS of computing stop it.
ANSWER, IDLE = 16 << 20, 120
LOOPS = 40  # Loops listed. Every loop is still counted, up to the search limit below.
# Steps of the search for loops, as a guard: no drawing within the limits above is known to need them all. The hardest
# found, by a long search over drawings of 14 things and 40 arrows, takes 132,617 steps (tests/test_solver_aeon.py).
SEARCH = 200_000
# Each arrow is also left out once, to show which arrow the answer leans on, while the drawing stays this small.
VARIANT_WAYS, VARIANT_THINGS = 4096, 10
# The main risk, said in every result.
RISK = "The arrows are as told, and these numbers count ways the arrows could combine, not how likely anything is."

ASKS = "Why does it keep happening?"
ALWAYS = ("Always finds the loops that keep it going, and the one lasting change that ends it, in how many of the ways the "
          "arrows could combine.")
CANNOT = "Can't give a chance."
BINDING = (
    'arrows: 1 to 40 of {"arrow":"a -> b" (a pushes b up) or "a -| b" (a holds b down), with ? after the arrow, as in '
    '"a ->? b", when it may not matter at all,"basis":"told" (the person said so), "read" (a source read this turn) or '
    '"usual" (what is usual in the world),"source":their words or the source, with "alone":true only when the story says '
    'this arrow on its own starts its target (->) or stops it (-|) whatever the others do, or "needed":true (-> only) '
    'when the target can be on only while this is on}. A name is up to 40 letters, digits and _, a letter first, not '
    'starting f_; up to 14 things, and up to 4 arrows into a thing whose rule is left open. '
    'rules (optional) maps a thing to {"rule":"all" (it needs every arrow in), "any" (one is enough) or a rule over its own '
    'arrows such as "criticised | long_hours" with !, &, | and brackets,"basis":...,"source":...}, and then no arrow into '
    'that thing is marked ?, alone or needed. outside maps every thing '
    'no arrow points into to "open" (tries on and off) or {"is":true or false,"basis":...,"source":...}. trouble and calm '
    'are {"called":a few of the reader\'s words that name it inside a sentence, in lower case and without commas, such as '
    '"the fight","when":{thing:true or false}}; calm differs from the trouble on at least one thing. '
    'The statement is "<what is called trouble> keeps going".')
GUIDE = """AEON: why does it keep happening?
- Asks: what keeps itself going, and which one lasting change would end it?
- Must find out first: every push the story tells, as an arrow with who said so, and the one or two it leaves out. Ask
  what outside the drawing pushes the trouble, and say in outside whether it is on, off or not known ("open").
- Goes as deep as: every way the arrows could combine that fits their signs, from every start, with each thing held on and
  held off for good.
- Always brings back: the loops that keep it going, and the one lasting change that ends it from anywhere, in how many of
  the ways. Where no one change works in every way, it says so, and names the best two together where they do better.
- Going through the motions: drawing only the loop the person already named. Writing rules nobody stated, so that only
  one way is left. Arrows without a loop for a question about a loop or feedback, which Milfoil sends back.
- How to draw: each thing is a state that is on or off, named for its on side (shut_down, not mood; dry_spell, not
  no_rain). Give a rule only when someone said how the arrows into a thing combine; leave it out and every way is tried.
  When the story says one push alone is enough to start or stop a thing ("with the heating on, the damp never comes
  back"), mark that arrow alone; when a thing can only happen while another is there ("no damp without a leak"), mark
  that arrow needed. A rule already says how its arrows combine, so no arrow into a thing with a rule is marked alone,
  needed or ?. The rest stay open. Mark an arrow ? when it may not matter. trouble names the one to three things that
  make it the trouble; calm says what is different when it is over.
- When the topic resists, a rent that rises every year: no loop runs through it, so it lasts only while something
  outside holds it, and AEON says so.
- Limit: each thing is on or off, and every way the arrows could combine counts once. "12 of 16" counts ways. It is never
  a chance, and must never be written as one."""

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
_ARROW = re.compile(rf"[ \t]*({_NAME.pattern})[ \t]*(->|-\|)(\?)?[ \t]*({_NAME.pattern})[ \t]*")
_BASES = {"told": "told by the person", "read": "read in a source this turn", "usual": "what is usual in the world"}
_TOKEN = re.compile(r"\s*(?:(\()|(\))|(!)|(&)|(\|)|([A-Za-z][A-Za-z0-9_]*))")


@dataclass(frozen=True)
class Arrow:
    source: str
    target: str
    sign: int  # +1 pushes up, -1 holds down
    doubted: bool  # True: it may also not matter at all
    basis: str
    said: str
    alone: bool = False  # True: on its own it is enough to start the target (->) or to stop it (-|)
    needed: bool = False  # True (-> only): the target can be on only while this is on

    @property
    def decides(self):
        """Whether this arrow on its own starts its target, stops it, or neither."""
        return "start" if self.alone and self.sign > 0 else "stop" if self.alone or self.needed else None

    @property
    def literal(self):
        """The arrow's part in its target's rule where it decides on its own, in AEON's syntax."""
        return self.source if self.sign > 0 else f"!{self.source}"

    @property
    def text(self):
        return f"{self.source} {'->' if self.sign > 0 else '-|'}{'?' if self.doubted else ''} {self.target}"


@dataclass(frozen=True)
class Drawing:
    things: tuple  # In order of first appearance.
    arrows: tuple
    rules: dict  # thing -> (tree, basis, source, words as given)
    outside: dict  # thing -> True, False or None for open, with basis and source
    trouble: dict
    calm: dict
    called: dict  # "trouble" and "calm" -> the reader's words for them


def label(name):
    return name.replace("_", " ")


def _object(value, what, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= {*required, *optional}:
        extra = f", and optionally {', '.join(optional)}" if optional else ""
        raise ValueError(f"{what} needs {', '.join(required)}{extra}")
    return value


def _text(value, what, longest=200):
    if not isinstance(value, str) or not value.strip() or len(value) > longest:
        raise ValueError(f"{what} must be text of 1 to {longest} characters")
    return " ".join(value.split())


def _name(value, what="A thing"):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or value.startswith("f_") or value.lower() in ("true", "false"):
        raise ValueError(f"{what} {str(value)[:60]!r} cannot be a name. Use up to 40 letters, digits and underscores, starting "
                         "with a letter, not with f_ and not true or false, such as shut_down")
    return value


def _basis(row, what):
    basis = row.get("basis")
    if basis not in _BASES:
        raise ValueError(f"{what} needs basis: told (the person said so), read (a source read this turn) or usual (what is "
                         "usual in the world)")
    return basis, _text(row.get("source"), f"{what} source")


def _arrow(row, i):
    what = f"Arrow {i + 1}"
    _object(row, what, ("arrow", "basis", "source"), ("alone", "needed"))
    for key in ("alone", "needed"):
        if key in row and type(row[key]) is not bool:
            raise ValueError(f"{what} {key} must be true or false")
    match = isinstance(row["arrow"], str) and _ARROW.fullmatch(row["arrow"])
    if not match:
        raise ValueError(f"{what} must read like shut_down -> left_out (pushes it up) or evenings_together -| left_out (holds "
                         "it down), with ? after the arrow, as in a ->? b, when it may not matter at all. If nobody knows "
                         "which way it pushes, send one claim with each")
    source, kind, doubted, target = match.groups()
    _name(source, f"{what}: the thing")
    _name(target, f"{what}: the thing")
    if doubted and (row.get("alone") or row.get("needed")):
        raise ValueError(f"{what} is marked ? (it may not matter) and also says it decides on its own. Keep one")
    if row.get("alone") and row.get("needed"):
        raise ValueError(f"{what} is marked both alone and needed. alone: this on its own starts or stops the target; "
                         "needed: the target can be on only while this is on. Keep the one the story says")
    if row.get("needed") and kind != "->":
        raise ValueError(f"{what}: needed is for an arrow that pushes up (->), when the target can be on only while this is "
                         "on. For an arrow that holds down, say alone if it stops the target on its own")
    return Arrow(source, target, 1 if kind == "->" else -1, bool(doubted), *_basis(row, what), alone=row.get("alone", False),
                 needed=row.get("needed", False))


def _parse_rule(text, inputs):
    """A rule over the arrows into one thing, with ! & | and brackets. Nothing in it is executed."""
    tokens, position = [], 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match or match.end() == position:
            if text[position:].strip():
                raise ValueError(f"cannot read {text[position:position + 20]!r}. Use names, !, &, | and brackets")
            break
        tokens.append(match.group(match.lastindex))
        position = match.end()
    if not tokens or len(tokens) > 200:
        raise ValueError("write a rule of 1 to 200 parts")
    at = [0]

    def peek():
        return tokens[at[0]] if at[0] < len(tokens) else None

    def take():
        at[0] += 1
        return tokens[at[0] - 1]

    def either():
        node = both()
        while peek() == "|":
            take()
            node = ("|", node, both())
        return node

    def both():
        node = single()
        while peek() == "&":
            take()
            node = ("&", node, single())
        return node

    def single():
        token = take() if peek() is not None else None
        if token == "!":
            return ("!", single())
        if token == "(":
            node = either()
            if peek() != ")":
                raise ValueError("a bracket is not closed")
            take()
            return node
        if token in ("true", "false"):
            return ("const", token == "true")
        if token is None or token in ("&", "|", ")"):
            raise ValueError("a name or a bracket is missing")
        if token not in inputs:
            raise ValueError(f"{token} has no arrow into this thing. A rule can use only {', '.join(inputs) or 'nothing'}")
        return ("var", token)

    tree = either()
    if peek() is not None:
        raise ValueError(f"cannot read the rule from {peek()!r} on")
    return tree


def _evaluate(tree, values):
    kind = tree[0]
    if kind == "var":
        return values[tree[1]]
    if kind == "const":
        return tree[1]
    if kind == "!":
        return not _evaluate(tree[1], values)
    a, b = _evaluate(tree[1], values), _evaluate(tree[2], values)
    return a and b if kind == "&" else a or b


def _written(tree):
    """The rule in AEON's own syntax, written from the checked tree."""
    kind = tree[0]
    if kind == "var":
        return tree[1]
    if kind == "const":
        return "true" if tree[1] else "false"
    if kind == "!":
        return f"!{_written(tree[1])}"
    return f"({_written(tree[1])} {kind} {_written(tree[2])})"


def _rule(thing, row, into):
    what = f"The rule for {thing}"
    _object(row, what, ("rule", "basis", "source"))
    words = _text(row["rule"], what, 400)
    words = words.lower() if words.lower() in ("all", "any") else words
    if any(arrow.doubted for arrow in into):
        raise ValueError(f"{what} rests on an arrow marked ? (it may not matter). Drop the ? or leave the rule out")
    if any(arrow.decides for arrow in into):
        raise ValueError(f"{what} already says how every arrow into it combines, so no arrow into it can be marked alone or "
                         "needed")
    inputs = [arrow.source for arrow in into]
    if words in ("all", "any"):
        literal = [("var", a.source) if a.sign > 0 else ("!", ("var", a.source)) for a in into]
        tree = literal[0]
        for part in literal[1:]:
            tree = ("&" if words == "all" else "|", tree, part)
    else:
        try:
            tree = _parse_rule(words, inputs)
        except ValueError as error:
            raise ValueError(f"{what}: {error}") from None
    # The rule on every row of its inputs, worked out once. In row r, input i is on where bit k - 1 - i of r is set.
    k = len(inputs)
    table = [_evaluate(tree, dict(zip(inputs, values))) for values in product((False, True), repeat=k)]
    for i, arrow in enumerate(into):
        bit = 1 << (k - 1 - i)
        flips = [(table[r], table[r | bit]) for r in range(1 << k) if not r & bit]
        if not any(low != high for low, high in flips):
            raise ValueError(f"{what} never uses {arrow.source}, but the arrow {arrow.text} says it matters. Use it, "
                             "or mark the arrow ? if it may not matter")
        wrong = any(low and not high for low, high in flips) if arrow.sign > 0 else any(not low and high for low, high in flips)
        if wrong:
            raise ValueError(f"{what} lets {arrow.source} {'hold it down' if arrow.sign > 0 else 'push it up'}, but the arrow "
                             f"{arrow.text} says it {'pushes it up' if arrow.sign > 0 else 'holds it down'}")
    return tree, *_basis(row, what), words


# Words that start a name but read in lower case inside a sentence, where every name the reader gave is placed.
_LEADING = {"the", "a", "an", "my", "our", "your", "his", "her", "their", "its", "this", "that", "these", "those"}


def _inside(words):
    """A name as it reads inside a sentence: a leading article or possessive in lower case, the rest as given."""
    first, space, rest = words.partition(" ")
    if first.lower() in _LEADING and first[:1].isupper() and first[1:] in ("", first[1:].lower()):
        return first.lower() + space + rest
    return words


def _state(value, what, things):
    _object(value, what, ("called", "when"))
    called = _inside(_text(value["called"], f"{what} called", 60))
    when = value["when"]
    if not isinstance(when, dict) or not when:
        raise ValueError(f"{what} when maps one or more things to true (on) or false (off)")
    for name, on in when.items():
        if name not in things:
            raise ValueError(f"{what} names {str(name)[:60]}, which no arrow goes into or out of")
        if type(on) is not bool:
            raise ValueError(f"{what}: {name} must be true (on) or false (off)")
    return called, dict(when)


_DEDEKIND = (2, 3, 6, 20, 168, 7581)  # Rules of 0 to 5 inputs that move with each input one way only, constants included.


@cache
def _count_forms(signs, doubted):
    """How many rules fit arrows with these signs into one thing: each arrow moves it only its own way, and matters unless
    it is doubted. Signs do not change the count. Rules that move with their inputs one way are counted by the Dedekind
    numbers, and those that leave out a needed input are taken away by inclusion and exclusion."""
    k, needed = len(signs), sum(not d for d in doubted)
    return sum((-1) ** j * comb(needed, j) * _DEDEKIND[k - j] for j in range(needed + 1))


def _open_forms(into):
    """How many rules fit the arrows into one thing. Arrows marked alone or needed are fixed: the rest combine in every way
    that fits, except the one that would leave those arrows with nothing to decide."""
    rest = [arrow for arrow in into if not arrow.decides]
    count = _count_forms(tuple(a.sign for a in rest), tuple(a.doubted for a in rest))
    if any(arrow.decides for arrow in into) and all(a.doubted for a in rest):
        count -= 1
    return count


def ways(drawing):
    """How many ways the arrows could combine, counted before AEON runs."""
    total = 1
    for thing in drawing.things:
        into = [arrow for arrow in drawing.arrows if arrow.target == thing]
        if not into:
            total *= 2 if drawing.outside[thing][0] is None else 1
        elif thing not in drawing.rules:
            total *= _open_forms(into)
    return total


def binding(parameters):
    """Check an agent's binding strictly, before anything runs. Every unknown must be declared."""
    _object(parameters, "The aeon binding", ("arrows", "trouble", "calm"), ("rules", "outside"))
    rows = parameters["arrows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= ARROWS:
        raise ValueError(f"Draw 1 to {ARROWS} arrows. For a larger story keep the arrows that matter most")
    arrows = tuple(_arrow(row, i) for i, row in enumerate(rows))
    things = tuple(dict.fromkeys(name for arrow in arrows for name in (arrow.source, arrow.target)))
    if len(things) > THINGS:
        raise ValueError(f"The arrows join {len(things)} things. AEON takes up to {THINGS} here. Merge things that always go "
                         "together, or leave out the ones furthest from the trouble")
    for name in things:
        # AEON's words write a thing that is off as "no ...", so no_rain would read the same as rain off.
        twin = next((other for other in things if name[:3].lower() == "no_" and other.lower() == name[3:].lower()), None)
        if twin:
            raise ValueError(f"{name} would read the same as {twin} off, which is written \"no {label(twin)}\". Name {name} "
                             f"for what it is when on, as dry_spell for no_rain, or draw only {twin}")
    pairs = [(arrow.source, arrow.target) for arrow in arrows]
    if len(set(pairs)) != len(pairs):
        twice = next(pair for pair in pairs if pairs.count(pair) > 1)
        raise ValueError(f"There are two arrows from {twice[0]} to {twice[1]}. Keep one, the way it really pushes")
    rules = {}
    given = parameters.get("rules", {})
    if not isinstance(given, dict):
        raise ValueError('rules maps a thing to {"rule":"all" or "any" or a rule such as "criticised | long_hours",'
                         '"basis":...,"source":...}')
    for thing, row in given.items():
        if thing not in things:
            raise ValueError(f"rules names {str(thing)[:60]}, which no arrow goes into or out of")
        into = [arrow for arrow in arrows if arrow.target == thing]
        if not into:
            raise ValueError(f"Nothing points into {thing}, so it has no rule. Say in outside whether it is on, off or open")
        rules[thing] = _rule(thing, row, into)
    outside = {}
    stated = parameters.get("outside", {})
    if not isinstance(stated, dict):
        raise ValueError('outside maps each thing nothing points into to "open" or {"is":true or false,"basis":...,"source":...}')
    for thing in stated:
        if thing not in things:
            raise ValueError(f"outside names {str(thing)[:60]}, which no arrow goes into or out of")
        if any(arrow.target == thing for arrow in arrows):
            raise ValueError(f"Arrows point into {thing}, so the drawing decides it. Leave it out of outside")
    for thing in things:
        if any(arrow.target == thing for arrow in arrows):
            continue
        if thing not in stated:
            raise ValueError(f"Nothing points into {thing}. Say in outside whether it is on (true), off (false) or \"open\", "
                             "which tries both")
        row = stated[thing]
        if row == "open":
            outside[thing] = (None, None, None)
        else:
            if not isinstance(row, dict):
                raise ValueError(f'outside {thing} must be "open", which tries both, or {{"is":true or false,"basis":...,"source":...}}')
            _object(row, f"outside {thing}", ("is", "basis", "source"))
            if type(row["is"]) is not bool:
                raise ValueError(f"outside {thing} is must be true (on) or false (off), or write \"open\" in place of the object")
            outside[thing] = (row["is"], *_basis(row, f"outside {thing}"))
    for thing in things:
        into = [arrow for arrow in arrows if arrow.target == thing]
        if {arrow.decides for arrow in into} >= {"start", "stop"}:
            raise ValueError(f"Into {thing} one arrow on its own starts it and another on its own stops it. Say which wins in a "
                             f"rule for {thing}, or keep only one kind")
        rest = [arrow for arrow in into if not arrow.decides]
        if len(rest) > INTO and thing not in rules:
            raise ValueError(f"{len(rest)} arrows go into {thing} with how they combine left open. AEON takes up to {INTO}. "
                             "Give its rule, such as \"all\" or \"any\", mark the arrows that decide on their own, or "
                             "keep the arrows that matter most")
    trouble, calm = (_state(parameters[key], key, things) for key in ("trouble", "calm"))
    if not any(name in calm[1] and calm[1][name] != on for name, on in trouble[1].items()):
        raise ValueError("No state may be both the trouble and calm, so calm must differ from the trouble on at least one thing")
    drawing = Drawing(things, arrows, rules, outside, trouble[1], calm[1], dict(trouble=trouble[0], calm=calm[0]))
    count = ways(drawing)
    if count > WAYS:
        widest = max(things, key=lambda t: (sum(a.target == t and not a.decides for a in arrows) * (t not in rules),
                                            -things.index(t)))
        raise ValueError(f"These arrows could combine in {count:,} ways, more than the {WAYS:,} AEON takes here. Give the rule for "
                         f"{widest}, which has the most arrows in, or keep fewer arrows")
    return drawing


def _rest(into):
    """The arrows into one thing that do not decide on their own, by name, in AEON's own order."""
    return sorted(arrow.source for arrow in into if not arrow.decides)


def aeon_text(drawing, leave_out=None):
    """The drawing in AEON's plain format, written by Milfoil from the checked binding. leave_out drops one arrow; then the
    text is None where that leaves a thing with no arrows at all, or a written rule without one of its inputs."""
    arrows = [arrow for i, arrow in enumerate(drawing.arrows) if i != leave_out]
    if {name for a in arrows for name in (a.source, a.target)} != set(drawing.things):
        return None
    lines = [arrow.text for arrow in arrows]
    for thing in drawing.things:
        into = [arrow for arrow in arrows if arrow.target == thing]
        if thing in drawing.rules:
            tree, _, _, words = drawing.rules[thing]
            if words in ("all", "any") and into:
                literal = [a.source if a.sign > 0 else f"!{a.source}" for a in into]
                lines.append(f"${thing}: " + (" & " if words == "all" else " | ").join(literal))
            elif words not in ("all", "any"):
                if len(into) < sum(arrow.target == thing for arrow in drawing.arrows):
                    return None
                lines.append(f"${thing}: {_written(tree)}")
            # A thing that loses every arrow into it becomes an outside thing left open.
        elif any(arrow.decides for arrow in into):
            # What decides on its own is written out; the rest is a rule AEON tries in every form that fits.
            deciding, rest = [a for a in into if a.decides], _rest(into)
            call = [f"f_{thing}({', '.join(rest)})"] if rest else []
            joint = " | " if deciding[0].decides == "start" else " & "
            lines.append(f"${thing}: " + joint.join([a.literal for a in deciding] + call))
        elif thing in drawing.outside and drawing.outside[thing][0] is not None:
            lines.append(f"${thing}: {'true' if drawing.outside[thing][0] else 'false'}")
    return "\n".join(lines) + "\n"


def _variant(drawing, i):
    """The drawing without arrow i, or None where that cannot be drawn."""
    return aeon_text(drawing, leave_out=i)


def loops(drawing):
    """Every loop in the drawing, each once, from its earliest thing, those through the trouble first. Returns the loops
    and whether the search finished; a search stopped at its limit returns the loops it had found."""
    order = {name: i for i, name in enumerate(drawing.things)}
    out = {name: [] for name in drawing.things}
    for i, arrow in enumerate(drawing.arrows):
        out[arrow.source].append((arrow.target, i))
    found, steps, complete = [], 0, True
    for start in drawing.things:
        stack = [(start, [start], [], iter(out[start]))]
        while stack:
            node, path, used, nexts = stack[-1]
            step = next(nexts, None)
            if step is None:
                stack.pop()
                continue
            steps += 1
            if steps > SEARCH:
                complete = False
                break
            target, arrow = step
            if target == start:
                found.append((tuple(path), tuple(used + [arrow])))
            elif order[target] > order[start] and target not in path:
                stack.append((target, path + [target], used + [arrow], iter(out[target])))
        if not complete:
            break
    rows, first = [], list(drawing.trouble)
    for path, used in found:
        # Each loop reads from the first thing of the trouble it runs through, so it starts where the reader looks.
        turn = min((first.index(name), i) for i, name in enumerate(path) if name in drawing.trouble)[1] if any(
            name in drawing.trouble for name in path) else 0
        path, used = path[turn:] + path[:turn], used[turn:] + used[:turn]
        sign = 1
        for arrow in used:
            sign *= drawing.arrows[arrow].sign
        rows.append(dict(things=list(path), arrows=list(used), sign=sign,
                         doubted=any(drawing.arrows[arrow].doubted for arrow in used),
                         guessed=sum(drawing.arrows[arrow].doubted or drawing.arrows[arrow].basis == "usual" for arrow in used),
                         trouble=sum(name in drawing.trouble for name in path)))
    # The loops through the trouble first, so that a list cut short still holds them.
    rows.sort(key=lambda row: not row["trouble"])
    return rows, complete


def _main(rows):
    """The loop that keeps the trouble going: a pushing loop through most of the trouble, then the one with the fewest
    arrows that were guessed or doubted, then the shortest, then the first."""
    feeding = [i for i, row in enumerate(rows) if row["trouble"] and row["sign"] > 0]
    feeding = feeding or [i for i, row in enumerate(rows) if row["trouble"]]
    return min(feeding, key=lambda i: (-rows[i]["trouble"], rows[i]["guessed"], len(rows[i]["things"]), i), default=None)


def _layout(drawing, rows, main):
    """Places on a circle, the main loop first and in its own order, so it reads as one turn round."""
    first = list(rows[main]["things"]) if main is not None else []
    order = first + [name for name in drawing.things if name not in first]
    places = {}
    for i, name in enumerate(order):
        angle = -pi / 2 + 2 * pi * i / len(order)
        places[name] = (round(0.5 + 0.42 * cos(angle), 4), round(0.5 + 0.42 * sin(angle), 4))
    return places


def _usage(pid):
    """What a process holds now, in bytes, the seconds it has computed so far, and whether it is computing or waiting for
    its turn to; None once it is gone."""
    try:
        memory = int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return memory, (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"), fields[0] == "R"
    except OSError:
        if (seen := usage.darwin(pid)) is not None:
            return seen.held, seen.seconds, seen.running
        shown = usage.shown(pid, "rss=,time=,state=")
        if len(shown) != 3:
            return None
        days, _, clock = shown[1].rpartition("-")
        seconds = 0.0
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part)
        return int(shown[0]) * 1024, seconds + 86_400 * int(days or 0), shown[2].startswith("R")


def _child():
    """AEON's own process: the file beside this one."""
    return Path(__file__).with_name("_aeon_run.py")


def _watch(process, given):
    """Give AEON the job and read what it writes, watching its memory and its computing every half second. Returns its
    answer as written, the end of what it said on its error stream, why it was stopped from here (None where it ended by
    itself), and the seconds it computed."""
    answer, said, sent = bytearray(), bytearray(), 0
    watch = selectors.DefaultSelector()
    for pipe, end in ((process.stdin, "job"), (process.stdout, "answer"), (process.stderr, "said")):
        os.set_blocking(pipe.fileno(), False)
        watch.register(pipe.fileno(), selectors.EVENT_WRITE if end == "job" else selectors.EVENT_READ, end)

    def read(key):
        """One read from AEON, of 64 KB at most; False at the end of its stream, or where nothing more is waiting."""
        try:
            chunk = os.read(key.fd, 1 << 16)
        except BlockingIOError:
            return False
        if not chunk:
            watch.unregister(key.fd)
            return False
        if key.data == "answer":
            answer.extend(chunk)
        else:
            said.extend(chunk)
            del said[:-4096]  # Only the end of it is ever shown.
        return True
    computed, moved, looked = 0.0, time.monotonic(), 0.0
    try:
        while True:
            # Once both its streams have ended it is about to be gone, so look for that often.
            reading = any(key.data != "job" for key in watch.get_map().values())
            for key, _ in watch.select(0.5 if reading else 0.02):
                if key.data != "job":
                    read(key)
                    continue
                try:
                    sent += os.write(key.fd, given[sent:sent + (1 << 16)])
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    sent = len(given)
                if sent >= len(given):
                    watch.unregister(key.fd)
                    process.stdin.close()
            if len(answer) > ANSWER:
                return answer, said, "long", computed
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                # It has ended, so all it wrote is waiting: no more than a pipe holds, 64 KB on macOS and 1 MB at most
                # on Linux, which 16 reads take whole. Nothing that outlives it is waited for, nor read for long:
                # something it left behind can write on in pieces of any size, at any pace, so each stream is read 16
                # times more at most. A cap in bytes would let one byte at a time hold the desk for a million reads.
                for key in [key for key in watch.get_map().values() if key.data != "job"]:
                    for _ in range(16):
                        if len(answer) > ANSWER or not read(key):
                            break
                return answer, said, "long" if len(answer) > ANSWER else None, usage.ru_utime + usage.ru_stime
            now = time.monotonic()
            if now - looked >= 0.5:
                looked, seen = now, _usage(process.pid)
                if seen and seen[0] > MEMORY:
                    return answer, said, "memory", seen[1]
                if seen and seen[1] >= SECONDS + GRACE:
                    return answer, said, "computing", seen[1]
                if seen and (seen[1] > computed or seen[2]):
                    computed, moved = max(computed, seen[1]), now
                elif now - moved > IDLE:
                    return answer, said, "idle", computed
    finally:
        watch.close()


def _read(answer, job=None):
    """AEON's answer as Milfoil reads it: one object with every key it needs, each part of it as Milfoil reads it, or an
    error that says what was wrong. job, where given, is what AEON was asked, which the answer must answer."""
    def number(word):
        raise ValueError(f"{word} is not a number")

    try:
        got = json.loads(bytes(answer), parse_constant=number)
    except RecursionError:
        raise ValueError("AEON's answer could not be read: it is nested too deep") from None
    except ValueError as error:
        raise ValueError(f"AEON's answer could not be read ({str(error)[:100]})") from None
    if not isinstance(got, dict):
        kind = {list: "a list", str: "text", bool: "true or false", type(None): "null"}.get(type(got), "a number")
        raise ValueError(f"AEON's answer could not be read: it is {kind}, not an object")
    if "error" in got:
        if not isinstance(got["error"], str):
            raise ValueError("AEON's answer could not be read: its error is not text")
        raise ValueError(got["error"][:400] + (". The drawing is too big to work through: draw fewer things, give the rules of "
                                               "the things with the most arrows in, or mark arrows alone or needed where the "
                                               "story says so" if got.get("limit") is True else ""))

    wrong = _unfit(got, _ANSWERED, "") + [key for key, kind in _MAY_ANSWER.items() if key in got and not _fits(got[key], kind)]
    if not wrong:
        wrong = _unfit_parts(got)
    if wrong:
        names = _listed(wrong, "and") if len(wrong) <= 3 else f"{', '.join(wrong[:3])} and {len(wrong) - 3} more"
        raise ValueError(f"AEON's answer could not be read: {names} {'is' if len(wrong) == 1 else 'are'} missing or of the wrong "
                         "kind")
    fault = _misfits(got, job)
    if fault:
        raise ValueError(f"AEON's answer could not be read: {fault}")
    # The pairs and the marks are passed on whole, so each is rebuilt from the keys read: nothing else an answer holds,
    # however deep or large, reaches the evidence.
    if got.get("pairs") is not None:
        got["pairs"] = [{key: pair[key] for key in _PAIR} for pair in got["pairs"]]
    if got["marks"] is not None:
        got["marks"] = {key: got["marks"][key] for key in _MARKED}
    return got


def _fits(value, kind):
    return isinstance(value, kind) and isinstance(value, bool) == (kind is bool)  # A count is never true or false.


def _unfit(row, kinds, where):
    """The keys of row missing or not of their kind, each named with where row is; row itself where it is no object."""
    if not isinstance(row, dict):
        return [where.rstrip(".") or "the answer"]
    return [f"{where}{key}" for key, kind in kinds.items() if key not in row or not _fits(row[key], kind)]


def _unfit_parts(got):
    """The same, one level down: each change, form, pair and drawing with an arrow left out."""
    wrong = []
    for key, kinds in (("changes", _HELD_HERE), ("forms", _FORM), ("variants", _LEFT_OUT), ("pairs", _PAIR)):
        for i, row in enumerate(got.get(key) or []):
            wrong += _unfit(row, kinds, f"{key}[{i}].")
    for i, part in enumerate(got["variants"]):
        rows = part.get("changes") if isinstance(part, dict) else None
        for j, row in enumerate(rows if isinstance(rows, list) else []):
            wrong += _unfit(row, _HELD, f"variants[{i}].changes[{j}].")
    return wrong


def _misfits(got, job):
    """What in an answer of the right kinds does not hold together, or does not answer the job: one sentence for the first
    fault found, or None. Each part must hold what the rest refers to, and every count lie between none and all."""
    n, things = got["ways"], None if job is None else job["order"]
    if n < 1:
        return f"it counts {n:,} ways"
    held = [(row["thing"], row["on"]) for row in got["changes"]]
    if things is not None and held != [(thing, on) for thing in things for on in (False, True)]:
        return "its changes do not hold each thing off and on, in the order asked"
    into = {}  # The arrows into each thing, from the text AEON was given.
    for line in (job or {}).get("aeon", "").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("->", "-|", "->?", "-|?"):
            into.setdefault(parts[2], set()).add(parts[0])
    for i, form in enumerate(got["forms"]):
        thing, inputs, tables = form["thing"], form["inputs"], form["tables"]
        if [other["thing"] for other in got["forms"]].count(thing) > 1 or (things is not None and thing not in things):
            return f"forms[{i}] is for {thing}, which is not one thing asked about, once"
        if not all(isinstance(name, str) for name in inputs) or len(set(inputs)) < len(inputs) or (
                job is not None and not set(inputs) <= into.get(thing, set())):
            return f"forms[{i}].inputs are not arrows into {thing}"
        rows = 1 << len(inputs)
        if not 1 <= len(tables) <= n or not all(isinstance(table, list) and len(table) == rows and all(
                bit in (0, 1) and not isinstance(bit, bool) for bit in table) for table in tables):
            return f"forms[{i}].tables are not 1 to {n:,} rules of {rows} ones and zeros"
    shares = [(form["thing"], len(form["tables"]), n // len(form["tables"])) for form in got["forms"]]

    def split(counts, whole):
        """Whether counts splits whole among the forms of every open rule, as AEON's split does."""
        return isinstance(counts, dict) and all(
            isinstance(counts.get(thing), list) and len(counts[thing]) == forms and all(
                _fits(c, int) and 0 <= c <= share for c in counts[thing]) and sum(counts[thing]) == whole
            for thing, forms, share in shares)

    def counted(row, keys, whole, where, of="ways"):
        """The first count of row that is not between none and whole, in words."""
        return next((f"{where}{key} counts {row[key]:,} of {whole:,} {of}" for key in keys if not 0 <= row[key] <= whole), None)

    def marks(line):
        return line is None or len(line) == n and set(line) <= {"0", "1"}

    fault = counted(got, _COUNTED, n, "") or counted(got, ("sure",), got["starts"], "", "starts")
    if fault:
        return fault
    if things is not None and got["starts"] != n << len(things):
        return f"starts is {got['starts']:,}, not {n << len(things):,}"
    if not all(split(got["split"].get(key), got[key]) for key in ("lasts", "keeps", "calm_lasts")):
        return "its split does not count each form of every open rule"
    if got["marks"] is not None and not all(isinstance(got["marks"].get(key), str) and marks(got["marks"][key])
                                            for key in _MARKED):
        return "its marks are not one 0 or 1 for each way"
    for i, row in enumerate(got["changes"]):
        fault = counted(row, _CHANGED, n, f"changes[{i}].") or counted(row, ("sure",), row["starts"], f"changes[{i}].", "starts")
        if fault:
            return fault
        if things is not None and row["starts"] != n << (len(things) - 1):
            return f"changes[{i}].starts is {row['starts']:,}, not {n << (len(things) - 1):,}"
        if not split(row["split"], row["ends"]):
            return f"changes[{i}].split does not count each form of every open rule"
        if not (marks(row["marks"]) and marks(row["lasting"])):
            return f"changes[{i}] marks are not one 0 or 1 for each way"
    if job is not None and len(got["variants"]) > len(job["variants"]):
        return f"it has {len(got['variants']):,} drawings with an arrow left out, of {len(job['variants']):,} asked"
    for i, part in enumerate(got["variants"]):
        if part["ways"] < 1 or [(row["thing"], row["on"]) for row in part["changes"]] != held:
            return f"variants[{i}] does not hold each thing off and on as the changes do"
        fault = counted(part, _COUNTED, part["ways"], f"variants[{i}].") or next(
            filter(None, (counted(row, _CHANGED, part["ways"], f"variants[{i}].changes[{j}].")
                          for j, row in enumerate(part["changes"]))), None)
        if fault:
            return fault
    for i, pair in enumerate(got.get("pairs") or []):
        named = pair["things"]
        if len(named) != 2 or len(pair["on"]) != 2 or not all(isinstance(name, str) for name in named) or named[0] == named[1] or (
                things is not None and not set(named) <= set(things)) or not all(isinstance(on, bool) for on in pair["on"]):
            return f"pairs[{i}] is not two things asked about, each held on or off"
        fault = counted(pair, ("ends",), n, f"pairs[{i}].")
        if fault:
            return fault
    return None


# What every answer from AEON's process holds, and of what kind; and what some hold.
_ANSWERED = dict(ways=int, lasts=int, keeps=int, comes_back=int, calm_lasts=int, calm_anywhere=int, both=int, sure=int,
                 starts=int, steps=int, work=int, pair_work=int, changes=list, forms=list, variants=list, split=dict,
                 marks=(dict, type(None)), checked=bool, variants_stopped=bool)
_MAY_ANSWER = dict(pairs=list, pairs_stopped=bool)
# What each part of it holds: one thing held, in the drawing and with an arrow left out; one open rule; two held together;
# the drawing with an arrow left out.
_COUNTED = ("lasts", "keeps", "comes_back", "calm_lasts", "calm_anywhere", "both")
_CHANGED = ("ends", "lasts", "keeps", "calm_lasts")
_HELD = dict(thing=str, on=bool, ends=int, lasts=int, keeps=int, calm_lasts=int)
_HELD_HERE = _HELD | dict(sure=int, starts=int, split=dict, marks=(str, type(None)), lasting=(str, type(None)))
_FORM = dict(thing=str, inputs=list, tables=list)
_PAIR = dict(things=list, on=list, ends=int)
_MARKED = ("lasts", "keeps", "calm_lasts", "calm_anywhere")  # What the marks give, one 0 or 1 for each way.
_LEFT_OUT = dict(ways=int, lasts=int, keeps=int, comes_back=int, calm_lasts=int, calm_anywhere=int, both=int, changes=list)
# Signals that mean AEON itself broke, rather than being stopped from outside.
_CRASHES = {signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT, signal.SIGILL, signal.SIGFPE}


def _isolated(job):
    """Run AEON in a process of its own, with none of this one's settings, keys or files, and watch it from here."""
    with tempfile.TemporaryDirectory(prefix="milfoil-aeon-") as box:
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
        process = subprocess.Popen([sys.executable, "-B", "-P", str(_child())], cwd=box, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            given = json.dumps(job | dict(seconds=SECONDS, hard=SECONDS + GRACE)).encode()
            answer, said, stopped, computed = _watch(process, given)
        finally:
            # Whatever is left of its process group goes with it.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.returncode is None:
                process.wait()
            for pipe in (process.stdin, process.stdout, process.stderr):
                pipe.close()
    if stopped == "memory":
        size = f"{MEMORY >> 30} GB" if MEMORY >= 1 << 30 else f"{MEMORY >> 20} MB"
        raise ValueError(f"AEON needed more than {size} of memory. Draw fewer things, or give the rules of the things with the "
                         "most arrows in")
    if stopped == "idle":
        raise ValueError(f"AEON was blocked for {_count(IDLE, 'second')}, neither computing nor waiting to, so it was taken to be "
                         "stuck and stopped. Run the check again")
    if stopped == "long":
        raise ValueError(f"AEON wrote more than {ANSWER >> 20} MB, far more than any answer it gives, so it was stopped and none "
                         "of it was read")
    code = process.returncode
    # The limit on its computing stops it with SIGXCPU, or with SIGKILL where that is ignored. Either only counts as the
    # limit where it had computed that long; the same signals sent from anywhere else are said to be what they are.
    if stopped == "computing" or code in (-signal.SIGXCPU, -signal.SIGKILL) and computed >= SECONDS - 1:
        raise ValueError(f"AEON was stopped after {_count(SECONDS, 'second')} of computing. Draw fewer things, or give the rules "
                         "of the things with the most arrows in")
    if code < 0:
        name = next((each.name for each in signal.Signals if each == -code), f"signal {-code}")
        if -code in _CRASHES:
            raise ValueError(f"AEON broke ({name}) after {computed:.1f} seconds of computing, and gave no answer")
        raise ValueError(f"AEON was stopped by a signal from outside Milfoil ({name}) after {computed:.1f} seconds of computing. "
                         "Run the check again")
    if code:
        raise ValueError(f"AEON could not run. {said.decode(errors='replace').strip()[-300:]}")
    return _read(answer, job)


_NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _count(n, word):
    return f"{_NUMBERS[n] if n < len(_NUMBERS) else f'{n:,}'} {word}{'' if n == 1 else 's'}"


def _listed(items, last="or"):
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def _all(n):
    return "both" if n == 2 else f"all {n:,}"


def _of(k, n, short=False):
    """A count of ways. short leaves out the whole when the sentence has just named it."""
    if k == n and n > 1:
        return _all(n)
    if k == 0:
        return "neither" if n == 2 else "none"
    return f"{k:,}" if short else f"{k:,} of {n:,}"


def _where(k, each, form):
    """In how many of the ways that share one form of an open rule."""
    if k == each:
        return f"in all {each:,} of the ways where {form}" if each > 1 else f"where {form}"
    if k == 0:
        return f"in none of the ways where {form}" if each > 1 else f"not where {form}"
    return f"in {k:,} of the {each:,} ways where {form}"


def _loop_words(drawing, row):
    return " → ".join(label(name) for name in [*row["things"], row["things"][0]])


def _held(thing, on):
    return f"{label(thing)} {'on' if on else 'off'}"


def describe_form(drawing, form, table, raw=False):
    """A rule form in plain words: when the thing is on, from its smallest sets of pushes. Signs come from the arrows. raw
    writes each name as drawn, underscores and all."""
    write = (lambda name: name) if raw else label
    thing, inputs = form["thing"], form["inputs"]
    if not inputs:
        return f"{write(thing)} is {'on' if table[0] else 'off'}"
    into = [arrow for arrow in drawing.arrows if arrow.target == thing]
    sign = {arrow.source: arrow.sign for arrow in into}
    rows = list(product((False, True), repeat=len(inputs)))
    value = dict(zip(rows, table))

    def row_for(active):
        return tuple((name in active) == (sign[name] > 0) for name in inputs)

    # Its smallest sets of pushes, a push being an arrow that pushes up, or the absence of one that holds down.
    smallest = []
    for size in range(len(inputs) + 1):
        for picked in product((False, True), repeat=len(inputs)):
            active = {name for name, take in zip(inputs, picked) if take}
            if len(active) == size and value[row_for(active)] and not any(group <= active for group in smallest):
                smallest.append(active)
    # A thing's arrow into itself is what it already is.
    part = {name: write(name) if sign[name] > 0 else f"no {write(name)}" for name in inputs} | (
        {thing: f"{write(thing)} already {'on' if sign[thing] > 0 else 'off'}"} if thing in inputs else {})
    told = [arrow.source for arrow in into if arrow.source in inputs]  # The story's own order.
    if smallest == [{thing}]:
        body = f"{write(thing)} stays as it is" if sign[thing] > 0 else f"{write(thing)} switches off when on and on when off"
    elif not smallest:
        body = f"{write(thing)} never"
    elif smallest == [set()]:
        body = f"{write(thing)} always"
    elif len(smallest) == 1 and len(smallest[0]) == len(inputs) > 1:
        body = f"{write(thing)} needs {'both' if len(inputs) == 2 else 'all of'} {_listed([part[n] for n in told], 'and')}"
    elif len(smallest) == len(inputs) > 1 and all(len(group) == 1 for group in smallest):
        body = f"either {_listed([part[n] for n in told])} is enough for {write(thing)}"
    else:
        body = f"{write(thing)} when {', or when '.join(' and '.join(part[n] for n in told if n in group) for group in smallest)}"
    deciding = [arrow for arrow in into if arrow.decides]
    if not deciding:
        return body
    if deciding[0].decides == "start":
        names = _listed([write(arrow.source) for arrow in deciding])
        return f"only {names} starts {write(thing)}" if not smallest else f"{names} alone starts {write(thing)}; otherwise {body}"
    needs = _listed([write(a.source) if a.sign > 0 else f"no {write(a.source)}" for a in deciding], "and")
    return f"{write(thing)} whenever there is {needs}" if smallest == [set()] else f"{write(thing)} needs {needs}; then {body}"


def _form_words(drawing, form):
    """Every form of one open rule in words, no two alike. Where names make two forms read the same (rain_and_wind beside
    rain and wind), that rule's names are written as drawn; should even those meet, each form is numbered."""
    words = [describe_form(drawing, form, table) for table in form["tables"]]
    if len(set(words)) < len(words):
        words = [describe_form(drawing, form, table, raw=True) for table in form["tables"]]
    if len(set(words)) < len(words):
        words = [f"{text} (form {i + 1})" for i, text in enumerate(words)]
    return words


def _hang(drawing, got, change, words):
    """The open rule or fact that moves this change most, with its strictest and loosest forms. Rules have different
    numbers of forms, so each form of one covers a different number of ways: they are weighed by share, as _room does."""
    best = None
    for form in got["forms"]:
        each = got["ways"] // len(form["tables"])
        counts = change["split"][form["thing"]]
        spread = Fraction(max(counts) - min(counts), each)
        if spread and (best is None or spread > best[0]):
            low, high = counts.index(min(counts)), counts.index(max(counts))
            best = (spread, form, each, low, high, counts)
    if best is None:
        return None
    _, form, each, low, high, counts = best
    first, second = sorted((low, high))
    return dict(thing=form["thing"], each=each, count=len(form["tables"]),
                forms=[words[form["thing"]][j] for j in (first, second)],
                ends=[counts[first], counts[second]])


def _room(got, change, key=None):
    """The lowest and highest share when one open rule or fact is settled one way or another, and the rule or fact each
    end comes from. Where one rule reaches both, it is named for both: the range is then its own. Otherwise each end names
    the first that reaches it, and the range spans two rules, neither of which moves the share that far alone."""
    split = change["split"] if key is None else got["split"][key]
    own = {form["thing"]: [count / (got["ways"] // len(form["tables"])) for count in split[form["thing"]]] for form in got["forms"]}
    if not own:
        whole = round((change["ends"] if key is None else got[key]) / got["ways"], 6)
        return [whole, whole], [None, None]
    low, high = min(map(min, own.values())), max(map(max, own.values()))
    spans = [thing for thing, shares in own.items() if min(shares) == low and max(shares) == high]
    named = spans[:1] * 2 or [next(thing for thing, shares in own.items() if min(shares) == low),
                              next(thing for thing, shares in own.items() if max(shares) == high)]
    return [round(low, 6), round(high, 6)], named


def _rooms(got, best):
    """How far the share of ways moves as the open rules are settled: for keeping going, and for the best change."""
    keeps, keeps_from = _room(got, None, "keeps")
    room = dict(keeps=keeps, keeps_from=keeps_from)
    if best:
        ends, ends_from = _room(got, best[0])
        room |= dict(ends=ends, ends_from=ends_from, change=_held(best[0]["thing"], best[0]["on"]))
    return room


def _says(drawing, got, rows, main, best, hang, complete=True):
    """What the run shows, in a few plain sentences, the last one always the main risk. complete says whether the search
    for loops finished; where it did not, the loops are counted as at least those it found."""
    n, called = got["ways"], drawing.called
    trouble, calm = called["trouble"], called["calm"]
    if n == 1:
        lines = [f"These arrows combine in one way only. In it {trouble} {'can' if got['keeps'] else 'cannot'} keep going, "
                 f"and {calm} {'can' if got['calm_lasts'] else 'cannot'} last."]
    else:
        how = ""
        if got["comes_back"] and got["lasts"]:
            how = f" (in {_of(got['comes_back'], n, True)} by coming back again and again)"
        elif got["comes_back"]:
            how = " by coming back again and again"
        lines = [f"Of the {n:,} ways these arrows could combine, {trouble} can keep going in {_of(got['keeps'], n, True)}{how}, "
                 f"and {calm} can last in {_of(got['calm_lasts'], n, True)}."]
    feeding = [row for row in rows if row["trouble"] and row["sign"] > 0]
    returning = [row for row in rows if row["trouble"] and row["sign"] < 0]
    least, stopped = ("", "") if complete else ("at least ", "; the search for loops stopped before it had them all")
    if main is not None and rows[main]["sign"] > 0:
        lines.append(f"{(least + _count(len(feeding), 'loop')).capitalize()} feed{'s' if len(feeding) == 1 else ''} {trouble}, "
                     f"{'the main one ' if len(feeding) > 1 else ''}{_loop_words(drawing, rows[main])}{stopped}.")
    elif main is not None:
        lines.append(f"No loop{'' if complete else ' found'} feeds {trouble}, but {least}{_count(len(returning), 'loop')} "
                     f"bring{'s' if len(returning) == 1 else ''} it back, "
                     f"{'the main one ' if len(returning) > 1 else ''}{_loop_words(drawing, rows[main])}{stopped}.")
    elif not complete:
        lines.append(f"The search for loops stopped before it found one through {trouble}.")
    elif got["keeps"]:
        # Without a loop through it, the trouble is set by what leads into it, which may be outside facts or other loops.
        lines.append(f"{'No loop runs through ' + trouble + ', so it' if rows else 'These arrows have no loop, so ' + trouble} "
                     "cannot keep itself going: where it keeps going, what leads into it drives it.")
    top = best[0]["ends"] if best else 0
    pairs = got.get("pairs") or []
    pair = pairs[0] if pairs else None
    both_held = pair and f"holding {_held(pair['things'][0], pair['on'][0])} and {_held(pair['things'][1], pair['on'][1])} together"
    # Pairs that tie are all counted, so that the one named is never taken for the only one. A pair comes back only where
    # it ends it in more ways than the best fair single change and than holding nothing.
    also = f", as {'does' if len(pairs) == 2 else 'do'} {_count(len(pairs) - 1, 'other pair')}" if len(pairs) > 1 else ""
    if pair and pair["ends"] == n:
        tail = f"; {both_held} does{also}"
    elif pair and top:
        tail = f", and no two together do; {both_held} comes closest, in {_of(pair['ends'], n)}{also}"
    elif pair:
        tail = f"; {both_held} does in {_of(pair['ends'], n)}{also}"
    elif "pairs" in got:
        tail = ", and no two together do better" if top else ", and no two together do either" if n == 1 else \
            ", and no two together end it in any of them"
    elif got.get("pairs_stopped"):
        tail = "; two held together were not tried, as the drawing is too big for that"
    else:
        tail = ""
    base = got["calm_anywhere"]
    if base and top <= base:
        now = f"With nothing held, every start can already come to rest in {calm}"
        if base == n:
            lines.append(f"{now}{f', in {_all(n)} ways' if n > 1 else ''}.")
        else:
            if pair and pair["ends"] > base:
                more = f"; {both_held} does, in {_all(n)} ways{also}" if pair["ends"] == n else \
                    f"; {both_held} does in {_of(pair['ends'], n)}{also}"
            elif "pairs" in got:
                more = ", and no two held together do either"
            elif got.get("pairs_stopped"):
                more = "; two held together were not tried, as the drawing is too big for that"
            else:
                more = ""
            lines.append(f"{now} in {_of(base, n)}, and no one thing held on or off for good does in more{more}.")
    elif top == 0:
        lines.append(f"No one thing held on or off for good ends it from anywhere{f', in any of the {n:,} ways' if n > 1 else ''}"
                     f"{tail}.")
    else:
        offs = [row["thing"] for row in best if not row["on"]]
        ons = [row["thing"] for row in best if row["on"]]
        parts = ([f"{_listed(list(map(label, offs)))} off"] if offs else []) + ([f"{_listed(list(map(label, ons)))} on"] if ons else [])
        held = f"Holding {' or '.join(parts)} for good"
        if n == 1:
            lines.append(f"{held} ends it from anywhere.")
        elif top == n:
            lines.append(f"{held} ends it from anywhere, in {_all(n)} ways.")
        else:
            lines.append(f"{held} ends it from anywhere in {_of(top, n)}, but no one change does in {_all(n)}{tail}.")
            if hang and hang["count"] == 2:
                (a, b), (x, y), each = hang["forms"], hang["ends"], hang["each"]
                lines.append(f"Holding {_held(best[0]['thing'], best[0]['on'])} for good works {_where(x, each, a)}, "
                             f"and {_where(y, each, b)}.")
            elif hang:
                lines.append(f"Whether holding {_held(best[0]['thing'], best[0]['on'])} for good works hangs most on how "
                             f"{label(hang['thing'])} combines its arrows, which the story leaves open.")
    lines.append(RISK)
    return " ".join(lines)


def _installed():
    """The AEON that is installed, which may not be the one this solver was tested with."""
    try:
        return metadata.version(ENGINE)
    except metadata.PackageNotFoundError:
        return "of unknown version"


def limitations(drawing):
    """What every AEON result takes for granted."""
    facts = [f"{label(thing)} is {'on' if value else 'off'} ({_BASES[basis]})" for thing, (value, basis, _) in drawing.outside.items()
             if value is not None]
    left = [label(thing) for thing, (value, *_) in drawing.outside.items() if value is None]
    return (
        "The arrows come from whoever tells the story. Nothing outside the drawing pushes these things.",
        "Each thing is on or off, and one thing changes at a time, in any order. How strong or how quick an arrow is does not count.",
        "Every way the arrows could combine that fits their signs counts once. A count such as 12 of 16 counts ways, never a chance.",
        "A change ends it when, held for good, every start comes to rest in calm.",
        *([f"Taken as given: {_listed(facts, 'and')}."] if facts else []),
        *([f"Tried both on and off: {_listed(left, 'and')}."] if left else []),
    )


def _bound(drawing):
    """The binding in its checked form, for a rerun with one doubt worked in."""
    return dict(
        arrows=[dict(arrow=a.text, basis=a.basis, source=a.said, **({"alone": True} if a.alone else {}),
                     **({"needed": True} if a.needed else {})) for a in drawing.arrows],
        rules={thing: dict(rule=words, basis=basis, source=source) for thing, (_, basis, source, words) in drawing.rules.items()},
        outside={thing: "open" if value is None else dict(**{"is": value}, basis=basis, source=source)
                 for thing, (value, basis, source) in drawing.outside.items()},
        trouble=dict(called=drawing.called["trouble"], when=drawing.trouble),
        calm=dict(called=drawing.called["calm"], when=drawing.calm))


def _shows(drawing, got, rows, main, complete, places, variants, words):
    def state(name, where):
        return where.get(name)

    listed = rows[:LOOPS]
    return dict(
        ways=got["ways"], called=drawing.called,
        things=[dict(name=name, label=label(name), x=places[name][0], y=places[name][1], trouble=state(name, drawing.trouble),
                     calm=state(name, drawing.calm),
                     outside=None if name not in drawing.outside else "open" if drawing.outside[name][0] is None
                     else "on" if drawing.outside[name][0] else "off",
                     rule=drawing.rules[name][3] if name in drawing.rules else None)
                for name in drawing.things],
        arrows=[dict(source=a.source, target=a.target, sign=a.sign, doubted=a.doubted, decides=a.decides, basis=a.basis,
                     said=a.said) for a in drawing.arrows],
        loops=[dict(things=row["things"], arrows=row["arrows"], sign=row["sign"], feeds=bool(row["trouble"]) and row["sign"] > 0,
                    returns=bool(row["trouble"]) and row["sign"] < 0, doubted=row["doubted"]) for row in listed],
        # complete: every loop through the trouble is in loops, as the search finished and none was cut from the list.
        all_loops=len(rows), complete=complete and sum(1 for row in rows if row["trouble"]) <= LOOPS,
        main=main if main is None or main < LOOPS else None,
        now={key: got[key] for key in ("keeps", "lasts", "comes_back", "calm_lasts", "calm_anywhere", "both", "sure", "starts")}
        | dict(marks=got["marks"]),
        holds=[dict(thing=row["thing"], on=row["on"], by_definition=row["by_definition"], as_given=row["as_given"], ends=row["ends"],
                    lasts=row["lasts"],
                    keeps=row["keeps"],
                    calm_lasts=row["calm_lasts"], sure=row["sure"], starts=row["starts"], marks=row["marks"], lasting=row["lasting"],
                    cuts=[i for i, loop in enumerate(listed) if row["thing"] in loop["things"]])
               for row in got["changes"]],
        pairs=got.get("pairs"), checked=got["checked"],
        grid=None if got["marks"] is None else [dict(thing=form["thing"], forms=words[form["thing"]]) for form in got["forms"]],
        drops=variants,
        risk=RISK)


def _job(drawing):
    """What the AEON process is sent: the drawing, and while it is small, the drawing without each arrow in turn."""
    small = ways(drawing) <= VARIANT_WAYS and len(drawing.things) <= VARIANT_THINGS
    texts = [(i, _variant(drawing, i)) for i in range(len(drawing.arrows))] if small else []
    texts = [(i, text) for i, text in texts if text is not None]
    rest = {thing: _rest(into) for thing in drawing.things if thing not in drawing.rules
            for into in [[a for a in drawing.arrows if a.target == thing]] if any(a.decides for a in into)}
    given = {thing: value for thing, (value, _, _) in drawing.outside.items() if value is not None}
    return dict(aeon=aeon_text(drawing), order=list(drawing.things), trouble=drawing.trouble, calm=drawing.calm, rest=rest,
                given=given, variants=[text for _, text in texts]), texts


def run(claim: Claim) -> Evidence:
    """Find what keeps the trouble going and which one lasting change ends it, in how many of the ways."""
    def failed(message, status="error"):
        return Evidence("aeon", claim.id, KIND, status, {"error" if status == "error" else "reason": message})

    try:
        drawing = binding(claim.parameters)
    except ValueError as error:
        return failed(str(error))
    if util.find_spec(ENGINE) is None:
        return failed("AEON (biodivine_aeon) is not installed. Install Milfoil with its solvers extra", "unavailable")
    rows, complete = loops(drawing)
    main = _main(rows)
    if main is not None:
        rows.insert(0, rows.pop(main))  # The main loop first, so that a list cut short never leaves it out.
        main = 0
    job, texts = _job(drawing)
    try:
        got = _isolated(job)
    except ValueError as error:
        return failed(str(error))
    n = got["ways"]
    for row in got["changes"]:
        # Holding on or off exactly what calm means ends it by definition, and holding an outside fact as the story gives it
        # changes nothing, so neither is ever offered as the change.
        row["by_definition"] = {row["thing"]: row["on"]} == drawing.calm
        row["as_given"] = drawing.outside.get(row["thing"], (None,))[0] is row["on"]
    fair = [row for row in got["changes"] if not row["by_definition"] and not row["as_given"]]
    top = max((row["ends"] for row in fair), default=0)
    # A change is offered only where it ends the trouble in more ways than holding nothing does.
    best = [row for row in fair if row["ends"] == top] if top > got["calm_anywhere"] else []
    words = {form["thing"]: _form_words(drawing, form) for form in got["forms"]}
    hang = _hang(drawing, got, best[0], words) if best and top < n else None
    status = "supported" if got["keeps"] == n else "counterexample" if got["keeps"] == 0 else "inconclusive"
    variants = [dict(arrow=i, ways=part["ways"], keeps=part["keeps"], lasts=part["lasts"], calm_lasts=part["calm_lasts"],
                     ends={f"{row['thing']}={'on' if row['on'] else 'off'}": row["ends"] for row in part["changes"]})
                for (i, _), part in zip(texts, got["variants"])]
    leans = None
    if best and variants:
        key = f"{best[0]['thing']}={'on' if best[0]['on'] else 'off'}"
        moved = [(abs(part["ends"][key] / part["ways"] - top / n), part) for part in variants]
        far, part = max(moved, key=lambda item: (item[0], -item[1]["arrow"]))
        if far:
            leans = dict(arrow=drawing.arrows[part["arrow"]].text, ends=part["ends"][key], ways=part["ways"], change=key)
    witness = None
    if status == "counterexample":
        witness = dict(rules={form["thing"]: words[form["thing"]][0] for form in got["forms"]},
                       note="One of the ways, each open rule at its strictest. In every way it dies down by itself.")
    details = dict(
        says=_says(drawing, got, rows, main, best, hang, complete),
        ways=n, keeps=got["keeps"], lasts=got["lasts"], comes_back=got["comes_back"], calm_lasts=got["calm_lasts"],
        calm_anywhere=got["calm_anywhere"], both=got["both"],
        loops=[dict(runs=_loop_words(drawing, row), sign="pushing" if row["sign"] > 0 else "holding back",
                    through_trouble=row["trouble"], doubted=row["doubted"]) for row in rows[:LOOPS]],
        loops_found=len(rows), loops_complete=complete,
        main_loop=None if main is None else _loop_words(drawing, rows[main]),
        changes=[dict(hold=row["thing"], to="on" if row["on"] else "off", by_definition=row["by_definition"],
                      as_given=row["as_given"], ends=row["ends"],
                      keeps=row["keeps"], lasts=row["lasts"],
                      calm_lasts=row["calm_lasts"], sure_starts=row["sure"], starts=row["starts"],
                      by_rule={form["thing"]: row["split"][form["thing"]] for form in got["forms"]})
                 for row in got["changes"]],
        best=[dict(hold=row["thing"], to="on" if row["on"] else "off", ends=row["ends"]) for row in best],
        pairs=got.get("pairs"), hangs_on=hang,
        room=_rooms(got, best),
        leans_on_arrow=leans, arrows_left_out=variants if variants else None,
        arrows_left_out_complete=None if not texts else not got["variants_stopped"], checked_by_control=got["checked"],
        open=[dict(thing=form["thing"], forms=words[form["thing"]]) for form in got["forms"]],
        binding=_bound(drawing), engine=f"{ENGINE} {_installed()}", steps=got["steps"], work=got["work"], pair_work=got["pair_work"],
        shows=_shows(drawing, got, rows, main, complete, _layout(drawing, rows, main), variants, words))
    if len(json.dumps(details["shows"])) > 256_000:
        details["shows"] = None
    tested = () if _installed() == VERSION else (f"AEON {_installed()} is installed, but this solver was tested with {VERSION}.",)
    cut = () if complete else (f"The search for loops stopped after {SEARCH:,} steps, so the loops named may not be all of them.",)
    return Evidence("aeon", claim.id, KIND, status, details, limitations(drawing) + tested + cut, witness)


# Words that say a question is about something that feeds back on itself.
_LOOPED = re.compile(r"\b(loops?|looping|feedbacks?|feeds? back|cycles?|cyclic|circular|vicious circle|virtuous circle"
                     r"|self-sustaining|self-reinforcing)\b", re.IGNORECASE)


def hollow(claim, asked):
    """Arrows without a loop, sent for a question about a loop or feedback, by its words or the claim's own. AEON then
    says only that nothing keeps itself going, which the drawing settled before it ran."""
    statement = claim.get("statement") if isinstance(claim.get("statement"), str) else ""
    if not _LOOPED.search(f"{asked.question} {statement}"):
        return None
    try:
        drawing = binding((claim.get("parameters") or {}).get("aeon"))
    except (ValueError, TypeError, KeyError, AttributeError):
        return None  # It says itself what is wrong with it.
    if loops(drawing)[0]:
        return None
    return Hollow("The question is about a loop, but these AEON arrows have none, so AEON can only say that nothing keeps "
                  "itself going, which the drawing settles before it runs. Draw the loop the question names, with ? after "
                  "an arrow nobody is sure of, and ask what keeps it going and what one lasting change ends it.")


CARD = Card(
    name="aeon", kind=KIND, order=90, library="AEON", asks=ASKS, always=ALWAYS, cannot=CANNOT, run=run, binding=BINDING,
    guide=GUIDE, hosted=False, packages=(ENGINE,), hollow=hollow)
