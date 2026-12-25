"""OpenSpiel: what will the others do? Where it ends once each side has answered the others.

The agent writes who moves when, who knows what and what each ending is worth to each side, in Gambit's text format or
as a table of moves made at the same time. Everything is read and checked here before anything runs. The game then runs
in a process of its own, where OpenSpiel learns how each side plays until nobody gains by changing, and plain counting
checks what it found, looks for other places to settle and works out what the others do back to each of your moves.
"""

import ast
from fractions import Fraction
import importlib.util
from itertools import product
import json
import math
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

from ..solver_evidence import Claim, Evidence
from . import Card


NAME, KIND = "openspiel", "strategy"
ASKS = "What will the others do?"
ALWAYS = ("Always finds where it settles once the others answer, how often each side does what, and how much anyone could still "
          "gain by changing.")
CANNOT = "Can't know that people play well."
RISK = ("It takes for granted that every side knows what it wants, that each ending is worth a number to each side, and that every "
        "side plays well. When only wishes are known, not numbers, the rules engine clingo is the better pick.")
SETTLING = ("Where it settles is a way to play in which no side can gain by changing alone, each side mixing on its own (a Nash "
            "equilibrium). OpenSpiel's CFR+ learns one; for two sides whose interests are opposed it is certain to get there, for "
            "others it is checked by working out each side's best answer. Counting with exact fractions then checks it and looks for "
            "others. Where every side sees all that happened before it moves, each way to settle is also checked for threats that "
            "would not be carried out.")

# Reaching a limit is an error, so it never changes an answer. Rounds and sizes decide the work, never seconds.
SECONDS, MEMORY = 240, 2 << 30
SIDES, MOVES, CELLS, NODES, SETS, TEXT, LABEL, DEPTH = 6, 12, 4096, 20_000, 2_000, 200_000, 60, 200
NOTE = 300  # Characters in a remark on a number.
NUMBERS, RANGED, SHOWS = 40, 6, 256_000
STEPS = 2_000_000  # Steps of arithmetic this process may take to work out every ending, for every set of numbers.
DIGITS = 3_000  # Digits after the point that counting's exact sums may need: chances multiplied along each path, and payoffs.
RARE = 1e-4  # Places play comes to less often than this go unnamed; a side that gets a choice less often than this moves rarely.
SELDOM = -4  # RARE as a power of 10, as the process says how likely a choice is.
ANSWER, TAIL = 64 << 20, 4096  # Bytes of the process's answer read at most, and of what it says on its error stream kept.
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
_LABEL = re.compile(r"[\w ,.;:'()\[\]/&+=*#@!?%€£$-]*")
_RESERVED = {"min", "max", "abs", "now", "and", "or", "not", "if", "else"}
_COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}

FORMAT = (
    '{"me":"...","game":"EFG 2 R ...","numbers":{...},"unit":"...","times":"..."}, or "table" in place of "game". me is the side '
    "whose question it is, and is always in the game: what the others do back to each move of yours is worked out too, so give "
    "the move asked about in move rather than fixing it as a number. game is the tree of moves in Gambit's text format. The first line is "
    'EFG 2 R "title" { "side one" "side two" } "". Then comes one line per place, from the top, each followed by everything under '
    'its first move, then everything under its second, and so on. c "" 1 "is there a rival" { "rival" 1/5 "none" 4/5 } 0 is luck, '
    'with chances that add up to 1. p "" 2 1 "hears the claim" { "raise" "hold" } 0 is a move of side 2 at its information set 1, '
    "named for the reader. Places a side cannot tell apart share one number, one name and the same moves; every side remembers its "
    'own earlier moves; name each information set of a side that moves more than once. t "" 3 "" { 312 18 } is an ending, with what '
    "it is worth to each side in the order of the first line; give each ending its own number. table is for moves made at the same "
    'time, nobody seeing the others: {"moves":{"me":["high","low"],"rival":["high","low"]},"pays":[{"moves":{"me":"high","rival":'
    '"low"},"pays":{"me":120,"rival":30}},...]} with every combination once. Or give each move a number, as [2.4,2.8] or '
    '{"jab":1,"skip":0}, and "pays" as one formula for each side, in which each side\'s name stands for the number of its move: '
    '{"me":"(me - cost) * (90 + walkers * (me < rival))","rival":"..."}. Formulas use + - * / ** ( ), min, max, abs, comparisons '
    'that count 1 or 0, and x if c else y; "let":{"low":"min(me, rival)"} names steps the formulas share. numbers names every number '
    'the answer rests on, as {"cost":{"value":1.1,"low":0.9,"high":1.3,"from":"person"}}: from is one word, person, source (one '
    'read this turn) or usual, and a remark, optional, goes in "note"; low and high, optional, say how far it could plausibly be. '
    "Use the names in formulas, in pays and in the game "
    "text, where a formula in brackets such as (1 - rival_chance) also works. Optional where every side moves once: now, what each "
    'side does today, as {"me":3.6,"rival":3.6}, and move, the move of yours the question is about. Optional: claim, what you get '
    'once it settles, as [">", number] or [">", "now"]; unit, of what the endings are worth, such as "euros a day"; times, what a '
    'share counts, such as "days"; assume, how another side is known to play, from data or the person, taken as given and not worked '
    'out: {"keeper":{"natural side":0.57,"other side":0.43}}, or for a side with several information sets {"agent":{"has no rival":'
    '{"claims":0.1,"accepts":0.9}}}, with shares that add up to 1 and may be names from numbers. Write numbers with the digits 0 '
    'to 9, as 2.4, -3, 1/3 or 2.5e3, and one of more than 15 digits as text, "350.00000000000000001", as JSON keeps no more. At '
    'most 6 sides, 12 moves at a place, 4,096 combinations in a table and 20,000 places in a game, and chances that, multiplied '
    f'along any path and with the payoffs, need at most {DIGITS:,} digits after the point.')

GUIDE = (
    "Asks: where does it end once the others have answered your move? Must find out first: who can change the outcome, what each "
    "of them wants, in one unit for every ending, who moves when and who sees what before moving. Take every number from the "
    "person, a source read this turn or what is usual, say which in numbers, and give the one the answer hangs on a low and a high: "
    "it is solved again at each, so one claim covers the range. "
    "Write the moves people really weigh, doing nothing included, and what luck decides as chances. Where how another side really "
    "plays is known from data, give it in assume: the answer is then the best against that, not where careful players settle. "
    "Goes as deep as: every way it "
    "can settle, in games small enough to count, with what each side does back to each of your moves. Always brings back: where it "
    "settles, how often each side does what, what you get, and how much anyone could still gain by changing. Read details.says to "
    "the reader as it stands: if it settles in several ways, the numbers do not say which; if nothing settles, there is no answer. "
    "Going through the motions: one side only, payoffs invented to reach an answer, numbers without a source, or one way to settle "
    "told as the answer when there are several. When the topic resists, as in a bargain over money, it finds what careful players "
    "would do, and real people often refuse an offer they find unfair: say both. Limit: it takes for granted that every side knows "
    "what it wants and plays well. When only an order of wishes is known and no numbers, clingo is the better pick.")


def _fail(message):
    raise ValueError(message)


def _label(value, what, empty=False):
    if not isinstance(value, str) or len(value) > LABEL or not _LABEL.fullmatch(value) or not (empty or value.strip()):
        _fail(f"{what} must be {'' if empty else 'nonempty '}text of up to {LABEL} letters, digits, spaces and . , ; : ' ( ) [ ] / & + = * # @ ! ? % € £ $ -, "
              "without quotes or backslashes")
    return value.strip()


# Every number written as text is read by this one pattern before any fraction is made: the digits 0 to 9, at most 30 in a
# row, then .digits or /digits, and an exponent of at most two digits. Python's own reader takes 1e-10000000 and builds a
# number of ten million digits from it, and digits of other scripts besides.
_DECIMAL = re.compile(r"[+-]?[0-9]{1,30}(?:\.[0-9]{1,30})?(?:[eE][+-]?[0-9]{1,2})?|[+-]?[0-9]{1,30}/[0-9]{1,30}", re.ASCII)


def _decimal(text):
    """Numeric text as an exact fraction, or None if it is not a number written as _DECIMAL allows."""
    text = text.strip()
    if not _DECIMAL.fullmatch(text):
        return None
    try:
        return Fraction(text)
    except ZeroDivisionError:
        return None


def _count(word):
    """A whole number that counts places in the game text, such as an ending or an information set, or None."""
    return int(word) if len(word) <= 9 and word.isdecimal() else None


def _exact(value, what):
    """A JSON number or numeric text as an exact fraction. 2.4 is twelve fifths."""
    if type(value) is bool or not isinstance(value, (int, float, str)):
        _fail(f"{what} must be a number")
    if isinstance(value, int):
        number = Fraction(value)
    elif isinstance(value, float):
        number = Fraction(repr(value)) if math.isfinite(value) else None  # repr has at most 17 digits and a three-digit exponent.
    else:
        number = _decimal(value)
    if number is None:
        _fail(f"{what} must be a number written with the digits 0 to 9, such as 2.4, -3, 1/3 or 2.5e3, not {str(value)[:40]!r}")
    if not abs(number) < 10**12:
        _fail(f"{what} must lie between -1e12 and 1e12")
    return number


# A formula is read into a tree with Python's parser and worked out here. Nothing in it is ever executed.
_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
_ORDER = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def _formula(text, known, what, choices=True):
    """A formula over known names as a tree. choices allows comparisons and x if c else y."""
    if isinstance(text, (int, float)) and type(text) is not bool:
        return "num", _exact(text, what)
    if not isinstance(text, str) or not text.strip() or len(text) > 600:
        _fail(f"{what} must be a number or a formula of up to 600 characters")
    source = text.strip()
    try:
        root = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        _fail(f"{what}: {source[:80]!r} cannot be read as a formula")
    count = [0]

    def walk(node):
        count[0] += 1
        if count[0] > 400:
            _fail(f"{what} is too long. Name a step of it in let or numbers")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Its own text, by the one strict pattern. Python's reader has already made a float of it, rounded past 17 digits,
            # and it reads 0x10, 1_000 and .5, and 1e-10000000 as 0.
            return "num", _exact(ast.get_source_segment(source, node) or "", what)
        if isinstance(node, ast.Name):
            if node.id not in known:
                _fail(f"{what} uses {node.id}, which is not {'a side, a number or a step in let' if choices else 'in numbers'}")
            return "name", node.id
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and not (right[0] == "num" and right[1].denominator == 1 and 0 <= right[1] <= 12):
                _fail(f"{what}: ** takes a whole number from 0 to 12")
            return _BINARY[type(node.op)], left, right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = walk(node.operand)
            return ("neg", inner) if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max", "abs") and not node.keywords:
            if not node.args or node.func.id == "abs" and len(node.args) != 1 or len(node.args) > 12:
                _fail(f"{what}: abs takes one value, min and max up to 12")
            return node.func.id, *map(walk, node.args)
        if choices and isinstance(node, ast.Compare) and all(type(op) in _ORDER for op in node.ops):
            return "cmp", tuple(_ORDER[type(op)] for op in node.ops), *map(walk, [node.left, *node.comparators])
        if choices and isinstance(node, ast.IfExp):
            return "if", walk(node.test), walk(node.body), walk(node.orelse)
        if choices and isinstance(node, ast.BoolOp):
            return "and" if isinstance(node.op, ast.And) else "or", *map(walk, node.values)
        if choices and isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return "not", walk(node.operand)
        _fail(f"{what}: {ast.unparse(node)[:60]!r} is not available. Use numbers, names, + - * / ** ( ), min, max and abs"
              + (", comparisons and x if c else y" if choices else ""))
    return walk(root)


def _size(tree):
    """How many steps working out a formula takes: one for each number, name and operation in it."""
    kind, *rest = tree
    if kind in ("num", "name"):
        return 1
    return 1 + sum(_size(part) for part in (rest[1:] if kind == "cmp" else rest))


def _steps(game):
    """Steps of arithmetic that working out every ending, chance and given share takes once."""
    total = sum(sum(map(_size, slots)) for slots in game["assumed"].values())
    if game["table"] is None:
        return total + sum(sum(map(_size, node.get("pays", ()))) + sum(map(_size, node.get("chances", ()))) for node in game["nodes"])
    grid, how = game["formulas"]
    if how is None:
        return total + sum(sum(map(_size, slots)) for slots in grid.values())
    _, steps, formulas = grid
    return total + math.prod(map(len, game["table"])) * (sum(map(_size, steps.values())) + sum(map(_size, formulas.values())))


def _common(game, pays, chances):
    """How many digits after the point counting's exact sums need, and a plain refusal past DIGITS. Counting multiplies the chances
    along every path down to an ending and then by what the ending is worth, so what it needs is the common denominator of those
    products, not of the chances alone: one chance repeated down a long path needs many digits. The process's work on long numbers
    is paid for by its ledger, which this count sets."""
    limit, need = 10**DIGITS, {}
    refusal = (f"Together these chances and payoffs need more than {DIGITS:,} digits after the point to count exactly, once the chances "
               "along each path are multiplied. Round them, say to 4 decimal places, or give them a common denominator such as 1/12, "
               "5/12 and 7/12")
    # Worked from the endings back: what a place needs is the common denominator of what each move from it needs, times the
    # chance of that move. A number here is never longer than the part of the game below its place, nor than the bound.
    for index in range(len(game["nodes"]) - 1, -1, -1):
        node = game["nodes"][index]
        if node["kind"] == "t":
            here = math.lcm(*(value.denominator for value in pays[index]))
        else:
            here = 1
            for at, child in enumerate(node["children"]):
                here = math.lcm(here, need.pop(child) * (chances[index][at].denominator if index in chances else 1))
                if here >= limit:
                    _fail(refusal)
        if here >= limit:
            _fail(refusal)
        need[index] = here
    return len(str(need[0]))


def _work(tree, values, what):
    """Work out a formula exactly."""
    kind, *rest = tree
    if kind == "num":
        return rest[0]
    if kind == "name":
        return values[rest[0]]
    if kind == "if":
        return _work(rest[1] if _work(rest[0], values, what) else rest[2], values, what)
    parts = [_work(part, values, what) for part in rest[1:]] if kind == "cmp" else [_work(part, values, what) for part in rest]
    if kind == "/" and parts[1] == 0:
        _fail(f"{what} divides by zero")
    if kind == "**" and parts[0] == 0 and parts[1] < 0:
        _fail(f"{what} divides by zero")
    if kind == "cmp":
        ops = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
               "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
        return Fraction(int(all(ops[op](a, b) for op, a, b in zip(rest[0], parts, parts[1:]))))
    result = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b,
              "**": lambda a, b: a ** int(b), "neg": lambda a: -a, "abs": abs, "min": lambda *a: min(a), "max": lambda *a: max(a),
              "and": lambda *a: Fraction(int(all(a))), "or": lambda *a: Fraction(int(any(a))), "not": lambda a: Fraction(int(not a))}[kind](*parts)
    if not abs(result) < 10**12 or result.denominator > 10**18:
        _fail(f"{what} gives a number too large to keep exactly. Choose a larger unit")
    return result


def _numbers(spec):
    """Named numbers with where each came from, and how far it could be."""
    if not isinstance(spec, dict) or len(spec) > NUMBERS:
        _fail(f"numbers maps up to {NUMBERS} names to {{\"value\":n,\"from\":\"person\"}}")
    rows = {}
    for name, row in spec.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _RESERVED:
            _fail(f"{str(name)[:40]!r} cannot name a number. Use up to 40 letters, digits and underscores, starting with a letter")
        if not isinstance(row, dict) or "value" not in row or "from" not in row or set(row) - {"value", "low", "high", "from", "note"}:
            _fail(f'numbers.{name} needs value and from, and may have low, high and note, as '
                  f'{{"value":0.2,"low":0.1,"high":0.4,"from":"usual"}}')
        if row["from"] not in ("person", "source", "usual"):
            _fail(f"numbers.{name}.from is one word, person, source or usual, saying who gave it; put a remark in note")
        if not isinstance(row.get("note", ""), str) or len(row.get("note", "")) > NOTE:
            _fail(f"numbers.{name}.note is a remark of up to {NOTE} characters")
        value = _exact(row["value"], f"numbers.{name}.value")
        if ("low" in row) != ("high" in row):
            _fail(f"numbers.{name} needs both low and high, or neither")
        low, high = (_exact(row[end], f"numbers.{name}.{end}") for end in ("low", "high")) if "low" in row else (value, value)
        if not low <= value <= high:
            _fail(f"numbers.{name} needs low, value and high in that order")
        rows[name] = dict(value=value, low=low, high=high, source=row["from"], **({"note": row["note"]} if row.get("note") else {}))
    if sum(row["low"] < row["high"] for row in rows.values()) > RANGED:
        _fail(f"Give low and high to at most {RANGED} numbers, the ones the answer may hang on")
    return rows


class _Tokens:
    """Gambit's text, one token at a time, with the line each came from."""

    def __init__(self, text):
        self.items, line, i = [], 1, 0
        while i < len(text):
            c = text[i]
            if c == "\n":
                line += 1
                i += 1
            elif c.isspace() or c == ",":
                i += 1
            elif c == '"':
                end = text.find('"', i + 1)
                if end < 0 or "\n" in text[i + 1:end]:
                    _fail(f"Line {line}: a text in quotes never ends")
                if "\\" in text[i + 1:end]:
                    _fail(f"Line {line}: leave backslashes out of names")
                self.items.append(("text", text[i + 1:end], line))
                i = end + 1
            elif c in "{}":
                self.items.append((c, c, line))
                i += 1
            elif c == "(":
                depth, j = 0, i
                while j < len(text):
                    depth += {"(": 1, ")": -1}.get(text[j], 0)
                    if depth == 0 or text[j] == "\n":
                        break
                    j += 1
                if j == len(text) or text[j] != ")":
                    _fail(f"Line {line}: a bracket never closes on its line")
                self.items.append(("word", text[i:j + 1], line))
                i = j + 1
            else:
                j = i
                while j < len(text) and not text[j].isspace() and text[j] not in '{}",()':
                    j += 1
                self.items.append(("word", text[i:j], line))
                i = j
        self.at = 0

    def line(self):
        return self.items[min(self.at, len(self.items) - 1)][2] if self.items else 1

    def take(self, kind, what):
        if self.at >= len(self.items):
            _fail(f"The game text ends where {what} should come. Each place with k moves needs k places under it")
        token = self.items[self.at]
        if token[0] != kind:
            shown = token[1] if token[0] != "text" else f'"{token[1]}"'
            _fail(f"Line {token[2]}: {what} should come here, not {shown[:40]}")
        self.at += 1
        return token[1]

    def more(self):
        return self.at < len(self.items)

    def peek(self):
        return self.items[self.at][1] if self.more() and self.items[self.at][0] != "text" else None


def _slot(word, known, what):
    """A number in the game text: a number, a name from numbers, or a formula in brackets."""
    if word.startswith("("):
        return _formula(word[1:-1], known, what, choices=False)
    if _NAME.fullmatch(word):
        if word not in known:
            _fail(f"{what} uses {word}, which is not in numbers")
        return "name", word
    try:
        return "num", _exact(word, what)
    except ValueError:
        _fail(f"{what} must be a number, a name from numbers or a formula in brackets, not {word[:40]!r}")


def _efg(text, known):
    """Read Gambit's text into sides, places and information sets. Every rule is checked before anything runs."""
    if not isinstance(text, str) or not text.strip() or len(text) > TEXT:
        _fail(f"game must be Gambit's text of up to {TEXT:,} characters")
    tokens = _Tokens(text)
    if [tokens.take("word", "EFG"), tokens.take("word", "2")] != ["EFG", "2"] or tokens.take("word", "R") not in ("R", "D"):
        _fail('Start the game with EFG 2 R "title" { "side one" "side two" } ""')
    _label(tokens.take("text", "the title in quotes"), "The title", empty=True)
    tokens.take("{", "{ and the names of the sides")
    sides = []
    while tokens.peek() != "}":
        sides.append(_label(tokens.take("text", 'a side\'s name in quotes, or }'), "A side's name"))
    tokens.take("}", "}")
    if not 2 <= len(sides) <= SIDES or len(set(sides)) != len(sides):
        _fail(f"Name 2 to {SIDES} different sides in the first line")
    if tokens.more() and tokens.items[tokens.at][0] == "text":
        tokens.take("text", "a comment")
    nodes, sets, chance = [], {}, {}
    pending = [(None, 0)]  # Where the next line hangs, and how deep.
    endings = {}
    while pending:
        if len(nodes) >= NODES:
            _fail(f"The game has more than {NODES:,} places. Leave out moves that change nothing, or merge alike endings")
        parent, depth = pending.pop()
        if depth > DEPTH:
            _fail(f"The tree is more than {DEPTH} moves deep")
        line = tokens.line()
        kind = tokens.take("word", "c, p or t for the next place")
        if kind not in ("c", "p", "t"):
            _fail(f"Line {line}: a place starts with c for luck, p for a move or t for an ending, not {kind[:20]!r}")
        _label(tokens.take("text", 'its name in quotes, often ""'), f"Line {line}: the name of a place", empty=True)
        node = dict(kind=kind, line=line, depth=depth, parent=parent)
        if kind == "t":
            word = tokens.take("word", "the number of the ending")
            number = _count(word)
            if not number:
                _fail(f"Line {line}: number each ending 1, 2, 3 and so on, not {word[:20]!r}")
            _label(tokens.take("text", 'the name of the ending in quotes, often ""'), f"Line {line}: the name of an ending", empty=True)
            tokens.take("{", "{ and what the ending is worth to each side")
            pays = []
            while tokens.peek() != "}":
                pays.append(_slot(tokens.take("word", "a number for each side, or }"), known, f"Line {line}: what the ending is worth"))
            tokens.take("}", "}")
            if len(pays) != len(sides):
                _fail(f"Line {line}: give {len(sides)} numbers, one for each side in the order of the first line, not {len(pays)}")
            if number in endings and endings[number][0] != pays:
                _fail(f"Line {line}: ending {number} already has other numbers on line {endings[number][1]}. Give each ending its own number")
            endings.setdefault(number, (pays, line))
            node["pays"] = pays
        else:
            if kind == "p":
                word = tokens.take("word", "the number of the side that moves")
                if not 1 <= (_count(word) or 0) <= len(sides):
                    _fail(f"Line {line}: the side that moves must be a number from 1 to {len(sides)}, not {word[:20]!r}")
                node["side"] = _count(word) - 1
            word = tokens.take("word", "the number of the information set")
            number = _count(word)
            if not number:
                _fail(f"Line {line}: number each information set 1, 2, 3 and so on, not {word[:20]!r}")
            name = _label(tokens.take("text", "the name of the information set in quotes"), f"Line {line}: the name of an information set", empty=True)
            tokens.take("{", "{ and the moves")
            moves, chances = [], []
            while tokens.peek() != "}":
                moves.append(_label(tokens.take("text", "a move in quotes, or }"), f"Line {line}: a move"))
                if kind == "c":
                    chances.append(_slot(tokens.take("word", "the chance of that move"), known, f"Line {line}: a chance"))
            tokens.take("}", "}")
            if not 1 <= len(moves) <= MOVES or len(set(moves)) != len(moves):
                _fail(f"Line {line}: give 1 to {MOVES} moves with different names")
            outcome = tokens.take("word", "0 after the moves")
            if outcome != "0":
                _fail(f"Line {line}: write 0 after the moves. Put what an ending is worth on its t line only")
            node |= dict(moves=moves, children=[])
            if kind == "c":
                key = number
                if key in chance and chance[key][0] != (moves, chances):
                    _fail(f"Line {line}: luck number {key} is used again with other moves or chances on line {chance[key][1]}. Give it a new number")
                chance.setdefault(key, ((moves, chances), line))
                node["chances"] = chances
            else:
                key = (node["side"], number)
                if key in sets:
                    first = sets[key]
                    if first["moves"] != moves:
                        _fail(f"Line {line}: {sides[key[0]]}'s information set {number} offers {', '.join(first['moves'])} on line "
                              f"{first['line']} but {', '.join(moves)} here. Places a side cannot tell apart offer the same moves")
                    if name and first["label"] and name != first["label"]:
                        _fail(f"Line {line}: {sides[key[0]]}'s information set {number} is called {first['label']!r} on line "
                              f"{first['line']} and {name!r} here. Use one name, or a new number")
                    first["label"] = first["label"] or name
                else:
                    if len(sets) >= SETS:
                        _fail(f"The game has more than {SETS:,} information sets")
                    sets[key] = dict(side=node["side"], number=number, label=name, moves=moves, line=line, nodes=[])
                sets[key]["nodes"].append(len(nodes))
                node["set"] = key
        if parent is not None:
            nodes[parent]["children"].append(len(nodes))
        if kind != "t":
            pending.extend((len(nodes), depth + 1) for _ in node["moves"])
        nodes.append(node)
    if tokens.more():
        _fail(f"Line {tokens.line()}: the tree is already complete here. Each place with k moves has exactly k places under it")
    return sides, nodes, sets


def _table(spec, known):
    """Moves made at the same time, written out as a tree in which nobody sees the others' moves."""
    if not isinstance(spec, dict) or not {"moves", "pays"} <= set(spec) <= {"moves", "pays", "let"}:
        _fail('table needs moves and pays, and may have let, as {"moves":{"me":[...],"rival":[...]},"pays":[...]}')
    moves = spec["moves"]
    if not isinstance(moves, dict) or not 2 <= len(moves) <= SIDES:
        _fail(f"table.moves maps 2 to {SIDES} sides to their moves")
    sides, listed, values = [], [], []
    for side, row in moves.items():
        sides.append(_label(side, "A side's name"))
        if isinstance(row, dict) and 2 <= len(row) <= MOVES:
            names = [_label(name, f"A move of {side}") for name in row]
            numbers = [_exact(value, f"table.moves.{side}.{name}") for name, value in row.items()]
            if len(set(names)) != len(names) or len(set(numbers)) != len(numbers):
                _fail(f"table.moves.{side} gives two moves the same name or the same number")
            listed.append(names)
            values.append(numbers)
            continue
        if not isinstance(row, list) or not 2 <= len(row) <= MOVES:
            _fail(f"table.moves.{side} must list 2 to {MOVES} moves, or map 2 to {MOVES} names of moves to numbers")
        names, numbers = [], []
        for move in row:
            if isinstance(move, (int, float)) and type(move) is not bool:
                number = _exact(move, f"A move of {side}")
                names.append(f"{float(number):g}")
                numbers.append(number)
            else:
                names.append(_label(move, f"A move of {side}"))
                numbers.append(_decimal(move))
        if len(set(names)) != len(names) or None not in numbers and len(set(numbers)) != len(numbers):
            _fail(f"table.moves.{side} names a move twice")
        listed.append(names)
        values.append(numbers)
    if len(set(sides)) != len(sides):
        _fail("Give each side a different name")
    cells = math.prod(map(len, listed))
    if cells > CELLS:
        _fail(f"The table has {cells:,} combinations of moves, more than {CELLS:,}. Keep fewer moves")

    def move_of(side_index, value, what):
        """A move named by its text or its number."""
        names, numbers = listed[side_index], values[side_index]
        if isinstance(value, str) and value.strip() in names:
            return names.index(value.strip())
        try:
            number = _exact(value, what)
        except ValueError:
            number = None
        if number is not None and number in numbers:
            return numbers.index(number)
        _fail(f"{what} must be one of {', '.join(names)}")

    def by_side(row, what):
        """What a row gives each side, its sides named as the table's own are: without the spaces around them."""
        named = {}
        for side, value in row.items():
            side = side.strip() if isinstance(side, str) else side
            if side in named:
                _fail(f"{what} names {side} twice")
            named[side] = value
        return named

    pays = spec["pays"]
    grid = {}
    if isinstance(pays, list):
        if "let" in spec:
            _fail("let goes with pays as formulas. Leave it out when pays lists every combination")
        for i, row in enumerate(pays):
            if not isinstance(row, dict) or set(row) != {"moves", "pays"} or not isinstance(row["moves"], dict) or not isinstance(row["pays"], dict):
                _fail(f'table.pays[{i}] must be {{"moves":{{side: move}},"pays":{{side: number}}}}')
            moved, paid = by_side(row["moves"], f"table.pays[{i}].moves"), by_side(row["pays"], f"table.pays[{i}].pays")
            if set(moved) != set(sides) or set(paid) != set(sides):
                _fail(f"table.pays[{i}] needs a move and a number for each of {', '.join(sides)}")
            cell = tuple(move_of(k, moved[side], f"table.pays[{i}].moves.{side}") for k, side in enumerate(sides))
            if cell in grid:
                _fail(f"table.pays[{i}] repeats the combination {', '.join(listed[k][m] for k, m in enumerate(cell))}")
            grid[cell] = [_formula(paid[side], known, f"table.pays[{i}].pays.{side}", choices=False) for side in sides]
        missing = [cell for cell in product(*map(range, map(len, listed))) if cell not in grid]
        if missing:
            shown = "; ".join(", ".join(f"{sides[k]} {listed[k][m]}" for k, m in enumerate(cell)) for cell in missing[:3])
            _fail(f"table.pays leaves out {len(missing)} of the {cells} combinations, such as {shown}. Give every combination once")
        return sides, listed, grid, None
    pays = by_side(pays, "table.pays") if isinstance(pays, dict) else None
    if pays is None or set(pays) != set(sides):
        _fail(f"table.pays lists every combination, or gives one formula for each of {', '.join(sides)}")
    bad = [side for side, numbers in zip(sides, values) if None in numbers]
    if bad:
        _fail(f"pays as formulas needs a number for each move, and {bad[0]}'s moves are names. Map each name to a number, as "
              f'{{"jab":1,"skip":0}}, or list every combination')
    clash = [side for side in sides if not _NAME.fullmatch(side) or side in _RESERVED or side in known]
    if clash:
        _fail(f"{clash[0]!r} cannot stand for a move in a formula. Name the sides with letters, digits and underscores, apart from numbers")
    steps, names, shared = {}, set(known) | set(sides), spec.get("let", {})
    if not isinstance(shared, dict) or len(shared) > 12:
        _fail("table.let maps up to 12 names to formulas")
    for name, text in shared.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in names or name in _RESERVED:
            _fail(f"{str(name)[:40]!r} cannot name a step in let. Use a new name of letters, digits and underscores")
        steps[name] = _formula(text, names, f"table.let.{name}")
        names.add(name)
    formulas = {side: _formula(pays[side], names, f"table.pays.{side}") for side in sides}
    return sides, listed, (values, steps, formulas), "formulas"


def _tree_of_table(sides, listed):
    """One place for each side in turn. Each side's places share one information set, so nobody sees a move before choosing."""
    nodes, sets, cells = [], {}, []

    def grow(level, parent, cell):
        index = len(nodes)
        if parent is not None:
            nodes[parent]["children"].append(index)
        if level == len(sides):
            nodes.append(dict(kind="t", line=0, depth=level, parent=parent, cell=tuple(cell)))
            cells.append(tuple(cell))
            return
        key = (level, 1)
        sets.setdefault(key, dict(side=level, number=1, label=sides[level], moves=listed[level], line=0, nodes=[]))["nodes"].append(index)
        nodes.append(dict(kind="p", line=0, depth=level, parent=parent, side=level, set=key, moves=listed[level], children=[]))
        for move in range(len(listed[level])):
            grow(level + 1, index, [*cell, move])
    grow(0, None, [])
    return nodes, sets


def _own_paths(nodes, sets, sides):
    """Refuse a game in which a side forgets what it did or knew. Learning needs every side to remember."""
    for key, spec in sets.items():
        side, seen = spec["side"], None
        for index in spec["nodes"]:
            path, child, at = [], index, nodes[index]["parent"]
            while at is not None:
                node = nodes[at]
                if node["kind"] == "p" and node["side"] == side:
                    path.append((node["set"], node["children"].index(child)))
                child, at = at, node["parent"]
            if seen is None:
                seen = (path, index)
            elif path != seen[0]:
                _fail(f"Line {nodes[index]['line']}: {sides[side]} cannot tell this place from line {nodes[seen[1]]['line']}, though it "
                      "got there by other moves of its own. Every side remembers its own moves: give these places different information sets")


def _game(binding, numbers):
    """Sides, tree, information sets and the formula for every number in it, from the game text or the table."""
    known = set(numbers)
    if ("game" in binding) == ("table" in binding):
        _fail("Give the game either as Gambit's text in game, or as moves made at the same time in table")
    if "game" in binding:
        sides, nodes, sets = _efg(binding["game"], known)
        game = dict(sides=sides, nodes=nodes, sets=sets, formulas=None, table=None)
    else:
        sides, listed, grid, how = _table(binding["table"], known)
        nodes, sets = _tree_of_table(sides, listed)
        game = dict(sides=sides, nodes=nodes, sets=sets, formulas=(grid, how), table=listed)
    _own_paths(nodes, sets, sides)
    game["assumed"] = _assumed(game, binding.get("assume", {}), known)
    free = {key: spec for key, spec in sets.items() if key not in game["assumed"]}
    given = {sets[key]["side"] for key in game["assumed"]}
    choice = [any(spec["side"] == side and len(spec["moves"]) > 1 for spec in free.values()) for side in range(len(sides))]
    game["fixed"] = [side for side in range(len(sides)) if not choice[side] and side in given]
    for side in range(len(sides)):
        if not choice[side] and side not in given:
            _fail(f"{sides[side]} never has a choice, so it is no side in this game. Leave it out, or give it a move")
    game["once"] = all(sum(spec["side"] == side for spec in free.values()) == 1 for side in range(len(sides)) if side not in game["fixed"])
    unnamed = [spec for spec in free.values() if not spec["label"] and len(spec["moves"]) > 1
               and sum(t["side"] == spec["side"] for t in free.values()) > 1]
    if unnamed:
        _fail(f"Line {unnamed[0]['line']}: name each information set of {sides[unnamed[0]['side']]} in quotes after its number, such as "
              '"has no rival", so the reader can tell where it moves')
    return game


def _assumed(game, assume, known):
    """How sides play that are taken as given, say from data, rather than worked out: their information sets become luck."""
    sides, sets = game["sides"], game["sets"]
    if not isinstance(assume, dict):
        _fail('assume maps a side to how it plays, as {"keeper":{"natural side":0.57,"other side":0.43}}')
    found = {}
    for name, row in assume.items():
        if name not in sides:
            _fail(f"assume names {str(name)[:40]!r}, which is not a side: one of {', '.join(sides)}")
        side = sides.index(name)
        own = [key for key, spec in sets.items() if spec["side"] == side]
        if not isinstance(row, dict) or not row:
            _fail(f"assume.{name} maps each of its moves to a share, or each of its information sets by name to that")
        if len(own) == 1 and set(row) <= set(sets[own[0]]["moves"]):
            rows = {own[0]: row}
        else:
            labels = {sets[key]["label"]: key for key in own}
            if set(row) - set(labels):
                _fail(f"assume.{name} names {', '.join(sorted(set(row) - set(labels)))[:80]}; give its information sets by name: "
                      f"{', '.join(map(repr, labels))}")
            rows = {labels[label]: shares for label, shares in row.items()}
        for key, shares in rows.items():
            moves, where = sets[key]["moves"], f"assume.{name}" + (f".{sets[key]['label']}" if len(own) > 1 else "")
            if not isinstance(shares, dict) or set(shares) != set(moves):
                _fail(f"{where} gives a share for each of {', '.join(moves)}, and no other")
            found[key] = [_formula(shares[move], known, f"{where}.{move}", choices=False) for move in moves]
    return found


def _values(game, numbers):
    """Every chance and every ending's numbers, exactly, at these values of the named numbers."""
    pays, chances = {}, {}
    nodes, sides = game["nodes"], game["sides"]
    if game["table"] is not None:
        grid, how = game["formulas"]
        for index, node in enumerate(nodes):
            if node["kind"] != "t":
                continue
            cell, where = node["cell"], ", ".join(f"{side} {game['table'][k][m]}" for k, (side, m) in enumerate(zip(sides, node["cell"])))
            if how is None:
                pays[index] = [_work(slot, numbers, f"What {side} gets at {where}") for side, slot in zip(sides, grid[cell])]
            else:
                values, steps, formulas = grid
                known = dict(numbers) | {side: values[k][m] for k, (side, m) in enumerate(zip(sides, cell))}
                for name, step in steps.items():
                    known[name] = _work(step, known, f"let.{name} at {where}")
                pays[index] = [_work(formulas[side], known, f"The formula for {side} at {where}") for side in sides]
    else:
        for index, node in enumerate(nodes):
            if node["kind"] == "t":
                pays[index] = [_work(slot, numbers, f"Line {node['line']}: what the ending is worth") for slot in node["pays"]]
            elif node["kind"] == "c":
                row = [_work(slot, numbers, f"Line {node['line']}: a chance") for slot in node["chances"]]
                if min(row) < 0 or sum(row) != 1:
                    _fail(f"Line {node['line']}: chances must be 0 or more and add up to exactly 1, and these add up to {float(sum(row)):g}. "
                          "Write the last one as (1 - ...) or as fractions such as 1/3")
                chances[index] = row
    for key, slots in game["assumed"].items():
        spec = game["sets"][key]
        row = [_work(slot, numbers, f"How {game['sides'][spec['side']]} is taken to play") for slot in slots]
        if min(row) < 0 or sum(row) != 1:
            _fail(f"The shares taken as given for {game['sides'][spec['side']]} must be 0 or more and add up to exactly 1, and these add up "
                  f"to {float(sum(row)):g}. Write the last one as (1 - ...) or as fractions such as 1/3")
        for index in spec["nodes"]:
            chances[index] = row
    return pays, chances


def _move(game, side, value, what):
    """One of a side's moves, for a game where every side moves once."""
    spec = next(s for key, s in game["sets"].items() if s["side"] == side and key not in game["assumed"])
    names = spec["moves"]
    if isinstance(value, str) and value.strip() in names:
        return names.index(value.strip())
    try:
        number = _exact(value, what)
    except ValueError:
        number = None
    matches = [i for i, name in enumerate(names) if number is not None and _numeric(name) == number]
    if len(matches) == 1:
        return matches[0]
    _fail(f"{what} must be one of {', '.join(names)}")


def _numeric(text):
    """A move's name read as a number, such as the price 2.80, or None."""
    return _decimal(text)


def binding(parameters):
    """Check everything the agent sent and turn it into the job for the process. Nothing runs yet."""
    if not isinstance(parameters, dict):
        _fail("The openspiel binding must be an object")
    allowed = {"me", "game", "table", "numbers", "now", "move", "claim", "unit", "times", "assume"}
    if unknown := sorted(set(parameters) - allowed):
        _fail(f"The openspiel binding takes {', '.join(sorted(allowed))}, not {', '.join(unknown)}")
    numbers = _numbers(parameters.get("numbers", {}))
    game = _game(parameters, numbers)
    sides = game["sides"]
    if parameters.get("me") not in sides:
        _fail(f"me must name the side whose question it is: one of {', '.join(sides)}")
    me = sides.index(parameters["me"])
    # The sentence calls the asker you, and every other side by its name, so another side named you, me or I would read as the
    # asker: "If me sees your move before answering".
    if taken := [side for k, side in enumerate(sides) if k != me and side.casefold() in ("you", "me", "i")]:
        _fail(f'Name the side "{taken[0]}" something other than "you", "me" or "I": the sentence calls the asker you, and any of '
              f"these would read as the asker")
    if me in game["fixed"] or any(game["sets"][key]["side"] == me for key in game["assumed"]):
        _fail("assume is for how the others play. Your own moves are what the question is about")
    unit = _label(parameters.get("unit", ""), "unit", empty=True)
    times = _label(parameters.get("times", ""), "times", empty=True)
    now = move = None
    if "now" in parameters or "move" in parameters:
        if not game["once"]:
            _fail("now and move work where every side moves once, as in a table. Leave them out of a game where a side moves more often")
    if "now" in parameters:
        choosing = [side for k, side in enumerate(sides) if k not in game["fixed"]]
        if not isinstance(parameters["now"], dict) or set(parameters["now"]) != set(choosing):
            _fail(f"now gives what each of {', '.join(choosing)} does today")
        now = [0 if k in game["fixed"] else _move(game, k, parameters["now"][side], f"now.{side}") for k, side in enumerate(sides)]
    if "move" in parameters:
        move = _move(game, me, parameters["move"], "move")
    claim = parameters.get("claim")
    if claim is not None:
        if not isinstance(claim, list) or len(claim) != 2 or claim[0] not in _COMPARE:
            _fail('Write the claim as [">", number] or [">", "now"], with <, <=, > or >=, about what you get once it settles')
        if claim[1] == "now" and now is None:
            _fail('A claim against "now" needs now, what each side does today')
        claim = [claim[0], "now" if claim[1] == "now" else _exact(claim[1], "The claimed number")]
    base = {name: row["value"] for name, row in numbers.items()}
    variants = [("", "", base)]
    for name, row in numbers.items():
        if row["low"] < row["high"]:
            variants += [(name, end, base | {name: row[end]}) for end in ("low", "high")]
    steps = _steps(game)
    if steps * len(variants) > STEPS:
        each = (f", {steps:,} for each of the {len(variants)} sets of numbers: as given, and with each range at its low and its high"
                if len(variants) > 1 else "")
        _fail(f"Working out every ending would take {steps * len(variants):,} steps of arithmetic, more than {STEPS:,}{each}. Give a "
              "range to fewer numbers, keep fewer moves, or name a step the formulas share in let")
    worked, digits = [], []
    for name, end, values in variants:
        try:
            pays, chances = _values(game, values)
            digits.append(_common(game, pays, chances))
            worked.append((pays, chances))
        except ValueError as error:
            if not name:
                raise
            _fail(f"With {name} at its {end} of {float(values[name]):g}: {error}")
    return dict(game=game, me=me, now=now, move=move, claim=claim, unit=unit, times=times, numbers=numbers,
                variants=[(name, end, values) for name, end, values in variants], worked=worked, digits=digits)


def _text(value):
    """An exact number as Gambit writes it."""
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _written(value):
    """A number as OpenSpiel's reader takes it. It reads each side of a / as a 32-bit whole number, so a fraction with a larger
    side is written as the nearest double instead. OpenSpiel learns in doubles anyway; counting gets the exact numbers apart."""
    if value.denominator == 1 or abs(value.numerator) < 2**31 and value.denominator < 2**31:
        return _text(value)
    return repr(float(value))


def _dead(game, chances):
    """Which places lie under a chance of 0, where play never comes. Every place comes after the one above it, so one pass down
    the list finds them all."""
    dead = [False] * len(game["nodes"])
    for index, node in enumerate(game["nodes"]):
        for at, child in enumerate(node.get("children", ())):
            dead[child] = dead[index] or index in chances and chances[index][at] == 0
    return dead


def efg_text(game, pays, chances, title="game", prune=False):
    """The game as Gambit's text, written here from the checked tree, so OpenSpiel only ever reads text Milfoil wrote. Sets whose play
    is taken as given are written as luck. With prune, the places under a chance of 0 are left out, as no round of learning
    would learn anything there, and the sets left are numbered again: OpenSpiel takes each side's sets numbered from 1 with
    none missing."""
    dead = _dead(game, chances) if prune else [False] * len(game["nodes"])
    names = " ".join(f'"{side}"' for side in game["sides"])
    lines, endings, luck = [f'EFG 2 R "{title}" {{ {names} }} ""'], 0, 0
    numbers = {}
    for key, spec in sorted(game["sets"].items(), key=lambda item: item[1]["nodes"][0]):
        if key not in game["assumed"] and not all(dead[index] for index in spec["nodes"]):
            numbers[key] = sum(1 for other in numbers if other[0] == key[0]) + 1
    for index, node in enumerate(game["nodes"]):
        if dead[index]:
            continue
        if node["kind"] == "t":
            endings += 1
            lines.append(f't "" {endings} "" {{ {" ".join(_written(x) for x in pays[index])} }}')
        elif node["kind"] == "c" or node["set"] in game["assumed"]:
            luck += 1
            moves = " ".join(f'"{move}" {_written(p)}' for move, p in zip(node["moves"], chances[index]) if p or not prune)
            lines.append(f'c "" {luck} "" {{ {moves} }} 0')
        else:
            spec = game["sets"][node["set"]]
            moves = " ".join(f'"{move}"' for move in node["moves"])
            lines.append(f'p "" {node["side"] + 1} {numbers[node["set"]]} "{spec["label"]}" {{ {moves} }} 0')
    return "\n".join(lines) + "\n", numbers


def job(spec):
    """What the process needs: the tree, every variant's numbers, and the text OpenSpiel reads."""
    game = spec["game"]
    written, numbers_of_sets = efg_text(game, *spec["worked"][0])
    keys = sorted(numbers_of_sets, key=lambda key: game["sets"][key]["nodes"][0])
    order = {key: i for i, key in enumerate(keys)}
    shape = []
    for node in game["nodes"]:
        if node["kind"] == "t":
            shape.append(["t"])
        elif node["kind"] == "c" or node["set"] in game["assumed"]:
            shape.append(["c", node["moves"], node["children"]])
        else:
            shape.append(["p", node["side"], order[node["set"]], node["children"]])
    sets = [dict(side=game["sets"][key]["side"], number=numbers_of_sets[key], label=game["sets"][key]["label"],
                 moves=game["sets"][key]["moves"]) for key in keys]
    variants = []
    for (name, end, _), (pays, chances), digits in zip(spec["variants"], spec["worked"], spec["digits"]):
        # OpenSpiel learns from the game without the places under a chance of 0; where that leaves sets out, numbers says what
        # each set is numbered there, None for one left out.
        text, live = efg_text(game, pays, chances, prune=True)
        variants.append(dict(name=name, end=end, efg=text, digits=digits,
                             pays={str(i): [_text(x) for x in row] for i, row in pays.items()},
                             chances={str(i): [_text(x) for x in row] for i, row in chances.items()},
                             **({"numbers": [live.get(key) for key in keys]} if live != numbers_of_sets else {})))
    assumed = [dict(side=game["sets"][key]["side"], label=game["sets"][key]["label"], moves=game["sets"][key]["moves"],
                    shares=[float(x) for x in spec["worked"][0][1][game["sets"][key]["nodes"][0]]]) for key in game["assumed"]]
    # The game as written, for the evidence, where OpenSpiel was given less of it.
    return dict(sides=game["sides"], me=spec["me"], shape=shape, sets=sets, variants=variants, now=spec["now"], move=spec["move"],
                once=game["once"], table=game["table"] is not None, fixed=game["fixed"], assumed=assumed,
                **({"game": written} if written != variants[0]["efg"] else {}))


def _memory(pid):
    """What a process holds now, in bytes."""
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(shown or 0) * 1024


def _stop(process):
    """Stop the process and all it started. macOS refuses the signal for a group already on its way out, which is no matter."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _talk(process, given):
    """Send the job and read the answer while the process's memory is watched. Keeps at most ANSWER bytes of the answer and
    the last TAIL bytes of the error stream, so nothing the process prints can fill this one. Says whether it was stopped
    for its memory or for the size of its answer."""
    out, tail, watched = bytearray(), bytearray(), time.monotonic()
    with selectors.DefaultSelector() as selector:
        os.set_blocking(process.stdin.fileno(), False)
        selector.register(process.stdin, selectors.EVENT_WRITE)
        selector.register(process.stdout, selectors.EVENT_READ)
        selector.register(process.stderr, selectors.EVENT_READ)
        while selector.get_map():
            for key, _ in selector.select(timeout=0.5):
                if key.fileobj is process.stdin:
                    try:
                        given = given[os.write(key.fd, given[:1 << 16]):]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        given = given[:0]
                    if not given:
                        selector.unregister(process.stdin)
                        process.stdin.close()
                    continue
                chunk = os.read(key.fd, 1 << 16)
                if not chunk:
                    selector.unregister(key.fileobj)
                elif key.fileobj is process.stderr:
                    tail = (tail + chunk)[-TAIL:]
                else:
                    out += chunk
                    if len(out) > ANSWER:
                        _stop(process)
                        return out, tail, "large"
            if time.monotonic() - watched >= 0.5:  # Only how often memory is looked at; no answer depends on it.
                watched = time.monotonic()
                if _memory(process.pid) > MEMORY:
                    _stop(process)
                    return out, tail, "heavy"
    return out, tail, None


def _isolated(work):
    """Solve in a process of its own, with none of this one's settings, keys or files, and its memory watched from here."""
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase(),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
        process = subprocess.Popen([sys.executable, "-B", "-P", str(Path(__file__).with_name("_openspiel_run.py"))], cwd=box, env=env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        stopped = None
        try:
            out, tail, stopped = _talk(process, memoryview(json.dumps(work | dict(seconds=SECONDS)).encode()))
            if stopped is None:
                process.wait()  # It has closed what it writes to and is on its way out; stopping it now would mistake how it ended.
        finally:
            if process.poll() is None:
                _stop(process)
            process.wait()
            for stream in (process.stdin, process.stdout, process.stderr):
                stream.close()
    if stopped == "heavy":
        _fail(f"Solving the game needed more than {MEMORY >> 30} GB of memory. Keep fewer moves or fewer places" if MEMORY >= 1 << 30 else
              f"Solving the game needed more than {MEMORY >> 20} MB of memory. Keep fewer moves or fewer places")
    if stopped == "large":
        _fail(f"The answer of the process that solves the game was larger than {ANSWER >> 20} MB, so it was not read. Keep fewer moves "
              "or fewer places")
    if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        _fail(f"Solving the game was stopped after {SECONDS} seconds of computing. Keep fewer moves or fewer places")
    if process.returncode:
        last = (tail.decode("utf-8", "replace").strip().splitlines() or [""])[-1]
        _fail(f"The game could not be solved: the process that solves it stopped with code {process.returncode} before it answered"
              + (f" ({last})." if last and len(last) <= 200 else "."))
    try:
        got = json.loads(out)
    except (ValueError, RecursionError):
        got = None
    if not isinstance(got, dict):
        _fail("The process that solves the game gave back no answer that could be read, so there is none to show. Ask again; if it "
              "happens again, keep fewer moves or fewer places")
    if "error" in got:
        _fail(str(got["error"])[:600])
    return got



def _show(value, digits=4):
    """A number as a reader writes it."""
    return f"{float(f'{float(value):.{digits}g}') + 0.0:,.12g}"


def _once(power, times=None):
    """How rarely, from its chance as a power of 10, as a reader says it: about once in 17 million nights. The power is turned
    back in decimal arithmetic, which is the same on every computer, never with the platform's own power function."""
    from decimal import Decimal, localcontext

    tail = f" {times}" if times else ""
    if power > -15:
        with localcontext() as context:
            context.prec = 30
            every = float(f"{Decimal(10) ** Decimal(repr(-power)):.2g}")
        for word, size in (("trillion", 1e12), ("billion", 1e9), ("million", 1e6)):
            if every >= size:
                return f"about once in {_show(every / size, 2)} {word}{tail}"
        return f"about once in {_show(every, 2)}{tail}"
    return f"about once in 10^{round(-power)}{tail}"


def _percent(share):
    share = float(share)
    return "under 1%" if 0 < share < 0.005 else "over 99%" if 0.995 < share < 1 else f"{round(100 * share)}%"


def _amount(value, unit):
    return _show(value) + (f" {unit}" if unit else "")


def _places(value, places):
    """An exact number rounded to so many places after the point, written out in full, without zeros at the end."""
    rounded = round(value, places)
    whole, part = divmod(int(abs(rounded) * 10**places), 10**places)
    text = f"{whole:,}" + (f".{part:0{places}d}".rstrip("0") if part else "")
    return f"-{text}" if rounded < 0 else text


def _told(values, against=None):
    """Exact amounts from the least to the most, written with just enough places after the point to tell each end from against
    and the two ends from each other, where four digits are not enough: one amount where the ends are the same, or differ only
    past the 30th place after the point. With against, against is given back too, written to as many places. None where an
    end differs from against only past the 30th place."""
    def exact(x):
        return Fraction(repr(x)) if isinstance(x, float) else Fraction(x)
    low, high, against = exact(min(values)), exact(max(values)), None if against is None else exact(against)
    # Rounded to more places, two numbers told apart can come together again, so each count of places is tried on its own.
    told = [(places, _places(low, places), _places(high, places)) for places in range(31)]
    told = [row for row in told if against is None or _places(against, row[0]) not in row[1:]]
    if not told:
        return None
    places, lo, hi = next((row for row in told if row[1] != row[2]), told[0]) if low != high else told[0]
    text = lo if lo == hi else f"{lo} to {hi}"
    return text if against is None else (text, _places(against, places))


def _span(values, unit):
    """From the least to the most of these amounts, or one where they are the same; where four digits write the two ends alike,
    with as many places after the point as it takes to tell them apart."""
    low, high = min(values), max(values)
    if high - low <= 1e-9 * (1 + abs(high)):
        return _amount(low, unit)
    if _show(low) != _show(high):
        return f"{_show(low)} to {_amount(high, unit)}"
    return _told(values) + (f" {unit}" if unit else "")


def _spread(values, unit):
    """What a side gets over the ways of one group, which differ only where play comes at most once in a million: one amount
    where they all give the same, else from the least to the most, with as many digits as it takes to tell the two apart."""
    low, high = min(values), max(values)
    if low == high:
        return _amount(low, unit)
    if _show(low) != _show(high):
        return f"{_show(low)} to {_amount(high, unit)}"
    return _told(values) + (f" {unit}" if unit else "")


def _ways(places, me):
    """The ways to settle, one per group of places alike but for moves made at most once in a million, what you get first."""
    groups = {}
    for i, row in enumerate(places):
        groups.setdefault(row["group"], []).append(i)
    return sorted(groups.values(), key=lambda members: -places[members[0]]["gets"][me])


def _yours(places, ways, me):
    """What you get in each way to settle, as it is said, without the unit: one amount, or from the least to the most over the
    ways of a group, worked out exactly. Where ways that give different amounts would read the same, they are written with as
    many places after the point as it takes to tell them apart."""
    def exact(x):
        return Fraction(repr(x)) if isinstance(x, float) else Fraction(x)
    values = [sorted({exact(_gets(places[i], me)) for i in members}) for members in ways]
    texts = [_show(places[members[0]]["gets"][me]) if len(v) == 1 else _spread(v, "") for members, v in zip(ways, values)]
    for text in set(texts):
        alike = [k for k, said in enumerate(texts) if said == text]
        if len({tuple(values[k]) for k in alike}) < 2:
            continue
        for digits in range(31):
            ends = {k: (_places(values[k][0], digits), _places(values[k][-1], digits)) for k in alike}
            told = {k: lo if lo == hi else f"{lo} to {hi}" for k, (lo, hi) in ends.items()}
            if (len(set(told.values())) == len({tuple(values[k]) for k in alike})
                    and all(lo != hi for k, (lo, hi) in ends.items() if len(values[k]) > 1)):
                for k in alike:
                    texts[k] = told[k]
                break
    return texts


def _listed(parts, word="and"):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" {word} {parts[-1]}"


class _Reader:
    """Words for what the process found, in the reader's terms."""

    def __init__(self, spec, work):
        self.sides, self.me, self.sets = work["sides"], spec["me"], work["sets"]
        self.unit, self.times = spec["unit"], spec["times"]
        self.several = {side: sum(1 for s in self.sets if s["side"] == side) > 1 for side in range(len(self.sides))}

    def who(self, side):
        return "you" if side == self.me else self.sides[side]

    def often(self, share):
        return f"on {_percent(share)} of {self.times}" if self.times else f"{_percent(share)} of the time"

    def moves(self, play, side, always=True, reach=None, most=6, floor=RARE):
        """How one side plays, set by set, without its name. With reach, only where play comes at least as often as floor, and
        a set that is not always reached says how often of the times it comes to that. Past the most sets play comes to most
        often, it only counts them."""
        parts = []
        for s, spec in enumerate(self.sets):
            if spec["side"] != side or len(spec["moves"]) < 2 or play[s] is None or reach is not None and (reach[s] < floor or not reach[s]):
                continue
            sometimes = reach is not None and reach[s] < 0.999
            used = [(move, share) for move, share in zip(spec["moves"], play[s]) if share >= 0.005]
            if len(used) == 1 and any(0 < share < 0.005 for share in play[s]):
                said = f"almost always {used[0][0]}"  # Against a move made always, the others might answer otherwise.
            elif len(used) == 1:
                said = f"always {used[0][0]}" if always and not self.several[side] and not sometimes else used[0][0]
            else:
                said = ", ".join(f"{move} {_percent(share) + ' of those times' if sometimes else self.often(share)}"
                                 for move, share in used[:-1]) + f", otherwise {used[-1][0]}"
            named = (self.several[side] or sometimes) and spec["label"] and spec["label"] != self.sides[side]
            parts.append((-(reach[s] if reach is not None else 1), s, f"({spec['label']}) {said}" if named else said))
        if not parts:
            return None
        kept = sorted(sorted(parts)[:most], key=lambda part: part[1])
        rest = len(parts) - len(kept)
        return "; ".join(part[2] for part in kept) + (f"; and at {rest} more {'place' if rest == 1 else 'places'}" if rest else "")

    def way(self, play, side, reach=None, floor=RARE):
        said = self.moves(play, side, reach=reach, floor=floor)
        return f"{self.who(side)}: {said}" if said else None

    def place(self, play, sides=None, reach=None, chooses=None):
        """How the sides play, you first. chooses is how likely play is to give one of them a choice at all, as a power of 10,
        None where it never does. Where play comes to each place too rarely to name it, that says how rarely; where it comes
        to one of many such places often enough, they are named after all."""
        order = [self.me] + [k for k in range(len(self.sides)) if k != self.me]
        sides = [side for side in order if sides is None or side in sides]
        said = "; ".join(filter(None, (self.way(play, side, reach) for side in sides)))
        if said or chooses is None:
            return said or "nobody has a choice to make"
        if chooses < SELDOM:
            return f"choices come up only rarely, {_once(chooses, self.times)}"
        return "; ".join(filter(None, (self.way(play, side, reach, floor=0) for side in sides)))

    def plan(self, plan):
        """One of your plans: a move at each of your information sets that your own moves lead to."""
        mine = [(int(s), a) for s, a in plan.items() if len(self.sets[int(s)]["moves"]) > 1]
        if len(mine) == 1:
            return self.sets[mine[0][0]]["moves"][mine[0][1]]
        return ", ".join(f"{self.sets[s]['moves'][a]} ({self.sets[s]['label']})" for s, a in sorted(mine))

    def cell(self, cell):
        """A move for each side, in a game where every side moves once."""
        moves = [next((s["moves"] for s in self.sets if s["side"] == side), None) for side in range(len(self.sides))]
        order = [self.me] + [k for k in range(len(self.sides)) if k != self.me]
        return ", ".join(f"{self.who(k)} {moves[k][cell[k]]}" for k in order if moves[k] is not None)


def _complete(looked):
    """Whether counting went through every way the game could settle: every mix of two sides, with no tie left open and
    nothing cut short, or a move for every side that is best whatever the others do, which leaves only one way."""
    return bool(looked.get("counted") and (looked.get("every") or looked.get("unique")))


def _gets(place, side):
    """What a side gets in one way to settle: exactly where counting found it, else as learning did."""
    return Fraction(place["gets_exact"][side]) if place.get("exact") and "gets_exact" in place else place["gets"][side]


def _meets(claim, place, me, now):
    """Whether what you get in one way to settle meets the claim. A way counted exactly is judged on exact fractions. A way
    only learned is judged on its numbers, and is too close to tell (None) when the claim lies within what anyone could still
    gain there."""
    limit = now if claim[1] == "now" else claim[1]
    if limit is None:
        return None
    got = _gets(place, me)
    if isinstance(got, Fraction):
        return _COMPARE[claim[0]](got, limit)
    if abs(got - float(limit)) <= max(place["gains"], default=0) + 1e-6 * (1 + abs(got)):
        return None
    return _COMPARE[claim[0]](got, float(limit))


# Why counting did not count the game, as the process says it: too many plans, numbers too long, or more work than it may do.
_UNCOUNTED = dict(plans="the game has too many plans to go through them all",
                  long="its numbers are too long to count every combination of plans exactly",
                  work="working out what every combination of plans gives would take more work than counting may do")


def _why(looked):
    """Why counting did not count the game: one of _UNCOUNTED's keys."""
    return looked.get("why") or ("long" if looked.get("long") else "plans")


def _unfound(looked):
    """Where learning found no way to settle, why counting found none either, in a sentence: it was not done, it stopped, it
    could not check every mix where moves tie, or it went through the mixes it looks at."""
    if not looked.get("counted"):
        why = _UNCOUNTED[_why(looked)]
        return f"Counting was not done, as {why}."
    if looked.get("cut"):
        return "Counting stopped before it found one."
    if looked.get("open_ties"):
        return "Where moves pay the same, counting could not check every mix."
    if looked.get("at_most_two"):
        return "Counting found none in which at most two sides mix."
    return "Counting found none either."


def _looked(found, choosing, reader=None):
    """How hard counting looked for other places to settle, in a few words. It says there is no other way only where it
    went through every one."""
    looked = found["looked"]
    firm = looked.get("fixed") or []
    if not looked["counted"]:
        why = _UNCOUNTED[_why(looked)]
        return (f"{why[0].upper()}{why[1:]}, so there may be other places to settle besides the ones found by learning"
                + (" and by working back from the endings" if found["perfect"] and looked.get("backward", True) else "") + ".")
    others = "no other" if len(found["places"]) == 1 else "no further"
    if looked.get("unique"):
        return f"As each side has a move that is best whatever the others do, there is {others} way to settle."
    if looked.get("cut") and len(found["places"]) >= 48:
        return f"Counting stopped after it had found {len(found['places'])} ways to play, so there may be more."
    if looked.get("cut"):
        return "Counting stopped before it had tried every mix, so there may be other places to settle."
    if looked.get("open_ties"):
        return "Where moves pay the same, counting could not check every mix, so there may be more ways to settle."
    if looked.get("every") and firm and reader is not None:
        names = _listed([reader.who(k) for k in firm])
        has = ("have a move that is best whatever the others do, and make it" if firm == [reader.me] else
               "has a move that is best whatever the others do, and makes it" if len(firm) == 1 else
               "each have a move that is best whatever the others do, and each makes it")
        rest = len(choosing) - len(firm)
        return (f"{names[0].upper()}{names[1:]} {has} in every way to settle. Counting went through every mix of moves the other "
                f"{'one' if rest == 1 else 'two'} could make, so there is {others} way to settle.")
    if looked.get("every"):
        return f"Counting went through every mix of moves the two could make, so there is {others} way to settle."
    word = {3: "three", 4: "four", 5: "five", 6: "six"}[len(choosing)]
    return (f"Counting went through every way in which at most two of the {word} mix, and found {others} way to settle there; ways in "
            f"which {'all three' if len(choosing) == 3 else 'more'} mix were looked for by learning alone.")


def _turns_said(reader, found, start, moved):
    """The moves answering each other one at a time, from where things stand."""
    steps, lead = start["steps"], "Once they answer" if moved else "From where things stand"
    if start["settles"] is False:
        return f"{lead}, the moves never come to rest: after {len(steps)} changes they come round to the same moves again."
    if start["settles"] is None:
        return f"{lead}, the moves had not come to rest after {len(steps)} changes{', when counting stopped' if start.get('cut') else ''}."
    if not steps:
        return "Nobody wants to change from there." if moved else "Nobody wants to change from where things stand."
    return (f"{lead}, the moves come to rest after {len(steps)} change{'s' * (len(steps) > 1)}, at {reader.cell(steps[-1]['cell'])}, "
            f"where you get {_amount(steps[-1]['gets'][reader.me], reader.unit)}.")


def _answers_said(reader, replies):
    """What the others do back to plans of yours, if they see each before answering."""
    others = [k for k in range(len(reader.sides)) if k != reader.me]
    parts = []
    for reply in replies:
        plan = reader.plan(reader.plans[reply["plan"]])
        early = " (counting stopped early)" if reply.get("cut") else ""
        if not reply["places"]:
            parts.append(f"to {plan} no answer was found in which they settle{early}")
            continue
        ways = []
        for row in reply["places"]:
            reach, chooses = row.get("reach"), row.get("chooses")
            said = [(k, reader.moves(row["play"], k, always=False, reach=reach)) for k in others]
            if not any(text for _, text in said) and chooses is not None and chooses >= SELDOM:
                # Play gives them a choice often enough, only never often at any one place: those places are named after all.
                said = [(k, reader.moves(row["play"], k, always=False, reach=reach, floor=0)) for k in others]
            way = " and ".join(f"{reader.sides[k]} {text}" for k, text in said if text) if len(others) > 1 else said[0][1]
            if not way:
                # Never only where no way down comes to a choice of theirs; otherwise how rarely one does.
                it, gets = ("it", "gets") if len(others) == 1 else ("they", "get")
                way = (f"nothing, as {it} never {gets} to move" if chooses is None else
                       f"only rarely, as {it} {gets} to move {_once(chooses, reader.times)}")
            if way not in ways:
                ways.append(way)
        count = len(ways)
        joined = ways[0] if count == 1 else f"{ways[0]}, or equally {ways[1]}" if count == 2 else f"in any of {count} ways"
        got = _span([row["gets"][reader.me] for row in reply["places"]], reader.unit)
        parts.append(f"to {plan} {'they answer' if len(others) > 1 else 'it answers'} {joined}{early}, and you get {got}")
    names = _listed([reader.sides[k] for k in others])
    loose = any(reply.get("open_ties") and not reply.get("cut") for reply in replies)
    return (f"If {names} {'see' if len(others) > 1 else 'sees'} your move before answering: " + "; ".join(parts) + "."
            + (" Where their moves pay them the same, there may be more answers." if loose else ""))


def _story(spec, work, found):
    """What the reader is told, and the status, from what the process found."""
    reader, me, unit = _Reader(spec, work), spec["me"], spec["unit"]
    reader.plans = found["plans"][me] if found.get("plans") else []
    places, learned, now = found["places"], found["learned"], found.get("now")
    words = []
    given = []
    for row in work["assumed"]:
        shares = [f"{move} {_percent(x)}" for move, x in zip(row["moves"], row["shares"]) if x > 0]
        given.append(f"{work['sides'][row['side']]}" + (f" ({row['label']})" if row["label"] and row["label"] != work["sides"][row["side"]] else "")
                     + f" plays {_listed(shares)}")
    if given:
        words.append("Taken as given, not worked out: " + "; ".join(given) + ".")
    if now is not None and "moved" in found:
        gain = Fraction(found["moved_exact"][me]) - Fraction(found["now_exact"][me])
        mover = next(s for s in work["sets"] if s["side"] == me)["moves"][spec["move"]]
        words.append(f"Moving to {mover} " + (f"earns {_amount(gain, unit)} more" if gain > 0 else f"loses {_amount(-gain, unit)}" if gain < 0
                                                else "changes nothing for you") + " while the others stay where they are.")
    turns = {row["plan"]: row for row in found.get("turns", [])}
    if now is not None and turns:
        plan = spec["move"] if spec["move"] is not None else spec["now"][me]
        words.append(_turns_said(reader, found, turns[plan], spec["move"] is not None))
    replies = found.get("answers", []) if any(s["side"] != me and len(s["moves"]) > 1 for s in work["sets"]) else []
    if spec["move"] is not None and replies:
        words.append(_answers_said(reader, [row for row in replies if row["plan"] == spec["move"]]))
    elif replies and len(replies) <= 4:
        words.append(_answers_said(reader, replies))
    dominant = found.get("dominant") or [None] * len(work["sides"])
    choosing = [k for k in range(len(work["sides"])) if k not in work["fixed"]]
    if dominant[me] is not None:
        best = reader.plan(reader.plans[dominant[me]])
        words.append(f"Against that, {best} is best for you." if choosing == [me] else
                     f"{best[0].upper()}{best[1:]} is best for you whatever the others do"
                     + (", and each of the others also has a move that is best whatever the rest do."
                        if all(dominant[k] is not None for k in choosing) else "."))
    if not places:
        # Why counting found none either, and what the ends of the ranges gave, which are counted on budgets of their own.
        words.append(f"No way to play was found in which nobody gains by changing: after {found['rounds']:,} rounds of learning, a side "
                     f"could still gain {_amount(max(learned['gains']), unit)}. {_unfound(found['looked'])} There is no answer to show.")
        room = _room(spec, work, found)
        if room:
            words.append(room["says"])
        words.append(RISK)
        return "inconclusive", " ".join(words)
    ways = _ways(places, me)
    yours = [text + (f" {unit}" if unit else "") for text in _yours(places, ways, me)]
    pure = [row for row in places if all(r is None or max(r) == 1 for r in row["play"])]
    lead = ("No set of moves is one that every side would keep, so it settles only if they mix. "
            if not pure and found["looked"].get("counted") and not found["looked"].get("cut") else "")

    def said(members):
        row = places[members[0]]
        return reader.place(row["play"], reach=row["reach"], chooses=row.get("chooses"))
    if len(ways) == 1:
        if choosing != [me]:
            words.append(f"{lead}Where it settles: {said(ways[0])}.")
        elif dominant[me] is None:
            words.append(f"Best for you: {said(ways[0])}.")
        words.append(f"You get {yours[0]}" + (f", against {_amount(now[me], unit)} now." if now is not None else "."))
        if len(ways[0]) > 1:
            apart = places[ways[0][0]].get("apart")
            words.append(f"It settles there in {len(ways[0])} ways that differ only in moves "
                         + ("nobody gets to make." if apart is None else f"made rarely, {_once(apart, reader.times)}."))
    else:
        shown = [said(members) for members in ways[:4]]
        listed = "; ".join(f"({k}) {text}, and you get {yours[k - 1]}" for k, text in enumerate(shown, 1))
        more = f", and {len(ways) - 4} more {'way' if len(ways) == 5 else 'ways'}" if len(ways) > 4 else ""
        words.append(f"{len(ways)} ways to play pay you the same: {listed}{more}." if choosing == [me] else
                     f"{lead}It can settle in {len(ways)} ways, and these numbers alone do not say which: {listed}{more}.")
        # Ways are told apart by their exact shares, so two can read the same: in whole percents, at places too rarely reached to
        # name, or at places a long list leaves to "and at 2 more places". Say so, never leave it to look like the same way twice.
        for text in dict.fromkeys(shown):
            alike = [f"({k})" for k, other in enumerate(shown, 1) if other == text]
            if len(alike) > 1:
                words.append(f"In ways {_listed(alike)} the moves read the same: they differ only at places left out above, or by "
                             "less than the whole percents written.")
        if any(places[a]["group"] != places[b]["group"] for a, b in found["ranges"]):
            words.append("Between two ways that differ in one side's mix alone, every mix settles too.")
    exact = all(row["exact"] for row in places)
    if exact and choosing == [me]:
        words.append("Nothing else pays you more; counting checked it exactly.")
    elif exact:
        words.append("In each, nobody can gain by changing alone; counting checked it exactly" if len(ways) > 1 else
                     "Nobody can gain by changing alone; counting checked it exactly")
        words[-1] += " and learning agrees." if learned["calm"] and learned["place"] is not None and places[learned["place"]]["exact"] else "."
    else:
        loose = [members for members in ways if not all(places[i]["exact"] for i in members)]
        worst = max(max(places[i]["gains"]) for members in loose for i in members)
        rounds, other = f"{found['rounds']:,} rounds", "the other one" if len(loose) == 1 else f"the other {len(loose)}"
        counted = f"In {len(ways) - len(loose)} of them nobody can gain by changing alone, counted exactly; in {other}, "
        if _show(worst) != "0":
            after = f"by more than {_amount(worst, unit)}, after {rounds} of learning"
            words.append(f"Nobody can gain by changing alone {after}." if len(loose) == len(ways) else f"{counted}nobody can gain {after}.")
        elif len(loose) == len(ways):
            words.append(f"By learning's own numbers after {rounds}, nobody can gain by changing alone; counting did not check it exactly.")
        else:
            words.append(f"{counted}nobody can gain either by learning's own numbers after {rounds}, but counting did not check it.")
    if learned.get("place") is None:
        words.append(f"Learning alone had not settled after {found['rounds']:,} rounds; counting found {'it' if len(ways) == 1 else 'them'}.")
    if len(choosing) > 1:
        words.append(_looked(found, choosing, reader))
    if found["opposed"] and len(choosing) > 1:
        words.append("What one side gains the other loses, so every way to settle gives each side the same.")
    if found["perfect"]:
        empty = [k for k, members in enumerate(ways, 1) if all(places[i].get("threats") for i in members)]
        if empty:
            k = empty[0]
            threat = places[ways[k - 1][0]]["threats"][0]
            where = work["sets"][threat["set"]]
            made = " or ".join(where["moves"][a] for a in threat["made"])
            better = where["moves"][threat["better"]]
            if len(empty) == 1:
                words.append(f"{'It' if len(ways) == 1 else f'Way ({k})'} rests on a threat that {reader.who(threat['side'])} would not "
                             f"carry out: once at \"{where['label']}\", {better} pays {'you' if threat['side'] == me else 'it'} more than {made}.")
            else:
                words.append(f"Ways {_listed([f'({k})' for k in empty])} rest on threats that would not be carried out. In way ({k}), once "
                             f"at \"{where['label']}\", {better} pays {reader.who(threat['side'])} more than {made}.")
        if empty and len(empty) < len(ways):
            sound = [k for k in range(1, len(ways) + 1) if k not in empty]
            words.append(f"Only {_listed([f'way ({k})' for k in sound])} {'holds' if len(sound) == 1 else 'hold'} without such a threat.")
    status, claim = "supported", spec["claim"]
    if claim is not None:
        status = _verdict(claim, spec, found, ways, words)
    room = _room(spec, work, found)
    if room:
        words.append(room["says"])
    words.append(RISK)
    return status, " ".join(words)


def _verdict(claim, spec, found, ways, words):
    """The claim's status, and the sentence that says it. Supported or counterexample only where counting went through every
    way to settle, as given and at both ends of every range. Otherwise it is said of every way found, and stays undecided."""
    me, places = spec["me"], found["places"]

    def now(row):
        return Fraction(row["now_exact"][me]) if row.get("now_exact") else None
    # Every way is judged, each way of a group too: what you get can differ between them where play comes rarely.
    held = [_meets(claim, places[i], me, now(found)) for members in ways for i in members]
    complete = _complete(found["looked"])
    ends = [([_meets(claim, place, me, now(row)) for place in row["places"]] or [None], _complete(row["looked"]))
            for row in found.get("variants", [])]
    across = held + [x for values, _ in ends for x in values]
    whole = complete and all(done for _, done in ends)
    limit = "what you get now" if claim[1] == "now" else _amount(claim[1], spec["unit"])
    relation = dict(zip(_COMPARE, ("below", "at most", "above", "at least")))[claim[0]]
    lead = "So you" if complete else "In every way found, you"
    # Where four digits show what you get as the limit itself, say it with as many as it takes to see which side it is on.
    bound = now(found) if claim[1] == "now" else claim[1]
    got = [_gets(places[i], me) for members in ways for i in members]
    close = [x for x in got if bound is not None and x != bound and _show(x) == _show(bound)]
    mine, theirs = (_told(got, bound) if close and len(ways) == 1 else None) or (None, None)
    if mine is not None and theirs is not None:
        just = f", if only just: you get {mine}" + (f" against {theirs} now" if claim[1] == "now" else "")
    elif close and len(ways) == 1:
        just = ", if only just: what you get differs from it only past the 30th place after the point"
    else:
        just = ", if only just" if close else ""
    if None in held:
        words.append(f"Whether you end up {relation} {limit} is too close to tell: in a way found by learning alone, what you get is "
                     "nearer to it than what a side could still gain there.")
    elif all(held):
        words.append(f"{lead} end up {relation} {limit}{just}.")
    elif not any(held):
        words.append(f"{lead} do not end up {relation} {limit}{just}.")
    else:
        words.append(f"So you may or may not end up {relation} {limit}, depending on where it settles.")
    status = ("supported" if whole and all(x is True for x in across) else
              "counterexample" if whole and all(x is False for x in across) else "inconclusive")
    if status == "inconclusive" and None not in held and (all(held) or not any(held)):
        if any(x is not held[0] for x in across):
            words.append("But over the ranges of the numbers it rests on, that changes, so this counts as undecided.")
        elif not complete:
            words.append("As counting did not go through every way to settle, this counts as undecided.")
        else:
            words.append("At the ends of the ranges counting did not go through every way to settle, so this counts as undecided.")
    return status


def _alike(a, b):
    """Two amounts that are the same: exactly where both were counted, else as near as learning's numbers can tell."""
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    return abs(float(a) - float(b)) <= 1e-9 * (1 + abs(float(b)))


def _room(spec, work, found):
    """How far what you get moves when each number with a range goes to its low or its high. Numbers that move it equally far
    are named together, never one of them as the one that moves it most."""
    me, rows, numbers = spec["me"], found.get("variants", []), spec["numbers"]
    if not rows:
        return None
    base = [_gets(place, me) for place in found["places"]]
    ends = {}
    for row in rows:
        ends.setdefault(row["name"], {})[row["end"]] = row
    every = [place["gets"][me] for place in found["places"]] + [place["gets"][me] for row in rows for place in row["places"]]

    def reach(name):
        values = [_gets(place, me) for row in ends[name].values() for place in row["places"]] + base
        return max(values) - min(values) if values else 0
    reaches = {name: reach(name) for name in ends}
    top = max(reaches.values())
    widest = [name for name, far in reaches.items() if _alike(far, top)]
    parts, short = [], []
    for end in ("low", "high"):
        row, value = ends[widest[0]][end], _show(numbers[widest[0]][end])
        got, looked = [place["gets"][me] for place in row["places"]], row["looked"]
        # Each end is counted with a budget of its own, and says where that budget did not go through every way, or where it
        # did not count the game at all: what you get there is then what learning found.
        if not looked.get("counted"):
            short.append((value, f"counting was not done, as {_UNCOUNTED[_why(looked)]}"))
        elif looked.get("cut") or looked.get("open_ties"):
            short.append((value, "counting stopped early" if looked.get("cut") else
                          "where moves pay the same, counting could not check every mix"))
        if not got:
            parts.append(f"at {value} no way to settle was found")
        else:
            ways, span = len({place["group"] for place in row["places"]}), _span(got, spec["unit"])
            if ways < 2:
                parts.append(f"at {value} you get {span}")
            elif max(got) - min(got) <= 1e-9 * (1 + abs(max(got))):
                parts.append(f"at {value} it can settle in {ways} ways, each paying you {span}")
            else:
                parts.append(f"at {value} you get {span}, as it can settle in {ways} ways")
    name = widest[0].replace("_", " ")
    if len(ends) == 1:
        lead = f"With {name}"
    elif len(widest) == 1:
        lead = f"Of the numbers with a range, {name} moves what you get most. With it"
    else:
        lead = (f"Of the numbers with a range, {_listed([tied.replace('_', ' ') for tied in widest])} move what you get most, and as far "
                f"as each other. With {name}")
    says = f"{lead} {parts[0]}; {parts[1]}."
    if len(short) == 2 and short[0][1] == short[1][1]:
        says += f" At both {short[0][0]} and {short[1][0]}, {short[0][1]}, so there may be more ways to settle."
    else:
        says += "".join(f" At {value}, {why}, so there may be more ways to settle." for value, why in short)
    single = [row for name_ in ends for row in ends[name_].values() if len(row["places"]) == 1]
    if len(found["places"]) == 1 and single:
        mine = [s for s, spec_ in enumerate(work["sets"]) if spec_["side"] == me]
        moved = max(abs(a - b) for row in single for s in mine
                    for a, b in zip(row["places"][0]["play"][s] or [], found["places"][0]["play"][s] or []))
        says += " Your own way to play changes with it." if moved > 0.01 else " Your own way to play stays the same."
    return dict(says=says, widest=widest, low=min(every) if every else None, high=max(every) if every else None,
                ends={name_: {end: [place["gets"][me] for place in row["places"]] for end, row in pair.items()} for name_, pair in ends.items()})


def _shows(spec, work, found):
    """Everything the living form needs, already worked out. The page only turns, looks up and replays it."""
    # How learning played is shown only where it found no way to settle: elsewhere what counting found is shown, and learning's
    # own numbers, the only ones not counted exactly, stay out of the evidence.
    keep = ("places", "ranges", "answers", "turns", "plans", "now", "moved", "rounds", "perfect", "opposed", "looked")
    shows = dict(sides=work["sides"], me=spec["me"], unit=spec["unit"], times=spec["times"], sets=work["sets"], once=work["once"],
                 move=spec["move"], start=spec["now"], risk=RISK, **{key: found[key] for key in keep if key in found})
    if not found["places"]:
        shows["learned"] = found["learned"]
    else:
        # What you get in each way, as the sentence says it: over the ways of a group, from the least to the most.
        ways = _ways(found["places"], spec["me"])
        said = {found["places"][members[0]]["group"]: text for members, text in zip(ways, _yours(found["places"], ways, spec["me"]))}
        shows["places"] = [row | dict(you=said[row["group"]]) for row in found["places"]]
    if "answers" in shows:
        # What you get over the answers to each plan, as the sentence says it, digits and all.
        shows["answers"] = [row | dict(you=_span([place["gets"][spec["me"]] for place in row["places"]], "")) if row["places"] else row
                            for row in shows["answers"]]
    shows["numbers"] = [dict(name=name, value=float(row["value"]), low=float(row["low"]), high=float(row["high"]))
                        for name, row in spec["numbers"].items()]
    shows["room"] = [dict(name=row["name"], end=row["end"], value=float(spec["numbers"][row["name"]][row["end"]]),
                          gets=[place["gets"][spec["me"]] for place in row["places"]],
                          ways=[dict(play=place["play"], reach=place["reach"], gets=place["gets"], gains=place["gains"])
                                for place in row["places"][:4]])
                     for row in found.get("variants", [])]
    for drop in ((), ("turns",), ("answers", "plans"), ("sets", "places")):
        for key in drop:
            shows.pop(key, None)
        if len(json.dumps(shows, allow_nan=False)) <= SHOWS:
            return shows
    return dict(sides=work["sides"], me=spec["me"], unit=spec["unit"], risk=RISK, large=True)


def run(claim: Claim) -> Evidence:
    """Where the game in the binding settles, checked, with what the others do back to each of your moves."""
    def evidence(status, **details):
        return Evidence(NAME, claim.id, KIND, status, details, (RISK,))

    try:
        spec = binding(claim.parameters)
        work = job(spec)
    except ValueError as error:
        return evidence("error", error=str(error))
    if importlib.util.find_spec("pyspiel") is None:
        return evidence("unavailable", error="OpenSpiel is not installed. Install Milfoil with the solvers extra")
    try:
        found = _isolated(work)
        status, says = _story(spec, work, found)
    except ValueError as error:
        return evidence("error", error=str(error))
    me = spec["me"]
    rests = [dict(name=name, value=float(row["value"]), low=float(row["low"]), high=float(row["high"]), source=row["source"],
                  **({"note": row["note"]} if "note" in row else {}))
             for name, row in spec["numbers"].items()]
    settles = [dict(play=row["play"], gets=row["gets"], gains=row["gains"], exact=row["exact"]) | (
        dict(fractions=row["fractions"], gets_exact=row["gets_exact"]) if row["exact"] else {}) for row in found["places"]]
    # How much each side could still gain by changing alone: the most in any way it settles, which is nothing where counting
    # found them. Where no way was found, what learning left.
    gains = ([max(row["gains"][k] for row in found["places"]) for k in range(len(work["sides"]))] if found["places"] else
             found["learned"]["gains"])
    return evidence(status, says=says, sides=work["sides"], me=work["sides"][me], settles=settles, gains=gains,
                    rounds=found["rounds"], looked=found["looked"], settling=SETTLING, rests_on=rests, room=_room(spec, work, found),
                    game=found["efg"], binding=claim.parameters, shows=_shows(spec, work, found))


CARD = Card(
    name=NAME, kind=KIND, order=80, library="OpenSpiel", asks=ASKS, always=ALWAYS, cannot=CANNOT, run=run, binding=FORMAT,
    guide=GUIDE, hosted=False, packages=("open_spiel",))
