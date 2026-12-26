"""Solves one game in a process of its own. The job comes in as JSON on standard input, the answer leaves on standard output.

OpenSpiel's CFR+ lets every side learn, round after round, how to play against the others, until nobody gains by
changing. Plain counting with exact fractions then checks how much anyone could still gain, looks for every other place
to settle where the game is small enough, works out what the others do back to each of your moves, and lets the moves
answer each other one at a time from where things stand. Limits count rounds, places and combinations, never seconds,
so a repeat gives the same answer. All of it, the game and every variant, is paid for from one purse of ticks, each kind of
work weighed at what it was measured to cost at most, so the whole job stays within about a minute of work, whatever the
game. This file needs nothing of Milfoil: it runs with OpenSpiel, NumPy and SciPy alone.
"""

from fractions import Fraction as F
from itertools import combinations, product
import copy
import json
import math
import os
import re
import sys


WORK = 4_000_000        # Places visited by learning over all its rounds.
ROUNDS = 1_000, 10_000  # Fewest and most rounds of learning, where the purse pays for that many.
CELLS = 50_000          # Combinations of plans that counting may go through.
COUNT = 5_000_000       # Places visited while working out what every combination of plans gives.
PLANS = 256             # Plans of one side that counting may go through.
PAIRS = 300_000, 100_000, 30_000, 240_000  # Pairs of mixes that counting may try: for the game, for all answers, for each variant,
                                           # and for all variants together.
TIES = 2_000, 500, 200, 1_200  # Of these, pairs with tied moves that are worked out with a linear program.
BATCH = 4               # Pairs that setting up the mixes of one size for one table costs, as much as trying that many does.
ANSWERS = 24            # Plans of yours that the others answer one by one.
ANSWER = 2              # Operations at each place that working out one answer to one of your plans takes: two passes.
PLACES = 48             # Ways to settle that counting keeps before it stops looking.
TURNS = 30              # Rounds in which the moves answer each other.
NOTHING = 1e-3          # Gain left, as a share of what a side's endings span, that counts as nothing.
SAME = 0.01             # Shares this close are the same way to play.
LONGEST = 12_000        # Bits in the top or bottom of an exact number written out, about 3,600 digits.
SHORT = 30              # Digits up to which counting's numbers are short: no operations on long numbers are paid for them.
BASE = 100              # Digits at which an operation of exact arithmetic costs about twice what one on short numbers does.
# The purse. A tick is about a millionth of a second of this process's work at the dearest rate each kind of work was measured
# to cost, on a computer busy with other work. Ticks are counted, never timed: the same job always pays the same.
PURSE = 45_000_000      # Ticks the whole job may spend, the game and all its variants together.
VARIANTS = 0.3          # The variants' share of what the solves may spend beyond what each does once, in even parts.
LEARNING = 0.35         # The most of its ticks a solve's rounds of learning may take.
RESERVE = 0.15          # Of the game's ticks, what its counting keeps for the answers to your plans.
# An operation on exact numbers of up to FROM digits, by the work that does it: counting what every combination of plans
# gives, and what each side gets as things stand; counting a variant from the game's count; the search for ways to settle
# through what counting gave, the moves that are best whatever happens, and the rounds of answering; a pass through the tree,
# as checking a way to settle, working back from the endings, and each answer to one of your plans take; and working out a
# pair of mixes exactly.
COUNTING, AGAIN, SEARCH, PASS, MIXING = 1.2, 1.0, 0.85, 1.8, 1.8
FROM, PER = 10, 25      # From FROM digits, an operation costs 1 / PER more for every digit, up to SHORT; past it, long steps.
LONGER = 1.4            # An operation on long numbers, for each operation on short ones it is worth: adding up six sides at
                        # endings whose every chance is long, from 100 to 2,900 digits, it cost at most 0.9 of this a microsecond.
PAIR = 50               # A pair of mixes tried in floating point.
TIE = 1_800, 5          # A linear program, run for one side of a pair of mixes where its moves tie, and the corner it lands on; and
                        # that much more for each move of either side, a row of it. One took 0.6 to 0.9 ms on a computer at rest,
                        # and the first in a process brings in SciPy's, 0.3 s once, which ticks do not pay for.
ROUND = 0.44            # A round of learning, at one place it learns at, for each side.
ONCE = 14, 3            # What each solve does once at each place: building the tree and its floating twin, the gains there, how
                        # likely each place is, and the passes in floating point that check the way learning found; and that
                        # much more for each side.
LEARNED = 7, 8          # At each place OpenSpiel learns at: reading the game in and its play back; and its own measure of what
                        # is left to gain, for each side. The first round is paid for with these.
LEDGER = 5_000_000, 1_000_000, 3_000_000  # Operations counting may spend on long numbers beyond what short ones cost, each weighed by
                                          # its length: for the game, for the answers to each of your moves, and for all variants together.
EXACT = 20_000_000, 16_000_000, 12_000_000  # Operations on exact numbers counting may take, whatever their length: for the game,
                                             # for all variants together, and for the answers to your moves.
LOOSE = 1e-6            # How far a floating point mix may miss before counting no longer checks it exactly.
RECURSION = 4_000       # Calls deep OpenSpiel's measure of what is left to gain may go. The deepest tree the desk lets through took
                        # 2,192 with one set joining a place near its bottom to one near its top. Sets in a chain, each joining a
                        # place deep in one branch to one near the top of the next, add about 780 each in a tree 199 deep: three
                        # took 3,164 and four 3,943, and six need 5,489, so they are refused. 4,000 took less than 2 MB of stack,
                        # of the 8 MB a process is given.
LONG = ("Counting this game exactly needs numbers of more than 3,600 digits. Round its chances and payoffs, say to 4 decimal places, "
        "and ask again")


class Plain(Exception):
    """A reason the reader can act on, sent back word for word."""


class Account:
    """The ticks one solve may still spend, from the job's purse. floor is what it keeps for work that comes later: the game's
    counting keeps the answers' share."""

    def __init__(self, ticks=math.inf):
        self.left, self.floor = ticks, 0.0

    def take(self, ticks, keep=0.0):
        """Pay ticks, if keep more could still be paid after them. False, and nothing paid, where they cannot."""
        if not self.can(ticks, keep):
            return False
        self.left -= ticks
        return True

    def can(self, ticks, keep=0.0):
        """Whether take would pay these ticks now."""
        return self.left - ticks >= keep + self.floor


class Ledger:
    """What counting may still spend. Every operation on exact numbers is paid for from work, whatever their length: a step
    that adds up what each of six sides gets is six of them. An operation on numbers of d digits also costs about
    (d / BASE)**1.5 operations on short ones more than an operation on short ones does, and that extra is paid for from left:
    at an ending of six sides, six times. So a game whose numbers are long is counted less far, never for longer. Operations
    are counted, never seconds. long says, once a payment is refused, whether it was the length of the numbers that refused
    it. Every payment is also made in ticks from the solve's account: an operation costs its rate, and 1 / PER more for each
    digit past FROM up to SHORT, and an operation on long numbers LONGER for each operation on short ones it is worth. What is
    kept back for later is kept for passes through the tree, in operations."""

    def __init__(self, digits=0, steps=0, work=math.inf, account=None):
        self.left, self.work, self.long, self.digits = steps, work, False, digits
        self.weight, self.length = self.weighs(digits)
        self.account = Account() if account is None else account

    @staticmethod
    def weighs(digits):
        """What an operation on numbers of digits weighs: on long numbers, and as a share of a short one's rate."""
        # (digits / BASE) ** 1.5, from a square root, which every computer rounds the same, never from its own power function.
        size = digits / BASE
        return size * math.sqrt(size) if digits > SHORT else 0.0, 1 + (min(digits, SHORT) - FROM) / PER if digits > FROM else 1

    def spend_at(self, digits, steps):
        """spend, for steps whose numbers have digits, where those are more than the variant's own: checking a mix whose
        shares are longer than any chance or payoff works on the shares' length, and is weighed by it."""
        if digits <= self.digits:
            return self.spend(steps)
        saved, (self.weight, self.length) = (self.weight, self.length), self.weighs(digits)
        try:
            return self.spend(steps)
        finally:
            self.weight, self.length = saved

    def ticks(self, steps, work=None, rate=PASS):
        """What steps taking work operations cost in ticks, at rate for an operation, and on long numbers LONGER more for each
        operation on short ones an operation is worth: the length of the numbers weighs on every operation, not on every step."""
        return (steps if work is None else work) * (rate * self.length + self.weight * LONGER)

    def can(self, steps, keep=0, work=None, rate=PASS):
        """Whether spend would pay for this now. Nothing is paid, and nothing marked."""
        work = steps if work is None else work
        return (self.work >= work + keep and not (self.weight and self.left < (work + keep) * self.weight)
                and self.account.can(self.ticks(steps, work, rate), self.ticks(keep)))

    def spend(self, steps, keep=0, work=None, rate=PASS):
        """Pay for this many steps, if keep more could still be paid for after them. work is how many operations on exact
        numbers the steps take, where that is more than one a step, and rate what an operation costs in ticks. False, and
        nothing paid, where they cannot: counting stops where it is, and says so."""
        work = steps if work is None else work
        if self.work < work + keep:
            return False
        if self.weight and self.left < (work + keep) * self.weight:
            self.long = True
            return False
        if not self.account.take(self.ticks(steps, work, rate), self.ticks(keep)):
            return False
        self.work -= work
        self.left -= work * self.weight
        return True

    def pay(self, ticks, keep=0):
        """Pay ticks for work that is no operation on exact numbers, such as mixes tried in floating point, if keep more steps
        could still be paid for after them."""
        return self.account.take(ticks, self.ticks(keep))

    def refund(self, steps, rate=PASS):
        """Give back steps paid for in advance and not taken."""
        self.work += steps
        self.left += steps * self.weight
        self.account.left += self.ticks(steps, rate=rate)


def tidy(value):
    """Six significant digits, so a repeat on another computer reads the same."""
    return float(f"{float(value):.6g}") + 0.0


def _power(top, bottom=1):
    """The exact number top / bottom, above 0, as a power of 10, however small, to six digits as tidy gives them. It is worked
    out in decimal arithmetic, which is the same on every computer, never with the platform's own logarithm."""
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 40
        power = Decimal(top).log10() - Decimal(bottom).log10()
    return float(f"{power:.6g}") + 0.0


def text(value):
    """An exact number written out. Past LONGEST bits it is a plain reason, never Python's own limit on long numbers."""
    if abs(value.numerator).bit_length() > LONGEST or value.denominator.bit_length() > LONGEST:
        raise Plain(LONG)
    return f"{value.numerator}/{value.denominator}" if value.denominator != 1 else str(value.numerator)


def _dead(shape, chances):
    """Which places lie under a chance of 0, where play never comes, from the shape and one variant's chances as Milfoil wrote
    them. Every place comes after the one above it, so one pass down the list finds them all."""
    dead = [False] * len(shape)
    for index, row in enumerate(shape):
        if row[0] != "t":
            odds = chances[str(index)] if row[0] == "c" else [None] * len(row[-1])
            for child, p in zip(row[-1], odds):
                dead[child] = dead[index] or p == "0"
    return dead


def _once(job, variant):
    """What one solve does once in ticks, whatever its rounds and its counting: the tree, its floating twin and the gains there,
    and the passes in floating point that check learning's way, at every place; and reading the game into OpenSpiel, its first
    round, its play back and its own measure of what is left to gain, at every place it learns at."""
    n, dead = len(job["sides"]), _dead(job["shape"], variant["chances"])
    return len(dead) * (ONCE[0] + ONCE[1] * n) + (len(dead) - sum(dead)) * (LEARNED[0] + LEARNED[1] * n + ROUND * n)


def _shares(job):
    """The ticks of each solve, the game's first. What every solve does once comes off the purse first; of the rest, the
    variants get VARIANTS between them, in even parts. It is worked out from the job alone, so a variant solved alone gets what
    it gets among the others."""
    rest = PURSE - sum(_once(job, variant) for variant in job["variants"])
    if rest <= 0:
        raise Plain("The game is too large to solve at every end of its ranges. Give a range to fewer numbers, or leave out "
                    "moves that change nothing")
    count = len(job["variants"]) - 1
    return [rest] if not count else [rest * (1 - VARIANTS)] + [rest * VARIANTS / count] * count


class Tree:
    """The places of the game in the order Gambit lists them, so every place comes after the one above it."""

    def __init__(self, job, variant):
        self.sides, self.sets, self.me = job["sides"], job["sets"], job["me"]
        self.n = len(self.sides)
        self.kind = [row[0] for row in job["shape"]]
        self.side = [row[1] if row[0] == "p" else None for row in job["shape"]]
        self.set = [row[2] if row[0] == "p" else None for row in job["shape"]]
        self.children = [row[-1] if row[0] != "t" else [] for row in job["shape"]]
        self.chance = {int(key): [F(x) for x in row] for key, row in variant["chances"].items()}
        self.pays = {int(key): [F(x) for x in row] for key, row in variant["pays"].items()}
        self.parent = [None] * len(self.kind)
        for index, below in enumerate(self.children):
            for child in below:
                self.parent[child] = index
        self.places = [[] for _ in self.sets]
        for index, s in enumerate(self.set):
            if s is not None:
                self.places[s].append(index)
        rows = list(self.pays.values())
        self.span = [max(row[k] for row in rows) - min(row[k] for row in rows) for k in range(self.n)]
        self.perfect = all(len(places) == 1 for places in self.places)
        self.opposed = self.n == 2 and len({sum(row) for row in rows}) == 1
        self.ledger, self.twin = Ledger(), None
        # Places under a chance of 0 are left out of what OpenSpiel learns from: play never comes there.
        self.live = len(self.kind) - sum(_dead(job["shape"], variant["chances"]))
        # What checking one way to settle costs: what each side gets and could get by changing, how likely each place is and
        # how likely anyone is to choose, each a pass through the tree, of about two operations at each place; and two passes
        # of about one more, to tell it apart from another way of its group. Working out one answer to one of your plans takes
        # two passes, of about one operation at each place.
        self.check, self.answer = self.cost(2 * (self.n + 4)), self.cost(ANSWER)
        # The exact chances, which the floating point twin keeps for arrive.
        self.exact = self.chance

    def cost(self, operations):
        """What passes through the tree in exact numbers cost, from the operations they take at each place: at a place play
        can come to, all of them; at one under a chance of 0, which a pass only steps over, a tenth. Working back from the
        endings, in a game where every side sees everything, goes through every place."""
        live = len(self.kind) if self.perfect else self.live
        return operations * live + operations * (len(self.kind) - live) // 10

    def floating(self):
        """The same tree in floating point, for passes over a way to play that learning found: its numbers are floats anyway, and
        exact chances along the way would only make them slow where the numbers are long."""
        if self.twin is None:
            twin = copy.copy(self)
            twin.chance = {key: [float(x) for x in row] for key, row in self.chance.items()}
            twin.pays = {key: [float(x) for x in row] for key, row in self.pays.items()}
            self.twin = twin.twin = twin
        return self.twin

    def end(self, start):
        """Where the part of the tree under a place ends, in Gambit's order."""
        index = start
        while self.children[index]:
            index = self.children[index][-1]
        return index + 1

    def values(self, play, start=0):
        """What each side gets on average when every side plays as given, from one place down."""
        reach, total = {start: 1}, [0] * self.n
        for index in range(start, self.end(start)):
            weight = reach.get(index)
            if not weight:
                continue
            if self.kind[index] == "t":
                for k in range(self.n):
                    total[k] += weight * self.pays[index][k]
                continue
            weights = self.chance[index] if self.kind[index] == "c" else play[self.set[index]] or [0] * len(self.children[index])
            for child, w in zip(self.children[index], weights):
                reach[child] = weight * w
        return total

    def best(self, play, side, start=0):
        """The most a side could get by changing how it plays from one place down, the others as given."""
        end, reach = self.end(start), {start: 1}
        for index in range(start, end):
            if index not in reach or self.kind[index] == "t":
                continue
            own = self.kind[index] == "p" and self.side[index] == side
            weights = self.chance[index] if self.kind[index] == "c" else [1] * len(self.children[index]) if own else play[self.set[index]]
            for child, w in zip(self.children[index], weights):
                if w:
                    reach[child] = reach[index] * w
        choice, worth = {}, {}

        def value(index):
            if index not in worth:
                if index not in reach:
                    worth[index] = 0
                elif self.kind[index] == "t":
                    worth[index] = reach[index] * self.pays[index][side]
                elif self.kind[index] == "p" and self.side[index] == side:
                    worth[index] = value(self.children[index][choice[self.set[index]]])
                else:
                    worth[index] = sum(value(child) for child in self.children[index])
            return worth[index]
        # A side's later information sets come after its earlier ones, so deciding from the last back sees every later choice.
        own = sorted((s for s, spec in enumerate(self.sets) if spec["side"] == side and any(start <= i < end for i in self.places[s])),
                     key=lambda s: -min(self.places[s]))
        for s in own:
            moves = [sum(value(self.children[i][a]) for i in self.places[s] if start <= i < end) for a in range(len(self.sets[s]["moves"]))]
            choice[s] = moves.index(max(moves))
        return value(start), choice

    def reach(self, play):
        """How likely each information set is to be reached when every side plays as given."""
        reach, sets = {0: 1}, [0] * len(self.sets)
        for index in range(len(self.kind)):
            weight = reach.get(index)
            if not weight or self.kind[index] == "t":
                continue
            if self.kind[index] == "p":
                sets[self.set[index]] += weight
            weights = self.chance[index] if self.kind[index] == "c" else play[self.set[index]] or [0] * len(self.children[index])
            for child, w in zip(self.children[index], weights):
                reach[child] = weight * w
        return sets

    def arrive(self, play, sets):
        """How likely play is to come, at least once, to one of these information sets: the chance as a power of 10, and None
        only where play never comes to one, as a chance or a share on the way is 0. Past the first such place on a way down
        nothing more is counted, so a way that passes two counts once. It is worked out in exact fractions, from the exact
        chances and the shares as given, so a long line of small chances is never taken for none, and no computer's floating
        point moves a digit of it. It goes only as far down as play comes, so it costs less than the pass that finds each set's
        reach."""
        stack, top, bottom, shares = [(0, F(1))], 0, 1, {}
        while stack:
            index, here = stack.pop()
            kind, s = self.kind[index], self.set[index]
            if kind == "t":
                continue
            if kind == "p" and s in sets:
                # Added over one bottom, which ways under the same luck share: so a long line of luck above them costs no
                # common divisor of two long numbers.
                n, d = here.numerator, here.denominator
                if bottom % d == 0:
                    top += n * (bottom // d)
                elif d % bottom == 0:
                    top, bottom = top * (d // bottom) + n, d
                else:
                    common = math.gcd(bottom, d)
                    top, bottom = top * (d // common) + n * (bottom // common), bottom // common * d
                continue
            if kind == "c":
                weights = self.exact[index]
            else:
                if s not in shares:
                    shares[s] = [F(x) for x in play[s] or ()]
                weights = shares[s]
            stack.extend((child, here * w) for child, w in zip(self.children[index], weights) if w)
        # A probability is at most 1; learning's shares, in floats, may add up to a hair more.
        return min(0.0, _power(top, bottom)) if top else None

    def reaching(self, play, sets):
        """The places arrive visits for these information sets, found without any arithmetic: what working it out costs."""
        count, stack = 0, [0]
        while stack:
            index = stack.pop()
            count += 1
            if self.kind[index] == "t" or self.kind[index] == "p" and self.set[index] in sets:
                continue
            weights = self.exact[index] if self.kind[index] == "c" else play[self.set[index]] or ()
            stack.extend(child for child, w in zip(self.children[index], weights) if w)
        return count

    def reached(self, play):
        """Which information sets play comes to at all: those on a way down along which no chance and no share is 0. The
        chances are the exact ones, so a long line of small chances, which a float makes 0, is never taken for none."""
        sets, stack = [False] * len(self.sets), [0]
        while stack:
            index = stack.pop()
            if self.kind[index] == "t":
                continue
            if self.kind[index] == "p":
                sets[self.set[index]] = True
            weights = self.exact[index] if self.kind[index] == "c" else play[self.set[index]] or ()
            stack.extend(child for child, w in zip(self.children[index], weights) if w)
        return sets

    def choices(self, sides):
        """The information sets at which one of these sides has more than one move."""
        return {s for s, spec in enumerate(self.sets) if spec["side"] in sides and len(spec["moves"]) > 1}

    def gains(self, play):
        """How much each side could still gain by changing alone, and what each gets as it is."""
        if self.perfect:
            now = self.back(play)
            return [self.back(play, k) - now[k] for k in range(self.n)], now
        now = self.values(play)
        return [self.best(play, k)[0] - now[k] for k in range(self.n)], now

    def back(self, play, side=None):
        """values, or with a side best, worked back from the endings, for a game in which every side sees everything before it
        moves. The numbers at a place then carry only the chances below it, never the ones above, so a long line of luck at the
        top of the game does not make every sum below it long. The answers are the same fractions."""
        worth = {}
        for index in range(len(self.kind) - 1, -1, -1):
            if self.kind[index] == "t":
                worth[index] = self.pays[index] if side is None else self.pays[index][side]
                continue
            below = [worth.pop(child) for child in self.children[index]]
            if side is not None and self.kind[index] == "p" and self.side[index] == side:
                worth[index] = max(below)
                continue
            weights = self.chance[index] if self.kind[index] == "c" else play[self.set[index]] or [0] * len(below)
            if side is None:
                worth[index] = [sum(w * row[k] for w, row in zip(weights, below) if w) for k in range(self.n)]
            else:
                worth[index] = sum(w * x for w, x in zip(weights, below) if w)
        return worth[0]

    def backward(self):
        """Where it ends if, at every place, the side that moves takes what pays it most from there on. Only for games in
        which every side sees everything that happened before it moves. Ties go to the first move listed."""
        worth, play, ties = {}, [None] * len(self.sets), 0
        for index in range(len(self.kind) - 1, -1, -1):
            if self.kind[index] == "t":
                worth[index] = self.pays[index]
                continue
            rows = [worth[child] for child in self.children[index]]
            if self.kind[index] == "c":
                weights = self.chance[index]
            else:
                side, column = self.side[index], [row[self.side[index]] for row in rows]
                top = max(column)
                ties += column.count(top) > 1
                weights = [F(int(a == column.index(top))) for a in range(len(rows))]
                play[self.set[index]] = weights
            worth[index] = [sum(w * row[k] for w, row in zip(weights, rows)) for k in range(self.n)]
        return play, ties

    def threats(self, play):
        """Places where this way to play has a side make a move that it would not make once it got there. Only for games in
        which every side sees everything before it moves. Where no plan of a side leads, it takes what pays it most."""
        worth, found, filled = {}, [], [list(p) if p is not None else None for p in play]
        for index in range(len(self.kind) - 1, -1, -1):
            if self.kind[index] == "t":
                worth[index] = self.pays[index]
                continue
            rows = [worth[child] for child in self.children[index]]
            if self.kind[index] == "c":
                weights = self.chance[index]
            else:
                s, side = self.set[index], self.side[index]
                column = [row[side] for row in rows]
                top = max(column)
                if filled[s] is None:
                    filled[s] = [F(int(x == top)) / column.count(top) for x in column]
                weights = filled[s]
                made = [a for a, w in enumerate(weights) if w > 0 and column[a] < top]
                if made:
                    found.append(dict(set=s, side=side, made=made, better=column.index(top), gain=tidy(top - column[made[0]])))
            worth[index] = [sum(w * row[k] for w, row in zip(weights, rows)) for k in range(self.n)]
        return found

    # A plan is one move at every information set that a side's own earlier moves still lead to.
    def _above(self, side):
        above = {}
        for s, spec in enumerate(self.sets):
            if spec["side"] != side:
                continue
            index, child, found = self.parent[self.places[s][0]], self.places[s][0], None
            while index is not None:
                if self.kind[index] == "p" and self.side[index] == side:
                    found = (self.set[index], self.children[index].index(child))
                    break
                child, index = index, self.parent[index]
            above[s] = found
        return above

    def plans(self, side, most=PLANS):
        """Every plan of a side, or None if there are more than most."""
        below = {}
        for s, where in self._above(side).items():
            below.setdefault(where, []).append(s)

        def count(s):
            return sum(math.prod(count(t) for t in below.get((s, a), [])) for a in range(len(self.sets[s]["moves"])))
        roots = below.get(None, [])
        if math.prod(count(s) for s in roots) > most:
            return None

        def every(sets):
            options = [[{s: a} | rest for a in range(len(self.sets[s]["moves"])) for rest in every(below.get((s, a), []))] for s in sets]
            return [dict(item for part in combo for item in part.items()) for combo in product(*options)]
        return every(roots)

    def dearest(self):
        """The most places outcome can visit for one plan of each side, and the most operations: one a place, and one for
        each side at an ending. Where a side chooses, the dearest move is taken, whether or not one plan makes them all, so no
        combination of plans costs more. Worked out once, from the endings back, without any arithmetic on the chances."""
        places, work = [0] * len(self.kind), [0] * len(self.kind)
        for index in range(len(self.kind) - 1, -1, -1):
            if self.kind[index] == "t":
                places[index], work[index] = 1, 1 + self.n
            elif self.kind[index] == "c":
                below = [child for child, p in zip(self.children[index], self.chance[index]) if p]
                places[index], work[index] = 1 + sum(places[c] for c in below), 1 + sum(work[c] for c in below)
            else:
                below = self.children[index]
                places[index], work[index] = 1 + max(places[c] for c in below), 1 + max(work[c] for c in below)
        return places[0], work[0]

    def path(self, chosen):
        """The places outcome visits for one plan of each side, and of them the endings, found without any arithmetic: what
        working it out costs."""
        count, ends, todo = 0, 0, [0]
        while todo:
            index = todo.pop()
            count += 1
            if self.kind[index] == "t":
                ends += 1
            elif self.kind[index] == "c":
                todo.extend(child for child, p in zip(self.children[index], self.chance[index]) if p)
            else:
                todo.append(self.children[index][chosen[self.side[index]][self.set[index]]])
        return count, ends

    def outcome(self, chosen, visits=None):
        """What each side gets when every side follows one plan. visits, a list of two counts, counts the places visited and,
        of them, the endings, where what each side gets is added up."""
        total, todo = [F(0)] * self.n, [(0, F(1))]
        while todo:
            index, weight = todo.pop()
            if visits is not None:
                visits[0] += 1
            if self.kind[index] == "t":
                if visits is not None:
                    visits[1] += 1
                for k in range(self.n):
                    total[k] += weight * self.pays[index][k]
            elif self.kind[index] == "c":
                todo.extend((child, weight * p) for child, p in zip(self.children[index], self.chance[index]) if p)
            else:
                todo.append((self.children[index][chosen[self.side[index]][self.set[index]]], weight))
        return tuple(total)


def _solve(rows):
    """Solve a system of exact fractions, each row its coefficients and then its right side. None if no single answer."""
    m, size = [list(row) for row in rows], len(rows[0]) - 1
    rank, where = 0, []
    for col in range(size):
        pivot = next((r for r in range(rank, len(m)) if m[r][col] != 0), None)
        if pivot is None:
            return None
        m[rank], m[pivot] = m[pivot], m[rank]
        m[rank] = [x / m[rank][col] for x in m[rank]]
        for r in range(len(m)):
            if r != rank and m[r][col] != 0:
                m[r] = [x - m[r][col] * y for x, y in zip(m[r], m[rank])]
        where.append(rank)
        rank += 1
    if any(row[-1] != 0 for row in m[rank:]):
        return None
    return [m[r][-1] for r in where]


def _corner(equal, below, z):
    """An exact corner of {equal rows hold, below rows at most} near the floating point z, or None."""
    rows = list(equal)
    for row in below:
        if abs(sum(float(c) * x for c, x in zip(row[:-1], z)) - float(row[-1])) < 1e-9:
            rows.append(row)
    for i, x in enumerate(z[:-1]):
        if abs(x) < 1e-9:
            rows.append([F(int(j == i)) for j in range(len(z))] + [F(0)])
    # Keep rows that add something new, until the corner is pinned down.
    kept, basis = [], []
    for row in rows:
        trial = basis + [row[:-1]]
        if _rank(trial) > len(basis):
            basis, kept = trial, kept + [row]
        if len(kept) == len(z):
            break
    if len(kept) < len(z):
        return None
    point = _solve(kept)
    if point is None or any(sum(c * x for c, x in zip(row[:-1], point)) != row[-1] for row in equal):
        return None
    if any(sum(c * x for c, x in zip(row[:-1], point)) > row[-1] for row in below) or min(point[:-1]) < 0:
        return None
    return point


def _rank(rows):
    m, rank = [list(r) for r in rows], 0
    for col in range(len(m[0]) if m else 0):
        pivot = next((r for r in range(rank, len(m)) if m[r][col] != 0), None)
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        for r in range(rank + 1, len(m)):
            if m[r][col] != 0:
                factor = m[r][col] / m[rank][col]
                m[r] = [x - factor * y for x, y in zip(m[r], m[rank])]
        rank += 1
    return rank


def _side(P, I, J, scale=1):
    """The mix over the moves in J that makes every move in I pay the same, and no other move pay more, from P, the
    numbers of the side choosing among I, times scale. As exact rows: equal ones, and ones that must stay at or below their
    right side. Scaling P changes what the moves pay, never the mix."""
    k = len(J)
    equal = [[P[i][j] * scale for j in J] + [F(-1), F(0)] for i in I] + [[F(1)] * k + [F(0), F(1)]]
    below = [[P[i][j] * scale for j in J] + [F(-1), F(0)] for i in range(len(P)) if i not in I]
    return equal, below


def _unit(top):
    """The power of two that brings numbers whose largest size is top, a float, to between one half and one. Exact, and the same
    on every computer, as floats from fractions are rounded correctly."""
    shift = math.frexp(top)[1]
    return F(1, 2**shift) if shift >= 0 else F(2**-shift)


def _primes(count):
    """The first count primes."""
    found, n = [], 2
    while len(found) < count:
        if all(n % p for p in found if p * p <= n):
            found.append(n)
        n += 1
    return found


def _feasible(equal, below):
    """A point that meets the rows, found by HiGHS's simplex, which lands on a corner, and whether HiGHS could tell: (point, True),
    (None, True) where there is none, and (None, False) where the program did not finish, which says nothing either way. It looks
    for the corner where the shares weighed by one over the square roots of the primes are least. No two corners with fractions
    for shares weigh the same, so there is one such corner only, and another computer whose arithmetic rounds otherwise lands on
    the same one."""
    from scipy.optimize import linprog
    import numpy as np

    width = len(equal[0]) - 1
    a_eq = np.array([[float(x) for x in row[:-1]] for row in equal])
    b_eq = np.array([float(row[-1]) for row in equal])
    a_ub = np.array([[float(x) for x in row[:-1]] for row in below]) if below else None
    b_ub = np.array([float(row[-1]) for row in below]) if below else None
    weigh = np.array([1 / math.sqrt(p) for p in _primes(width - 1)] + [0.0])
    found = linprog(weigh, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * (width - 1) + [(None, None)],
                    method="highs-ds")
    return (list(found.x), True) if found.status == 0 else (None, found.status == 2)


def _one_side(equal, below, program=None):
    """One side's mix for a pair of supports, exactly. (mix, False) where the rows pin it down and it holds; (None, False) where
    no mix meets them; (corner, True) where they leave a whole range and one corner of it is taken; (None, True) where they
    leave a range whose corner could not be pinned down, where the program for it did not finish, or where program, which pays
    for the linear program before it is run, could not pay: that is open, never no mix."""
    point = _solve(equal)
    if point is not None:
        holds = min(point[:-1]) >= 0 and all(sum(c * z for c, z in zip(row[:-1], point)) <= row[-1] for row in below)
        return (point if holds else None), False
    if program is not None and not program():
        return None, True
    z, told = _feasible(equal, below)
    return (None, not told) if z is None else (_corner(equal, below, z), True)


class Budget:
    """How many more pairs of mixes counting may try, and how many of them it may work out with a linear program. The search
    sets the ledger they are paid from, what checking one way to settle costs (place), and what it keeps back for the ways it
    has found (held)."""

    def __init__(self, pairs, ties):
        self.pairs, self.ties, self.ledger, self.held, self.place = pairs, ties, Ledger(), 0, 0


def _mixes(A, B, smallest, budget, most=PLACES):
    """Every pair of mixes in which every move with a share is a best answer to the other side's mix.

    A and B hold what the row side and the column side get. Mixes over k moves each are tried for every k: cheaply in
    floats, then again in exact fractions. Where moves tie, the equations have no single answer, and a corner of what they
    allow is looked for instead. Returns the mixes, each with whether it came from tied moves, the pairs tried, how many
    pairs worked out with care hid nothing, how many were left open (a whole range of mixes of which one corner is kept, a
    corner that could not be pinned down, or no budget left for them), and the largest k tried."""
    import numpy as np

    m, n = len(A), len(A[0])
    a, b = np.array(A, float), np.array(B, float)
    # The exact rows for a tie are brought to size 1 by a power of two, so HiGHS sees numbers of about 1 whatever the unit, and
    # _corner's measure of near is one of size too. The mixes do not change.
    unit_a, unit_b = _unit(float(abs(a).max())), _unit(float(abs(b).max()))
    a, b = a / (abs(a).max() or 1.0), b / (abs(b).max() or 1.0)  # So a nearly singular system looks it, whatever the unit.
    found, tried, empty, open_ = [], 0, 0, 0
    BT = [list(col) for col in zip(*B)]
    for k in range(smallest, min(m, n) + 1):
        rows, cols = list(combinations(range(m), k)), list(combinations(range(n), k))
        # Trying the pairs of one size is paid for in ticks too, keeping what checking the ways found will cost.
        if (len(rows) * len(cols) + BATCH > budget.pairs or len(found) >= most
                or not budget.ledger.pay((len(rows) * len(cols) + BATCH) * PAIR, budget.held + len(found) * budget.place)):
            return found, tried, empty, open_, k - 1
        tried += len(rows) * len(cols)
        budget.pairs -= len(rows) * len(cols) + BATCH
        I = np.array([r for r in rows for _ in cols])
        J = np.array([c for _ in rows for c in cols])
        count = len(I)
        sub_a, sub_b = a[I[:, :, None], J[:, None, :]], np.transpose(b[I[:, :, None], J[:, None, :]], (0, 2, 1))
        edge = np.concatenate([np.ones((count, 1, k)), np.zeros((count, 1, 1))], 2)
        top_y = np.concatenate([np.concatenate([sub_a, -np.ones((count, k, 1))], 2), edge], 1)
        top_x = np.concatenate([np.concatenate([sub_b, -np.ones((count, k, 1))], 2), edge], 1)
        # Floating point only sets aside pairs that are plainly no way to settle; whether a pair settles is decided exactly.
        # A pair whose equations are nearly or wholly singular is decided exactly too, within the budget for such pairs.
        clear = (abs(np.linalg.det(top_y)) > 1e-8) & (abs(np.linalg.det(top_x)) > 1e-8)
        rhs = np.zeros(k + 1)
        rhs[-1] = 1
        for idx in range(count):
            if len(found) >= most:
                return found, tried, empty, open_, k - 1
            Ii, Ji = [int(x) for x in I[idx]], [int(x) for x in J[idx]]
            careful = not clear[idx]
            if not careful:
                try:
                    yv, xv = np.linalg.solve(top_y[idx], rhs), np.linalg.solve(top_x[idx], rhs)
                except np.linalg.LinAlgError:
                    yv = xv = None
                if yv is not None:
                    y, v, x, u = yv[:-1], yv[-1], xv[:-1], xv[-1]
                    if y.min() < -LOOSE or x.min() < -LOOSE:
                        continue
                    if (a[:, Ji] @ y).max() > v + LOOSE or (x @ b[Ii, :]).max() > u + LOOSE:
                        continue
            elif budget.ties <= 0:
                open_ += 1
                continue
            else:
                budget.ties -= 1
            # Working a pair out exactly is paid for, keeping enough to check every way found; once the ledger cannot pay, this
            # size of mix counts as not gone through.
            if not budget.ledger.spend((k + 1) ** 4, budget.held + len(found) * budget.place, rate=MIXING):
                return found, tried, empty, open_, k - 1

            def program():
                # A linear program is run only where a side's rows leave a whole range of mixes, and paid for before it is run,
                # each one: where it cannot be, the pair is left open.
                return budget.ledger.pay(TIE[0] + TIE[1] * (m + n), budget.held + len(found) * budget.place)
            eq_y, ub_y = _side(A, Ii, Ji, unit_a)
            ys, wide_y = _one_side(eq_y, ub_y, program)
            if ys is None and not wide_y:
                empty += careful
                continue
            eq_x, ub_x = _side(BT, Ji, Ii, unit_b)
            xs, wide_x = _one_side(eq_x, ub_x, program)
            if xs is None and not wide_x:
                empty += careful
                continue
            if ys is None or xs is None:
                open_ += 1
                continue
            # Where tied moves leave a whole range of mixes, one corner of it is kept: the rest of the range is not checked.
            found.append(({i: p for i, p in zip(Ii, xs) if p}, {j: q for j, q in zip(Ji, ys) if q}, wide_y or wide_x))
            open_ += wide_y or wide_x
    return found, tried, empty, open_, min(m, n)


class Counted:
    """The game as plans, and what every combination of plans gives, where it is small enough to count. A variant of the game,
    with a number at another end of its range, is counted from the game's own: only what the number changes is worked out
    again."""

    def __init__(self, tree, base=None):
        self.tree, self.ends, self.prepared = tree, None, False
        self.long = False  # Whether counting stopped because its numbers are long, not because the game is large.
        self.large = False  # Whether it stopped because working out every combination takes more than COUNT visits.
        # Why it was not counted: "plans" where a side has too many plans, or the plans too many combinations; "long" where
        # the numbers are too long; "work" where working out what every combination gives takes more than counting may.
        self.why = None
        if base is not None and not base.long:
            # The variant has the game's plans. Where the game had too many places to visit, or too many operations to count, so
            # has the variant, whose share is smaller: only numbers too long for the game can be shorter in a variant.
            self.plans, self.visits, self.work = base.plans, base.visits, base.work
            self.grid = base.again(tree) if base.ok else {}
            if self.grid is not None:
                self.ok, self.large = bool(self.grid), base.large
                self.long, self.grid = (tree.ledger.long, None) if not self.ok and not self.large else (False, self.grid or None)
                self.why = None if self.ok else base.why if not base.ok else "long" if self.long else "work"
                return
        else:
            self.plans = [tree.plans(k) for k in range(tree.n)]
        cells = math.prod(map(len, self.plans)) if all(p is not None for p in self.plans) else None
        self.ok, self.grid, visits = cells is not None and cells <= CELLS, {}, [0, 0]
        self.why = None if self.ok else "plans"
        most = tree.dearest() if self.ok else (0, 0)
        for cell in product(*(range(len(p)) for p in self.plans)) if self.ok else ():
            chosen = [self.plans[k][c] for k, c in enumerate(cell)]
            # A combination is never worked out before it is sure to be paid for, so the one that cannot be costs nothing. A
            # place visited is a step; at an ending, what each side gets is added up, one operation for each side. Where even
            # the dearest combination could be paid for, this one is worked out at once and paid for as it went. Else the
            # places it visits, and of them the endings, are found first, without any arithmetic, and it is worked out only
            # once they are paid for.
            if visits[0] + most[0] <= COUNT and tree.ledger.can(most[0], work=most[1], rate=COUNTING):
                seen = [0, 0]
                outcome = tree.outcome(chosen, seen)
                places, ends = seen
            else:
                outcome, (places, ends) = None, tree.path(chosen)
            if visits[0] + places > COUNT or not tree.ledger.spend(places, work=places + tree.n * ends, rate=COUNTING):
                self.ok, self.large = False, visits[0] + places > COUNT
                self.long = not self.large and tree.ledger.long
                self.why = "long" if self.long else "work"
                break
            self.grid[cell] = tree.outcome(chosen) if outcome is None else outcome
            visits[0], visits[1] = visits[0] + places, visits[1] + ends
        self.visits, self.work = visits[0], visits[0] + tree.n * visits[1]
        if not self.ok:
            self.grid = None

    def _ends(self, tree, masks=False):
        """Each ending, with what it adds to what each side gets where play comes to it: its payoffs times the chances on the way
        down. With masks, also which plans of each side come to it, as bits: those that make every move of that side on the way."""
        every = tuple((1 << len(plans)) - 1 for plans in self.plans)
        found, stack = {}, [(0, F(1), every)]
        while stack:
            index, weight, bits = stack.pop()
            kind = tree.kind[index]
            if kind == "t":
                adds = [weight * x for x in tree.pays[index]]
                found[index] = (adds, bits) if masks else adds
            elif kind == "c":
                stack.extend((child, weight * p, bits) for child, p in zip(tree.children[index], tree.chance[index]))
            else:
                side, s = tree.side[index], tree.set[index]
                stack.extend((child, weight, bits[:side] + (bits[side] & self.choose[side][s].get(a, 0),) + bits[side + 1:] if masks else bits)
                             for a, child in enumerate(tree.children[index]))
        return found

    def prepare(self):
        """Each ending of the game, with the plans that come to it, for the variants to count from: one pass through the tree,
        paid for by the game's own ledger, so that every variant pays the same for its count. Once only, whether it was paid or
        not."""
        tree, self.prepared = self.tree, True
        if self.ends is not None or not tree.ledger.spend(len(tree.kind), work=len(tree.kind) * (2 + tree.n), rate=AGAIN):
            return
        self.choose = [{} for _ in self.plans]
        for k, plans in enumerate(self.plans):
            for i, plan in enumerate(plans):
                for s, a in plan.items():
                    self.choose[k].setdefault(s, {})
                    self.choose[k][s][a] = self.choose[k][s].get(a, 0) | 1 << i
        self.ends = self._ends(tree, masks=True)

    def again(self, tree):
        """What every combination of plans gives in a variant of this game, worked out from this game's own: a number with a range
        changes some endings, through their payoffs or the chances on the way down to them, and only those are added again, at the
        combinations of plans that come to them. None where that is no less work than counting the variant through, or where the
        game could not pay for preparing it; an empty grid where the ledger cannot pay for it. The sums are the same fractions
        either way."""
        if not self.prepared:
            self.prepare()
        if self.ends is None:
            return None
        # Going through the tree and adding to each combination that comes to a changed ending are a step each, and an
        # operation for each side; copying the game's count, one a combination. Going through is paid for before it is done.
        if not tree.ledger.spend(len(tree.kind), work=len(tree.kind) * (1 + tree.n), rate=AGAIN):
            return {}
        mine = self._ends(tree)
        changed = [(index, adds, bits) for index, (adds, bits) in self.ends.items() if mine[index] != adds]
        added = sum(math.prod(b.bit_count() for b in bits) for _, _, bits in changed)
        if (len(tree.kind) + added) * (1 + tree.n) + len(self.grid) >= self.work:
            return None
        if not tree.ledger.spend(added + len(self.grid), work=added * (1 + tree.n) + len(self.grid), rate=AGAIN):
            return {}
        grid = dict(self.grid)
        for index, adds, bits in changed:
            delta = [a - b for a, b in zip(mine[index], adds)]
            for cell in product(*([i for i in range(b.bit_length()) if b >> i & 1] for b in bits)):
                grid[cell] = tuple(x + d for x, d in zip(grid[cell], delta))
        return grid

    def get(self, mix, side=None, plan=None, only=None):
        """What each side gets when each side mixes its plans as given; with side and plan, that side plays that plan. With only,
        what that one side gets, the others' left at 0."""
        parts = [mix[k] if k != side else {plan: F(1)} for k in range(self.tree.n)]
        total, sides = [F(0)] * self.tree.n, range(self.tree.n) if only is None else (only,)
        for cell in product(*(list(part.items()) for part in parts)):
            weight = math.prod(w for _, w in cell)
            row = self.grid[tuple(p for p, _ in cell)]
            for k in sides:
                total[k] += weight * row[k]
        return total

    def settled(self, mix, sides):
        """Whether none of these sides gains by changing alone; only what each gets itself is worked out."""
        here = self.get(mix)
        return all(self.get(mix, k, q, only=k)[k] <= here[k] for k in sides for q in range(len(self.plans[k])))

    def search(self, budget, fixed=None, check=None):
        """Every place to settle that counting finds. Every one in which no side mixes. For two choosing sides, every mix;
        for more, every way in which at most two of them mix. fixed holds the plans of sides that do not choose. check is what
        each way found will cost to check, where that is not the whole check of a way to settle: an answer to one of your
        plans costs less."""
        n, sizes, ledger = self.tree.n, [len(p) for p in self.plans], self.tree.ledger
        # What checking a way to settle will cost, through the whole tree: the search keeps that much for every way it has
        # found and one more, so that what it finds can always be checked.
        budget.ledger, budget.place = ledger, self.tree.check if check is None else check
        # A side with one plan, such as one whose play is taken as given, has nothing to choose.
        fixed = dict(fixed or {}) | {k: 0 for k in range(n) if sizes[k] == 1 and k not in (fixed or {})}
        free = [k for k in range(n) if k not in fixed]
        found, tied = [], []

        def add(mix, tie):
            mix = [dict(sorted(part.items())) for part in mix]
            if mix not in found:
                found.append(mix)
                tied.append(tie)
        pure, cut = 0, False
        cells = [range(sizes[k]) if k in free else [fixed[k]] for k in range(n)]
        # What each side gets at most against each choice of the others is worked out in one pass, one step for each side at
        # each combination; each combination is then compared with it, one more step for each side. So no side's plans are
        # gone through again at every combination.
        top = [{} for _ in range(n)]
        if ledger.spend(math.prod(map(len, cells)) * len(free), budget.place, rate=SEARCH):
            for cell in product(*cells):
                here = self.grid[cell]
                for k in free:
                    key = cell[:k] + cell[k + 1:]
                    if key not in top[k] or here[k] > top[k][key]:
                        top[k][key] = here[k]
        else:
            cut = True
        for cell in product(*cells) if not cut else ():
            if len(found) >= PLACES or not ledger.spend(len(free), (len(found) + 1) * budget.place, rate=SEARCH):
                cut = True
                break
            pure += 1
            here = self.grid[cell]
            if all(here[k] >= top[k][cell[:k] + cell[k + 1:]] for k in free):
                add([{c: F(1)} for c in cell], False)
        tried, empty, open_ties = 0, 0, 0
        for i, j in combinations(free, 2):
            rest = [k for k in free if k not in (i, j)]
            for others in product(*(range(sizes[k]) for k in rest)):
                base = dict(zip(rest, others)) | fixed

                def cell(p, q):
                    return tuple(p if k == i else q if k == j else base[k] for k in range(n))
                if len(found) >= PLACES or not ledger.spend(sizes[i] * sizes[j], (len(found) + 1) * budget.place, rate=SEARCH):
                    cut = True
                    break
                A = [[self.grid[cell(p, q)][i] for q in range(sizes[j])] for p in range(sizes[i])]
                B = [[self.grid[cell(p, q)][j] for q in range(sizes[j])] for p in range(sizes[i])]
                budget.held = (len(found) + 1) * budget.place  # What _mixes keeps, besides one for each mix it finds itself.
                pairs, count, nothing, unresolved, top = _mixes(A, B, 2, budget, PLACES - len(found))
                tried, empty, open_ties = tried + count, empty + nothing, open_ties + unresolved
                cut = cut or top < min(sizes[i], sizes[j])
                for x, y, tie in pairs:
                    mix = [x if k == i else y if k == j else {base[k]: F(1)} for k in range(n)]
                    # What each side gets, then what each side left to choose would get with each of its plans instead: at each
                    # combination of the two mixes, a product of n shares and a sum for each side, or for that one side.
                    if rest and not ledger.spend(len(x) * len(y) * (1 + sum(sizes[k] for k in rest)) * n, (len(found) + 1) * budget.place,
                                                 len(x) * len(y) * (3 * n + (n + 1) * sum(sizes[k] for k in rest)), SEARCH):
                        cut = True
                        break
                    if not rest or self.settled(mix, rest):
                        add(mix, tie)
        # Two places that differ in one side's mix alone settle at every mix between them, too.
        ranges = [[a, b] for a, b in combinations(range(len(found)), 2)
                  if sum(found[a][k] != found[b][k] for k in range(n)) == 1]
        how = dict(pure=pure, pairs=tried, ties=empty, open_ties=open_ties, cut=cut, every=len(free) <= 2 and not cut and not open_ties,
                   at_most_two=len(free) > 2 and not cut and not open_ties)
        return found, tied, ranges, how

    def dominant(self):
        """For each side, the plan that pays it more than any other whatever the others do, or None. Where every side has one,
        that is the one way to settle, which is then checked without being looked for: so each charge keeps back what checking
        one way costs."""
        sizes, found = [len(p) for p in self.plans], []
        place = self.tree.check
        for k in range(self.tree.n):
            if math.prod(sizes) * sizes[k] > 2_000_000:
                found.append(None)
                continue
            rest = [range(s) if j != k else [0] for j, s in enumerate(sizes)]
            best, most = None, math.prod(sizes) // sizes[k] * (sizes[k] - 1)
            for q in range(sizes[k]):
                # Each plan is paid for before it is compared with every other in every cell, and what it did not take, once
                # another plan beats it somewhere, is given back.
                if not self.tree.ledger.spend(most, place, rate=SEARCH):
                    break
                compared = 0
                for cell in product(*rest):
                    others = [self.grid[cell[:k] + (r,) + cell[k + 1:]][k] for r in range(sizes[k]) if r != q]
                    compared += len(others)
                    if not all(self.grid[cell[:k] + (q,) + cell[k + 1:]][k] > x for x in others):
                        break
                else:
                    best = q
                self.tree.ledger.refund(most - compared, SEARCH)
                if best is not None:
                    break
            found.append(best)
        return found

    def behaviour(self, mix):
        """How often each move is made at each information set. None where none of the side's own plans leads."""
        play = []
        for s, spec in enumerate(self.tree.sets):
            side, shares, total = spec["side"], [F(0)] * len(spec["moves"]), F(0)
            for plan, weight in mix[side].items():
                chosen = self.plans[side][plan]
                if s in chosen:
                    shares[chosen[s]] += weight
                    total += weight
            play.append([x / total for x in shares] if total else None)
        return play


def learn(efg, tree, rounds, numbers=None):
    """OpenSpiel's CFR+: the average of how each side played over all rounds, and its own measure of what anyone could still
    gain. Milfoil writes the game without the places under a chance of 0, which no round would learn anything at: an information
    set found only there is played evenly, as CFR+ leaves a set that play never comes to. numbers says what each set is
    numbered in the text, None for one left out, where that is not its own number."""
    import pyspiel
    from open_spiel.python.algorithms import exploitability

    try:
        game = pyspiel.load_efg_game(efg)
    except pyspiel.SpielError as error:
        line = re.search(r"while parsing line #(\d+)", str(error))
        raise Plain("OpenSpiel could not read the game as Milfoil wrote it" + (f", at line {line.group(1)}" if line else "")
                    + ". Round its numbers and ask again") from None
    if game.num_players() != tree.n:
        raise ValueError("OpenSpiel read another number of sides")
    solver = pyspiel.CFRPlusSolver(game)
    numbers = [spec["number"] for spec in tree.sets] if numbers is None else numbers
    key = {(spec["side"], number): s for s, (spec, number) in enumerate(zip(tree.sets, numbers)) if number is not None}

    def read(policy):
        play, todo = [None] * len(tree.sets), [game.new_initial_state()]
        while todo:
            state = todo.pop()
            if state.is_terminal():
                continue
            if state.is_chance_node():
                todo.extend(state.child(a) for a, _ in state.chance_outcomes())
                continue
            player = state.current_player()
            _, side, number, _ = state.information_state_string(player).split("-", 3)
            s = key[(int(side), int(number))]
            if play[s] is None:
                shares = {state.action_to_string(player, a): p for a, p in policy.action_probabilities(state).items()}
                play[s] = [float(shares.get(move, 0.0)) for move in tree.sets[s]["moves"]]
            todo.extend(state.child(a) for a in state.legal_actions())
        return play
    for _ in range(rounds):
        solver.evaluate_and_update_policy()
    # OpenSpiel's average policy reads the solver as it goes on learning, so it is read at once.
    average = solver.average_policy()
    # Its measure of what is left to gain goes down the tree in Python, seven calls deep at each of a side's own places and four
    # at any other; and where a set of that side's spans two depths, it goes down from each, one descent inside the other. Sets
    # in a chain, each joining a place deep in one branch to one near the top of the next, take it down each branch in turn: six
    # of them, 199 deep, need 5,489 calls, more than RECURSION, although the tree is no deeper than the desk lets through. The
    # limit Python starts with is 1,000.
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, RECURSION))
    try:
        gains = [float(x) for x in exploitability.nash_conv(game, average, return_only_nash_conv=False).player_improvements]
    except RecursionError:
        raise Plain("OpenSpiel cannot measure what is left to gain: the game chains information sets that each join a place deep in "
                    "one branch to one near the top of the next, and following the chain runs too deep to measure. Make the tree "
                    "shallower, or the chain shorter") from None
    finally:
        sys.setrecursionlimit(limit)
    play = read(average)
    return [shares if shares is not None else [1 / len(spec["moves"])] * len(spec["moves"]) for shares, spec in zip(play, tree.sets)], gains


def _apart(play, other):
    """How far apart two ways to play are, where both say how a side plays."""
    return max((abs(float(a) - float(b)) for x, y in zip(play, other) if x is not None and y is not None for a, b in zip(x, y)), default=0.0)


def _left(counted, cell):
    """How much each side could still gain by changing alone, from where the moves stand."""
    row = counted.grid[tuple(cell)]
    return [tidy(max(counted.grid[tuple(cell[:k] + [q] + cell[k + 1:])][k] for q in range(len(counted.plans[k]))) - row[k])
            for k in range(counted.tree.n)]


def _turns(counted, start, first):
    """Each side in turn changes to its best answer to where the others stand, until a whole round passes without a change,
    or the same moves come round again at the same turn. Ties keep the move a side has, else take the first one listed."""
    n, cell, seen, steps, quiet = counted.tree.n, list(start), {}, [], 0
    sizes = [len(p) for p in counted.plans]
    for turn in range(TURNS * n):
        side, key = (first + turn) % n, (tuple(cell), turn % n)
        if key in seen:
            return steps, dict(settles=False, again=seen[key])
        if not counted.tree.ledger.spend(sizes[side] + sum(sizes), rate=SEARCH):
            return steps, dict(settles=None, cut=True)
        seen[key] = len(steps)
        options = [counted.grid[tuple(cell[:side] + [q] + cell[side + 1:])][side] for q in range(len(counted.plans[side]))]
        top = max(options)
        if options[cell[side]] < top:
            before, cell[side] = options[cell[side]], options.index(top)
            steps.append(dict(side=side, to=cell[side], cell=list(cell), gets=[tidy(x) for x in counted.grid[tuple(cell)]],
                              gained=tidy(top - before), left=_left(counted, cell)))
            quiet = 0
        else:
            quiet += 1
            if quiet == n:
                return steps, dict(settles=True)
    return steps, dict(settles=None)


def _reach(values, seen=None):
    """How likely play is to come to each information set, in six digits, but never 0 where it does come: past what a float
    holds, the least float above 0. seen says where it comes, for reaches worked out in floats."""
    return [tidy(x) or (5e-324 if (x if seen is None else seen[s]) else 0.0) for s, x in enumerate(values)]


def _digits(mix):
    """The most digits in the top or bottom of any share of a mix, from their bits, never by writing them out."""
    bits = max((max(abs(share.numerator).bit_length(), share.denominator.bit_length()) for part in mix for share in part.values()),
               default=0)
    return bits * 0.30103


def _place(tree, counted, play, mix, exact, how, gauged=None):
    # How likely anyone is to have a choice to make, and where play comes at all, with the chances of the exact tree: a float
    # would make a long line of small chances 0, and say that play never comes where it does. gauged is what each side could
    # still gain and what each gets, where they are already worked out.
    chooses, seen = tree.arrive(play, tree.choices(range(tree.n))), None if exact else tree.reached(play)
    tree = tree if exact else tree.floating()
    gains, gets = tree.gains(play) if gauged is None else gauged
    reach = tree.reach(play)
    row = dict(play=[[tidy(x) for x in r] if r is not None else None for r in play], reach=_reach(reach, seen),
               gets=[tidy(x) for x in gets], gains=[tidy(max(0, g)) for g in gains], exact=exact, how=how, chooses=chooses)
    if exact:
        row["fractions"] = [[text(x) for x in r] if r is not None else None for r in play]
        row["gets_exact"] = [text(x) for x in gets]
        # The exact shares and reach, for telling ways apart; _groups takes them out again before anything is written.
        row["_exact"] = play, reach
    if mix is not None:
        row["mix"] = [{str(k): text(v) for k, v in part.items()} for part in mix]
    if tree.perfect:
        row["threats"] = tree.threats(play)
    return row


def _groups(tree, places):
    """Ways to settle that differ only where play comes at most once in a million end the same way. Each place gets the
    number of its group; in a group of more than one, apart says how likely play is, at most, to come where they differ.
    Counted ways are told apart by their exact shares, where their exact reach is above one in a million: two that differ in the
    seventh digit where play comes often are two ways. Learning's own way, in floats, keeps its six digits."""
    rare, keys = F(1, 1_000_000), []
    for row in places:
        if row["exact"]:
            play, reach = row.pop("_exact")
            key = ("exact",) + tuple((s, tuple(shares)) for s, (shares, r) in enumerate(zip(play, reach)) if shares is not None and r > rare)
        else:
            play = row["play"]
            key = ("learned",) + tuple((s, tuple(shares)) for s, (shares, r) in enumerate(zip(play, row["reach"])) if shares is not None and r > 1e-6)
        if key not in keys:
            keys.append(key)
        row["group"], row["_play"] = keys.index(key), play
    for group in range(len(keys)):
        members = [row for row in places if row["group"] == group]
        if len(members) < 2:
            continue
        # Exactly where the way was counted, so a share too small for a float still counts as one.
        plays, powers = [row["_play"] for row in members], []
        for play in plays[1:]:
            differ = {s for s, (shares, first) in enumerate(zip(play, plays[0])) if shares != first}
            powers += [tree.arrive(play, differ), tree.arrive(plays[0], differ)]
        apart = max((power for power in powers if power is not None), default=None)
        for row in members:
            row["apart"] = apart
    for row in places:
        del row["_play"]


def _moves_once(tree, cell):
    """The plans of a game where every side moves once, for one move each. A side whose play is taken as given has none."""
    chosen = [{} for _ in range(tree.n)]
    for s, spec in enumerate(tree.sets):
        chosen[spec["side"]][s] = cell[spec["side"]]
    return chosen


def _outcome(tree, cell):
    """What each side gets exactly where every side makes one move, as cell says. It is paid for before it is worked out: a
    place visited is a step, and at an ending what each side gets is added up, one operation for each side."""
    chosen = _moves_once(tree, cell)
    places, ends = tree.path(chosen)
    if not tree.ledger.pay(tree.ledger.ticks(places, places + tree.n * ends, COUNTING)):
        raise Plain("Working out exactly what each side gets as things stand would take more work than Milfoil does for one "
                    "question. Round the chances, say to 4 decimal places, or give a range to fewer numbers, and ask again")
    return tree.outcome(chosen)


def solve(job, variant, full=True, game=None, share=None):
    """Where one game settles. full adds the answers to your plans, the rounds of answering and the rounds of learning. game
    keeps the game's own count, so that a variant, with a number at another end of its range, works out from it only what the
    number changes. share is the solve's ticks, where they are already worked out."""
    tree = Tree(job, variant)
    # The variants share theirs, so ranges given to more numbers never add up to more steps: of exact arithmetic, of it on long
    # numbers, and of learning. Every solve also has its share of the job's purse, and pays for everything from it.
    variants = max(1, len(job["variants"]) - 1)
    account = Account(_shares(job)[job["variants"].index(variant)] if share is None else share)
    whole = account.left
    tree.ledger = Ledger(variant.get("digits", 0), *((LEDGER[0], EXACT[0]) if full else (LEDGER[2] // variants, EXACT[1] // variants)),
                         account)
    size, me = len(tree.kind), tree.me
    # What each side gets today, exactly, is worked out first, so that it is always paid for.
    if job["now"] is not None:
        start = _outcome(tree, job["now"])
        moved = _outcome(tree, [job["move"] if k == me else c for k, c in enumerate(job["now"])]) if full and job["move"] is not None else None
    # As many rounds as learning may take of the places it learns at, but never more than LEARNING of the solve's ticks pay for.
    rounds = (max(ROUNDS[0], min(ROUNDS[1], WORK // tree.live)) if full else
              max(ROUNDS[0] // 20, min(ROUNDS[1] // 4, WORK // (max(4, variants) * tree.live))))
    cost = tree.live * tree.n * ROUND
    rounds = max(1, min(rounds, 1 + int(LEARNING * whole // cost)))
    account.left -= (rounds - 1) * cost  # The first is paid for with what the solve does once.
    learned, theirs = learn(variant["efg"], tree, rounds, variant.get("numbers"))
    ours, got = tree.floating().gains(learned)
    if any(abs(a - b) > 1e-6 * (1 + float(span)) for a, b, span in zip(ours, theirs, tree.span)):
        raise ValueError(f"Two measures of what is left to gain disagree: OpenSpiel {theirs}, counting {ours}")
    calm = all(g <= NOTHING * float(span) for g, span in zip(ours, tree.span))
    # What comes after counting is held back from it, so that counting never leaves it unpaid: the answers' share, working back
    # from the endings and checking that way, and how likely anyone is to have a choice in the way learning found, a pass as
    # far down as the first choices. Its passes in floating point are paid for with what the solve does once. What is not held
    # for, for want of ticks, is not done.
    visits = tree.reaching(learned, tree.choices(range(tree.n))) if calm else 0
    held = {}
    for name, ticks in (("answers", RESERVE * whole if full else 0),
                        ("backward", tree.ledger.ticks(size, (tree.n + 1) * size) + tree.ledger.ticks(tree.check) if tree.perfect else 0),
                        ("learned", tree.ledger.ticks(visits, 2 * visits))):
        if ticks and account.left - account.floor >= ticks:
            account.floor += ticks
            held[name] = ticks

    def release(name):
        """Lets go of what was held for name, to be spent now: the ticks, 0 where nothing was held."""
        ticks = held.pop(name, 0)
        account.floor -= ticks
        return ticks
    counted = Counted(tree, None if full or game is None else game.counted)
    if full and game is not None:
        game.counted = counted
    places, looked = [], dict(counted=counted.ok, plans=[len(p) if p is not None else None for p in counted.plans], rounds=rounds,
                              long=counted.long, why=counted.why)
    ranges, dominant, firm = [], None, {}
    if counted.ok:
        # A plan that pays a side more than any other whatever the rest do, strictly, is the one it makes in every way to settle.
        # Where every side with a choice has one, it settles there and nowhere else, however many sides there are. Where all but
        # one or two of more than two choosing sides have one, their other plans are taken away first: no way to settle has more
        # than two sides mixing, and counting goes through every mix of those two.
        dominant = counted.dominant()
        choosing = [k for k in range(tree.n) if len(counted.plans[k]) > 1]
        sure = {k: dominant[k] for k in choosing if dominant[k] is not None}
        firm = sure if len(choosing) > 2 and 0 < len(choosing) - len(sure) <= 2 else {}
        budget = Budget(PAIRS[0], TIES[0]) if full else Budget(min(PAIRS[2], PAIRS[3] // variants), min(TIES[2], TIES[3] // variants))
        mixes, tied, ranges, how = counted.search(budget, fixed=firm)
        looked |= how | dict(fixed=sorted(firm))
        looked["unique"] = len(sure) == len(choosing)
        if looked["unique"]:
            # Then the one way to settle is known without looking: where counting stopped before it came to it, it is added,
            # and the search kept enough to check it.
            one = [{dominant[k] if len(counted.plans[k]) > 1 else 0: F(1)} for k in range(tree.n)]
            if one not in mixes:
                mixes, tied = mixes + [one], tied + [False]
        for mix, tie in zip(mixes, tied):
            # Checking a way to settle goes through the whole tree in exact numbers, so it is paid for too.
            if not tree.ledger.spend_at(_digits(mix), tree.check):
                # A way left unchecked is no way found: where it was the one way, that is no longer known either.
                looked |= dict(cut=True, every=False, at_most_two=False, unique=False)
                ranges = [pair for pair in ranges if max(pair) < len(places)]
                break
            places.append(_place(tree, counted, counted.behaviour(mix), mix, True, "tie" if tie else "counted"))
        if full and len(job["variants"]) > 1:
            # The variants count from the game's endings; the game pays for finding which plans come to each.
            counted.prepare()
    if tree.perfect:
        # Working back costs a pass in which every side's numbers are added up at every place, and its way is checked as any other.
        ticks = release("backward")
        if ticks:
            tree.ledger.pay(ticks)
            play, ties = tree.backward()
            looked["backward_ties"] = ties
            if not any(_apart(p["play"], play) <= 1e-12 for p in places):
                places.append(_place(tree, counted, play, None, True, "backward"))
        else:
            looked["backward"] = False
    learned_at = None
    if calm:
        # Where learning's play never gets, it says nothing worth keeping, so only where it gets is compared.
        reach = tree.floating().reach(learned)
        seen = [r if reach[s] >= 1e-3 else None for s, r in enumerate(learned)]
        near = [i for i, p in enumerate(places) if _apart(p["play"], seen) <= SAME]
        if near:
            learned_at = near[0]
        elif not (counted.ok and (looked.get("every") or looked.get("unique"))) and "learned" in held:
            tree.ledger.pay(release("learned"))
            places.append(_place(tree, counted, learned, None, False, "learned", gauged=(ours, got)))
            learned_at = len(places) - 1
        # Where counting went through every way to settle, a play learning ends at that is none of them is no way to settle:
        # a side could still gain by changing, if only a little against what its endings span.
    _groups(tree, places)
    answer = dict(rounds=rounds, sides=tree.n, perfect=tree.perfect, opposed=tree.opposed, span=[tidy(x) for x in tree.span],
                  learned=dict(play=[[tidy(x) for x in r] for r in learned], gains=[tidy(max(0.0, g)) for g in ours],
                               openspiel=[tidy(max(0.0, g)) for g in theirs], gets=[tidy(x) for x in got], calm=calm, place=learned_at),
                  looked=looked, places=places, ranges=ranges)
    if job["now"] is not None:
        # What each side gets today, exactly, so a claim against it is judged on fractions and not on rounded numbers.
        answer["now_exact"] = [text(x) for x in start]
    if not full:
        return answer
    if job["now"] is not None:
        answer["now"] = [tidy(x) for x in start]
        if moved is not None:
            answer["moved"], answer["moved_exact"] = [tidy(x) for x in moved], [text(x) for x in moved]
    if counted.ok:
        answer["plans"] = [[{str(s): a for s, a in plan.items()} for plan in plans] for plans in counted.plans]
        answer["dominant"] = dominant
        # The answers to your moves and the rounds of answering have a ledger of their own, so what the search spent never
        # leaves them without: the share held for them, and whatever counting left besides.
        release("answers")
        tree.ledger = Ledger(variant.get("digits", 0), LEDGER[1])
        if len(counted.plans[me]) <= ANSWERS:
            replies, starts, count = [], [], len(counted.plans[me])
            theirs = tree.choices([k for k in range(tree.n) if k != me])
            each = account.left / count
            for plan in range(count):
                # Each plan has operations, operations on long numbers and ticks of its own, so what is found for one never hangs
                # on the plans listed before it. Its ticks bound its time, long numbers included: a game of long chances whose
                # first plans spent the answers' whole allowance on long numbers left the later ones unanswered.
                tree.ledger.work, tree.ledger.left, tree.ledger.account = EXACT[2] // count, LEDGER[1], Account(each)
                if tree.n == 2:
                    other = 1 - me
                    column = [counted.grid[tuple(plan if k == me else q for k in range(2))] for q in range(len(counted.plans[other]))]
                    every, cut, loose = True, False, 0
                    if tree.ledger.spend(len(column)):
                        top = max(row[other] for row in column)
                        mixes = [[{plan: F(1)} if k == me else {q: F(1)} for k in range(2)] for q, row in enumerate(column) if row[other] == top]
                    else:
                        mixes, every, cut = [], False, True
                else:
                    # Each plan has a budget of its own, so what is found for one never hangs on the plans listed before it. The
                    # search keeps back what each answer it finds costs below, two passes through the tree, never the whole
                    # check of a way to settle: that would leave it a ninth of the answers it can pay for in a game of six.
                    mixes, _, _, how = counted.search(Budget(PAIRS[1] // count, TIES[1] // count),
                                                      fixed={k: best for k, best in firm.items() if k != me} | {me: plan},
                                                      check=tree.answer)
                    every, cut, loose = how["every"] or how["at_most_two"], how["cut"], how["open_ties"]
                found, seen, half = [], set(), tree.answer // 2
                for mix in mixes:
                    # Each answer goes through the whole tree in exact numbers twice, and each pass is paid for before it is made:
                    # first how likely each place is, which tells it from the answers found before it; then, only for one not
                    # found before, how likely they are to choose. So a copy costs one pass, never the budget of a new answer.
                    if not tree.ledger.spend(half, work=half):
                        every, cut = False, True
                        break
                    behaviour = counted.behaviour(mix)
                    reach = tree.reach(behaviour)
                    # Answers that differ only where play comes at most once in a million are one answer.
                    key = tuple(tuple(tidy(x) for x in r) for r, w in zip(behaviour, reach) if r is not None and w > 1e-6)
                    if key in seen:
                        continue
                    if not tree.ledger.spend(tree.answer - half, work=tree.answer - half):
                        every, cut = False, True
                        break
                    seen.add(key)
                    found.append(dict(play=[[tidy(x) for x in r] if r is not None else None for r in behaviour],
                                      reach=_reach(reach), chooses=tree.arrive(behaviour, theirs), gets=[tidy(x) for x in counted.get(mix)],
                                      mix=[{str(k): text(v) for k, v in part.items()} for part in mix]))
                if found and all(row["chooses"] is None for row in found):
                    # Play never comes to a choice of theirs, whatever they would choose: so every answer is the one found, and
                    # nothing more was left to find, however soon counting stopped.
                    every, cut, loose = True, False, 0
                replies.append(dict(plan=plan, every=every, cut=cut, open_ties=loose, places=found))
                if job["now"] is not None:
                    cell, first = [plan if k == me else job["now"][k] for k in range(tree.n)], (me + 1) % tree.n
                else:
                    pick = mixes[0] if mixes else [{0: F(1)}] * tree.n
                    cell, first = [plan if k == me else max(pick[k], key=pick[k].get) for k in range(tree.n)], me
                steps, end = _turns(counted, cell, first)
                starts.append(dict(plan=plan, start=cell, first=first, gets=[tidy(x) for x in counted.grid[tuple(cell)]],
                                   left=_left(counted, cell), steps=steps, **end))
            answer["answers"], answer["turns"] = replies, starts
    return answer


class Game:
    """What the game's own solve leaves for its variants: its count."""
    counted = None


def solve_all(job):
    """The game, then each variant of it, which works out from the game's count only what its numbers change."""
    game, shares = Game(), _shares(job)
    answer = solve(job, job["variants"][0], game=game, share=shares[0])
    answer["variants"] = [dict(name=v["name"], end=v["end"], **solve(job, v, full=False, game=game, share=share))
                          for v, share in zip(job["variants"][1:], shares[1:])]
    # The game as written, with the places under a chance of 0 that OpenSpiel was given without.
    answer["efg"] = job.get("game", job["variants"][0]["efg"])
    return answer


def main():
    import resource

    # Whatever a library prints, from Python or from C, goes to the error stream. Only the answer leaves on the first.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    job = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job["seconds"] + 5))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        answer = solve_all(job)
    except Plain as error:
        answer = dict(error=str(error))
    except Exception as error:
        long = isinstance(error, ValueError) and "integer string conversion" in str(error)
        answer = dict(error=LONG if long else f"{type(error).__name__}: {str(error)[:300]}")
    json.dump(answer, out)
    out.close()


if __name__ == "__main__":
    main()
