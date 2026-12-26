"""OpenSpiel: where a game settles once every side has answered the others, each answer checked by a second method."""

import contextlib
from fractions import Fraction as F
import importlib.util
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from formalgen.solver_evidence import Claim
from formalgen.solvers import cards, openspiel

ROOT = Path(__file__).resolve().parents[1]
HAS = importlib.util.find_spec("pyspiel") is not None


@contextlib.contextmanager
def refused_ps(module):
    """ps refused as a sandbox refuses it, for it is set-user-ID: it cannot be started at all."""
    real = module.subprocess.run

    def started(args, **kwargs):
        if args[:1] == ["ps"]:
            raise PermissionError(1, "Operation not permitted", "ps")
        return real(args, **kwargs)
    with patch.object(module.subprocess, "run", started):
        yield


def run(binding, claim_id="question"):
    return openspiel.run(Claim(id=claim_id, statement="What will the others do?", parameters=binding))


_RUNS = {}


def once(binding):
    """The same game is solved once for all the tests that read it."""
    key = json.dumps(binding, sort_keys=True)
    if key not in _RUNS:
        _RUNS[key] = run(binding)
    return _RUNS[key]


def rows(sides, table):
    """A table's pays as rows, from a function of one move for each side."""
    moves = {side: list(names) for side, names in sides.items()}
    return [dict(moves=dict(zip(moves, cell)), pays=dict(zip(moves, table(*cell)))) for cell in product(*moves.values())]


def efg(sides, lines):
    return f'EFG 2 R "game" {{ {" ".join(f"{chr(34)}{side}{chr(34)}" for side in sides)} }} ""\n' + "\n".join(lines) + "\n"


def table(sides, pays):
    """A table for two sides, from {(move, move): (what the first gets, what the second gets)}."""
    (one, first), (two, second) = sides.items()
    return dict(moves={one: first, two: second},
                pays=[dict(moves={one: a, two: b}, pays={one: pays[a, b][0], two: pays[a, b][1]}) for a in first for b in second])


def mine(evidence):
    details = evidence.details
    return details["sides"].index(details["me"])


def shares(evidence, way=0):
    """The exact shares of every move at every information set, as fractions, in one way to settle."""
    sets, row = evidence.details["shows"]["sets"], evidence.details["settles"][way]
    return {(evidence.details["sides"][spec["side"]], spec["label"]): dict(zip(spec["moves"], map(F, shares)))
            for spec, shares in zip(sets, row["fractions"]) if shares is not None}


def best_answers(pay, mixes, side):
    """What each move of one side earns against the others' mixes, worked out here move by move without the engine."""
    sides = list(mixes)
    earned = {}
    for move in mixes[side] if isinstance(mixes[side], dict) else mixes[side]:
        total = F(0)
        others = [list(mixes[k].items()) if k != side else [(move, F(1))] for k in sides]
        for cell in product(*others):
            weight = F(1)
            for _, w in cell:
                weight *= w
            total += weight * pay(dict(zip(sides, (m for m, _ in cell))))[side]
        earned[move] = total
    return earned


CAFES = dict(
    me="me", unit="euros a day", times="days",
    numbers=dict(cost=dict(value=1.1, **{"from": "person"}), walkers={"value": 150, "low": 100, "high": 180, "from": "person"},
                 loyal_me={"value": 90, "from": "person"}, loyal_near={"value": 60, "from": "person"}, loyal_far={"value": 120, "from": "person"}),
    table=dict(moves={side: ["2.40", "2.80", "3.20", "3.60"] for side in ("me", "near", "far")},
               let=dict(low="min(me, near, far)", at_low="(me == low) + (near == low) + (far == low)"),
               pays={side: f"({side} - cost) * (loyal_{side} + walkers * ({side} == low) / at_low)" for side in ("me", "near", "far")}),
    now=dict(me=3.6, near=3.6, far=3.6), move=2.8, claim=[">", "now"])
BLUFF = dict(me="me", unit="thousand euros", numbers=dict(rival_chance={"value": "1/5", "low": 0.1, "high": 0.4, "from": "usual"}),
             game=efg(["agent", "me"], ['c "" 1 "is there a rival" { "rival" rival_chance "none" (1 - rival_chance) } 0',
                                        'p "" 1 1 "has a rival" { "claims" } 0', 'p "" 2 1 "hears the claim" { "raise" "hold" } 0',
                                        't "" 1 "" { 312 18 }', 't "" 2 "" { 310 0 }', 'p "" 1 2 "has no rival" { "claims" "accepts" } 0',
                                        'p "" 2 1 "hears the claim" { "raise" "hold" } 0', 't "" 3 "" { 312 18 }', 't "" 4 "" { 297 33 }',
                                        't "" 5 "" { 300 30 }']))
SCORES = {("natural side", "natural side"): F("0.704"), ("natural side", "other side"): F("0.907"),
          ("other side", "natural side"): F("0.894"), ("other side", "other side"): F("0.640")}
# The cafés as the desk's own agent wrote them in a real turn: moves as numbers, sides in another order, and a range on
# your own regulars that it called hypothetical.
DESK_CAFES = {
    "claim": [">", "now"], "me": "owner", "move": 2.8, "now": {"far": 3.6, "near": 3.6, "owner": 3.6},
    "numbers": {"cost": {"from": "person", "value": 1.1, "note": "Common cost per cup."},
                "far_regulars": {"from": "person", "value": 120}, "near_regulars": {"from": "person", "value": 60},
                "owner_regulars": {"from": "person", "high": 120, "low": 60, "value": 90,
                                   "note": "Your stated count is 90. The two rival counts provide hypothetical sensitivity bounds only."},
                "walkers": {"from": "person", "value": 150}},
    "table": {"let": {"cheapest": "min(owner,min(near,far))",
                      "share": "walkers / ((owner == cheapest) + (near == cheapest) + (far == cheapest))"},
              "moves": {"far": [2.4, 2.8, 3.2, 3.6], "near": [2.4, 2.8, 3.2, 3.6], "owner": [2.4, 2.8, 3.2, 3.6]},
              "pays": {"far": "(far - cost) * (far_regulars + share * (far == cheapest))",
                       "near": "(near - cost) * (near_regulars + share * (near == cheapest))",
                       "owner": "(owner - cost) * (owner_regulars + share * (owner == cheapest))"}},
    "times": "days", "unit": "money per day"}
BATHROOM = dict(  # Written by one of the blind writers, from the guide and the format alone.
    me="me", move="check", unit="points a week", times="weeks",
    numbers=dict(no_time={"value": 0.3, "from": "person"}, clean_cost={"value": 4, "from": "person"}, check_cost={"value": 2, "from": "person"},
                 caught={"value": 9, "low": 6, "high": 12, "from": "person"}, clean_value={"value": 5, "from": "person"},
                 dirty={"value": 5, "from": "person"}),
    game=efg(["me", "flatmate"], ['c "" 1 "does she have time" { "no time" no_time "has time" (1 - no_time) } 0', 't "" 1 "" { 0 0 }',
                                  'p "" 2 1 "has time to clean" { "clean" "skip" } 0', 'p "" 1 1 "hears done" { "check" "trust" } 0',
                                  't "" 2 "" { (clean_value - check_cost) (0 - clean_cost) }', 't "" 3 "" { clean_value (0 - clean_cost) }',
                                  'p "" 1 1 "hears done" { "check" "trust" } 0', 't "" 4 "" { (clean_value - check_cost) (0 - caught) }',
                                  't "" 5 "" { (0 - dirty) 0 }']))
FLU = dict(me="me", unit="days of health", times="winters",
           numbers=dict(base_risk={"value": 0.5, "low": 0.3, "high": 0.6, "from": "usual"}),
           table=dict(moves={side: dict(jab=1, skip=0) for side in ("me", "Ana", "Ben")},
                      pays={side: f"-(1 + 10 * 0.05) if {side} else -10 * (base_risk - 0.2 * ({' + '.join(o for o in ('me', 'Ana', 'Ben') if o != side)}))"
                            for side in ("me", "Ana", "Ben")}))
ENTRY = dict(me="newcomer", unit="million euros a year",
             numbers=dict(war_loss={"value": -2, "low": -4, "high": 1, "from": "person"}),
             game=efg(["newcomer", "incumbent"], ['p "" 1 1 "decides" { "enter" "stay out" } 0',
                                                  'p "" 2 1 "after entry" { "price war" "share the market" } 0',
                                                  't "" 1 "" { war_loss 2 }', 't "" 2 "" { 3 5 }', 't "" 3 "" { 0 10 }']))
def _auction():
    """Two buyers bid for a flat they each value at 300 or 340 thousand, even odds, neither knowing the other's value."""
    lines, number = ['c "" 1 "my value" { "300" 1/2 "340" 1/2 } 0'], 0
    bids = (300, 310, 320)
    for value in (300, 340):
        lines.append('c "" 2 "their value" { "300" 1/2 "340" 1/2 } 0')
        for theirs in (300, 340):
            lines.append(f'p "" 1 {1 + (value == 340)} "I value it at {value}" {{ "bid 300" "bid 310" "bid 320" }} 0')
            for bid in bids:
                lines.append(f'p "" 2 {1 + (theirs == 340)} "they value it at {theirs}" {{ "bid 300" "bid 310" "bid 320" }} 0')
                for other in bids:
                    number += 1
                    pays = (value - bid, 0) if bid > other else (0, theirs - other) if bid < other else (F(value - bid, 2), F(theirs - other, 2))
                    lines.append(f't "" {number} "" {{ {pays[0]} {pays[1]} }}')
    return dict(me="me", unit="thousand euros", game=efg(["me", "other buyer"], lines))


AUCTION = _auction()
KICKS = dict(me="kicker", unit="goals per kick", times="kicks",
             table=dict(moves=dict(kicker=["natural side", "other side"], keeper=["natural side", "other side"]),
                        pays=rows(dict(kicker=["natural side", "other side"], keeper=["natural side", "other side"]),
                                  lambda k, g: (float(SCORES[k, g]), -float(SCORES[k, g])))))


ROUNDED = table(dict(me=["a", "b"], rival=["x", "y"]), {("a", "x"): ("350.0004", 1), ("a", "y"): (2, 0), ("b", "x"): (1, 1), ("b", "y"): (1, 0)})
COL_ZERO = table(dict(me=["T", "B"], col=["L", "R"]), {("T", "L"): (1, 0), ("T", "R"): (0, 0), ("B", "L"): (0, 0), ("B", "R"): (1, 0)})
# You want to match and col to differ, and a match on T pays you 25,000,000.1: col plays L one time in 250,000,001.1.
RARE = dict(me="me", table=table(dict(me=["T", "B"], col=["L", "R"]),
                                 {("T", "L"): ("25000000.1", 0), ("T", "R"): (0, 1), ("B", "L"): (0, 1), ("B", "R"): (1, 0)}))


@unittest.skipUnless(HAS, "OpenSpiel is not installed")
class WorkedQuestions(unittest.TestCase):
    """Each question from a different field, each answer held against a second method that does not use the engine."""

    @classmethod
    def setUpClass(cls):
        cls.cafes, cls.bluff, cls.kicks = once(CAFES), once(BLUFF), once(KICKS)

    def test_the_cafes_as_the_desk_agent_wrote_them_settle_in_the_same_place(self):
        evidence = once(DESK_CAFES)
        says = evidence.details["says"]
        # Three sides: counting goes through every way in which at most two mix, not every way, so the claim stays undecided.
        self.assertEqual(evidence.status, "inconclusive")
        for part in ("Moving to 2.8 earns 58 money per day more while the others stay where they are",
                     "to 2.8 they answer far 3.6 and near 2.4, and you get 153 money per day",
                     "You get 225 money per day, against 350 money per day now",
                     "In every way found, you do not end up above what you get now. As counting did not go through every way to settle, "
                     "this counts as undecided.",
                     "With owner regulars at 60 you get 175.5 money per day; at 120 it can settle in 2 ways, each paying you 300 money per day. "
                     "At both 60 and 120, where moves pay the same, counting could not check every mix, so there may be more ways to settle."):
            self.assertIn(part, says)
        # The same place as the cafés written here: the sides come in another order, the shares are the same.
        same = {side: shares(self.cafes)[(side, side)] for side in ("me", "near", "far")}
        theirs = {side: shares(evidence)[(side, side)] for side in ("owner", "near", "far")}
        self.assertEqual([list(theirs[side].values()) for side in ("owner", "near", "far")],
                         [list(same[side].values()) for side in ("me", "near", "far")])

    def test_three_cafes_cutting_earns_until_they_answer_and_then_no_price_rests(self):
        evidence, says = self.cafes, self.cafes.details["says"]
        prices = dict(zip(["2.40", "2.80", "3.20", "3.60"], map(F, ["2.4", "2.8", "3.2", "3.6"])))
        loyal = dict(me=90, near=60, far=120)

        def pay(cell):
            low = min(prices[move] for move in cell.values())
            at = sum(prices[move] == low for move in cell.values())
            return {side: (prices[move] - F("1.1")) * (loyal[side] + F(150) * (prices[move] == low) / at) for side, move in cell.items()}
        now, moved = pay(dict(me="3.60", near="3.60", far="3.60")), pay(dict(me="2.80", near="3.60", far="3.60"))
        self.assertEqual((now["me"], moved["me"] - now["me"]), (350, 58))
        self.assertIn("Moving to 2.80 earns 58 euros a day more while the others stay where they are", says)
        # Moves answer each other one at a time, the others first, each keeping its price when no other pays more.
        cell, seen, side, quiet = dict(me="2.80", near="3.60", far="3.60"), set(), 1, 0
        order = ["me", "near", "far"]
        while (key := (tuple(cell.values()), side)) not in seen and quiet < 3:
            seen.add(key)
            who = order[side]
            earned = {price: pay(cell | {who: price})[who] for price in prices}
            changes = earned[cell[who]] < max(earned.values())
            cell[who], quiet = (max(earned, key=earned.get), 0) if changes else (cell[who], quiet + 1)
            side = (side + 1) % 3
        self.assertLess(quiet, 3)  # The same prices came round again before a whole round passed without a change.
        self.assertIn("the moves never come to rest", says)
        # The place it settles, checked here: every price in use earns the most, and the same, against the others' mixes.
        place = {side: shares(evidence)[(side, side)] for side in order}
        self.assertEqual(place, dict(me={"2.40": F(112, 145), "2.80": 0, "3.20": 0, "3.60": F(33, 145)},
                                     near={"2.40": F(58, 65), "2.80": 0, "3.20": F(7, 65), "3.60": 0},
                                     far={"2.40": 0, "2.80": 0, "3.20": 0, "3.60": 1}))
        mixes = {side: {move: share for move, share in place[side].items() if share} for side in order}
        for side in order:
            earned = best_answers(pay, mixes | {side: dict.fromkeys(prices, F(1))}, side)
            used = [earned[move] for move in mixes[side]]
            self.assertEqual(max(earned.values()), max(used))
            self.assertEqual(len(set(used)), 1)
        self.assertEqual(best_answers(pay, mixes, "me")["2.40"], 225)
        self.assertIn("you: 2.40 on 77% of days, otherwise 3.60", says)
        self.assertIn("You get 225 euros a day, against 350 euros a day now", says)
        # Counting went through every way in which at most two of the three mix, and learning looked for the rest: in every way
        # found you get less than now, but a way in which all three mix could still pay more, so it stays undecided.
        self.assertIn("In every way found, you do not end up above what you get now. As counting did not go through every way to "
                      "settle, this counts as undecided.", says)
        self.assertEqual(evidence.status, "inconclusive")
        # No combination of prices is one that every café keeps.
        self.assertFalse([cell for cell in product(prices, repeat=3) if all(
            pay(dict(zip(order, cell)))[side] >= max(pay(dict(zip(order, cell)) | {side: p})[side] for p in prices) for side in order)])
        self.assertIn("No set of moves is one that every side would keep", says)

    def test_the_buyer_who_may_be_bluffing_raises_one_time_in_five(self):
        # Algebra: the agent without a rival claims only if raising and holding leave it nothing to choose between.
        raise_ = (F(300) - 297) / (F(312) - 297)
        # And I raise only if a claim is as likely to be a bluff as it needs to be: 18 = 33 * bluffs / (rival + bluffs).
        bluff = F(18) * F(1, 5) / (F(4, 5) * (33 - 18))
        self.assertEqual((raise_, bluff), (F(1, 5), F(3, 10)))
        place = shares(self.bluff)
        self.assertEqual(place[("me", "hears the claim")], {"raise": raise_, "hold": 1 - raise_})
        self.assertEqual(place[("agent", "has no rival")], {"claims": bluff, "accepts": 1 - bluff})
        gets = F(1, 5) * raise_ * 18 + F(4, 5) * (bluff * (raise_ * 18 + (1 - raise_) * 33) + (1 - bluff) * 30)
        self.assertEqual(self.bluff.details["settles"][0]["gets"][mine(self.bluff)], float(gets))
        self.assertIn("raise 20% of those times", self.bluff.details["says"])
        # The study's own runs: with a rival 10% or 40% of the time the agent bluffs 13% or 80%, and I still raise 20%.
        room = self.bluff.details["room"]
        self.assertEqual(room["ends"]["rival_chance"], dict(low=[27.36], high=[19.44]))
        self.assertIn("Your own way to play stays the same", self.bluff.details["says"])

    def test_penalty_kicks_from_twelve_thousand_real_kicks(self):
        a, b, c, d = SCORES.values()
        kicker, keeper = (d - c) / (a - b - c + d), (d - b) / (a - b - c + d)
        place = shares(self.kicks)
        self.assertEqual(place[("kicker", "kicker")]["natural side"], kicker)
        self.assertEqual(place[("keeper", "keeper")]["natural side"], keeper)
        self.assertEqual((round(float(kicker), 3), round(float(keeper), 3)), (0.556, 0.584))
        # Tuyls and others, Game Plan (arXiv 2011.09192), tables 2b and 2d: real kickers 52.5% and keepers 61.5%; the
        # paper's own equilibrium 56.9% and 59.2%. Careful play is within four points of what players did.
        self.assertLess(abs(float(kicker) - 0.525), 0.04)
        self.assertLess(abs(float(keeper) - 0.615), 0.04)
        says = self.kicks.details["says"]
        self.assertIn("you: natural side on 56% of kicks, otherwise other side; keeper: natural side on 58% of kicks", says)
        self.assertIn("What one side gains the other loses", says)
        # Against a keeper who dives to the natural side 57% of the time, as a stranger said, one side is simply best.
        fixed = run(KICKS | dict(assume=dict(keeper={"natural side": 0.57, "other side": 0.43})))
        self.assertEqual(shares(fixed)[("kicker", "kicker")], {"natural side": 1, "other side": 0})
        self.assertIn("keeper plays natural side 57% and other side 43%. Against that, natural side is best for you. You get 0.7913 goals "
                      "per kick.", fixed.details["says"])
        self.assertAlmostEqual(fixed.details["settles"][0]["gets"][0], float(F("0.57") * a + F("0.43") * b), places=6)

    def test_fare_dodging_checks_one_passenger_in_twenty(self):
        fare = dict(me="company", unit="euros a passenger", times="trips",
                    numbers=dict(fare={"value": 3, "from": "person"}, fine={"value": 60, "low": 40, "high": 100, "from": "person"},
                                 cost={"value": 0.5, "low": 0.2, "high": 1, "from": "usual"}),
                    table=dict(moves=dict(passenger=["pay", "dodge"], company=["check", "no check"]),
                               pays=[dict(moves=dict(passenger="pay", company="check"), pays=dict(passenger="-fare", company="fare - cost")),
                                     dict(moves=dict(passenger="pay", company="no check"), pays=dict(passenger="-fare", company="fare")),
                                     dict(moves=dict(passenger="dodge", company="check"), pays=dict(passenger="-fine", company="fine - cost")),
                                     dict(moves=dict(passenger="dodge", company="no check"), pays=dict(passenger=0, company=0))]))
        evidence = run(fare)
        place = shares(evidence)
        # The passenger is indifferent when checks times the fine equal the fare; the company when dodgers times the fine pay for checks.
        self.assertEqual(place[("company", "company")]["check"], F(3, 60))
        self.assertEqual(place[("passenger", "passenger")]["dodge"], F("0.5") / 60)
        self.assertEqual(evidence.details["settles"][0]["gets"][1], float(3 * (1 - F("0.5") / 60)))
        self.assertIn("check on 5% of trips", evidence.details["says"])

    def test_three_flatmates_and_a_flu_jab_settle_several_ways(self):
        risk = {0: F("0.5"), 1: F("0.3"), 2: F("0.1")}

        def pay(cell):
            jabbed = sum(move == "jab" for move in cell.values())
            return {side: -(1 + 10 * F("0.05")) if move == "jab" else -10 * risk[jabbed] for side, move in cell.items()}
        evidence = once(FLU)
        order = ["me", "Ana", "Ben"]
        pure = [cell for cell in product(["jab", "skip"], repeat=3) if all(
            pay(dict(zip(order, cell)))[side] >= pay(dict(zip(order, cell)) | {side: other})[side]
            for side in order for other in ("jab", "skip"))]
        self.assertEqual(sorted(pure), sorted([("jab", "jab", "skip"), ("jab", "skip", "jab"), ("skip", "jab", "jab")]))
        # One jabs for sure and the other two jab 3 times in 4: then each of the two gains nothing by changing.
        self.assertEqual(F("1.5"), 1 * F(3, 4) + 3 * F(1, 4))
        found = {tuple(F(x) for x in (r[0][0], r[1][0], r[2][0])) for r in (row["fractions"] for row in evidence.details["settles"] if row["exact"])}
        self.assertLessEqual({(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, F(3, 4), F(3, 4)), (F(3, 4), 1, F(3, 4)), (F(3, 4), F(3, 4), 1)}, found)
        self.assertIn("It can settle in 6 ways, and these numbers alone do not say which", evidence.details["says"])
        self.assertIn("ways in which all three mix were looked for by learning alone", evidence.details["says"])

    def test_who_hosts_the_holidays_resists_one_answer(self):
        standoff = dict(me="me", unit="points",
                        table=dict(moves=dict(me=["hold out", "give in"], sister=["hold out", "give in"]),
                                   pays=rows(dict(me=["hold out", "give in"], sister=["hold out", "give in"]),
                                             lambda a, b: {("hold out", "hold out"): (-5, -5), ("hold out", "give in"): (3, 0),
                                                           ("give in", "hold out"): (0, 3), ("give in", "give in"): (1, 1)}[a, b])))
        evidence = run(standoff)
        hold = F(3 - 1, 3 - 1 + 0 + 5)  # -5h + 3(1 - h) = 1 - h
        self.assertEqual(hold, F(2, 7))
        gets = sorted(F(row["gets_exact"][0]) for row in evidence.details["settles"])
        self.assertEqual(gets, [0, F(5, 7), 3])
        self.assertIn("It can settle in 3 ways, and these numbers alone do not say which", evidence.details["says"])

    def test_which_film_tonight_resists_one_answer(self):
        film = dict(me="me", unit="points of enjoyment",
                    table=dict(moves=dict(me=["thriller", "comedy"], friend=["thriller", "comedy"]),
                               pays=rows(dict(me=["thriller", "comedy"], friend=["thriller", "comedy"]),
                                         lambda a, b: (3, 2) if a == b == "thriller" else (2, 3) if a == b == "comedy" else (0, 0))))
        evidence = run(film)
        ways = [{key: value["thriller"] for key, value in shares(evidence, i).items()} for i in range(3)]
        self.assertIn({("me", "me"): F(3, 5), ("friend", "friend"): F(2, 5)}, ways)
        self.assertEqual(sorted(row["gets"][0] for row in evidence.details["settles"]), [1.2, 2, 3])

    def test_take_it_or_leave_it_resists_what_careful_players_do(self):
        lines = ['p "" 1 1 "offers" { "1 euro" "2 euros" "3 euros" "4 euros" "5 euros" } 0']
        for offer in range(1, 6):
            lines += [f'p "" 2 {offer} "offered {offer}" {{ "accept" "reject" }} 0', f't "" {2 * offer - 1} "" {{ {10 - offer} {offer} }}',
                      f't "" {2 * offer} "" {{ 0 0 }}']
        evidence = run(dict(me="proposer", unit="euros", game=efg(["proposer", "responder"], lines)))
        says = evidence.details["says"]
        # Working back from the endings: any offer is better than nothing to the responder, so the least is offered.
        self.assertIn("(1) you: always 1 euro; responder: (offered 1) accept, and you get 9 euros", says)
        self.assertIn("Only way (1) holds without such a threat", says)
        self.assertIn('Ways (2), (3), (4) and (5) rest on threats that would not be carried out. In way (2), once at "offered 1", '
                      "accept pays responder more than reject", says)
        # Oosterbeek, Sloof and van de Kuilen (2004), 75 results: people offer 40% of the pie on average and 16% of offers are
        # refused. Careful players offer a tenth: the topic resists, and the answer says what it takes for granted.
        holds = next(row for row in evidence.details["shows"]["places"] if not row["threats"])
        offered = (holds["play"][0].index(1.0) + 1) / 10
        self.assertEqual(offered, 0.1)
        self.assertGreater(0.40 - offered, 0.25)
        self.assertIn("every side plays well", says)

    def test_entering_a_market_rests_on_a_threat_the_firm_would_not_carry_out(self):
        evidence = once(ENTRY)
        says = evidence.details["says"]
        self.assertIn("(1) you: always enter; incumbent: always share the market, and you get 3", says)
        self.assertIn("(2) you: always stay out, and you get 0", says)
        self.assertIn('Way (2) rests on a threat that incumbent would not carry out: once at "after entry", share the market pays it more', says)
        self.assertIn("to stay out it answers nothing, as it never gets to move", says)
        # Staying out is right only if a war follows at least 3 times in 5: -2w + 3(1 - w) <= 0.
        wars = sorted(F(row["fractions"][1][0]) for row in evidence.details["settles"] if F(row["fractions"][0][1]) == 1)
        self.assertEqual(wars, [F(3, 5), 1])

    def test_one_guard_for_three_pumping_stations(self):
        values = dict(A=10, B=6, C=4)
        patrol = dict(me="utility", unit="thousand euros", times="nights",
                      table=dict(moves=dict(utility={"guard A": 1, "guard B": 2, "guard C": 3}, vandal={"hit A": 1, "hit B": 2, "hit C": 3}),
                                 let=dict(damage="0 if utility == vandal else (10 if vandal == 1 else 6 if vandal == 2 else 4)"),
                                 pays=dict(utility="-damage", vandal="damage")))
        evidence = run(patrol)
        loss = F(2) / sum(F(1, v) for v in values.values())  # Every station the vandal might hit leaves it the same: v(1 - g) = loss.
        place = shares(evidence)
        self.assertEqual(place[("utility", "utility")], {f"guard {k}": 1 - loss / v for k, v in values.items()})
        self.assertEqual(place[("vandal", "vandal")], {f"hit {k}": F(1, v) / sum(F(1, w) for w in values.values()) for k, v in values.items()})
        self.assertEqual(F(evidence.details["settles"][0]["gets_exact"][0]), -loss)

    def test_splitting_the_bill_makes_the_dear_dish_best_for_everyone(self):
        bill = dict(me="me", unit="euros of enjoyment",
                    table=dict(moves={side: {"cheap dish": 0, "dear dish": 1} for side in ("me", "Kai", "Lea")},
                               let=dict(share="(30 + (me + Kai + Lea) * 10) / 3"),
                               pays={side: f"(18 if {side} else 12) - share" for side in ("me", "Kai", "Lea")}))
        evidence = run(bill)
        self.assertGreater(F(18) - 12 - F(10, 3), 0)  # The dear dish adds 6 of enjoyment and only a third of 10 to my bill.
        self.assertEqual(evidence.details["settles"][0]["gets"], [-2, -2, -2])
        self.assertIn("Dear dish is best for you whatever the others do, and each of the others also has a move", evidence.details["says"])

    def test_sealed_bids_for_a_flat_settle_at_310_or_320(self):
        bids = (300, 310, 320)
        evidence = once(AUCTION)

        def high(rival):
            """What I get with a value of 340 for each bid, when the other bids 300 if low and `rival` if high."""
            def against(bid, other, value=340):
                return value - bid if bid > other else 0 if bid < other else F(value - bid, 2)
            return {bid: F(1, 2) * against(bid, 300) + F(1, 2) * against(bid, rival) for bid in bids}
        self.assertEqual(max(high(310), key=high(310).get), 310)
        self.assertEqual(high(320)[310], high(320)[320])  # Against 320, bidding 310 or 320 is the same: both settle.
        gets = sorted(row["gets"][0] for row in evidence.details["settles"])
        self.assertEqual(gets, [float(F(1, 2) * high(320)[320]), float(F(1, 2) * high(310)[310])])
        self.assertIn("there may be more ways to settle", evidence.details["says"])

    def test_the_flatmate_who_says_she_has_cleaned(self):
        """The study's blind question, as one blind writer put it: I check 4 times in 9, she skips 1 time in 5."""
        evidence = run(BATHROOM)
        place = shares(evidence)
        self.assertEqual(place[("me", "hears done")]["check"], F(4, 9))   # She gains nothing by skipping: -4 = -9c.
        self.assertEqual(place[("flatmate", "has time to clean")]["skip"], F(1, 5))  # I gain nothing by checking: 3 = 5 - 10s.


@unittest.skipUnless(HAS, "OpenSpiel is not installed")
class RepeatsAndShows(unittest.TestCase):
    def test_the_same_game_gives_the_same_evidence_in_this_process_and_a_fresh_one(self):
        first = json.dumps(once(BLUFF).details, sort_keys=True)
        self.assertEqual(json.dumps(run(BLUFF).details, sort_keys=True), first)
        code = ("import json, sys; from formalgen.solver_evidence import Claim; from formalgen.solvers import openspiel; "
                "print(json.dumps(openspiel.run(Claim(id='question', statement='What will the others do?', "
                "parameters=json.loads(sys.stdin.read()))).details, sort_keys=True))")
        env = dict(os.environ, PYTHONHASHSEED="12345")
        fresh = subprocess.run([sys.executable, "-c", code], input=json.dumps(BLUFF), capture_output=True, text=True, cwd=ROOT, env=env)
        self.assertEqual(fresh.stdout.strip(), first, fresh.stderr[-500:])

    def test_the_same_claim_reads_the_same_on_every_computer(self):
        # These sentences were written on an arm64 Mac, and CI writes them again on Linux x86_64. Every number in them is
        # counted exactly; learning, whose last digits may differ from one computer to another, only says whether it agrees.
        self.assertEqual(once(BLUFF).details["says"], (
            "If agent sees your move before answering: to raise it answers (has no rival) claims, and you get 18 thousand euros; to hold "
            "it answers (has no rival) accepts, and you get 24 thousand euros. No set of moves is one that every side would keep, so it "
            "settles only if they mix. Where it settles: you: (hears the claim) raise 20% of those times, otherwise hold; agent: (has no "
            "rival) claims 30% of those times, otherwise accepts. You get 24.72 thousand euros. Nobody can gain by changing alone; "
            "counting checked it exactly and learning agrees. Counting went through every mix of moves the two could make, so there is no "
            "other way to settle. With rival chance at 0.1 you get 27.36 thousand euros; at 0.4 you get 19.44 thousand euros. Your own "
            "way to play stays the same. " + openspiel.RISK))
        self.assertEqual(once(KICKS).details["says"], (
            "If keeper sees your move before answering: to natural side it answers natural side, and you get 0.704 goals per kick; to "
            "other side it answers other side, and you get 0.64 goals per kick. No set of moves is one that every side would keep, so it "
            "settles only if they mix. Where it settles: you: natural side on 56% of kicks, otherwise other side; keeper: natural side on "
            "58% of kicks, otherwise other side. You get 0.7884 goals per kick. Nobody can gain by changing alone; counting checked it "
            "exactly and learning agrees. Counting went through every mix of moves the two could make, so there is no other way to "
            "settle. What one side gains the other loses, so every way to settle gives each side the same. " + openspiel.RISK))

    def test_every_number_in_the_evidence_is_counted_or_rounded_before_it_enters(self):
        def floats(value):
            if isinstance(value, float):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from floats(item)
            elif isinstance(value, list):
                for item in value:
                    yield from floats(item)
        for binding in (CAFES, BLUFF, FLU, KICKS, AUCTION, ENTRY, RARE):
            evidence = once(binding)
            with self.subTest(says=evidence.details["says"][:60]):
                long = [x for x in floats(evidence.details) if float(f"{x:.6g}") != x]
                self.assertEqual(long, [])
                # Where counting answered, learning's own numbers stay out: what is left to gain is counted too.
                self.assertNotIn("learned", evidence.details["shows"])
                self.assertEqual(evidence.details["gains"], [max(row["gains"][k] for row in evidence.details["settles"])
                                                             for k in range(len(evidence.details["sides"]))])

    def test_what_the_page_needs_is_worked_out_and_small(self):
        evidence = once(CAFES)
        shows = evidence.details["shows"]
        self.assertLessEqual(len(json.dumps(shows, allow_nan=False)), 256_000)
        self.assertEqual(shows["sides"], ["me", "near", "far"])
        turns = {row["plan"]: row for row in shows["turns"]}
        self.assertFalse(turns[1]["settles"])
        self.assertTrue(all(len(row["places"]) >= 1 for row in shows["answers"]))
        self.assertEqual(shows["now"][0], 350)
        self.assertIn("clingo", shows["risk"])

    def test_a_rerun_needs_only_what_came_back(self):
        evidence = once(BLUFF)
        again = run(evidence.details["binding"] | dict(numbers=dict(rival_chance={"value": 0.4, "from": "usual"})))
        self.assertEqual(again.details["settles"][0]["gets"][1], evidence.details["room"]["ends"]["rival_chance"]["high"][0])


def clauses(details):
    """What the desk's sentence says to each plan of yours, said of that plan alone, as the form says it: the form leaves out
    the figure in "only rarely, as it gets to move about once in N"."""
    shows = details["shows"]
    reader = openspiel._Reader(dict(me=shows["me"], unit=shows["unit"], times=shows["times"]), dict(sides=shows["sides"], sets=shows["sets"]))
    reader.plans = shows["plans"][shows["me"]]
    with patch.object(openspiel, "_once", lambda power, times=None: "\0"):
        said = {row["plan"]: openspiel._answers_said(reader, [row]) for row in shows.get("answers", [])}
    return {plan: text.replace(", as it gets to move \0", "").replace(", as they get to move \0", "") for plan, text in said.items()}


def form(checks):
    """The living form, driven by tests/openspiel_form.mjs over these checks, each with the desk's words to each plan."""
    for check in checks.values():
        check["clauses"] = clauses(check["details"])
    return subprocess.run([shutil.which("node"), str(ROOT / "tests/openspiel_form.mjs")], input=json.dumps(checks),
                          capture_output=True, text=True, timeout=120)


@unittest.skipUnless(HAS and shutil.which("node"), "OpenSpiel or node is not installed")
class LivingForm(unittest.TestCase):
    def test_the_form_only_looks_up_and_replays_what_the_solver_returned(self):
        checks = {name: dict(solver=e.solver, claim_id=e.claim_id, kind=e.kind, status=e.status, details=e.details)
                  for name, e in (("cafes", once(CAFES)), ("bluff", once(BLUFF)), ("entry", once(ENTRY)), ("flu", once(FLU)),
                                  ("kicks", once(KICKS)), ("auction", once(AUCTION)), ("rare", once(RARE)),
                                  ("stopping", once(STOPPING)), ("storm", once(STORM)), ("left", once(LEFT)),
                                  ("dispute", once(dispute())), ("segment", once(segment())), ("often and rare", once(OFTEN_AND_RARE)))}
        done = form(checks)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.strip(), "ok 13")

    def test_the_form_writes_numbers_and_shares_as_the_sentence_does(self):
        # The fourth review: the form wrote 2.5e-17 as 0.000000000000000025, and a tie in the fifth digit, as 1.0625 or 12345,
        # away from 0 where the sentence takes it to the even digit; 12.5% as 13% where the sentence says 12%.
        rng = random.Random(7)
        values = [0.0, -0.0, 1.0625, 12345.0, 2.5e-17, -2.5e-17, 1e-5, 1e-4, 0.00012345, 999999999999.0, 1e12, 1.2345e15, 9.9995,
                  99995.0, 1e-300, 5e-324, 1e300, 27360.0, 0.7884, -1234.5, 1 / 3]
        values += [rng.uniform(-10, 10) * 10.0 ** rng.randint(-25, 18) for _ in range(2000)]
        values += [float(rng.randint(1000, 9999) * 10 + 5) * 2.0 ** rng.randint(-12, 12) for _ in range(1000)]
        shares = [i / 1000 for i in range(1001)] + [i / 200 for i in range(201)] + [rng.random() for _ in range(1000)]
        script = (f"import {{number, percent}} from {json.dumps((ROOT / 'milfoil/web/solvers/openspiel.js').as_uri())};"
                  "let t = ''; process.stdin.on('data', d => t += d).on('end', () => { const [v, s] = JSON.parse(t);"
                  "console.log(JSON.stringify([v.map(number), s.map(percent)])); });")
        done = subprocess.run([shutil.which("node"), "--input-type=module", "-e", script], input=json.dumps([values, shares]),
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        numbers, percents = json.loads(done.stdout)
        self.assertEqual([(v, n) for v, n in zip(values, numbers) if n != openspiel._show(v)], [])
        self.assertEqual([(s, p) for s, p in zip(shares, percents) if p != openspiel._percent(s)], [])
        self.assertEqual(numbers[:3] + numbers[4:5], ["0", "0", "1.062", "2.5e-17"])
        self.assertEqual(numbers[3], "12,340")

    def test_the_form_says_where_counting_stopped_with_no_answer_and_names_places_as_the_sentence_does(self):
        # The fourth review, deep_12_34: to m6 to m11 counting stopped before it found an answer, and the desk lists no answers
        # for twelve plans, but the form said only "To m6 no answer was found in which they settle." It also named a place
        # the sentence leaves unnamed, "c (r21) x" against "c x", wrote "There may be more." where the sentence says "(counting
        # stopped early)", and named a plan of several moves its own way.
        evidence = once(CAFES)
        check = dict(solver=evidence.solver, claim_id=evidence.claim_id, kind=evidence.kind, status=evidence.status,
                     details=json.loads(json.dumps(evidence.details)))
        answers = check["details"]["shows"]["answers"]
        self.assertGreater(len(answers), 1)
        answers[-1] |= dict(places=[], cut=True, every=False)
        stopped = clauses(check["details"])[answers[-1]["plan"]]
        self.assertTrue(stopped.endswith(" no answer was found in which they settle (counting stopped early)."), stopped)
        done = form({"cut short": check})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.strip(), "ok 1")


class Binding(unittest.TestCase):
    """Everything is checked before anything runs, and each mistake says how to put it right."""

    def setUp(self):
        self.enterContext(patch.object(openspiel, "_isolated", side_effect=AssertionError("ran")))

    def refused(self, binding, words):
        evidence = run(binding)
        self.assertEqual(evidence.status, "error", evidence.details)
        self.assertRegex(evidence.details["error"], words)

    def game(self, *lines, sides=("me", "rival"), **more):
        return dict(me="me", game=efg(list(sides), list(lines)), **more)

    def test_mistakes_openspiel_itself_lets_through_are_refused(self):
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }',
                               'p "" 2 1 "b" { "l" "r" "m" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }', 't "" 5 "" { 0 0 }'),
                     "information set 1 offers l, r on line 3 but l, r, m here")
        self.refused(self.game('p "" 3 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }'), "a number from 1 to 2")
        self.refused(self.game('p "" 1 1 "first" { "x" "y" } 0', 'p "" 1 2 "later" { "l" "r" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }',
                               'p "" 1 2 "later" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }'), "remembers its own moves")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 1 "" { 0 1 }'), "ending 1 already has other numbers")

    def test_mistakes_in_the_tree_are_explained(self):
        def luck(chances):
            return self.game(f'c "" 1 "luck" {{ "h" {chances[0]} "t" {chances[1]} }} 0', 'p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }',
                             't "" 2 "" { 0 1 }', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }')
        self.refused(luck(("1/2", "1/3")), "add up to exactly 1")
        self.refused(luck(("3/2", "-1/2")), "0 or more")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }'), "ends where")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }', 't "" 3 "" { 0 1 }'), "already complete")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 }', 't "" 2 "" { 0 1 }'), "give 2 numbers")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 5', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }'), "write 0 after the moves")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }'), "rival never has a choice")
        self.refused(dict(me="me", game='EFG 3 R "x" { "me" "rival" } ""\n'), "Start the game with EFG 2 R")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }', sides=("me",)), "2 to 6 different sides")

    def test_formulas_are_read_never_run(self):
        table = dict(moves=dict(me=[1, 2], rival=[1, 2]), pays=dict(me="me", rival="rival"))
        for formula, words in (("open('x').read()", "not available"), ("__import__('os')", "not available"), ("me.real", "not available"),
                               ("(lambda: 1)()", "not available"), ("[1][0]", "not available"), ("2 ** me", "whole number from 0 to 12"),
                               ("me +", "cannot be read"), ("secret", "uses secret")):
            with self.subTest(formula=formula):
                self.refused(dict(me="me", table=table | dict(pays=dict(me=formula, rival="rival"))), words)
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 1 "" { (open("x")) 0 }', 't "" 2 "" { 0 1 }',
                               'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }'), "not available|cannot be read|quotes")

    def test_mistakes_in_a_table_are_explained(self):
        moves = dict(me=["a", "b"], rival=["a", "b"])
        self.refused(dict(me="me", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1))[:3])), "leaves out 1 of the 4 combinations")
        self.refused(dict(me="me", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1)) * 2)), "repeats the combination")
        self.refused(dict(me="me", table=dict(moves=moves, pays=dict(me="1", rival="1"))), "Map each name to a number")
        self.refused(dict(me="me", table=dict(moves=dict(me=["a"] * 2, rival=["a", "b"]), pays=[])), "names a move twice")
        self.refused(dict(me="me", table=dict(moves={f"s{k}": list(range(12)) for k in range(4)}, pays=[])), "more than 4,096")
        self.refused(dict(me="them", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1)))), "me must name the side")

    def test_no_side_but_the_askers_is_named_you_me_or_i(self):
        # The sentence calls the side whose question it is you, so another side named you, in any case, would read as the asker:
        # "(1) you: always m0; you: always y2". So would one named me or I: "If me sees your move before answering". Each is
        # refused, and told why.
        lines = ('p "" 1 1 "a" { "x" "y" } 0', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }',
                 'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }')
        # A side's name is held without the spaces around it, and named so, in a game and in a table, its rows too.
        for name in ("you", "You", "YOU", " you ", "me", "Me", "ME", " me ", "I", "i", " I "):
            with self.subTest(name=name):
                words = (f'^Name the side "{name.strip()}" something other than "you", "me" or "I": the sentence calls the asker '
                         f'you, and any of these would read as the asker$')
                self.refused(dict(me="keeper", game=efg(["keeper", name], list(lines))), words)
                self.refused(dict(me="keeper", game=efg([name, "keeper"], list(lines))), words)
                moves = {"keeper": ["a", "b"], name: ["c", "d"]}
                self.refused(dict(me="keeper", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1)))), words)
        # The asker may be named any of them, and a name that only starts like one is another side's own.
        for sides in (("you", "rival"), ("You", "rival"), ("me", "rival"), ("I", "rival"), ("me", "your"), ("me", "youth"),
                      ("you", "mine"), ("you", "Ivy")):
            with self.subTest(sides=sides):
                spec = openspiel.binding(dict(me=sides[0], game=efg(list(sides), list(lines))))
                self.assertEqual((spec["game"]["sides"], spec["me"]), (list(sides), 0))

    def test_a_tables_rows_name_its_sides_as_its_moves_do(self):
        # The sixth review: a table whose sides were written with spaces around them, " rival ", was refused with
        # "table.pays[0] needs a move and a number for each of me, rival", although every row had one. Its moves named the
        # sides without the spaces, its rows with them. A side is now named the same wherever it is written.
        plain, spaced = {"me": ["a", "b"], "rival": ["c", "d"]}, {" me ": ["a", "b"], " rival ": ["c", "d"]}
        for moves, keyed in ((spaced, spaced), (spaced, plain), (plain, spaced), ({"me": ["a", "b"], " rival": ["c", "d"]}, plain)):
            with self.subTest(moves=list(moves), rows=list(keyed)):
                spec = openspiel.binding(dict(me="me", table=dict(moves=moves, pays=rows(keyed, lambda x, y: (int(x == "a"), int(y == "d"))))))
                self.assertEqual(spec["game"]["sides"], ["me", "rival"])
                self.assertEqual(spec["game"], openspiel.binding(dict(me="me", table=dict(moves=plain, pays=rows(
                    plain, lambda x, y: (int(x == "a"), int(y == "d"))))))["game"])
        # Its formulas too, one for each side.
        numbered = {" me ": {"a": 1, "b": 2}, " rival ": {"c": 1, "d": 2}}
        for pays in ({" me ": "me - rival", " rival ": "rival"}, {"me": "me - rival", "rival": "rival"}):
            with self.subTest(pays=list(pays)):
                spec = openspiel.binding(dict(me="me", table=dict(moves=numbered, pays=pays)))
                self.assertEqual(spec["game"]["sides"], ["me", "rival"])
        # A row that names a side twice, with and without the spaces, is refused, and so is a side that is not the table's.
        twice = rows(plain, lambda x, y: (1, 1))
        twice[0]["moves"][" rival "] = "c"
        self.refused(dict(me="me", table=dict(moves=plain, pays=twice)), r"^table\.pays\[0\]\.moves names rival twice$")
        twice = rows(plain, lambda x, y: (1, 1))
        twice[1]["pays"]["rival "] = 1
        self.refused(dict(me="me", table=dict(moves=plain, pays=twice)), r"^table\.pays\[1\]\.pays names rival twice$")
        self.refused(dict(me="me", table=dict(moves=numbered, pays={"me": "1", "rival": "1", " rival": "2"})),
                     r"^table\.pays names rival twice$")
        other = rows(plain, lambda x, y: (1, 1))
        other[2]["moves"]["keeper"] = other[2]["moves"].pop("rival")
        self.refused(dict(me="me", table=dict(moves=plain, pays=other)), r"^table\.pays\[2\] needs a move and a number for each of me, rival")

    def test_mistakes_in_numbers_claims_and_extras_are_explained(self):
        moves = dict(me=[1, 2], rival=[1, 2])
        table = dict(moves=moves, pays=dict(me="me * k", rival="rival"))
        self.refused(dict(me="me", table=table, numbers=dict(k=dict(value=1))), "needs value and from")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "guess"})), "person, source or usual")
        # A blind writer once put its remark in from; it is told where a remark goes, and a remark there is kept.
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person; low and high my guess"})),
                     "put a remark in note")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person", "note": 5})), "a remark of up to 300")
        spec = openspiel.binding(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person", "note": "her guess"})))
        self.assertEqual(spec["numbers"]["k"]["note"], "her guess")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "low": 2, "high": 3, "from": "person"})), "low, value and high")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), weights=1), "not weights")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), claim=[">", "now"]), "needs now")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), claim=["about", 1]), "Write the claim")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), assume=dict(me={"1": 1, "2": 0})),
                     "how the others play")
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), assume=dict(rival={"1": 0.5, "2": 0.6})),
                     "add up to exactly 1")
        self.refused(BLUFF | dict(now=dict(agent="claims", me="raise")), "where every side moves once")
        self.refused(dict(game="x", table={}), "either as Gambit's text")


class TheCard(unittest.TestCase):
    def test_the_card_is_what_the_desk_and_the_agent_learn_it_by(self):
        one = cards()["openspiel"]
        self.assertEqual((one.kind, one.order, one.library, one.hosted, one.packages), ("strategy", 80, "OpenSpiel", False, ("open_spiel",)))
        self.assertIs(one.run, openspiel.run)
        self.assertEqual((one.asks, one.binding, one.guide), ("What will the others do?", openspiel.FORMAT, openspiel.GUIDE))

    def test_without_the_library_the_cards_load_and_it_says_so(self):
        code = ("import json, sys\n"
                "sys.modules['pyspiel'] = None\n"
                "from formalgen.solvers import cards\n"
                "from formalgen.solver_evidence import Claim\n"
                "one = cards()['openspiel']\n"
                "evidence = one.run(Claim(id='q', statement='s', parameters=json.loads(sys.stdin.read())))\n"
                "print(evidence.status, evidence.details['error'])")
        done = subprocess.run([sys.executable, "-c", code], input=json.dumps(BLUFF), capture_output=True, text=True, cwd=ROOT,
                              timeout=300)
        self.assertEqual(done.stdout.strip(), "unavailable OpenSpiel is not installed. Install Milfoil with the solvers extra",
                         done.stderr[-600:])
        # Its module, loaded on every desk, loads no engine: OpenSpiel, NumPy and SciPy wait for the process of its own.
        code = "import sys, formalgen.solvers.openspiel\nprint([name for name in ('pyspiel', 'numpy', 'scipy') if name in sys.modules])"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
        self.assertEqual(done.stdout.strip(), "[]", done.stderr[-600:])

    def test_milfoil_runs_it_only_where_local_solvers_may_run(self):
        claim = Claim("game", "What will the others do?", parameters={"openspiel": BLUFF})
        with patch.object(solving, "LOCAL", False):
            with self.assertRaisesRegex(ValueError, "^openspiel runs only on a local desk or the command line"):
                solving.evaluate(claim, (solving.Stage(("openspiel",)),))
        if not HAS:
            self.skipTest("OpenSpiel is not installed")
        with patch.object(solving, "LOCAL", True):
            found = solving.evaluate(claim, (solving.Stage(("openspiel",)),))["evidence"][0]
        self.assertEqual((found["solver"], found["kind"], found["status"]), ("openspiel", "strategy", "supported"))
        self.assertIn("raise 20% of those times", found["details"]["says"])
        self.assertEqual(found["details"]["shows"]["numbers"], [dict(name="rival_chance", value=0.2, low=0.1, high=0.4)])


class Guards(unittest.TestCase):
    """It runs in a process of its own, with its memory watched from outside and its work counted in rounds."""

    def test_the_process_gets_none_of_this_one_s_settings(self):
        seen = {}

        class Stop(Exception):
            pass

        def popen(command, **options):
            seen.update(command=command, **options)
            raise Stop
        os.environ["MILFOIL_SECRET_FOR_TEST"] = "hidden"
        try:
            with patch.object(openspiel.subprocess, "Popen", popen), self.assertRaises(Stop):
                openspiel._isolated(dict(variants=[]))
        finally:
            del os.environ["MILFOIL_SECRET_FOR_TEST"]
        self.assertIn("-P", seen["command"])
        self.assertIn("-B", seen["command"])
        self.assertNotIn("MILFOIL_SECRET_FOR_TEST", seen["env"])
        self.assertEqual(seen["env"]["HOME"], seen["cwd"])
        self.assertNotEqual(seen["cwd"], os.getcwd())
        self.assertTrue(seen["start_new_session"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_process_that_takes_too_much_memory_is_stopped(self):
        # Memory is looked at every half second, so the game is one that takes the process several seconds.
        with patch.object(openspiel, "MEMORY", 40 << 20):
            evidence = run(CAFES)
        self.assertEqual(evidence.status, "error")
        self.assertIn("more than 40 MB of memory", evidence.details["error"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the watch read memory through ps, which a sandbox refuses to start. libproc is read instead.
        with patch.object(openspiel, "MEMORY", 40 << 20), refused_ps(openspiel):
            evidence = run(CAFES)
        self.assertEqual(evidence.status, "error")
        self.assertIn("more than 40 MB of memory", evidence.details["error"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_process_that_computes_too_long_is_stopped(self):
        with patch.object(openspiel, "SECONDS", 1):
            evidence = run(CAFES)
        self.assertEqual(evidence.status, "error")
        self.assertIn("stopped after 1 seconds of computing", evidence.details["error"])

    def test_work_is_counted_in_rounds_and_sizes_never_in_seconds(self):
        child = (ROOT / "formalgen/solvers/_openspiel_run.py").read_text()
        self.assertNotIn("time.", child)
        self.assertNotIn("import time", child)
        self.assertIn("WORK = 4_000_000", child)

    def test_a_game_too_large_is_refused_before_it_runs(self):
        with patch.object(openspiel, "_isolated", side_effect=AssertionError("ran")), patch.object(openspiel, "NODES", 6):
            evidence = run(BLUFF)
        self.assertIn("more than 6 places", evidence.details["error"])

    def test_without_openspiel_it_says_so(self):
        with patch.object(openspiel.importlib.util, "find_spec", return_value=None):
            evidence = run(KICKS)
        self.assertEqual(evidence.status, "unavailable")
        self.assertIn("not installed", evidence.details["error"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")  # Without it, run says so before it reads what was found.
    def test_nothing_settled_is_no_answer(self):
        found = dict(rounds=1000, sides=2, perfect=False, opposed=False, span=[1, 1], places=[], ranges=[], looked=dict(counted=False),
                     learned=dict(play=[[0.5, 0.5], [0.5, 0.5]], gains=[0.2, 0.1], openspiel=[0.2, 0.1], gets=[0, 0], calm=False, place=None),
                     efg="", variants=[])
        with patch.object(openspiel, "_isolated", return_value=found):
            evidence = run(KICKS)
        self.assertEqual(evidence.status, "inconclusive")
        self.assertIn("There is no answer to show", evidence.details["says"])
        self.assertIn("could still gain 0.2 goals per kick", evidence.details["says"])


def hidden():
    """Twelve moves each. Moves 1 to 6 are matching over six: you want to match, the rival to differ. 7 against 7 pays both
    10. Moves 8 to 12 cost whoever makes them 100."""
    def pay(i, j):
        if i >= 8 or j >= 8:
            return (-100 if i >= 8 else 0, -100 if j >= 8 else 0)
        if i == 7 or j == 7:
            return (10, 10) if i == j else (0, 0)
        return (1, 0) if i == j else (0, 1)
    moves = [f"m{k}" for k in range(1, 13)]
    return table(dict(me=moves, rival=moves), {(f"m{i}", f"m{j}"): pay(i, j) for i in range(1, 13) for j in range(1, 13)}), pay


def chance_tree(depth, short=False):
    """The review's chance tree: you pick a or b, luck splits depth times, each split at odds of 1 in a five-digit prime of its own,
    then the rival guesses x or y without seeing anything. short puts every split at odds of 1 in 3: the same game, short numbers."""
    primes, n = [], 10_007
    while len(primes) < 2 * (2 ** depth - 1):
        if all(n % p for p in range(2, int(n ** 0.5) + 1)):
            primes.append(n)
        n += 1
    odds, lines, luck = iter(primes), ['p "" 1 1 "first" { "a" "b" } 0'], [0]
    end = {("a", "x", "l"): ("1", "2 0"), ("a", "x", "r"): ("2", "1 0"), ("a", "y"): ("3", "0 1"), ("b", "x", "l"): ("4", "0 2"),
           ("b", "x", "r"): ("3", "0 1"), ("b", "y"): ("5", "one 0")}

    def grow(level, mine, side):
        if level == depth:
            lines.append('p "" 2 1 "guess" { "x" "y" } 0')
            for theirs in ("x", "y"):
                number, pays = end.get((mine, theirs, side)) or end[(mine, theirs)]
                lines.append(f't "" {number} "" {{ {pays} }}')
            return
        q = 3 if short else next(odds)
        luck[0] += 1
        lines.append(f'c "" {luck[0]} "" {{ "l" 1/{q} "r" {q - 1}/{q} }} 0')
        grow(level + 1, mine, "l")
        grow(level + 1, mine, "r")
    for mine in ("a", "b"):
        grow(0, mine, "r")
    return dict(me="me", numbers={"one": {"value": 1, "from": "person"}}, game=efg(["me", "rival"], lines))


class TheGuardReview(unittest.TestCase):
    """What a second agent found when it tried to get past the guards, each held by a test that fails without its fix."""

    def refused(self, binding, words):
        with patch.object(openspiel, "_isolated", side_effect=AssertionError("ran")):
            evidence = run(binding)
        self.assertEqual(evidence.status, "error", evidence.details)
        self.assertRegex(evidence.details["error"], words)

    def test_every_number_written_as_text_is_read_by_one_strict_pattern(self):
        # Python's own reader takes each of these, and from 1e-10000000 builds a number of ten million digits: 11 seconds of
        # this process. Only the digits 0 to 9 pass, at most 30 in a row, with an exponent of at most two digits.
        for text in ("1e-10000000", "1e-100", "1e+100", "١٢", "1_000", "0x10", "1/3e5", "inf", "nan", ".5", "1.", "--1", "1 / 3", "1" * 31):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "written with the digits 0 to 9"):
                    openspiel._exact(text, "x")
                self.assertIsNone(openspiel._numeric(text))
        for text, value in (("2.4", F(12, 5)), ("-3", -3), ("+1.5", F(3, 2)), ("1/3", F(1, 3)), ("2.5e3", 2500), ("12.50", F(25, 2)),
                            (" 7 ", 7), ("1E-2", F(1, 100)), ("0.000000000000000000000000000001", F(1, 10**30))):
            with self.subTest(text=text):
                self.assertEqual(openspiel._exact(text, "x"), value)
        self.assertEqual((openspiel._exact(2.4, "x"), openspiel._exact(10**11, "x"), openspiel._numeric("2.80")), (F(12, 5), 10**11, F(14, 5)))
        # The same pattern wherever the agent writes a number: in numbers, the claim, a move's name and the game text.
        moves, pays = dict(me=[1, 2], rival=[1, 2]), dict(me="me", rival="rival")
        self.refused(dict(me="me", table=dict(moves=moves, pays=pays), numbers=dict(k={"value": "1e-100", "from": "person"})),
                     "numbers.k.value must be a number written with the digits 0 to 9")
        self.refused(dict(me="me", table=dict(moves=moves, pays=pays), claim=[">", "1e-100"]), "claimed number must be a number written")
        self.refused(dict(me="me", table=dict(moves=dict(me=["1e-100", "2"], rival=[1, 2]), pays=pays)), "me's moves are names")
        game = ['p "" 1 1 "a" { "x" "y" } 0', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 1 "" { 1e-100 0 }', 't "" 2 "" { 0 1 }',
                'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }']
        self.refused(dict(me="me", game=efg(["me", "rival"], game)), "Line 4: what the ending is worth must be a number")
        # A count in the game text, past Python's own limit of 4,300 digits, is a plain mistake too.
        self.refused(dict(me="me", game=efg(["me", "rival"], [*game[:2], f't "" {"9" * 5000} "" {{ 1 0 }}', *game[3:]])),
                     "Line 4: number each ending 1, 2, 3 and so on")

    def test_working_out_every_ending_is_counted_before_any_of_it_is_done(self):
        sides = list("abcdef")

        def binding(ranged):
            numbers = {name: {"value": 1, "from": "person"} | ({"low": 0, "high": 2} if k < ranged else {}) for k, name in enumerate("uvwxyz")}
            return dict(me="a", numbers=numbers, table=dict(moves={side: [1, 2, 3, 4] for side in sides}, let=dict(g="+".join(sides + list("uvwxyz"))),
                                                            pays={side: f"{side} * u + g" for side in sides}))
        # 4,096 combinations, each worked out in 53 steps: 23 for g and 5 for each side's formula.
        self.assertEqual(len(openspiel.binding(binding(2))["variants"]), 5)  # 1,085,440 steps in all: under the budget.
        self.refused(binding(6), r"^Working out every ending would take 2,822,144 steps of arithmetic, more than 2,000,000, 217,088 for each "
                                 r"of the 13 sets of numbers: as given, and with each range at its low and its high\. Give a range to fewer")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_claim_is_judged_on_exact_numbers_never_on_rounded_ones(self):
        # You get 350.0004 exactly, which six digits round to 350.
        above, at_most = (run(dict(me="me", table=ROUNDED, claim=claim)) for claim in ([">", 350], ["<=", 350]))
        self.assertEqual(F(above.details["settles"][0]["gets_exact"][0]), F("350.0004"))
        self.assertEqual((above.status, at_most.status), ("supported", "counterexample"))
        self.assertIn("You get 350. Nobody can gain by changing alone", above.details["says"])
        self.assertIn("So you end up above 350, if only just: you get 350.0004.", above.details["says"])
        self.assertIn("So you do not end up at most 350, if only just: you get 350.0004.", at_most.details["says"])
        # What you get now is exact too: moving from a to b earns 0.0003, and it settles at b.
        today = table(dict(me=["a", "b"], rival=["x", "y"]),
                      {("a", "x"): ("350.0001", 1), ("a", "y"): (2, 0), ("b", "x"): ("350.0004", 1), ("b", "y"): (1, 0)})
        evidence = run(dict(me="me", table=today, now=dict(me="a", rival="x"), move="b", claim=[">", "now"]))
        self.assertIn("Moving to b earns 0.0003 more while the others stay where they are", evidence.details["says"])
        self.assertIn("So you end up above what you get now, if only just: you get 350.0004 against 350.0001 now.", evidence.details["says"])
        self.assertEqual(evidence.status, "supported")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_claim_is_undecided_when_counting_stopped_before_the_way_that_breaks_it(self):
        binding, pay = hidden()
        evidence = run(dict(me="me", table=binding, claim=[">", 5]))
        self.assertTrue(evidence.details["looked"]["cut"])
        self.assertEqual(evidence.status, "inconclusive")
        self.assertIn("In every way found, you end up above 5. As counting did not go through every way to settle, this counts as "
                      "undecided.", evidence.details["says"])
        # The way counting never reached, checked here: both mix evenly over m1 to m6, every one of those is a best answer, and you
        # get 1/6, far below 5.
        moves, even = [f"m{k}" for k in range(1, 13)], {f"m{k}": F(1, 6) for k in range(1, 7)}

        def pays(cell):
            return dict(zip(("me", "rival"), pay(int(cell["me"][1:]), int(cell["rival"][1:]))))
        for side in ("me", "rival"):
            earned = best_answers(pays, dict(me=even, rival=even) | {side: dict.fromkeys(moves, F(1))}, side)
            self.assertEqual({earned[move] for move in even}, {max(earned.values())})
        self.assertEqual(best_answers(pays, dict(me=even, rival=even) | dict(me=dict(m1=F(1))), "me")["m1"], F(1, 6))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_range_end_counted_short_leaves_the_claim_undecided_and_says_so(self):
        binding = dict(me="me", claim=[">", 350], numbers=dict(top={"value": 360, "low": 355, "high": 365, "from": "person"}),
                       table=table(dict(me=["a", "b"], rival=["x", "y"]), {("a", "x"): ("top", 1), ("a", "y"): (2, 0), ("b", "x"): (1, 0), ("b", "y"): (1, 1)}))
        self.assertEqual(run(binding).status, "supported")  # The rival's best move hangs on yours, so it rests on counting every mix.
        found = openspiel._isolated(openspiel.job(openspiel.binding(binding)))
        next(row for row in found["variants"] if row["end"] == "high")["looked"] |= dict(cut=True, every=False)
        with patch.object(openspiel, "_isolated", return_value=found):
            evidence = run(binding)
        self.assertEqual(evidence.status, "inconclusive")
        self.assertIn("So you end up above 350. At the ends of the ranges counting did not go through every way to settle, so this counts "
                      "as undecided.", evidence.details["says"])
        self.assertIn("With top at 355 you get 355; at 365 you get 365. At 365, counting stopped early, so there may be more ways to "
                      "settle.", evidence.details["says"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_moves_pay_the_same_it_never_says_there_is_no_further_way(self):
        evidence = run(dict(me="me", table=COL_ZERO))
        says = evidence.details["says"]
        self.assertFalse(evidence.details["looked"]["every"])
        self.assertNotIn("no further way to settle", says)
        self.assertIn("Where moves pay the same, counting could not check every mix, so there may be more ways to settle.", says)
        # One of the ways a single corner leaves out, checked here: you always T and col L half the time. Col gets nothing
        # whatever happens, so any mix is a best answer for it, and against L half the time T and B both pay you 1/2.
        earned = best_answers(lambda cell: dict(me=int(cell["me"] + cell["col"] in ("TL", "BR")), col=0),
                              dict(me=dict(T=F(1), B=F(1)), col=dict(L=F(1, 2), R=F(1, 2))), "me")
        self.assertEqual(earned, dict(T=F(1, 2), B=F(1, 2)))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_what_the_others_do_back_to_a_move_never_hangs_on_the_moves_listed_before_it(self):
        from formalgen.solvers import _openspiel_run as child
        rng = random.Random(0)
        cells = {cell: dict(me=rng.randint(0, 9), b=rng.randint(0, 9), c=rng.randint(0, 9)) for cell in product("pqr", "wxyz", "wxyz")}

        def answers(order):
            spec = openspiel.binding(dict(me="me", table=dict(moves=dict(me=list(order), b=list("wxyz"), c=list("wxyz")), pays=[
                dict(moves=dict(me=m, b=x, c=y), pays=cells[m, x, y]) for m, x, y in product(order, "wxyz", "wxyz")])))
            work = openspiel.job(spec)
            # A budget small enough that counting stops early for every one of your moves.
            with patch.object(child, "PAIRS", (300_000, 120, 30_000)), patch.object(child, "TIES", (2_000, 60, 200)):
                found = child.solve(work, work["variants"][0])
            return {work["sets"][0]["moves"][row["plan"]]: row for row in found["answers"]}, openspiel._story(spec, work, found)[1]
        (first, says), (second, _) = answers("pqr"), answers("rqp")
        for move in "pqr":
            with self.subTest(move=move):
                self.assertTrue(first[move]["cut"])
                self.assertEqual(sorted(json.dumps(row["mix"][1:]) for row in first[move]["places"]),
                                 sorted(json.dumps(row["mix"][1:]) for row in second[move]["places"]))
        self.assertIn("(counting stopped early), and you get", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_numbers_that_move_what_you_get_as_far_as_each_other_are_named_together(self):
        binding = dict(me="me", numbers={name: {"value": 1, "low": 0, "high": 2, "from": "person"} for name in ("p", "q")},
                       table=table(dict(me=["a", "b"], rival=["x", "y"]), {("a", "x"): ("10 + p + q", 1), ("a", "y"): (10, 0), ("b", "x"): (0, 1),
                                                                         ("b", "y"): (0, 0)}))
        says = run(binding).details["says"]
        self.assertIn("Of the numbers with a range, p and q move what you get most, and as far as each other. With p at 0 you get 11; "
                      "at 2 you get 13.", says)
        self.assertIn("As each side has a move that is best whatever the others do, there is no other way to settle.", says)

    def test_digits_are_counted_with_the_chances_multiplied_along_each_path(self):
        def luck(primes):
            lines = ['p "" 1 1 "first" { "a" "b" } 0']
            for k, q in enumerate(primes, 1):
                lines += [f'c "" {k} "" {{ "stops" 1/{q} "goes on" {q - 1}/{q} }} 0', 't "" 1 "" { 1 0 }']
            lines += ['p "" 2 1 "guess" { "x" "y" } 0', 't "" 2 "" { 0 1 }', 't "" 3 "" { 2 0 }', 't "" 4 "" { 0 1 }']
            return dict(me="me", game=efg(["me", "rival"], lines))
        # Eight five-digit primes, each once: 33 digits, as their common denominator says.
        self.assertEqual(openspiel.binding(luck([10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079]))["digits"], [33])
        # One chance repeated down a path needs only its own 30 digits alone, which the old bound let through, but counting
        # multiplies it at every step: 300 digits after 10 steps, and past 3,000 after 101. The old bound let a repeated chance
        # through whose sums grew to 1,681 digits and took 19 seconds of the process.
        q = 10**30 - 11  # The largest prime of 30 digits.
        self.assertEqual(pow(2, q - 1, q), 1)
        self.assertEqual(openspiel.binding(luck([q] * 10))["digits"], [len(str(q**10))])
        self.refused(luck([q] * 101), "^Together these chances and payoffs need more than 3,000 digits after the point to count exactly, "
                                      "once the chances along each path are multiplied. Round them")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_one_digit_inside_the_bound_is_answered_and_the_next_is_refused(self):
        # A chain of luck written with up to 30 decimals: along the longest path the chances multiply to 1 in 10**total, so
        # counting's sums need total + 1 digits.
        def tens(total):
            lines, rest, step = [], total, 0
            while rest:
                a, step = min(30, rest), step + 1
                rest -= a
                lines += [f'c "" {step} "" {{ "stops" 0.{"0" * (a - 1)}1 "goes on" 0.{"9" * a} }} 0', 't "" 1 "" { 0 0 }']
            lines += ['p "" 1 1 "" { "T" "B" } 0', 'p "" 2 1 "" { "L" "R" } 0', 't "" 2 "" { 2 1 }', 't "" 3 "" { 1 0 }',
                      'p "" 2 1 "" { "L" "R" } 0', 't "" 4 "" { 1 1 }', 't "" 5 "" { 0 0 }']
            return dict(me="me", game=efg(["me", "rival"], lines))
        self.assertEqual(openspiel.DIGITS, 3_000)
        self.assertEqual(openspiel.binding(tens(2_999))["digits"], [3_000])
        evidence = run(tens(2_999))
        self.assertEqual(evidence.status, "supported", evidence.details.get("error"))
        self.assertIn("Where it settles: you: always T; rival: always L. You get 2.", evidence.details["says"])
        # What you get is counted exactly: 2 if the luck goes on at every one of its 100 steps, 0 where it stops.
        self.assertEqual(F(evidence.details["settles"][0]["gets_exact"][0]), 2 * math.prod(1 - F(1, 10**a) for a in [30] * 99 + [29]))
        self.refused(tens(3_000), r"^Together these chances and payoffs need more than 3,000 digits after the point to count exactly, "
                                  r"once the chances along each path are multiplied\. Round them, say to 4 decimal places")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_chance_trees_the_review_built_are_answered_again_as_before(self):
        # Depth 4, 6 and 8 need 121, 508 and 2,087 digits. The code before the review answered all three, in under 3 seconds of
        # the process; a bound of 30 digits refused them. They answer again, word for word as they did then.
        before = ("If rival sees your move before answering: to a it answers y, and you get 0; to b it answers x, and you get 0. No set "
                  "of moves is one that every side would keep, so it settles only if they mix. Where it settles: you: a 50% of the time, "
                  "otherwise b; rival: x 50% of the time, otherwise y. You get 0.5. Nobody can gain by changing alone; counting checked "
                  "it exactly and learning agrees. Counting went through every mix of moves the two could make, so there is no other "
                  "way to settle. " + openspiel.RISK)
        self.assertEqual([openspiel.binding(chance_tree(depth))["digits"][0] for depth in (4, 6, 8)], [121, 508, 2_087])
        for depth in (4, 6, 8):
            with self.subTest(depth=depth):
                evidence = run(chance_tree(depth))
                self.assertEqual(evidence.status, "supported", evidence.details.get("error"))
                self.assertEqual(evidence.details["says"], before)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_counting_spends_less_on_long_numbers_and_says_why(self):
        from formalgen.solvers import _openspiel_run as child
        # Up to 30 digits nothing is paid, so the games the old bound let through count as far as ever. Past that an operation
        # pays what it costs beyond a short one: as much again at 100 digits, 125 times as much at 2,500.
        self.assertEqual([child.Ledger(digits, 1).weight for digits in (0, 30, 100)], [0, 0, 1])
        self.assertAlmostEqual(child.Ledger(2_500, 1).weight, 125)
        # Chance tree 6 needs 508 digits. On a small ledger its grid cannot be paid for, so it is not counted, and the reader learns
        # why. The same tree at odds of 1 in 3 has short numbers and is counted through on the same small ledger.
        for short, counted in ((False, False), (True, True)):
            work = openspiel.job(openspiel.binding(chance_tree(6, short)))
            with patch.object(child, "LEDGER", (3_000, 3_000, 3_000)):
                found = child.solve(work, work["variants"][0])
            with self.subTest(short=short):
                self.assertEqual((found["looked"]["counted"], found["looked"]["long"]), (counted, not counted))
                if counted:
                    self.assertTrue(found["looked"]["every"])
                else:
                    self.assertEqual(openspiel._looked(found, [0, 1]), "Its numbers are too long to count every combination of plans "
                                     "exactly, so there may be other places to settle besides the ones found by learning.")
        # Turns that the ledger stops say that counting stopped them.
        self.assertEqual(openspiel._turns_said(None, None, dict(steps=[{}] * 3, settles=None, cut=True), True),
                         "Once they answer, the moves had not come to rest after 3 changes, when counting stopped.")
        # A step is paid for only where what must be kept after it can be paid for too, and what was paid ahead and not taken
        # comes back.
        ledger = child.Ledger(200, 100)
        self.assertAlmostEqual(ledger.weight, 2**1.5)
        self.assertFalse(ledger.spend(10, keep=30))
        self.assertEqual(ledger.left, 100)
        self.assertTrue(ledger.spend(10, keep=25))
        ledger.refund(4)
        self.assertAlmostEqual(ledger.left, 100 - 6 * 2**1.5)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_every_side_has_a_best_move_its_one_way_is_kept_when_counting_stops(self):
        from formalgen.solvers import _openspiel_run as child
        # A chain of luck of 541 digits where the rival has 256 plans: the grid and the search for best moves took the ledger,
        # the search stopped before the one cell where both make theirs, and there was no way to settle to show. Where every
        # side has a move that is best whatever the others do, that cell is the one way, known without looking for it, and the
        # search keeps enough of the ledger to check it.
        moves = dict(me=["C", "D"], rival=["C", "D"])
        work = openspiel.job(openspiel.binding(dict(me="me", table=table(moves, {("C", "C"): (3, 3), ("C", "D"): (0, 5),
                                                                                 ("D", "C"): (5, 0), ("D", "D"): (1, 1)}))))
        stopped = dict(pure=0, pairs=0, ties=0, open_ties=0, cut=True, every=False, at_most_two=False)
        with patch.object(child.Counted, "search", lambda self, budget, fixed=None: ([], [], [], dict(stopped))):
            found = child.solve(work, work["variants"][0])
        self.assertTrue(found["looked"]["unique"])
        self.assertEqual([(place["play"], place["gets_exact"]) for place in found["places"]], [([[0, 1], [0, 1]], ["1", "1"])])
        self.assertEqual(openspiel._looked(found, [0, 1]), "As each side has a move that is best whatever the others do, there is "
                         "no other way to settle.")

    def test_the_process_says_in_plain_words_when_its_exact_numbers_grow_too_long(self):
        from formalgen.solvers import _openspiel_run as child
        self.assertEqual(child.text(F(1, 3)), "1/3")
        with self.assertRaisesRegex(child.Plain, "more than 3,600 digits"):
            child.text(F(1, 3**8000))
        # A number past Python's own limit, sent straight to the process: the same plain words, not Python's.
        work = openspiel.job(openspiel.binding(dict(me="me", table=COL_ZERO)))
        work["variants"][0]["pays"]["2"] = ["1/" + "3" * 5000, "0"]
        with self.assertRaisesRegex(ValueError, "^Counting this game exactly needs numbers of more than 3,600 digits"):
            openspiel._isolated(work)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_number_openspiel_cannot_read_is_written_so_it_can(self):
        # OpenSpiel reads each side of a / as a 32-bit whole number, so 2500000001/10 goes into its text as 250000000.1.
        self.assertEqual([openspiel._written(F(x)) for x in ("2500000001/10", "1/3", "999999999999", "-7/2", "1/10000000000")],
                         ["250000000.1", "1/3", "999999999999", "-7/2", "1e-10"])
        evidence = run(dict(me="me", table=table(dict(me=["T", "B"], col=["L", "R"]),
                                                 {("T", "L"): ("250000000.1", 1), ("T", "R"): (0, 0), ("B", "L"): (0, 0), ("B", "R"): (1, 1)})))
        self.assertEqual(evidence.status, "supported", evidence.details.get("error"))
        self.assertIn('t "" 1 "" { 250000000.1 1 }', evidence.details["game"])
        self.assertEqual(F(evidence.details["settles"][0]["gets_exact"][0]), F("250000000.1"))
        rare = efg(["me", "rival"], ['c "" 1 "luck" { "rare" 0.0000000001 "usual" 0.9999999999 } 0', 'p "" 1 1 "a" { "x" "y" } 0',
                                   't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }'])
        self.assertEqual(run(dict(me="me", game=rare)).status, "supported")
        # Whatever else its reader might refuse comes back in plain words, never as OpenSpiel's own error.
        work = openspiel.job(openspiel.binding(dict(me="me", table=COL_ZERO)))
        work["variants"][0]["efg"] = work["variants"][0]["efg"].replace("{ 1 0 }", "{ 2147483648/2 0 }", 1)
        with self.assertRaisesRegex(ValueError, "^OpenSpiel could not read the game as Milfoil wrote it, at line 4. Round its numbers"):
            openspiel._isolated(work)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_always_is_said_only_of_a_move_made_every_time(self):
        evidence = run(dict(me="me", table=table(dict(me=["T", "B"], col=["L", "R"]),
                                                 {("T", "L"): ("25000000.1", 1), ("T", "R"): (0, 0), ("B", "L"): (0, 0), ("B", "R"): (1, 1)})))
        # You get 250,000,001/250,000,011 there and 1 in (2): two amounts that four digits would both write as 1, so they are
        # written with as many places as tell them apart.
        self.assertIn("(2) you: always B; col: always R, and you get 1; (3) you: T 50% of the time, otherwise B; col: almost always R, "
                      "and you get 0.99999996", evidence.details["says"])
        # Checked here: col plays L one time in 25,000,001.1, which is what keeps you between T and B; were it always R, B alone would pay.
        mixed = next(row for row in evidence.details["settles"] if row["exact"] and F(row["fractions"][0][0]) == F(1, 2))
        self.assertEqual(F(mixed["fractions"][1][0]), 1 / F("25000001.1"))
        # The form says it the same way. Its test reads every lane it draws (tests/openspiel_form.mjs).
        says = once(RARE).details["says"]
        self.assertIn("Where it settles: you: T 50% of the time, otherwise B; col: almost always R. You get 1.", says)
        self.assertEqual(F(once(RARE).details["settles"][0]["fractions"][1][0]), 1 / F("25000001.1"))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_counting_went_through_every_way_a_play_learning_ends_at_is_no_other_way(self):
        # Learning ends where you could still gain about 0.75 by changing, small against the 25,000,000.1 your endings span.
        # Counting went through every mix and found one way to settle, so that play is not a second one.
        evidence = once(RARE)
        self.assertTrue(evidence.details["looked"]["every"])
        self.assertEqual(len(evidence.details["settles"]), 1)
        self.assertIn("Nobody can gain by changing alone; counting checked it exactly. Learning alone had not settled after 10,000 rounds; "
                      "counting found it. Counting went through every mix of moves the two could make, so there is no other way to settle.",
                      evidence.details["says"])

    def test_what_the_process_prints_is_read_within_bounds(self):
        stand_ins = Path(self.enterContext(tempfile.TemporaryDirectory()))
        scripts = dict(
            garbage="import json, os, sys\njson.load(sys.stdin)\nos.write(1, b'HiGHS v1 banner\\n')\nprint(json.dumps({'error': 'never read'}))\n",
            noisy="import json, sys\njson.load(sys.stdin)\nfor _ in range(64):\n    sys.stderr.write('x' * (1 << 20))\nsys.exit(1)\n",
            large="import json, sys\njson.load(sys.stdin)\nprint(json.dumps({'places': ['x' * 1000] * 3000}))\n")
        for name, code in scripts.items():
            (stand_ins / f"{name}.py").write_text(code)
        real = subprocess.Popen

        def through(name):
            def popen(command, **options):
                return real([*command[:-1], str(stand_ins / f"{name}.py")], **options)
            with patch.object(openspiel.subprocess, "Popen", popen), patch.object(openspiel, "ANSWER", 1 << 20):
                with self.assertRaises(ValueError) as caught:
                    openspiel._isolated(dict(variants=[]))
            return str(caught.exception)
        self.assertRegex(through("garbage"), "^The process that solves the game gave back no answer that could be read")
        self.assertEqual(through("noisy"), "The game could not be solved: the process that solves it stopped with code 1 before it answered.")
        self.assertRegex(through("large"), "^The answer of the process that solves the game was larger than 1 MB, so it was not read")
        # 200 MB on its error stream leaves this process's memory as it was. Read whole, it took 1.7 GB.
        flood = stand_ins / "flood.py"
        flood.write_text("import json, sys\njson.load(sys.stdin)\nfor _ in range(200):\n    sys.stderr.write('x' * (1 << 20))\nsys.exit(1)\n")
        code = ("import resource, subprocess, sys\nfrom unittest.mock import patch\nfrom formalgen.solvers import openspiel\n"
                "real, before = subprocess.Popen, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
                f"def popen(command, **options):\n    return real([*command[:-1], {str(flood)!r}], **options)\n"
                "with patch.object(openspiel.subprocess, 'Popen', popen):\n    try:\n        openspiel._isolated(dict(variants=[]))\n"
                "    except ValueError:\n        pass\n"
                "print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * (1 if sys.platform == 'darwin' else 1024))\n")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
        self.assertLess(int(done.stdout.strip() or 1 << 40), 64 << 20, done.stderr[-600:])


def dealt(n=12, seed=11):
    """The review's card game, cards.json, rebuilt. Luck deals you one of n cards and the rival one of n. You play x, y or z
    knowing only your card; the rival answers u, v or w knowing its card and your move. Each ending pays you a whole number from
    -9 to 9, drawn by Python's own random numbers from the seed, and the rival loses it. You have 3**n plans, far too many to
    count: only learning answers it."""
    luck, deal = random.Random(seed), (lambda who: " ".join(f'"{who}{k}" 1/{n}' for k in range(n)))
    lines, ending = ['EFG 2 R "g" { "me" "rival" } ""', f'c "" 1 "" {{ {deal("a")} }} 0'], 0
    for i in range(n):
        lines.append(f'c "" 2 "" {{ {deal("b")} }} 0')
        for j in range(n):
            lines.append(f'p "" 1 {i + 1} "card {i}" {{ "x" "y" "z" }} 0')
            for a in range(3):
                lines.append(f'p "" 2 {3 * j + a + 1} "card {j} after {a}" {{ "u" "v" "w" }} 0')
                for _ in range(3):
                    ending += 1
                    pay = luck.randint(-9, 9)
                    lines.append(f't "" {ending} "" {{ {pay} {-pay} }}')
    return dict(me="me", game="\n".join(lines) + "\n")


def spine(length, depth):
    """Luck at odds of 1 in the largest prime of 30 digits, length times in a row, then a complete binary tree of even chances,
    depth deep, with a choice at every leaf, yours and the rival's in turn. Every side sees everything, and every path through
    the tree below carries the 30 * length digits of the luck above it."""
    q, lines, leaves = 10**30 - 11, [], [0]
    for step in range(length):
        lines += [f'c "" {step + 1} "" {{ "stop" 1/{q} "go" {q - 1}/{q} }} 0', f't "" {step + 1} "" {{ 0 1 }}']

    def grow(level):
        if level == depth:
            k = leaves[0]
            leaves[0] += 1
            lines.append(f'p "" {1 + k % 2} {k // 2 + 1} "{"mr"[k % 2]}{k // 2}" {{ "a" "b" }} 0')
            lines.extend(f't "" {length + 2 * k + move + 1} "" {{ {(k * 7 + move * 3) % 5} {(k * 3 + move) % 4} }}' for move in (0, 1))
            return
        lines.append(f'c "" {length + level + 1} "" {{ "l" 1/2 "r" 1/2 }} 0')
        grow(level + 1)
        grow(level + 1)
    grow(0)
    return dict(me="me", game=efg(["me", "rival"], lines))


def stopping(q, length, sides=("me", "rival")):
    """You choose a or b; then, step after step, luck of 1 in q stops play, and at each stop one of the others has a choice, in
    turn. Under a the others take 1 and leave you nothing; under b they leave you 2. Where nothing stops play, you get a's 0
    or b's 1."""
    lines, others = ['p "" 1 1 "" { "a" "b" } 0'], len(sides) - 1
    for mine in range(2):
        for step in range(length):
            lines.append(f'c "" {mine * length + step + 1} "" {{ "stop" 1/{q} "go" {q - 1}/{q} }} 0')
            lines.append(f'p "" {2 + step % others} {step + 1} "stop {step + 1}" {{ "x" "y" }} 0')
            lines.append(f't "" {1 + mine} "" {{ {" ".join([str(1 + mine)] + ["0"] * others)} }}')
            lines.append(f't "" {3 + mine} "" {{ {" ".join(["0"] + [str(1 + mine)] * others)} }}')
        lines.append(f't "" {5 + mine} "" {{ {" ".join([str(mine)] + [str(1 - mine)] * others)} }}')
    return dict(me="me", game=efg(list(sides), lines))


# Play stops at one of three chances of 1 in 1,000,003, and only then does the rival choose: about once in 333,334 nights.
STOPPING = stopping(1_000_003, 3) | dict(times="nights")
# Luck first: once in 1,000,003 a storm, and only then do you and the rival choose. You get 0 whatever you do then, so the two
# ways to settle differ only in your move in the storm.
STORM = dict(me="me", game=efg(["me", "rival"], [
    'c "" 1 "" { "calm" 1000002/1000003 "storm" 1/1000003 } 0', 't "" 1 "" { 1 1 }', 'p "" 1 1 "" { "a" "b" } 0',
    'p "" 2 1 "after a" { "x" "y" } 0', 't "" 2 "" { 2 0 }', 't "" 3 "" { 0 2 }', 'p "" 2 2 "after b" { "x" "y" } 0',
    't "" 4 "" { 0 1 }', 't "" 5 "" { 1 0 }']))
# Left ends the game, so after it the rival never moves; its x and y, which pay it the same, are never made either.
LEFT = dict(me="me", game=efg(["me", "rival"], ['p "" 1 1 "" { "left" "right" } 0', 't "" 1 "" { 2 2 }',
                                                'p "" 2 1 "after right" { "x" "y" } 0', 't "" 2 "" { 0 0 }', 't "" 3 "" { 0 0 }']))


def dispute(first="x", q=10_000_000):
    """Once in q times a dispute comes up, in which you and the rival each pick x or y at once and both want to match: on x you get
    100, on y 700, the rival 1 either way. Otherwise you get 350 and the rival 0. The dispute settles in three ways, so the game
    does, alike but for moves made once in q: you get 349.999975, 350.000035 and 349.99997375."""
    x, y = (first, "y" if first == "x" else "x")
    pay = {("x", "x"): "100 1", ("y", "y"): "700 1", ("x", "y"): "0 0", ("y", "x"): "0 0"}
    lines = [f'c "" 1 "" {{ "usual" {q - 1}/{q} "dispute" 1/{q} }} 0', 't "" 1 "" { 350 0 }', f'p "" 1 1 "dispute" {{ "{x}" "{y}" }} 0']
    for k, mine in enumerate((x, y)):
        lines.append(f'p "" 2 1 "dispute" {{ "{x}" "{y}" }} 0')
        lines += [f't "" {2 + 2 * k + j} "" {{ {pay[mine, theirs]} }}' for j, theirs in enumerate((x, y))]
    return dict(me="me", claim=[">", 350], game=efg(["me", "rival"], lines))


def segment(first="T"):
    """Row plays T or B, you answer c1, c2 or c3 unseen. It settles wherever you play c1 and row plays T with a share from 1/2 to
    1000001/2000001: two ways whose shares differ only in the seventh digit, at the place play always comes to first. In one
    you get 1,000,000, in the other 1,000,000.49999975."""
    rows = [("T", {"c1": (1, 2000000), "c2": (2, 1000000), "c3": (0, 4000000)}),
            ("B", {"c1": (1, 0), "c2": (0, 1000000), "c3": (2, -2000002)})]
    rows = rows if first == "T" else rows[::-1]
    lines = [f'p "" 1 1 "" {{ "{rows[0][0]}" "{rows[1][0]}" }} 0']
    for k, (_, pays) in enumerate(rows):
        lines.append('p "" 2 1 "" { "c1" "c2" "c3" } 0')
        lines += [f't "" {1 + 3 * k + j} "" {{ {pays[move][0]} {pays[move][1]} }}' for j, move in enumerate(("c1", "c2", "c3"))]
    return dict(me="me", claim=[">", 1000000], game=efg(["row", "me"], lines))


# You choose; b always answers; then once in 1,000,003, c answers too.
OFTEN_AND_RARE = dict(me="me", game=efg(["me", "b", "c"], ['p "" 1 1 "" { "a" "b" } 0'] + [
    line for mine in range(2) for line in [f'p "" 2 {mine + 1} "after {"ab"[mine]}" {{ "x" "y" }} 0'] + [
        part for theirs in range(2) for part in [
            f'c "" {mine * 2 + theirs + 1} "" {{ "calm" 1000002/1000003 "storm" 1/1000003 }} 0',
            f't "" {1 + 3 * (2 * mine + theirs)} "" {{ {mine + theirs} {1 - theirs} 0 }}',
            f'p "" 3 {mine * 2 + theirs + 1} "storm" {{ "u" "v" }} 0'] + [
            f't "" {2 + 3 * (2 * mine + theirs) + last} "" {{ {mine} {theirs} {last} }}' for last in range(2)]]]))
# A tree of rare chances the review drew at random (seed 2, game 112): two ways to settle whose shares at r17, which play comes to
# 6 times in 7, are 82998631/83998572 and 82998589/83998530, the same in six digits.
DRAWN = dict(me="me", game=efg(["me", "rival"], [
    'p "" 1 1 "" { "a" "b" } 0',
    'p "" 2 1 "r11" { "x" "y" } 0',
    'c "" 1 "" { "on" 1/7 "off" 6/7 } 0',
    'p "" 2 2 "r12" { "x" "y" } 0',
    't "" 1 "" { 2 2 }',
    't "" 2 "" { 1 2 }',
    'c "" 2 "" { "on" 1/999983 "off" 999982/999983 } 0',
    't "" 3 "" { 3 3 }',
    't "" 4 "" { 2 0 }',
    'p "" 2 3 "r13" { "x" "y" } 0',
    'p "" 2 4 "r14" { "x" "y" } 0',
    't "" 5 "" { 2 1 }',
    't "" 6 "" { 3 3 }',
    'p "" 2 5 "r15" { "x" "y" } 0',
    't "" 7 "" { 3 0 }',
    't "" 8 "" { 0 3 }',
    'c "" 3 "" { "on" 1/7 "off" 6/7 } 0',
    'c "" 4 "" { "on" 1/7 "off" 6/7 } 0',
    'c "" 5 "" { "on" 1/1000003 "off" 1000002/1000003 } 0',
    't "" 9 "" { 3 3 }',
    't "" 10 "" { 3 0 }',
    'p "" 2 6 "r16" { "x" "y" } 0',
    't "" 11 "" { 2 3 }',
    't "" 12 "" { 2 3 }',
    'p "" 2 7 "r17" { "x" "y" } 0',
    'p "" 2 8 "r18" { "x" "y" } 0',
    't "" 13 "" { 1 0 }',
    't "" 14 "" { 2 2 }',
    'c "" 6 "" { "on" 0 "off" 1 } 0',
    't "" 15 "" { 3 1 }',
    't "" 16 "" { 0 2 }'
]))


def blind(leaves=6, sets=5, seed=5, ranged=0, luck=1):
    """Luck picks one of leaves places at even odds; at each you choose a or b, not seeing which, and then the rival chooses x or
    y, seeing nothing, at places shared out over sets information sets; with luck above 1, luck then splits that many ways to
    the endings. So you have 2**leaves plans and the rival 2**sets. That many of your payoffs have a range."""
    rng = random.Random(seed)
    lines = ['c "" 1 "" { ' + " ".join(f'"l{i}" 1/{leaves}' for i in range(leaves)) + ' } 0']
    end, named = 0, 0
    for i in range(leaves):
        lines.append(f'p "" 1 {i + 1} "m{i}" {{ "a" "b" }} 0')
        for mine in range(2):
            s = 1 + (2 * i + mine) % sets
            lines.append(f'p "" 2 {s} "r{s}" {{ "x" "y" }} 0')
            for _ in range(2):
                if luck > 1:
                    lines.append('c "" 2 "" { ' + " ".join(f'"k{j}" 1/{luck}' for j in range(luck)) + ' } 0')
                for _ in range(luck):
                    end += 1
                    a, b = rng.randint(0, 9), rng.randint(0, 9)
                    if named < ranged and end % 3 == 0:
                        a, named = f"n{named}", named + 1
                    lines.append(f't "" {end} "" {{ {a} {b} }}')
    numbers = {f"n{j}": {"value": 5, "low": 4, "high": 6, "from": "person"} for j in range(ranged)}
    return dict(me="me", game=efg(["me", "rival"], lines), **({"numbers": numbers} if numbers else {}))


def fan(sides=6, moves=3, ends=4, ranged=0, seed=4):
    """Luck picks which side moves; it picks one of moves moves, seeing nothing, and luck then splits ends ways: so most of what
    counting visits are endings, at each of which what every side gets is added up. With ranged, the chances under the first
    ranged moves are set by a number with a range."""
    rng = random.Random(seed)
    names = ["me", "b", "c", "d", "e", "f"][:sides]
    lines = ['c "" 1 "" { ' + " ".join(f'"k{i}" 1/{sides}' for i in range(sides)) + ' } 0']
    end, luck = 0, 1
    for side in range(sides):
        lines.append(f'p "" {side + 1} 1 "s" {{ ' + " ".join(f'"m{a}"' for a in range(moves)) + ' } 0')
        for a in range(moves):
            luck += 1
            chances = ["(n/4)", "((2-n)/4)"] + [f"1/{2 * (ends - 2)}"] * (ends - 2) if luck - 2 < ranged else [f"1/{ends}"] * ends
            lines.append(f'c "" {luck} "" {{ ' + " ".join(f'"e{j}" {c}' for j, c in enumerate(chances)) + ' } 0')
            for _ in range(ends):
                end += 1
                lines.append(f't "" {end} "" {{ {" ".join(str(rng.randint(0, 9)) for _ in names)} }}')
    numbers = {"n": {"value": 1, "low": 0.5, "high": 1.5, "from": "person"}} if ranged else {}
    return dict(me="me", game=efg(names, lines), **({"numbers": numbers} if numbers else {}))


def bent(k):
    """Rock, paper, scissors, both choosing unseen, with luck k times in a row below each of the 9 cells, each time 1 in a prime
    of 30 digits of its own: what each cell is worth is a fraction of about 30 k digits, and the one way to settle is a mix of
    all three moves on both sides."""
    from sympy import nextprime
    rng, primes, base = random.Random(3), [nextprime(10**29)], [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    while len(primes) < 9 * k:
        primes.append(nextprime(primes[-1]))
    lines, end, luck = ['p "" 1 1 "" { "R" "P" "S" } 0'], 0, 0
    for i in range(3):
        lines.append('p "" 2 1 "" { "r" "p" "s" } 0')
        for j in range(3):
            for _ in range(k):
                q, end, luck = primes[luck], end + 1, luck + 1
                lines += [f'c "" {luck} "" {{ "odd" 1/{q} "usual" {q - 1}/{q} }} 0', f't "" {end} "" {{ {rng.randint(-3, 3)} {rng.randint(-3, 3)} }}']
            end += 1
            lines.append(f't "" {end} "" {{ {base[i][j]} {-base[i][j]} }}')
    return dict(me="me", game=efg(["me", "rival"], lines))


class TheSecondPass(unittest.TestCase):
    """What the review's second pass found, each held by a test that fails without its fix, on the review's own input."""

    refused = TheGuardReview.refused

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_linear_program_that_does_not_finish_leaves_the_pair_open(self):
        from formalgen.solvers import _openspiel_run as child
        # lp_fail.py: two of col's columns pay it the same whatever you do, so a whole range of your mixes leaves it indifferent,
        # and a third pays it less unless you play r1 often enough. Unscaled, at 1e11, HiGHS gave up on the program here (status
        # 4), and the pair was counted as hiding no way to settle.
        big = F(10**11)
        col = [[big + F(1, 7), big + F(1, 7), big * F(3, 10) + F(1, 7)], [big + F(1, 7), big + F(1, 7), big * F(24, 10) + F(1, 7)]]
        equal, below = child._side([list(c) for c in zip(*col)], [0, 1], [0, 1])
        self.assertTrue(child._one_side(equal, below)[1])  # A range, its corner pinned down or not: never "no mix".
        # Whatever HiGHS does on another computer: a program that did not finish says nothing, and only "infeasible" is no mix.
        for status, said in ((4, (None, True)), (1, (None, True)), (3, (None, True)), (2, (None, False))):
            with self.subTest(status=status), patch("scipy.optimize.linprog", return_value=types.SimpleNamespace(status=status, x=None)):
                self.assertEqual(child._feasible(equal, below), (None, status == 2))
                self.assertEqual(child._one_side(equal, below), said)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_program_for_a_tie_sees_payoffs_of_size_one(self):
        from formalgen.solvers import _openspiel_run as child
        # lp_scaled.py's sweep, with your payoffs from lp_wrong.py: col's payoffs of 1 to 1e12, c2 at 9 shares of them. You mix r0
        # and r1 so that col does not want c2, and col mixes c0 1/4 and c1 3/4 so that you do not mind which you play. Unscaled,
        # the program failed in 8 of the 117 and could not be pinned down in 11 more. Brought to size 1 first, every one is found.
        yours = [[F(3), F(0), F(10)], [F(0), F(1), F(0)]]
        for power in range(13):
            for share in range(1, 10):
                big = F(10) ** power
                col = [[big + F(1, 7), big + F(1, 7), big * F(share, 10) + F(1, 7)],
                       [big + F(1, 7), big + F(1, 7), big * F(20 + share, 10) + F(1, 7)]]
                with self.subTest(scale=f"1e{power}", c2=f"{share}/10"):
                    self.assertIn(({0: F(10 + share, 20), 1: F(10 - share, 20)}, {0: F(1, 4), 1: F(3, 4)}, True),
                                  child._mixes(yours, col, 2, child.Budget(1_000, 1_000))[0])
        self.assertEqual(child._unit(3.0), F(1, 4))
        self.assertEqual(child._unit(1e-3), F(512))
        self.assertEqual(child._unit(0.0), 1)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_claim_is_never_supported_over_a_tie_the_program_gave_up_on(self):
        # lp_wrong.py: col gets about 1e11. The claim that you get more than 4/5 holds in the two ways listed before, and fails in
        # (r0 2/3; c0 1/4, c1 3/4), where you get 3/4, which counting now finds.
        numbers = {"mid": {"value": "700000000001/7", "from": "person"}, "low": {"value": "210000000001/7", "from": "person"},
                   "high": {"value": "1680000000001/7", "from": "person"}}
        yours = {("r0", "c0"): 3, ("r0", "c1"): 0, ("r0", "c2"): 10, ("r1", "c0"): 0, ("r1", "c1"): 1, ("r1", "c2"): 0}
        cols = {("r0", "c0"): "mid", ("r0", "c1"): "mid", ("r0", "c2"): "low", ("r1", "c0"): "mid", ("r1", "c1"): "mid", ("r1", "c2"): "high"}
        evidence = run(dict(me="me", claim=[">", "4/5"], numbers=numbers,
                            table=table(dict(me=["r0", "r1"], col=["c0", "c1", "c2"]), {cell: (yours[cell], cols[cell]) for cell in yours})))
        self.assertEqual(evidence.status, "inconclusive", evidence.details.get("says"))
        exact = [(way["fractions"], way["gets_exact"][0]) for way in evidence.details["settles"] if way["exact"]]
        self.assertIn(([["2/3", "1/3"], ["1/4", "3/4", "0"]], "3/4"), exact)
        self.assertIn("Where moves pay the same, counting could not check every mix, so there may be more ways to settle.",
                      evidence.details["says"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_number_inside_a_formula_is_read_as_exactly_as_one_given_by_name(self):
        # formula_literal.py: a payoff of 350.00000000000000001 written four ways. As a formula it was a float, 350, and the claim
        # that you get more than 350 came back false.
        exact = "350.00000000000000001"
        moves = dict(me=["a", "b"], rival=["x", "y"])

        def pays(pay):
            return table(moves, {("a", "x"): (pay, 1), ("a", "y"): (2, 0), ("b", "x"): (1, 1), ("b", "y"): (1, 0)})
        game = efg(["me", "rival"], ['p "" 1 1 "" { "a" "b" } 0', 'p "" 2 1 "" { "x" "y" } 0', 't "" 1 "" { PAY 1 }', 't "" 2 "" { 2 0 }',
                                     'p "" 2 1 "" { "x" "y" } 0', 't "" 3 "" { 1 1 }', 't "" 4 "" { 1 0 }'])
        for way, binding in {"a formula in table.pays": dict(table=pays(exact)),
                             "a name from numbers": dict(numbers=dict(v={"value": exact, "from": "person"}), table=pays("v")),
                             "a plain word in the game text": dict(game=game.replace("PAY", exact)),
                             "a formula in brackets in the game text": dict(game=game.replace("PAY", f"({exact})"))}.items():
            with self.subTest(way):
                evidence = run(dict(me="me", claim=[">", 350]) | binding)
                self.assertEqual(evidence.status, "supported", evidence.details.get("says"))
                self.assertEqual(evidence.details["settles"][0]["gets_exact"], ["35000000000000000001/100000000000000000", "1"])
                self.assertIn("So you end up above 350, if only just: you get 350.00000000000000001.", evidence.details["says"])

    def test_python_number_forms_are_refused_inside_formulas_as_everywhere_else(self):
        # parser_edges.py: in a formula Python's own reader took 0x10 as 16, 1_000 as 1000, .5 and 1. as numbers, and 1e-10000000
        # as 0. The strict pattern refuses them there too, in table.pays, let, assume and brackets in the game text.
        moves = dict(me=["a", "b"], rival=["x", "y"])
        plain = {("a", "x"): (1, 1), ("a", "y"): (2, 0), ("b", "x"): (1, 1), ("b", "y"): (1, 0)}
        for text in ("0x10", "1_000", ".5", "1.", "1e-10000000"):
            for where, binding in {
                    "table.pays": dict(table=table(moves, plain | {("a", "x"): (f"2 * {text}", 1)})),
                    "let": dict(table=dict(moves=dict(me=[1, 2], rival=[1, 2]), let=dict(k=f"me + {text}"), pays=dict(me="k", rival="rival"))),
                    "assume": dict(assume=dict(rival={"x": text, "y": "1/2"}), table=table(moves, plain)),
                    "the game text": dict(game=efg(["me", "rival"], ['p "" 1 1 "" { "a" "b" } 0', 'p "" 2 1 "" { "x" "y" } 0',
                                                                     f't "" 1 "" {{ ({text}) 1 }}', 't "" 2 "" { 2 0 }',
                                                                     'p "" 2 1 "" { "x" "y" } 0', 't "" 3 "" { 1 1 }',
                                                                     't "" 4 "" { 1 0 }']))}.items():
                with self.subTest(text=text, where=where):
                    self.refused(dict(me="me") | binding, f"must be a number written with the digits 0 to 9, .*not {text!r}")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_sides_with_a_move_strictly_best_whatever_happens_make_it_and_the_rest_are_counted_through(self):
        # three_sides.py: c gets more from c2 than from c1 whatever the others do; you and the rival play pennies. No way to settle
        # has c play c1, so counting went through every way there is, and the claims are decided, the true one true and the false
        # one false.
        sides = dict(me=["H", "T"], rival=["H", "T"], c=["c1", "c2"])

        def three(claim, c_gets):
            return dict(me="me", claim=claim, table=dict(moves=sides, pays=rows(sides, lambda m, r, c: (int(m == r), int(m != r), c_gets(m, r, c)))))
        strict = lambda m, r, c: int(c == "c2")
        said = ("C has a move that is best whatever the others do, and makes it in every way to settle. Counting went through every "
                "mix of moves the other two could make, so there is no other way to settle.")
        for claim, status in (([">", "2/5"], "supported"), ([">", "3/5"], "counterexample")):
            with self.subTest(claim=claim):
                evidence = run(three(claim, strict))
                self.assertEqual(evidence.status, status, evidence.details.get("says"))
                self.assertIn(said, evidence.details["says"])
                self.assertEqual(evidence.details["shows"]["looked"]["fixed"], [2])
        # Where c2 is only as good as c1 in one cell, c may mix, and the claim stays undecided: strictly best only, never weakly.
        weak = lambda m, r, c: int(c == "c2" or m == r == "H")
        self.assertEqual(run(three([">", "2/5"], weak)).status, "inconclusive")
        # Three-way pennies and the cafés, where nobody has such a move, stay undecided too.
        self.assertEqual(run(dict(me="me", claim=[">", "1/10"], table=dict(moves={s: ["H", "T"] for s in ("me", "b", "c")}, pays=rows(
            {s: ["H", "T"] for s in ("me", "b", "c")}, lambda m, b, c: (int(m == b), int(b == c), int(c != m)))))).status, "inconclusive")
        self.assertEqual(once(CAFES).status, "inconclusive")

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_if_only_just_comes_with_as_many_digits_as_show_the_difference(self):
        # Luck of 1 in a prime of 30 digits, twice in a row, adds 1 in about 1e60 to the 350 you get: no 30 places show it, so it
        # says so, never "you get 350" against 350.
        q = 10**30 - 11
        game = efg(["me", "rival"], ['p "" 1 1 "" { "a" "b" } 0', f'c "" 1 "" {{ "rare" 1/{q} "usual" {q - 1}/{q} }} 0',
                                     f'c "" 2 "" {{ "rarer" 1/{q} "usual" {q - 1}/{q} }} 0', 't "" 1 "" { 351 0 }', 't "" 2 "" { 350 0 }',
                                     't "" 3 "" { 350 0 }', 'p "" 2 1 "" { "x" "y" } 0', 't "" 4 "" { 0 1 }', 't "" 5 "" { 0 0 }'])
        evidence = run(dict(me="me", claim=[">", 350], game=game))
        self.assertEqual(evidence.status, "supported", evidence.details.get("says"))
        self.assertIn("So you end up above 350, if only just: what you get differs from it only past the 30th place after the point.",
                      evidence.details["says"])
        self.assertEqual([(openspiel._told([F(*pair)], 350) or [None])[0] for pair in ((3500004, 10000), (34999999, 100000), (350, 1))],
                         ["350.0004", "349.99999", None])
        self.assertEqual(openspiel._told([F(1234567891, 1000000)], F(1234567, 1000)), ("1,234.568", "1,234.567"))
        # Two ends, each told from the limit and from each other.
        self.assertEqual(openspiel._told([F(34999997, 100000), F(35000004, 100000)], 350), ("349.99997 to 350.00004", "350"))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_learned_way_with_nothing_left_to_gain_never_says_more_than_0(self):
        # small_cases.py, col gets 0 whatever happens: learning's way has gains of 0, and it said "nobody can gain by more than 0".
        says = run(dict(me="me", table=COL_ZERO)).details["says"]
        self.assertNotIn("more than 0,", says)
        self.assertIn("In 3 of them nobody can gain by changing alone, counted exactly; in the other one, nobody can gain either by "
                      "learning's own numbers after 10,000 rounds, but counting did not check it.", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_game_only_learning_answers_reads_the_same_on_every_computer(self):
        # Learning's numbers reach the evidence rounded to six digits, from CFR+ in floating point, whose last bits may differ where
        # another compiler builds OpenSpiel. The review's card game is pinned here, so that the Linux run shows whether they match.
        evidence = run(dealt())
        self.assertEqual(evidence.details["shows"]["looked"], dict(counted=False, plans=[None, None], rounds=2122, long=False, why="plans"))
        self.assertEqual(evidence.details["says"], (
            'Where it settles: you: (card 0) y 65% of those times, otherwise z; (card 1) y 5% of those times, otherwise z; '
            '(card 2) y 48% of those times, otherwise z; (card 3) almost always y; (card 4) y 86% of those times, otherwise '
            'z; (card 5) almost always z; and at 6 more places; rival: (card 0 after 2) almost always u; (card 1 after 2) u '
            '25% of those times, otherwise v; (card 2 after 2) almost always u; (card 3 after 2) almost always u; (card 4 '
            'after 2) v 43% of those times, otherwise w; (card 5 after 2) almost always w; and at 18 more places. You get '
            '-0.8129. Nobody can gain by changing alone by more than 2.175e-05, after 2,122 rounds of learning. The game has '
            'too many plans to go through them all, so there may be other places to settle besides the ones found by '
            'learning. What one side gains the other loses, so every way to settle gives each side the same.'
            " " + openspiel.RISK))
        self.assertEqual(evidence.details["settles"][0]["play"], json.loads(
            '[[3.63692e-06,0.646865,0.353132],[0.796032,0.201155,0.00281359],[0.999997,1.47984e-07,2.78234e-06],[1.0,'
            '1.47984e-07,1.47984e-07],[3.4223e-06,0.517685,0.482311],[1.47984e-07,1.0,1.47984e-07],[0.25094,0.74906,'
            '3.34902e-07],[0.855851,0.0312824,0.112867],[1.47984e-07,4.22748e-06,0.999996],[1.0,1.47984e-07,1.47984e-07],'
            '[0.999993,5.67682e-06,1.60978e-06],[4.51769e-07,0.999999,1.47984e-07],[0.999999,1.47984e-07,5.54357e-07],'
            '[2.34188e-06,0.763393,0.236605],[0.99999,2.82083e-07,9.81066e-06],[3.86665e-06,0.43438,0.565616],[0.0653261,'
            '0.873856,0.0608174],[0.999998,1.47984e-07,1.62282e-06],[7.67713e-07,6.1594e-06,0.999993],[0.417772,0.360977,'
            '0.221251],[9.68899e-06,0.999989,8.17401e-07],[0.0827336,0.233218,0.684049],[0.999997,9.62046e-07,2.32742e-06],'
            '[1.47984e-07,2.10363e-07,1.0],[1.47984e-07,1.94933e-06,0.999998],[0.860943,0.128137,0.0109203],[5.37046e-07,'
            '0.999999,1.47984e-07],[0.675882,0.324118,1.47984e-07],[2.63338e-07,2.66429e-06,0.999997],[1.47984e-07,'
            '1.47984e-07,1.0],[0.229872,0.770128,1.47984e-07],[0.00208891,0.126643,0.871268],[0.190498,0.809502,1.47984e-07],'
            '[1.47984e-07,1.47984e-07,1.0],[0.57542,0.424579,3.17319e-07],[0.972611,1.47984e-07,0.0273884],[6.28793e-07,'
            '1.47984e-07,0.999999],[5.4477e-06,0.0491304,0.950864],[3.02446e-06,0.48412,0.515877],[2.73598e-06,0.999997,'
            '1.47984e-07],[2.05234e-06,0.860542,0.139456],[3.40785e-07,1.47984e-07,1.0],[3.27206e-06,0.356741,0.643256],'
            '[3.49779e-07,1.0,1.47984e-07],[1.22493e-06,0.465886,0.534113],[1.02926e-05,0.5704,0.42959],[1.47984e-07,'
            '0.00728001,0.99272],[1.47984e-07,0.251282,0.748718]]'))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_long_line_of_luck_on_top_never_makes_the_sums_below_it_long(self):
        import fractions
        from formalgen.solvers import _openspiel_run as child
        # 97 chances of 1 in a 30-digit prime, then 64 places to choose: every path below carries 2,912 digits. Worked down from
        # the top, every sum below them took a gcd of two numbers of thousands of digits; for a game like it with six ranged
        # numbers, 13 solves, that was 13.5 seconds of the process past what short numbers took. Worked back from the endings,
        # with learning's play in floats, the sums below carry only the luck below them.
        with patch.object(openspiel, "DIGITS", 100_000):
            work = openspiel.job(openspiel.binding(spine(97, 6)))
        long, real = [0], math.gcd

        def gcd(*numbers):
            long[0] += min(abs(x).bit_length() for x in numbers) > 3_000
            return real(*numbers)
        counting = types.SimpleNamespace(**{name: getattr(math, name) for name in dir(math) if not name.startswith("_")} | dict(gcd=gcd))
        with patch.object(fractions, "math", counting):
            child.solve(work, work["variants"][0])
        self.assertLess(long[0], 20)  # 846 before, worked down from the top.
        self.assertEqual(work["variants"][0]["digits"], 2_912)
        # The same numbers as worked down from the top, to the last digit.
        tree = child.Tree(work, work["variants"][0])
        play, _ = tree.backward()
        self.assertEqual(tree.back(play), tree.values(play))
        self.assertEqual([tree.back(play, k) for k in range(2)], [tree.best(play, k)[0] for k in range(2)])


class RareMoves(unittest.TestCase):
    """A side that gets to move rarely is told how rarely; never is said only where no way down comes to a choice of its."""

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_side_that_moves_rarely_is_told_how_rarely_never_that_it_never_moves(self):
        says = once(STOPPING).details["says"]
        self.assertIn("to a it answers only rarely, as it gets to move about once in 330,000 nights, and you get 0", says)
        self.assertIn("to b it answers only rarely, as it gets to move about once in 330,000 nights, and you get 1", says)
        self.assertNotIn("never", says)
        # Two others, in turn: one of them gets to move about once in 250,000, at one of four stops.
        says = run(stopping(1_000_003, 4, ("me", "b", "c"))).details["says"]
        self.assertIn("to a they answer only rarely, as they get to move about once in 250,000, and you get 0", says)
        self.assertNotIn("never", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_side_that_moves_twice_on_one_way_down_has_got_to_move_once(self):
        # Luck of 1 in 1,000,003 gives the rival a choice, and after x a second one, which it takes: it gets to move once in
        # 1,000,003, though its two places are reached once in 1,000,003 each.
        lines = ['p "" 1 1 "" { "a" "b" } 0']
        for mine in range(2):
            lines += [f'c "" {mine + 1} "" {{ "storm" 1/1000003 "calm" 1000002/1000003 }} 0', 'p "" 2 1 "first" { "x" "y" } 0',
                      'p "" 2 2 "second" { "u" "v" } 0', f't "" {1 + 4 * mine} "" {{ 0 3 }}', f't "" {2 + 4 * mine} "" {{ 0 2 }}',
                      f't "" {3 + 4 * mine} "" {{ 0 1 }}', f't "" {4 + 4 * mine} "" {{ {mine} 0 }}']
        says = run(dict(me="me", game=efg(["me", "rival"], lines))).details["says"]
        self.assertIn("to a it answers only rarely, as it gets to move about once in 1 million, and you get 0", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_chance_too_small_for_a_float_is_never_taken_for_none(self):
        # Twelve chances of 1 in 10^29 in a row before the rival moves: once in 10^348, which a float holds as 0.
        tiny, rest = "1/1" + "0" * 29, "9" * 29 + "/1" + "0" * 29
        lines = ['p "" 1 1 "" { "a" "b" } 0']
        for mine in range(2):
            lines += [f'c "" {12 * mine + step + 1} "" {{ "on" {tiny} "off" {rest} }} 0' for step in range(12)]
            lines += ['p "" 2 1 "r" { "x" "y" } 0', f't "" {1 + 4 * mine} "" {{ {1 + mine} 0 }}', f't "" {2 + 4 * mine} "" {{ 0 {1 + mine} }}']
            lines += [f't "" {3 + 4 * mine} "" {{ {mine} {1 - mine} }}'] * 12
        evidence = run(dict(me="me", game=efg(["me", "rival"], lines)))
        # A float would hold the rival's reach as 0, so the least float above 0 stands for it, and the form says rarely too.
        self.assertEqual(evidence.details["shows"]["places"][0]["reach"][1], 5e-324)
        self.assertIn("to a it answers only rarely, as it gets to move about once in 10^348, and you get 0", evidence.details["says"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_places_too_rare_to_name_one_by_one_are_named_where_together_they_are_not(self):
        # Three places of the rival, each reached 6 times in 100,000: none is named alone, but together play comes to one of
        # them about once in 5,600, so what it does there is said.
        lines = ['p "" 1 1 "" { "a" "b" } 0']
        for mine in range(2):
            lines.append(f'c "" {mine + 1} "" {{ "to 0" 6/100000 "to 1" 6/100000 "to 2" 6/100000 "on" 99982/100000 }} 0')
            for k in range(3):
                lines += [f'p "" 2 {k + 1} "r{k}" {{ "x" "y" }} 0', f't "" {1 + 3 * mine} "" {{ {1 + mine} 0 }}', f't "" {2 + 3 * mine} "" {{ 0 {1 + mine} }}']
            lines.append(f't "" {3 + 3 * mine} "" {{ {mine} {1 - mine} }}')
        says = run(dict(me="me", game=efg(["me", "rival"], lines))).details["says"]
        self.assertIn("to a it answers (r0) y; (r1) y; (r2) y, and you get 0", says)
        self.assertNotIn("never", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_everyone_chooses_rarely_the_way_to_settle_says_how_rarely(self):
        says = once(STORM).details["says"]
        self.assertIn("Where it settles: choices come up only rarely, about once in 1 million.", says)
        self.assertIn("It settles there in 2 ways that differ only in moves made rarely, about once in 1 million.", says)
        self.assertIn("to a it answers only rarely, as it gets to move about once in 1 million, and you get 1", says)
        self.assertNotIn("nobody", says.split("Nobody can gain")[0])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_never_is_said_where_play_never_comes(self):
        says = once(LEFT).details["says"]
        self.assertIn("to left it answers nothing, as it never gets to move, and you get 2", says)
        self.assertIn("It settles there in 2 ways that differ only in moves nobody gets to make.", says)
        self.assertIn("to stay out it answers nothing, as it never gets to move", once(ENTRY).details["says"])

    def test_how_rarely_is_said_in_words(self):
        once_in = openspiel._once
        self.assertEqual(once_in(math.log10(1 - (1 - F(1, 1_000_000_007)) ** 60)), "about once in 17 million")
        self.assertEqual(once_in(-5.99999), "about once in 1 million")
        self.assertEqual(once_in(-4.5, "nights"), "about once in 32,000 nights")
        self.assertEqual(once_in(-9.4), "about once in 2.5 billion")
        self.assertEqual(once_in(-14.99), "about once in 980 trillion")
        self.assertEqual(once_in(-15), "about once in 10^15")
        self.assertEqual(once_in(-348.2, "kicks"), "about once in 10^348 kicks")



class TheThirdPass(unittest.TestCase):
    """What the review's third pass found, each held by a test that fails without its fix, on the review's own input."""

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_every_way_alike_but_for_rare_moves_is_judged_and_what_you_get_is_said_from_least_to_most(self):
        # The dispute's three ways are one group, as they differ only once in ten million times; but in them you get 349.999975,
        # 350.000035 and 349.99997375, so whether you get more than 350 hangs on where it settles. Which way counting lists first
        # decided it: x first said counterexample, y first supported.
        for first in ("x", "y"):
            evidence = once(dispute(first))
            says = evidence.details["says"]
            with self.subTest(first=first):
                self.assertEqual(evidence.status, "inconclusive")
                self.assertIn("You get 349.99997 to 350.00004. It settles there in 3 ways that differ only in moves made rarely, "
                              "about once in 10 million.", says)
                self.assertIn("So you may or may not end up above 350, depending on where it settles.", says)
                self.assertEqual(sorted(F(row["gets_exact"][0]) for row in evidence.details["settles"]),
                                 [F("349.99997375"), F("349.999975"), F("350.000035")])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_ways_that_differ_where_play_comes_often_are_never_one(self):
        # Row plays T half the time in one way and 1000001/2000001 of the time in the other, at the place play always comes to
        # first: six digits made them one way, "that differ only in moves nobody gets to make", and the claim a counterexample.
        for first in ("T", "B"):
            evidence = once(segment(first))
            says = evidence.details["says"]
            with self.subTest(first=first):
                self.assertEqual(evidence.status, "inconclusive")
                self.assertIn("It can settle in 2 ways", says)
                self.assertRegex(says, r"\(1\) .*, and you get 1,000,000; \(2\) .*, and you get 1,000,000\.5\.")
                self.assertNotIn("nobody gets to make", says)
                self.assertIn("So you may or may not end up above 1,000,000, depending on where it settles.", says)
        # In the tree the review drew, with no payoff tuned, two ways differ at r17, which play comes to 6 times in 7. Ways of
        # one group now have the same exact shares wherever play comes more than once in a million, and "nobody gets to make"
        # is said only where it never comes to where they differ.
        places = once(DRAWN).details["shows"]["places"]
        for a, b in combinations(range(len(places)), 2):
            if places[a]["group"] != places[b]["group"]:
                continue
            differ = [s for s, (x, y) in enumerate(zip(places[a]["fractions"], places[b]["fractions"])) if x != y]
            with self.subTest(ways=(a, b)):
                self.assertTrue(all(places[a]["reach"][s] <= 1e-6 for s in differ), differ)
                if places[a]["apart"] is None:
                    self.assertTrue(all(places[a]["reach"][s] == 0 for s in differ), differ)
        self.assertEqual(len({place["group"] for place in places}), 30)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_ways_whose_moves_read_the_same_are_said_to_differ_where_the_sentence_does_not_show(self):
        # Ways are told apart by their exact shares, so two can be written alike. In the segment game row plays T half the time
        # in one and 1000001/2000001 of the time in the other, both "T 50% of the time". The sentence says why they are two.
        note = ("In ways (1) and (2) the moves read the same: they differ only at places left out above, or by less than the whole "
                "percents written.")
        for first in ("T", "B"):
            with self.subTest(first=first):
                self.assertIn(note, once(segment(first)).details["says"])
        # Two ways in which nobody mixes can read the same too, where the list of your places is cut short: here they differ
        # only at m6, which play comes to one time in seven and the sentence leaves to "and at 1 more place".
        evidence = once(blind(leaves=7, seed=29))
        says, shows = evidence.details["says"], evidence.details["shows"]
        self.assertIn(note, says)
        self.assertEqual(says.count("and at 1 more place; rival"), 3)
        ways, places = openspiel._ways(shows["places"], shows["me"]), shows["places"]
        first, second = (places[ways[k][0]]["fractions"] for k in (0, 1))
        self.assertEqual([shows["sets"][s]["label"] for s, (x, y) in enumerate(zip(first, second)) if x != y], ["m6"])
        # Where the ways listed read differently, nothing of the kind is said.
        says = once(dispute(q=4)).details["says"]
        self.assertIn("It can settle in 3 ways", says)
        self.assertNotIn("read the same", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_one_way_where_every_side_has_a_best_move_is_checked_or_not_claimed(self):
        from formalgen.solvers import _openspiel_run as child
        # A line of chances of 1 in a 30-digit prime, so counting's numbers are long and every step is paid for; below it you
        # choose a or b and the rival x or y, neither seeing the other, and a and x are best whatever happens. The search for
        # best moves paid from the ledger and kept nothing back, so where it took the last of it, the one way it found could
        # not be checked: no way to show, and still "each has a move that is best". On every allowance, the one way is checked
        # wherever it is claimed.
        q = 100000000000000000000000000331
        lines = [line for step in range(4) for line in (f'c "" {step + 1} "" {{ "s" 1/{q} "g" {q - 1}/{q} }} 0', 't "" 1 "" { 0 0 }')]
        lines += ['p "" 1 1 "" { "a" "b" } 0', 'p "" 2 1 "" { "x" "y" } 0', 't "" 2 "" { 1 1 }', 't "" 3 "" { 1 0 }',
                  'p "" 2 1 "" { "x" "y" } 0', 't "" 4 "" { 0 1 }', 't "" 5 "" { 0 0 }']
        work = openspiel.job(openspiel.binding(dict(me="me", game=efg(["me", "rival"], lines))))
        self.assertGreater(work["variants"][0]["digits"], 100)
        claimed = 0
        for allowance in range(0, 1200, 3):
            with patch.object(child, "LEDGER", (allowance, allowance, allowance)):
                found = child.solve(work, work["variants"][0], full=False)
            if found["looked"].get("unique"):
                claimed += 1
                with self.subTest(allowance=allowance):
                    self.assertIn([[1, 0], [1, 0]], [place["play"] for place in found["places"]])
        self.assertGreater(claimed, 0)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_search_where_nobody_mixes_compares_each_combination_once_for_each_side(self):
        from formalgen.solvers import _openspiel_run as child
        # The review's cost_pure: at each combination of plans the search for ways nobody mixes went through every plan of every
        # side, cells times all plans, and nothing counted it; with six ranged numbers that was 162 s of the process. What each
        # side can get at most against each choice of the others is now worked out in one pass, and each combination compared
        # with it once: two steps for each side at each combination, and each is counted.
        work = openspiel.job(openspiel.binding(blind()))
        tree = child.Tree(work, work["variants"][0])
        counted = child.Counted(tree)
        cells = len(counted.grid)
        self.assertEqual((cells, [len(p) for p in counted.plans]), (2048, [64, 32]))
        grid = dict(counted.grid)
        looked = [0]

        class Grid(dict):
            def __getitem__(self, key):
                looked[0] += 1
                return dict.__getitem__(self, key)
        counted.grid = Grid(grid)
        tree.ledger = child.Ledger(0, 0, 10**9)
        found, _, _, how = counted.search(child.Budget(0, 0))
        # Two passes over the combinations, and one to set out the table of mixes for the two sides, which has two numbers at
        # each: before, one look at each combination and one for each plan of each side, 99 in all.
        self.assertLessEqual(looked[0], 4 * cells)
        self.assertEqual(10**9 - tree.ledger.work, 5 * cells)
        self.assertEqual(how["pure"], cells)
        # The same ways as going through every plan of every side at each combination.
        pure = [[{p: 1}, {q: 1}] for p, q in grid
                if all(grid[p, q][0] >= grid[r, q][0] for r in range(64)) and all(grid[p, q][1] >= grid[p, r][1] for r in range(32))]
        self.assertGreater(len(pure), 0)
        self.assertEqual(found, pure)
        # And where the steps run out, it stops and says so: here with room for one pass and half of the other, less what it
        # keeps back to check the ways it finds.
        tree.ledger = child.Ledger(0, 0, 3 * cells)
        counted.grid = grid
        _, _, _, how = counted.search(child.Budget(0, 0))
        self.assertTrue(0 < how["pure"] < cells // 2)
        self.assertEqual((how["cut"], how["every"]), (True, False))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_variant_works_out_from_the_game_only_what_its_numbers_change_and_the_variants_share_their_steps(self):
        from formalgen.solvers import _openspiel_run as child
        # Six ranged numbers make 13 solves. Each variant worked out every combination of plans again, searched with a budget of
        # its own and learned for as many rounds as one alone: 162 s on the review's game. Now a variant adds to the game's count
        # only what its numbers change, the variants share the steps and the rounds, and what each finds is what it found alone.
        work = openspiel.job(openspiel.binding(blind(ranged=6, luck=4)))
        self.assertEqual(len(work["variants"]), 13)
        walked, real = [0], child.Tree.outcome

        def outcome(tree, chosen, visits=None):
            walked[0] += 1
            return real(tree, chosen, visits)
        with patch.object(child.Tree, "outcome", outcome):
            found = child.solve_all(work)
        self.assertEqual(walked[0], 2048)  # The game's own combinations, and none again.
        # Learning in all variants together visits no more places than in one that learned alone.
        size = len(work["shape"])
        self.assertEqual(size, 139)
        self.assertLessEqual(sum(row["rounds"] for row in found["variants"]) * size, child.WORK)
        for variant, row in zip(work["variants"][1:], found["variants"]):
            with self.subTest(variant=(row["name"], row["end"])):
                tree = child.Tree(work, variant)
                tree.ledger = child.Ledger(0, 0)
                self.assertEqual(child.Counted(tree, child.Counted(child.Tree(work, work["variants"][0]))).grid, child.Counted(tree).grid)
                alone = child.solve(work, variant, full=False)
                self.assertEqual({k: v for k, v in row.items() if k not in ("name", "end")}, alone)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_variant_never_counts_again_what_the_game_had_too_many_places_or_operations_to_count(self):
        from formalgen.solvers import _openspiel_run as child
        work = openspiel.job(openspiel.binding(blind(ranged=6)))
        walked, real = [0], child.Tree.outcome

        def outcome(tree, chosen, visits=None):
            walked[0] += 1
            return real(tree, chosen, visits)
        # Too many places to visit, or too many operations for the game's share, which is larger than a variant's: either way
        # the variants, which have the same plans and the same places, never try again. Only numbers too long for the game can
        # be shorter in a variant, which then counts on its own.
        for limit in (patch.object(child, "COUNT", 2_000), patch.object(child, "EXACT", (20_000, 16_000_000, 6_000_000), create=True)):
            walked[0] = 0
            with self.subTest(limit=limit.attribute), limit, patch.object(child.Tree, "outcome", outcome):
                game = child.Game()
                found = child.solve(work, work["variants"][0], game=game)
                alone = walked[0]
                variants = [child.solve(work, v, full=False, game=game) for v in work["variants"][1:]]
                self.assertFalse(found["looked"]["counted"])
                self.assertGreater(alone, 0)
                self.assertEqual(walked[0], alone)
                self.assertEqual({row["looked"]["counted"] for row in variants}, {False})

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_setting_out_the_mixes_of_each_size_is_paid_for_and_the_variants_share_their_pairs(self):
        from formalgen.solvers import _openspiel_run as child
        # Many small tables cost more to set out than their few pairs cost to try: six sides, five of two moves and one of 256,
        # meet 20,480 tables of two by two. Each size of mix set out for a table now costs BATCH pairs more.
        pennies = [[F(1), F(0)], [F(0), F(1)]], [[F(0), F(1)], [F(1), F(0)]]
        budget = child.Budget(100, 10)
        budget.ledger = child.Ledger()
        found, tried, *_ = child._mixes(*pennies, 2, budget)
        self.assertEqual((len(found), tried, budget.pairs), (1, 1, 100 - 1 - child.BATCH))
        # And the variants share what they may try: four plans each, so 36 pairs of two moves, 16 of three and 1 of four. With
        # room for 45 a variant, each tries those of two and stops; before, each had 30,000 to itself.
        work = openspiel.job(openspiel.binding(blind(leaves=2, sets=2, ranged=6, luck=3)))
        with patch.object(child, "PAIRS", (300_000, 100_000, 30_000, 12 * 45)):
            found = child.solve_all(work)
        self.assertEqual(found["looked"]["pairs"], 53)
        self.assertEqual([row["looked"]["pairs"] for row in found["variants"]], [36] * 12)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_how_likely_play_comes_somewhere_is_worked_out_in_exact_and_decimal_numbers(self):
        from formalgen.solvers import _openspiel_run as child
        # chooses, apart and "once in N" came from the platform's log10 and powers, which no standard rounds the same on every
        # computer: a digit could move where a power lies within a hair of a rounding. Now the chance is added up exactly and
        # turned into a power of 10 in decimal arithmetic, which is the same everywhere.
        def refuse(*_):
            raise AssertionError("the platform's logarithm")
        q = 10**30 - 11
        game = efg(["me", "rival"], ['c "" 1 "" { "a" 1/3 "b" 2/3 } 0', 'p "" 2 1 "" { "x" "y" } 0', 't "" 1 "" { 0 0 }', 't "" 2 "" { 0 1 }',
                                     f'c "" 2 "" {{ "rare" 1/{q} "usual" {q - 1}/{q} }} 0', 'p "" 1 1 "" { "u" "v" } 0', 't "" 3 "" { 1 0 }',
                                     't "" 4 "" { 0 0 }', 't "" 5 "" { 2 2 }'])
        work = openspiel.job(openspiel.binding(dict(me="me", game=game)))
        tree = child.Tree(work, work["variants"][0])
        play = [[F(1, 2), F(1, 2)] for _ in tree.sets]
        mine, theirs = ({s for s, spec in enumerate(tree.sets) if spec["side"] == k} for k in range(2))
        with patch("math.log10", refuse):
            # The rival chooses a third of the time; you once in 1.5 times 10**30.
            self.assertEqual(tree.arrive(play, theirs), -0.477121)
            self.assertEqual(tree.arrive(play, mine), -30.1761)
            self.assertEqual(tree.arrive(play, mine | theirs), -0.477121)
            self.assertEqual((child._power(1, 10**4), child._power(1, 3 * 10**5000)), (-4.0, -5000.48))
            self.assertEqual(openspiel._once(-7.22185, "nights"), "about once in 17 million nights")
            self.assertEqual(openspiel._once(-30.1761), "about once in 10^30")
        # The ledger's weight for long numbers is a square root, never the platform's power function.
        self.assertEqual(child.Ledger(150).weight, 1.5 * math.sqrt(1.5))

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_mix_of_three_moves_at_the_desks_limit_of_digits_stays_within_the_processs_own(self):
        from formalgen.solvers import _openspiel_run as child
        # At 2,872 digits along paths, just under the desk's 3,000, the one way to settle mixes all three moves on both sides.
        # Its shares and what each side gets come to at most 2,814 digits, within the 3,600 (LONGEST bits) the process writes
        # out: counted exactly, and every mix gone through.
        work = openspiel.job(openspiel.binding(bent(11)))
        self.assertEqual(work["variants"][0]["digits"], 2_872)
        found = child.solve(work, work["variants"][0])
        self.assertTrue(found["looked"]["every"])
        self.assertEqual(len(found["places"]), 1)
        way = found["places"][0]
        self.assertEqual([sum(x != "0" for x in shares) for shares in way["fractions"]], [3, 3])
        parts = [int(part) for number in [x for shares in way["fractions"] for x in shares] + way["gets_exact"] for part in number.split("/")]
        self.assertLess(max(abs(part).bit_length() for part in parts), child.LONGEST)
        self.assertGreater(max(len(str(abs(part))) for part in parts), 2_700)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_what_counting_pays_is_its_operations_so_six_sides_cost_six_times_two(self):
        from formalgen.solvers import _openspiel_run as child
        # A place visited was one step, whatever the sides: at an ending of six sides, six products are added up, and a step
        # took 4.9 microseconds here against 2.2 for two sides. The review's six ranged numbers on six sides of six moves
        # with luck under each, 475 places, took 19 s to count once, and 13 times that: more than the 240 s stop. Each ending
        # now costs a step and one operation for each side; adding to a combination from the game's count one for it and one
        # for each side; and so each operation takes about as long whatever the number of sides.
        work = openspiel.job(openspiel.binding(fan()))
        tree = child.Tree(work, work["variants"][0])
        tree.ledger = child.Ledger(0, 0, 10**9)
        counted = child.Counted(tree)
        cells, ends = 3**6, 6 * 4  # Every combination comes to each side's four endings under the move it makes.
        self.assertEqual((len(counted.grid), counted.visits), (cells, cells * (1 + 6 * (2 + 4))))
        self.assertEqual(10**9 - tree.ledger.work, counted.visits + 6 * cells * ends)
        # So the same count with room for twice its places, which was enough, is now refused, and says the game is large.
        tree.ledger = child.Ledger(0, 0, 2 * counted.visits)
        self.assertFalse(child.Counted(tree).ok)
        # A variant whose number sets the chances under two of the moves adds two endings at each combination that comes to
        # them: a third of the combinations, as each side has three moves.
        work = openspiel.job(openspiel.binding(fan(ranged=2)))
        base = child.Tree(work, work["variants"][0])
        base.ledger = child.Ledger(0, 0, 10**9)
        game = child.Counted(base)
        tree = child.Tree(work, work["variants"][1])
        tree.ledger = child.Ledger(0, 0, 10**9)
        again = child.Counted(tree, game)
        self.assertTrue(again.ok)
        self.assertEqual(10**9 - tree.ledger.work, (len(tree.kind) + 2 * 2 * cells // 3) * (1 + 6) + cells)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_answers_to_your_plans_are_paid_for_plan_by_plan(self):
        from formalgen.solvers import _openspiel_run as child
        # The answers to your moves had no account of their own for operations: whatever the others' plans, every one was gone
        # through. Each of your plans now has a share, so where the shares run out the answers say they were cut, and what
        # is found for one plan never hangs on how much the plans before it took.
        work = openspiel.job(openspiel.binding(fan(sides=3, moves=4)))
        full = child.solve(work, work["variants"][0])
        self.assertEqual(len(full["answers"]), 4)
        self.assertEqual({reply["cut"] for reply in full["answers"]}, {False})
        starts, search = [], child.Counted.search

        def counted(self, budget, fixed=None, check=None):
            if fixed and 0 in fixed:
                starts.append(self.tree.ledger.work)
            return search(self, budget, fixed, check)
        with patch.object(child, "EXACT", (20_000_000, 16_000_000, 4 * 5_000), create=True), patch.object(child.Counted, "search", counted):
            short = child.solve(work, work["variants"][0])
        self.assertEqual([reply["cut"] for reply in short["answers"]], [True] * 4)
        self.assertEqual(starts, [5_000] * 4)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_search_for_answers_keeps_back_what_an_answer_costs_not_a_whole_check(self):
        from formalgen.solvers import _openspiel_run as child
        # The search for the others' answers to each of your plans kept back, for each answer it found, the whole check of a way
        # to settle, n + 3 passes through the tree, where an answer is then charged two. In a game of six sides (s6u, 7,509
        # places) that stopped it at 22 answers a plan, where its share pays for 48. It now keeps back what an answer costs;
        # the search for where the game settles keeps back the whole check, as before.
        work = openspiel.job(openspiel.binding(fan(sides=3, moves=4)))
        tree = child.Tree(work, work["variants"][0])
        kept, search = [], child.Counted.search

        def counted(self, budget, fixed=None, **check):
            found = search(self, budget, fixed, **check)
            kept.append(budget.place)
            return found
        with patch.object(child.Counted, "search", counted):
            found = child.solve(work, work["variants"][0])
        self.assertEqual(len(found["answers"]), 4)
        size = len(tree.kind)
        # Two passes through the tree for each answer; for each way to settle six, of two operations at each place, and two of
        # one, which tell it apart from another way of its group.
        self.assertEqual(kept, [tree.check] + [2 * size] * 4)
        self.assertEqual(tree.check, 2 * size * (3 + 4))


def even(digits, sides=("me", "rival")):
    """Rock, paper, scissors, both choosing unseen, with luck below each of the 9 cells at odds of 1 in one number of so many
    digits: every sum counting makes is a fraction over that number, so its numbers have about that many digits."""
    q, rng = 10 ** (digits - 1) + 7, random.Random(3)
    lines, base, end = ['p "" 1 1 "" { "R" "P" "S" } 0'], [[0, -1, 1], [1, 0, -1], [-1, 1, 0]], 0
    for i in range(3):
        lines.append('p "" 2 1 "" { "r" "p" "s" } 0')
        for j in range(3):
            lines.append(f'c "" {3 * i + j + 1} "" {{ "odd" 1/{q} "usual" {q - 1}/{q} }} 0')
            lines += [f't "" {end + 1} "" {{ {rng.randint(-3, 3)} {rng.randint(-3, 3)} }}', f't "" {end + 2} "" {{ {base[i][j]} {-base[i][j]} }}']
            end += 2
    return dict(me="me", game=efg(list(sides), lines))


# Battle of the sexes, behind luck that never brings the storm: the storm's places, with sets of their own for both sides,
# come first in the text, so leaving them out numbers the sets left again.
STORMLESS = ['p "" 1 2 "in the calm" { "a" "b" } 0', 'p "" 2 2 "after calm" { "x" "y" } 0', 't "" 5 "" { 3 1 }', 't "" 6 "" { 0 0 }',
             'p "" 2 2 "after calm" { "x" "y" } 0', 't "" 7 "" { 0 0 }', 't "" 8 "" { 1 3 }']
DEAD = dict(me="me", game=efg(["me", "rival"], [
    'c "" 1 "" { "storm" 0 "calm" 1 } 0', 'p "" 1 1 "in the storm" { "a" "b" } 0', 'p "" 2 1 "after storm" { "x" "y" } 0',
    't "" 1 "" { 9 9 }', 't "" 2 "" { 0 0 }', 'p "" 2 1 "after storm" { "x" "y" } 0', 't "" 3 "" { 0 0 }', 't "" 4 "" { 9 9 }'] + STORMLESS))
CALM = dict(me="me", game=efg(["me", "rival"], ['p "" 1 1 "in the calm" { "a" "b" } 0', 'p "" 2 1 "after calm" { "x" "y" } 0',
                                                't "" 1 "" { 3 1 }', 't "" 2 "" { 0 0 }', 'p "" 2 1 "after calm" { "x" "y" } 0',
                                                't "" 3 "" { 0 0 }', 't "" 4 "" { 1 3 }']))


class TheFourthPass(unittest.TestCase):
    """What the review's fourth pass found, of e5d03da: each allowance bounded a phase of the work, never their sum."""

    @staticmethod
    def spent(work):
        """The job solved, and all it spent from its purse: what each solve does once, and every tick paid besides."""
        from formalgen.solvers import _openspiel_run as child
        accounts, opened = [], child.Account.__init__

        def account(self, ticks=math.inf):
            opened(self, ticks)
            self.opened = ticks
            accounts.append(self)
        with patch.object(child.Account, "__init__", account):
            found = child.solve_all(work)
        once = sum(child._once(work, variant) for variant in work["variants"])
        return found, once + sum(a.opened - a.left for a in accounts if a.opened != math.inf)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_every_kind_of_work_pays_from_one_purse_so_the_whole_job_never_spends_more(self):
        from formalgen.solvers import _openspiel_run as child
        # The review's both_12900_12_27: 13,299 places and 13 solves, within every allowance, took 80.6 s of child CPU, as
        # learning, its measure of what is left to gain, counting, the variants and the answers each had one of their own.
        # They now all pay from one purse, weighed at what each was measured to cost at most, so the whole job is bounded.
        work = openspiel.job(openspiel.binding(fan(sides=3, moves=4, ranged=2)))
        found, whole = self.spent(work)
        self.assertLessEqual(whole, child.PURSE)
        smaller = {}
        for part in (3, 100, 300):
            with self.subTest(purse=whole // part), patch.object(child, "PURSE", whole // part, create=True):
                smaller[part], spent = self.spent(work)
                self.assertLessEqual(spent, whole // part)
        # A smaller purse makes every kind of work do less: learning's rounds, in the game and in each variant; the answers;
        # and at last counting itself, of the game and of its variants.
        self.assertGreater(found["rounds"], smaller[3]["rounds"])
        self.assertGreater(smaller[3]["rounds"], smaller[100]["rounds"])
        self.assertGreater(found["variants"][0]["rounds"], smaller[100]["variants"][0]["rounds"])
        self.assertEqual(({reply["cut"] for reply in found["answers"]}, {reply["cut"] for reply in smaller[100]["answers"]}), ({False}, {True}))
        least = smaller[300]
        self.assertEqual((least["looked"]["counted"], {row["looked"]["counted"] for row in least["variants"]}), (False, {False}))
        # Learning takes at most LEARNING of a solve's ticks, at ROUND for each place and side, round after round, beyond its
        # first round, which is paid for with what the solve does once.
        tree = child.Tree(work, work["variants"][0])
        with patch.object(child, "PURSE", whole // 100, create=True):
            share = child._shares(work)[0]
        self.assertLessEqual((smaller[100]["rounds"] - 1) * tree.live * tree.n * child.ROUND, child.LEARNING * share)
        # And a purse that cannot pay for what each solve does once is refused in plain words, before anything is done.
        with patch.object(child, "PURSE", sum(child._once(work, v) for v in work["variants"]), create=True):
            with self.assertRaisesRegex(child.Plain, "too large to solve at every end of its ranges"):
                child.solve_all(work)

    def test_a_number_s_length_is_paid_for_from_ten_digits(self):
        from formalgen.solvers import _openspiel_run as child
        # Below 31 digits a number's length was free, yet the review measured operations on 30 digits at 2.3 times the cost of
        # those on one, and on 10 at 1.3 times. From 10 digits an operation now costs 1/25 more for every digit, 1.8 times as
        # much at 30, and past 30 long operations add their own.
        one, ten, twenty, thirty, more = (child.Ledger(digits).ticks(1) for digits in (1, 10, 20, 30, 40))
        self.assertEqual(one, ten)
        self.assertAlmostEqual(twenty / ten, 1.4)
        self.assertAlmostEqual(thirty / ten, 1.8)
        self.assertGreater(more, thirty)
        # The same count, of chances of 25 digits against chances of 2, takes as many operations and 1.6 times the ticks.
        paid = {}
        for digits in (2, 25):
            work = openspiel.job(openspiel.binding(even(digits)))
            self.assertEqual(work["variants"][0]["digits"], digits)
            tree = child.Tree(work, work["variants"][0])
            tree.ledger = child.Ledger(digits, 0, math.inf, child.Account(10**9))
            self.assertTrue(child.Counted(tree).ok)
            paid[digits] = 10**9 - tree.ledger.account.left
        self.assertAlmostEqual(paid[25] / paid[2], 1.6)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_places_under_a_chance_of_0_are_left_out_of_learning(self):
        from formalgen.solvers import _openspiel_run as child
        # A branch under a chance of 0 was never counted, yet learning went through every place of it, round after round: the
        # review's 12,973 dead places of 13,299 took 46.7 s. OpenSpiel is now given the game without them, its sets numbered
        # again as it needs, and plays a set found only there evenly, as it would where play never comes.
        work = openspiel.job(openspiel.binding(DEAD))
        variant = work["variants"][0]
        self.assertNotIn("storm", variant["efg"].split("\n")[1])
        self.assertNotIn('"in the storm"', variant["efg"])
        self.assertIn('p "" 1 1 "in the calm"', variant["efg"])
        self.assertEqual(variant["numbers"], [None, None, 1, 1])
        self.assertIn('"in the storm"', work["game"])
        tree = child.Tree(work, variant)
        self.assertEqual((len(tree.kind), tree.live), (15, 8))
        found = child.solve_all(work)
        self.assertEqual(found["efg"], work["game"])
        self.assertEqual(found["learned"]["play"][:2], [[0.5, 0.5], [0.5, 0.5]])
        # What each side gets where it settles is as in the same game without the storm.
        calm = child.solve_all(openspiel.job(openspiel.binding(CALM)))
        self.assertEqual({tuple(place["gets"]) for place in found["places"]}, {tuple(place["gets"]) for place in calm["places"]})
        evidence = run(DEAD)
        self.assertIn('"in the storm"', evidence.details["game"])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_game_counting_had_no_room_for_says_so_not_that_it_has_too_many_plans(self):
        from formalgen.solvers import _openspiel_run as child
        # A game refused only for its operations was told "The game has too many plans to go through them all", even with
        # four plans a side.
        binding = fan(sides=3, moves=4)
        with patch.object(child, "EXACT", (1_000, 16_000_000, 12_000_000), create=True):
            found = child.solve_all(openspiel.job(openspiel.binding(binding)))
        self.assertEqual((found["looked"]["counted"], found["looked"]["plans"]), (False, [4, 4, 4]))
        with patch.object(openspiel, "_isolated", return_value=found):
            says = run(binding).details["says"]
        self.assertIn("Working out what every combination of plans gives would take more work than counting may do, so there may "
                      "be other places to settle besides the ones found by learning and by working back from the endings.", says)
        self.assertNotIn("too many plans", says)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_an_end_of_a_range_that_was_never_counted_says_so(self):
        from formalgen.solvers import _openspiel_run as child
        # Where a variant's share ran out before it was counted, it still read "With n0 at 0.8 you get 4.377", as if counted:
        # only a variant counted and then cut said it had stopped early.
        binding = fan(sides=3, moves=4, ranged=2)
        with patch.object(child, "EXACT", (20_000_000, 1_000, 12_000_000), create=True):
            found = child.solve_all(openspiel.job(openspiel.binding(binding)))
        self.assertTrue(found["looked"]["counted"])
        self.assertEqual({(row["looked"]["counted"], row["looked"]["why"]) for row in found["variants"]}, {(False, "work")})
        with patch.object(openspiel, "_isolated", return_value=found):
            says = run(binding).details["says"]
        self.assertIn("At both 0.5 and 1.5, counting was not done, as working out what every combination of plans gives would "
                      "take more work than counting may do, so there may be more ways to settle.", says)


def jump(you=198, deep=200):
    """The deepest tree for OpenSpiel's measure of what is left to gain: luck picks left or right. Left, the rival moves you
    times, then you at your set; right, you at that set at once, and below its first move you again at every place down to deep.
    Your best answer at the set is weighed from both places in it, so the measure goes down left, then from the set on the right
    down again."""
    lines, number = ['c "" 1 "" { "left" 1/2 "right" 1/2 } 0'], [0]

    def end(a, b):
        number[0] += 1
        return f't "" {number[0]} "" {{ {a} {b} }}'
    stops = []
    for j in range(you):
        lines.append(f'p "" 2 {j + 1} "t{j}" {{ "on" "off" }} 0')
        stops.append(end(j % 3, 2 + j % 5))
    lines += ['p "" 1 1 "set" { "a" "b" } 0', end(3, 1), end(0, 4)] + stops[::-1] + ['p "" 1 1 "set" { "a" "b" } 0']
    stops = []
    for i in range(deep - 2):
        lines.append(f'p "" 1 {i + 2} "u{i}" {{ "on" "off" }} 0')
        stops.append(end(i % 4, (i * 7) % 5))
    lines += [end(9, 9)] + stops[::-1] + [end(2, 2)]
    return dict(me="me", game=efg(["me", "rival"], lines))


def zigzag(sets, deep=199):
    """Information sets in a chain, for OpenSpiel's measure of what is left to gain: luck picks one of sets + 1 branches. In
    branch 0 the rival moves down to deep, then you choose at set 1; in branch j you choose at sets 1 to j at once, a going on,
    then the rival moves down to deep, then you choose at set j + 1, but for the last branch, which ends there. Your best answer
    at set 1 is weighed from its place deep in branch 0 and from those at the top of the others; down branch 1 that comes to set
    2, deep there and at the top of the rest; and so on: sets + 1 descents of about deep, one inside the other."""
    lines, numbers, rival = ['c "" 1 "" { ' + " ".join(f'"b{j}" 1/{sets + 1}' for j in range(sets + 1)) + " } 0"], {}, [0]

    def end(a, b):
        numbers.setdefault((a, b), len(numbers) + 1)
        return f't "" {numbers[a, b]} "" {{ {a} {b} }}'

    def down(start, stop, then):
        """The rival from depth start to stop - 1, each place a set of its own, on going down and off ending; then the rest."""
        stops = []
        for _ in range(start, stop):
            rival[0] += 1
            lines.append(f'p "" 2 {rival[0]} "r{rival[0]}" {{ "on" "off" }} 0')
            stops.append(end(rival[0] % 7, 3 + rival[0] % 5))
        then()
        lines.extend(reversed(stops))

    def last(i, tag):
        return lambda: lines.extend([f'p "" 1 {i} "s{i}" {{ "a" "b" }} 0', end(10 + i, tag), end(20 + i, tag + 1)])

    down(1, deep - 1, last(1, 1))
    for j in range(1, sets + 1):
        stops = []
        for i in range(1, j + 1):
            lines.append(f'p "" 1 {i} "s{i}" {{ "a" "b" }} 0')
            stops.append(end(30 + i, 40 + j))
        if j < sets:
            down(j + 1, deep - 1, last(j + 1, 50 + 2 * j))
        else:
            down(j + 1, deep, lambda: lines.append(end(99, 99)))
        lines.extend(reversed(stops))
    return dict(me="me", game=efg(["me", "rival"], lines))


def unanswered(ways=3):
    """You stay out, and nobody else moves, or go in, where luck picks one of ways places and b and c each choose there, each
    seeing only the place: so each has 2**ways plans, and every combination of them answers your staying out alike."""
    lines = ['p "" 1 1 "you" { "out" "in" } 0', 't "" 1 "" { 1 1 1 }', 'c "" 1 "" { ' + " ".join(f'"w{i}" 1/{ways}' for i in range(ways)) + ' } 0']
    end = 1
    for i in range(ways):
        lines.append(f'p "" 2 {i + 1} "b{i}" {{ "x" "y" }} 0')
        for b in range(2):
            lines.append(f'p "" 3 {i + 1} "c{i}" {{ "x" "y" }} 0')
            for c in range(2):
                end += 1
                lines.append(f't "" {end} "" {{ {(i + b + c) % 3} {b + c} {2 - b - c} }}')
    return dict(me="me", game=efg(["me", "b", "c"], lines))


class TheFifthPass(unittest.TestCase):
    """What the review's fifth pass found, of baaee48: the purse still did not bound the total, as a combination of plans was
    worked out before it was paid for and a long number was paid for once a step, whatever the step's operations."""

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_a_combination_of_plans_is_never_worked_out_before_it_is_paid_for(self):
        from formalgen.solvers import _openspiel_run as child
        # The review's bigcell_112_384: six sides, 6,845 places, 2,918 digits. A combination was worked out first and paid for
        # after, so the one counting could not pay for was worked out anyway: 65.5 s of 99.1 s were paid for by nothing.
        work = openspiel.job(openspiel.binding(chance_tree(6)))
        variant = work["variants"][0]
        tree = child.Tree(work, variant)
        cells = [[tree.plans(k)[c] for k, c in enumerate(cell)] for cell in product(*(range(len(tree.plans(k))) for k in range(tree.n)))]
        costs = [(places, places + tree.n * ends) for places, ends in map(tree.path, cells)]
        outcome, path = child.Tree.outcome, child.Tree.path
        for name, steps, work_, worked in (("long", 0, math.inf, 0), ("operations", 10**12, 1, 0),
                                           ("three paid for", 10**12, sum(w for _, w in costs[:3]), 3),
                                           ("all paid for", 10**12, math.inf, len(cells))):
            calls = dict(outcome=0, path=0)

            def counting(self, *args, which, real):
                calls[which] += 1
                return real(self, *args)
            tree.ledger = child.Ledger(variant["digits"], steps, work_, child.Account(10**12))
            with patch.object(child.Tree, "outcome", lambda self, *a: counting(self, *a, which="outcome", real=outcome)), \
                    patch.object(child.Tree, "path", lambda self, *a: counting(self, *a, which="path", real=path)):
                counted = child.Counted(tree)
            with self.subTest(ledger=name):
                self.assertEqual(calls["outcome"], worked)
                self.assertEqual(counted.ok, worked == len(cells))
                # Where even the dearest combination can be paid for, each is gone through once, its arithmetic and all.
                if worked == len(cells):
                    self.assertEqual(calls["path"], 0)
        # No combination costs more than the dearest the tree allows.
        most = tree.dearest()
        self.assertTrue(all(places <= most[0] and work_ <= most[1] for places, work_ in costs))

    def test_a_long_number_weighs_on_every_operation_not_on_every_step(self):
        from formalgen.solvers import _openspiel_run as child
        # The review's long6_26_12_12_6: six sides, every ending under chances of 680 digits. Adding up what six sides get at an
        # ending is six operations on long numbers, yet the length was paid for once a step: 68.3 s of child CPU. Each
        # operation is now weighed by the length, from the long allowance and in ticks.
        ledger = child.Ledger(200, 10**6, math.inf, child.Account(10**9))
        self.assertAlmostEqual(ledger.weight, 2**1.5)
        self.assertTrue(ledger.spend(10, work=70, rate=child.COUNTING))
        self.assertAlmostEqual(ledger.left, 10**6 - 70 * ledger.weight)
        self.assertAlmostEqual(10**9 - ledger.account.left, 70 * (child.COUNTING * ledger.length + ledger.weight * child.LONGER))
        # What is kept for later is kept in operations too.
        self.assertFalse(ledger.spend(1, keep=(ledger.left // ledger.weight)))
        # A whole count pays for every operation it makes: a place visited, and what each side gets at every ending.
        work = openspiel.job(openspiel.binding(chance_tree(6)))
        digits = work["variants"][0]["digits"]
        tree = child.Tree(work, work["variants"][0])
        tree.ledger = child.Ledger(digits, 10**6, math.inf, child.Account(10**12))
        counted = child.Counted(tree)
        self.assertTrue(counted.ok)
        self.assertGreater(counted.work, counted.visits)
        self.assertAlmostEqual((10**6 - tree.ledger.left) / tree.ledger.weight, counted.work)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_the_deepest_tree_the_desk_lets_through_is_measured_to_its_end(self):
        from formalgen.solvers import _openspiel_run as child
        # The review's deep_185_2 came back as "RecursionError": OpenSpiel's measure of what is left to gain goes down the tree
        # in Python, and Python stops at 1,000 calls. The deepest tree the desk lets through is measured to its end, and the
        # limit is put back after.
        work = openspiel.job(openspiel.binding(jump()))
        before = sys.getrecursionlimit()
        with patch.object(child, "PURSE", 4_000_000, create=True):
            found = child.solve_all(work)
        self.assertEqual(sys.getrecursionlimit(), before)
        self.assertTrue(all(math.isfinite(g) for g in found["learned"]["openspiel"]))
        # One move deeper, and the desk refuses it.
        with self.assertRaisesRegex(ValueError, "more than 200 moves deep"):
            openspiel.job(openspiel.binding(jump(deep=201)))
        # Where Python's stack would run out all the same, the reader is told so in plain words.
        from open_spiel.python.algorithms import exploitability
        with patch.object(exploitability, "nash_conv", side_effect=RecursionError("maximum recursion depth exceeded")), \
                patch.object(child, "PURSE", 4_000_000, create=True):
            with self.assertRaisesRegex(child.Plain, "^OpenSpiel cannot measure what is left to gain: the game chains information sets"):
                child.solve_all(work)
        self.assertEqual(sys.getrecursionlimit(), before)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_information_sets_chained_too_deep_to_measure_are_refused_in_words_that_say_what_helps(self):
        from formalgen.solvers import _openspiel_run as child
        # The sixth review: six sets in a chain, each joining a place deep in one branch to one near the top of the next, 199
        # deep, are within what the desk lets through, but OpenSpiel's measure goes down from each in turn and needs 5,489 calls,
        # more than RECURSION. It was refused with "The game is too deep … Leave out moves that change nothing", although it is
        # not deeper than the desk allows, and leaving out moves does not help. The words now say what does.
        before = sys.getrecursionlimit()

        def learned(sets):
            work = openspiel.job(openspiel.binding(zigzag(sets)))
            variant = work["variants"][0]
            return child.learn(variant["efg"], child.Tree(work, variant), 1, variant.get("numbers"))
        with self.assertRaisesRegex(child.Plain, "^OpenSpiel cannot measure what is left to gain: the game chains information sets "
                                    "that each join a place deep in one branch to one near the top of the next, and following "
                                    "the chain runs too deep to measure. Make the tree shallower, or the chain shorter$"):
            learned(6)
        self.assertEqual(sys.getrecursionlimit(), before)
        # Three in a chain need 3,164 calls, and are measured to the end.
        _, gains = learned(3)
        self.assertTrue(gains and all(math.isfinite(g) for g in gains))
        self.assertEqual(sys.getrecursionlimit(), before)

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_no_way_is_found_the_reader_is_told_why_counting_found_none_and_what_the_ends_gave(self):
        from formalgen.solvers import _openspiel_run as child
        # bigcell read only "No way to play was found … There is no answer to show.", although counting was not done, its
        # numbers too long; and the ends of the ranges went unsaid.
        binding = fan(sides=3, moves=4, ranged=2)
        solved = child.solve_all(openspiel.job(openspiel.binding(binding)))
        learned = dict(solved["learned"], gains=[0.25, 0.1, 0.0], place=None, calm=False)
        for looked, said in ((dict(counted=False, why="long"), "Counting was not done, as its numbers are too long to count every "
                                                               "combination of plans exactly."),
                             (dict(counted=False, why="work"), "Counting was not done, as working out what every combination of "
                                                               "plans gives would take more work than counting may do."),
                             (dict(counted=True, cut=True), "Counting stopped before it found one."),
                             (dict(counted=True, open_ties=3), "Where moves pay the same, counting could not check every mix."),
                             (dict(counted=True, at_most_two=True), "Counting found none in which at most two sides mix.")):
            found = dict(solved, places=[], ranges=[], looked=looked, learned=learned)
            with patch.object(openspiel, "_isolated", return_value=found):
                evidence = run(binding)
            with self.subTest(looked=looked):
                self.assertEqual(evidence.status, "inconclusive")
                self.assertIn("a side could still gain 0.25. " + said + " There is no answer to show.", evidence.details["says"])
                self.assertIn(evidence.details["room"]["says"], evidence.details["says"])
                self.assertIn(" at 0.5 ", evidence.details["says"])
                self.assertIn(" at 1.5 ", evidence.details["says"])
        # The form says it in the same words.
        script = ("import {unfound} from './milfoil/web/solvers/openspiel.js';"
                  "process.stdout.write(JSON.stringify(JSON.parse(process.argv[1]).map(unfound)));")
        cases = [dict(counted=False, why="long"), dict(counted=False, long=True), dict(counted=False), dict(counted=False, why="work"),
                 dict(counted=True, cut=True), dict(counted=True, open_ties=2), dict(counted=True, at_most_two=True), dict(counted=True)]
        if shutil.which("node"):
            done = subprocess.run([shutil.which("node"), "--input-type=module", "-e", script, json.dumps(cases)], cwd=ROOT,
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout), [openspiel._unfound(looked) for looked in cases])

    @unittest.skipUnless(HAS, "OpenSpiel is not installed")
    def test_where_the_others_never_get_to_move_their_answer_is_every_answer(self):
        from formalgen.solvers import _openspiel_run as child
        # chain_6r read "to a they answer nothing, as they never get to move (counting stopped early)": every combination of
        # their plans answers alike, and each copy was paid for twice over before it was found to be a copy, until the plan's
        # budget ran out. A copy now costs one pass, and where play never comes to a choice of theirs, nothing is left to find.
        work = openspiel.job(openspiel.binding(unanswered()))
        found = child.solve_all(work)
        out = next(reply for reply in found["answers"] if reply["plan"] == 0)
        self.assertEqual(len(out["places"]), 1)
        self.assertIsNone(out["places"][0]["chooses"])
        self.assertEqual((out["every"], out["cut"], out["open_ties"]), (True, False, 0))
        says = run(unanswered()).details["says"]
        self.assertIn("to out they answer nothing, as they never get to move, and you get 1", says)
        self.assertNotIn("never get to move (counting stopped early)", says)
        # A copy costs the first pass alone, how likely each place is, which tells it from the answers before it: the second, how
        # likely they are to choose, is made for a new answer only.
        events, spend, behaviour = [], child.Ledger.spend, child.Counted.behaviour

        def spent(self, steps, keep=0, work=None, rate=child.PASS):
            events.append(("spend", steps if work is None else work))
            return spend(self, steps, keep, work, rate)

        def played(self, mix):
            events.append(("behaviour", None))
            return behaviour(self, mix)
        tree = child.Tree(work, work["variants"][0])
        with patch.object(child.Ledger, "spend", spent), patch.object(child.Counted, "behaviour", played):
            again = child.solve_all(work)
        first, whole = tree.answer // 2, tree.answer
        paid = [events[i - 1][1] for i, (what, _) in enumerate(events) if what == "behaviour" and events[i - 1][0] == "spend"
                and events[i - 1][1] in (first, whole)]
        answers = sum(len(reply["places"]) for reply in again["answers"])
        self.assertGreater(len(paid), answers)
        self.assertEqual(set(paid), {first})
        self.assertEqual(sum(1 for what, work_ in events if what == "spend" and work_ == first), len(paid) + answers)

    def test_a_linear_program_is_paid_for_before_it_is_run_each_one(self):
        from formalgen.solvers import _openspiel_run as child
        # The review measured the mixes at 1.43 microseconds a tick on chain_6r, where a pair with tied moves paid for two programs
        # whether it ran them or not. Most of it was SciPy's own import, 0.3 s, on the first program the process ran; one program
        # takes 0.6 to 0.9 ms. So each program is paid for alone, before it is run, and a pair that runs none pays for none.
        tie, clear = [[F(1), F(1)], [F(1), F(1)]], ([[F(1), F(0)], [F(0), F(1)]], [[F(0), F(1)], [F(1), F(0)]])
        runs, real = [], child._feasible

        def feasible(equal, below):
            runs.append(len(equal))
            return real(equal, below)

        def search(A, B, ticks):
            budget = child.Budget(10**6, 10**6)
            budget.ledger = child.Ledger(0, 0, math.inf, child.Account(ticks))
            runs.clear()
            with patch.object(child, "_feasible", feasible):
                found, _, _, open_, _ = child._mixes(A, B, 2, budget)
            return ticks - budget.ledger.account.left, found, open_
        # Setting up the mixes of two moves each, and the one pair of them, worked out exactly; then a program for each side.
        setup = (1 + child.BATCH) * child.PAIR + 3**4 * child.MIXING
        price = child.TIE[0] + child.TIE[1] * 4
        spent, found, open_ = search(tie, tie, 10**9)
        self.assertEqual(len(runs), 2)
        self.assertAlmostEqual(spent, setup + 2 * price)
        self.assertEqual((len(found), open_), (1, 1))
        # Where the purse holds one program, the second side's is never run, and the pair is open: neither found nor ruled out.
        spent, found, open_ = search(tie, tie, setup + price + 1)
        self.assertEqual((len(runs), len(found), open_), (1, 0, 1))
        self.assertAlmostEqual(spent, setup + price)
        spent, found, open_ = search(tie, tie, setup + price - 1)
        self.assertEqual((runs, len(found), open_), ([], 0, 1))
        self.assertAlmostEqual(spent, setup)
        # A pair whose rows pin both mixes down runs no program, and pays for none.
        spent, found, open_ = search(*clear, 10**9)
        self.assertEqual((runs, len(found), open_), ([], 1, 0))
        self.assertAlmostEqual(spent, setup)

    def test_ends_that_four_digits_write_alike_are_written_with_the_digits_to_tell_them_apart(self):
        # random_4_11 read "you get 3 to 3", in the form and the desk alike.
        self.assertEqual(openspiel._span([2.99999, 3.00001], "euros"), "2.99999 to 3.00001 euros")
        self.assertEqual(openspiel._span([3.0, 3.0], ""), "3")
        self.assertEqual(openspiel._span([1.25, 3.5], "euros"), "1.25 to 3.5 euros")
        self.assertEqual(openspiel._span([F(3), F(3) + F(1, 10**40)], ""), "3")


def mixlong(chain=100, k=4, q=10**26 + 3):
    """A chain of long chances, go (q-1)/q and out 1/q, whose every exit is a world of its own, each the same k-by-k game,
    neither side seeing the world or the other's move. Past the whole chain you want to match and the rival to differ, so both
    mix over all k moves; in the rare worlds what each pair of moves pays differs by world. So the mix that leaves the other
    side nothing to choose between is about k times as long as any chance or payoff."""
    lines, ending = [], {}

    def world(w, first):
        lines.append(f'p "" 1 1 "{"row" if first else ""}" {{ {" ".join(f'"r{i}"' for i in range(k))} }} 0')
        for i in range(k):
            lines.append(f'p "" 2 1 "{"col" if first and not i else ""}" {{ {" ".join(f'"c{j}"' for j in range(k))} }} 0')
            for j in range(k):
                pays = (1 + (i == j), 1 + (i != j)) if w == chain else (1 + (i * k + j + w) % 3, 1 + (i + 2 * j + 3 * w) % 4)
                ending.setdefault(pays, len(ending) + 1)
                lines.append(f't "" {ending[pays]} "" {{ {pays[0]} {pays[1]} }}')
    lines += [f'c "" {j + 1} "" {{ "go" {q - 1}/{q} "out" 1/{q} }} 0' for j in range(chain)]
    world(chain, True)
    for w in range(chain - 1, -1, -1):
        world(w, False)
    return dict(me="me", game=efg(["me", "rival"], lines))


def long_cells(moves=12, depth=34):
    """Each of your moves against each of the rival's leads down a line of depth chances, each stopping it at odds of 1 in
    10**18, where you get your move's number and the rival its own: so each side's last move is best whatever the other does,
    and every number is long."""
    lines, cells = [f'p "" 1 1 "" {{ {" ".join(f'"m{i}"' for i in range(moves))} }} 0'], moves * moves
    for cell in range(cells):
        if cell % moves == 0:
            lines.append(f'p "" 2 1 "" {{ {" ".join(f'"r{j}"' for j in range(moves))} }} 0')
        for _ in range(depth):
            lines += ['c""1""{"s"e"g"(1-e)}0', f't""{cell + 1}""{{{cell // moves} {cell % moves}}}']  # Tight, to fit 200,000.
        lines.append(f't""{cells + cell + 1}""{{0 0}}')
    return dict(me="me", game=efg(["me", "rival"], lines), numbers=dict(e={"value": "1/1000000000000000000", "from": "person"}))


@unittest.skipUnless(HAS, "OpenSpiel is not installed")
class TheFollowUps(unittest.TestCase):
    """What the sixth pass left open: checking a mix was weighed by the game's digits, not the mix's, and the answers to your
    plans shared one allowance for long numbers, so the first plans could leave the rest unanswered."""

    def test_a_mix_longer_than_the_game_is_weighed_by_its_own_digits_before_it_is_checked(self):
        # The review's mixlong_100_4: 2,601 digits in one mix over four moves each, where the game's chances have 27. Its check
        # was paid for at 27 digits, took 8 s, and then the process gave up with "more than 3,600 digits" after 10.6 s.
        evidence = run(mixlong())
        self.assertNotEqual(evidence.status, "error", evidence.details.get("error"))
        self.assertTrue(evidence.details["looked"]["cut"])
        from formalgen.solvers import _openspiel_run as child
        ledger = child.Ledger(27, child.LEDGER[0])
        self.assertTrue(ledger.can(100_000))
        self.assertFalse(ledger.spend_at(2_601, 100_000))
        self.assertTrue(ledger.long)
        self.assertEqual((ledger.left, ledger.work), (child.LEDGER[0], math.inf), "nothing is paid for a check refused")
        self.assertEqual(ledger.weighs(27), (ledger.weight, ledger.length), "the ledger is back at the game's own digits")
        self.assertTrue(ledger.spend_at(20, 100_000), "a mix as short as the game is paid for as before")

    def test_every_plan_of_yours_has_its_answer_where_the_numbers_are_long(self):
        # The review's deep_12_34: the rival's r11 is best whatever you do, but nine of your twelve plans read "no answer was
        # found in which they settle (counting stopped early)", as the first three spent the answers' allowance for long numbers.
        evidence = run(long_cells())
        self.assertIn("rival: always r11", evidence.details["says"])
        answers = evidence.details["shows"]["answers"]
        self.assertEqual(len(answers), 12)
        self.assertEqual([(row["plan"], row["cut"], len(row["places"])) for row in answers if row["cut"] or not row["places"]], [])
        self.assertEqual({tuple(row["places"][0]["play"][1]) for row in answers}, {(0.0,) * 11 + (1.0,)})


@unittest.skipUnless(HAS, "OpenSpiel is not installed")
class PlatformTests(unittest.TestCase):
    """Where floating point decides, pinned. NumPy's determinant and solve set pairs of mixes aside against 1e-8 and LOOSE;
    HiGHS lands on a corner of a range of mixes; OpenSpiel's CFR+ learns in C++ doubles, and its play feeds calm, seen, near
    and the six digits. Each platform's wheels are built apart, with another compiler and library, and may round otherwise.
    The digest of the evidence of a few small claims through each is pinned as each platform gives it, and a platform not yet
    pinned is held to macOS on arm64, so that the first run there, CI's on Linux, says whether they agree."""

    def test_floating_point_decides_alike_wherever_it_runs(self):
        from dataclasses import asdict
        import hashlib
        import platform
        here = (platform.system(), platform.machine())
        claims = dict(kicks=once(KICKS), flu=once(FLU), col_zero=run(dict(me="me", table=COL_ZERO)), dealt=run(dealt()))
        got = {name: hashlib.sha256(json.dumps(asdict(evidence), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
               for name, evidence in claims.items()}
        pinned = FLOATED.get(here, FLOATED[("Darwin", "arm64")])
        self.assertEqual(got, pinned, f"floating point decided otherwise on {here[0]} {here[1]}: {got}. Pin these for it in FLOATED"
                                      if here not in FLOATED else None)


# kicks and flu go through NumPy's thresholds, col_zero through HiGHS and a way learning found beside the counted ones, and
# dealt through learning alone.
FLOATED = {("Darwin", "arm64"): dict(kicks="4b9d93937a67e33d", flu="d2eab3eb2305450b", col_zero="2be73608bcef617b", dealt="ad3ebbe940bf0dd7")}


if __name__ == "__main__":
    unittest.main()
