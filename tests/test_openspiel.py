"""OpenSpiel: where a game settles once every side has answered the others, each answer checked by a second method."""

from fractions import Fraction as F
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from formalgen.solver_evidence import Claim
from formalgen.solvers import cards, openspiel

ROOT = Path(__file__).resolve().parents[1]
HAS = importlib.util.find_spec("pyspiel") is not None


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


@unittest.skipUnless(HAS, "OpenSpiel is not installed")
class WorkedQuestions(unittest.TestCase):
    """Each question from a different field, each answer held against a second method that does not use the engine."""

    @classmethod
    def setUpClass(cls):
        cls.cafes, cls.bluff, cls.kicks = once(CAFES), once(BLUFF), once(KICKS)

    def test_the_cafes_as_the_desk_agent_wrote_them_settle_in_the_same_place(self):
        evidence = once(DESK_CAFES)
        says = evidence.details["says"]
        self.assertEqual(evidence.status, "counterexample")
        for part in ("Moving to 2.8 earns 58 money per day more while the others stay where they are",
                     "to 2.8 they answer far 3.6 and near 2.4, and you get 153 money per day",
                     "You get 225 money per day, against 350 money per day now",
                     "With owner regulars at 60 you get 175.5 money per day; at 120 it can settle in 2 ways, each paying you 300 money per day."):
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
        self.assertEqual(evidence.status, "counterexample")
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


@unittest.skipUnless(HAS and shutil.which("node"), "OpenSpiel or node is not installed")
class LivingForm(unittest.TestCase):
    def test_the_form_only_looks_up_and_replays_what_the_solver_returned(self):
        checks = {name: dict(solver=e.solver, claim_id=e.claim_id, kind=e.kind, status=e.status, details=e.details)
                  for name, e in (("cafes", once(CAFES)), ("bluff", once(BLUFF)), ("entry", once(ENTRY)), ("flu", once(FLU)),
                                  ("kicks", once(KICKS)), ("auction", once(AUCTION)))}
        done = subprocess.run([shutil.which("node"), str(ROOT / "tests/openspiel_form.mjs")], input=json.dumps(checks),
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.strip(), "ok 6")


class Binding(unittest.TestCase):
    """Everything is checked before anything runs, and each mistake says how to put it right."""

    def setUp(self):
        self.enterContext(patch.object(openspiel, "_isolated", side_effect=AssertionError("ran")))

    def refused(self, binding, words):
        evidence = run(binding)
        self.assertEqual(evidence.status, "error", evidence.details)
        self.assertRegex(evidence.details["error"], words)

    def game(self, *lines, sides=("me", "you"), **more):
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
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }'), "you never has a choice")
        self.refused(dict(me="me", game='EFG 3 R "x" { "me" "you" } ""\n'), "Start the game with EFG 2 R")
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 't "" 1 "" { 1 0 }', 't "" 2 "" { 0 1 }', sides=("me",)), "2 to 6 different sides")

    def test_formulas_are_read_never_run(self):
        table = dict(moves=dict(me=[1, 2], you=[1, 2]), pays=dict(me="me", you="you"))
        for formula, words in (("open('x').read()", "not available"), ("__import__('os')", "not available"), ("me.real", "not available"),
                               ("(lambda: 1)()", "not available"), ("[1][0]", "not available"), ("2 ** me", "whole number from 0 to 12"),
                               ("me +", "cannot be read"), ("secret", "uses secret")):
            with self.subTest(formula=formula):
                self.refused(dict(me="me", table=table | dict(pays=dict(me=formula, you="you"))), words)
        self.refused(self.game('p "" 1 1 "a" { "x" "y" } 0', 'p "" 2 1 "b" { "l" "r" } 0', 't "" 1 "" { (open("x")) 0 }', 't "" 2 "" { 0 1 }',
                               'p "" 2 1 "b" { "l" "r" } 0', 't "" 3 "" { 1 0 }', 't "" 4 "" { 0 1 }'), "not available|cannot be read|quotes")

    def test_mistakes_in_a_table_are_explained(self):
        moves = dict(me=["a", "b"], you=["a", "b"])
        self.refused(dict(me="me", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1))[:3])), "leaves out 1 of the 4 combinations")
        self.refused(dict(me="me", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1)) * 2)), "repeats the combination")
        self.refused(dict(me="me", table=dict(moves=moves, pays=dict(me="1", you="1"))), "Map each name to a number")
        self.refused(dict(me="me", table=dict(moves=dict(me=["a"] * 2, you=["a", "b"]), pays=[])), "names a move twice")
        self.refused(dict(me="me", table=dict(moves={f"s{k}": list(range(12)) for k in range(4)}, pays=[])), "more than 4,096")
        self.refused(dict(me="them", table=dict(moves=moves, pays=rows(moves, lambda x, y: (1, 1)))), "me must name the side")

    def test_mistakes_in_numbers_claims_and_extras_are_explained(self):
        moves = dict(me=[1, 2], you=[1, 2])
        table = dict(moves=moves, pays=dict(me="me * k", you="you"))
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
        self.refused(dict(me="me", table=table, numbers=dict(k={"value": 1, "from": "person"}), assume=dict(you={"1": 0.5, "2": 0.6})),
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
        with patch.object(openspiel, "MEMORY", 40 << 20):
            evidence = run(BLUFF)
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

    def test_nothing_settled_is_no_answer(self):
        found = dict(rounds=1000, sides=2, perfect=False, opposed=False, span=[1, 1], places=[], ranges=[], looked=dict(counted=False),
                     learned=dict(play=[[0.5, 0.5], [0.5, 0.5]], gains=[0.2, 0.1], openspiel=[0.2, 0.1], gets=[0, 0], calm=False, place=None),
                     efg="", variants=[])
        with patch.object(openspiel, "_isolated", return_value=found):
            evidence = run(KICKS)
        self.assertEqual(evidence.status, "inconclusive")
        self.assertIn("There is no answer to show", evidence.details["says"])
        self.assertIn("could still gain 0.2 goals per kick", evidence.details["says"])


if __name__ == "__main__":
    unittest.main()
