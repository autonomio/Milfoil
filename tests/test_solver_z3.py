"""Z3: one actual case to look at, or the shortest list it finds of statements that cannot all stand and the smallest change that
frees it. It hands over what it proved from other starting points, and its limits count Z3's own units, never seconds."""

from itertools import permutations, product
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from formalgen import milfoil as solving
from formalgen.small_model import Model, tidy
from formalgen.solvers import card
from milfoil import agent

ROOT = Path(__file__).resolve().parents[1]
WORKED = json.loads((ROOT / "tests/fixtures/z3_worked.json").read_text())
TILL = {"quantities": {"minutes_between_customers": {"low": 2, "high": 3, "unit": "minutes"},
                       "seconds_to_serve": {"low": 75, "high": 110, "unit": "seconds"}},
        "result": "average_wait", "unit": "minutes", "formula": "(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
        "while": ["seconds_to_serve/60 < minutes_between_customers"], "claim": ["<", 3]}
RULE = ('serve = seconds_to_serve / 60\n'
        'rule("the till keeps up only if it serves faster than people come", serve < minutes_between_customers)\n'
        'said("service never takes longer than 100 seconds", seconds_to_serve <= 100)\n'
        'average_wait = serve * serve / (minutes_between_customers - serve)')


CHOIR = """soprano = wholes("singer is a soprano", 12, 0, 1)
tall = wholes("singer is among the tallest", 12, 0, 1)
back = wholes("singer stands at the back", 12, 0, 1)
rule("each row holds six singers", sum(back) == 6)
rule("the four tallest are four singers", sum(tall) == 4)
tall_sopranos = 0
sopranos_back = 0
tall_front = 0
for i in range(12):
    tall_sopranos = tall_sopranos + If(And(soprano[i] == 1, tall[i] == 1), 1, 0)
    sopranos_back = sopranos_back + If(And(soprano[i] == 1, back[i] == 1), 1, 0)
    tall_front = tall_front + If(And(tall[i] == 1, back[i] == 0), 1, 0)
said("the choir has five sopranos", sum(soprano) == 5)
said("two of the four tallest are sopranos", tall_sopranos == 2)
said("all sopranos stand in front", sopranos_back == 0)
said("the four tallest stand at the back", tall_front == 0)
wishes_met = If(sopranos_back == 0, 1, 0) + If(tall_front == 0, 1, 0)"""


def request(model, code=None):
    parameters = dict(model=model) | (dict(fuller=dict(z3=dict(code=code))) if code else {})
    return dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=["z3"])])])


def ask(model, code=None):
    response = agent.run(request(model, code))
    if not response["ok"]:
        raise AssertionError(response["message"])
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return claim["evidence"][0]


def worked(name):
    question = WORKED[name]
    return ask(question["model"], question["code"])


class CardTests(unittest.TestCase):
    def test_it_is_picked_by_its_question_and_says_what_it_brings_back(self):
        z3 = card("z3")
        self.assertEqual(z3.asks, "Can all of this be true at once?")
        self.assertIn("one actual case to look at, or the shortest list it finds of statements that cannot all stand", z3.always)
        self.assertIn("smallest change that frees it", z3.always)
        self.assertEqual(z3.cannot, "Can't say whether a statement is true.")
        self.assertIn("One sum anybody can see", z3.guide)  # How to use it well, wherever it runs.
        self.assertIn("real limits", z3.guide)
        self.assertIn("the one nobody mentioned", z3.code.guide)  # When to write code, only where code runs.
        self.assertIn('"fuller":{"z3":{"code":"..."}}', z3.code.guide)
        for word in ("said(", "rule(", "number(", "whole(", "fact(", "claim that it cannot"):
            self.assertIn(word, z3.code.format)
        self.assertFalse(z3.code.compares)  # A comparison in Z3 code is part of the model.

    def test_its_limits_count_its_own_units_never_seconds(self):
        for name in ("z3.py", "_z3_code.py"):
            text = (ROOT / "formalgen/solvers" / name).read_text()
            self.assertNotIn("timeout", text)
            self.assertIn("rlimit", text)


class SmallModelTests(unittest.TestCase):
    """The shared small model: the common check, shown once."""

    def test_a_failing_case_hands_over_proved_ranges_with_a_case_just_outside_each(self):
        found = ask(TILL)
        details, m = found["details"], Model(TILL)
        self.assertEqual(found["status"], "counterexample")
        self.assertEqual(details["says"], "The nearest case where it fails is seconds to serve 95.1, minutes between customers 2.42, where "
                                          "average wait is 3.009 minutes. It is safe while each quantity moves less than 15% of the way to "
                                          "its limits. It counts every mix of values inside your ranges as possible.")
        shows = details["shows"]
        self.assertEqual((shows["kind"], shows["proved"], shows["left"]), ("proof", "some", 0))
        self.assertLessEqual(len(json.dumps(shows)), 256 << 10)
        self.assertEqual(shows["starts"][0]["at"], {})
        self.assertGreater(len(shows["starts"]), 20)
        rng = np.random.default_rng(0)
        names = list(shows["ranges"])  # A start's box and case list their values in the order of the ranges.
        for start in shows["starts"]:
            case = dict(zip(names, start["case"]["at"]))
            self.assertFalse(m.holds(float(m.at({**m.best(), **case}))), "The case just outside fails")
            self.assertAlmostEqual(start["case"]["value"], float(m.at({**m.best(), **case})), places=3)
            if "box" in start:
                box = dict(zip(names, start["box"]))
                inside = {name: rng.uniform(low, high, 4000) for name, (low, high) in box.items()}
                self.assertTrue(np.all(m.holds(m.at({**m.best(), **inside}))), "The claim holds everywhere in a proved box")
                self.assertTrue(any(not low <= case[name] <= high for name, (low, high) in box.items()), "The case lies outside its box")

    def test_a_proof_names_where_it_comes_closest_and_the_ends_it_rests_on(self):
        found = ask(TILL | {"claim": ["<", 25]})
        self.assertEqual(found["status"], "supported")
        self.assertEqual(found["details"]["says"], "No exception exists inside your ranges. It comes closest at seconds to serve 110, minutes "
                                                   "between customers 2, where average wait is 20.17 minutes. It rests on these ends of your "
                                                   "ranges: seconds to serve at most 110 and minutes between customers at least 2.")
        shows, m = found["details"]["shows"], Model(TILL)
        self.assertEqual(shows["rests"], [{"name": "seconds_to_serve", "side": "high"}, {"name": "minutes_between_customers", "side": "low"}])
        self.assertLess(shows["closest"]["value"], shows["closest"]["never"])
        beyond = shows["beyond"]["at"]  # The first exception past the ends of the ranges, which the form shows when pulled there.
        self.assertTrue(beyond["seconds_to_serve"] > 110 or beyond["minutes_between_customers"] < 2)
        self.assertFalse(m.holds(float(m.at(beyond))) and float(m.at(beyond)) < 25)
        box = shows["beyond"]["box"]  # Proved on the way out to it, past the ends: the form hatches it.
        self.assertTrue(box["seconds_to_serve"][1] > 110 and box["minutes_between_customers"][0] < 2)
        inside = {name: np.random.default_rng(1).uniform(low, high, 4000) for name, (low, high) in box.items()}
        self.assertTrue(np.all(m.holds(m.at({**m.best(), **inside}))))
        self.assertTrue(any(not low <= beyond[name] <= high for name, (low, high) in box.items()))

    def test_a_proof_names_every_end_it_rests_on(self):
        """From the review: four quantities from 0 to 1 add up to at most 4 only while each stays at most 1."""
        names = ["x", "y", "z", "w", "v", "u", "t", "s"]
        for count, words in ((4, "x at most 1, y at most 1, z at most 1 and w at most 1."),
                             (8, "x at most 1, y at most 1, z at most 1, w at most 1, v at most 1, u at most 1 and 2 more.")):
            quantities = {name: {"low": 0, "high": 1} for name in names[:count]}
            found = ask({"quantities": quantities, "result": "r", "formula": " + ".join(quantities), "claim": ["<=", count]})
            self.assertTrue(found["details"]["says"].endswith(f"It rests on these ends of your ranges: {words}"), found["details"]["says"])
            self.assertEqual(found["details"]["shows"]["rests"], [{"name": name, "side": "high"} for name in quantities])

    def test_a_proof_comes_closest_where_its_result_comes_nearest(self):
        """From the third review. The closest case was rounded to one digit more than its range needs, and nothing looked
        at the result there: "It comes closest at x 3.14, where r is 283,400", though r is 1,000,000 at x 3.14159. The case
        now keeps the digits its result needs to stay as near the limit as the halvings found, or every digit it has."""
        peak = {"quantities": {"x": {"low": 0, "high": 10}}, "result": "r", "formula": "1 / ((x - 3.14159)**2 + 0.000001)", "claim": ["<", 1100000]}
        wave = {"quantities": {"t": {"low": 0, "high": 100, "unit": "s"}}, "result": "v", "unit": "V", "formula": "325 * sin(1000 * t)",
                "claim": ["<", 330]}
        for model, words in ((peak, "The closest case Z3 found is x 3.1416, where r is 999,900."),  # r reaches 999,999.99998.
                             (wave, "It comes closest at t 31.4489 s, where v is 325 V.")):
            found = ask(model)
            self.assertEqual(found["details"]["says"], f"No exception exists inside your ranges. {words}")
            closest, m = found["details"]["shows"]["closest"], Model(model)
            self.assertEqual(tidy(float(m.at({**m.best(), **closest["at"]}))), closest["value"])  # In the six digits the page keeps.
            self.assertLess(closest["never"] - closest["value"], 0.002 * closest["never"])  # Near what it never reaches.
        with patch.object(solving, "FULLER", ("z3",)):  # Beside code, Z3's own case stands where its rounding comes less near.
            says = ask(peak, 'said("x is past 3", x >= 3)\nr = 1 / ((x - 3.14159)**2 + 0.000001)')["details"]["says"]
        self.assertIn("It comes closest at x 3.1415863037109375, where r is 1,000,000.", says)

    def test_the_closest_case_is_the_nearest_any_halving_found(self):
        """Found while fixing the third review's T2. Each halving towards the limit brings back a case past the level it
        asks about, and the last one stood, though an earlier one can lie nearer the limit. Here the last read "y
        -0.333251953125, x 0.5001220703125, where r is 0.2146". Once Z3 leaves the halvings to intervals, whose cases are
        drawn, its own exact case would give way to a drawn one less near."""
        from formalgen.solvers.z3 import _closest, _steady
        model = {"quantities": {"x": {"low": 0.5, "high": 1, "best": 2 / 3}, "y": {"low": -1 / 3, "high": 0.2, "best": 0.14666666666666667}},
                 "result": "r", "formula": "0.5*y**4 + 2*floor(x) + 0.75*x + 1*x*y", "claim": [">", 0.21450617283950615]}
        # At y -1/3, x 0.5, r is 0.21451, a digit the sentence shows nearer the limit: the case is the closest found.
        self.assertIn(" The closest case Z3 found is y -0.3333, x 0.5, where r is 0.21452. ", ask(model)["details"]["says"])
        m = _steady(Model({"quantities": {"x": {"low": 0, "high": 1, "best": 0.5}}, "result": "r", "formula": "2 * x", "claim": ["<", 2]}).narrowed())
        answers = [("case", {"x": 0.9}), ("case", {"x": 0.88})]  # The second lies past its level, 1.75, but less near the limit.
        case, value, *_ = _closest(m, lambda share, center, op, limit: answers.pop(0) if answers else ("none", None))
        self.assertEqual((case, value), ({"x": 0.9}, 1.8))

    def test_it_comes_closest_only_where_no_case_lies_a_shown_digit_nearer(self):
        """From the confirming pass. The twelve halvings start from the best guess, and where that lies far from the limit
        their last gap stays wide: here they ran from -741 to the limit and named x 0.625, where r is -0.09433, though r
        is 0.008333 at x 0.5. A last question now asks whether a case lies a digit the sentence shows nearer the limit,
        and where one does the case is only the closest found. The rounding is held to the case found, not to the last
        halving's level, so that a case found at 325 V is not named where v is 324.9 V."""
        far = {"quantities": {"x": {"low": 0.5, "high": 10, "best": 9.05}}, "result": "r", "claim": ["<=", 0.008341666666666664],
               "formula": "-1*x**3 + 0.75*abs(x - x) + 0.3333333333333333*x/(x**2 + 1) + 0.75*abs(x - x)"}
        self.assertIn(" The closest case Z3 found is x 0.625, where r is -0.09433. ", ask(far)["details"]["says"])
        wave = {"quantities": {"t": {"low": 0, "high": 100, "unit": "s"}}, "result": "v", "unit": "V", "formula": "325 * sin(1000 * t)",
                "claim": ["<=", 325]}
        self.assertEqual(ask(wave)["details"]["says"], "No exception exists inside your ranges. It comes closest at t 45.62378 s, where v is 325 V.")

    def test_it_comes_closest_only_where_no_case_reads_a_digit_nearer(self):
        """From the confirming pass of 95f6218 (F2). The last question asked for a case a whole step of the last digit
        nearer the limit than the value found, so it missed a case that reads one digit nearer: "It comes closest at y
        0.6667, x 0.33333, where r is -0.5186", though r is -0.518519 at the corner, which reads -0.5185. It now asks from
        half a step past the value as shown, where a result begins to read a digit nearer. A value on that half step is
        asked just past itself: 0.28125, shown as 0.2812, is the most r reaches there, so that claim still comes closest."""
        corner = {"quantities": {"x": {"low": 0.25, "high": 1 / 3, "best": 0.2777777777777778}, "y": {"low": 2 / 3, "high": 1, "best": 0.7666666666666666}},
                  "result": "r", "formula": "-2*y**2 + x*y*x + x*y*x + 1*x*y", "claim": ["<=", -0.4666666666666667]}
        wave = {"quantities": {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}}, "result": "y", "formula": "sin(pi*a)*cos(pi*b)",
                "claim": ["<=", 1.001]}
        tie = {"quantities": {"x": {"low": 1 / 7, "high": 0.25, "best": 0.15357142857142855}, "y": {"low": 0.2, "high": 0.5, "best": 0.23}},
               "result": "r", "formula": "0.75*y**3 + 1*x*y + y*y*x", "claim": ["<=", 0.3]}
        for model, words in ((corner, "The closest case Z3 found is y 0.6667, x 0.33333, where r is -0.5186."),
                             (wave, "The closest case Z3 found is a 0.504, b 0, where y is 0.9999."),
                             (tie, "It comes closest at y 0.5, x 0.25, where r is 0.2812.")):
            self.assertIn(f"No exception exists inside your ranges. {words}", ask(model)["details"]["says"])

    def test_a_last_question_left_open_leaves_the_case_only_the_closest_found(self):
        """From the confirming pass of 95f6218 (F3). Where the last question came back open, the sentence still said "It
        comes closest at", as if Z3 had settled that no case lies a shown digit nearer the limit. Only a last question Z3
        settles with no case lets it say so now, beside code too, where the question is left open once the budget is
        spent."""
        far = {"quantities": {"x": {"low": -1, "high": 0.5, "best": -0.55}, "y": {"low": -1, "high": 3, "best": 2.6},
                              "z": {"low": 1 / 3, "high": 10, "best": 5.166666666666666}},
               "result": "r", "formula": "3*x*z + -2*y/(x**2 + 1) + 0.3333333333333333*z/(y**2 + 1)", "claim": ["<=", 18.545]}
        self.assertIn("No exception exists inside your ranges. The closest case Z3 found is x 0.5, z 10, y -0.281, where r is 18.54.",
                      ask(far)["details"]["says"])
        from formalgen import fuller_model
        from formalgen.solvers import _z3_code
        model = {"quantities": {"x": {"low": 0, "high": 10}}, "result": "r", "formula": "x * 1", "claim": ["<", 4]}
        job = fuller_model._job("z3", {"code": 'said("x is at most a third of ten", x <= 10 / 3)\nr = x * 1'}, Model(model))
        self.assertIn(" It comes closest at x 3.3330078125, where r is 3.333. ", _z3_code.work(job)["says"])
        check, nearer, armed = _z3_code._Code.check, _z3_code._nearer, [False]

        def asked(*args):  # The last question comes right after its level.
            found = nearer(*args)
            armed[0] = found is not None
            return found

        def last(code, conditions, marks=()):
            if armed[0]:
                armed[0] = False
                return "open", None
            return check(code, conditions, marks)
        with patch.object(_z3_code, "_nearer", asked), patch.object(_z3_code._Code, "check", last):
            self.assertIn(" The closest case Z3 found is x 3.3330078125, where r is 3.333. ", _z3_code.work(job)["says"])

    def test_a_closest_result_of_zero_asks_for_no_nearer_digit(self):
        """Found while measuring the confirming pass. 0 has no last digit to step from. Where the result is 0 in most of
        the draws, their scale is 0 too, so the last question took the logarithm of 0 and the claim failed with "math
        domain error": a * 0, floor(a) below 1, and code whose result is 0 wherever what was said holds."""
        for formula, low, high, claim, middle in (("a * 0", 1, 2, ["<", 1], "1.5"), ("max(0, a - 1.8)", 1, 2, [">", -1], "1.5"),
                                                  ("floor(a)", 0, 0.9, ["<", 1], "0.45")):
            found = ask({"quantities": {"a": {"low": low, "high": high}}, "result": "r", "formula": formula, "claim": claim})
            self.assertEqual(found["status"], "supported", formula)
            self.assertIn(f"No exception exists inside your ranges. It comes closest at a {middle}, where r is 0.", found["details"]["says"])
        with patch.object(solving, "FULLER", ("z3",)):  # The same beside code.
            found = ask({"quantities": {"a": {"low": 1, "high": 2}}, "result": "r", "formula": "a * 0", "claim": ["<", 1]},
                        'x = whole("x", 1, 1000)\nsaid("x is at most 500", x <= 500)\nr = 0 * a + If(x > 500, 1, 0)')
        self.assertEqual(found["status"], "supported")
        self.assertIn(" It comes closest at a 1, x 1, where r is 0. ", found["details"]["says"])

    def test_the_evidence_keeps_no_six_digit_copy_of_a_closest_case_that_needs_more(self):
        """From the confirming pass. The evidence holds six digits of each value, and the sentence prints as many as the
        case needs, so the copy named another case: t 3,351.57, where v is 252.4 V, for "t 3,351.5678 s, where v is 325 V",
        and x 0.666667, past the end of its range at 2/3. Such a case is left out of the evidence and marked unwritten."""
        mains = {"quantities": {"t": {"low": 3000, "high": 3600, "unit": "s"}}, "result": "v", "unit": "V", "formula": "325 * sin(314.159 * t)",
                 "claim": ["<", 330]}
        thirds = {"quantities": {"x": {"low": 0.25, "high": 2 / 3, "best": 0.375}, "y": {"low": 2 / 3, "high": 3, "best": 1.8333333333333335}},
                  "result": "r", "formula": "-1*y**4 + 1*abs(y - x) + 0.3333333333333333*floor(x) + -2*floor(y)", "claim": [">=", -84.66666666666667]}
        for model, words in ((mains, "t 3,351.5678 s, where v is 325 V"), (thirds, "y 3, x 0.666666666, where r is -84.66666667")):
            found = ask(model)
            self.assertIn(f" It comes closest at {words}.", found["details"]["says"])
            closest = found["details"]["shows"]["closest"]
            self.assertEqual((closest.get("at"), closest.get("unwritten")), (None, True))
        with patch.object(solving, "FULLER", ("z3",)):  # The same beside code.
            found = ask({"quantities": {"x": {"low": 0, "high": 10}}, "result": "r", "formula": "x * 1", "claim": ["<", 4]},
                        'said("x is at most a third of ten", x <= 10 / 3)\nr = x * 1')
        self.assertIn("It comes closest at x 3.3330078125, where r is 3.333.", found["details"]["says"])
        self.assertEqual((found["details"]["shows"]["closest"].get("at"), found["details"]["shows"]["closest"].get("unwritten")), (None, True))

    def test_a_closest_case_beside_an_end_such_as_a_seventh_keeps_few_digits(self):
        """Found in the third round's check of 509 claims. A range that ends at 1/7 or 2/3 has an end no short decimal
        prints. Rounding a case past that end, or moving it onto the end, left a case the sentence could print only with
        every digit it had, "y 0.14286646141139414, x -0.499969482421875", on 48 proofs. A case now stays inside its
        range at the end rounded inward, and goes onto an end only where the sentence prints it."""
        seventh = {"quantities": {"x": {"low": -0.5, "high": 1 / 7, "best": -0.4357142857142857}, "y": {"low": 1 / 7, "high": 0.5, "best": 0.3214285714285714}},
                   "result": "r", "formula": "0.3333333333333333*y**2 + -2*y/(x**2 + 1) + -2*x*y", "claim": ["<", -0.03945578231292517]}
        thirds = {"quantities": {"x": {"low": 2 / 3, "high": 3, "best": 0.9}, "y": {"low": 0, "high": 2 / 3, "best": 0.2222222222222222},
                                 "z": {"low": 0, "high": 1 / 3, "best": 0.09999999999999999}},
                  "result": "r", "formula": "0.3333333333333333*floor(y) + 2*y + 0.3333333333333333*y*x + 0.1*z", "claim": ["<", 2.035366666666666]}
        # At the seventh's corner r is -0.07891, a digit the sentence shows nearer the limit: the case is the closest found.
        for model, words in ((seventh, "The closest case Z3 found is y 0.1429, x -0.5, where r is -0.07893"),
                             (thirds, "It comes closest at y 0.6666, x 3, z 0.3333, where r is 2.033")):
            found = ask(model)
            self.assertIn(f" {words}. ", found["details"]["says"])
            closest, m = found["details"]["shows"]["closest"], Model(model)
            self.assertEqual(tidy(float(m.at({**m.best(), **closest["at"]}))), closest["value"])  # The case it names, as the page keeps it.

    def test_where_an_at_most_claim_reaches_its_limit_no_level_is_named_that_it_never_reaches(self):
        """From the review: x times y is at most 1, and reaches 1 at x 1, y 1."""
        found = ask({"quantities": {"x": {"low": 0, "high": 1}, "y": {"low": 0, "high": 1}}, "result": "r", "formula": "x * y",
                     "claim": ["<=", 1]})
        self.assertEqual(found["status"], "supported")
        self.assertEqual(found["details"]["shows"]["closest"], {"at": {"x": 1, "y": 1}, "value": 1, "never": None})
        with patch.object(solving, "FULLER", ("z3",)):  # The same beside code.
            found = ask({"quantities": {"x": {"low": 0, "high": 10}}, "result": "r", "formula": "x * 1", "claim": ["<=", 3]},
                        'said("x is at most 3", x <= 3)\nr = x * 1')
        self.assertEqual(found["status"], "supported", found["details"]["says"])
        closest = found["details"]["shows"]["closest"]
        self.assertEqual((closest["at"], closest["value"], closest["never"]), ({"x": 3}, 3, None))

    def test_the_other_starting_points_share_half_a_million_units_and_a_costly_answer_leaves_them_out(self):
        """From the review: the other starting points took over 3 million of Z3's units on one claim, and 183 of 233 CPU
        seconds on another, whose answer had itself taken 900,000. They now share 500,000 units, and an answer that took
        as much leaves them out and says so."""
        import formalgen.solvers.z3 as solver
        made, exact = [], solver._exact

        def counted(*args, **kwargs):
            made.append(exact(*args, **kwargs))
            return made[-1]

        def units(model):
            made.clear()
            with patch.object(solver, "_exact", counted):
                found = ask(model)
            return found, sum(reading.spent for reading in made if reading)

        found, spent = units({"quantities": {"x": {"low": -0.3333333333333333, "high": 3, "best": 5.551115123125783e-17},
                                             "y": {"low": 0.25, "high": 0.3333333333333333, "best": 0.2777777777777778},
                                             "z": {"low": -0.3333333333333333, "high": 0.14285714285714285, "best": -0.19047619047619047}},
                              "result": "r", "formula": "0.75*x**3 + 0.5*z*y + 0.5*y*y + 0.75*x*z", "claim": ["<", 10.325396825396828]})
        self.assertEqual(found["status"], "counterexample")
        self.assertLess(spent, 750_000, "The answer's own units and half a million for the other starting points, with one question over")
        self.assertGreater(found["details"]["shows"]["left"], 0)
        self.assertNotIn("other starting points", found["details"]["says"])
        found, spent = units({"quantities": {name: {"low": 0, "high": 1} for name in "xyz"}, "result": "r",
                              "formula": "x**12*y*z**3 - 3*x*y**11 + 0.5*x**7*y**5*z**2 + 0.1*x**3 - 0.2*z**9*y**2", "claim": ["<", 0.05]})
        self.assertEqual(found["status"], "counterexample")
        shows = found["details"]["shows"]
        self.assertEqual((len(shows["starts"]), shows["left"]), (1, 42))
        self.assertTrue(found["details"]["says"].endswith("Finding it took Z3 so much work that it did not look from other starting points."))

    def test_past_a_proof_every_question_comes_out_of_one_budget(self):
        """From the second review. Past a proof, the closest case and the search past the ends tried Z3's exact way first,
        up to 100,000 units each, and nothing capped them. Where the answer's own exact try had run out of units, so did
        theirs: 21 more questions here, and 178 CPU seconds on a claim main answers in 6. They now take intervals alone
        there, and every question past the answer comes out of the one budget. The intervals past a proof have PAST of
        it: with SPREAD's 40 million, this claim's took 1.6 times main's CPU."""
        import formalgen.solvers.z3 as solver
        asked, check = [], solver._Exact._check

        def counted(exact, z3_solver, *assumptions):
            before = exact.spent
            answer = check(exact, z3_solver, *assumptions)
            asked.append(exact.spent - before)
            return answer

        def units(model, budget=solver.BUDGET):
            asked.clear()
            with patch.object(solver._Exact, "_check", counted), patch.object(solver, "BUDGET", budget):
                return ask(model)

        work, enclosed = [], solver._enclosed

        def boxes(m, share, limit=solver.WORK, center=None, spent=None):
            own = [0]
            answer = enclosed(m, share, limit, center, own)
            if spent is not None:  # A question past the answer.
                spent[0] += own[0]
                work.append(own[0])
            return answer

        with patch.object(solver, "_enclosed", boxes):
            found = units({"quantities": {"x": {"low": 0, "high": 1}, "y": {"low": 0, "high": 1}}, "result": "r",
                           "formula": "x**12*x**8*y - 3*x*y**12*y**7 + 0.5*x**9*y**7 + 0.1*x**3", "claim": ["<", 0.979084]})
        self.assertEqual(found["status"], "supported")
        self.assertEqual(len(asked), 1, "The answer's own question, which ran out of units. The rest take intervals alone")
        # Their work stays within PAST, and the step that ran the last of them out. Without it they take 4 million.
        self.assertLessEqual(sum(work), solver.PAST + work[-1])
        self.assertIn(" The closest case Z3 found is x 1, y 0.828, where r is 0.9783.", found["details"]["says"])
        # Where Z3 settles the proof itself, the questions past it share the budget, and none starts once it is spent.
        found = units(TILL | {"claim": ["<", 25]}, 10_000)
        self.assertLess(sum(asked), 20_000)  # Without the budget, they take 46,000.
        self.assertIn(" The closest case Z3 found is ", found["details"]["says"])
        # A proof that took the whole budget itself looks no further, and says so.
        found = units(TILL | {"claim": ["<", 25]}, 1_000)
        self.assertEqual(found["details"]["says"], "No exception exists inside your ranges. Proving it took Z3 so much work that it did not look "
                                                   "for where it comes closest or which ends it rests on.")
        self.assertNotIn("closest", found["details"]["shows"])
        self.assertNotIn("beyond", found["details"]["shows"])

    def test_past_a_quick_proof_each_question_spends_what_the_proof_took(self):
        """From the third review. Past a proof each question to Z3 could spend LIMIT, 100,000 units, though this proof took
        24,079. Near LIMIT a question Z3 finds hard costs seconds, where at 24,000 it costs a tenth of one: the claim took
        29 CPU seconds against main's 0.05. Each question past a proof now spends what the proof took, and LEAST at least."""
        import formalgen.solvers.z3 as solver
        asked, check, closest = [], solver._Exact._check, solver._closest

        def counted(exact, z3_solver, *assumptions):
            before = exact.spent
            answer = check(exact, z3_solver, *assumptions)
            asked.append(exact.spent - before)
            return answer

        def marked(*args, **kwargs):  # Where the questions past the proof begin.
            asked.append(None)
            return closest(*args, **kwargs)

        model = {"quantities": {"x": {"low": -0.5, "high": 0.5, "best": 0.3}, "y": {"low": 0.2, "high": 1, "best": 0.4}}, "result": "r",
                 "formula": "2*y**3 + -2*x/(x**2 + 1) + -2*y*x + 2*abs(x - y)", "claim": [">=", -1.2]}
        with patch.object(solver._Exact, "_check", counted), patch.object(solver, "_closest", marked):
            found = ask(model)
        self.assertEqual(found["details"]["says"], "No exception exists inside your ranges. It comes closest at y 0.5, x 0.5, where r is -1.05. "
                                                   "It rests on this end of your ranges: x at most 0.5.")
        proof, beyond = sum(asked[:asked.index(None)]), asked[asked.index(None) + 1:]
        self.assertLess(max(beyond), max(solver.LEAST, proof) + 1_000)  # Z3 looks at its count now and then. Without the cap, five take 100,000.
        self.assertGreaterEqual(len(beyond), 3)

    def test_past_a_proof_z3_asks_itself_until_it_leaves_a_question_unsettled(self):
        """From the third review. With each question past the proof capped, r11_79 loosened by 1% still took 0.8 CPU
        seconds against main's 0.07. Five questions past the proof came back unsettled, at about a tenth of a second each
        whatever their units: capped at a tenth as many, they took as long. Past a proof Z3 now answers until it leaves a
        question unsettled. Then the intervals answer, with PAST more of their work. The ends a proof rests on still ask
        Z3, and stop at the first end it cannot settle."""
        import formalgen.solvers.z3 as solver
        asked, check, closest = [], solver._Exact._check, solver._closest

        def counted(exact, z3_solver, *assumptions):
            answer = check(exact, z3_solver, *assumptions)
            asked.append(str(answer))
            return answer

        def marked(*args, **kwargs):  # Where the questions past the proof begin.
            asked.append(None)
            return closest(*args, **kwargs)

        model = {"quantities": {"x": {"low": -0.5, "high": 0.5, "best": -0.16666666666666669}, "y": {"low": 0.2, "high": 1, "best": 0.9200000000000002}},
                 "result": "r", "formula": "2*y**3 + -2*x/(x**2 + 1) + -2*y*x + 2*abs(x - y)", "claim": [">=", -1.1025]}
        with patch.object(solver._Exact, "_check", counted), patch.object(solver, "_closest", marked):
            found = ask(model)
        self.assertEqual(found["details"]["says"], "No exception exists inside your ranges. It comes closest at y 0.5, x 0.5, where r is -1.05. "
                                                   "It rests on this end of your ranges: x at most 0.5.")
        past = asked[asked.index(None) + 1:]
        self.assertLessEqual(past.count("unknown"), 2, past)  # One in the halvings and past the ends, one among the ends. It was five.

    def test_the_nearest_case_lies_near_the_case_z3_found(self):
        """From the confirming pass. A case rounded outward to two digits of its range came before one rounded to the
        nearest at finer digits, so the nearest case named lay far past the one Z3 found: x 0.51 where 2x < 1.000008 fails
        from x 0.500004 on, and x 1,499,000 where the sine passes 0.99 near x 1,499,992.55. A rounding now counts only
        where it lies no more than twice as far from the best guess as the case Z3 found."""
        small = {"quantities": {"x": {"low": 0, "high": 1, "best": 0.5}}, "result": "r", "formula": "2*x", "claim": ["<", 1.000008]}
        far = {"quantities": {"x": {"low": 1000000, "high": 2000000}}, "result": "r", "formula": "sin(x)", "claim": ["<", 0.99]}
        for model, words in ((small, "x 0.500004, where r is 1.00001"), (far, "x 1,499,992.55, where r is 0.9913")):
            self.assertEqual(ask(model)["details"]["says"], f"The nearest case where it fails is {words}.")

    def test_the_sentence_names_only_a_case_z3_checked(self):
        """From the second review. Where no six-digit case fails, the sentence rounded the case Z3 checked, x 0.9999999 at
        the end of its range, once more, and named x 1: past the range, where the claim holds. It now names a case inside
        the ranges that fails. The page is told that six digits hold none, so that it never says Z3 found no exception."""
        top = {"x": {"low": 0, "high": 0.9999999}}
        for quantities, formula, unwritten in ((top, "abs(x - 0.99999975)", True), (top | {"y": {"low": 0, "high": 1}}, "abs(x - 0.99999975) + y*1e-9", True),
                                               ({"x": {"low": 1e-7, "high": 1}}, "abs(x - 0.00000025)", False),
                                               ({"x": {"low": 1.0, "high": 1.000001}, "y": {"low": 0, "high": 1}}, "(x - 1)*1e6 + y", True)):
            model = {"quantities": quantities, "result": "r", "formula": formula, "claim": [">", 2e-7] if "abs" in formula else ["<", 1.5]}
            with self.subTest(formula):
                found = ask(model)
                says, m = found["details"]["says"], Model(model)
                self.assertEqual(found["status"], "counterexample", says)
                case = {name: float(value) for name, value in re.findall(r"(\w+) (-?\d[\d.e+-]*)", re.search(r"fails is (.*?), where", says).group(1))}
                self.assertEqual(set(case), set(quantities), says)
                self.assertTrue(all(row["low"] <= case[name] <= row["high"] for name, row in quantities.items()), says)
                self.assertFalse(m.holds(float(m.at({**m.best(), **case}))), says)
                self.assertEqual(found["details"]["shows"]["starts"][0].get("unwritten", False), unwritten)
                self.assertEqual(found.get("counterexample") is None, unwritten)  # The case as the evidence keeps it, in six digits.

    def test_digits_are_counted_on_the_decimal_not_with_the_platforms_log10(self):
        """From the second review. The places of a case and of a box came from math.log10, which is the platform's own:
        a width within a hair of a power of ten could give other digits on another computer."""
        from formalgen.solvers.z3 import _inner, _order
        self.assertEqual([_order(width) for width in (1000.0, 0.001, 1e-12, 0.3 - 0.2, 100 - 1e-14, 35, 0.9999999)], [3, -3, -12, -2, 1, 1, -1])
        self.assertEqual(_inner(0.21234567, 0.28765432, 0.3 - 0.2), (0.21235, 0.28765))

    def test_exp_log_sine_and_powers_give_the_same_bits_on_every_computer(self):
        """Z3's arithmetic on the interval path and at a point is made of + - * / and sqrt, which IEEE 754 rounds exactly,
        so every computer gives these bits. Each lies within two units in the last place of the true value."""
        from formalgen.solvers.z3 import _exp, _log, _sin, _whole_power
        cases = {
            "exp": (_exp, math.exp, [0.5, -3.25, 700.0, 1e-05],
                    ["0x1.a61298e1e069cp+0", "0x1.3da368521902dp-5", "0x1.d945df4f8ec8ep+1009", "0x1.0000a7c5e340ep+0"]),
            "log": (_log, math.log, [0.1, 3.0, 1e-300, 7.5e7],
                    ["-0x1.26bb1bbb55515p+1", "0x1.193ea7aad030bp+0", "-0x1.5963447f87fb5p+9", "0x1.2220c337081a7p+4"]),
            "sin": (_sin, math.sin, [1.0, -2.5, 1e4, 3e6],
                    ["0x1.aed548f090ceep-1", "-0x1.326af0dcfcab0p-1", "-0x1.38f2fa75d9289p-2", "-0x1.c1c972eb2f877p-1"]),
            "cos": (lambda x: _sin(x, 1), math.cos, [1.0, -2.5, 1e4, 3e6],
                    ["0x1.14a280fb5068cp-1", "-0x1.9a2f7ef858b7dp-1", "-0x1.e780e88ec4409p-1", "0x1.e93a1503a252dp-2"]),
            "power 12": (lambda x: _whole_power(x, 12), lambda x: x ** 12, [1.0001, -1.5, 0.999],
                         ["0x1.004eafbc60f3cp+0", "0x1.037e200000000p+7", "0x1.f9e3c20b09e74p-1"]),
        }
        for name, (steady, library, inputs, bits) in cases.items():
            found = [float(value) for value in steady(np.array(inputs))]
            self.assertEqual([value.hex() for value in found], bits, name)
            for x, value in zip(inputs, found):
                self.assertLessEqual(abs(value - library(x)), 2 * math.ulp(library(x)), f"{name} at {x}")

    def test_a_far_angle_has_its_true_sine_at_one_point_as_in_many(self):
        """From the third review. Past 823,549 the sine of one number lost its far correction, since numpy hands one number
        back as a scalar, whose copy keeps no writes. The sine was 0 and the cosine 1, so Z3 refuted sin(x) > 0 at a best
        guess where it holds. Every way to the sine, for one number or many, now agrees with 80-digit arithmetic."""
        import mpmath
        from formalgen.solvers.z3 import _OPS, _fails, _sin, _steady
        angles = [823_549.766, 823_551.0, 1_500_000.0, 1_499_992.5450099884, -1_250_000.25, 3e9, 9e14]
        with mpmath.workdps(80):
            true = {x: (float(mpmath.sin(mpmath.mpf(x))), float(mpmath.cos(mpmath.mpf(x)))) for x in angles}
        for x in angles:
            for shift, (way, value) in enumerate(zip((_OPS["sin"], _OPS["cos"]), true[x])):
                for found in (way(x), way(np.float64(x)), way(np.array(x)), way(np.array([x, 2.0]))[0], _sin(np.array([[1.0, x]]), shift)[0, 1]):
                    self.assertLessEqual(abs(float(found) - value), 2 * math.ulp(value), (x, shift))
        # Through a model, as the best guess, a case and the draws are judged: one point, and many at once.
        spec = {"quantities": {"x": {"low": 823_549.765, "high": 9e14}}, "result": "r", "formula": "sin(x) + 2 * cos(x)", "claim": ["<", 3]}
        m = _steady(Model(spec).narrowed())
        for x in angles[:4] + angles[5:]:
            value = true[x][0] + 2 * true[x][1]
            for found in (m.at({"x": x}), m.at({"x": np.array([x, 1e6])})[0]):
                self.assertLessEqual(abs(float(found) - value), 4 * math.ulp(3.0), x)
        sin_pos = {"quantities": {"x": {"low": 823_549.765, "high": 823_552.665}}, "result": "r", "formula": "sin(x)", "claim": [">", 0]}
        m = _steady(Model(sin_pos).narrowed())
        self.assertAlmostEqual(m.best()["x"], 823_551.215, places=6)
        self.assertTrue(m.holds(float(m.at(m.best()))), "The best guess holds, as the answer judges it")
        self.assertFalse(_fails(m, {"x": 823_551.0}), "A case is judged at one point")
        self.assertTrue(np.all(m.holds(m.at({"x": np.linspace(823_549.765, 823_552.665, 1001)}))))
        mains = {"quantities": {"t": {"low": 3000, "high": 3600, "unit": "s"}}, "result": "v", "unit": "V", "formula": "325 * sin(314.159 * t)",
                 "claim": ["<", 330]}
        m = _steady(Model(mains).narrowed())
        with mpmath.workdps(80):
            volts = float(325 * mpmath.sin(mpmath.mpf(314.159 * 3351.6)))
        self.assertAlmostEqual(volts, -252.4, places=1)
        self.assertAlmostEqual(float(m.at({"t": 3351.6})), volts, places=9)
        self.assertAlmostEqual(float(m.at({"t": np.array([3351.6])})[0]), volts, places=9)

    def test_far_angles_count_at_their_cost_and_so_does_their_first_look(self):
        """From the third review. Past 823,549 each point went through a loop in decimals, and the 20,000 draws of each
        interval question's first look counted nowhere: far1 cost 30 CPU seconds against main's 0.05. The quarter turns
        of far angles now come in whole numbers for whole arrays, to the same bits, and each sine or cosine that reaches
        past _FAR counts FAR_PART parts at every point, in the first look as in the loop."""
        import time
        import mpmath
        from formalgen.solvers import z3 as solver
        rng = np.random.default_rng(3)
        angles = np.concatenate([rng.uniform(823_550, 2e6, 500), np.exp(rng.uniform(np.log(823_550), np.log(1e300), 500)),
                                 np.arange(524_288, 524_788) * (math.pi / 2), [1.7976931348623157e308, 6381956970095103 * 2.0 ** 797]])
        angles = angles * rng.choice([-1, 1], len(angles))
        r, turns = solver._quarter_turns(angles)
        with mpmath.workdps(400):
            for x, left, turned in zip(angles, r, turns):  # Exactly as 400 digits give them.
                k = mpmath.nint(mpmath.mpf(x) / (mpmath.pi / 2))
                self.assertEqual((float(left), int(turned)), (float(mpmath.mpf(x) - k * mpmath.pi / 2), int(k % 4)), x)
        sin_pos = {"quantities": {"x": {"low": 823_549.765, "high": 823_552.665}}, "result": "r", "formula": "sin(x)", "claim": [">", 0]}
        m, spent = solver._steady(Model(sin_pos).narrowed()), [0]
        self.assertEqual(solver._enclosed(m, 1.0, 100_000, None, spent), ("open", None))
        self.assertEqual(spent, [solver.FAR_PART * (1 + 2 + 20_000)])  # The start, the corners and the draws, before the look.
        start = time.process_time()  # The reviewer's claims, which took 30 to 172 seconds each.
        self.assertEqual(ask(sin_pos)["status"], "inconclusive")
        cos_far = {"quantities": {"x": {"low": 1e6, "high": 2e6}}, "result": "r", "formula": "cos(x)", "claim": ["<", 0.99]}
        self.assertEqual(ask(cos_far)["details"]["says"], "The nearest case where it fails is x 1,499,884.4, where r is 0.9947.")  # As main says.
        for terms, limit in ((1, 0.99), (10, 1.5)):  # far1 and far10: each case fails in 40 digits.
            formula = " + ".join(["sin(x)", *(f"sin(x + {k})" for k in range(1, terms))])
            found = ask({"quantities": {"x": {"low": 1e6, "high": 2e6}}, "result": "r", "formula": formula, "claim": ["<", limit]})
            x = re.search(r"fails is x ([\d,.]+), where", found["details"]["says"]).group(1).replace(",", "")  # Six digits may not hold it.
            with mpmath.workdps(40):
                self.assertGreaterEqual(sum(mpmath.sin(mpmath.mpf(x) + k) for k in range(terms)), limit, found["details"]["says"])
        self.assertLess(time.process_time() - start, 30)

    def test_twelve_long_names_stay_within_what_the_page_reads(self):
        """From the review: twelve quantities with long names, every starting point worked out, as on a claim cheap enough
        for all of them. Each start lists its box and its case in the order of the ranges, so the names are sent once."""
        import formalgen.solvers.z3 as solver
        names = [f"quantity_with_a_long_name_number_{k}".ljust(40, "x") for k in range(12)]
        model = {"quantities": {name: {"low": 0, "high": 1 + k % 3, "unit": "units of something"} for k, name in enumerate(names)},
                 "result": "r", "formula": " + ".join(f"{a}*{b}" for a, b in zip(names, names[1:] + names[:1])), "claim": ["<", 30]}
        with patch.object(solver, "BUDGET", 10 ** 9):
            found = ask(model)
        self.assertEqual(found["status"], "counterexample")
        shows = found["details"]["shows"]
        self.assertEqual(shows["left"], 0, "Every starting point is worked out")
        self.assertLessEqual(len(json.dumps(shows)), 64 << 10)
        for start in shows["starts"]:
            self.assertEqual([len(start["box"]), len(start["case"]["at"])], [12, 12])

    def test_nothing_z3_made_for_one_answer_stays_alive_after_it(self):
        """A hosted desk answers claim after claim in one process. Each claim's Z3 context, with all it holds, goes as
        soon as the answer is given, not when Python next looks for loops."""
        import gc
        import z3 as engine
        ask(TILL)
        gc.collect()
        gc.disable()
        try:
            before = sum(isinstance(item, engine.Context) for item in gc.get_objects())
            ask(TILL)
            ask(TILL | {"claim": ["<", 25]})
            after = sum(isinstance(item, engine.Context) for item in gc.get_objects())
        finally:
            gc.enable()
        self.assertEqual(after, before)

    def test_the_same_input_gives_the_same_evidence_in_a_fresh_process_and_on_a_busy_computer(self):
        here = json.dumps(ask(TILL), sort_keys=True)
        self.assertEqual(json.dumps(ask(TILL), sort_keys=True), here)
        script = ("import json, sys; from milfoil import agent; r = agent.run(json.loads(sys.argv[1])); "
                  "print(json.dumps(r['result']['profiles']['mathematical_possibility'][0]['evidence'][0], sort_keys=True))")
        busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4)]
        try:
            fresh = subprocess.run([sys.executable, "-c", script, json.dumps(request(TILL))], cwd=ROOT, capture_output=True, text=True,
                                   timeout=600, check=True).stdout.strip()
        finally:
            for process in busy:
                process.kill()
                process.wait()
        self.assertEqual(fresh, here)


class CodeTests(unittest.TestCase):
    """Code beside the model, so that Z3 states the rules really in force."""

    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", ("z3",)))

    def failed(self, words, model, code):
        found = ask(model, code)
        self.assertEqual(found["status"], "error")
        self.assertRegex(found["details"]["error"], words)

    def test_everyday_life_every_seating_breaks_a_wish_at_a_round_table(self):
        # By hand: every seating with Ann in seat 1 and Hal in seat 8, counted.
        others, fewest = ["Ben", "Cy", "Dee", "Eve", "Finn", "Gus"], 99
        for order in permutations(range(2, 8)):
            seat = dict(zip(others, order)) | {"Ann": 1, "Hal": 8}
            beside = lambda a, b: abs(seat[a] - seat[b]) in (1, 7)  # noqa: E731
            kept = [beside("Ann", "Ben"), beside("Cy", "Dee"), beside("Eve", "Finn"), not beside("Gus", "Hal"), not beside("Ann", "Hal")]
            fewest = min(fewest, kept.count(False))
        found = worked("seating")
        self.assertEqual(found["status"], "supported")
        says = found["details"]["says"]
        self.assertIn("It rests on “Ann sits by the kitchen door, in seat 1” and “Hal sits by the window, in seat 8”, given that “at a "
                      "round table seat 8 is next to seat 1”.", says)
        self.assertIn(f"where wishes broken is {fewest}.", says)
        self.assertEqual(found["details"]["shows"]["closest"]["value"], fewest)

    def test_rules_and_law_the_landlords_blame_cannot_stand_with_his_own_expert(self):
        # By hand: damp seen in June that takes eight months to show began by October, before the March move-in. It could
        # stand only if it showed within June less March.
        seen, moved_in = 6, 3
        self.assertLess(seen - 8, moved_in)
        found = worked("tenancy")
        self.assertEqual(found["status"], "counterexample")
        self.assertIn(f"The smallest change that frees it is {seen - moved_in} in place of 8 in “such damp takes at least 8 months to show”.",
                      found["details"]["says"])
        self.assertIn("given that “damp shows only once it has had time to”", found["details"]["says"])

    def test_health_a_dose_every_eight_hours_falls_at_night(self):
        def fine(first, gap):
            times = [first + k * gap for k in range(3)]
            return all(t % 24 in (7, 13, 19) and 7 <= t % 24 < 23 for t in times)
        self.assertFalse(any(fine(first, 8) for first in range(24)))
        nearest = min((gap for first in range(24) for gap in range(1, 13) if fine(first, gap)), key=lambda gap: abs(gap - 8))
        found = worked("doses")
        self.assertEqual(found["status"], "inconclusive")
        self.assertIn("What was said cannot all be true at once:", found["details"]["says"])
        self.assertIn(f"The smallest change that frees it is {nearest} in place of 8 in “every 8 hours”.", found["details"]["says"])

    def test_money_shares_by_room_size_leave_ann_more_than_she_agreed(self):
        share = 1800 * 14 / (14 + 11 + 9)
        found = worked("rent")
        self.assertEqual(found["status"], "inconclusive")
        says = found["details"]["says"]
        self.assertIn("“each pays in proportion to room size” and “Ann pays 700” cannot stand together, given that “the three payments "
                      "make up the rent”", says)
        self.assertIn(f"{share:.6g} in place of 700 in “Ann pays 700”", says)

    def test_science_four_thermometers_cannot_all_be_within_half_a_degree(self):
        readings = [21.0, 21.4, 22.1, 20.8]
        spread = max(readings) - min(readings)
        lowest_truth = max(readings[:2] + readings[3:]) - 0.5  # Without the third, the truth lies within half a degree of the rest.
        found = worked("thermometers")
        self.assertEqual(found["status"], "inconclusive")
        says = found["details"]["says"]
        self.assertIn(f"{spread / 2:.6g} in place of 0.5 in “each is within 0.5 degrees of the truth”", says)
        self.assertIn(f"{min(readings) + 0.5 + 0.5:.6g} in place of 22.1 in “the third reads 22.1”", says)
        self.assertLess(lowest_truth, min(readings) + 0.5)

    def test_relationships_at_most_three_friends_can_go_together(self):
        most = 0
        for months in product((6, 7, 8), repeat=4):
            for goes in product((False, True), repeat=4):
                ann, ben, cy, dee = goes
                wishes = [not ann or ben, not ben or months[1] == 7, not cy or months[2] != 7, not dee or cy or ann]
                together = all(months[a] == months[b] for a in range(4) for b in range(4) if goes[a] and goes[b])
                if all(wishes) and together:
                    most = max(most, sum(goes))
        found = worked("holiday")
        self.assertEqual(found["status"], "supported")
        says = found["details"]["says"]
        self.assertIn("It rests on “Ben can only go in July” and “Cy cannot go in July”, given that “those who go, go together”.", says)
        self.assertIn(f"where friends who go is {most}.", says)

    def test_taste_and_culture_a_poem_that_takes_up_every_third_line_cannot_end_as_it_began(self):
        def poems(last_apart):
            found = 0
            for s in product(range(3), repeat=8):
                one, two = s[0:4], s[4:8]
                rhyme = all(v[0] == v[1] == v[3] for v in (one, two))
                taken = two[0] == one[2] and two[2] == two[0]
                found += rhyme and one[2] != one[0] and taken and (not last_apart or two[2] != two[0])
            return found
        self.assertEqual(poems(True), 0)
        self.assertGreater(poems(False), 0)
        found = worked("poem")
        self.assertEqual(found["status"], "inconclusive")
        says = found["details"]["says"]
        self.assertIn("“line 3 stands apart in the last verse”", says.split("The smallest change")[0])
        self.assertIn("giving up “line 3 stands apart in the last verse”", says)

    def test_engineering_the_kitchen_fits_two_circuits_until_the_kettle_passes_twelve_amps(self):
        def fewest(kettle):
            amps, best = [kettle, 8, 5, 4, 2, 1], 9
            for first in product((0, 1), repeat=6):
                if first[0] != first[1]:
                    load = sum(a * f for a, f in zip(amps, first))
                    best = min(best, (load > 16) + (sum(amps) - load > 16))
            return best
        found = worked("circuits")
        self.assertEqual(found["status"], "counterexample")
        self.assertIn("as at kettle amps 11 A, on the first circuit", found["details"]["says"])
        self.assertEqual(fewest(11), 0)
        shows = found["details"]["shows"]
        kettle_at = list(shows["ranges"]).index("kettle_amps")  # A start's box and case list their values in this order.
        for start in shows["starts"]:
            if "box" in start:
                for kettle in np.linspace(*start["box"][kettle_at], 7):
                    self.assertGreater(fewest(float(kettle)), 0, "No split works anywhere Z3 proved it")
            self.assertEqual(fewest(start["case"]["at"][kettle_at]), 0, "Each case just outside is a split that works")

    def test_a_proof_beside_the_code_names_what_was_said_and_the_ends_it_rests_on(self):
        found = ask(TILL | {"claim": ["<", 25]}, RULE)
        self.assertEqual(found["status"], "supported")
        self.assertEqual(found["details"]["says"], (
            "No case that fits what was said fails. It rests on “service never takes longer than 100 seconds” and minutes between "
            "customers at least 2. It comes closest at seconds to serve 100, minutes between customers 2, where average wait is "
            "8.333 minutes. The smallest change that lets it fail is minutes between customers at least 1.77778 in place of 2. The "
            "formula alone finds no exception inside your ranges."))
        self.assertEqual(found["details"]["small"]["status"], "supported")  # The common check, kept beside it.

    def test_a_result_in_other_units_than_the_formula_counts_as_undecided(self):
        code = RULE.replace("average_wait = serve * serve", "average_wait = 60 * serve * serve")
        found = ask(TILL, code)
        self.assertEqual(found["status"], "inconclusive")
        self.assertIn("The two disagree, so this counts as undecided.", found["details"]["says"])

    def test_yes_or_no_counted_with_if_and_and_is_settled_and_a_product_of_unknowns_is_named(self):
        """The blind test's choir: the sopranos stand in front, the four tallest at the back, and two of them are both."""
        model = {"quantities": {"wishes": {"low": 2, "high": 2}}, "result": "wishes_met", "formula": "wishes - 1", "claim": ["<", 2]}
        found = ask(model, CHOIR)
        self.assertEqual(found["status"], "inconclusive")
        self.assertTrue(found["details"]["says"].startswith(
            "What was said cannot all be true at once: “two of the four tallest are sopranos”, “all sopranos stand in front” and "
            "“the four tallest stand at the back” cannot stand together."), found["details"]["says"])
        multiplied = CHOIR
        for one, other, value in (("soprano", "tall", 1), ("soprano", "back", 1), ("tall", "back", 0)):
            both = f"{other}[i]" if value else f"(1 - {other}[i])"
            multiplied = multiplied.replace(f"If(And({one}[i] == 1, {other}[i] == {value}), 1, 0)", f"{one}[i] * {both}")
        self.assertNotIn("If(And(", multiplied.split("wishes_met")[0])
        found = ask(model, multiplied)
        self.assertEqual(found["status"], "inconclusive")
        self.assertIn("The code multiplies one unknown by another, which Z3 cannot always settle.", found["details"]["says"])

    def test_a_case_names_at_most_eight_of_the_codes_own_unknowns_and_counts_the_rest(self):
        """From a desk turn: ten stops, the courier's own times, and the reader's stop among them."""
        model = {"quantities": {"gap": {"low": 40, "high": 90, "unit": "s"}}, "result": "first_to_last", "unit": "s",
                 "formula": "9 * gap", "claim": [">", 600]}
        code = ("times = [" + ", ".join(f'number("stop {n}")' for n in
                                        "one two three four five six seven eight nine ten".split()) + "]\n"
                'mine = whole("my stop", 1, 10)\n'
                "for i in range(10):\n"
                '    said("all ten were between 1405 and 1415", And(times[i] >= 0, times[i] <= 600))\n'
                '    said("mine was at 1410", Implies(mine == i + 1, times[i] == 300))\n'
                "for i in range(9):\n"
                '    rule("each stop follows the last by the gap", times[i + 1] == times[i] + gap)\n'
                "first_to_last = times[9] - times[0]")
        says = ask(model, code)["details"]["says"]
        self.assertIn("“all ten were between 1405 and 1415”", says)
        self.assertRegex(says, r"One case that fits what was said is gap [\d.]+ s, stop one [\d.]+, .*stop eight [\d.]+ and 3 more, where")

    def test_code_that_only_works_out_a_sum_or_looks_at_an_unknown_is_turned_away(self):
        model = {"quantities": {"a": {"low": 0, "high": 1}}, "result": "y", "formula": "a * 2", "claim": ["<", 3]}
        response = agent.run(request(model, "y = a * 2"))
        self.assertFalse(response["ok"])
        self.assertIn("One sum anybody can see needs no Z3", response["message"])
        self.failed("Line 2: if, while, and, or, not, in and a chain such as a < b < c cannot look at an unknown", model,
                    'said("a is small", a < 1)\nif a > 0.5:\n    y = a\nelse:\n    y = 0')
        self.failed("The rules cannot all hold at once: “a is above one half” and “a is below one quarter”", model,
                    'rule("a is above one half", a > 0.5)\nrule("a is below one quarter", a < 0.25)\ny = a * 2')
        self.failed("Z3 cannot work out exp of an unknown", model, 'said("a is small", a < 1)\ny = exp(a)')
        self.failed("both said and a rule", model, 'said("a is small", a < 1)\nrule("a is small", a < 2)\ny = a * 2')

    def test_the_smallest_change_for_an_equality_is_the_nearest_value_that_frees_it(self):
        """From the review. Where the values that stand have a gap, the nearer end of their span is not the nearest value."""
        model = {"quantities": {"a": {"low": 0, "high": 10}}, "result": "r", "formula": "a * 2", "claim": ["<", 100]}

        def change(code, model=model):
            return re.search(r"The smallest change that frees it is (.*?)\. The formula", ask(model, code)["details"]["says"]).group(1)

        # x is even, and said to be 5: 4 and 6 stand, where 0 and 10 are the ends of the span.
        self.assertIn(change('x = whole("x", 0, 10)\nk = whole("half of x", 0, 5)\nrule("x is even", x == 2 * k)\n'
                             'said("x is 5", x == 5)\nr = x + 0 * a'), {"4 in place of 5 in “x is 5”", "6 in place of 5 in “x is 5”"})
        self.assertIn(change('x = number("x")\nrule("x is at most 3 or at least 7", Or(x <= 3, x >= 7))\n'
                             'rule("x lies between 0 and 10", And(x >= 0, x <= 10))\nsaid("x is 5", x == 5)\nr = x + 0 * a'),
                      {"3 in place of 5 in “x is 5”", "7 in place of 5 in “x is 5”"})
        # The reviewer's brute force. By hand: every case the other statements allow, and the sums in it nearest 9.
        cases = [(x, y, z) for x, y, z in product(range(7), repeat=3) if x + y >= 2 and x - z <= 3 and x + y - z <= 8 and 2 * x <= 0]
        sums = {2 * y + 2 * z for _, y, z in cases}
        nearest = {total for total in sums if abs(total - 9) == min(abs(other - 9) for other in sums)}
        self.assertEqual(nearest, {8, 10})
        code = ('x = whole("x count", 0, 6)\ny = whole("y count", 0, 6)\nz = whole("z count", 0, 6)\n'
                'said("x plus y at least 2", 1*x + 1*y >= 2)\nsaid("x minus z at most 3", 1*x + -1*z <= 3)\n'
                'said("x plus y minus z at most 8", 1*x + 1*y + -1*z <= 8)\nsaid("2 times x at most 0", 2*x <= 0)\n'
                'said("2 times y plus 2 times z is 9", 2*y + 2*z == 9)\nr = x + y + z + 0 * a')
        self.assertIn(change(code), {f"{total} in place of 9 in “2 times y plus 2 times z is 9”" for total in nearest})
        # A price that is neither 15 nor 18: any price next to 15 frees it, so none is nearest. Z3 says to give it up.
        bill = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 100]}
        self.assertEqual(change('n = whole("diners", 1, 4)\npaid = number("bill paid")\n'
                                'rule("the bill is what each paid times the diners", paid == price * n)\n'
                                'rule("the diners are the people", people == n)\nbill = paid\nsaid("four came", n == 4)\n'
                                'said("the price was neither 15 nor 18", And(price != 15, price != 18))\n'
                                'said("the price was 15", price == 15)', bill),
                         "giving up “the price was neither 15 nor 18” or giving up “the price was 15”")

    def test_a_clash_is_called_the_shortest_only_where_z3_settled_every_shorter_list(self):
        """From the review. Whether x squared is twice y squared, for whole numbers up to a million, is past Z3's units on
        its own. That one statement may clash by itself, so the clash of two that Z3 names may not be the shortest."""
        model = {"quantities": {"a": {"low": 0, "high": 10}}, "result": "r", "formula": "a * 2", "claim": ["<", 100]}
        found = ask(model, 'x = whole("x", 1, 1000000)\ny = whole("y", 1, 1000000)\n'
                           'said("x squared is twice y squared", x * x == 2 * y * y)\nsaid("x is at least 5", x >= 5)\n'
                           'said("x is at most 3", x <= 3)\nr = x + y + 0 * a')
        says = found["details"]["says"]
        self.assertIn("“x is at least 5” and “x is at most 3” cannot stand together. Z3 could not rule out a shorter list.", says)
        self.assertFalse(found["details"]["shows"]["shortest"])
        found = worked("doses")  # Where Z3 settles every shorter list, it says nothing of the kind.
        self.assertTrue(found["details"]["shows"]["shortest"])
        self.assertNotIn("shorter list", found["details"]["says"])

    def test_python_asking_whether_an_unknown_equals_a_number_is_turned_away_at_its_line(self):
        """From the review. Python asks z3 whether price == 15 is true, and z3 answers by comparing shapes: no. The
        condition then drops out without a word, and Z3 proves claims the words contradict."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 100]}
        head = ('n = whole("diners", 1, 4)\npaid = number("bill paid")\nrule("the bill is what each paid times the diners", paid == price * n)\n'
                'rule("the diners are the people", people == n)\n')
        forms = {"and": 'said("they paid 15 each and the bill was 40", (price == 15) and (paid == 40))',
                 "or": 'said("they paid 15 each or the bill was 40", (paid == 40) or (price == 15))',
                 "not": 'said("the price was not 15", not (price == 15))',
                 "not in": 'said("the price was neither 15 nor 18", price not in [15, 18])',
                 "chained": 'said("the price and the bill paid were both 15", price == 15 == paid)',
                 "if": "if n == 2:\n    paid = price * 2"}
        for form, line in forms.items():
            with self.subTest(form):
                self.failed("Line 5: if, while, and, or, not, in and a chain such as a < b < c cannot look at an unknown", model,
                            f'{head}{line}\nsaid("two people came", n == 2)\nbill = paid')
        # Written with And, the same words are settled: 15 each never makes 40 for a whole number of diners.
        found = ask(model, f'{head}said("they paid 15 each and the bill was 40", And(price == 15, paid == 40))\n'
                           'said("two people came", n == 2)\nbill = paid')
        self.assertIn("What was said cannot all be true at once: “they paid 15 each and the bill was 40” cannot stand together, "
                      "given that “the bill is what each paid times the diners”", found["details"]["says"])
        # Python's rules last only while the code runs. Z3's own work afterwards keeps z3's.
        import z3
        from formalgen.solvers._z3_code import _Code
        code = _Code.__new__(_Code)
        code.ctx = z3.Context()
        x = z3.Int("x", code.ctx)
        with code._python():
            self.assertRaises(z3.Z3Exception, bool, x == 5)
            self.assertTrue(bool(x == x) and (x / 2).is_real() and (x // 2).is_int() and (x % -2).is_int())
        self.assertFalse(bool(x == 5))
        self.assertTrue((x / 2).is_int())
        self.assertNotIn("__bool__", vars(z3.BoolRef))
        self.assertNotIn("__floordiv__", vars(z3.ArithRef))

    def test_a_set_a_dict_or_is_never_looks_at_an_unknown(self):
        """From the second review. A set or a dict looks a z3 term up by its shape, never by its value, so n in {3, 4} was
        false whatever n is, and is compares two things, not two numbers. Each proved a claim the code contradicts, or
        named a clash where there is none."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 100]}
        head, tail = 'n = whole("diners", 1, 4)\n', 'rule("the diners are the people", people == n)\nbill = price * n + extra'
        forms = {"in a set": (3, "extra = 0\nif n in {3, 4}:\n    extra = 50\n"), "not in a set": (3, "extra = 50\nif n not in {1, 2}:\n    extra = 0\n"),
                 "get": (2, "extra = {1: 0, 2: 0, 3: 50, 4: 50}.get(n, 0)\n"), "in a dict": (3, 'extra = 0\nif n in {3: "big", 4: "big"}:\n    extra = 50\n'),
                 "in set()": (3, "extra = 0\nif n in set([3, 4]):\n    extra = 50\n"), "a key": (2, "extra = {1: 0, 2: 0, 3: 50, 4: 50}[n]\n"),
                 "said in a set": (2, 'said("three or four came", n in {3, 4})\nextra = 0\n'),
                 "len of a set": (3, 'm = whole("second table", 1, 4)\nsaid("both tables seat as many", len({n, m}) == 1)\nextra = 0\n')}
        for form, (line, middle) in forms.items():
            with self.subTest(form):
                self.failed(f"Line {line}: A set or a dict cannot hold an unknown, nor look one up", model, head + middle + tail)
        response = agent.run(request(model, head + "extra = 0\nif n is 3 or n is 4:\n    extra = 50\n" + tail))
        self.assertFalse(response["ok"])
        self.assertIn("Line 3: is asks whether two things are one and the same, not whether two numbers are equal", response["message"])
        found = ask(model, head + "extra = None\nif extra is None:\n    extra = 0\n" + tail)  # is None keeps its meaning.
        self.assertEqual(found["status"], "supported", found["details"]["says"])
        # Written with Or, the same rule is settled: three diners at 20 EUR pay 110.
        found = ask(model, head + "extra = If(Or(n == 3, n == 4), 50, 0)\n" + tail)
        self.assertIn("The nearest case where it fails is price 16.7 EUR, people 3, diners 3, where bill is 100.1 EUR.", found["details"]["says"])
        # Outside the code z3's own terms are looked up as before.
        import z3
        from formalgen.solvers._z3_code import _Code
        code = _Code.__new__(_Code)
        code.ctx = z3.Context()
        x, kept = z3.Int("x", code.ctx), (vars(z3.AstRef)["__hash__"], vars(z3.ExprRef)["__hash__"])
        with code._python():
            self.assertRaises(z3.Z3Exception, hash, x)
        self.assertEqual({x: 1}[x], 1)
        self.assertEqual((vars(z3.AstRef)["__hash__"], vars(z3.ExprRef)["__hash__"]), kept)

    def test_a_power_of_whole_numbers_works_as_in_python(self):
        """From the second review. z3 kept 2 ** -1 a whole number, 0, so a bill of 13.3 EUR read as 0 and three people
        paying a third each read as a clash. In Python, 0 to a power below zero and a number below zero to a fraction
        have no value, so they are no case, where z3 gives 0."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": [">", 0]}
        head = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\n'
        found = ask(model, head + "bill = price * n * 2 ** -(n - 1)")
        self.assertEqual(found["status"], "supported", found["details"]["says"])
        # A halving Z3 cannot settle leaves the case only the closest it found, and the sentence says so.
        self.assertIn(" The closest case Z3 found is price 10 EUR, people 1, diners 1, where bill is 10 EUR.", found["details"]["says"])
        found = ask(model | {"claim": ["<", 100]}, head + 'said("each paid a third", 3 * n ** -1 == 1)\nbill = price * n')
        self.assertIn("It comes closest at price 20 EUR, people 3, diners 3, where bill is 60 EUR.", found["details"]["says"])
        found = ask(model, 'n = whole("diners", 0, 4)\nsaid("some may not come", n >= 0)\nbill = price * people * n ** -1')
        self.assertNotEqual(found["status"], "counterexample", found["details"]["says"])
        self.assertNotIn("diners 0,", found["details"]["says"])
        found = ask({"quantities": {"a": {"low": 0, "high": 1}}, "result": "r", "formula": "a * 2", "claim": [">=", 0]},
                    'x = number("x")\nrule("x lies between -1 and 1", And(x >= -1, x <= 1))\nr = x ** 0.5 + x + 0 * a')
        self.assertEqual(found["status"], "supported", found["details"]["says"])

    def test_a_smallest_change_stands_only_where_the_plain_solver_confirms_it(self):
        """z3's optimizer can answer outside what it was given. With two to the n said to be 8, it named price at most
        32.3333 EUR in place of 20, from a case at n 4, where two to the n is 16. At n 3 that price makes a bill of 97."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 100]}
        head = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\n'
        found = ask(model, head + 'said("two to the n is 8", 2 ** n == 8)\nbill = price * n')
        self.assertIn("The smallest change that lets it fail is giving up price at most 20 EUR.", found["details"]["says"])
        found = ask(model, head + 'said("n squared is 9", n ** 2 == 9)\nbill = price * n')  # Where the optimizer's answer stands, it is kept.
        self.assertIn("The smallest change that lets it fail is price at most 33.3333 EUR in place of 20.", found["details"]["says"])

    def test_division_between_whole_numbers_works_as_in_python(self):
        """From the review. 30 guests at 4 tables is 7.5 a table, where z3 alone would divide the whole numbers to 7 and
        prove the claim of at most 7."""
        model = {"quantities": {"guests": {"low": 20, "high": 40}, "tables": {"low": 3, "high": 6}}, "result": "guests_per_table",
                 "formula": "guests / tables", "claim": ["<=", 7]}
        code = ('g = whole("guests counted", 20, 40)\nt = whole("tables set", 3, 6)\nsaid("30 guests came", g == 30)\n'
                'said("4 tables were set", t == 4)\nrule("the guests are those counted", guests == g)\n'
                'rule("the tables are those set", tables == t)\nguests_per_table = g / t')
        found = ask(model, code)
        self.assertEqual(found["status"], "counterexample", found["details"]["says"])
        self.assertIn(f"where guests per table is {30 / 4:g}", found["details"]["says"])
        # // and % round down as Python's do, also with a negative divisor, where z3's own rounds towards zero.
        n, d = 7, -2
        model = {"quantities": {"a": {"low": 0, "high": 1}}, "result": "r", "formula": "a * 2", "claim": ["<", 1000]}
        code = (f'n = whole("n", -10, 10)\nd = whole("d", -10, 10)\nsaid("n is {n}", n == {n})\nsaid("d is {d}", d == {d})\n'
                "r = 100 * (n // d) + 10 * (n % d) + n / d + (n + 0.5) % 2 + 0 * a")
        found = ask(model, code)
        self.assertEqual(found["details"]["shows"]["closest"]["value"], 100 * (n // d) + 10 * (n % d) + n / d + (n + 0.5) % 2)
        self.failed("Line 1: division by zero", model, 'n = whole("n", 0, 3) / 0\nsaid("n is small", n < 1)\nr = n + a')

    def test_a_division_whose_result_goes_nowhere_still_needs_a_divisor_other_than_zero(self):
        """From the third review. Python works out share = price / (n - 3) even where share goes nowhere, and at 3 diners
        it stops with ZeroDivisionError. Only divisions that reached a statement or the result were kept from zero, so 3
        diners came back as the nearest case that fails. It is no case."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 50]}
        head = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\nsaid("at most three", n <= 3)\n'
        kept = ask(model, head + "each = price / (n - 3)\nbill = price * n + 0 * each")
        self.assertIn("It comes closest at price 20 EUR, people 2, diners 2, where bill is 40 EUR.", kept["details"]["says"])
        for code in ("share = price / (n - 3)\nextra = 0\nif share == share:\n    extra = 0\nbill = price * n + extra",
                     "each = price / (n - 3)\nextra = 0\nif each - each == 0:\n    extra = 0\nbill = price * n + extra",
                     "extra = 0\nif 0 * (price / (n - 3)) == 0:\n    extra = 0\nbill = price * n + extra",
                     "unused = (n - 3) ** -1\nbill = price * n"):
            found = ask(model, head + code)
            self.assertEqual((found["status"], found["details"]["says"]), (kept["status"], kept["details"]["says"]), code)

    def test_a_division_that_an_if_keeps_from_a_case_needs_nothing_there(self):
        """From the confirming pass. share = If(n > 3, price / (n - 3), 0) kept 3 diners out of every case, as if the code
        divided by zero there. So the claim was proved by leaving out the very case the If guards, where the bill is 60
        EUR. If is the code's one way to guard a division, and Implies says nothing once its condition fails: a division,
        power or square root now counts only where the code reaches it."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 55]}
        head = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\nsaid("at most three", n <= 3)\n'
        fails = "The nearest case where it fails is price 18.4 EUR, people 3, diners 3, where bill is 55.2 EUR."
        for share in ("If(n > 3, price / (n - 3), 0)", "If(n != 3, price / (n - 3), 0)", "If(n <= 3, 0, price / (n - 3))",
                      "If(n > 3, (n - 3) ** -1, 0)", "If(n >= 4, sqrt(n - 4), 0)"):
            found = ask(model, f"{head}share = {share}\nbill = price * n + share")
            self.assertEqual(found["status"], "counterexample", share)
            self.assertIn(fails, found["details"]["says"], share)
        found = ask(model, head + 'share = number("share")\nrule("past three each pays a share", Implies(n > 3, share == price / (n - 3)))\n'
                    "bill = price * n")
        self.assertIn("fails is price 18.4 EUR, people 3, diners 3, share 0, where bill is 55.2 EUR.", found["details"]["says"])
        # The condition of an If is worked out in every case, and so is a division in it: 3 diners stays out.
        found = ask(model, head + "share = If(price / (n - 3) > 100, 1, 0)\nbill = price * n + share")
        self.assertEqual(found["status"], "supported", found["details"]["says"])

    def test_and_and_or_keep_a_case_from_a_division_as_python_reads_them(self):
        """From the confirming pass of 95f6218 (F1). And and Or kept no case from a division, so
        If(Or(Not(n > 3), price / (n - 3) > 0), 0, 5) was proved by leaving out 3 diners, where the same condition written
        with Implies fails there. And and Or now read their parts left to right, as Python's and and or do. all() and
        any() still work out their whole list, as Python builds it, and each call of a statement counts on its own: a
        second call that divides by zero at 3 diners keeps them out, whatever the first call says."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 55]}
        head = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\nsaid("at most three", n <= 3)\n'
        fails = "The nearest case where it fails is price 18.4 EUR, people 3, diners 3, where bill is 55.2 EUR."
        for share in ("If(Or(Not(n > 3), price / (n - 3) > 0), 0, 5)", "If(And(n > 3, price / (n - 3) > 4), 2, 0)",
                      "If(And(n != 3, price / (n - 3) > 0), 1, 0)", "If(Or(n == 3, price / (n - 3) > 0), 0, 1)",
                      "If(And(n > 2, n > 3, price / (n - 3) > 4), 2, 0)"):
            found = ask(model, f"{head}share = {share}\nbill = price * n + share")
            self.assertEqual(found["status"], "counterexample", share)
            self.assertIn(fails, found["details"]["says"], share)
        for share in ("If(all([n != 3, price / (n - 3) > 0]), 1, 0)", "If(any([n == 3, price / (n - 3) > 0]), 0, 1)",
                      "If(And(price / (n - 3) > 0, n != 3), 1, 0)"):  # The whole list, or the division first: 3 diners stays out.
            found = ask(model, f"{head}share = {share}\nbill = price * n + share")
            self.assertEqual(found["status"], "supported", share)
        model["quantities"]["people"]["high"] = 3
        found = ask(model, 'n = whole("diners", 1, 3)\nrule("the diners are the people", people == n)\nsaid("few", n != 3)\n'
                    'said("few", price / (n - 3) < 100)\nbill = price * n')
        self.assertIn("fails. It rests on price at most 20 EUR. It comes closest at price 20 EUR, people 2, diners 2, where bill is 40 EUR. "
                      "The smallest change that lets it fail is price at most 27.5 EUR in place of 20.", found["details"]["says"])

    def test_code_with_no_value_anywhere_is_named_for_what_it_does(self):
        """From the third review. Code that divides by zero in every case blamed a sound rule, "The rules cannot all hold
        at once: “the diners are the people”", or with no rule gave a raw "ValueError: not enough values to unpack". What
        the code needs to have a value is now asked first, alone."""
        model = {"quantities": {"price": {"low": 10, "high": 20, "unit": "EUR"}, "people": {"low": 1, "high": 4}},
                 "result": "bill", "unit": "EUR", "formula": "price * people", "claim": ["<", 100]}
        head, said = 'n = whole("diners", 1, 4)\nrule("the diners are the people", people == n)\n', 'said("the price is as stated", price >= 10)\n'
        for code in (head + "bill = price * n / (n - n)", head + "bill = price * n / If(n > 10, 1, 0)", said + "bill = price * people / (people - people)"):
            self.failed("^The z3 code failed. The code divides by zero in every case it allows. Correct it", model, code)
        self.failed("The code takes the square root of a number below zero in every case it allows", model,
                    head + "bill = price * n + sqrt(-1 - price ** 2)")
        # From the confirming pass: the example came after "in every case it allows", and missed this one's cause, and
        # ends of 2.2 and 2.8 have numbers between them, if no whole one.
        self.failed("The code has a power with no number in every case it allows, such as 0 to a power below zero or a number below "
                    "zero to a fraction. Correct it", model, head + "bill = price * n + (n - 5) ** 0.5")
        for ends in ("4, 1", "2.2, 2.8"):
            self.failed("The ends of diners leave no whole number between them", model, said + f'n = whole("diners", {ends})\nbill = price * n')
        self.failed("The ends of share leave no number between them", model, said + 'share = number("share", 4, 1)\nbill = price * people + share')

    def test_a_hosted_desk_refuses_the_code(self):
        with patch.object(solving, "FULLER", ()):
            response = agent.run(request(TILL, RULE))
        self.assertFalse(response["ok"])
        self.assertIn("Code beside a model runs only on a local desk or the command line", response["message"])

    def test_the_code_gives_the_same_evidence_again_and_hands_over_little(self):
        first = worked("circuits")
        self.assertEqual(json.dumps(worked("circuits"), sort_keys=True), json.dumps(first, sort_keys=True))
        self.assertLessEqual(len(json.dumps(first["details"]["shows"])), 256 << 10)
        self.assertLess(first["details"]["units"], 6_000_000)


if __name__ == "__main__":
    unittest.main()
