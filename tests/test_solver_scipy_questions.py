"""SciPy's worked questions, one for each part of life, each answered a second way without SciPy in
tests/scipy_by_hand.py. Two of them, whose family to visit and which film to watch, resist numbers: only the order of
what each person wants goes in."""

import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from formalgen import fuller_model, milfoil as solving
from formalgen.small_model import Model
from formalgen.solvers import _scipy_run
from milfoil import agent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scipy_by_hand as hand  # noqa: E402

QUESTIONS = json.loads((HERE / "fixtures/scipy_questions.json").read_text())


def answer(name):
    """SciPy's evidence for a worked question, as the agent hands it over on a desk that runs code."""
    q = QUESTIONS[name]
    parameters = dict(model=q["model"]) | ({"fuller": q["fuller"]} if "fuller" in q else {})
    claim = dict(id=name, parameters=parameters, stages=[dict(solvers=["scipy"])])
    with patch.object(solving, "FULLER", solving.CODE):
        response = agent.run(dict(version="milfoil/v1", operation="evaluate", claims=[claim]))
    if not response["ok"]:
        raise AssertionError(response["message"])
    found, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return next(row for row in found["evidence"] if row["solver"] == "scipy")


def best(shows):
    """The best plan, choice by choice in the plan's own order, as the page reads it from decide."""
    return [shows["decide"][name]["best"] for name in shows["order"] if name in shows["decide"]]


class WorkedQuestionTests(unittest.TestCase):
    maxDiff = None

    def plan(self, name):
        row = answer(name)
        self.assertNotEqual(row["status"], "error", row["details"])
        shows = row["details"]["shows"]
        return row, dict(shows["plan"], best=best(shows)), shows["worst"], row["details"]["says"]

    def same(self, found, expected, share=1e-6):
        self.assertAlmostEqual(found, expected, delta=share * max(1.0, abs(expected)))

    def test_everyday_life_the_way_to_work(self):
        row, plan, worst, says = self.plan("commute")
        by_hand = hand.commute()
        self.assertEqual(tuple(plan["best"]), by_hand["best"])
        self.assertEqual((plan["value"], plan["mine"]), (by_hand["value"], by_hand["anyway"]))
        self.assertEqual((worst["plan"][0], worst["anyway"][0]), (by_hand["worst"], by_hand["anyway_worst"]))
        self.assertIn(f"every setting of leave early SciPy tried from {by_hand['leave_early_from']:g} minutes to 15 minutes", says)
        self.assertIn("The two tie if things go as you expect; the best plan a search found does better at the worst a search found, 0 against 20.", says)
        self.assertEqual(row["status"], "counterexample")

    def test_rules_or_law_the_months_of_parental_allowance(self):
        row, plan, worst, says = self.plan("parental_months")
        by_hand = hand.parental_months()
        self.assertEqual(tuple(plan["best"]), by_hand["best"])
        for found, expected in ((plan["value"], "value"), (plan["mine"], "anyway"), (worst["plan"][0], "worst"), (worst["anyway"][0], "anyway_worst")):
            self.same(found, by_hand[expected])
        self.assertIn(f"With partner pay below about {by_hand['pay_edge']:,.0f} EUR a month, even the best plan falls below 55,000 EUR.", says)
        self.assertIn(f"Keeping 14 months with a parent at home costs {round(by_hand['home_costs'], -2):,.0f} EUR", says)
        self.assertIn("only my months 12 gives at least 55,000 EUR: below it breaks 14 months with a parent at home", says)

    def test_health_the_latest_coffee(self):
        row = answer("caffeine")
        by_hand = hand.caffeine()
        shows, says = row["details"]["shows"], row["details"]["says"]
        edge = float(shows["holds_at"]["coffee_hour"][0][1])
        # Halved to a thousandth of the range, 7 to 20 h, and kept on the side that holds.
        self.assertLessEqual(by_hand["latest"] - 13 / 1000, edge)
        self.assertLessEqual(edge, by_hand["latest"] + 1e-9)
        self.assertIn(f"the worst caffeine at bedtime a search found is {by_hand['leaning_worst']:.2f} mg, with half life 7 hours", says)
        # Said to the tenth of an hour the range is shown at, rounded towards the side that holds.
        self.assertIn(f"At every coffee hour SciPy tried up to {math.floor(edge * 10 + 1e-6) / 10:.1f} h, even the worst caffeine at bedtime it found was below 50 mg.", says)

    def test_money_or_business_the_workshop_goes_through_milp(self):
        row, plan, worst, says = self.plan("workshop")
        by_hand = hand.workshop()
        self.assertEqual(plan["how"], "proved")
        self.same(plan["value"], by_hand["value"])
        tables, chairs, shelves = plan["best"]
        self.assertEqual(hand.workshop_profit(tables, chairs, shelves, 10), by_hand["value"])  # One of the plans that tie for best.
        self.same(worst["plan"][0], by_hand["worst"])
        self.same(worst["anyway"][0], by_hand["anyway_worst"])
        self.assertIn(f"With board price above about {by_hand['price_edge']:.2f} EUR a board, even the best plan falls below 40,000 EUR.", says)

    def test_engineering_or_science_the_insulation(self):
        row, plan, worst, says = self.plan("insulation")
        by_hand = hand.insulation()
        self.assertAlmostEqual(plan["best"][0], by_hand["best"], delta=0.01)
        self.same(plan["value"], by_hand["value"], 1e-5)
        self.same(worst["plan"][0], by_hand["worst"], 1e-4)
        self.same(worst["anyway"][0], by_hand["anyway_worst"], 1e-6)
        self.assertIn(f"every setting of thickness SciPy tried from {by_hand['from_']:.1f} cm to {by_hand['to']:.1f} cm gives at most 600 EUR", says)

    def test_relationships_whose_family_at_christmas_from_ranks_alone(self):
        row, plan, worst, says = self.plan("holidays")
        by_hand = hand.holidays_answer()
        self.assertEqual((plan["best"], plan["value"], plan["mine"]), ([by_hand["best"]], by_hand["value"], by_hand["anyway"]))
        self.assertIn(f"With drive hours above about {by_hand['flip']:g}, visit {by_hand['after']} becomes the best choice.", says)
        self.assertIn("where it breaks her limit of 4 hours' driving a day", says)

    def test_taste_or_culture_the_film_night_from_rankings_alone(self):
        row, plan, worst, says = self.plan("film_night")
        by_hand = hand.film_answer()
        self.assertEqual((plan["best"], plan["value"], plan["mine"]), ([by_hand["best"]], by_hand["value"], by_hand["anyway"]))
        self.assertIn(f"With start hour above about {by_hand['flip']:.2f} h, film {by_hand['after']} becomes the best choice.", says)
        self.assertAlmostEqual(float(row["details"]["shows"]["holds_at"]["start_hour"][0][1]), by_hand["flip"], delta=1e-3)

    def test_learning_the_hours_before_three_exams(self):
        row, plan, worst, says = self.plan("study_hours")
        by_hand = hand.study_hours()
        for found, name in zip(plan["best"], ("maths", "history", "chemistry")):
            self.assertAlmostEqual(found, by_hand["best"][name], delta=0.01)
        self.same(plan["value"], by_hand["value"], 1e-5)
        self.same(worst["plan"][0], by_hand["worst"], 1e-4)
        self.same(plan["mine"], by_hand["anyway"])
        self.same(worst["anyway"][0], by_hand["anyway_worst"])
        self.assertNotIn("Any plan in your ranges", says)


PUSH = json.loads((HERE / "fixtures/scipy_push.json").read_text())


def nearest(rows, value):
    return min(rows, key=lambda row: abs(row[0] - value))


class PushTests(unittest.TestCase):
    """The push. A doubter, told which numbers the person said, named one silent thing in each worked question: each time
    a best guess. A stranger said what is usual for it. Both are kept in tests/fixtures/scipy_push.json. The stranger's
    value becomes the guess, kept inside the person's own range. From SciPy's first answer alone this works out the room it
    left itself: the best plan's value as expected with one unknown at a time a sixth, half and five sixths into its range,
    read from the flips SciPy's own work found, which the page never draws and the evidence leaves out. SciPy runs again, and the answer holds if the value lands inside that room and the best plan
    stays or becomes the one the flips named. Five of the eight held."""

    def test_the_push_reruns_from_what_scipy_returned(self):
        for name in ("parental_months", "insulation", "holidays"):
            push, q = PUSH[name], QUESTIONS[name]
            thing, row = push["quantity"], q["model"]["quantities"][push["quantity"]]
            with self.subTest(name):
                shows = answer(name)["details"]["shows"]
                flips = _scipy_run.work(fuller_model._job("scipy", q["fuller"]["scipy"], Model(q["model"]).decided()))["flips"]
                known = shows["quantities"]
                room = [shows["plan"]["value"], *(nearest(flip["rows"], known[other]["low"] + share * (known[other]["high"] - known[other]["low"]))[2][0]
                                                  for other, flip in flips.items() for share in (1 / 6, 1 / 2, 5 / 6))]
                guess = min(max(push["stranger"]["usual"], row["low"]), row["high"])  # The person's own range stands.
                foreseen = nearest(flips[thing]["rows"], guess)
                pushed = json.loads(json.dumps(q))
                pushed["model"]["quantities"][thing]["best"] = guess
                QUESTIONS[name + " pushed"] = pushed
                try:
                    shown = answer(name + " pushed")["details"]["shows"]
                    again = dict(shown["plan"], best=best(shown))
                finally:
                    del QUESTIONS[name + " pushed"]
                plan_ok = all(a == b if isinstance(a, str) else abs(a - b) <= 0.05 * (1 + abs(b)) for a, b in zip(foreseen[1], again["best"]))
                self.assertTrue(plan_ok, (foreseen, again))  # What SciPy returned already said which plan is best there.
                self.assertEqual(plan_ok and min(room) <= again["value"] <= max(room), push["held"])
                if foreseen[0] == guess:
                    self.assertAlmostEqual(again["value"], foreseen[2][0], delta=1e-6 * max(1, abs(foreseen[2][0])))


if __name__ == "__main__":
    unittest.main()
