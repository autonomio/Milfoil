"""SciPy on the shared small model and with a plan written as code: what it finds, what it refuses, and that the same
input gives the same evidence."""

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import scipy.optimize

from formalgen import fuller_model, milfoil as solving
from formalgen.small_model import Model
from formalgen.solver_evidence import Claim
from formalgen.solvers import _scipy_run, card
from milfoil import agent
from milfoil.inquiry import solver_bindings

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = json.loads((ROOT / "tests/fixtures/scipy_questions.json").read_text())
TILL = dict(quantities=dict(minutes_between_customers=dict(low=2, high=3, unit="minutes"), seconds_to_serve=dict(low=75, high=110, unit="seconds")),
            result="average_wait", unit="minutes", formula="(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
            claim=["<", 3])


def request(model, **fuller):
    parameters = dict(model=model) | (dict(fuller=fuller) if fuller else {})
    return dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=["scipy"])])])


def evidence(model, **fuller):
    """SciPy's evidence for one claim, as the agent hands it over."""
    response = agent.run(request(model, **fuller))
    if not response["ok"]:
        raise AssertionError(response["message"])
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return next(row for row in claim["evidence"] if row["solver"] == "scipy")


def question(name):
    q = QUESTIONS[name]
    return q["model"], q.get("fuller", {})


class CardTests(unittest.TestCase):
    def test_it_says_what_it_asks_what_it_always_brings_and_what_it_cannot(self):
        found = card("scipy")
        self.assertEqual(found.asks, "What is the best plan or choice?")
        for words in ("best choice", "would do anyway", "forgiving", "flips"):
            self.assertIn(words, found.always)
        self.assertIn("what you should want", found.cannot)
        self.assertIn("prove", found.cannot)
        self.assertIn("15 settings", found.guide)
        self.assertIn("what each wish costs", found.guide)
        # The code's own guide says when to write it, and only where code runs.
        self.assertIn("need", found.code.guide)
        self.assertIn('"fuller":{"scipy"', found.code.guide)
        self.assertEqual(found.code.fields, ("quantities", "decide"))
        # A quantity that differs each time keeps one value in the code, and the search of its range holds its heaviest occasion.
        self.assertIn("leave each_time out", found.code.format)
        self.assertTrue(any("cannot prove" in limit.lower() or "It cannot prove" in limit for limit in found.code.limits))

    def test_the_code_s_guide_goes_only_where_code_runs(self):
        with patch.object(solving, "FULLER", ()):
            off = solver_bindings(["scipy"])
        with patch.object(solving, "FULLER", solving.CODE):
            on = solver_bindings(["scipy"])
        self.assertNotIn("fuller", off)
        self.assertEqual(off["guides"]["scipy"], card("scipy").guide)
        self.assertEqual(on["fuller"]["scipy"], card("scipy").code.format)
        self.assertEqual(on["guides"]["scipy"], card("scipy").guide + " " + card("scipy").code.guide)


class SharedModelTests(unittest.TestCase):
    def test_it_finds_from_where_even_the_worst_found_will_do(self):
        row = evidence(TILL)
        shows, says = row["details"]["shows"], row["details"]["says"]
        self.assertEqual(row["status"], "counterexample")
        self.assertIn("The worst average wait a search of your ranges found is 20.17 minutes", says)
        self.assertIn("once seconds to serve is at most 82.3, or minutes between customers at least 2.96", says)
        # By hand: the wait s^2 / (m - s) is worst at the shortest gap, m = 2, and stays under 3 while s^2 + 3s - 6 < 0.
        serve = 60 * (-3 + math.sqrt(33)) / 2
        self.assertAlmostEqual(shows["holds"]["seconds_to_serve"][0][1], serve, delta=0.01)
        slowest = 110 / 60
        self.assertAlmostEqual(shows["holds"]["minutes_between_customers"][0][0], slowest + slowest ** 2 / 3, delta=1e-3)
        for name, rows in shows["reach"].items():
            self.assertEqual(len(rows), 15)
            for (setting, best, worst), meets in zip(rows, shows["meets"][name]):
                self.assertLessEqual(best, worst + 1e-9)
                self.assertEqual(meets, worst < 3)

    def test_it_says_the_worst_is_only_what_a_search_found(self):
        row = evidence(TILL)
        self.assertIn("a search", row["details"]["says"])
        self.assertTrue(any("cannot prove that nothing worse" in limit for limit in row["limitations"]))

    def test_the_answers_it_gave_before_are_kept(self):
        """The best and the worst over every range are the same numbers as before it held each quantity."""
        row = evidence(TILL)
        # By hand: the slowest serving at the shortest gap, and the quickest at the longest.
        self.assertAlmostEqual(row["details"]["worst"]["value"], (110 / 60) ** 2 / (2 - 110 / 60), places=3)
        self.assertAlmostEqual(row["details"]["best"]["value"], 1.25 ** 2 / (3 - 1.25), places=3)


class SameEvidenceTests(unittest.TestCase):
    """Limits count steps, draws and branches, never seconds, so the same input gives the same evidence byte for byte."""

    SCRIPT = ("import json, sys\nfrom formalgen import milfoil as s\nfrom formalgen.solver_evidence import Claim\ns.FULLER = s.CODE\n"
              "p = json.loads(sys.argv[1])\ne = s._evaluate_backend('scipy', Claim('a', 'x', parameters=p))\n"
              "print(json.dumps(dict(status=e.status, details=e.details), sort_keys=True))")

    def fresh(self, parameters):
        return [subprocess.Popen([sys.executable, "-c", self.SCRIPT, json.dumps(parameters)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
                for _ in range(2)]

    def test_the_same_input_gives_the_same_evidence_here_in_a_fresh_process_and_on_a_busy_computer(self):
        for name in ("caffeine", "insulation", "workshop"):
            model, fuller = question(name)
            parameters = dict(model=model) | (dict(fuller=fuller) if fuller else {})
            with self.subTest(name), patch.object(solving, "FULLER", solving.CODE):
                busy = self.fresh(parameters)  # Two fresh processes at once, while this one works too.
                here = [solving._evaluate_backend("scipy", Claim("a", "x", parameters=parameters)) for _ in range(2)]
                texts = {json.dumps(dict(status=e.status, details=e.details), sort_keys=True) for e in here}
                texts |= {run.communicate(timeout=600)[0].strip() for run in busy}
                self.assertEqual(len(texts), 1)


class CodeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", solving.CODE))

    def refused(self, words, model, spec):
        response = agent.run(request(model, scipy=spec))
        self.assertEqual((response["ok"], response.get("error")), (False, "invalid_request"))
        self.assertRegex(response["message"], words)

    def test_a_plan_s_needs_cost_what_they_cost_and_a_range_s_end_is_named(self):
        model, fuller = question("bakery")
        row = evidence(model, **fuller)
        says = row["details"]["says"]
        self.assertIn("the best plan is loaves 12 and cakes 30, for profit 222.6 EUR, against 157 EUR for what you would do anyway", says)
        # By hand: without the oven the best is 30 cakes and 32 loaves, 268.6 EUR, so the oven costs 46 EUR.
        self.assertIn("Keeping the hours the oven is free costs 46 EUR of profit.", says)
        self.assertIn("Nothing in the code holds cakes back but the end of its range, cakes 30: find out what really limits it.", says)
        self.assertIn("loaves can go anywhere from 0 to 12 and still give at least 150 EUR: above 12 it breaks the hours the oven is free", says)
        self.assertLessEqual(len(json.dumps(row["details"]["shows"])), 256 * 1024)

    def test_how_far_a_choice_may_go_is_said_exactly_or_never_past_what_holds(self):
        # By hand: a year later 10,000 EUR is 1.03 (10,000 - fund) + (1 + r) fund, at worst 10,300 - 0.08 fund, at least
        # 9,800 EUR for a fund of at most 6,250 EUR, and at least 9,813 EUR for at most 6,087.5 EUR.
        model = dict(quantities=dict(fund=dict(low=0, high=10000, best=5000, unit="EUR", choice=True), fund_return=dict(low=-0.05, high=0.15, best=0.06)),
                     result="money_after_a_year", unit="EUR", formula="(10000 - fund) * 1.03 + fund * (1 + fund_return)", claim=[">=", 9800])
        code = "def plan(fund):\n    return (10000 - fund) * 1.03 + fund * (1 + fund_return)\nmoney_after_a_year = plan(fund=5000)"
        decide = dict(fund=dict(low=0, high=10000, unit="EUR"))
        says = evidence(model, scipy=dict(code=code, decide=decide))["details"]["says"]
        self.assertIn("The worst a search of your ranges found for the best plan is 9,500 EUR, with fund return -0.05.", says)
        self.assertIn("Even the worst found is at least 9,800 EUR with fund at most 6,250 EUR.", says)
        # The bad year written as a need: the best plan sits on it, and the words stop where it holds.
        floor = code.replace("):\n", '):\n    need((10000 - fund) * 1.03 + fund * 0.95 >= 9800, "the floor in a bad year")\n', 1)
        says = evidence(model, scipy=dict(code=floor, decide=decide))["details"]["says"]
        self.assertIn("the best plan is fund 6,250 EUR, for money after a year 10,490 EUR", says)
        self.assertIn("fund can go anywhere from 0 EUR to 6,250 EUR and still give at least 9,800 EUR: above 6,250 EUR it breaks the floor in a bad year", says)
        with patch.object(solving, "FULLER", ()):
            self.assertIn("Fund at most 6,250 EUR keeps even the worst found at least 9,800 EUR", evidence(model)["details"]["says"])
        # An edge between the steps the range is shown at is rounded to the side that holds: 6,087.5 is said as 6,000.
        says = evidence(dict(model, claim=[">=", 9813]), scipy=dict(code=code, decide=decide))["details"]["says"]
        self.assertIn("Even the worst found is at least 9,813 EUR with fund at most 6,000 EUR.", says)

    def test_straight_lines_go_through_milp_limited_by_branches_never_seconds(self):
        model, fuller = question("workshop")
        job = fuller_model._job("scipy", fuller["scipy"], Model(model).decided())
        seen, real = [], scipy.optimize.milp

        def watched(*args, **kwargs):
            seen.append(dict(kwargs.get("options") or {}))
            return real(*args, **kwargs)

        with patch.object(scipy.optimize, "milp", watched):
            self.assertEqual(_scipy_run.work(job)["how"], "proved")
        self.assertTrue(seen)
        self.assertEqual({json.dumps(options, sort_keys=True) for options in seen}, {json.dumps(dict(node_limit=_scipy_run.NODES))})

        def stopped(*args, **kwargs):
            found = real(*args, **kwargs)
            found.status = 1  # As if the branch limit had stopped it with a plan in hand.
            return found

        with patch.object(scipy.optimize, "milp", stopped):
            got = _scipy_run.work(job)
        self.assertEqual(got["how"], "branches")
        status, says, *_ = card("scipy").code.read(Model(model), Model(model).decided(), job, got)
        self.assertIn("the best plan a search found is", says)

    def test_the_formula_and_the_code_disagreeing_leaves_it_undecided(self):
        model, fuller = question("workshop")
        model = dict(model, formula="10 * board_price")
        row = evidence(model, **fuller)
        self.assertEqual(row["status"], "inconclusive")
        self.assertIn("The two disagree, so this counts as undecided: find out whether the formula or the code is wrong.", row["details"]["says"])

    def test_code_it_cannot_run_safely_is_refused_with_what_to_do_instead(self):
        model, fuller = question("workshop")
        spec, code = fuller["scipy"], fuller["scipy"]["code"]
        commute = QUESTIONS["commute"]
        ways = commute["fuller"]["scipy"]
        cases = [
            ("decide gives each argument of the plan", model, dict(code=code)),
            (r"End the code with profit = plan\(\.\.\.\)", model, dict(spec, code=code.replace("profit = plan(", "profit = 2 * plan("))),
            ("with every argument: tables, chairs, shelves", model, dict(spec, code=code.replace(", shelves=200", ""))),
            ("board_price is unknown in the model, so it is not the person's to choose", model,
             dict(code=code.replace("tables", "board_price"), decide={"board_price": spec["decide"]["tables"], "chairs": spec["decide"]["chairs"],
                                                                      "shelves": spec["decide"]["shelves"]})),
            ("call need inside the plan", model, dict(spec, code='need(board_price < 20, "cheap boards")\n' + code)),
            ("may not change anything outside itself", model,
             dict(spec, code=code.replace("shelves):\n", "shelves):\n    global board_price\n", 1))),
            ("plan changes kept, which lies outside it", model,
             dict(spec, code="kept = []\n" + code.replace("    return 150", "    kept.append(tables)\n    return 150"))),
            ("leave imports out", model, dict(spec, code="import os\n" + code)),
            ("more than 32 plans", model, dict(code="def plan(a, b, c):\n    return a + b + c + board_price\nprofit = plan(a=1, b=1, c=1)",
                                               decide={key: {"options": [1, 2, 3, 4]} for key in "abc"})),
            ("tables as a whole number from 0 to 300", model, dict(spec, code=code.replace("tables=100", "tables=400"))),
            ("way as one of its options: bus, bike, car", commute["model"], dict(ways, code=ways["code"].replace('way="bus"', 'way="train"'))),
            ("tables needs low below high", model, dict(spec, decide=spec["decide"] | {"tables": {"low": 300, "high": 0, "whole": True}})),
            ("1 to 6 of them", model, dict(code="def plan(a, b, c, d, e, f, g):\n    return a + b + c + d + e + f + g + board_price\n"
                                                "profit = plan(a=1, b=1, c=1, d=1, e=1, f=1, g=1)", decide={key: {"low": 0, "high": 2} for key in "abcdefg"})),
            ("text can only be a short name", commute["model"], dict(ways, code=ways["code"].replace('"bike"', '"' + "b" * 70 + '"'))),
            ("wood_cost is not available", model, dict(spec, code=code.replace("board_price * (", "wood_cost * ("))),
            ("must list 2 to 12 different", model, dict(spec, decide=spec["decide"] | {"tables": {"options": [5]}})),
        ]
        for words, case_model, case in cases:
            with self.subTest(words):
                self.refused(words, case_model, case)

    def test_a_plan_that_gives_no_number_fails_with_what_to_fix(self):
        model, fuller = question("workshop")
        code = fuller["scipy"]["code"].replace("    return 150 * tables", '    return "x"\n    return 150 * tables')
        row = evidence(model, scipy=dict(fuller["scipy"], code=code))
        self.assertEqual(row["status"], "error")
        self.assertIn("plan must return one number, the profit", row["details"]["error"])

    def test_what_it_hands_over_stays_small_with_six_choices_and_six_unknowns(self):
        quantities = {f"u{i}": dict(low=0, high=1, unit="kg") for i in range(6)}
        model = dict(quantities=quantities, result="total", unit="kg", formula=" + ".join(f"u{i}" for i in range(6)), claim=["<=", 20])
        code = ("def plan(a, b, c, d, e, f):\n    need(a + b + c + d + e + f <= 12, \"the room there is\")\n"
                "    return a * u0 + b * u1 + c * u2 + d * u3 + e * u4 + f * u5\ntotal = plan(a=1, b=1, c=1, d=1, e=1, f=1)")
        row = evidence(model, scipy=dict(code=code, decide={key: dict(low=0, high=4, unit="kg") for key in "abcdef"}))
        self.assertNotEqual(row["status"], "error", row["details"])
        size = len(json.dumps(row["details"]["shows"]))
        self.assertLessEqual(size, 256 * 1024)
        self.assertEqual(len(row["details"]["shows"]["reach"]), 12)


if __name__ == "__main__":
    unittest.main()
