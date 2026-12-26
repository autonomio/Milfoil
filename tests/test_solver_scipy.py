"""SciPy on the shared small model and with a plan written as code: what it finds, what it refuses, and that the same
input gives the same evidence."""

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import scipy.optimize

from formalgen import fuller_model, milfoil as solving, small_model
from formalgen.small_model import Model
from formalgen.solver_evidence import Claim
from formalgen.solvers import _scipy_run, card
from milfoil import agent
from milfoil.inquiry import solver_bindings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import scipy_by_hand as hand  # noqa: E402

QUESTIONS = json.loads((ROOT / "tests/fixtures/scipy_questions.json").read_text())
TILL = dict(quantities=dict(minutes_between_customers=dict(low=2, high=3, unit="minutes"), seconds_to_serve=dict(low=75, high=110, unit="seconds")),
            result="average_wait", unit="minutes", formula="(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
            claim=["<", 3])


def request(model, **fuller):
    parameters = dict(model=model) | (dict(fuller=fuller) if fuller else {})
    return dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=["scipy"])])])


def held_ends(shows, name):
    """The stretches of one quantity as the page hands them: each end as text, which the rounding of details leaves whole."""
    return [[float(low), float(high)] for low, high in shows["holds_at"][name]]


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
        self.assertIn("At every seconds to serve SciPy tried up to 82.3, or at every minutes between customers SciPy tried from 2.96 on, "
                      "even the worst average wait it found was below 3 minutes.", says)
        # By hand: the wait s^2 / (m - s) is worst at the shortest gap, m = 2, and stays under 3 while s^2 + 3s - 6 < 0.
        serve = 60 * (-3 + math.sqrt(33)) / 2
        # Halved to a thousandth of the range, and kept on the side that holds.
        self.assertLessEqual(serve - 35 / 1000, held_ends(shows, "seconds_to_serve")[0][1])
        self.assertLessEqual(held_ends(shows, "seconds_to_serve")[0][1], serve)
        slowest = 110 / 60
        self.assertAlmostEqual(held_ends(shows, "minutes_between_customers")[0][0], slowest + slowest ** 2 / 3, delta=1e-3)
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


# Claims where a search between the settings is weak, each with where it truly fails.
SPIKE = dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="load",
             formula="b + 200 * max(0, a - 0.7) + 100 * max(0, 1 - 100 * abs(a - 0.53))", claim=["<", 50])
TROUGH = dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="score",
              formula="20 + b - 100 * max(0, 1 - 100 * abs(a - 0.53))", claim=[">=", 10])
TIDE = dict(quantities=dict(hour=dict(low=0, high=24, unit="h"), amplitude=dict(low=1.0, high=1.2, unit="m")), result="depth", unit="m",
            formula="1 + amplitude * cos(2 * pi * (hour - 2.6) / 12.42)", claim=["<", 2.1])
HIDDEN = dict(quantities=dict(a=dict(low=0, high=1, best=0.3), b=dict(low=0, high=1, best=0.3)), result="load",
              formula="b + 100 * max(0, 1 - 1000000 * abs(a - 0.5))", claim=["<", 50])
# The reviewer's brute force, seed 2: a needle 0.00075 wide at a 0.2516, which only draws of the held searches land on.
NEEDLE = dict(quantities=dict(a=dict(low=0, high=1, best=0.804), b=dict(low=0, high=1, best=0.5)), result="r", claim=["<", 2.5],
              formula="0.3 * sin(3 * a) + b + 43.9308 * max(0, 1 - abs(a - 0.251583) / 0.000374103) "
                      "+ 110.232 * max(0, 1 - abs(a - 0.681246) / 0.0500312)")
FUND = dict(quantities=dict(fund=dict(low=0, high=10000, best=5000, unit="EUR", choice=True), fund_return=dict(low=-0.05, high=0.15, best=0.06)),
            result="money_after_a_year", unit="EUR", formula="(10000 - fund) * 1.03 + fund * (1 + fund_return)", claim=[">=", 9800])


def wavy(count=12):
    """The largest claim the binding allows of one shape: cos(14 pi q) is 1 at every other setting and -1 between,
    padded with terms worth nothing to 400 parts."""
    names = [f"q{i:02d}" for i in range(count)]
    formula = " + ".join(f"cos(43.982297 * {name})" for name in names)
    for i in range(400):
        longer = formula + f" + 0 * ({names[i % count]} * {names[i % count]} - {names[i % count]})"
        try:
            Model(dict(quantities={name: dict(low=0, high=1) for name in names}, result="total", formula=longer, claim=["<", 1]))
        except ValueError:
            break
        formula = longer
    return dict(quantities={name: dict(low=0, high=1) for name in names}, result="total", formula=formula, claim=["<", count - 1])


def dearest():
    """The dearest claim the binding allows: 12 quantities, 400 parts of fractional powers, and 6 conditions as long."""
    names = [f"q{i:02d}" for i in range(12)]
    quantities = {name: dict(low=0.5, high=1.5) for name in names}

    text = " + ".join(f"{name} ** 1.37" for name in names)
    for i in range(400):
        longer = f"{text} + {names[i % 12]} ** 1.37"
        try:
            small_model.read(longer, quantities), small_model.read_condition(f"{longer} >= 0", quantities)
        except ValueError:
            break
        text = longer
    return dict(quantities=quantities, result="total", formula=text, claim=["<", 1000], **{"while": [f"{text} >= 0"] * 6})


# The fourth review's inputs, from its brute force: a hair-thin spike on a first midpoint (seed 1010), a spike whose failing
# draws lie past the 500 a held search keeps (183), spikes between the settings of a choice that only the search over its
# range meets (108), and one that only a cloud round the best finds (222).
FAILED = {
    "a spike on a first midpoint": dict(quantities=dict(a=dict(low=0, high=1, best=0.107), b=dict(low=0, high=1, best=0.5)), result="r",
                                        formula="0.5 * a + b + -95.594 * max(0, 1 - abs(a - 0.607142857143) / 3.23513e-06)", claim=[">=", -1.5]),
    "a spike past 500 draws": dict(quantities=dict(a=dict(low=0, high=1, best=0.033), b=dict(low=0, high=1, best=0.5)), result="r", claim=["<", 2.5],
                                   formula="0.5 * a + b + 49.6617 * max(0, 1 - abs(a - 0.791858) / 0.0340617) + 139.547 * max(0, 1 - abs(a - 0.862078) / 0.000105283)"),
    "spikes between the settings of a choice": dict(
        quantities=dict(a=dict(low=0, high=1, best=0.318, choice=True)), result="r", claim=[">=", -1.5],
        formula="0.2 * cos(5 * a) + -146.702 * max(0, 1 - abs(a - 0.728275) / 0.00104945) + -118.23 * max(0, 1 - abs(a - 0.299443) / 0.000306834)"),
    "a spike only a cloud finds": dict(quantities=dict(a=dict(low=0, high=1, best=0.071), b=dict(low=0, high=1, best=0.5)), result="r", claim=["<", 2.5],
                                       formula="0.3 * sin(3 * a) + b + 88.5435 * max(0, 1 - abs(a - 0.222998) / 0.0099667) + 143.003 * max(0, 1 - abs(a - 0.0750771) / 0.00011063)"),
}


def worked_out(model):
    """SciPy's evidence, every value of each quantity at which a point it worked out failed the claim, with every other
    choice at what is leant to, the worst result of every point it worked out, and the stretches at their full values: the
    evidence shows six digits."""
    from formalgen.solvers import scipy as hosted
    failing, worst, real, built, stretches = {}, [None], Model.at, {}, hosted._Reach.stretches

    def at(self, values, real=real):
        found = real(self, values)
        if not hasattr(self, "scale"):  # The model drawing its own points, before any solver runs.
            return found
        size = max([np.size(found)] + [np.size(value) for value in values.values()])
        result = np.broadcast_to(np.asarray(found, float), size)
        bad = np.isfinite(result) & ~np.asarray(self.holds(result), bool)
        if bad.any():
            columns, lean = {name: np.broadcast_to(np.asarray(values[name], float), size)[bad] for name in self.free}, self.best()
            for name in self.free:
                bears = np.ones(int(bad.sum()), bool)
                for other in self.choices:
                    bears &= (columns[other] == lean[other]) | (other == name)
                failing.setdefault(name, []).append(columns[name][bears])
            sign = 1 if self.op in ("<", "<=") else -1
            here = float(result[bad][np.argmax(sign * result[bad])])
            worst[0] = here if worst[0] is None or sign * (here - worst[0]) > 0 else worst[0]
        return found

    def whole(self, *arguments):
        holds, rough = stretches(self, *arguments)
        built.update(holds)
        return holds, rough

    with patch.object(Model, "at", at), patch.object(hosted._Reach, "stretches", whole):
        row = evidence(model)
    return row, {name: np.concatenate(parts) for name, parts in failing.items()}, worst[0], built


class HeldTests(unittest.TestCase):
    """What holds with one quantity held rests on the settings SciPy tried, said first, and never on a point the run found failing."""

    def test_no_stretch_holds_a_point_the_run_found_failing(self):
        # By hand: the spike fails for a within 0.0051 of 0.53, b at 1, and the slope for a from 0.945; the trough for a
        # within 0.0051 of 0.53; the tide is 2.1 m or more for 0.81 h either side of each high water, at 2.6 h and 15.02 h.
        tide = math.acos(1.1 / 1.2) * 12.42 / (2 * math.pi)
        cases = ((SPIKE, "a", [(0.5249, 0.5351), (0.945, 1)]), (TROUGH, "a", [(0.5249, 0.5351)]),
                 (TIDE, "hour", [(2.6 - tide, 2.6 + tide), (15.02 - tide, 15.02 + tide)]))
        for model, name, failing in cases:
            row = evidence(model)
            with self.subTest(model["result"]):
                self.assertEqual(row["status"], "counterexample")
                stretches = held_ends(row["details"]["shows"], name)
                self.assertTrue(stretches)
                for low, high in stretches:
                    for start, end in failing:
                        self.assertFalse(low < end and start < high, f"{low}..{high} holds {start}..{end}")
                self.assertRegex(row["details"]["says"], rf"(^|\. )At every {name} SciPy tried .*?, even the worst {model['result']} it found was ")
        self.assertNotIn("at most 0.94", evidence(SPIKE)["details"]["says"])

    def test_every_draw_a_held_search_found_failing_counts_against_a_stretch(self):
        # By hand: at the worst b, 1, the needle fails the claim for a from 0.25122 to 0.25195, between every setting held and
        # every end a search refined to.
        stretches = held_ends(evidence(NEEDLE)["details"]["shows"], "a")
        self.assertTrue(stretches)
        for low, high in stretches:
            self.assertFalse(low < 0.25194 and 0.25123 < high, (low, high))

    def test_no_stretch_holds_and_no_bar_hides_a_point_any_search_worked_out_failing(self):
        """Every point SciPy works out counts, by every search: the draws of a held search past the first 500 it keeps, those
        of the searches between the settings, the clouds round the best as well as the worst, and the search over every
        range. A stretch never holds one, a bar shows the worst found at its setting, and the worst reported is the worst."""
        for name, model in FAILED.items():
            row, failing, worst, built = worked_out(model)
            with self.subTest(name):
                self.assertEqual(row["status"], "counterexample")
                for quantity, stretches in built.items():
                    for low, high in stretches:
                        inside = failing[quantity][(failing[quantity] >= low) & (failing[quantity] <= high)]
                        self.assertFalse(len(inside), f"{quantity} {low}..{high} holds {len(inside)} failing points, as {inside[:1]}")
                    q = model["quantities"][quantity]
                    for at, meets in zip(np.linspace(q["low"], q["high"], 15), row["details"]["shows"]["meets"][quantity]):
                        self.assertFalse(meets and (failing[quantity] == at).any(), f"the bar at {quantity} {at} meets, but a point there failed")
                # Six digits, as the evidence shows the worst.
                sign = 1 if model["claim"][0] in ("<", "<=") else -1
                self.assertLessEqual(sign * (worst - row["details"]["worst"]["value"]), 1e-5 * abs(worst), "a worse point was worked out")
        # The hair-thin spike sits on the first midpoint of a, 17/28, where every b SciPy draws fails: no stretch of b is left
        # but single settings, and the bar at b 0.5 shows the failing point found there.
        row = worked_out(FAILED["a spike on a first midpoint"])[0]
        self.assertNotIn("at every b SciPy tried from 0.01 on", row["details"]["says"])
        self.assertFalse(row["details"]["shows"]["meets"]["b"][7])
        self.assertNotIn("from 0.83 on", worked_out(FAILED["a spike past 500 draws"])[0]["details"]["says"])
        self.assertIn("The worst r a search of your ranges found is 105.8", worked_out(FAILED["a spike only a cloud finds"])[0]["details"]["says"])
        # A setting watched from the first point keeps its stretch where a failing point only shares its bin, a millionth of
        # the range: by hand, at 36 km every speed from 18 km per hour on takes at most 2 hours, and just past 36 km 18 does not.
        ride = dict(quantities=dict(distance_home=dict(low=36, high=41, unit="km"), speed=dict(low=18, high=24, unit="km per hour", each_time=True)),
                    result="ride_time", unit="hours", formula="distance_home / speed", claim=["<=", 2])
        row = evidence(ride)
        self.assertEqual(row["details"]["shows"]["holds_at"]["distance_home"], [["36.0", "36.0"]])
        self.assertIn("or at every distance home SciPy tried up to 36 km, even the worst ride time it found was at most 2 hours.", row["details"]["says"])

    def test_the_status_takes_the_worst_found_in_any_search(self):
        """A spike at a held setting, away from the best guesses, that the search over every range misses."""
        row = evidence(HIDDEN)
        self.assertEqual(row["status"], "counterexample")
        self.assertEqual(row["details"]["worst"]["value"], 101)
        self.assertEqual(row["details"]["worst"]["at"]["a"], 0.5)
        self.assertIn("The worst load a search of your ranges found is 101", row["details"]["says"])

    def test_a_result_a_few_millionths_from_the_limit_gets_the_digits_that_keep_it_on_its_side(self):
        # 7.7777704 breaks "at most 7.77777", and six digits would write it 7.77777, which keeps it; 7.7777696 keeps "under
        # 7.77777", and six digits would write it 7.77777, which breaks it. Each comes with the digits it takes, as itself.
        for op, value, status in (("<=", 7.7777704, "counterexample"), ("<", 7.7777696, "supported")):
            with self.subTest(op=op):
                model = dict(quantities=dict(a=dict(low=0, high=1, best=0.5)), result="r", formula=f"{value!r} + 0 * a", claim=[op, 7.77777])
                row = evidence(model)
                self.assertEqual(row["status"], status)
                self.assertEqual([row["details"][key]["value"] for key in ("worst", "best")], [repr(value)] * 2)
                for cells in row["details"]["shows"]["reach"].values():
                    self.assertEqual({(cell[1], cell[2]) for cell in cells}, {(repr(value), repr(value))})
                # A result clear of the limit stays a number, tidied as before.
                far = evidence(dict(model, formula="7.5 + 0 * a"))["details"]
                self.assertEqual((far["worst"]["value"], far["shows"]["reach"]["a"][0][2]), (7.5, 7.5))

    def test_a_choice_that_holds_beside_a_claim_that_fails_says_where_it_fails(self):
        # By hand: the worst year is a return of -0.05, worst for the whole fund, 10,000 EUR: 9,500 EUR.
        says = evidence(FUND)["details"]["says"]
        self.assertIn("With what you lean to, fund 5,000 EUR, the worst money after a year a search found is 9,900 EUR", says)
        self.assertIn("Across your whole range of fund, the worst money after a year a search found is 9,500 EUR, "
                      "with fund 10,000 EUR and fund return -0.05.", says)

    def test_its_work_is_counted_and_it_says_when_the_searches_between_settings_run_out(self):
        """Counted, never timed: the points worked out, each weighed by what the formula costs, stay within what about
        three seconds of this computer works out, for the largest claims the binding allows."""
        from formalgen.solvers import scipy as hosted
        says = {}
        for name, model in (("wavy", wavy()), ("dearest", dearest())):
            seen, real = [0], Model.at

            def at(self, values, real=real):
                found = real(self, values)
                seen[0] += int(np.size(found))
                return found

            with self.subTest(name), patch.object(Model, "at", at):
                says[name] = evidence(model)["details"]["says"]
                self.assertLess(seen[0] * hosted._cost(Model(model)), 8e9)
        self.assertIn("SciPy ran out of its", says["wavy"])
        self.assertIn("so some points between the settings of q00 and q01 went unsearched.", says["wavy"])

    def test_it_hands_over_only_what_the_page_reads_and_it_stays_small(self):
        names = [(f"q{i:02d}_" + "x" * 40)[:40] for i in range(12)]
        model = dict(quantities={name: dict(low=-0.000123456789, high=-0.0000234567891, unit="u" * 100) for name in names},
                     result="r" * 40, unit="v" * 100, formula=" + ".join(f"{name} * {name}" for name in names), claim=["<", 1e-8])
        for case in (model, wavy()):
            shows = evidence(case)["details"]["shows"]
            with self.subTest(case["result"]):
                self.assertEqual(set(shows), {"result", "quantities", "reach", "meets", "holds_at", "holds_said", "worst", "best", "token", "order", "rough"})
                self.assertLessEqual(len(json.dumps(shows)), 64 * 1024)

    def test_last_bits_of_another_computer_s_maths_never_reach_the_evidence(self):
        """exp, log, sin, cos and fractional powers one unit in the last place higher for about half of all inputs, as
        another computer's maths library may give: the evidence is the same."""
        def bumped(result, *inputs):
            result = np.asarray(result, float)
            key = np.zeros(result.shape, np.uint64)
            for value in inputs:
                key = key ^ np.asarray(np.broadcast_to(np.asarray(value, float), result.shape)).view(np.uint64)
            flip = ((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(63)).astype(bool)
            return np.where(flip, np.nextafter(result, np.inf), result)

        ops = dict(small_model._NUMERIC)
        other = {name: (lambda real: lambda value: bumped(real(value), value))(ops[name]) for name in ("exp", "log", "sin", "cos")}
        other["**"] = lambda base, power, node: (bumped(ops["**"](base, power, node), base, power)
                                                  if not (node[0] == "num" and float(node[1]) == int(node[1])) else ops["**"](base, power, node))
        here = evidence(TIDE)
        with patch.dict(small_model._NUMERIC, other):
            there = evidence(TIDE)
        self.assertEqual(json.dumps(here, sort_keys=True), json.dumps(there, sort_keys=True))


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
        self.assertIn("every setting of loaves SciPy tried from 0 to 12 gives at least 150 EUR: above 12 it breaks the hours the oven is free", says)
        self.assertLessEqual(len(json.dumps(row["details"]["shows"])), 256 * 1024)

    def test_how_far_a_choice_may_go_is_said_exactly_or_never_past_what_holds(self):
        # By hand: a year later 10,000 EUR is 1.03 (10,000 - fund) + (1 + r) fund, at worst 10,300 - 0.08 fund, at least
        # 9,800 EUR for a fund of at most 6,250 EUR, and at least 9,813 EUR for at most 6,087.5 EUR.
        model = dict(quantities=dict(fund=dict(low=0, high=10000, best=5000, unit="EUR", choice=True), fund_return=dict(low=-0.05, high=0.15, best=0.06)),
                     result="money_after_a_year", unit="EUR", formula="(10000 - fund) * 1.03 + fund * (1 + fund_return)", claim=[">=", 9800])
        code = "def plan(fund):\n    return (10000 - fund) * 1.03 + fund * (1 + fund_return)\nmoney_after_a_year = plan(fund=5000)"
        decide = dict(fund=dict(low=0, high=10000, unit="EUR"))
        says = evidence(model, scipy=dict(code=code, decide=decide))["details"]["says"]
        self.assertIn("For the best plan, the worst a search of your ranges found is 9,500 EUR, with fund return -0.05.", says)
        self.assertIn("At every fund SciPy tried up to 6,250 EUR, even the worst money after a year it found was at least 9,800 EUR.", says)
        # The bad year written as a need: the best plan sits on it, and the words stop where it holds.
        floor = code.replace("):\n", '):\n    need((10000 - fund) * 1.03 + fund * 0.95 >= 9800, "the floor in a bad year")\n', 1)
        says = evidence(model, scipy=dict(code=floor, decide=decide))["details"]["says"]
        self.assertIn("the best plan is fund 6,250 EUR, for money after a year 10,490 EUR", says)
        self.assertIn("every setting of fund SciPy tried from 0 EUR to 6,250 EUR gives at least 9,800 EUR: above 6,250 EUR it breaks the floor in a bad year", says)
        with patch.object(solving, "FULLER", ()):
            self.assertIn("At every fund SciPy tried up to 6,250 EUR, even the worst money after a year it found was at least 9,800 EUR",
                          evidence(model)["details"]["says"])
        # An edge between the steps the range is shown at is rounded to the side that holds: 6,087.5 is said as 6,000.
        says = evidence(dict(model, claim=[">=", 9813]), scipy=dict(code=code, decide=decide))["details"]["says"]
        self.assertIn("At every fund SciPy tried up to 6,000 EUR, even the worst money after a year it found was at least 9,813 EUR.", says)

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
        # No gap left: by default HiGHS stops a ten-thousandth short of the best, at a plan its own search path picks.
        self.assertEqual({json.dumps(options, sort_keys=True) for options in seen},
                         {json.dumps(dict(mip_rel_gap=0, node_limit=_scipy_run.NODES), sort_keys=True)})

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


GRANT = dict(quantities=dict(price=dict(low=0.9, high=1.1, best=1, unit="EUR")), result="profit", unit="EUR",
             formula="price * 3000 - 0.8 * 3000", claim=[">=", 500])
DIP = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="score", formula="5 + 0 * u", claim=[">=", 4])
HIGH_TIDE = dict(quantities=dict(amplitude=dict(low=1.0, high=1.2, best=1.1, unit="m")), result="depth", unit="m",
                 formula="1 + amplitude * cos(2 * pi * (6 - 2.15) / 12.42)", claim=["<", 2.09])


def grant(cap, amount):
    """A grant for producers of at most cap units: the reviewer's plan that milp was once said to have proved."""
    return f"def plan(units):\n    grant = {amount} if units <= {cap} else 0\n    return price * units - 0.8 * units + grant\nprofit = plan(units=3000)"


def dip(centre, half, anyway=3):
    """Every x ties if things go as expected; away from x 3 the score dips where u is near the centre."""
    return f"def plan(x):\n    return 5 - (x - 3) ** 2 * max(0, 1 - {1 / half:g} * abs(u - {centre}))\nscore = plan(x={anyway})"


def seven(limit=9, first=False):
    """Seven unknowns: road gives 10 and a tenth of each of six, rail 9.5 and twice the seventh, placed last or first."""
    names = [f"u{i}" for i in range(7)]
    flip, rest = (names[0], names[1:]) if first else (names[-1], names[:-1])
    formula = "10 + " + " + ".join(f"0.1 * {name}" for name in rest) + f" + 0 * {flip}"
    code = (f"def plan(way):\n    if way == \"road\":\n        return 10 + 0.1 * ({' + '.join(rest)})\n    return 9.5 + 2 * {flip}\n"
            "score = plan(way=\"road\")")
    model = dict(quantities={name: dict(low=0, high=1, best=0.5) for name in names}, result="score", formula=formula, claim=[">=", limit])
    return model, dict(code=code, decide=dict(way=dict(options=["road", "rail"])))


class CodeSearchTests(unittest.TestCase):
    """What the code path says rests on what it ran: the reviewer's inputs for findings 9 to 13 and 15."""

    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", solving.CODE))

    def test_a_plan_that_bends_on_a_choice_is_never_called_proved(self):
        decide = dict(units=dict(low=0, high=10000, whole=True))
        for cap, amount in ((50, 2500), (40, 3000)):
            with self.subTest(cap=cap):
                row = evidence(GRANT, scipy=dict(code=grant(cap, amount), decide=decide))
                self.assertNotEqual(row["details"]["shows"]["plan"]["how"], "proved")
                self.assertIn("the best plan a search found is", row["details"]["says"])
        # Read from the code: a branch, a comparison, min, max or abs on a choice bends it, and milp is never asked.
        bends = dict(branch="    if units > 50:\n        units = units + 1\n", compare="    units = units + (units > 50)\n",
                     least="    units = min(units, 5000)\n", most="    units = max(0, units - 50)\n", size="    units = abs(units - 5000)\n")
        for name, line in bends.items():
            with self.subTest(name):
                code = f"def plan(units):\n{line}    return price * units - 0.8 * units\nprofit = plan(units=3000)"
                job = fuller_model._job("scipy", dict(code=code, decide=decide), Model(GRANT).decided())
                seen, real = [], scipy.optimize.milp
                with patch.object(scipy.optimize, "milp", lambda *a, **k: seen.append(1) or real(*a, **k)):
                    got = _scipy_run.work(job)
                self.assertEqual((seen, got["how"] == "proved"), ([], False))

    def test_plans_that_tie_put_what_they_would_do_anyway_first_and_better_goes_the_claim_s_way(self):
        decide = dict(x=dict(low=0, high=10, unit="kg"))
        for centre, half in ((0.72, 0.01), (0.75, 0.01), (0.85, 0.01), (0.88, 0.01), (0.8, 0.03)):
            with self.subTest(centre=centre, half=half):
                row = evidence(DIP, scipy=dict(code=dip(centre, half), decide=decide))
                self.assertEqual(row["details"]["shows"]["decide"]["x"]["best"], 3)
                self.assertNotIn("does better", row["details"]["says"])
        # Where what they would do anyway dips, the best plan is said to do better only the way the claim wants: more,
        # under at least.
        row = evidence(DIP, scipy=dict(code=dip(0.72, 0.01, anyway=0), decide=decide))
        ours, theirs = (float(number) for number in re.search(r"the best plan(?: a search found)? does better at the worst a search found, "
                                                              r"(-?[\d.]+) against (-?[\d.]+)\.", row["details"]["says"]).groups())
        self.assertGreater(ours, theirs)
        self.assertAlmostEqual(theirs, -3.89, delta=0.01)

    def test_tied_best_plans_go_by_a_fixed_rule_never_by_the_order_highs_meets_them(self):
        model, fuller = question("workshop")
        real = scipy.optimize.milp

        def reversed_columns(c, integrality=None, bounds=None, constraints=None, options=None):
            # Another computer's HiGHS may meet the three tied plans in another order: here, with the columns reversed.
            flip = slice(None, None, -1)
            given = constraints if isinstance(constraints, list) else [] if constraints is None else [constraints]
            found = real(np.asarray(c)[flip], integrality=np.asarray(integrality)[flip], options=options,
                         bounds=scipy.optimize.Bounds(np.asarray(bounds.lb)[flip], np.asarray(bounds.ub)[flip]),
                         constraints=[scipy.optimize.LinearConstraint(np.atleast_2d(k.A)[:, flip], k.lb, k.ub) for k in given] or None)
            if found.x is not None:
                found.x = found.x[flip]
            return found

        plans = []
        for solver in (real, reversed_columns):
            with patch.object(scipy.optimize, "milp", solver):
                job = fuller_model._job("scipy", fuller["scipy"], Model(model).decided())
                plans.append(_scipy_run.work(job)["plan"])
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(hand.workshop_profit(*plans[0], 10), hand.workshop()["value"])

    def test_how_far_a_choice_may_go_rests_on_what_scipy_tried_and_the_middles_between(self):
        code = "def plan(hour):\n    return 1 + amplitude * cos(2 * pi * (hour - 2.15) / 12.42)\ndepth = plan(hour=6)"
        spec = dict(code=code, decide=dict(hour=dict(low=0, high=12, unit="h")))
        says = evidence(HIGH_TIDE, scipy=spec)["details"]["says"]
        self.assertNotIn("Any plan in your ranges", says)
        self.assertIn("every setting of hour SciPy tried from 2.5 h to 12 h gives below 2.09 m", says)
        # By hand, as expected (amplitude 1.1), hours 1.884 to 2.416 give 2.09 m or more: no stretch holds one of them.
        job = fuller_model._job("scipy", spec, Model(HIGH_TIDE).decided())
        got = _scipy_run.work(job)
        depth = lambda hour, amplitude: 1 + amplitude * math.cos(2 * math.pi * (hour - 2.15) / 12.42)
        failing = [hour / 1000 for hour in range(12001) if depth(hour / 1000, 1.1) >= 2.09]
        for low, high in got["forgiving"]["hour"]:
            self.assertFalse(any(low <= hour <= high for hour in failing), (low, high))
        # Where even the worst found will do: at amplitude 1.2, hours 1.297 to 3.003 give 2.09 m or more.
        failing = [hour / 1000 for hour in range(12001) if depth(hour / 1000, 1.2) >= 2.09]
        self.assertTrue(got["holds"]["hour"])
        for low, high in got["holds"]["hour"]:
            self.assertFalse(any(low <= hour <= high for hour in failing), (low, high))

    def test_it_says_when_the_searches_between_the_settings_run_out(self):
        code = "def plan(fund):\n    return (10000 - fund) * 1.03 + fund * (1 + fund_return)\nmoney_after_a_year = plan(fund=5000)"
        job = fuller_model._job("scipy", dict(code=code, decide=dict(fund=dict(low=0, high=10000, unit="EUR"))), Model(FUND).decided())
        for checks, said in ((4, True), (_scipy_run.CHECKS, False)):
            with self.subTest(checks=checks), patch.object(_scipy_run, "CHECKS", checks):
                got = _scipy_run.work(job)
                status, says, *_ = card("scipy").code.read(Model(FUND), Model(FUND).decided(), job, got)
                self.assertRegex(says, r"At every fund SciPy tried up to [\d,]+ EUR, even the worst money after a year it found was at least 9,800 EUR\.")
                self.assertEqual("SciPy ran out of its 4 searches between the settings, so some points between the settings of fund went "
                                 "unsearched." in says, said)
                for low, high in got["holds"]["fund"]:  # By hand, at most 6,250 EUR holds even in the worst year.
                    self.assertLessEqual(high, 6250 + 1e-6)

    def test_where_the_best_plan_flips_is_worked_out_for_every_unknown_or_it_says_which(self):
        for first in (False, True):
            with self.subTest(first=first):
                model, spec = seven(first=first)
                says = evidence(model, scipy=spec)["details"]["says"]
                self.assertIn(f"With {'u0' if first else 'u6'} below about 0.4, way road becomes the best choice.", says)
                self.assertNotIn("every unknown", says)
        # With fewer best plans left than it needs, it names the unknowns it checked: those that move the result most.
        model, spec = seven(limit=9)
        spec = dict(spec, code=spec["code"].replace("9.5 + 2 * u6", "9 + 0 * u6").replace("0.1 * (u0", "0.2 * u2 + 0.1 * (u0"))
        job = fuller_model._job("scipy", spec, Model(model).decided())
        with patch.object(_scipy_run, "FLIPS", 45):
            got = _scipy_run.work(job)
        status, says, *_ = card("scipy").code.read(Model(model), Model(model).decided(), job, got)
        self.assertIn("At every setting SciPy tried across the range of u2, u0 and u1, the best plan stays the same; SciPy checked 3 of "
                      "the 7 unknowns, those that move the result most.", says)

    def test_with_more_than_five_unknowns_every_search_tries_the_corners_and_the_small_model_s_worst(self):
        model, spec = seven(limit=10.02)
        row = evidence(model, scipy=spec)
        self.assertEqual((row["status"], row["details"]["small"]["status"]), ("counterexample", "counterexample"))
        self.assertIn("For what you would do anyway, the worst it found is 10, with u0 0, u1 0, u2 0, u3 0, u4 0, u5 0 and u6 0.",
                      row["details"]["says"])

    def test_last_bits_of_another_computer_s_maths_never_reach_the_code_s_evidence(self):
        # Mathematically every plan gives 0; in floating point, a last bit either side, which another computer's cos and
        # sin may round apart.
        model = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="rest", formula="0 * u", claim=["<=", 1])
        code = "def plan(x):\n    return x * (cos(u) ** 2 + sin(u) ** 2) - x\nrest = plan(x=5)"
        job = fuller_model._job("scipy", dict(code=code, decide=dict(x=dict(low=0, high=10))), Model(model).decided())

        def answer():
            got = _scipy_run.work(job)
            status, says, details, *_ = card("scipy").code.read(Model(model), Model(model).decided(), job, got)
            return status, says, json.dumps(details, sort_keys=True)

        here = answer()
        bumped = {name: (lambda x, real=getattr(math, name): math.nextafter(real(x), math.inf) if hash(x) % 2 else real(x)) for name in ("cos", "sin")}
        with patch.multiple(math, **bumped):
            there = answer()
        self.assertEqual(here, there)
        self.assertNotRegex(here[2], r"\de-1\d")  # Nothing a millionth of a millionth from 0 is kept.

    def test_a_plan_cannot_change_what_the_code_made_outside_it_by_another_name(self):
        model, fuller = question("workshop")
        spec, back = fuller["scipy"], "    return 150"
        changes = {"kept": "kept = []\n" + spec["code"].replace(back, "    k = kept\n    k.append(tables)\n" + back),
                   "kept inside": "kept = {'a': [0]}\n" + spec["code"].replace(back, "    k = kept['a']\n    k[0] = tables\n" + back),
                   "a default of note": "def note(v, seen=[]):\n    s = seen\n    s.append(v)\n    return 0\n" + spec["code"].replace(back, "    note(tables)\n" + back)}
        for name, code in changes.items():
            with self.subTest(name):
                row = evidence(model, scipy=dict(spec, code=code))
                self.assertEqual(row["status"], "error")
                self.assertIn(f"plan changes {name.split(' inside')[0]}, which lies outside it. Make a copy inside", row["details"]["error"])
        # A copy made inside the plan is the plan's own.
        code = "kept = [1, 2]\n" + spec["code"].replace(back, "    k = list(kept)\n    k.append(tables)\n    k.sort()\n" + back)
        self.assertNotEqual(evidence(model, scipy=dict(spec, code=code))["status"], "error")


# The second review's inputs: a spike on a setting, with nothing left to search there; a narrow window that alone keeps
# the claim; and a spike between the settings that one round of midpoints misses (seed 390 of the reviewer's brute force).
ON_A_SETTING = dict(quantities=dict(a=dict(low=0, high=1, best=0.3)), result="load", formula="a + 100 * max(0, 1 - abs(a - 0.5) / 1e-6)",
                    claim=["<", 50])
WINDOW = dict(quantities=dict(a=dict(low=0, high=1, best=0.2), b=dict(low=0, high=1, best=0.5)), result="score",
              formula="20 * max(0, 1 - 100 * abs(a - 0.53)) + b - 5", claim=[">=", 10])
BETWEEN = dict(quantities=dict(a=dict(low=0, high=1, best=0.049)), result="r", claim=["<", 1.5],
               formula="0.2 * cos(5 * a) + 109.704 * max(0, 1 - abs(a - 0.0135978) / 0.0111632) + 63.723 * max(0, 1 - abs(a - 0.617236) / 0.00710457)")


class SettingsSearchedTests(unittest.TestCase):
    """What the shared model's reach says rests on every setting it searched, and spends every search it may."""

    def test_no_bar_is_worse_than_the_worst_it_reports(self):
        spike = "100 * max(0, 1 - 1000000 * abs(b - 0.5))"
        cases = {"one unknown": ON_A_SETTING,
                 "one unknown, on the midpoint 15/28": dict(ON_A_SETTING, formula=f"a + 100 * max(0, 1 - abs(a - {15 / 28}) / 1e-6)"),
                 "one unknown beside a choice": dict(quantities=dict(a=dict(low=0, high=1, best=0.3, choice=True), b=dict(low=0, high=1, best=0.3)),
                                                     result="load", formula=f"a + {spike}", claim=["<", 50])}
        for name, model in cases.items():
            with self.subTest(name):
                row = evidence(model)
                self.assertEqual(row["status"], "counterexample")
                worst = row["details"]["worst"]["value"]
                self.assertGreater(worst, 100)
                for cells in row["details"]["shows"]["reach"].values():
                    for _, _, bar in cells:
                        self.assertLessEqual(bar, worst + 1e-9)
        # With a choice, the words and the token speak of what is leant to, and the bar at b 0.5 is part of it.
        row = evidence(cases["one unknown beside a choice"])
        self.assertIn("the worst load a search found is 100.3, with b 0.5", row["details"]["says"])
        self.assertEqual(row["details"]["shows"]["token"], "100.3")

    def test_with_only_choices_the_worst_of_what_is_leant_to_is_still_found(self):
        price = dict(quantities=dict(price=dict(low=2, high=10, best=5, unit="EUR", choice=True)), result="profit", unit="EUR",
                     formula="(price - 2) * (100 - 10 * price)", claim=[">=", 150])
        two = dict(quantities=dict(price=dict(low=2, high=10, best=5, unit="EUR", choice=True), ads=dict(low=0, high=50, best=10, unit="EUR", choice=True)),
                   result="profit", unit="EUR", formula="(price - 2) * (100 - 10 * price + ads) - ads", claim=[">=", 150])
        # By hand: (5 - 2)(100 - 50) is 150, and (5 - 2)(100 - 50 + 10) - 10 is 170.
        for model, said in ((price, "150 EUR"), (two, "170 EUR")):
            with self.subTest(said):
                row = evidence(model)
                self.assertIn(f"the worst profit a search found is {said}", row["details"]["says"])
                self.assertNotIn("no case where the formula applies", row["details"]["says"])
                self.assertEqual(row["details"]["shows"]["token"], said)

    def test_a_setting_that_keeps_the_claim_is_looked_for_where_the_run_did_best(self):
        # By hand: with a held within 0.0025 of 0.53 the worst over b is at least 10, and nowhere else.
        row = evidence(WINDOW)
        says = row["details"]["says"]
        self.assertNotIn("anywhere in its range", says)
        self.assertIn("At every a SciPy tried from 0.528 to 0.531, even the worst score it found was at least 10.", says)
        for low, high in held_ends(row["details"]["shows"], "a"):
            self.assertTrue(0.5275 - 1e-9 <= low <= high <= 0.5325 + 1e-9, (low, high))
        choice = dict(WINDOW, quantities=dict(WINDOW["quantities"], a=dict(low=0, high=1, best=0.2, choice=True)))
        says = evidence(choice)["details"]["says"]
        self.assertNotIn("in your range keeps", says)
        self.assertIn("At every a SciPy tried from 0.529 to 0.531, even the worst score it found was at least 10.", says)
        # Where no setting it searched keeps the claim, it says so of the settings SciPy tried, first.
        says = evidence(dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="load", formula="a + b",
                             claim=["<", 0.9]))["details"]["says"]
        self.assertIn("At no setting SciPy tried, holding one quantity at a time, was even the worst load it found below 0.9.", says)

    def test_nothing_is_said_to_weigh_one_way_where_the_run_found_otherwise(self):
        model = dict(quantities=dict(a=dict(low=0, high=1, best=0.8, choice=True), b=dict(low=0, high=1, best=0.5)), result="load",
                     formula="a + b + 100 * max(0, 1 - 100 * abs(a - 0.53))", claim=["<", 50])
        says = evidence(model)["details"]["says"]
        self.assertIn("a 0.53", says)  # The spike the run found, which is why lowering a does not always do better.
        self.assertNotIn("weighs against", says)
        self.assertNotIn("never gets worse as it goes down", says)

    def test_every_search_between_the_settings_is_spent_breadth_first(self):
        from formalgen.solvers import scipy as hosted
        held, real = [0], hosted._Reach._held

        def counted(self, items, ends):
            held[0] += len(items)
            return real(self, items, ends)

        with patch.object(hosted._Reach, "_held", counted):
            row = evidence(dict(quantities=dict(a=dict(low=0, high=1, best=0.3)), result="load", formula="2 * a", claim=["<", 5]))
        self.assertEqual(row["status"], "supported")
        self.assertGreaterEqual(held[0], 15 + hosted.CHECKS)  # The 15 settings, and every check besides: not 14 midpoints alone.
        # A spike 0.014 wide that the first midpoints miss: by hand it fails for a within 0.00696 of 0.6172.
        row = evidence(BETWEEN)
        for low, high in held_ends(row["details"]["shows"], "a"):
            self.assertFalse(low < 0.6172 + 0.00696 and 0.6172 - 0.00696 < high, (low, high))


def big(needs, unit="", name=3):
    """The reviewer's largest plan: six choices from 0 to 4, twelve unknowns of the model and twelve more beside it, and
    needs that hold as expected and break at the worst."""
    m, e, c = ([(f"{k}{i:02d}" + "x" * 40)[:max(name, 3)] for i in range(count)] for k, count in (("m", 12), ("e", 12), ("c", 6)))
    lines = [f"    need({(m + e)[k % 24]} <= {0.6 + 0.001 * k:.4g}, \"n{k}\")" for k in range(needs)]
    code = (f"def plan({', '.join(c)}):\n" + "".join(line + "\n" for line in lines)
            + f"    return {' + '.join(f'{x} * {u}' for x, u in zip(c, m))} + {' + '.join(m[6:] + e)}\nload = plan({', '.join(f'{x}=1' for x in c)})")
    model = dict(quantities={n: dict(low=0, high=1, unit=unit) for n in m}, result="load", formula=" + ".join(m), claim=["<=", 30])
    return model, dict(code=code, decide={x: dict(low=0, high=4) for x in c}, quantities={n: dict(low=0, high=1, unit=unit) for n in e})


TRIAL_188 = dict(value=[951365, 788453, 702241, 414179, 378917], high=[1981, 362, 638, 1448, 1017], caps=[810042, 1839151, 1265995],
                 rows=[[923, 740, 485, 85, 410], [841, 633, 820, 617, 541], [374, 907, 52, 508, 840]])


def trial_188():
    """Trial 188 of the reviewer's gap scan: by default HiGHS stops at a plan 87,345 short of the best."""
    names = [f"x{i}" for i in range(5)]
    line = lambda row: " + ".join(f"{v} * {x}" for v, x in zip(row, names))
    code = (f"def plan({', '.join(names)}):\n" + "".join(f"    need({line(row)} <= {cap}, \"limit {k + 1}\")\n"
                                                         for k, (row, cap) in enumerate(zip(TRIAL_188["rows"], TRIAL_188["caps"])))
            + f"    return {line(TRIAL_188['value'])} + 0 * u\nprofit = plan({', '.join(f'{x}=0' for x in names)})")
    model = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="profit", unit="EUR", formula="0 * u + 1", claim=[">=", 1])
    return model, dict(code=code, decide={x: dict(low=0, high=h, whole=True) for x, h in zip(names, TRIAL_188["high"])})


def spiked(seed=1):
    """Seed 1 of the reviewer's code-path brute force: one spike in x, 0.064 wide, that the first midpoints miss."""
    code = "def plan(x):\n    return 0.3 * sin(x) + (u - 0.5) + 3.13617 * max(0, 1 - abs(x - 5.69204) / 0.0320416)\nload = plan(x=1.18)"
    model = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="load", formula=f"{0.3 * math.sin(1.18):.12g} + (u - 0.5)",
                 claim=["<", 1.5])
    return model, dict(code=code, decide=dict(x=dict(low=0, high=10)))


def contract(centre, half):
    """A contract that only units near the centre keep: the reviewer's narrow need."""
    return f"def plan(units):\n    need(abs(units - {centre}) <= {half}, \"the contract\")\n    return price * units - 0.8 * units\nprofit = plan(units=3000)"


def bounds(floor, ceiling, anyway=0):
    """A floor and a ceiling on units, each a need of its own."""
    return (f"def plan(units):\n    need(units >= {floor}, \"the floor\")\n    need(units <= {ceiling}, \"the ceiling\")\n"
            f"    return price * units - 0.8 * units\nprofit = plan(units={anyway})")


def longest(big=3.87654321e14, scale=1):
    """The reviewer's longest page: names at their 40-character cap, every range near 1e15, so that each number tidied to six
    digits is written out in full, and 12 needs that break at the worst. With a smaller big, the settings are shorter, and
    scale keeps the results near 1e15."""
    def name(prefix, i):
        return (prefix + f"{i:02d}" + "q" * 40)[:40]

    m, e, c = [name("m", i) for i in range(12)], [name("e", i) for i in range(12)], [name("c", i) for i in range(6)]
    code = (f"def plan({', '.join(c)}):\n" + "".join(f"    need({u} <= {big * 0.5:.6g} + 0 * {x}, \"need {k}\")\n" for k, (u, x) in enumerate(zip(m, c * 2)))
            + f"    return {scale:g} * ({' + '.join(f'0.5 * {x}' for x in c)} + {' + '.join(f'0.1 * {u}' for u in m + e)})\n"
            + f"load = plan({', '.join(f'{x}=1' for x in c)})")
    model = dict(quantities={u: dict(low=-big, high=big) for u in m}, result="load", formula=" + ".join(f"0.1 * {u}" for u in m), claim=["<=", big])
    return model, dict(code=code, decide={x: dict(low=-big, high=big) for x in c}, quantities={u: dict(low=-big, high=big) for u in e})


def largest(choices, unknowns, needs, options, letter):
    """The reviewer's largest legal shapes: names at 40 characters, the words of each need at 60 in letter, choices from 0
    to 100 and unknowns from 0 to 1, with a choice of options for each count in options."""
    names = [(f"c{i}_" + "x" * 40)[:40] for i in range(choices)]
    kinds = [(f"k{i}_" + "w" * 40)[:40] for i in range(len(options))]
    unknown = [(f"u{i:02d}_" + "y" * 40)[:40] for i in range(unknowns)]
    decide = {x: dict(low=0, high=100) for x in names} | {x: dict(options=[(f"o{j}_" + letter * 40)[:40] for j in range(n)]) for x, n in zip(kinds, options)}
    code = (f"def plan({', '.join(names + kinds)}):\n"
            + "".join(f"    need({unknown[k % len(unknown)]} <= 0.9 + 0 * {names[k % len(names)]}, \"{(f'need {k} ' + letter * 60)[:60]}\")\n"
                      for k in range(needs))
            + f"    return {' + '.join(names)} + {' + '.join(unknown)}\n"
            + f"profit = plan({', '.join([f'{x}=1' for x in names] + [f'{x}=' + json.dumps(decide[x]['options'][0]) for x in kinds])})")
    model = dict(quantities={u: dict(low=0, high=1) for u in unknown[:12]}, result="profit", unit="EUR", formula=" + ".join(unknown[:12]), claim=["<=", 30])
    return model, dict(code=code, decide=decide, **({"quantities": {u: dict(low=0, high=1) for u in unknown[12:]}} if unknowns > 12 else {}))


def straight(code):
    """SciPy's reading of a plan, alone: whether milp may prove it."""
    from formalgen.solvers import scipy as code_path
    root = ast.parse(code)
    plan = {node.name: node for node in root.body if isinstance(node, ast.FunctionDef)}[root.body[-1].value.func.id]
    return code_path._straight(root, plan, dict(x=dict(low=0, high=10)))


FROZEN = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="score", formula="5 + 0 * u", claim=["<=", 6])
SMALL_GRANT = dict(GRANT, formula="price * 300 - 0.8 * 300", claim=[">=", 50])
PROFIT = dict(quantities=dict(u=dict(low=0, high=1, best=0.5)), result="profit", unit="EUR", formula="0 * u + 1", claim=[">=", 200])
SWEET = "max(0.0, 300.0 - 200.0 * abs(x - 2.5))"  # Up to 300 more near x 2.5, gone 1.5 either side.
BUMP = "max(0.0, 1 - abs(x - 3.7) / 0.001) * 1000"  # 1,000 more in a bump 0.002 wide at x 3.7.
# Every way the reviewers and the builder found for a bent term to reach the result past the straight reading.
BENT = {
    "a list in a dict": f"def plan(x):\n    parts = {{'sales': [10.0 * x]}}\n    parts['sales'].append({SWEET})\n    return sum(parts['sales']) + 0 * u\nprofit = plan(x=0)",
    "a helper that appends": f"def add(store, v):\n    store.append(v)\n    return 0\ndef plan(x):\n    parts = [10.0 * x]\n    add(parts, {SWEET})\n    return sum(parts) + 0 * u\nprofit = plan(x=0)",
    "a list in a list": f"def plan(x):\n    box = [[0.0]]\n    box[0].append({BUMP})\n    return x + box[0][-1] + 0 * u\nprofit = plan(x=0)",
    "a second name": f"def plan(x):\n    a = [0.0]\n    b = a\n    b.append({BUMP})\n    return x + a[-1] + 0 * u\nprofit = plan(x=0)",
    "a function inside the plan": f"def plan(x):\n    def bump():\n        return {BUMP}\n    return x + bump() + 0 * u\nprofit = plan(x=0)",
    "handed on in a star": f"def add(*vs):\n    return sum(vs)\ndef plan(x):\n    return add(x, {BUMP}) + 0 * u\nprofit = plan(x=0)",
    "handed on by keyword": f"def add(a, *, b=0.0):\n    return a + b\ndef plan(x):\n    return add(x, b={BUMP}) + 0 * u\nprofit = plan(x=0)",
    "a loop over rows": f"def plan(x):\n    table = [[0.0]]\n    for row in table:\n        row.append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a comprehension over rows": f"def plan(x):\n    table = [[0.0]]\n    [row.append({BUMP}) for row in table]\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a sorted median": "def plan(x):\n    parts = [0.0, 1000000.0 * (x - 3.699), -1000000.0 * (x - 3.701)]\n    parts.sort()\n    return x + parts[1] + 0 * u\nprofit = plan(x=0)",
    "a row by name": f"def plan(x):\n    table = [[0.0]]\n    row = table[0]\n    row.append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a list put in a list": f"def plan(x):\n    inner = [0.0]\n    table = [inner]\n    inner.append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a helper hands it back": f"def same(v):\n    return v\ndef plan(x):\n    table = [[0.0]]\n    row = same(table[0])\n    row.append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "get, then append": f"def plan(x):\n    d = {{'s': [0.0]}}\n    d.get('s').append({BUMP})\n    return x + sum(d['s']) + 0 * u\nprofit = plan(x=0)",
    "added in place by a second name": f"def plan(x):\n    a = [0.0]\n    b = a\n    b += [{BUMP}]\n    return x + sum(a) + 0 * u\nprofit = plan(x=0)",
    "a copy keeps the rows": f"def plan(x):\n    table = [[0.0]]\n    rows = list(table)\n    rows[0].append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "unpacked rows": f"def plan(x):\n    table = [[0.0], [0.0]]\n    first, second = table\n    first.append({BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a helper changes a row": f"def add(rows, v):\n    rows[0].append(v)\n    return 0\ndef plan(x):\n    table = [[0.0]]\n    add(table, {BUMP})\n    return x + sum(table[0]) + 0 * u\nprofit = plan(x=0)",
    "a helper kept by its result": f"def add(store, v):\n    store.append(v)\n    return 0.0\ndef plan(x):\n    parts = [0.0]\n    y = add(parts, {BUMP})\n    return x + sum(parts) + y + 0 * u\nprofit = plan(x=0)",
    "one list twice to a helper": f"def add(a, b, v):\n    a.append(v)\n    return sum(b)\ndef plan(x):\n    parts = [0.0]\n    return x + add(parts, parts, {BUMP}) + 0 * u\nprofit = plan(x=0)",
    "a helper that calls itself": f"def deep(store, v, n):\n    if n > 0:\n        return deep(store, v, n - 1)\n    store.append(v)\n    return 0.0\ndef plan(x):\n    parts = [0.0]\n    deep(parts, {BUMP}, 10)\n    return x + sum(parts) + 0 * u\nprofit = plan(x=0)",
    "a list picked by if": f"def plan(x):\n    a = [0.0]\n    b = [0.0]\n    c = a if True else b\n    c.append({BUMP})\n    return x + sum(a) + 0 * u\nprofit = plan(x=0)",
    "a list picked by or": f"def plan(x):\n    a = [0.0]\n    c = a or [1.0]\n    c.append({BUMP})\n    return x + sum(a) + 0 * u\nprofit = plan(x=0)",
    "the larger of two lists": f"def plan(x):\n    a = [0.0]\n    b = [0.0, 0.0]\n    c = max(a, b)\n    c.append({BUMP})\n    return x + sum(b) + 0 * u\nprofit = plan(x=0)",
    "a pop after a sort": "def plan(x):\n    parts = [0.0, 1000000.0 * (x - 3.699), -1000000.0 * (x - 3.701)]\n    parts.sort()\n    parts.pop()\n    return x + parts[-1] + 0 * u\nprofit = plan(x=0)",
    "a helper puts one list in another": f"def put(box, row):\n    box.append(row)\n    return 0.0\ndef plan(x):\n    box = [[0.0]]\n    row = [0.0]\n    put(box, row)\n    row.append({BUMP})\n    return x + sum(box[-1]) + 0 * u\nprofit = plan(x=0)",
    "a pair handed to a helper": f"def put(pair):\n    pair[0].append(pair[1])\n    return 0.0\ndef plan(x):\n    parts = [0.0]\n    put([parts, {BUMP}])\n    return x + sum(parts) + 0 * u\nprofit = plan(x=0)",
    "the items of a dict": f"def plan(x):\n    d = {{'s': [0.0]}}\n    for k, v in d.items():\n        v.append({BUMP})\n    return x + sum(d['s']) + 0 * u\nprofit = plan(x=0)",
    "rows zipped": f"def plan(x):\n    rows = [[0.0]]\n    for r, w in zip(rows, [1.0]):\n        r.append({BUMP} * w)\n    return x + sum(rows[0]) + 0 * u\nprofit = plan(x=0)",
    "a slice stored": f"def plan(x):\n    a = [0.0]\n    a[:] = [{BUMP}]\n    return x + sum(a) + 0 * u\nprofit = plan(x=0)",
    "an item of an item stored": f"def plan(x):\n    t = [[0.0]]\n    t[0][0] = {BUMP}\n    return x + t[0][0] + 0 * u\nprofit = plan(x=0)",
    "a dict keyed by a choice": "def plan(x):\n    return dict(zip([3.0, x], [1.0, 1000.0]))[3.0] + 0 * u\nprofit = plan(x=0)",
    "a set of choices": "def plan(x):\n    return len({x, 3.0}) * 1000 + 0 * u\nprofit = plan(x=0)",
    "a helper needs abs": "def check(v):\n    need(abs(v - 3) <= 1)\n    return v\ndef plan(x):\n    return check(x) + 0 * u\nprofit = plan(x=0)",
    "a helper keyed by name": f"def add(v, *, store):\n    store.append(v)\n    return 0.0\ndef plan(x):\n    parts = [0.0]\n    add({BUMP}, store=parts)\n    return x + sum(parts) + 0 * u\nprofit = plan(x=0)",
    # The fourth review's: a change made in a part the reading left unread once another part was bent.
    "a copy made by a comprehension": f"def plan(x):\n    parts = [[10.0 * x], [0.0]]\n    view = [part for part in parts]\n    view[1].append({SWEET})\n"
                                      "    return sum(parts[1]) + sum(parts[0]) + 0 * u\nprofit = plan(x=0)",
    **{name: f"def plan(x):\n    parts = [[0.0]]\n    done = {part}\n    return 10.0 * x + sum(parts[0]) + 0 * u\nprofit = plan(x=0)" for name, part in (
        ("the rest of an if-else", f"parts[0].append({SWEET}) if x >= 0 else None"), ("the rest of an or", f"x < 0 or parts[0].append({SWEET})"),
        ("the rest of an and", f"x and parts[0].append({SWEET})"), ("a dict's value after its key", f"{{x: parts[0].append({SWEET})}}"),
        ("a set", f"{{x, parts[0].append({SWEET})}}"), ("a list read at an index", f"[parts[0].append({SWEET}), 0][0 * round(x)]"),
        ("a chained comparison", f"x < 0 < len([parts[0].append({SWEET})])"))},
    "a comprehension over a touched list": f"def plan(x):\n    parts = [[0.0 * x]]\n    done = [part.append({SWEET}) for part in parts]\n"
                                           "    return 10.0 * x + sum(parts[0]) + 0 * u\nprofit = plan(x=0)",
    "a comprehension with a touched filter": f"def plan(x):\n    parts = [[0.0]]\n    done = [part.append({SWEET}) for part in parts if x >= 0]\n"
                                             "    return 10.0 * x + sum(parts[0]) + 0 * u\nprofit = plan(x=0)",
    "a comprehension over a dict's values": f"def plan(x):\n    books = {{'bonus': [0.0 * x]}}\n    done = [part.append({SWEET}) for part in books.values()]\n"
                                            "    return 10.0 * x + sum(books['bonus']) + 0 * u\nprofit = plan(x=0)",
    "a dict comprehension": f"def plan(x):\n    books = {{'bonus': [0.0 * x]}}\n    named = {{k: v for k, v in books.items()}}\n    named['bonus'].append({SWEET})\n"
                            "    return 10.0 * x + sum(books['bonus']) + 0 * u\nprofit = plan(x=0)",
}
# Lists and a helper that look as if they could bend the plan, and do not: milp still proves it.
STRAIGHT = {
    "lists kept straight": "def plan(x):\n    parts = {'s': [x]}\n    parts['s'].append(2 * x)\n    rows = [[x]]\n    rows[0].append(x)\n    return sum(parts['s']) + sum(rows[0]) + 0 * u\nprofit = plan(x=0)",
    "a helper kept straight": "def add(store, v):\n    store.append(v)\n    return 0.0\ndef plan(x):\n    parts = [x]\n    add(parts, 2 * x)\n    need(sum(parts) <= 20)\n    return sum(parts) + 0 * u\nprofit = plan(x=0)",
    "a comprehension of numbers": "def plan(x):\n    parts = [1.0, 2.0]\n    return 10.0 * x + sum([p * 2 for p in parts]) + 0 * u\nprofit = plan(x=0)",
}


class StraightTests(unittest.TestCase):
    """milp is said to prove a plan only where the reading shows it straight; whatever the reading cannot follow, the search
    takes, and the words say so."""

    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", solving.CODE))

    def test_no_bent_term_hides_from_the_straight_reading(self):
        for name, code in BENT.items():
            with self.subTest(name):
                self.assertFalse(straight(code))
        for name, code in STRAIGHT.items():
            with self.subTest(name):
                self.assertTrue(straight(code))

    def test_a_plan_bent_through_a_list_is_searched_and_never_said_to_be_proved(self):
        # By hand: 10 x and up to 300 more near x 2.5, so x 2.5 gives 325 EUR, against 100 EUR at x 10.
        for name in ("a list in a dict", "a helper that appends"):
            with self.subTest(name):
                row = evidence(PROFIT, scipy=dict(code=BENT[name], decide=dict(x=dict(low=0, high=10))))
                self.assertEqual(row["details"]["shows"]["plan"]["how"], "search")
                self.assertIn("the best plan a search found is x 2.5, for profit 325 EUR", row["details"]["says"])
                self.assertNotIn("No plan reaches", row["details"]["says"])
        # The fourth review's: a change through a copy that a comprehension made, which the reading once left unread.
        row = evidence(PROFIT, scipy=dict(code=BENT["a copy made by a comprehension"], decide=dict(x=dict(low=0, high=10))))
        self.assertEqual(row["details"]["shows"]["plan"]["how"], "search")
        self.assertIn("the best plan a search found is x 2.5, for profit 325 EUR", row["details"]["says"])
        # By hand, x 6.67 gives 20 EUR, the most the need allows: a straight plan is still proved.
        row = evidence(PROFIT, scipy=dict(code=STRAIGHT["a helper kept straight"], decide=dict(x=dict(low=0, high=10))))
        self.assertEqual(row["details"]["shows"]["plan"]["how"], "proved")
        self.assertIn("No plan reaches at least 200 EUR, even then.", row["details"]["says"])

    def test_nothing_but_the_plan_s_own_def_gives_its_name_a_value(self):
        """The reading reads def plan, and the run calls what the name holds when the setup ends: so nothing else may give
        the name a value. A helper's name may, and then the reading leaves the helper to the search."""
        straight_plan, decide = "def plan(x):\n    return 10.0 * x + 1.0 + 0 * u\n", dict(x=dict(low=0, high=10))
        bent = f"def other(x):\n    return 10.0 * x + {SWEET} + 1.0 + 0 * u\n"
        for name, code, line in (("another function", straight_plan + bent + "plan = other\n", 5),
                                 ("a tuple", straight_plan + bent + "plan, spare = other, 0\n", 5),
                                 ("a loop", straight_plan + bent + "for plan in [other]:\n    pass\n", 5),
                                 ("a dict read back", straight_plan + bent + "table = {'p': other}\nplan = table['p']\n", 6),
                                 ("a second def", straight_plan + bent.replace("def other", "def plan"), 1)):
            with self.subTest(name):
                response = agent.run(request(PROFIT, scipy=dict(code=code + "profit = plan(x=0)", decide=decide)))
                self.assertEqual((response["ok"], response.get("error")), (False, "invalid_request"))
                self.assertEqual(response["message"], f"Line {line}: plan is the plan, so nothing else may take its name. Give this another name")
        # By hand: 10 x, 1, and up to 300 more near x 2.5, so x 2.5 gives 326 EUR.
        for name, code in (("a helper given twice", f"def add(x):\n    return 0.0 * x\ndef add(x):\n    return {SWEET}\n"),
                           ("a helper rebound", f"def add(x):\n    return 0.0 * x\ndef bent(x):\n    return {SWEET}\nadd = bent\n")):
            with self.subTest(name):
                row = evidence(PROFIT, scipy=dict(code=code + "def plan(x):\n    return 10.0 * x + add(x) + 1.0 + 0 * u\nprofit = plan(x=0)", decide=decide))
                self.assertEqual(row["details"]["shows"]["plan"]["how"], "search")
                self.assertIn("the best plan a search found is x 2.5, for profit 326 EUR", row["details"]["says"])

    def test_a_name_of_plan_that_stays_inside_a_function_or_a_comprehension_leaves_the_plan_alone(self):
        """Only the top of the code gives the name the last line calls: a helper's argument or local, or a comprehension's
        name, called plan, is not refused. The plan still gives 10 x and 1 more, so x 10 gives 101 EUR."""
        decide = dict(x=dict(low=0, high=10))
        for name, code in (("a helper's argument", "def total(plan):\n    return plan + 1.0\ndef plan(x):\n    return 10.0 * x + total(0.0) + 0 * u\n"),
                           ("a helper's local", "def total(v):\n    plan = v + 1.0\n    return plan\ndef plan(x):\n    return 10.0 * x + total(0.0) + 0 * u\n"),
                           ("a comprehension's name", "def plan(x):\n    return 10.0 * x + sum([plan for plan in [1.0, 0.0]]) + 0 * u\n")):
            with self.subTest(name):
                row = evidence(PROFIT, scipy=dict(code=code + "profit = plan(x=0)", decide=decide))
                self.assertIn("is x 10, for profit 101 EUR", row["details"]["says"])

    def test_the_plan_is_the_function_the_last_line_calls(self):
        # A helper written after the plan, with an argument of the same name. By hand the plan gives 1,000 x: 10,000 EUR at x 10.
        code = "def plan(x):\n    return -twice(x) + 0 * u\ndef twice(x):\n    return -1000 * x\nprofit = plan(x=0)"
        says = evidence(PROFIT, scipy=dict(code=code, decide=dict(x=dict(low=0, high=10))))["details"]["says"]
        self.assertIn("the best plan is x 10, for profit 10,000 EUR", says)


class CodePlanTests(unittest.TestCase):
    """What the code path says of a plan rests on what it ran, and the page it hands over is bounded before it runs."""

    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", solving.CODE))

    def refused(self, words, model, spec):
        response = agent.run(request(model, scipy=spec))
        self.assertEqual((response["ok"], response.get("error")), (False, "invalid_request"))
        self.assertRegex(response["message"], words)

    def test_a_bar_names_at_most_two_needs_and_counts_them_and_the_page_is_bounded_before_any_run(self):
        from formalgen.solvers import scipy as code_path
        model, spec = big(12)
        row = evidence(model, scipy=spec)
        shows = row["details"]["shows"]
        counts = [cell[4] for cells in [*shows["reach"].values(), *shows["anyway_reach"].values()] for cell in cells]
        self.assertTrue(any(count > 2 for count in counts))
        for cells in [*shows["reach"].values(), *shows["anyway_reach"].values()]:
            for setting, best, worst, listed, count in cells:
                self.assertEqual(len(listed), min(count, 2))
        # The bound, worked out from the caps before anything runs, holds what the run handed over, key for key.
        job = fuller_model._job("scipy", spec, Model(model).decided())
        bound, stand_in = code_path._bound(Model(model).decided(), job)
        self.assertLessEqual(len(json.dumps(shows)), bound)
        self.assertLessEqual(bound, code_path.PAGE)
        longest = code_path._shows(Model(model).decided(), job, stand_in, 1.0, 1.0)
        self.assertEqual((set(longest), set(longest["plan"])), (set(shows), set(shows["plan"])))
        # More needs than a page bounds, or more than 64 KB at the longest, are refused before any run.
        self.refused("The code has 40 needs. Keep the 12", *big(40))
        self.refused(r"could take \d+ KB, more than the 64 KB it may", *big(0, unit="\U0001F600" * 100))

    def test_milp_is_said_to_prove_a_plan_only_once_it_has_closed_the_gap(self):
        model, spec = trial_188()
        job = fuller_model._job("scipy", spec, Model(model).decided())
        got = _scipy_run.work(job)
        self.assertEqual((got["how"], got["plan"]), ("proved", [122, 358, 638, 1448, 0]))
        real = scipy.optimize.milp

        def short(*args, **kwargs):
            found = real(*args, **kwargs)
            found.mip_gap = 1e-4  # As HiGHS reports a plan inside its default gap.
            return found

        with patch.object(scipy.optimize, "milp", short):
            self.assertEqual(_scipy_run.work(job)["how"], "branches")
        says = evidence(model, scipy=spec)["details"]["says"]
        self.assertIn("the best plan is x0 122, x1 358, x2 638, x3 1,448 and x4 0", says)

    def test_milp_opens_no_more_branches_in_all_than_it_may(self):
        model, spec = trial_188()
        job = fuller_model._job("scipy", spec, Model(model).decided())
        opened, real = [], scipy.optimize.milp

        def dearest(*args, **kwargs):
            limit = kwargs["options"]["node_limit"]  # Read first: milp takes its options apart.
            found = real(*args, **kwargs)
            found.mip_node_count = limit  # As if every call opened every branch it may.
            opened.append(limit)
            return found

        with patch.object(scipy.optimize, "milp", dearest):
            got = _scipy_run.work(job)
        self.assertEqual(sum(opened), _scipy_run.BRANCHES)  # Then a search takes over.
        self.assertEqual(len(opened), _scipy_run.BRANCHES // _scipy_run.NODES)
        # The plan named had its ties left unsettled, so another HiGHS could name another: never proved.
        self.assertEqual(got["how"], "branches")

    def test_every_check_and_run_left_is_spent_between_the_settings(self):
        model, spec = spiked()
        row = evidence(model, scipy=spec)
        xs = np.linspace(0, 10, 200001)
        load = lambda x, u: 0.3 * np.sin(x) + (u - 0.5) + 3.13617 * np.maximum(0, 1 - np.abs(x - 5.69204) / 0.0320416)
        worst, expected = np.maximum(load(xs, 0.0), load(xs, 1.0)), load(xs, 0.5)
        # By hand, even the worst found fails for x within about 0.018 of 5.692, and as expected within 0.016.
        for low, high in held_ends(row["details"]["shows"], "x"):
            self.assertFalse(((xs >= low) & (xs <= high) & (worst >= 1.5)).any(), (low, high))
        says = row["details"]["says"]
        self.assertNotIn("Every setting of x SciPy tried across its range gives below 1.5", says)
        for low, high in re.findall(r"every setting of x SciPy tried from ([\d.,]+) to ([\d.,]+) gives below 1.5", says):
            low, high = float(low.replace(",", "")), float(high.replace(",", ""))
            self.assertFalse(((xs >= low) & (xs <= high) & (expected >= 1.5)).any(), (low, high))

    def test_only_trying_every_plan_or_a_proof_makes_no_plan_reach_or_keep(self):
        decide = dict(units=dict(low=0, high=10000, unit="units", whole=True))
        # By hand, 300 units give 2,560 EUR as expected, against the claim of 2,550.
        says = evidence(dict(GRANT, claim=[">=", 2550]), scipy=dict(code=grant(300, 2500), decide=decide))["details"]["says"]
        self.assertIn("No plan a search found reaches at least 2,550 EUR, even then.", says)
        self.assertNotIn("No plan reaches", says)
        # By hand no plan keeps a floor of 723.8 and a ceiling of 723.2; a search says only what it found. The closest is
        # written with the digits that give how far it misses each need.
        says = evidence(SMALL_GRANT, scipy=dict(code=bounds(723.8, 723.2), decide=dict(units=dict(low=0, high=1000, unit="units"))))["details"]["says"]
        self.assertIn("No plan a search found keeps the floor and the ceiling together, even if things go as you expect.", says)
        closest = re.search(r"The closest a search found is units ([\d.]+), which misses the floor by ([\d.]+) and misses the ceiling by ([\d.]+)\.", says)
        units = float(closest.group(1))
        self.assertEqual((small_model.show(723.8 - units, 3), small_model.show(units - 723.2, 3)), closest.groups()[1:])

    def test_how_far_a_plan_misses_a_need_leads_the_search_to_one_that_keeps_it(self):
        # By hand: only units within 0.3 of 7,323.5 keep the contract, and the most of them, 7,323.8, give 1,464.76 EUR.
        says = evidence(GRANT, scipy=dict(code=contract(7323.5, 0.3), decide=dict(units=dict(low=0, high=10000, unit="units"))))["details"]["says"]
        self.assertIn("the best plan a search found is units 7,323.8, for profit 1,465 EUR", says)
        # No whole number keeps both a floor of 7,323.2 and a ceiling of 7,323.8: 7,323 and 7,324 come closest, by 0.2.
        decide = dict(units=dict(low=0, high=10000, unit="units", whole=True))
        says = evidence(GRANT, scipy=dict(code=bounds(7323.2, 7323.8, 3000), decide=decide))["details"]["says"]
        self.assertIn("The closest a search found is units 7,323, which misses the floor by 0.2.", says)

    def test_no_plan_keeps_names_the_needs_no_plan_keeps_together(self):
        decide = dict(units=dict(low=0, high=1000, unit="units", whole=True))
        # By hand: every whole number from 724 keeps the floor of 723.2, and every one up to 723 the ceiling of 723.8, but none
        # keeps both. 723 misses the floor by 0.2.
        says = evidence(SMALL_GRANT, scipy=dict(code=bounds(723.2, 723.8), decide=decide))["details"]["says"]
        self.assertIn("No plan in your ranges keeps the floor and the ceiling together, even if things go as you expect. "
                      "The closest in your ranges is units 723, which misses the floor by 0.2.", says)
        # A floor above the range no plan keeps even alone, so it is named alone: 500 keeps the ceiling, 1,500 short of the floor.
        says = evidence(SMALL_GRANT, scipy=dict(code=bounds(2000, 500), decide=decide))["details"]["says"]
        self.assertIn("No plan in your ranges keeps the floor, even if things go as you expect. "
                      "The closest in your ranges is units 500, which misses the floor by 1,500.", says)

    def test_a_tie_as_expected_is_broken_among_the_tied_plans_alone(self):
        # By hand: as expected every x from 5 to 8 gives 5 and keeps the cap, and at the worst, u 2, none of them does. The plan
        # named is one of them, never x 4, which keeps the cap at the worst but gives 4, below the claim.
        model = dict(quantities=dict(u=dict(low=0.5, high=2, best=1)), result="profit", unit="EUR", formula="u * 3", claim=[">=", 4.5])
        code = "def plan(x):\n    need(x * u <= 8, \"the cap\")\n    return min(x, 5.0)\nprofit = plan(x=0)"
        says = evidence(model, scipy=dict(code=code, decide=dict(x=dict(low=0, high=10, whole=True))))["details"]["says"]
        self.assertIn("the best plan is x 5, for profit 5 EUR", says)
        self.assertNotIn("No plan reaches", says)

    def test_the_page_bound_holds_every_number_at_its_longest(self):
        from formalgen.solvers import scipy as code_path
        # Every number near 1e15, and settings just below 1e9, the most a setting may reach and still count as shorter,
        # beside results near 1e15.
        for big, scale in ((3.87654321e14, 1), (9.87654321e8, 1e6)):
            with self.subTest(big=big):
                model, spec = longest(big, scale)
                shows = evidence(model, scipy=spec)["details"]["shows"]
                bound, _ = code_path._bound(Model(model).decided(), fuller_model._job("scipy", spec, Model(model).decided()))
                self.assertLessEqual(len(json.dumps(shows)), bound)

    def test_the_page_bound_holds_results_that_come_as_text_beside_a_tiny_limit(self):
        # 1.2345674e-50 keeps "at most 1.234568e-50", and six digits would write it 1.23457e-50, which breaks it: each result
        # comes as text with seven digits, longer than any six-digit number below 1e-9, and the bound counts it so.
        from formalgen.solvers import scipy as code_path
        model = dict(quantities=dict(u=dict(low=0, high=1)), result="r", formula="0 * u + 1.2345674e-50", claim=["<=", 1.234568e-50])
        spec = dict(code="def plan(x):\n    return 0 * x + 0 * u + 1.2345674e-50\nr = plan(x=0)", decide=dict(x=dict(low=0, high=1)))
        shows = evidence(model, scipy=spec)["details"]["shows"]
        self.assertEqual({cell[2] for cells in shows["reach"].values() for cell in cells}, {"1.234567e-50"})
        self.assertEqual(shows["plan"]["value"], "1.234567e-50")
        decided = Model(model).decided()
        bound, _ = code_path._bound(decided, fuller_model._job("scipy", spec, decided))
        self.assertLessEqual(len(json.dumps(shows)), bound)
        # Beside a limit of an ordinary size, text is never longer than a six-digit number, so the bound is smaller.
        ordinary = Model(dict(model, claim=["<=", 2.5])).decided()
        self.assertLess(code_path._bound(ordinary, fuller_model._job("scipy", spec, ordinary))[0], bound)

    def test_the_page_bound_counts_a_setting_by_its_range(self):
        # A setting stays inside its range, so one below 1e9 counts at 13 characters and a result, which may be anything, at
        # 19: the reviewer's large legal shape with 12 options written in letters of two bytes fits, as it did before the
        # bound was made true.
        from formalgen.solvers import scipy as code_path
        model, spec = largest(4, 12, 12, (12,), "ж")
        bound, _ = code_path._bound(Model(model).decided(), fuller_model._job("scipy", spec, Model(model).decided()))
        self.assertLessEqual(bound, code_path.PAGE)

    def test_the_page_hands_each_stretch_s_ends_and_a_far_range_s_settings_as_text(self):
        # A price from 1,000,000 to 1,000,100 EUR, where the page's six digits step by 10 EUR. By hand the price holds up to
        # 1,000,077.78: six digits would write SciPy's end 1,000,080, past the bar at 1,000,078.57, which fails.
        from formalgen.solvers import scipy as code_path
        model = dict(quantities=dict(price=dict(low=1000000, high=1000100, best=1000010, unit="EUR", choice=True)), result="r",
                     formula="(price - 1000000) / 10", claim=["<=", 7.77777])
        shows = evidence(model)["details"]["shows"]
        (low, high), = shows["holds_at"]["price"]
        self.assertEqual(low, "1000000.0")
        self.assertTrue(1000077.7 < float(high) < 1000077.78, high)
        self.assertEqual(shows["holds_said"]["price"], ["up to 1,000,077 EUR"])
        self.assertEqual((shows["reach"]["price"][11][0], shows["meets"]["price"][11]), ("1000078.57143", False))
        # Six digits keep a range near 0 as it is, and the page its settings as numbers; an end they cannot write, or a
        # range a thousand times as far from 0 as it is wide, goes as text.
        self.assertEqual([code_path._cut(*ends) for ends in ((0, 1), (75, 110), (2020, 2030), (2020, 2021.0), (1000000, 1000100), (0.1234564, 0.9))],
                         [False, False, False, True, True, True])
        self.assertIsInstance(evidence(TROUGH)["details"]["shows"]["reach"]["a"][1][0], float)

    def test_a_plan_far_from_0_has_its_settings_and_its_stretch_ends_as_text_within_its_bound(self):
        from formalgen.solvers import scipy as code_path
        model = dict(quantities={f"u{j}": dict(low=0, high=1, best=0.5) for j in range(2)}, result="load", formula="u0 + u1", claim=["<=", 2.53])
        code = ("def plan(x0, x1, kind):\n    return (x0 - 1000000.0) * 0.1 + (x1 - 1000000.0) * 0.11 + (1 if kind == \"b\" else 0) + u0 + u1\n"
                "load = plan(x0=1000000.0, x1=1000000.0, kind=\"a\")")
        spec = dict(code=code, decide={x: dict(low=1000000.0, high=1000010.0) for x in ("x0", "x1")} | dict(kind=dict(options=["a", "b"])))
        shows = evidence(model, scipy=spec)["details"]["shows"]
        # By hand: with kind a and the unknowns at their worst, x0 holds up to 1,000,005.3 and x1 up to 1,000,004.818.
        self.assertEqual((shows["holds"], set(shows["holds_at"])), ({"kind": ["a"]}, {"x0", "x1", "u0", "u1"}))
        for name, edge in (("x0", 1000005.3), ("x1", 1000000 + 0.53 / 0.11)):
            (low, high), = shows["holds_at"][name]
            self.assertTrue((low, shows["decide"][name]["low"], shows["decide"][name]["high"]) == ("1000000.0", "1000000.0", "1000010.0"), name)
            self.assertTrue(edge - 0.011 < float(high) <= edge, (name, high))
            self.assertTrue(all(isinstance(cell[0], str) for cell in shows["reach"][name]), name)
        # The words the form writes from those ends are the sentence's, to the tenth of a euro the range is written in.
        job = fuller_model._job("scipy", spec, Model(model).decided())
        self.assertEqual(code_path._held_scope(job, "x0", *held_ends(shows, "x0")[0]), "at every x0 SciPy tried up to 1,000,005.2")
        self.assertLessEqual(len(json.dumps(shows)), code_path._bound(Model(model).decided(), job)[0])

    def test_every_plan_named_keeps_as_written_what_it_is_said_to_keep(self):
        cases = [(contract(7321, 3), dict(units=dict(low=0, high=10000, unit="units"))),
                 (contract(7321, 3), dict(units=dict(low=0, high=10000, unit="units", whole=True))),
                 (contract(7321.5, 2.0), dict(units=dict(low=0, high=10000, unit="units"))),
                 (grant(300, 2500), dict(units=dict(low=0, high=10000, unit="units")))]
        for code, decide in cases:
            with self.subTest(code=code.splitlines()[1], whole=decide["units"].get("whole", False)):
                row = evidence(GRANT, scipy=dict(code=code, decide=decide))
                says = row["details"]["says"]
                named = re.search(r"the best plan (?:a search found )?is units ([\d.,]+), for profit ([\d.,]+) EUR", says)
                units, profit = named.groups()
                self.assertEqual(row["details"]["shows"]["plan"]["said"]["plan"]["units"], units)  # The page writes it as the words do.
                units = float(units.replace(",", ""))
                kept = re.search(r"abs\(units - ([\d.]+)\) <= ([\d.]+)", code)
                centre, half = (float(part) for part in kept.groups()) if kept else (units, 0)
                self.assertLessEqual(abs(units - centre), half)  # The plan as written keeps the contract.
                given = 0.2 * units + (2500 if not kept and units <= 300 else 0)  # By hand, with the price as expected.
                self.assertEqual(small_model.show(given, 4), profit)  # And gives what it is said to give, as expected.
                # Every setting named as one of those it tried keeps the contract too.
                for low, high in re.findall(r"tried from ([\d.,]+) to ([\d.,]+) gives", says) if kept else ():
                    for end in (low, high):
                        self.assertLessEqual(abs(float(end.replace(",", "")) - centre), half)

    def test_a_tiny_difference_is_shown_or_said_to_be_the_same(self):
        decide = dict(x=dict(low=0, high=10, unit="kg"))
        says = evidence(DIP, scipy=dict(code="def plan(x):\n    return 5 + 1e-6 * x\nscore = plan(x=3)", decide=decide))["details"]["says"]
        self.assertIn("the best plan is x 10 kg, for score 5.00001, against 5 for what you would do anyway, x 3 kg.", says)

    def test_a_plan_a_search_found_is_never_called_the_best_plan_alone(self):
        decide = dict(x=dict(low=0, high=10, unit="kg"))
        code = "def plan(x):\n    return 5 + (x - 3) ** 2 * 2 * max(0, u - 0.5)\nscore = plan(x=3)"
        says = evidence(DIP, scipy=dict(code=code, decide=decide))["details"]["says"]
        self.assertIn("the best plan a search found", says)
        self.assertNotRegex(says, r"[Tt]he best plan(?! a search found)")

    def test_where_the_best_plan_flips_nowhere_it_tried_it_says_so_of_the_settings_it_tried(self):
        # By hand, rail is the best plan only for u from 0.522 to 0.538, between the settings tried.
        model = dict(quantities=dict(u=dict(low=0, high=1, best=0.3)), result="score", formula="10 + 0 * u", claim=[">=", 9])
        code = ("def plan(way):\n    if way == \"road\":\n        return 10 + 0 * u\n    return 9 + 5 * max(0, 1 - 100 * abs(u - 0.53))\n"
                "score = plan(way=\"road\")")
        says = evidence(model, scipy=dict(code=code, decide=dict(way=dict(options=["road", "rail"]))))["details"]["says"]
        self.assertIn("At every setting SciPy tried across the range of every unknown, the best plan stays the same.", says)

    def test_the_freeze_cannot_be_got_round_with_a_method_or_a_type_kept_as_a_value(self):
        decide = dict(x=dict(low=0, high=10, unit="kg"))
        for code, words in (("kept = []\npush = kept.append\nlook = kept.copy\ndef plan(x):\n    push(1)\n    return 5 + 0 * x + sum(look()) + 0 * u\n"
                             "score = plan(x=3)", r"Line 2: call kept\.append\(\.\.\.\) where you name it"),
                            ("kept = list(range(1000))\ntake = kept.pop\ndef plan(x):\n    return 5 + 0 * x + 0 * u + take() * 0 + 1000 - len(kept)\n"
                             "score = plan(x=3)", r"Line 2: call kept\.pop\(\.\.\.\) where you name it"),
                            ("kept = [0]\ndef plan(x):\n    L = list\n    L.append(kept, 1)\n    return 5 + 0 * x + sum(kept) + 0 * u\nscore = plan(x=3)",
                             r"Line 3: call list\(\.\.\.\) where you name it")):
            with self.subTest(words):
                self.refused(words, FROZEN, dict(code=code, decide=decide))
        # Something the first plan would use up, made before the plan, fails with what to do instead.
        row = evidence(FROZEN, scipy=dict(code="g = (i for i in range(1000))\ndef plan(x):\n    return 5 + 0 * x + 0 * u + sum(g)\nscore = plan(x=3)",
                                          decide=decide))
        self.assertEqual(row["status"], "error")
        self.assertIn("g is made before the plan, and the first plan to read it would use it up for every plan after", row["details"]["error"])
        # A method called where it is named stays legal.
        code = "kept = [1, 2]\ndef plan(x):\n    k = kept.copy()\n    k.append(x)\n    return 5 + 0 * sum(k) + 0 * u\nscore = plan(x=3)"
        self.assertEqual(evidence(FROZEN, scipy=dict(code=code, decide=decide))["status"], "supported")

    def test_nothing_the_first_plan_would_use_up_hides_from_the_freeze(self):
        def take(*, g=(i for i in range(3))):
            return next(g)

        def make():
            g = (i for i in range(3))

            def kept():
                return next(g)
            return kept

        # Inside a set, as a dict's key, in a tuple in a set, as a default only named, or kept by a function made in another.
        for value, words in (({(i for i in range(3))}, "kept"), ({(i for i in range(3)): 1}, "kept"), ({(zip(range(3), range(3)),)}, "kept"),
                             (take, "a default of take"), (make(), "what kept keeps")):
            with self.subTest(words=words, kind=type(value).__name__):
                with self.assertRaises(_scipy_run._Spent) as raised:
                    _scipy_run._frozen(value, "kept")
                self.assertEqual(str(raised.exception), words)
        # As a run meets it: each plan would read the next number, so what they would do anyway would give 1,280 EUR, not 0.
        code = ("gens = {(i for i in range(100000))}\ndef plan(x):\n    total = 0\n    for g in gens:\n        for v in g:\n"
                "            total = total + v\n            break\n    return x + total + 0 * u\nprofit = plan(x=0)")
        row = evidence(PROFIT, scipy=dict(code=code, decide=dict(x=dict(low=0, high=10))))
        self.assertEqual(row["status"], "error")
        self.assertIn("gens is made before the plan, and the first plan to read it would use it up for every plan after", row["details"]["error"])

    def test_a_plan_that_keeps_every_need_weighs_less_than_one_that_breaks_one_however_far_its_result_goes(self):
        """The fourth review's: past about -1.2e31 a plan that kept the floor weighed more than one that broke it. By hand
        the plan gives -s (1 + x) from x 1 on, so the lowest x that keeps the floor is best, at every size of s."""
        model = dict(PROFIT, formula="0 * u - 1", claim=[">=", -1])
        for scale, low, anyway, words in (
                ("1e14 * 1e14 * 1e3", 0, 1, "what you would do anyway, x 1, is already the best plan a search found, for profit -2e+31 EUR"),
                ("1e14 ** 11", 0, 1, "what you would do anyway, x 1, is already the best plan a search found, for profit -2e+154 EUR"),
                ("1e14 ** 11", 3, 7, "the best plan a search found is x 3, for profit -4e+154 EUR, against -8e+154 EUR for what you would do anyway, x 7")):
            with self.subTest(scale=scale, low=low):
                code = f"def plan(x):\n    need(x >= 1, 'the floor')\n    return -{scale} * (1.0 + max(x, 1.0)) + 0 * u\nprofit = plan(x={anyway})"
                says = evidence(model, scipy=dict(code=code, decide=dict(x=dict(low=low, high=10))))["details"]["says"]
                self.assertIn(words, says)
                self.assertNotIn("keeps the floor", says)

    def test_a_view_of_a_dict_made_before_the_plan_is_frozen_with_the_dict(self):
        """A dict's values or items, made before the plan, read the dict they came from: frozen with it, so a plan that
        changes a list through them stops with words, and a plan that copies first gets one world."""
        model, decide = dict(PROFIT, formula="0 * u + 2", claim=["<=", 100]), dict(x=dict(low=0, high=10))
        grow = "    seen = 0\n    for v in vals:\n        v.append(1)\n        seen = seen + len(v)\n"
        for name, code in (("vals", "table = {'a': [0]}\nvals = table.values()\ndef plan(x):\n" + grow + "    return x + seen + 0 * u\n"),
                           ("pairs", "table = {'a': [0]}\npairs = table.items()\ndef plan(x):\n" + grow.replace("v in vals", "k, v in pairs")
                            + "    return x + seen + 0 * u\n"),
                           ("a default of grow", "table = {'a': [0]}\ndef grow(vals=table.values()):\n" + grow + "    return seen\n"
                                                 "def plan(x):\n    return x + grow() + 0 * u\n"),
                           ("what grow keeps", "def make():\n    table = {'a': [0]}\n    vals = table.values()\n    def grow():\n"
                                               + "".join("    " + line + "\n" for line in grow.splitlines()) + "        return seen\n    return grow\n"
                                               "grow = make()\ndef plan(x):\n    return x + grow() + 0 * u\n")):
            with self.subTest(name):
                row = evidence(model, scipy=dict(code=code + "profit = plan(x=0)", decide=decide))
                self.assertEqual(row["status"], "error")
                self.assertIn(f"plan changes {name}, which lies outside it. Make a copy inside", row["details"]["error"])
        # By hand, every plan copies [0] and adds 1, so each gives x + 2: what they would do anyway, x 0, gives 2 EUR.
        code = ("table = {'a': [0]}\nvals = table.values()\ndef plan(x):\n" + grow.replace("v in vals", "v in [list(w) for w in vals]")
                + "    return x + seen + 0 * u\nprofit = plan(x=0)")
        row = evidence(model, scipy=dict(code=code, decide=decide))
        self.assertEqual(row["status"], "supported")
        self.assertIn("what you would do anyway, x 0, is already the best plan, for profit 2 EUR", row["details"]["says"])

    def test_a_list_or_dict_that_holds_itself_is_frozen_and_too_deep_a_nest_is_said_plainly(self):
        decide = dict(x=dict(low=0, high=10))
        # By hand: the list holds 0 and itself, two items; the dict holds only itself.
        for code, items in (("store = [0]\nstore.append(store)\ndef plan(x):\n    return x + len(store) + 0 * u\n", 2),
                            ("table = {}\ntable['me'] = table\ndef plan(x):\n    return x + len(table) + 0 * u\n", 1)):
            with self.subTest(items=items):
                row = evidence(dict(PROFIT, formula=f"0 * u + {items}", claim=["<=", 100]), scipy=dict(code=code + "profit = plan(x=0)", decide=decide))
                self.assertEqual(row["status"], "supported")
                self.assertIn(f"what you would do anyway, x 0, is already the best plan, for profit {items} EUR", row["details"]["says"])
        code = "store = [0]\nfor i in range(5000):\n    store = [store]\ndef plan(x):\n    return x + len(store) + 0 * u\nprofit = plan(x=0)"
        error = evidence(dict(PROFIT, claim=["<=", 100]), scipy=dict(code=code, decide=decide))["details"]["error"]
        self.assertIn("store is made before the plan with lists, dicts or sets inside each other too deeply for SciPy to keep it the same "
                      "for every plan. Make it flatter", error)
        self.assertNotIn("RecursionError", error)


if __name__ == "__main__":
    unittest.main()
