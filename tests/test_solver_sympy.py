"""SymPy's rule for the claim's thread: trees the page can work out, turned every way, and scales that put every true case
on one straight line, found within bounds that are counts. The rules it returns for a few small models are kept in
tests/fixtures/thread_rules.json, which tests/thread.mjs draws. Write the fixture again with:
PYTHONPATH=. python tests/test_solver_sympy.py --write"""

import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from formalgen.small_model import Model, evaluate, label, sentence, tidy
from formalgen.solver_minimums import _tidied
from formalgen.solvers import _sympy_rule as R
from formalgen.solvers import sympy as S

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "thread_rules.json"

MODELS = {
    # Two quantities: the result on the right, the middle scale curved.
    "till": {"quantities": {"minutes_between_customers": {"low": 2, "high": 3, "unit": "minutes"},
                            "seconds_to_serve": {"low": 75, "high": 110, "unit": "seconds"}},
             "result": "average_wait", "unit": "minutes",
             "formula": "(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
             "while": ["seconds_to_serve/60 < minutes_between_customers"], "claim": ["<", 3]},
    # One quantity: two scales side by side, each result level with the value that gives it.
    "caffeine": {"quantities": {"half_life": {"low": 3, "high": 7, "unit": "hours"}}, "result": "caffeine_left_at_11pm",
                 "unit": "mg", "formula": "120*0.5**(8/half_life)", "claim": ["<", 40]},
    # A sum: the result in the middle.
    "bill": {"quantities": {"food": {"low": 20, "high": 60, "unit": "euros"}, "drinks": {"low": 5, "high": 30, "unit": "euros"}},
             "result": "total", "unit": "euros", "formula": "food + drinks", "claim": ["<=", 70]},
    # Squares, where a quantity comes back two ways and only one holds inside the range.
    "quarrel": {"quantities": {"cool": {"low": 0.1, "high": 0.9}, "answer": {"low": 0.1, "high": 0.9}}, "result": "margin",
                "formula": "cool**2 - answer**2", "claim": [">", 0]},
    # One quantity held at one value.
    "fall": {"quantities": {"height": {"low": 1, "high": 20, "unit": "m"}, "g": {"low": 9.81, "high": 9.81, "unit": "m/s2"}},
             "result": "speed", "unit": "m/s", "formula": "sqrt(2*g*height)", "claim": ["<", 15]},
    # Four quantities: the thread bends.
    "heat": {"quantities": {"heat_needed": {"low": 14, "high": 18, "unit": "MWh a year"},
                            "heat_per_unit_of_electricity": {"low": 2.8, "high": 3.8},
                            "electricity_price": {"low": 0.16, "high": 0.26, "unit": "euros per kWh"},
                            "gas_price": {"low": 0.08, "high": 0.12, "unit": "euros per kWh"}},
             "result": "extra_cost_of_heat_pump", "unit": "euros a year",
             "formula": "1000*heat_needed*(electricity_price/heat_per_unit_of_electricity - gas_price/0.9)", "claim": ["<", 0]},
    # Two quantities, one of which SymPy cannot turn: no chart, so the thread bends.
    "loan": {"quantities": {"rate": {"low": 0.02, "high": 0.06}, "years": {"low": 10, "high": 30}}, "result": "monthly",
             "unit": "euros", "formula": "200000*(rate/12)/(1 - (1 + rate/12)**(-12*years))", "claim": ["<", 1200]},
    # One quantity that rises, then falls: no result is level with one value, so no chart.
    "hump": {"quantities": {"share_cooked": {"low": 0, "high": 1}}, "result": "taste", "formula": "share_cooked*(1 - share_cooked)",
             "claim": [">", 0.2]},
    # A square on a range around zero: a middle scale for it would fold, so no chart.
    "fold": {"quantities": {"x": {"low": -1, "high": 1}, "y": {"low": 0, "high": 2}}, "result": "r", "formula": "x**2 + y",
             "claim": ["<", 2]},
    # Four quantities whose highest result lies between the corners.
    "four": {"quantities": {name: {"low": 0, "high": 1} for name in "xyzv"}, "result": "r", "formula": "x*(1 - x) + y + z + v",
             "claim": ["<", 3.2]},
    # Past the power bound: the rule forward, and back for each quantity that occurs once. SymPy looks for no chart there,
    # so the thread bends.
    "savings": {"quantities": {"rate": {"low": 0.01, "high": 0.08}, "start": {"low": 1000, "high": 5000, "unit": "euros"}},
                "result": "value", "unit": "euros", "formula": "start*(1 + rate)**30", "claim": ["<", 20000]},
    # Past the power bound, with the rate in it twice: the rule gives the payment only, so its knob stays still.
    "mortgage": {"quantities": {"rate": {"low": 0.03, "high": 0.05}}, "result": "payment", "unit": "euros",
                 "formula": "240000*rate/12/(1 - (1 + rate/12)**-360)", "claim": ["<", 1200]},
}


def _points(m, count=40, seed=7):
    """Worlds inside the ranges where the formula applies, with the result the small model gives there."""
    names = list(m.free)
    rows = [m.quantities[name] for name in names]
    grid = np.random.default_rng(seed).uniform([r["low"] for r in rows], [r["high"] for r in rows], (count, len(rows)))
    grid = np.concatenate([[[r["best"] for r in rows]], grid])
    values = {name: grid[:, i] for i, name in enumerate(names)} | {n: r["low"] for n, r in m.quantities.items() if n not in names}
    result = np.broadcast_to(m.at(values), len(grid))
    return [{name: float(grid[j, i]) for i, name in enumerate(names)} | {m.result: float(result[j])}
            for j in np.flatnonzero(np.isfinite(result))]


def case(name, spec, solver=True):
    import sympy as sp

    m = Model(spec)
    rule = R.rule(sp, m) if solver else None
    claim = dict(id=name, statement=sentence(m.statement), domain=m.domain, units=m.units)
    details = dict(says="A sentence.", **(dict(shows=dict(rule=_tidied(rule))) if rule else {}))
    return dict(claim=claim, model=spec, checks=[dict(solver="sympy" if solver else "z3", status="supported", details=details)])


def fixture():
    found = {name: case(name, spec) for name, spec in MODELS.items()}
    # The same claim without a rule: the thread ends at the last quantity.
    found["norule"] = case("norule", MODELS["till"], solver=False)
    return found


def written(cases):
    """The fixture as a file: one claim to a line, so that a change shows as the claims it changes."""
    return "{\n" + ",\n".join(f"{json.dumps(name)}: {json.dumps(one, sort_keys=True, separators=(',', ':'))}"
                               for name, one in sorted(cases.items())) + "\n}\n"


FORMS = ROOT / "tests" / "fixtures" / "sympy_checks.json"


def form_checks():
    """SymPy's evidence on a few models, for its form in node, with one pulled world each and what SymPy finds there: the
    value on each other scale that gives the claim's limit, worked out again by the solver with that world as the best guess."""
    import sympy as sp

    from formalgen.solvers import sympy as solver

    worked = json.loads((ROOT / "tests" / "fixtures" / "sympy_worked.json").read_text())
    # Grip drops out of the two seconds' rule altogether. The clock's t stands beside T, and each keeps its case.
    clock = {"quantities": {"t": {"low": 1, "high": 9, "unit": "s"}, "T": {"low": 290, "high": 300, "unit": "K"}}, "result": "r",
             "formula": "50*t + T/100", "claim": ["<", 300]}
    specs = {name: MODELS[name] for name in ("till", "caffeine", "heat", "loan")} | {
        name: worked[name]["model"] for name in ("two_seconds", "ice")} | {"clock": clock}
    found = {}
    for name, spec in specs.items():
        check = _evidence(spec, id=name)
        m = Model(spec).narrowed()
        top = check["details"]["shows"]["moves"][0]
        row = m.quantities[top]
        moved = round(row["low"] + 0.3 * (row["high"] - row["low"]), 6)
        there = json.loads(json.dumps(spec))
        there["quantities"][top]["best"] = moved
        m2 = Model(there).narrowed()
        tips = {other: [float(v) for v in solver._flips(sp, m2, other)[0]] for other in m2.free}
        found[name] = dict(check={key: check[key] for key in ("solver", "claim_id", "kind", "status", "details", "limitations")},
                           pulled=dict(world={top: moved}, tips=_tidied(tips), result=float(m2.at(m2.best()))))
    # Without a rule, the form still shows what SymPy found at the best guess, and has nothing for any other world.
    norule = json.loads(json.dumps(found["till"]))
    del norule["check"]["details"]["shows"]["rule"]
    found["norule"] = norule
    return json.loads(json.dumps(found))


def _close(a, b, width):
    return math.isfinite(a) and abs(a - b) <= 1e-9 * (abs(width) + abs(b))


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import sympy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("SymPy is not installed")
        cls.cases = fixture()

    def test_the_fixture_is_what_sympy_returns_now(self):
        # Exactly: what a rule holds is whole numbers, names and numbers rounded to six digits.
        self.assertEqual(written(self.cases), FIXTURE.read_text(),
                         "Write the fixture again: PYTHONPATH=. python tests/test_solver_sympy.py --write")

    def test_the_same_model_gives_the_same_rule_byte_for_byte(self):
        script = ("import json, sys, sympy as sp; sys.path.insert(0, 'tests'); from test_solver_sympy import MODELS; "
                  "from formalgen.small_model import Model; from formalgen.solvers._sympy_rule import rule; "
                  "print(json.dumps({n: rule(sp, Model(s)) for n, s in MODELS.items()}, sort_keys=True))")
        runs = {subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
                               env=os.environ | {"PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")}
        here = json.dumps({n: c["checks"][0]["details"]["shows"]["rule"] for n, c in self.cases.items() if n in MODELS
                           and "shows" in c["checks"][0]["details"]}, sort_keys=True)
        self.assertEqual(len(runs), 1, "A fresh process with another hash seed gives another rule")
        self.assertEqual(json.loads(runs.pop()), json.loads(here))

    def rules(self):
        for name, one in self.cases.items():
            shows = one["checks"][0]["details"].get("shows")
            if shows:
                m = Model(one["model"])
                yield name, m, shows["rule"], _points(m)

    def test_every_tree_agrees_with_the_small_model(self):
        for name, m, rule, points in self.rules():
            with self.subTest(name):
                self.assertEqual(rule["result"], m.result)
                values = rule.get("fixed", {})
                for point in points:
                    self.assertTrue(_close(R.work(rule["gives"][m.result][0], values | point), point[m.result], m.scale),
                                    (point, R.work(rule["gives"][m.result][0], values | point)))

    def test_each_quantity_comes_back_turned_and_turned_back(self):
        for name, m, rule, points in self.rules():
            for q in rule["names"]:
                if q not in rule["gives"]:
                    continue
                width = m.quantities[q]["high"] - m.quantities[q]["low"]
                with self.subTest(name=name, quantity=q):
                    worst = 0.0
                    for point in points:
                        back = [R.work(tree, rule.get("fixed", {}) | point) for tree in rule["gives"][q]]
                        best = min((abs(v - point[q]) for v in back if math.isfinite(v)), default=math.inf)
                        worst = max(worst, best / max(1.0, abs(point[q]), width))
                    self.assertLess(worst, 1e-12)

    def test_the_scales_put_every_true_case_on_one_straight_line(self):
        import sympy as sp

        found = 0
        for name, m, rule, points in self.rules():
            if "scales" not in rule:
                continue
            found += 1
            with self.subTest(name):
                order, scales = rule["order"], rule["scales"]
                self.assertEqual(sorted(order), sorted([*rule["names"], m.result]))
                # Written out exactly, from the trees the page reads, the three points of a true case are in line.
                syms = {n: sp.Symbol(n, positive=m.quantities[n]["low"] > 0, real=True) for n in rule["names"]}
                fixed = {n: sp.Rational(repr(v)) for n, v in rule.get("fixed", {}).items()}
                formula = R._expression(sp, rule["gives"][m.result][0], syms | fixed)
                rows = [[R._expression(sp, part, syms | fixed | {m.result: formula}) for part in scales[n]] for n in order]
                if len(order) == 3:
                    self.assertEqual(sp.simplify(sp.Matrix([[*row, 1] for row in rows]).det()), 0)
                else:
                    self.assertEqual(sp.simplify(rows[0][1] - rows[1][1]), 0, "one quantity: every true case is level")
                # And in numbers, at every world.
                for point in points:
                    at = [(R.work(scales[n][0], point), R.work(scales[n][1], point)) for n in order]
                    if len(at) == 3:
                        (x0, y0), (x1, y1), (x2, y2) = at
                        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                        self.assertLess(abs(cross), 1e-9, (point, at))
                    else:
                        self.assertLess(abs(at[0][1] - at[1][1]), 1e-9)
        self.assertGreaterEqual(found, 4)

    def test_the_rule_stays_in_the_form_the_page_reads(self):
        for name, m, rule, points in self.rules():
            with self.subTest(name):
                trees = [t for ways in rule["gives"].values() for t in ways] + [t for pair in rule.get("scales", {}).values() for t in pair]
                trees += [t for left, _, right in rule.get("while", []) for t in (left, right)]
                for tree in trees:
                    self.assertLessEqual(R.size(tree), R.NODES)
                    self.assertTrue(all(abs(n) <= R.SAFE for n in _numbers(tree)))
                lo, hi = rule["reach"]
                results = [p[m.result] for p in points]
                self.assertTrue(lo <= min(results) and max(results) <= hi, (rule["reach"], min(results), max(results)))
                self.assertLess(len(json.dumps(rule)), S.RULE_BYTES)
                # Every number that is not whole is rounded to six digits, so that every computer writes the same bytes.
                self.assertTrue(all(value == tidy(value) for value in _floats(rule)), list(_floats(rule)))

    def test_reach_holds_the_lowest_and_highest_result_even_between_the_corners(self):
        rule = self.cases["four"]["checks"][0]["details"]["shows"]["rule"]
        self.assertEqual(rule["reach"], [0.0, 3.25])

    def test_reach_finds_an_end_at_a_kink_between_the_grid_points(self):
        import sympy as sp

        # The lowest result, 0, is where every quantity is 0.123, between the points of every grid.
        for count in (2, 3, 4, 6):
            with self.subTest(count):
                qs = "abcdef"[:count]
                spec = {"quantities": {q: {"low": 0, "high": 1} for q in qs}, "result": "r",
                        "formula": " + ".join(f"abs({q} - 0.123)" for q in qs), "claim": ["<", 0.01]}
                found = R.rule(sp, Model(spec))
                self.assertEqual(found["reach"][0], 0.0)
        # Five quantities: from -1 + cos(3) - 1 to 1 + 1 - cos(3), each reached within the rounding.
        wave = {"quantities": {q: {"low": 0, "high": 3} for q in "abcde"}, "result": "r",
                "formula": "sin(a)*cos(b) + sin(c) - cos(d)*e/3", "claim": ["<", 1]}
        low, high = R.rule(sp, Model(wave))["reach"]
        self.assertTrue(low <= math.cos(3) - 1 < low + 1e-4 and high - 1e-4 < 2 - math.cos(3) <= high, (low, high))

    def test_a_way_back_that_holds_only_near_a_corner_is_kept(self):
        import sympy as sp

        # x comes back as 0.993 plus or minus the rest. The plus way holds only for x above 0.993, which no draw reaches.
        spec = {"quantities": {"y": {"low": 0, "high": 1, "best": 0.5}, "x": {"low": 0, "high": 1, "best": 0.5}}, "result": "r",
                "formula": "y + abs(x - 0.993)", "claim": ["<", 1.2]}
        ways = R.rule(sp, Model(spec))["gives"]["x"]
        self.assertEqual(len(ways), 2)
        self.assertIn(0.997, [round(R.work(way, {"y": 0.5, "r": 0.504}), 9) for way in ways])

    def test_a_way_that_holds_only_at_corners_where_another_root_gives_the_same_value_is_dropped(self):
        import sympy as sp

        # Both of b's ways hold only at a = b = 0, where they meet. No b in its range changes r, so the result's knob stays
        # still, where before a pull of it sent b to an end that gives the same r.
        power = {"quantities": {q: {"low": 0, "high": 0.01} for q in "ab"}, "result": "r", "formula": "(a + b)**1200 + a",
                 "claim": ["<", 5]}
        self.assertEqual(sorted(R.rule(sp, Model(power))["gives"]), ["r"])
        # acos(1) is 0 either way: b's and d's second ways held only at corners where their cosine is 1, so whether they
        # were kept hung on the computer's last bits.
        wave = {"quantities": {q: {"low": 0, "high": 3} for q in "abcde"}, "result": "r", "claim": ["<", 1],
                "formula": "sin(a)*cos(b) + sin(c) - cos(d)*e/3"}
        found = R.rule(sp, Model(wave))["gives"]
        self.assertEqual({q: len(ways) for q, ways in found.items()}, {"r": 1, "a": 2, "b": 1, "c": 2, "d": 1, "e": 1})

    def test_every_quantity_gets_the_way_that_holds_at_the_best_guess_before_any_second_way(self):
        import sympy as sp

        # Twelve quantities, two ways each, and room for 23 trees: each keeps first the way that holds at the best guess.
        names = [f"q{i:02}" for i in range(12)]
        formula = " + ".join([f"0.3*({q} - 0.4)**2" for q in names] + [f"0.2*{a}*{b}" for a, b in zip(names, names[1:] + names[:1])])
        m = Model({"quantities": {q: {"low": 0, "high": 1} for q in names}, "result": "r", "formula": formula, "claim": ["<", 5]})
        found = R.rule(sp, m)
        best = {q: m.quantities[q]["best"] for q in names}
        best[m.result] = float(m.at(best))
        self.assertEqual([len(found["gives"][q]) for q in names], [2] * 11 + [1])
        for q in names:
            self.assertTrue(_close(R.work(found["gives"][q][0], best), best[q], 1.0), q)

    def test_a_middle_scale_never_comes_back_on_itself(self):
        for name, m, rule, _ in self.rules():
            if len(rule.get("order", [])) != 3:
                continue
            with self.subTest(name):
                middle = rule["order"][1]
                low, high = rule["reach"] if middle == m.result else (m.quantities[middle]["low"], m.quantities[middle]["high"])
                along = [[R.work(part, {middle: v}) for part in rule["scales"][middle]] for v in np.linspace(low, high, 101)]
                xs, ys = np.array(along).T
                self.assertTrue(R._strict(xs) or R._strict(ys), f"{middle} comes back on itself")
        self.assertNotIn("scales", self.cases["fold"]["checks"][0]["details"]["shows"]["rule"])

    def test_one_quantity_is_level_with_its_result_only_where_the_rule_turned_back_covers_its_range(self):
        hump = self.cases["hump"]["checks"][0]["details"]["shows"]["rule"]
        self.assertNotIn("scales", hump)
        self.assertEqual(len(hump["gives"]["share_cooked"]), 2, "each side of the top comes back its own way")
        self.assertIn("scales", self.cases["caffeine"]["checks"][0]["details"]["shows"]["rule"])

    def test_no_rule_where_sympy_cannot_write_one(self):
        import sympy as sp

        everything_held = {"quantities": {"a": {"low": 2, "high": 2}}, "result": "r", "formula": "a + 1", "claim": ["<", 5]}
        self.assertIsNone(R.rule(sp, Model(everything_held)))
        floor = {"quantities": {"a": {"low": 1, "high": 9}, "b": {"low": 1, "high": 9}}, "result": "r", "formula": "floor(a) + b",
                 "claim": ["<", 5]}
        found = R.rule(sp, Model(floor))
        self.assertTrue(found is None or "floor" in json.dumps(found["gives"]["r"]))

    def test_the_evidence_carries_the_rule_and_says_the_same(self):
        from formalgen.milfoil import Claim, Stage, evaluate

        claim = Claim(id="till", statement="Average wait is below 3 minutes.", parameters=dict(model=MODELS["till"]))
        (evidence,) = evaluate(claim, [Stage(("sympy",))])["evidence"]
        self.assertEqual(evidence["details"]["shows"]["rule"], self.cases["till"]["checks"][0]["details"]["shows"]["rule"])
        self.assertTrue(evidence["details"]["says"].startswith("average_wait = "))


class Bounds(unittest.TestCase):
    """SymPy's work on a rule stops at counts, never at the clock: past a bound, the rule forward only, or a quantity
    without a way back. So a valid claim never hangs the check, and the same claim always gives the same bytes."""

    @classmethod
    def setUpClass(cls):
        try:
            import sympy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("SymPy is not installed")

    # Valid small models on which SymPy's rule work once ran for minutes, or made details.shows too big to send.
    PAST = {
        "a power of a sum": {"quantities": {q: {"low": 0, "high": 0.01} for q in "ab"}, "result": "r",
                             "formula": "(a + b)**1200 + a", "claim": ["<", 5]},
        "a power of a longer sum": {"quantities": {q: {"low": 0, "high": 0.01} for q in "abcd"}, "result": "r",
                                    "formula": "(a + b + c + d)**1200 + a", "claim": ["<", 5]},
        "a loan paid monthly": {"quantities": {"rate": {"low": 0.03, "high": 0.05}}, "result": "payment",
                                "formula": "240000*rate/12/(1 - (1 + rate/12)**-360)", "claim": ["<", 1200]},
        "four abs around each quantity": {"quantities": {f"q{i}": {"low": -1, "high": 1} for i in range(12)}, "result": "r",
                                          "formula": " + ".join(f"abs(abs(abs(abs(q{i}) - 0.5) - 0.25) - 0.125)" for i in range(12)),
                                          "claim": ["<", 5]},
        "five abs and long names": {"quantities": {f"q{i}_{'x' * 26}": {"low": -1, "high": 1} for i in range(8)}, "result": "r",
                                    "formula": " + ".join(f"abs(abs(abs(abs(abs(q{i}_{'x' * 26}) - 0.5) - 0.25) - 0.125) - 0.0625)"
                                                          for i in range(8)), "claim": ["<", 5]},
        "many parts": {"quantities": {q: {"low": 1, "high": 2} for q in "ab"}, "result": "r",
                       "formula": " + ".join(f"{k}*a*b" for k in range(1, 61)), "claim": ["<", 5]},
    }

    def symbolic(self):
        """SymPy's steps that multiply out, cancel, simplify or solve, each made to fail the test if it is taken."""
        import sympy as sp

        def taken(name):
            def fail(*args, **kwargs):
                raise AssertionError(f"sp.{name} was called")
            return fail
        return [patch.object(sp, name, taken(name)) for name in ("expand", "cancel", "together", "simplify", "solve", "factor", "Poly")]

    def test_a_formula_past_a_bound_gets_its_rule_forward_only_before_any_symbolic_step(self):
        import sympy as sp

        for name, spec in self.PAST.items():
            with self.subTest(name):
                m = Model(spec)
                steps = self.symbolic()
                for step in steps:
                    step.start()
                try:
                    found = R.rule(sp, m)
                finally:
                    for step in steps:
                        step.stop()
                self.assertLessEqual(set(found), {"result", "names", "gives", "reach", "fixed", "while", "occasions"})
                for point in _points(m, 50):
                    self.assertTrue(_close(R.work(found["gives"][m.result][0], point), point[m.result], abs(m.scale) or 1.0))
                # Past the parts or the layers, no quantity is turned. A power is undone where a quantity occurs once.
                self.assertTrue(set(found["gives"]) == {m.result} or name.startswith("a power"), found["gives"].keys())

    def test_a_loan_or_savings_still_draws_its_thread_with_the_limit(self):
        import sympy as sp

        loan = Model(self.PAST["a loan paid monthly"])
        savings = Model({"quantities": {"rate": {"low": 0.01, "high": 0.08}, "start": {"low": 1000, "high": 5000}}, "result": "value",
                         "formula": "start*(1 + rate)**30", "claim": ["<", 20000]})
        for m in (loan, savings):
            with self.subTest(m.result):
                found = R.rule(sp, m)
                self.assertTrue(found["reach"][0] <= m.limit <= found["reach"][1], found["reach"])
                self.assertNotIn("scales", found)
        # Each of the savings' quantities occurs once, so it is undone step by step, and comes back from the result.
        found = R.rule(sp, savings)
        self.assertEqual(sorted(found["gives"]), ["rate", "start", "value"])
        point = {"rate": 0.05, "start": 2000, "value": 2000 * 1.05**30}
        self.assertAlmostEqual(R.work(found["gives"]["rate"][0], point), 0.05, places=12)
        self.assertAlmostEqual(R.work(found["gives"]["start"][0], point), 2000, places=6)

    def test_the_check_still_says_what_sympy_found(self):
        from formalgen.milfoil import Claim, Stage, evaluate

        for name in ("a power of a sum", "five abs and long names"):
            with self.subTest(name):
                claim = Claim(id="past", statement="r is below 5.", parameters=dict(model=self.PAST[name]))
                (evidence,) = evaluate(claim, [Stage(("sympy",))])["evidence"]
                self.assertEqual(evidence["status"], "supported")
                self.assertIn("At your best guess, r is", evidence["details"]["says"])
                self.assertNotIn("scales", evidence["details"]["shows"]["rule"])

    def test_turning_reads_the_degree_from_the_tree_before_multiplying_out(self):
        import sympy as sp

        a, b, c, d, e, f, g, w = sp.symbols("a b c d e f g w", positive=True)
        expand = sp.expand
        with patch.object(sp, "expand", side_effect=AssertionError("multiplied out")):
            self.assertEqual(R.solved(sp, (a + b)**40 + a, a, w), [])
            self.assertEqual(R.solved(sp, a**3 + a, a, w), [])
            # Squared at most, but too many terms once multiplied out.
            self.assertEqual(R.solved(sp, a**2 + a * (b + c + d + e + f + g)**12, a, w), [])
        with patch.object(sp, "expand", side_effect=expand) as multiplied:
            ways = R.solved(sp, a**2 + a * b, a, w)
            self.assertEqual(multiplied.call_count, 1)
        # a**2 + 1.5*a = 4, by the formula for a square.
        found = sorted(float(way.subs({b: sp.Rational(3, 2), w: sp.Integer(4)})) for way in ways)
        for got, want in zip(found, [(-1.5 - math.sqrt(1.5**2 + 16)) / 2, (-1.5 + math.sqrt(1.5**2 + 16)) / 2]):
            self.assertAlmostEqual(got, want, places=12)

    def test_sympy_never_multiplies_out_more_terms_than_one_tree_can_write(self):
        import sympy as sp

        spec = {"quantities": {q: {"low": 0, "high": 1} for q in "abcdefghijkl"}, "result": "r", "claim": ["<", 5000],
                "formula": "(a+b+c+d)**2*(e+f+g+h)**2*(i+j+k)**2 + a*b*c*d*e*f*g*h*i*j*k + l"}
        steps = [patch.object(sp, name, side_effect=AssertionError(f"sp.{name} was called")) for name in ("expand", "together", "Poly")]
        for step in steps:
            step.start()
        try:
            found = R.rule(sp, Model(spec))
        finally:
            for step in steps:
                step.stop()
        # Only l, which occurs once, comes back. Any other quantity's root would be past NODES once written.
        self.assertEqual(sorted(found["gives"]), ["l", "r"])
        self.assertEqual(R.TERMS, R.NODES // 2)

    def test_sympy_counts_the_terms_it_would_multiply_out_inside_a_function_too(self):
        import sympy as sp

        names = "abcdefghijk"
        sums = [" + ".join(n for n in names if n != skip) for skip in names[:10]]
        ten = sp.sympify(sums[0])
        # A sum of ten to the sixth has as many terms as there are ways to pick six of ten, repeats allowed: 5,005.
        self.assertEqual(R._terms(sp.sin(ten**6))[0], math.comb(15, 6))
        self.assertEqual(R._terms(sp.exp(1 / ten**6))[0], math.comb(15, 6))  # The bottom inside is multiplied out too.
        # Inside every bound, but multiplying out inside the sines took half a minute, and q got no way back anyway.
        spec = {"quantities": {q: {"low": 0, "high": 1} for q in "q" + names}, "result": "r", "claim": ["<", 30],
                "formula": "q**2 + q + " + " + ".join(f"sin(({s})**6)" for s in sums)}
        with patch.object(sp, "expand", side_effect=AssertionError("multiplied out")):
            found = R.rule(sp, Model(spec))
        self.assertEqual(sorted(found["gives"]), ["r"])

    def test_a_chart_with_a_log_is_shown_in_line_without_simplifying_the_log(self):
        import sympy as sp

        # Growth by the month: simplify wrote 600000000*log(rate/12 + 1) as log((rate/12 + 1)**600000000) and worked that
        # power out, for minutes. With the logs written out and each one unknown, the determinant cancels at once.
        growth = {"quantities": {"rate": {"low": 0.02, "high": 0.06}, "years": {"low": 5, "high": 15}}, "result": "grown",
                  "formula": "(1 + rate/12)**(12*years)", "claim": [">", 1.5]}
        simplify = sp.simplify

        def plain(e, *args, **kwargs):
            if e.has(sp.log):
                raise AssertionError("simplified a log")
            return simplify(e, *args, **kwargs)

        m = Model(growth)
        with patch.object(sp, "simplify", plain):
            found = _tidied(R.rule(sp, m))
        self.assertEqual(found["order"], ["years", "rate", "grown"])
        # Every true case is in line on the chart's three scales.
        for point in _points(m, 50):
            at = [[part if isinstance(part, (int, float)) else R.work(part, point) for part in found["scales"][name]] for name in found["order"]]
            (x0, y0), (x1, y1), (x2, y2) = at
            self.assertAlmostEqual(x0 * (y1 - y2) - y0 * (x1 - x2) + x1 * y2 - x2 * y1, 0, delta=1e-9)

    def test_a_quantity_has_at_most_four_ways_back(self):
        import sympy as sp

        q, w = sp.Symbol("q", real=True), sp.Symbol("w", real=True)
        self.assertEqual(len(R.solved(sp, sp.Abs(sp.Abs(q) - sp.Rational(1, 2)), q, w)), 4)
        self.assertEqual(R.solved(sp, sp.Abs(sp.Abs(sp.Abs(q) - sp.Rational(1, 2)) - sp.Rational(1, 4)), q, w), [])

    def test_sympy_cancels_and_simplifies_only_up_to_a_count(self):
        import sympy as sp

        x, y = sp.symbols("x y", positive=True)
        long = sum((x + k) / (y + k) for k in range(1, 40))
        self.assertGreater(sp.count_ops(long), R.OPERATIONS)
        self.assertIsNone(R._cancelled(sp, long))
        self.assertEqual(R._cancelled(sp, (x**2 - 1) / (x - 1)), x + 1)
        scales = {"u": (sp.Integer(0), x), "v": (long, y), "r": (sp.Integer(1), x + y)}
        with patch.object(sp, "simplify", side_effect=AssertionError("simplified")):
            self.assertFalse(R.in_line(sp, scales, ["u", "v", "r"], x, sp.Symbol("r")))

    def test_a_rule_keeps_to_its_budget_of_trees_and_parts(self):
        import sympy as sp

        # Every quantity comes back two ways, each of which holds somewhere: 25 trees, one more than a rule may have.
        names = [f"q{i}" for i in range(12)]
        spec = {"quantities": {q: {"low": -1, "high": 1} for q in names}, "result": "r", "formula": " + ".join(f"{q}**2" for q in names),
                "claim": ["<", 5]}
        found = R.rule(sp, Model(spec))
        trees = [tree for ways in found["gives"].values() for tree in ways]
        self.assertEqual(len(trees), R.TREES)
        self.assertLessEqual(sum(map(R.size, trees)), R.RULE_PARTS)
        self.assertEqual([len(found["gives"][q]) for q in names], [2] * 11 + [1])

    def test_a_rule_past_its_budget_in_bytes_loses_its_chart_and_turned_forms_then_itself(self):
        import sympy as sp

        m = Model(MODELS["till"])
        whole = R.rule(sp, m)
        forward = {key: value for key, value in whole.items() if key not in ("scales", "order")} | {
            "gives": {m.result: whole["gives"][m.result]}}
        with patch.object(S, "RULE_BYTES", len(json.dumps(whole)) - 1):
            self.assertEqual(S._thread_rule(sp, m), forward)
        with patch.object(S, "RULE_BYTES", len(json.dumps(forward)) - 1):
            self.assertIsNone(S._thread_rule(sp, m))

    def test_whatever_goes_wrong_in_the_rule_sympys_finding_stands(self):
        from formalgen.milfoil import Claim, Stage, evaluate

        claim = Claim(id="till", statement="Average wait is below 3 minutes.", parameters=dict(model=MODELS["till"]))
        (plain,) = evaluate(claim, [Stage(("sympy",))])["evidence"]
        with patch.object(S, "_rule", side_effect=RecursionError("deep")):
            (evidence,) = evaluate(claim, [Stage(("sympy",))])["evidence"]
        self.assertEqual((evidence["status"], evidence["details"]["says"]), (plain["status"], plain["details"]["says"]))
        self.assertEqual(evidence["details"]["shows"], {k: v for k, v in plain["details"]["shows"].items() if k != "rule"})

    def test_a_rule_is_the_same_where_numpy_and_the_maths_library_differ_in_their_last_bit(self):
        # Linux and a Mac may differ in the last bit of exp or pow. Every number numpy or the maths library gives is moved one
        # bit up, then one bit down: the rule, as it enters the evidence, stays the same, byte for byte.
        import sympy as sp

        results, values = R._results, R._values

        def moved(direction):
            return (patch.object(R, "_results", lambda *args: np.nextafter(results(*args), direction)),
                    patch.object(R, "_values", lambda *args: None if (found := values(*args)) is None else np.nextafter(found, direction)))
        for name in ("quarrel", "till", "caffeine", "four"):
            m = Model(MODELS[name])
            plain = json.dumps(_tidied(R.rule(sp, m)))
            for direction in (np.inf, -np.inf):
                with self.subTest(name, direction=direction):
                    first, second = moved(direction)
                    with first, second:
                        self.assertEqual(json.dumps(_tidied(R.rule(sp, m))), plain)

    def test_the_last_bits_of_a_result_never_change_its_rounded_reach(self):
        # 0.81 - 0.01 is 0.8000000000000002 in floating point, and may be a bit either side of 0.8 on another computer.
        for value in (0.8, 0.8000000000000002, 0.7999999999999999):
            self.assertEqual(R._outward(value, 1.6, True), 0.8)
            self.assertEqual(R._outward(-value, 1.6, False), -0.8)
        # A result next to zero, zero on one computer and a speck on another, rounds with the width: to zero on both.
        for value in (0.0, 5e-324, -5e-324, 1e-17, -1e-17):
            self.assertEqual((R._outward(value, 3.25, False), R._outward(value, 3.25, True)), (0.0, 0.0))
        # Otherwise outward, to six digits of the value or the width, whichever is larger.
        self.assertEqual(R._outward(0.80000049, 1.6, True), 0.80001)
        self.assertEqual(R._outward(1234.5678, 1.6, False), 1234.56)
        self.assertEqual(R._outward(0.0012345, 3.25, False), 0.00123)


def _evidence(spec, code=None, id="claim"):
    """SymPy's evidence on one small model, with SymPy code beside it if given."""
    from formalgen import milfoil as solving
    from formalgen.milfoil import Claim, Stage, evaluate

    parameters = dict(model=spec) | (dict(fuller=dict(sympy=dict(code=code))) if code else {})
    with patch.object(solving, "FULLER", solving.CODE):
        (evidence,) = evaluate(Claim(id=id, statement="A claim.", parameters=parameters), [Stage(("sympy",))])["evidence"]
    return evidence


def _side(text, m):
    """Work an inequality SymPy wrote out, with the small model's own reading of formulas."""
    from formalgen.small_model import _NUMERIC, COMPARE, read_condition

    left, op, right = read_condition(text, m.quantities)
    return lambda values: COMPARE[op](evaluate(left, values, _NUMERIC), evaluate(right, values, _NUMERIC))


class Analysis(unittest.TestCase):
    """What SymPy brings back from the formula alone: what it comes down to, what drops out, where it tips, what one step
    more costs and what it takes as given."""

    @classmethod
    def setUpClass(cls):
        cls.found = {name: _evidence(spec, id=name) for name, spec in MODELS.items()}

    def test_what_it_comes_down_to_holds_exactly_where_the_claim_does(self):
        expected = {"till": "seconds_to_serve*(seconds_to_serve + 180) < 10800*minutes_between_customers",
                    "quarrel": "cool > answer", "heat": "10*gas_price*heat_per_unit_of_electricity > 9*electricity_price"}
        for name, text in expected.items():
            with self.subTest(name):
                details, m = self.found[name]["details"], Model(MODELS[name])
                self.assertEqual(details["comes_down_to"]["text"], text)
                self.assertIn(f"It comes down to {text}.", details["says"])
                holds = _side(text, m)
                for point in _points(m, 400, seed=11):
                    if abs(point[m.result] - m.limit) > 1e-6 * m.scale:
                        self.assertEqual(bool(holds(m.best() | point)), bool(m.holds(point[m.result])), point)
        self.assertNotIn("comes_down_to", self.found["bill"]["details"], "A sum would only say the claim again")
        self.assertIn("It comes down to half life at most 5.04743 hours.", self.found["caffeine"]["details"]["says"])

    def test_an_exponential_comes_down_to_what_it_did_whatever_its_digits(self):
        import sympy as sp

        # The third review's: an exponential whose exponent holds a number with a top past 12 is one unknown to every step,
        # so exp(-0.173*t) never became 1/exp(0.173*t), and 10 of 15 ordinary laws lost what they come down to: exp(-12*k)
        # kept it and exp(-13*k) did not. Such a part stays one unknown, for beside another exponential or in a fraction
        # SymPy takes exp(1.23457*t) as exp(t/100000) to the 123,457th, but one SymPy writes below the line is one over the
        # unknown for what stands below.
        def model(formula, quantities, claim):
            return {"quantities": quantities, "result": "left", "formula": formula, "claim": claim}
        dose = {"dose": {"low": 100, "high": 500, "unit": "mg"}, "t": {"low": 5, "high": 30, "unit": "hours"}}
        hourly = {"c0": {"low": 10, "high": 100}, "k": {"low": 0.01, "high": 0.3}}
        cases = {"5*exp(173*t/1000) > dose": model("dose*exp(-0.173*t)", dose, ["<", 5]),
                 "20*exp(0.0862*t) > dose": model("dose*exp(-0.0862*t)", dose | {"t": {"low": 10, "high": 60, "unit": "days"}}, ["<", 20]),
                 "20*exp(12*k) > c0": model("c0*exp(-12*k)", hourly, ["<", 20]),
                 "20*exp(13*k) > c0": model("c0*exp(-13*k)", hourly, ["<", 20]),
                 "exp(5000/T) < 5*A": model("A*exp(-5000/T)", {"A": {"low": 1e6, "high": 1e7, "best": 5e6},
                                                               "T": {"low": 280, "high": 320, "unit": "K"}}, [">", 0.2]),
                 "m0*exp(0.000120942*t) + n0*exp(0.086625*t) < 600*exp(0.0867459*t)":
                     model("n0*exp(-0.693*t/5730) + m0*exp(-0.693*t/8)", {"n0": {"low": 100, "high": 1000}, "m0": {"low": 0, "high": 100},
                                                                       "t": {"low": 1, "high": 100, "unit": "years"}}, ["<", 600]),
                 "n0 < 300*exp(0.000121*t)": model("n0*exp(-0.000121*t)", {"n0": {"low": 100, "high": 1000},
                                                                           "t": {"low": 1000, "high": 10000, "unit": "years"}}, ["<", 300]),
                 "300*2**(100*t/527) > n0": model("n0*0.5**(t/5.27)", {"n0": {"low": 100, "high": 1000},
                                                                       "t": {"low": 1, "high": 20, "unit": "years"}}, ["<", 300]),
                 "peak > 2*exp((x - 30)**2/50)": model("peak*exp(-(x - 30)**2/50)", {"peak": {"low": 1, "high": 10},
                                                                                   "x": {"low": 20, "high": 40, "unit": "cm"}}, [">", 2])}
        for text, spec in cases.items():
            with self.subTest(spec["formula"]):
                details, m = _evidence(spec)["details"], Model(spec)
                self.assertEqual(details.get("comes_down_to", {}).get("text"), text)
                self.assertIn(f"It comes down to {text}.", details["says"])
                holds = _side(text, m)
                for point in _points(m, 200, seed=11):
                    if abs(point[m.result] - m.limit) > 1e-6 * m.scale:
                        self.assertEqual(bool(holds(m.best() | point)), bool(m.holds(point[m.result])), point)
        t, dose = sp.symbols("t dose", positive=True)
        rate = sp.Rational(173, 1000) * t
        self.assertTrue(R.steep(sp, sp.exp(-rate)))
        self.assertEqual(sp.fraction(R.tamed(sp, dose * sp.exp(-rate) - 5, sp.together)), (dose - 5 * sp.exp(rate), sp.exp(rate)))

    def test_a_core_is_kept_as_short_as_it_was_where_its_parts_could_go_below_the_line(self):
        # The fourth review's: putting steep parts below the line found cores where there were none, but where there was
        # one it multiplied through by every steep exponential, with rates found nowhere in the claim. A logistic came down
        # to L*exp(173*t/1000 - 173*t0/1000) < 80*exp(173*t/1000 - 173*t0/1000) + 80, and two rates to
        # dose*exp(0.0862*t) + 50*exp(487*t/625) > dose*exp(693*t/1000), where 0.7792 is the two added. The core is also
        # worked out with each steep part as it stands, and the shorter of the two is kept.
        days = {"t": {"low": 0, "high": 100, "unit": "days"}, "t0": {"low": 40, "high": 60, "unit": "days"}}
        cases = {"80*exp(173*t0/1000 - 173*t/1000) + 80 > L":
                     {"quantities": {"L": {"low": 50, "high": 150}} | days, "result": "share",
                      "formula": "L/(1 + exp(-0.173*(t - t0)))", "claim": ["<", 80]},
                 "dose*exp(-693*t/1000) + 50 > dose*exp(-0.0862*t)":
                     {"quantities": {"dose": {"low": 100, "high": 500, "unit": "mg"}, "t": {"low": 1, "high": 30, "unit": "hours"}},
                      "result": "c", "formula": "dose*(exp(-0.0862*t) - exp(-0.693*t))", "claim": ["<", 50]},
                 "b + exp(-0.0862*t) > a + exp(-173*t/1000)":
                     {"quantities": {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}, "t": {"low": 0, "high": 50}},
                      "result": "r", "formula": "(a + exp(-0.173*t))/(b + exp(-0.0862*t))", "claim": ["<", 1]}}
        for text, spec in cases.items():
            with self.subTest(spec["formula"]):
                details, m = _evidence(spec)["details"], Model(spec)
                self.assertEqual(details.get("comes_down_to", {}).get("text"), text)
                self.assertIn(f"It comes down to {text}.", details["says"])
                holds = _side(text, m)
                for point in _points(m, 200, seed=11):
                    if abs(point[m.result] - m.limit) > 1e-6 * m.scale:
                        self.assertEqual(bool(holds(m.best() | point)), bool(m.holds(point[m.result])), point)

    def test_a_root_is_squared_away_where_that_says_it_more_plainly(self):
        # The blind test's stone: SymPy could keep the roots, but with both sides positive the squares keep their order.
        stone = {"quantities": {"drop_height": {"low": 18, "high": 22, "unit": "m"}, "gravity": {"low": 9.78, "high": 9.83, "unit": "m/s^2"}},
                 "result": "time_to_water", "unit": "s", "formula": "sqrt(2*drop_height/gravity)", "claim": ["<", 2]}
        details, m = _evidence(stone)["details"], Model(stone)
        self.assertEqual(details["comes_down_to"]["text"], "drop_height < 2*gravity")
        self.assertIn("It comes down to drop_height < 2*gravity.", details["says"])
        holds = _side(details["comes_down_to"]["text"], m)
        for point in _points(m, 400, seed=11):
            if abs(point[m.result] - m.limit) > 1e-6 * m.scale:
                self.assertEqual(bool(holds(m.best() | point)), bool(m.holds(point[m.result])), point)

    def test_what_drops_out_changes_how_big_never_whether(self):
        details, m = self.found["heat"]["details"], Model(MODELS["heat"])
        self.assertEqual(details["comes_down_to"]["drops"], ["heat_needed"])
        self.assertIn("Heat needed drops out: it changes how big extra cost of heat pump is, never whether it is below 0 euros a year.",
                      details["says"])
        rng = np.random.default_rng(5)
        for point in _points(m, 100, seed=3):
            sizes = m.at({**point, "heat_needed": rng.uniform(14, 18, 50)})
            self.assertEqual(len(set(map(bool, m.holds(sizes)))), 1)
            self.assertGreater(np.ptp(sizes), 0)

    def test_one_step_more_is_the_rule_worked_out_and_its_rate_is_the_derivative(self):
        for name, one in self.found.items():
            m, cost = Model(MODELS[name]), one["details"]["shows"]["cost"]
            for q, entry in cost.items():
                with self.subTest(name=name, quantity=q):
                    best = m.best()
                    self.assertAlmostEqual(entry["adds"], float(m.at({**best, q: best[q] + entry["step"]}) - m.at(best)), delta=1e-5 * m.scale)
                    if "per" not in entry:
                        continue
                    for point in _points(m, 20, seed=2):
                        h = 1e-6 * (m.quantities[q]["high"] - m.quantities[q]["low"])
                        slope = (float(m.at({**best, **point, q: point[q] + h})) - float(m.at({**best, **point, q: point[q] - h}))) / (2 * h)
                        self.assertAlmostEqual(R.work(entry["per"], best | point), slope, delta=1e-4 * (abs(slope) + m.scale / (h * 1e6)))
        self.assertIn("Seconds to serve moves it most, by 3.79 minutes across its range: one second more adds 0.0988 minutes.",
                      self.found["till"]["details"]["says"])

    def test_it_says_what_moves_it_most_even_where_one_step_has_no_change_to_give(self):
        # Two harvested models main described this way. One step of a or b leaves what the reported results allow, and a
        # step function does not move with one step at the best guess. Which quantity moves it most is still said.
        sums = {"claim": [">", 0], "data": [{"of": "y", "sd": 0.05, "values": [0.1]}], "formula": "a - b",
                "quantities": {"a": {"high": 1, "low": 0}, "b": {"high": 1, "low": 0}}, "result": "y"}
        floor = {"claim": ["<=", 2.5], "formula": "floor(3*a) - b", "quantities": {"a": {"high": 1, "low": 0}, "b": {"high": 1, "low": 0}},
                 "result": "y"}
        # A short name keeps its case, as main writes it.
        for spec, said in ((sums, "b moves it most, by 0.191 across its range."), (floor, "a moves it most, by 3 across its range.")):
            with self.subTest(said):
                details = _evidence(spec)["details"]
                self.assertIn(said, details["says"])
                self.assertEqual(details["shows"]["moves"][0], said[0])

    def test_it_names_the_numbers_it_takes_as_given_so_a_doubt_can_be_put_in(self):
        details, m = self.found["caffeine"]["details"], Model(MODELS["caffeine"])
        self.assertIn("It takes 120 and 8 as given.", details["says"])
        leans = details["shows"]["leans"]
        self.assertEqual(leans["held"], {"held_1": 120, "held_2": 8})
        for point in _points(m, 50):
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)
            # A doubt about the 120 mg in the cup: worked out again from what SymPy returned, without SymPy.
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"] | {"held_1": 200}), point[m.result] * 200 / 120, delta=1e-9)
        self.assertNotIn("leans", self.found["till"]["details"]["shows"], "A change of unit is no doubt")
        self.assertIn("It takes 0.9 as given.", self.found["heat"]["details"]["says"])

    def test_a_number_added_on_or_taken_off_is_an_amount_it_takes_as_given(self):
        # From harvested models: a tank's 12 L to start and a stall's 180 euros of rent look like a year's months and a
        # half turn's degrees, but an amount added on or taken off never changes a unit.
        tank = {"quantities": {"inflow": {"low": 3, "high": 4, "unit": "L/s"}}, "result": "volume", "unit": "L",
                "formula": "12 + 4*(inflow - 2)", "claim": ["<=", 19]}
        stall = {"quantities": {"people": {"low": 20, "high": 40}, "price": {"low": 8, "high": 12, "unit": "EUR"},
                                "clay": {"low": 3, "high": 5, "unit": "EUR"}}, "result": "profit", "unit": "EUR",
                 "formula": "people*(price - clay) - 180", "claim": [">", 0]}
        for spec, held in ((tank, {"held_1": 12, "held_2": 4}), (stall, {"held_1": 180})):
            with self.subTest(spec["formula"]):
                details, m = _evidence(spec)["details"], Model(spec)
                leans = details["shows"]["leans"]
                self.assertEqual(leans["held"], held)
                for point in _points(m, 20):
                    self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)
        self.assertIn("It takes 12 and 4 as given.", _evidence(tank)["details"]["says"])
        # A whole that something is taken from, or a number that changes a unit, is still no doubt.
        for formula in ("100 - share", "24 - sleep", "minutes/60 + 3.6*speed"):
            names = {"100 - share": ["share"], "24 - sleep": ["sleep"], "minutes/60 + 3.6*speed": ["minutes", "speed"]}[formula]
            spec = {"quantities": {name: {"low": 1, "high": 9} for name in names}, "result": "r", "formula": formula, "claim": ["<", 1e6]}
            with self.subTest(formula):
                self.assertNotIn("leans", _evidence(spec)["details"]["shows"])

    def test_a_doubt_about_one_number_changes_the_answer_only_where_that_number_stands(self):
        # From the review: a taxi's 4 to start and 4 a km were one name, so a doubt about the start moved the fare per km
        # too, and a club's 12 to join and 12 a month likewise. And each name was taken as positive, so a doubt across zero
        # wrote the abs of a gain as the gain times an abs. Each doubt, worked out again from what SymPy returned, is the
        # small model's answer on the formula with that one place changed, to the last digit.
        taxi = {"quantities": {"km": {"low": 1, "high": 20, "best": 8, "unit": "km"}}, "result": "fare", "unit": "euros",
                "formula": "4 + 4*km", "claim": ["<", 50]}
        club = {"quantities": {"fee": {"low": 5, "high": 15, "best": 10, "unit": "euros"}}, "result": "first_year", "unit": "euros",
                "formula": "12 + 12*fee", "claim": ["<", 150]}
        gain = {"quantities": {"x": {"low": -1, "high": 1, "best": 0.5}}, "result": "push", "formula": "abs(2.5*x) + 1.5",
                "claim": ["<", 2.5]}
        square = {"quantities": {"x": {"low": 1, "high": 4, "best": 2}}, "result": "r", "formula": "sqrt((1.7*x)**2) + 0.4",
                  "claim": ["<", 4]}
        three = {"quantities": {"a": {"low": 1, "high": 2}, "b": {"low": 1, "high": 2}}, "result": "r", "formula": "2.5*a - 2.5*b + 2.5",
                 "claim": [">", 0]}
        minus = {"quantities": {"a": {"low": 1, "high": 2}}, "result": "r", "formula": "-8*a + 2.5 - 8", "claim": ["<", 9]}
        cases = [(taxi, {"held_1": lambda d: f"{d} + 4*km", "held_2": lambda d: f"4 + {d}*km"}),
                 (club, {"held_1": lambda d: f"{d} + 12*fee"}),  # 12 a month is a year's months: no doubt.
                 (gain, {"held_1": lambda d: f"abs({d}*x) + 1.5", "held_2": lambda d: f"abs(2.5*x) + {d}"}),
                 (square, {"held_1": lambda d: f"sqrt(({d}*x)**2) + 0.4", "held_2": lambda d: f"sqrt((1.7*x)**2) + {d}"}),
                 (three, {"held_1": lambda d: f"{d}*a - 2.5*b + 2.5", "held_2": lambda d: f"2.5*a - {d}*b + 2.5",
                          "held_3": lambda d: f"2.5*a - 2.5*b + {d}"}),
                 (minus, {"held_1": lambda d: f"-{d}*a + 2.5 - 8", "held_2": lambda d: f"-8*a + {d} - 8", "held_3": lambda d: f"-8*a + 2.5 - {d}"})]
        for spec, edits in cases:
            details, m = _evidence(spec)["details"], Model(spec)
            leans, best = details["shows"]["leans"], m.best()
            self.assertEqual(sorted(leans["held"]), sorted(edits), spec["formula"])
            for name, edit in edits.items():
                value = leans["held"][name]
                for doubt in (value * 1.5, value + 2, 0.0, -value, -value - 1):
                    with self.subTest(spec["formula"], name=name, doubt=doubt):
                        again = Model({**spec, "formula": edit(doubt)})
                        self.assertEqual(R.work(leans["gives"], best | leans["held"] | {name: doubt}), float(again.at(best)))
        self.assertIn("It takes 4 as given, in two places.", _evidence(taxi)["details"]["says"])

    def test_every_number_it_takes_as_given_is_counted_and_a_power_by_its_number(self):
        # From the review: twelve numbers read as three and 3 more, for only six were counted. The 4 of T**4 gives the law
        # its shape; the 360 months a loan is paid over are a count, and a doubt about them stands.
        twelve = {"quantities": {q: {"low": 1, "high": 2} for q in "abcdefghijkl"}, "result": "r", "claim": ["<", 999],
                  "formula": " + ".join(f"{i + 1.5}*{q}" for i, q in enumerate("abcdefghijkl"))}
        details = _evidence(twelve)["details"]
        self.assertIn("It takes 1.5, 2.5, 3.5 and 9 more as given.", details["says"])
        self.assertEqual(list(details["shows"]["leans"]["held"].values()), [i + 1.5 for i in range(12)])
        flux = {"quantities": {"T": {"low": 290, "high": 300, "unit": "K"}}, "result": "flux", "formula": "5.67e-8*T**4 + 3.5",
                "claim": ["<", 1000]}
        self.assertEqual(_evidence(flux)["details"]["shows"]["leans"]["held"], {"held_1": 5.67e-08, "held_2": 3.5})
        mortgage = self.found["mortgage"]["details"]
        self.assertEqual(mortgage["shows"]["leans"]["held"], {"held_1": 240000, "held_2": 360})
        self.assertEqual(mortgage["shows"]["leans"]["powers"], ["held_2"])
        self.assertIn("It takes 240,000 as given, and the power 360.", mortgage["says"])
        m, leans = Model(MODELS["mortgage"]), mortgage["shows"]["leans"]
        for point in _points(m, 20):  # The power is -360: a doubt about it keeps its sign.
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"] | {"held_2": 300}),
                                   float(Model({**MODELS["mortgage"], "formula": MODELS["mortgage"]["formula"].replace("360", "300")}).at(point)),
                                   delta=1e-9 * m.scale)
        # From the second review: 5.67e-8*T**4 named no 4 while 459*(T/300)**4 did, and deposit*(1 + rate)**5 named its 5
        # while deposit*rate**5 did not. A power is judged by its number wherever it stands: a square, a cube, a fourth
        # power, a root, a cube root or 3/2 gives the law its shape; any other is a count.
        one = {"T": {"low": 280, "high": 320, "unit": "K"}}
        two = {"deposit": {"low": 100, "high": 1000}, "rate": {"low": 0.01, "high": 0.9}}
        for formula, quantities, held, says in (
                ("5.67e-8*T**4", one, {"held_1": 5.67e-08}, "It takes 5.67e-08 as given."),
                ("459*(T/300)**4", one, {"held_1": 459, "held_2": 300}, "It takes 459 and 300 as given."),
                ("T**2 + T**3 + sqrt(T) + T**(1/3) + T**1.5 + T**(-4) + (T - 1)**0.5", one, None, None),
                ("deposit*(1 + rate)**5", two, {"held_1": 5}, "It takes the power 5 as given."),
                ("deposit*rate**5", two, {"held_1": 5}, "It takes the power 5 as given."),
                ("deposit*rate**5*(1 + rate)**5 + 7.5*rate", two, {"held_1": 5, "held_2": 5, "held_3": 7.5},
                 "It takes 7.5 as given, and the power 5 in two places."),
                ("2.5*deposit*rate**12.5 + 2.5*rate**7", two, {"held_1": 2.5, "held_2": 12.5, "held_3": 2.5, "held_4": 7},
                 "It takes 2.5 as given, in two places, and the powers 12.5 and 7.")):
            spec = {"quantities": quantities, "result": "r", "formula": formula, "claim": ["<", 1e9]}
            with self.subTest(formula):
                details, m = _evidence(spec)["details"], Model(spec)
                if held is None:
                    self.assertNotIn("leans", details["shows"])
                    self.assertNotIn(" as given", details["says"])
                    continue
                leans = details["shows"]["leans"]
                self.assertEqual(leans["held"], held)
                self.assertEqual(leans["says"], says)
                self.assertIn(says, details["says"])
                for point in _points(m, 20):
                    self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)

    def test_a_fourth_root_two_thirds_and_three_quarters_give_shape_and_a_number_keeps_the_digits_that_tell_it(self):
        # The third review's: (watts/5.67e-8)**0.25 said "and the power 0.25" while T**4 takes no 4, and x**1.000001 said
        # "It takes the power 1 as given", rounded to six digits. A fourth root, two thirds and three quarters give the law
        # its shape, as a square does. A number the law takes as given keeps as many digits as it takes not to read as one
        # that gives the law its shape or changes a unit, as a power of 1 or a factor of 60 would.
        # The numbers in shows keep six digits, as every number in the evidence does; the sentence's come from the formula as
        # written, so they read the same on every computer too.
        watts = {"watts": {"low": 100, "high": 500, "unit": "W"}}
        one = {"T": {"low": 280, "high": 320, "unit": "K"}}
        for formula, quantities, held, says in (
                ("(watts/5.67e-8)**0.25", watts, 1, "It takes 5.67e-08 as given."),
                ("3.4*T**0.75", one, 1, "It takes 3.4 as given."),
                ("T**(2/3)/0.03", one, 1, "It takes 0.03 as given."),
                ("T**(-0.25) + T**(-3/4) + T**(2/3) + T**4", one, 0, None),
                ("T**1.000001", one, 1, "It takes the power 1.000001 as given."),
                ("60.0000001*T + T**1.0000002", one, 2, "It takes 60.0000001 as given, and the power 1.0000002."),
                ("1.2345678*T", one, 1, "It takes 1.23457 as given.")):
            spec = {"quantities": quantities, "result": "r", "formula": formula, "claim": ["<", 1e9]}
            with self.subTest(formula):
                details = _evidence(spec)["details"]
                if not held:
                    self.assertNotIn("leans", details["shows"])
                    self.assertNotIn(" as given", details["says"])
                    continue
                self.assertEqual(len(details["shows"]["leans"]["held"]), held)
                self.assertEqual(details["shows"]["leans"]["says"], says)
                self.assertIn(says, details["says"])

    def test_equal_numbers_are_named_once_with_the_places_they_stand_in(self):
        # From the second review: "5, 5 and 5" told a reader nothing. Each place keeps its own name, so a doubt about one
        # changes the law only there, but the words name each number once, the most used first, and "and N more" counts
        # numbers, not places.
        three = {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}, "c": {"low": 0, "high": 1}}
        for formula, says in (("5*a + 5*b + 5*c", "It takes 5 as given, in three places."),
                              ("1.75e-5*a + 1.75e-5*b + 1.75e-5*c + 4*a*b + 10*c + 10*a + 2.5*b + 6.5*c",
                               "It takes 1.75e-05 in three places, 10 in two, 4 and 2 more as given."),
                              ("2.5*a + 2.5*b + 3.5*c + 4.5*a*b + 5.5*b*c + 6.5*a*c", "It takes 2.5 in two places, 3.5, 4.5 and 2 more as given."),
                              ("4 + 4*a + 1.5*b*c", "It takes 4 in two places and 1.5 as given.")):
            spec = {"quantities": three, "result": "r", "formula": formula, "claim": ["<", 1e6]}
            with self.subTest(formula):
                details = _evidence(spec)["details"]
                self.assertIn(says, details["says"])
                self.assertEqual(details["shows"]["leans"]["says"], says)
                self.assertEqual(len(details["shows"]["leans"]["held"]), len(S._numbers(Model(spec).formula, [])))
        self.assertEqual(S._taken({f"held_{i}": 5.0 for i in range(1, 14)}), "It takes 5 as given, in 13 places.")
        self.assertEqual(S._taken({"held_1": 240000.0, "held_2": 360.0, "held_3": 360.0}, ["held_2", "held_3"]),
                         "It takes 240,000 as given, and the power 360 in two places.")
        self.assertEqual(S._taken({"held_1": 30.0}, ["held_1"]), "It takes the power 30 as given.")
        self.assertEqual(S._taken({"held_1": 7.0, "held_2": 30.0, "held_3": 7.0}, ["held_1", "held_3"]),
                         "It takes 30 as given, and the power 7 in two places.")

    def test_where_it_tips_is_said_true_at_every_value_of_the_digits_shown(self):
        import re
        from decimal import Decimal

        # From the review: parcels above 167 for a tip at 166.667, and half life below 5.05 hours where the claim already
        # fails at 5.048. Each tip is said at the value its digits show, on the side the words give, and the claim agrees
        # there, one step of the last digit inside and one step outside. Past the digits shown, the sentence still never
        # says the claim holds where it fails, unless the tip is a short number such as 5.
        worked = json.loads((ROOT / "tests" / "fixtures" / "sympy_worked.json").read_text())
        one = {"x": {"low": 1, "high": 9}}
        specs = {**MODELS, **{f"worked {name}": q["model"] for name, q in worked.items()},
                 "parcels": {"quantities": {"parcels": {"low": 90, "high": 260, "unit": "parcels a month"}}, "result": "extra_cost",
                             "unit": "euros a month", "formula": "600 - (250 + 2.10*parcels)", "claim": ["<", 0]},
                 "exactly five": {"quantities": one, "result": "r", "formula": "2*x", "claim": ["<", 10]},
                 "five or less": {"quantities": one, "result": "r", "formula": "2*x", "claim": ["<=", 10]},
                 "below zero": {"quantities": {"x": {"low": -5, "high": 5}}, "result": "r", "formula": "3*x + 7", "claim": ["<", 0]},
                 "millions": {"quantities": {"x": {"low": 1e6, "high": 9e6}}, "result": "r", "formula": "3*x", "claim": [">", 10000001]},
                 "millionths": {"quantities": {"x": {"low": 1e-6, "high": 9e-6}}, "result": "r", "formula": "3*x", "claim": [">", 1.0000001e-5]}}
        said = {}
        for name, spec in specs.items():
            says, m = _evidence(spec, id="tip")["details"]["says"], Model(spec).narrowed()
            found = re.search(r"It comes down to (.+?) (at most|below|at least|above) (-?[\d,]+(?:\.\d+)?(?:e[+-]?\d+)?)\b", says)
            if not found or len(m.free) != 1:
                continue
            (q,), words, value = m.free, found.group(2), Decimal(found.group(3).replace(",", ""))
            said[name] = found.group(0)
            step = Decimal(1).scaleb(value.as_tuple().exponent)
            inside, outside = (value - step, value + step) if words in ("at most", "below") else (value + step, value - step)
            with self.subTest(name, said=found.group(0)):
                self.assertEqual(found.group(1), label(q))
                holds = [bool(m.holds(m.at(m.best() | {q: float(v)}))) for v in (inside, value, outside)]
                self.assertEqual(holds, [True, words in ("at most", "at least"), False])
        self.assertEqual(said["parcels"], "It comes down to parcels at least 166.667")
        self.assertEqual(said["caffeine"], "It comes down to half life at most 5.04743")
        self.assertEqual(said["exactly five"], "It comes down to x below 5")
        self.assertEqual(said["five or less"], "It comes down to x at most 5")
        self.assertEqual(said["millions"], "It comes down to x at least 3,333,334")
        self.assertEqual(len(said), 10, said)

    def test_each_flip_is_named_once_with_one_number_that_the_small_model_bears_out(self):
        from decimal import Decimal

        # From the second review: caffeine came down to half life at most 5.04743 hours, and then the answer flipped at
        # 5.05 hours, where the claim already fails; x came down to at most 1,234,555 euros, and then flipped at 1,230,000,
        # where the claim still holds. Where what it comes down to names a quantity's one flip, the line of flips leaves it
        # out. Each flip the line names is said where the claim turns at the digits shown: one step of its last digit back
        # the claim holds and one step on it fails, and it holds at the value itself unless it turns exactly there.
        worked = json.loads((ROOT / "tests" / "fixtures" / "sympy_worked.json").read_text())
        wide = {"x": {"low": 1e6, "high": 2e6, "unit": "euros"}}
        specs = {**MODELS, **{f"worked {name}": q["model"] for name, q in worked.items()},
                 "wide": {"quantities": wide, "result": "cost", "unit": "euros", "formula": "1.00001*x", "claim": ["<", 1234567.891]},
                 "wide and one": {"quantities": wide | {"y": {"low": 0, "high": 1}}, "result": "cost", "unit": "euros",
                                  "formula": "1.00001*x + y", "claim": ["<", 1234567.891]},
                 "minutes": {"quantities": {"p": {"low": 1000, "high": 5000}, "r": {"low": 0.01, "high": 0.1}, "t": {"low": 1, "high": 30}},
                             "result": "balance", "formula": "p*(1 + r/12)**(12*t)", "claim": ["<", 10000]},
                 "exactly": {"quantities": {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}}, "result": "r", "formula": "5*a + 5*b",
                             "claim": ["<", 4.5]},
                 "five": {"quantities": {q: {"low": 0, "high": 1} for q in "abcde"}, "result": "r", "formula": "a + b + c + d + 1.5*e",
                          "claim": ["<", 2.6]}}
        lines = {}
        for name, spec in specs.items():
            details = _evidence(spec)["details"]
            says, m, told, flips = details["says"], Model(spec).narrowed(), details["shows"]["told"], details["flips"]
            self.assertEqual(sorted(told), sorted(flips), name)
            line = next((one for one in says.split(". ") if "answer flips at" in one), "")
            down = next((one for one in says.split(". ") if one.startswith("It comes down to")), "")
            for q, texts in told.items():
                row = m.quantities[q]
                width = row["high"] - row["low"]
                with self.subTest(name, quantity=q, told=texts):
                    if f" {label(q)} " not in f" {line.split('flips at ')[-1]} ":
                        # What it comes down to names this flip, and the line of flips leaves it out; or the line names
                        # four others and counts the rest.
                        self.assertTrue(" and along " in line or (len(texts), len(flips[q])) == (1, 1) and f" {texts[0]}" in down,
                                        (line, down))
                        if f" {texts[0]}" in down:
                            continue
                    else:
                        self.assertIn(f"{label(q)} {' or '.join(texts)}", line)
                    for text, place in zip(texts, flips[q]):
                        value = Decimal(text.replace(",", ""))
                        one = Decimal(1).scaleb(value.as_tuple().exponent)
                        holds = [bool(m.holds(m.at(m.best() | {q: float(v)}))) for v in (value - one, value, value + one)]
                        self.assertNotEqual(holds[0], holds[2], text)
                        self.assertTrue(holds[1] or abs(float(value) - place) <= 1e-8 * width, (text, place))
            lines[name] = line
        self.assertEqual(lines["caffeine"], "")
        self.assertEqual(lines["wide"], "")
        self.assertIn("It comes down to x at most 1,234,555 euros.", _evidence(specs["wide"])["details"]["says"])
        self.assertNotIn("No single quantity flips", _evidence(specs["wide"])["details"]["says"])
        self.assertEqual(lines["wide and one"], "Moving one quantity at a time, the answer flips at x 1,234,555 euros")
        self.assertIn("at p 4,271", lines["minutes"])  # Not 4,270, where the claim holds still.
        self.assertEqual(lines["exactly"], "Moving one quantity at a time, the answer flips at a 0.4, at b 0.4")
        # Past four quantities the line counts the rest, and the form still has each flip's number, worked out alike.
        self.assertEqual(lines["five"], "Moving one quantity at a time, the answer flips at e 0.4, at a 0.35, at b 0.35, at c 0.35 and along 1 more")
        self.assertEqual(_evidence(specs["five"])["details"]["shows"]["told"]["d"], ["0.35"])

    def test_what_it_comes_down_to_keeps_six_digits_and_a_lone_bound_on_the_side_where_the_claim_holds(self):
        # From the review: a horizon's 37.98 for 37.9846..., and ice's 8.057 for 8.0565...: four digits put the bound on
        # the wrong side for a product between them. Six digits, rounded toward where the claim holds, never do.
        horizon = {"quantities": {"lamp_height": {"low": 30, "high": 45, "unit": "metres"}, "bending_of_light": {"low": 1.0, "high": 1.3}},
                   "result": "distance_to_horizon", "unit": "km", "formula": "sqrt(2*6371*bending_of_light*lamp_height/1000)",
                   "claim": [">=", 22]}
        ice = json.loads((ROOT / "tests" / "fixtures" / "sympy_worked.json").read_text())["ice"]["model"]
        for spec, text, bound in ((horizon, "bending_of_light*lamp_height >= 37.9847", 22**2 * 1000 / (2 * 6371)),
                                  (ice, "days*degrees_below_freezing >= 8.05656", 0.1**2 * 917 * 334000 / (2 * 2.2 * 86400))):
            with self.subTest(text):
                core, m = _evidence(spec)["details"]["comes_down_to"], Model(spec)
                self.assertEqual(core["text"], text)
                written = float(text.split(" >= ")[1])
                self.assertTrue(0 < written - bound < 1e-4, (written, bound))
                holds = _side(text, m)
                for point in _points(m, 400, seed=11):
                    if abs(point[m.result] - m.limit) > 1e-6 * m.scale:
                        self.assertEqual(bool(holds(m.best() | point)), bool(m.holds(point[m.result])), point)

    def test_a_quantity_keeps_its_case_where_it_starts_a_sentence(self):
        # From the review: t, a time beside T, a temperature, read as T; and pH as PH.
        clock = {"quantities": {"t": {"low": 1, "high": 9, "unit": "s"}, "T": {"low": 290, "high": 300, "unit": "K"}}, "result": "r",
                 "formula": "50*t + T/100", "claim": ["<", 300]}
        acid = {"quantities": {"pH": {"low": 6, "high": 8}, "dose": {"low": 1, "high": 2, "unit": "mg"}}, "result": "risk",
                "formula": "3*pH + dose", "claim": ["<", 25]}
        self.assertIn("t moves it most, by 400 across its range: 1 s more adds 50.", _evidence(clock)["details"]["says"])
        self.assertIn("pH moves it most, by 6 across its range: a step of 1 in pH adds 3.", _evidence(acid)["details"]["says"])

    def test_what_it_said_before_still_holds(self):
        for name, one in self.found.items():
            with self.subTest(name):
                details, m = one["details"], Model(MODELS[name])
                self.assertEqual(one["status"], {"till": "inconclusive", "caffeine": "inconclusive", "bill": "inconclusive",
                                                 "quarrel": "counterexample", "fall": "inconclusive", "heat": "supported",
                                                 "loan": "counterexample", "hump": "inconclusive", "fold": "inconclusive",
                                                 "four": "supported", "savings": "inconclusive", "mortgage": "inconclusive"}[name])
                self.assertIn(f"At your best guess, {m.result.replace('_', ' ')} is ", details["says"])
                self.assertLess(len(json.dumps(details["shows"])), 64 << 10)


QUEUE = ('arrive = 1/minutes_between_customers\nserve = 60/seconds_to_serve\nbusy = arrive/serve\n'
         '"One till, customers at random, served at random."\naverage_wait = busy/(serve - arrive)')


class HeldByName(unittest.TestCase):
    def test_a_held_quantity_keeps_its_name_in_the_law(self):
        import sympy as sp

        spec = {"quantities": {"baked": {"low": 50, "high": 50}, "sold": {"low": 20, "high": 60}}, "result": "left_over",
                "formula": "baked - sold", "claim": [">", 0]}
        _, says, _, details = S._analysis(sp, Model(spec).narrowed())
        self.assertEqual((says[0], details["law"]), ("left_over = baked - sold.", "baked - sold"))


class OwnStart(unittest.TestCase):
    """SymPy code beside the model: SymPy works the law out from what the field knows, and the formula is the common check."""

    def test_the_law_it_works_out_stands_beside_the_formula(self):
        found = _evidence(MODELS["till"], QUEUE)
        says = found["details"]["says"]
        self.assertTrue(says.startswith("From the code, SymPy works out the law average_wait = "
                                        "seconds_to_serve**2/(60*(60*minutes_between_customers - seconds_to_serve))."), says)
        self.assertIn("The formula is the same law, written another way.", says)
        self.assertEqual(found["status"], _evidence(MODELS["till"])["status"])
        self.assertEqual(found["details"]["small"]["status"], found["status"])
        self.assertEqual(sorted(found["details"]["own"]["uses"]), ["minutes_between_customers", "seconds_to_serve"])
        self.assertIn("rule", found["details"]["shows"])
        self.assertEqual(found["limitations"][0], "The law follows from what the code writes down. It cannot show that the world works that way.")

    def test_what_it_takes_as_given_is_read_where_the_codes_numbers_stand_apart(self):
        # A desk turn: SymPy writes 12 + 4*(inflow - outflow) as 4*(inflow + 3 - outflow), and the 12 L the code starts
        # with goes into the 3. The shared formula, the same law, still shows both of the code's numbers.
        tank = {"quantities": {"inflow": {"low": 3, "high": 4, "unit": "L/s"}, "outflow": {"low": 1.8, "high": 2.2, "unit": "L/s"}},
                "result": "volume", "unit": "L", "formula": "12 + (inflow - outflow)*4", "claim": ["<=", 19]}
        code = ('V = Function("V")\nt = symbols("t", positive=True)\n'
                'filled = dsolve(Eq(V(t).diff(t), inflow - outflow), V(t), ics={V(0): 12})\nvolume = filled.rhs.subs(t, 4)')
        found = _evidence(tank, code)
        says, leans = found["details"]["says"], found["details"]["shows"]["leans"]
        self.assertIn("From the code, SymPy works out the law volume = 4*(inflow + 3 - outflow).", says)
        self.assertIn("It takes 12 and 4 as given. The formula is the same law, written another way.", says)
        self.assertEqual(says.count(" as given."), 1)
        self.assertEqual(leans["held"], {"held_1": 12, "held_2": 4})
        m = Model(tank)
        for point in _points(m, 20):
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)

    def test_a_unit_that_sympy_writes_as_added_on_is_not_taken_as_given(self):
        # The worked loan: SymPy writes 1 + rate/12 as (rate + 12)/12 and folds the 200,000 borrowed into 50000/3. Read in
        # its law, the 12 months of a year would look like an amount and the 200,000 would be lost.
        loan = {"quantities": {"rate": {"low": 0.02, "high": 0.06}, "years": {"low": 10, "high": 30}}, "result": "monthly",
                "unit": "euros", "formula": "200000*(rate/12)/(1 - (1 + rate/12)**(-12*years))", "claim": ["<", 1200]}
        code = ('k = symbols("k", integer=True, nonnegative=True)\np = symbols("p", positive=True)\nmonth = rate/12\n'
                'paid = summation(p*(1 + month)**k, (k, 0, 12*years - 1))\n'
                'monthly = solve(Eq(200000*(1 + month)**(12*years), paid), p)[0]')
        found = _evidence(loan, code)
        says, leans = found["details"]["says"], found["details"]["shows"]["leans"]
        self.assertIn("From the code, SymPy works out the law monthly = 50000*rate*(rate + 12)**(12*years)/", says)
        self.assertIn("It takes 200,000 as given. The formula is the same law, written another way.", says)
        self.assertEqual(says.count(" as given."), 1)
        self.assertEqual(leans["held"], {"held_1": 200000})
        m = Model(loan)
        for point in _points(m, 20):
            self.assertAlmostEqual(R.work(leans["gives"], point | leans["held"]), point[m.result], delta=1e-9 * m.scale)
        # Where the formula holds nothing fixed, a number SymPy writes as added on is not named either.
        growth = {"quantities": {"rate": {"low": 0.02, "high": 0.06}, "years": {"low": 5, "high": 15}}, "result": "grown",
                  "formula": "(1 + rate/12)**(12*years)", "claim": [">", 1.5]}
        found = _evidence(growth, "grown = (rate + 12)**(12*years)/12**(12*years)")
        self.assertIn("The formula is the same law, written another way.", found["details"]["says"])
        self.assertNotIn(" as given", found["details"]["says"])
        self.assertNotIn("leans", found["details"]["shows"])

    def test_a_formula_that_is_not_the_law_counts_as_undecided(self):
        wrong = dict(MODELS["till"], formula="2*(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)")
        found = _evidence(wrong, QUEUE)
        self.assertEqual(found["status"], "inconclusive")
        self.assertIn("The formula gives 4.96 minutes at your best guess, against 2.48 minutes from the law. The two disagree, "
                      "so this counts as undecided.", found["details"]["says"])
        self.assertTrue(found["details"]["compared"]["disagree"])

    def test_what_the_mechanism_has_and_the_law_does_not_drops_out(self):
        quarrel = {"quantities": {"cool_1": {"low": 0.1, "high": 0.9}, "cool_2": {"low": 0.1, "high": 0.9},
                                  "answer_1": {"low": 0.1, "high": 0.9}, "answer_2": {"low": 0.1, "high": 0.9}},
                   "result": "margin", "formula": "cool_1*cool_2 - answer_1*answer_2", "claim": [">", 0]}
        code = ('change = Matrix([-cool_1*anger_1 + answer_1*anger_2, answer_2*anger_1 - cool_2*anger_2])\n'
                'margin = change.jacobian([anger_1, anger_2]).det()')
        spec = dict(code=code, quantities={"anger_1": {"low": 0, "high": 10}, "anger_2": {"low": 0, "high": 10}})
        from formalgen import milfoil as solving
        from formalgen.milfoil import Claim, Stage, evaluate

        with patch.object(solving, "FULLER", solving.CODE):
            (found,) = evaluate(Claim(id="q", statement="x", parameters=dict(model=quarrel, fuller=dict(sympy=spec))),
                                [Stage(("sympy",))])["evidence"]
        says = found["details"]["says"]
        self.assertIn("Anger 1 and anger 2 drop out of it.", says)
        self.assertIn("It comes down to cool_1*cool_2 > answer_1*answer_2.", says)
        self.assertIn("The formula is the same law, written another way.", says)

    def test_a_root_of_a_number_stays_exact_unless_working_it_out_is_shorter(self):
        stone = {"quantities": {"drop_height": {"low": 18, "high": 22, "unit": "m"}, "gravity": {"low": 9.78, "high": 9.83}},
                 "result": "fall_time", "unit": "s", "formula": "sqrt(2*drop_height/gravity)", "claim": ["<", 2]}
        code = ('t = symbols("t", positive=True)\n'
                'fall_time = solve(Eq(drop_height - gravity*t**2/2, 0), t)[0]')
        self.assertIn("SymPy works out the law fall_time = sqrt(2)*sqrt(drop_height)/sqrt(gravity).",
                      _evidence(stone, code)["details"]["says"])

    def test_text_can_only_name_symbols_and_nothing_else_runs(self):
        from formalgen.milfoil import compile_claims
        from formalgen import milfoil as solving

        for code, why in (('average_wait = simplify("seconds_to_serve")', "text can only name a symbol"),
                          ('average_wait = sympify("1")', "sympify is not available"),
                          ("import os\naverage_wait = 1", "leave imports out"),
                          ('t = symbols("t(x)")\naverage_wait = t', "name symbols with letters"),
                          ("average_wait = seconds_to_serve.func(1)", ".func is not available"),
                          ("average_wait = seconds_to_serve.__class__", "__class__ is not available"),
                          ('average_wait = Symbol("x", **{"positive": True})', "is not an argument that can be named")):
            with self.subTest(why), patch.object(solving, "FULLER", solving.CODE), self.assertRaisesRegex(ValueError, why):
                compile_claims(dict(claims=[dict(id="c", stages=[dict(solvers=["sympy"])],
                                                 parameters=dict(model=MODELS["till"], fuller=dict(sympy=dict(code=code))))]))

    def test_the_law_must_end_as_one_expression_of_the_quantities(self):
        for code, why in (('t = symbols("t")\naverage_wait = t*seconds_to_serve', "The law still has t in it"),
                          ("average_wait = Eq(seconds_to_serve, 1)", "not to an equation"),
                          ('n = symbols("n")\naverage_wait = summation(seconds_to_serve**n, (n, 0, oo))', "could not finish")):
            with self.subTest(why):
                found = _evidence(MODELS["till"], code)
                self.assertEqual(found["status"], "error")
                self.assertIn(why, json.dumps(found["details"]))

    def test_the_same_code_gives_the_same_evidence_in_a_fresh_process(self):
        script = ("import json, sys; sys.path.insert(0, 'tests'); from test_solver_sympy import MODELS, QUEUE, _evidence; "
                  "print(json.dumps(_evidence(MODELS['till'], QUEUE), sort_keys=True))")
        runs = {subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
                               env=os.environ | {"PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}).stdout for seed in ("3", "4")}
        self.assertEqual(len(runs), 1)


class LawBounds(unittest.TestCase):
    """SymPy simplifies a law, finds what it comes down to and works out its rate only within counts read from the law
    before any of those steps. A valid claim with a high power then gets its law as written, and never hangs the check."""

    LOAN = {"quantities": {"rate": {"low": 0.03, "high": 0.05}}, "result": "payment", "unit": "EUR",
            "formula": "240000*rate/12/(1 - (1 + rate/12)**-360)", "claim": ["<", 1200]}

    @classmethod
    def setUpClass(cls):
        try:
            import sympy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("SymPy is not installed")

    def steps(self, *names):
        """SymPy's steps that multiply out, cancel, factor or simplify, each made to fail the test if it is taken."""
        import sympy as sp

        def taken(name):
            def fail(*args, **kwargs):
                raise AssertionError(f"sp.{name} was called")
            return fail
        return [patch.object(sp, name, taken(name)) for name in names or ("cancel", "factor", "factor_list", "simplify")]

    def test_heavy_is_read_from_the_law_before_any_step(self):
        import sympy as sp
        from formalgen.solvers._sympy_code import heavy

        r, a, b, c, d, e, f = sp.symbols("r a b c d e f", positive=True)
        steps = self.steps("cancel", "factor", "simplify", "expand", "together")
        for step in steps:
            step.start()
        try:
            self.assertTrue(heavy(sp, (1 + r / 12)**-360))
            self.assertTrue(heavy(sp, r**13 + a))
            self.assertTrue(heavy(sp, (a + b + c + d + e + f)**12))  # 6,188 terms once multiplied out
            self.assertTrue(heavy(sp, sum((a + k) / (b + k) for k in range(1, 40))))
            self.assertFalse(heavy(sp, (a + b)**12 / (c - d)))
            self.assertFalse(heavy(sp, 120 * sp.Rational(1, 2)**(8 / a)))
        finally:
            for step in steps:
                step.stop()

    def test_a_law_with_a_high_power_is_given_as_written(self):
        import sympy as sp

        def payment(rate):
            return 240_000 * rate / 12 / (1 - (1 + rate / 12)**-360)

        steps = self.steps()
        for step in steps:
            step.start()
        try:
            status, says, _, details = S._analysis(sp, Model(self.LOAN).narrowed())
        finally:
            for step in steps:
                step.stop()
        self.assertEqual((status, details["law"]), ("inconclusive", details["formula"]))
        self.assertEqual(says[0], "payment = 20000*rate/(1 - 1/(rate/12 + 1)**360).")
        (flip,) = details["flips"]["rate"]
        self.assertAlmostEqual(payment(flip), 1200, delta=0.01)
        # No rate tree: SymPy's checks of signs on a power of 360 take minutes. One step more is still worked out.
        self.assertEqual(set(details["shows"]["cost"]["rate"]), {"step", "adds"})

    def test_nor_does_it_look_for_what_such_a_law_comes_down_to(self):
        import sympy as sp

        two = {**self.LOAN, "quantities": {**self.LOAN["quantities"], "fee": {"low": 0, "high": 100}},
               "formula": "240000*rate/12/(1 - (1 + rate/12)**-360) + fee"}
        # The thread's rule as well: it keeps to bounds of its own, read before any of these steps.
        steps = self.steps()
        for step in steps:
            step.start()
        try:
            _, says, _, details = S._analysis(sp, Model(two).narrowed())
        finally:
            for step in steps:
                step.stop()
        self.assertNotIn("comes_down_to", details)
        self.assertTrue(any(line.startswith("Moving one quantity at a time, the answer flips at") for line in says), says)

    def test_a_claim_with_an_exponential_of_a_sum_is_checked_without_factoring_it(self):
        import sympy as sp

        # SymPy would take the exponential of a sum as one more unknown for every term in it: factoring this took minutes.
        # So did proving a sign with the ranges put in one at a time, which then could not even find this one.
        names = list("abcdefghijkl")
        ring = " + ".join(f"{a}*{b}" for a, b in zip(names, names[1:] + names[:1]))
        two = " + ".join(f"{a}*{b}" for a, b in zip(names, names[2:] + names[:2]))
        spec = {"quantities": {q: {"low": 0.5, "high": 2} for q in names}, "result": "r", "claim": ["<", 20],
                "formula": f"exp(-({ring})/100)*({' + '.join(names)})*({two})"}
        m = Model(spec).narrowed()
        _, syms, _ = S._exact(sp, m)
        q = [syms[name] for name in names]
        part = sp.Add(*q[:8]) * sp.exp(-sp.Add(*[q[i] * q[i + 1] for i in range(8)]) / 100) - 20 * sp.Add(*[q[i] * q[i + 2] for i in range(8)])
        self.assertEqual(S._sign(sp, part, m, syms), -1)  # At most 16*exp(-2/100) less at least 40.
        real = {name: getattr(sp, name) for name in ("factor_list", "factor", "cancel")}

        def only_ratios(name):
            def step(e, *args, **kwargs):
                if not sp.sympify(e).is_rational_function(*sp.sympify(e).free_symbols):
                    raise AssertionError(f"sp.{name} on {str(e)[:60]}")
                return real[name](e, *args, **kwargs)
            return step
        savings = {"quantities": {"p": {"low": 1000, "high": 9000}, "rate": {"low": 0.03, "high": 0.05}, "t": {"low": 1, "high": 30}},
                   "result": "gain", "claim": [">", 500], "formula": "p*exp(rate*t) - p"}
        with patch.multiple(sp, **{name: only_ratios(name) for name in real}):
            status, says, _, details = S._analysis(sp, m)
            core = S._analysis(sp, Model(savings).narrowed())[3]["comes_down_to"]["text"]
        self.assertEqual(status, "counterexample")
        self.assertNotIn("comes_down_to", details)
        self.assertEqual(core, "p*exp(rate*t) > p + 500")
        # A product with an exponential still keeps its factors as written: the exponential keeps one sign, so it drops out.
        x, y = sp.symbols("x y", positive=True)
        coeff, factors = S._factors(sp, 3 * x**2 * sp.exp(x + y))
        self.assertEqual((coeff, dict(factors)), (3, {x: 2, sp.exp(x + y): 1}))
        spec = {"quantities": {"x": {"low": -1, "high": 1}, "y": {"low": 0, "high": 2}}, "result": "r", "claim": [">", 0],
                "formula": "x*exp(y)"}
        self.assertEqual(S._analysis(sp, Model(spec).narrowed())[3]["comes_down_to"]["text"], "x > 0")
        # And a polynomial beside it is factored still: x + z keeps one sign, so the claim is that x is more than z.
        spec = {"quantities": {"x": {"low": 1, "high": 2}, "z": {"low": 1, "high": 2}, "y": {"low": 0, "high": 1}}, "result": "r",
                "claim": [">", 0], "formula": "exp(y)*(x**2 - z**2)"}
        self.assertEqual(S._analysis(sp, Model(spec).narrowed())[3]["comes_down_to"]["text"], "x > z")

    def test_sympy_simplifies_a_law_with_each_sine_as_one_unknown(self):
        import sympy as sp
        from formalgen.solvers import _sympy_code as C

        # SymPy tries its identities on every product of sines, and four squared sines of sums took minutes.
        spec = {"quantities": {q: {"low": 0, "high": 1} for q in "abcdefgh"}, "result": "r", "claim": ["<", 1.5],
                "formula": "sin((a + e)/3)**2*sin((b + f)/3)**2*sin((c + g)/3)**2*sin((d + h)/3)**2 + 1"}
        real = sp.simplify

        def plain(e, *args, **kwargs):
            if e.has(sp.sin, sp.cos):
                raise AssertionError(f"sp.simplify on {str(e)[:60]}")
            return real(e, *args, **kwargs)
        x, y, z = sp.symbols("x y z", positive=True)
        with patch.object(sp, "simplify", plain):
            status, _, _, details = S._analysis(sp, Model(spec).narrowed())
            from_code = C._simplest(sp, sp.sin(x)**2 * sp.sin(y + z)**2 * sp.cos(x + y)**2 + (x**2 - z**2) / (x - z) * sp.sin(y))
            law = S._law(sp, sp.sin(x) * y + sp.sin(x) * z, "sin(x)*y + sin(x)*z")
        self.assertEqual(status, "supported")
        self.assertEqual(details["shows"]["law"], "sin(a/3 + e/3)**2*sin(b/3 + f/3)**2*sin(c/3 + g/3)**2*sin(d/3 + h/3)**2 + 1")
        # What is not about the sines is still simplified: the ratio cancels, on its own.
        self.assertEqual(sp.sstr(from_code), "(x + z)*sin(y) + sin(x)**2*sin(y + z)**2*cos(x + y)**2")
        self.assertEqual(law, "(y + z)*sin(x)")

    def test_a_law_is_also_cancelled_term_by_term_with_each_function_as_one_unknown(self):
        import sympy as sp

        # The worked ladder: with no sine identities, the law came out longer than the formula, which is past the 120
        # characters a law may take in the sentence, so it said no law at all. Each term cancelled on its own drops length.
        ladder = json.loads((Path(__file__).parent / "fixtures" / "sympy_worked.json").read_text())["ladder"]["model"]
        m = Model(ladder)
        law = "grip - (ladder_kg + 2*me_kg)*cos(pi*angle/180)/(2*(ladder_kg + me_kg)*sin(pi*angle/180))"
        self.assertEqual(S._law(sp, S._named(sp, m), S._written(sp, m)), law)
        self.assertTrue(_evidence(ladder)["details"]["says"].startswith(f"spare_grip = {law}. Length drops out altogether"))
        worked = sp.lambdify(sorted(m.free), sp.sympify(law), "math")
        for point in _points(m, 20):
            self.assertAlmostEqual(worked(*[point[name] for name in sorted(m.free)]), point[m.result], delta=1e-9 * m.scale)

    def test_what_it_shows_stays_within_its_budget_without_changing_what_it_says(self):
        import sympy as sp

        # Rates, a rule with ways back, the law with its held 3.7 as a name, and seven flips along x.
        m = Model({"quantities": {"x": {"low": 0, "high": 20, "best": 3}, "y": {"low": 1, "high": 2}}, "result": "r",
                   "formula": "3.7*sin(x) + y", "claim": ["<", 4]}).narrowed()
        status, says, _, details = S._analysis(sp, m)
        shown, order = details["shows"], ["rates", "turned", "named", "rule", "flips"]

        def gone(shows):
            rule = shows.get("rule", {})
            kept = dict(rates=any("per" in entry for entry in shows["cost"].values()), turned=len(rule.get("gives", {})) > 1,
                        named="gives" in shows.get("leans", {}), rule=bool(rule), flips=len(shows["flips"]["x"]) > 3)
            return [name for name in order if not kept[name]]

        self.assertEqual(gone(shown), [])
        # At its own size all of it stays. One byte short, the part the form needs least goes too, and SymPy says the same.
        for count in range(1, len(order) + 1):
            size = len(json.dumps(_tidied(shown)))
            with patch.object(S, "SHOWS", size):
                self.assertEqual(S._analysis(sp, m)[3]["shows"], shown)
            with self.subTest(order[count - 1]), patch.object(S, "SHOWS", size - 1):
                again_status, again_says, _, again = S._analysis(sp, m)
                self.assertEqual((again_status, again_says), (status, says))
                shown = again["shows"]
                self.assertLessEqual(len(json.dumps(_tidied(shown))), size - 1)
                self.assertEqual(gone(shown), order[:count])
        self.assertEqual(shown["flips"]["x"], details["shows"]["flips"]["x"][:3])
        self.assertEqual(shown["law"], details["shows"]["law"])

    def test_what_the_code_adds_is_kept_within_the_budget_too(self):
        whole = _evidence(MODELS["till"], QUEUE)
        size = len(json.dumps(whole["details"]["shows"]))
        self.assertTrue(whole["details"]["shows"]["from_code"] and any("per" in e for e in whole["details"]["shows"]["cost"].values()))
        # What the code adds comes after the law's own budget: one byte short of the whole, the rates still go.
        with patch.object(S, "SHOWS", size - 1):
            found = _evidence(MODELS["till"], QUEUE)
        shows = found["details"]["shows"]
        self.assertLessEqual(len(json.dumps(shows)), size - 1)
        self.assertEqual(shows["from_code"], whole["details"]["shows"]["from_code"])
        self.assertFalse(any("per" in entry for entry in shows["cost"].values()))
        self.assertEqual((found["status"], found["details"]["says"]), (whole["status"], whole["details"]["says"]))

    def test_code_that_leads_to_a_high_power_keeps_its_law_as_it_came(self):
        import sympy as sp
        from formalgen.solvers._sympy_code import _scaled, _simplest

        rate = sp.Symbol("rate", positive=True)
        law = 240000 * rate / 12 / (1 - (1 + rate / 12)**-360)
        steps = self.steps("cancel", "factor", "simplify", "expand", "together")
        for step in steps:
            step.start()
        try:
            self.assertIs(_simplest(sp, law), law)
            self.assertEqual(_scaled(sp, law), [])
        finally:
            for step in steps:
                step.stop()

    def test_code_that_leads_to_powers_of_bases_that_can_be_negative_keeps_them_apart(self):
        import sympy as sp
        from formalgen.solvers._sympy_code import _merged

        # The third review's: two powers that share an exponent were written as one, whatever their bases. (x - 2)**a and
        # (x - 3)**a have no real value for x in 0 to 1 and most a, but ((x - 2)*(x - 3))**a has one, so the law
        # (x - 2)**(13*t)*(x - 3)**(13*t)/7**(13*t) came back as "share is 5.178e-06". As powsimp does, only bases SymPy
        # knows are positive are written as one power: so the formula has no value, as 5ca5db1 said.
        x, r, t = sp.Symbol("x", nonnegative=True), sp.Symbol("r", positive=True), sp.Symbol("t", positive=True)
        apart = (x - 2)**(13 * t) * (x - 3)**(13 * t) / 7**(13 * t)
        self.assertEqual(_merged(sp, apart), (x - 2)**(13 * t) * (x - 3)**(13 * t) * sp.Rational(1, 7)**(13 * t))
        self.assertEqual(_merged(sp, (r + 525600)**(525600 * t) * 525600**(-525600 * t)), (r / 525600 + 1)**(525600 * t))
        spec = {"quantities": {"x": {"low": 0, "high": 1, "best": 0.5}, "t": {"low": 1, "high": 2, "best": 1.5}},
                "result": "share", "formula": "x + t", "claim": ["<", 0.5]}
        for law in ("(x - 2)**(13*t)*(x - 3)**(13*t)/7**(13*t)", "(x - 2)**(525600*t)*(x - 3)**(525600*t)/7**(525600*t)"):
            with self.subTest(law):
                found = _evidence(spec, f'"The share left, a power of two bases."\nshare = {law}')
                self.assertEqual(found["status"], "error", found["details"].get("says"))
                self.assertIn("The formula has no value at", found["details"]["error"])


class Stalls(unittest.TestCase):
    """Valid claims on which SymPy's check once ran for minutes and took gigabytes: from the review of this upgrade, and from
    inputs written to look for more. Each step is now kept within counts read from the law before it is taken."""

    LOAD = "abcdefghijk"

    @classmethod
    def setUpClass(cls):
        try:
            import sympy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("SymPy is not installed")

    def load(self, formula, names=LOAD, high=0.1, claim=("<", 2), q=True):
        quantities = ({"q": {"low": 0, "high": 1}} if q else {}) | {name: {"low": 0, "high": high} for name in names}
        return {"quantities": quantities, "result": "r", "formula": formula, "claim": list(claim)}

    @contextlib.contextmanager
    def watched(self):
        """SymPy's steps that multiply out, cancel, factor or simplify, each noted where it is taken and then stopped, so a
        check that would take minutes fails at once, even where the solver goes on without the step."""
        import sympy as sp

        names = ("simplify", "cancel", "factor", "factor_list", "expand", "together")
        taken = []

        def noted(name):
            def step(e, *args, **kwargs):
                taken.append(f"sp.{name} on {str(e)[:60]}")
                raise AssertionError(taken[-1])
            return step
        with patch.multiple(sp, **{name: noted(name) for name in names}):
            yield taken

    @contextlib.contextmanager
    def steep(self):
        """SymPy's steps, each noted and stopped where it is given a power or an exponential whose exponent holds a quantity
        and a number past 10,000, as (1 + r/525600)**(525600*t): worked out, such a power has numbers of millions of
        digits. So is any exact power of a number past a million bits, wherever SymPy would work one out. Other steps run
        as SymPy has them."""
        import sympy as sp

        names = ("simplify", "cancel", "factor", "factor_list", "expand", "together", "powsimp")
        real, taken = {name: getattr(sp, name) for name in names}, []

        def counted(kind):
            real_power = kind._eval_power

            def power(number, exponent):
                if isinstance(exponent, sp.Integer) and abs(number) != 1 and \
                        abs(int(exponent)) * max(abs(number.p).bit_length(), number.q.bit_length()) > 1 << 20:
                    taken.append(f"{number}**{exponent} worked out exactly")
                    raise AssertionError(taken[-1])
                return real_power(number, exponent)
            return power

        def high(e):
            for part in sp.preorder_traversal(e) if isinstance(e, sp.Basic) else ():
                power = part.args[0] if isinstance(part, sp.exp) else part.exp if part.is_Pow else None
                if power is not None and power.free_symbols and any(abs(n.p) > 10**4 for n in power.atoms(sp.Rational)):
                    return True
            return False

        def noted(name):
            def step(e, *args, **kwargs):
                if high(e):
                    taken.append(f"sp.{name} on {str(e)[:80]}")
                    raise AssertionError(taken[-1])
                return real[name](e, *args, **kwargs)
            return step
        with patch.multiple(sp, **{name: noted(name) for name in names}), \
                patch.object(sp.Rational, "_eval_power", counted(sp.Rational)), patch.object(sp.Integer, "_eval_power", counted(sp.Integer)):
            yield taken

    COMPOUND = {"p": {"low": 1000, "high": 5000}, "r": {"low": 0.01, "high": 0.1}, "t": {"low": 1, "high": 30}}

    def test_a_power_by_a_quantity_times_a_large_count_is_one_unknown_to_every_step(self):
        import sympy as sp

        # The second review's: interest by the minute, p*(1 + r/525600)**(525600*t), kept SymPy's simplify past 60 seconds
        # where main took 0.2, for powsimp worked 525601/525600 out to the 525,600th power. By the ten minutes it took 2.3
        # seconds, and decay by the second over a year, 0.99999**(31536000*years), past 30. Each such power is one unknown
        # to every step, and the law is still the formula's.
        specs = [{"quantities": self.COMPOUND, "result": "balance", "formula": f"p*(1 + r/{n})**({n}*t)", "claim": ["<", 10000]}
                 for n in (525600, 52560)]
        specs.append({"quantities": {"n0": {"low": 100, "high": 1000}, "years": {"low": 1e-6, "high": 1e-5}}, "result": "atoms",
                      "formula": "n0*0.99999**(31536000*years)", "claim": ["<", 500]})
        with self.steep() as taken:
            found = [_evidence(spec) for spec in specs]
        self.assertEqual(taken, [])
        for spec, one in zip(specs, found):
            with self.subTest(spec["formula"]):
                m = Model(spec)
                self.assertIn(one["status"], ("inconclusive", "counterexample"), one["details"])
                law = sp.lambdify(sorted(m.free), sp.sympify(one["details"]["shows"]["law"]), "math")
                for point in _points(m, 30):
                    worked = law(*[point[name] for name in sorted(m.free)])
                    self.assertAlmostEqual(worked, point[m.result], delta=1e-6 * abs(point[m.result]))

    def test_code_that_leads_to_such_a_power_is_read_without_working_the_power_out(self):
        from formalgen import fuller_model
        from formalgen.solvers import card

        # The same through code. The code's own process has a cap, but the desk's, which reads the law the code led to, has
        # none, and was still in the same simplify after 30 seconds. Here both run in this process, watched.
        def here(job):
            got = json.loads(json.dumps(card(job["solver"]).code.work(json.loads(json.dumps(job)))))
            if "error" in got:
                raise ValueError(got["error"])
            return got
        spec = {"quantities": self.COMPOUND, "result": "balance", "formula": "p*(1 + r/525600)**(525600*t)", "claim": ["<", 10000]}
        code = '"Interest is added each minute."\nbalance = p*(1 + r/525600)**(525600*t)'
        with self.steep() as taken, patch.object(fuller_model, "_isolated", here):
            found = _evidence(spec, code)
        self.assertEqual(taken, [])
        says = found["details"]["says"]
        self.assertTrue(says.startswith("From the code, SymPy works out the law balance = p*(r/525600 + 1)**(525600*t). "), says)
        self.assertIn("The formula is the same law, written another way.", says)
        self.assertEqual(found["status"], "inconclusive")

    def test_the_neighbours_of_such_a_power_are_kept_within_their_bounds_too(self):
        # Inputs written to look for more: a large negative power, a count reached only at the end of a range, rational
        # bases, a power of such a power, its exponential and logarithm, sums of them, and a held quantity that puts a
        # number of 500 million bits within reach. Each is read with every steep part one unknown.
        def model(formula, quantities, claim):
            return {"quantities": quantities, "result": "grown", "formula": formula, "claim": claim}
        x = {"x": {"low": 0, "high": 1e-5}, "y": {"low": 0, "high": 1}}
        specs = [model("p*(1 + r/525600)**(-525600*t)", self.COMPOUND, [">", 100]),
                 model("p*(1 + r/n)**(n*t)", {"p": {"low": 1000, "high": 5000}, "r": {"low": 0.01, "high": 0.1},
                                             "t": {"low": 1, "high": 30}, "n": {"low": 500000, "high": 600000}}, ["<", 10000]),
                 model("(100001/100000)**(1000000*x) + y", x, ["<", 100]),
                 model("((1 + y/1000)**(1000*x))**3 + y", {"x": {"low": 0, "high": 1}, "y": {"low": 0, "high": 1}}, ["<", 100]),
                 model("exp(1000000*x) + y", x, ["<", 100]),
                 model("log((1 + y/525600)**(525600*x) + 1) + y", {"x": {"low": 1, "high": 30}, "y": {"low": 0.01, "high": 0.1}}, ["<", 10]),
                 model("2**(1000000*x) + 3**(1000000*x) + y", x, ["<", 1000]),
                 model("0.99999**(31536000*years)*n0", {"n0": {"low": 100, "high": 1000}, "years": {"low": 1, "high": 1}}, ["<", 500])]
        with self.steep() as taken:
            found = [_evidence(spec) for spec in specs]
        self.assertEqual(taken, [])
        for spec, one in zip(specs, found):
            with self.subTest(spec["formula"]):
                self.assertNotEqual(one["status"], "error", one["details"])

    def test_an_exponential_of_a_power_of_a_sum_is_given_as_written_before_any_step(self):
        import sympy as sp
        from formalgen.solvers._sympy_code import heavy

        # The review's: q + exp((a + ... + k)**8) ran past 420 seconds and 17 GB, where main took a quarter of a second.
        # Inside the exponential are 43,758 terms once multiplied out, so the law is given as written, and so is the law
        # SymPy works out from code that leads to it.
        load = "+".join(self.LOAD)
        spec = self.load(f"q + exp(({load})**8)")
        q, *names = sp.symbols(("q", *self.LOAD), positive=True)
        inside = sp.Add(*names)
        for law in (sp.exp(inside**8), sp.sqrt(1 + inside**6), sp.log(1 + inside**6), sp.sin(inside**6)):
            self.assertTrue(heavy(sp, q + law), law)
        self.assertFalse(heavy(sp, q + sp.exp(inside**2)))
        code = f'"The growth is the exponential of the summed load to the eighth."\nload = {load}\nr = q + exp(load**8)'
        with self.watched() as taken:
            found, coded = _evidence(spec), _evidence(spec, code)
        self.assertEqual(taken, [])
        self.assertTrue(found["details"]["says"].startswith("r = q + exp((a + b + c + d + e + f + g + h + i + j + k)**8). "))
        self.assertEqual(coded["details"]["shows"]["law"], found["details"]["shows"]["law"])
        self.assertEqual(coded["status"], found["status"])

    def test_a_root_of_a_power_counts_the_terms_of_its_whole_part(self):
        import sympy as sp

        # x**(23/2) is x**11 times the root of x: a sum of eight to the 23rd half has 31,824 terms once multiplied out,
        # not the eight under the root. Simplifying such a law ran for minutes.
        eight = sp.Add(*sp.symbols("a b c d e f g h", positive=True))
        self.assertEqual(max(R._terms(eight**sp.Rational(23, 2))), math.comb(18, 11))
        self.assertEqual(max(R._terms(1 / eight**sp.Rational(15, 2))), math.comb(14, 7))
        self.assertEqual(R._terms(sp.sqrt(eight)), (8, 1))
        self.assertEqual(R._terms(eight**3), (math.comb(10, 3), 1))
        sums = "+".join("abcdefgh")
        specs = [self.load(f"q*({sums})**(23/2) + q", names="abcdefgh", claim=("<", 1)),
                 self.load(f"q/({sums})**(15/2) + q", names="abcdefgh", high=1, claim=("<", 5)),
                 self.load(f"q + exp(({sums})**(11/2))", names="abcdefgh"),
                 self.load("q + ((a+b+c+d+e+f+g+h+i+j)**3 + 1)**(1.5)", names="abcdefghij", claim=("<", 3))]
        with self.watched() as taken:
            for spec in specs:
                _evidence(spec)
        self.assertEqual(taken, [])

    def test_simplify_takes_each_min_max_abs_floor_and_long_root_as_one_unknown(self):
        import sympy as sp
        from formalgen.solvers._sympy_code import ATOMS

        # The review's nested min and max of eleven quantities, and the root of a cube of a sum of five, inside every count:
        # SymPy tried its rules on each min and max, and multiplied out the cube under the root.
        nested = self.load("min(a, max(b, min(c, max(d, min(e, max(f, min(g, max(h, min(i, max(j, k))))))))))", high=1, claim=("<", 0.5),
                           q=False)
        root = self.load("q + ((a + b + c + d + e)**3 + 1)**(3/2)", names="abcde", claim=("<", 3))
        floor = self.load("q + floor(3*a) + abs(b - 0.05)", names="ab")
        real, seen = sp.simplify, []

        def plain(e, *args, **kwargs):
            if e.has(sp.Min, sp.Max, sp.Abs, sp.floor) or any(
                    power.exp.is_Rational and not power.exp.is_Integer and max(R._terms(power.base)) > ATOMS for power in e.atoms(sp.Pow)):
                seen.append(str(e)[:60])
            return real(e, *args, **kwargs)
        with patch.object(sp, "simplify", plain):
            found = {spec["formula"]: _evidence(spec) for spec in (nested, root, floor)}
        self.assertEqual(seen, [])
        for spec in (nested, root, floor):
            with self.subTest(spec["formula"]):
                m = Model(spec)
                law = sp.lambdify(sorted(m.free), sp.sympify(found[spec["formula"]]["details"]["shows"]["law"]), "math")
                for point in _points(m, 30):
                    self.assertAlmostEqual(law(*[point[name] for name in sorted(m.free)]), point[m.result], delta=1e-9 * m.scale)

    def test_a_sign_through_a_power_by_a_quantity_past_its_reach_is_left_unproved(self):
        import sympy as sp

        # Growth by the hour for thirty years: interval arithmetic on (1 + rate/8760)**(8760*years) works with numbers of
        # millions of digits, and took half a minute. A monthly loan's power, 360 at most, is still proved.
        hourly = Model({"quantities": {"rate": {"low": 0.01, "high": 0.1}, "years": {"low": 1, "high": 30}}, "result": "r",
                        "formula": "1000*(1 + rate/8760)**(8760*years)", "claim": ["<", 5000]}).narrowed()
        monthly = Model({"quantities": {"rate": {"low": 0.02, "high": 0.06}, "years": {"low": 1, "high": 30}}, "result": "r",
                         "formula": "(1 + rate/12)**(12*years)", "claim": [">", 1]}).narrowed()
        real, past = sp.AccumBounds._eval_power, []

        def power(bounds, other):
            if isinstance(other, sp.AccumBounds) and max(abs(other.min), abs(other.max)) > S.REACH:
                past.append(other)
                raise AssertionError(f"worked out a power by {other}")
            return real(bounds, other)
        signs = []
        with patch.object(sp.AccumBounds, "_eval_power", power):
            for m, scale, period in ((hourly, 1000, 8760), (monthly, 1, 12)):
                _, syms, _ = S._exact(sp, m)
                rate, years = syms["rate"], syms["years"]
                signs.append(S._sign(sp, scale * (1 + rate / period)**(period * years) - scale, m, syms))
        self.assertEqual((signs, past), ([0, 1], []))

    def test_a_sign_through_a_steep_power_is_left_unproved_however_small_its_reach(self):
        import sympy as sp
        from formalgen import fuller_model
        from formalgen.solvers import card

        # The third review's: p*(1 + r/525600)**(1.234567*t) held the desk's own process 67 seconds where main took 0.37,
        # and through code 117. Its exponent is 37 at most, well within REACH, but interval arithmetic raised the ends of
        # r's range exactly to 1234567/1000000, and SymPy works out such a root through numbers of millions of digits.
        real, roots = sp.Integer._eval_power, []

        def power(number, exponent):
            if isinstance(exponent, sp.Rational) and exponent.q > 10**4 and abs(number) > 1:
                roots.append(f"{number}**{exponent}")
                raise AssertionError(f"worked out {roots[-1]} exactly")
            return real(number, exponent)

        def here(job):
            got = json.loads(json.dumps(card(job["solver"]).code.work(json.loads(json.dumps(job)))))
            if "error" in got:
                raise ValueError(got["error"])
            return got
        specs = [{"quantities": self.COMPOUND, "result": "balance", "formula": formula, "claim": ["<", 10000]}
                 for formula in ("p*(1 + r/525600)**(1.234567*t)", "p*(1 + r/12)**(1.234567*t)", "p*(1 + r/525600)**(0.693147*t)")]
        code = '"Interest is added each minute, for a year that is not quite a year."\nbalance = p*(1 + r/525600)**(1.234567*t)'
        with self.steep() as taken, patch.object(sp.Integer, "_eval_power", power), patch.object(fuller_model, "_isolated", here):
            found = [_evidence(spec) for spec in specs] + [_evidence(specs[0], code)]
        self.assertEqual((taken, roots), ([], []))
        # Over thirty years such a power stays below 1.4, so no balance reaches 10,000.
        self.assertEqual([one["status"] for one in found], ["supported"] * 4)
        m = Model(specs[0]).narrowed()
        _, syms, _ = S._exact(sp, m)
        p, r, t = (syms[name] for name in "prt")
        self.assertEqual(S._sign(sp, p * (1 + r / 525600)**(sp.Rational(1234567, 10**6) * t) - 10000, m, syms), 0)

    def test_an_exponential_of_a_log_and_a_number_raised_far_are_kept_from_the_steps_that_work_them_out(self):
        import sympy as sp
        from formalgen import fuller_model
        from formalgen.solvers import card

        # Found while checking the third review's fixes, and on d75db84 as well: p*exp(525600*t*log(1 + r/525600)), interest
        # by the minute written with a log, held the desk's own process past a minute. Interval arithmetic makes the log's
        # argument a number, and SymPy then writes exp(c*log(b)) as b**c and works it out: a power of 15,768,000, or with
        # 1.234567*t a root of a millionth, 25 seconds. A quantity held at 5.5 in exp(-0.0862*h) leaves exp(-4741/10000),
        # which SymPy's polynomials take as exp(1/10000) to the 4,741st, and factoring with that ran past a minute too.
        real, roots = {name: getattr(sp, name) for name in ("factor", "factor_list")}, []

        def far(e):
            return any(not part.free_symbols and (isinstance(part, sp.exp) and part.args[0].is_Rational and abs(part.args[0].p) > 1000
                                                  or part.is_Pow and part.exp.is_Rational and abs(part.exp.p) > 1000)
                       for part in sp.preorder_traversal(e))

        def noted(name):
            def step(e, *args, **kwargs):
                if far(e):
                    roots.append(f"sp.{name} on {str(e)[:80]}")
                    raise AssertionError(roots[-1])
                return real[name](e, *args, **kwargs)
            return step
        root = sp.Integer._eval_power

        def power(number, exponent):
            if isinstance(exponent, sp.Rational) and exponent.q > 10**4 and abs(number) > 1:
                roots.append(f"{number}**{exponent}")
                raise AssertionError(f"worked out {roots[-1]} exactly")
            return root(number, exponent)

        def here(job):
            got = json.loads(json.dumps(card(job["solver"]).code.work(json.loads(json.dumps(job)))))
            if "error" in got:
                raise ValueError(got["error"])
            return got
        specs = [{"quantities": self.COMPOUND, "result": "balance", "formula": f"p*exp({c}*t*log(1 + r/525600))", "claim": ["<", 10000]}
                 for c in (525600, 1.234567)]
        specs.append({"quantities": {"dose": {"low": 100, "high": 500}, "t": {"low": 5, "high": 30}, "h": {"low": 5.5, "high": 5.5}},
                      "result": "left", "formula": "dose*exp(-0.173*t)*exp(-0.0862*h)", "claim": ["<", 5]})
        code = '"Interest by the minute, written with a log."\nbalance = p*exp(525600*t*log(1 + r/525600))'
        with self.steep() as taken, patch.multiple(sp, **{name: noted(name) for name in real}), \
                patch.object(sp.Integer, "_eval_power", power), patch.object(fuller_model, "_isolated", here):
            found = [_evidence(spec) for spec in specs] + [_evidence(specs[0], code)]
        self.assertEqual((taken, roots), ([], []))
        self.assertEqual([one["status"] for one in found], ["inconclusive", "supported", "counterexample", "inconclusive"],
                         [one["details"].get("says") for one in found])
        self.assertIn("It comes down to 8.03284*exp(173*t/1000) > dose.", found[2]["details"]["says"])  # 5*exp(0.4741)


    def test_the_chart_search_cancels_no_fraction_its_top_and_bottom_would_take_minutes_to_multiply_out(self):
        import sympy as sp

        # The fourth review's: three powers of a half by a quantity, 1/(a + 0.5**(t/12.7)) + ..., ran the chart search's
        # cancel past a minute, for SymPy took 0.5**(t/12.7) as 2**(t/127) to the 10th. Each such power is one unknown to
        # the cancel now, but a sum of fractions still multiplies out to hundreds of terms: 1/(a + exp(-0.0306*t)) + ... is
        # 61 operations with four of them, and one cancel of it took 1.2 s, of eight 8 s. In a process of its own, with 30
        # seconds of computing, where it takes about 3.
        script = ("import json, sys, resource; resource.setrlimit(resource.RLIMIT_CPU, (30, 30)); sys.path.insert(0, 'tests'); "
                  "from test_solver_sympy import _evidence; print(json.dumps(_evidence(json.loads(sys.argv[1]))['status']))")
        quantities = {"a": {"low": 0.1, "high": 2}, "t": {"low": 1, "high": 50}}
        spec = {"quantities": quantities, "result": "r", "formula": "1/(a + 0.5**(t/5.27)) + 1/(a + 0.5**(t/12.7)) + 1/(a + 0.5**(t/30.1))",
                "claim": ["<", 3]}
        done = subprocess.run([sys.executable, "-c", script, json.dumps(spec)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, '"inconclusive"'), done.stderr[-600:])
        # Here a cancel of a fraction whose bottom is a product of more than four sums fails at once.
        real, taken = sp.cancel, []

        def cancel(e, *args, **kwargs):
            sums = {part for part in sp.Mul.make_args(sp.fraction(sp.together(e))[1]) for part in [part.as_base_exp()[0]] if part.is_Add}
            if len(sums) > 4:
                taken.append(f"sp.cancel over {len(sums)} sums: {str(e)[:80]}")
                raise AssertionError(taken[-1])
            return real(e, *args, **kwargs)
        rates = (0.0866, 0.0353, 0.0284, 0.0343, 0.0155, 0.0432, 0.0219, 0.0901)
        specs = [{"quantities": quantities, "result": "r", "formula": " + ".join(f"1/(a + exp(-{k}*t))" for k in rates[:count]),
                  "claim": ["<", count / 2]} for count in (4, 8)]
        with patch.object(sp, "cancel", cancel):
            found = [_evidence(spec) for spec in specs]
        self.assertEqual(taken, [])
        self.assertEqual([one["status"] for one in found], ["counterexample", "counterexample"], [one["details"].get("says") for one in found])
        # What the shape says of a fraction's terms, before anything is multiplied out.
        a, b, c = sp.symbols("a b c")
        self.assertEqual(R._most((a + b) ** 3 * (a + c) + 1), 4 * 2 + 1)
        self.assertEqual(R._most((a + b + c) ** 70), math.inf)


class FormTests(unittest.TestCase):
    """SymPy's living form (milfoil/web/solvers/sympy.js), driven in node with what SymPy returns now."""

    def test_the_form_fixture_is_what_sympy_returns_now(self):
        self.assertEqual(form_checks(), json.loads(FORMS.read_text()),
                         "Write the fixtures again: PYTHONPATH=. python tests/test_solver_sympy.py --write")

    def test_the_form_answers_each_world_as_sympy_does(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        run = subprocess.run([node, str(ROOT / "tests" / "solver_sympy_form.mjs"), str(FORMS)], capture_output=True, text=True,
                             timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)


def _numbers(tree):
    if isinstance(tree, int):
        yield tree
    elif isinstance(tree, list):
        for part in tree[1:]:
            yield from _numbers(part)


def _floats(value):
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _floats(item)
    elif isinstance(value, list):
        for item in value:
            yield from _floats(item)


if __name__ == "__main__":
    if "--write" in sys.argv:
        FIXTURE.write_text(written(fixture()))
        FORMS.write_text(json.dumps(form_checks(), indent=1, sort_keys=True) + "\n")
        print("wrote", FIXTURE.relative_to(ROOT), "and", FORMS.relative_to(ROOT))
    else:
        unittest.main()
