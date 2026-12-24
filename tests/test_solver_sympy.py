"""SymPy's rule for the claim's thread: trees the page can work out, turned every way, and scales that put every true case
on one straight line. The rules it returns for a few small models are kept in tests/fixtures/thread_rules.json, which
tests/thread.mjs draws. Write the fixture again with: PYTHONPATH=. python tests/test_solver_sympy.py --write"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from formalgen.small_model import Model, sentence
from formalgen.solver_minimums import _tidied
from formalgen.solvers import _sympy_rule as R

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
    return dict(claim=claim, model=spec, checks=[dict(solver="sympy" if solver else "z3", status="supported", details=details)],
                points=_points(m))


def fixture():
    found = {name: case(name, spec) for name, spec in MODELS.items()}
    # The same claim without a rule: the thread ends at the last quantity.
    found["norule"] = case("norule", MODELS["till"], solver=False)
    return found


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
        self.assertEqual(json.loads(json.dumps(self.cases)), json.loads(FIXTURE.read_text()),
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
                yield name, Model(one["model"]), shows["rule"], one["points"]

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
                self.assertLess(len(json.dumps(rule)), 64 << 10)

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


def _numbers(tree):
    if isinstance(tree, int):
        yield tree
    elif isinstance(tree, list):
        for part in tree[1:]:
            yield from _numbers(part)


if __name__ == "__main__":
    if "--write" in sys.argv:
        FIXTURE.write_text(json.dumps(fixture(), indent=1, sort_keys=True) + "\n")
        print("wrote", FIXTURE.relative_to(ROOT))
    else:
        unittest.main()
