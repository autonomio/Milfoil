"""One small model read by five solvers. Compare their answers with ones worked out another way."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from math import comb, exp, log, pi, sqrt
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
import unittest
from unittest.mock import patch

import numpy as np

from formalgen.milfoil import GENERAL
from formalgen.small_model import Model
from formalgen.solver_evidence import Evidence
from formalgen.solvers.z3 import _enclosure
from milfoil import agent
from milfoil.findings import LIMIT, excerpt

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/milfoil/shift.json"
TANK = dict(quantities=dict(inflow=dict(low=3, high=4, best=3.25, unit="L/s")), result="volume", unit="L",
            formula="12 + 4*(inflow - 2)", claim=["<=", 19])
QUEUE = {"quantities": dict(gap=dict(low=5, high=15), service=dict(low=2, high=9, best=4)), "result": "wait", "unit": "min",
         "formula": "service**2/(gap - service)", "claim": ["<", 6], "while": ["service < 0.9*gap"]}


def two(formula, claim, low=0, high=1, **fields):
    return dict(quantities=dict(a=dict(low=low, high=high), b=dict(low=low, high=high)), result="y", formula=formula, claim=claim, **fields)


def request(model, *solvers, **claim):
    claim = dict(id="answer", parameters=dict(model=model), stages=[dict(solvers=list(solvers or GENERAL))]) | claim
    return dict(version="milfoil/v1", operation="evaluate", claims=[claim])


def ask(model, *solvers, **claim):
    return agent.run(request(model, *solvers, **claim))


def found(model, *solvers):
    """Each solver's evidence on one model."""
    response = ask(model, *solvers)
    assert response["ok"], response
    row, = response["result"]["profiles"]["mathematical_possibility"]
    return {item["solver"]: item for item in row["evidence"]}


class ModelTests(unittest.TestCase):
    def test_a_formula_is_read_and_never_executed(self):
        for text in ("__import__('os').getcwd()", "a.real", "(lambda: a)()", "[a][0]", "a if b else 1", "a and b", "a < b", "exp",
                     "exp(a, b)", "min(a)", "max(a, key=b)", "'a'*9", "f'{a}'", "(a := b)", "1j*a", "True*a", "c + a", "", "a +", "(" * 900,
                     "9**9**9", "a**1201", "(a**40)**40", "1e400*a", "log(0)*a", "+".join("a" * 300)):
            with self.subTest(text=text[:40]), patch("builtins.__import__") as load, self.assertRaises(ValueError):
                Model(two(text, ["<", 1]))
            load.assert_not_called()

    def test_a_refusal_says_what_to_change(self):
        cases = {
            "powers as": two("a^b", ["<", 1]),
            "b never enters": two("2*a", ["<", 1]),
            "only restates a": dict(TANK, quantities=dict(a=dict(low=0, high=1)), formula="a"),
            "changes sign. Say when it applies in while": two("1/(a - b)", ["<", 1]),
            "no value at": two("log(a - b)", ["<", 1]),
            "more than 98%": {**two("a + b", ["<", 1]), "while": ["a + b < 0.01"]},
            "best value that meets while": {**two("a + b", ["<", 1]), "while": ["a > 0.6"]},
            "one comparison": {**two("a + b", ["<", 1]), "while": ["0 < a < b"]},
            "low, best and high in that order": dict(TANK, quantities=dict(inflow=dict(low=3, high=4, best=5))),
            "also be a quantity": dict(TANK, result="inflow"),
            "Write the claim": dict(TANK, claim=["==", 19]),
            "Mark each_time": dict(TANK, occasions=5),
            "not both true": dict(TANK, quantities=dict(inflow=dict(low=3, high=4, each_time=True, choice=True))),
            "Results on inflow depend on a choice": dict(TANK, quantities=dict(inflow=dict(low=3, high=4, choice=True)),
                                                         data=[dict(of="inflow", values=[3.2, 3.4])]),
            "low and high of inflow to the value it had": dict(TANK, quantities=dict(inflow=dict(low=3, high=4, choice=True)),
                                                               data=[dict(of="volume", values=[17, 18])]),
            "c is not a quantity of this model. Put the result on a, b or y": two("a + b", ["<", 1], data=[dict(of="c", yes=1, total=2)]),
            "a is fixed at 0.6, so a result on it narrows nothing. Give a a range, low below high, for the result to narrow, "
            "or put the result on b or y": dict(two("a + b", ["<", 1], data=[dict(of="a", yes=120, total=200)]),
                                                quantities=dict(a=dict(low=0.6, high=0.6), b=dict(low=0, high=1))),
            "from 0 to 1": two("a + b", ["<", 1], high=2, data=[dict(of="a", yes=1, total=2)]),
            "yes must be a whole number": two("a + b", ["<", 1], data=[dict(of="a", yes=3, total=2)]),
            "Add sd": two("a + b", ["<", 1], data=[dict(of="a", values=[0.4])]),
            "do not fit the rest": two("a + b", ["<", 1], data=[dict(of="a", yes=80, total=100), dict(of="a", yes=20, total=100)]),
        }
        for message, model in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                Model(model)

    def test_reported_results_move_the_odds_where_they_belong(self):
        def share(top, weight):
            """The exact chance on a fine grid."""
            x, y = np.meshgrid((np.arange(2000) + 0.5) / 2000, (np.arange(2000) + 0.5) / 2000)
            chance = weight(x, y)
            return chance[top(x, y)].sum() / chance.sum()

        ahead = lambda x, y: x > y
        for data, weight in (
                ([dict(of="a", yes=8, total=10), dict(of="b", yes=7, total=10)], lambda x, y: x**8 * (1 - x)**2 * y**7 * (1 - y)**3),
                ([dict(of="a", yes=1, total=1), dict(of="b", yes=0, total=1)], lambda x, y: x * (1 - y)),
                ([dict(of="a", events=12, over=30)], lambda x, y: x**12 * np.exp(-30 * x)),
                ([dict(of="b", values=[0.5, 0.3, 0.4])], lambda x, y: (1 + ((y - 0.4) / (0.1 / sqrt(3)))**2 / 2)**-1.5),
                ([dict(of="y", values=[0.1], sd=0.05)], lambda x, y: np.exp(-((x - y - 0.1) / 0.05)**2 / 2))):
            with self.subTest(data=data):
                model = Model(two("a - b", [">", 0], data=data))
                self.assertAlmostEqual(model.holds(model.at(model.draws)).mean(), share(ahead, weight), delta=0.015)

    def test_the_claim_is_worded_from_the_calculation(self):
        model = Model(QUEUE | dict(data=[dict(of="service", values=[4, 5], sd=1)]))
        self.assertEqual(model.statement, "wait is below 6 min while service < 0.9*gap")
        self.assertEqual(model.assumptions[:2], ("wait = service**2/(gap - service)", "Reported on service: 2 measured, averaging 4.5"))
        self.assertRegex(model.assumptions[2], "applies while service < 0.9\\*gap, which leaves out [0-9]+% of these ranges")
        noisy = dict(low=0, high=1, each_time=True)
        repeated = Model(dict(quantities=dict(base=dict(low=0, high=1), noise=noisy), result="delay", formula="base + noise",
                              claim=["<", 1.2], occasions=10))
        self.assertEqual(repeated.statement, "average delay over 10 occasions is below 1.2")
        # A unit is said once, and a condition reads as words.
        days = dict(low=2, high=6, unit="days")
        job = Model({**dict(quantities=dict(tiling_days=days, wall_area=dict(low=8, high=20, unit="m2")), result="days_until_done", unit="days",
                            formula="tiling_days + wall_area/10", claim=["<=", 7]), "while": ["wall_area < 5*tiling_days"]})
        self.assertEqual(job.statement, "days until done is at most 7 while wall area < 5*tiling days")
        self.assertEqual((job.say(dict(tiling_days=3, wall_area=9)), job.units), ("tiling days 3, wall area 9 m2", dict(wall_area="m2")))
        # The words leave out the unit the name says, but the result is still in it.
        self.assertEqual((job.unit, job.given_unit), ("", "days"))


@unittest.skipUnless(all(map(find_spec, ("z3", "scipy", "pymc", "arviz", "simpy"))), "needs the solvers extra")
class SolverTests(unittest.TestCase):
    def test_five_solvers_answer_one_question(self):
        rows = found(TANK)
        self.assertEqual({name: row["status"] for name, row in rows.items()},
                         dict(sympy="inconclusive", z3="counterexample", scipy="counterexample", pymc="inconclusive", simpy="inconclusive"))
        details = {name: row["details"] for name, row in rows.items()}
        self.assertEqual((details["sympy"]["formula"], details["sympy"]["flips"]), ("4*inflow + 4", dict(inflow=[3.75])))
        self.assertAlmostEqual(rows["z3"]["counterexample"]["assignments"]["inflow"], 3.75, delta=0.01)
        self.assertGreater(rows["z3"]["counterexample"]["value"], 19)
        self.assertEqual((details["scipy"]["best"]["value"], details["scipy"]["worst"]["value"]), (16, 20))
        self.assertAlmostEqual(details["pymc"]["before"], 0.75, delta=0.01)
        self.assertIn("Measure inflow first", details["pymc"]["says"])
        self.assertAlmostEqual(details["simpy"]["share"], 0.75, delta=0.04)
        self.assertTrue(all(row["limitations"] for row in rows.values()))
        self.assertIn("No exception exists", found(TANK | dict(claim=["<=", 20]), "z3")["z3"]["details"]["says"])

    def test_a_repeat_and_a_file_with_sorted_keys_give_the_same_answer(self):
        model = json.loads(EXAMPLE.read_text())["claims"][0]["parameters"]["model"]
        first = ask(model)
        self.assertTrue(first["ok"])
        self.assertEqual(first, ask(json.loads(json.dumps(model, sort_keys=True))))
        rows = {item["solver"]: item["details"] for item in first["result"]["profiles"]["mathematical_possibility"][0]["evidence"]}
        # Two beta distributions put this at 68.2%.
        self.assertAlmostEqual(rows["pymc"]["after"], 0.682, delta=0.03)
        self.assertAlmostEqual(rows["simpy"]["share"], 0.682, delta=0.045)

    def test_every_failing_case_fails_and_every_proof_survives_a_search(self):
        for formula, limit, method in (
                ("a**2 - a*b + b**2", 1, "exact"), ("a**2 - 2*a*b + b**2 - 1", 0, "exact"), ("abs(a - b)*max(a, b)", 0.9, "exact"),
                ("sqrt(a + b)/(1 + a*b)", 1.2, "exact"), ("floor(3*a) - b", 2.5, "exact"), ("exp(a)*log(1 + b)", log(2) * exp(1) + 1e-6, "enclosure"),
                ("exp(a)*log(1 + b)", 1.8, "enclosure"), ("sin(pi*a)*cos(pi*b)", 1.001, "enclosure"), ("sin(pi*a) + b**1.5", 1.99, "enclosure")):
            with self.subTest(formula=formula, limit=limit):
                rows = found(two(formula, ["<=", limit]), "z3", "scipy")
                self.assertEqual(rows["z3"]["status"], rows["scipy"]["status"])
                self.assertIn(method, rows["z3"]["details"]["method"])
                case = rows["z3"]["counterexample"]
                self.assertEqual(rows["z3"]["status"], "counterexample" if case else "supported")
                if case:
                    names = dict(abs=abs, max=max, sqrt=sqrt, floor=np.floor, exp=exp, log=log, sin=np.sin, cos=np.cos, pi=pi)
                    value = eval(formula, names, case["assignments"])  # The formula is this test's own.
                    self.assertGreater(value, limit)
                    self.assertAlmostEqual(value, case["value"], places=5)

    def test_a_jump_that_cannot_be_settled_is_given_up_soon(self):
        # The two floors cancel, but a box across a jump cannot show that.
        model = two("floor(4*a) - floor(4*a) + exp(a)/10 + 0*b", ["<", 0.5])
        with patch("formalgen.solvers.z3._enclosure", wraps=_enclosure) as batch:
            self.assertIn("one cannot be ruled out", found(model, "z3")["z3"]["details"]["says"])
        self.assertLess(batch.call_count, 10_000)

    def test_a_measured_total_settles_although_its_parts_do_not(self):
        model = two("a + b", ["<", 70.1], low=20, high=60, data=[dict(of="y", values=[70.0, 70.1], sd=0.1)])
        rows = found(model, "pymc", "simpy")
        self.assertNotIn("did not settle", rows["pymc"]["details"]["says"])
        self.assertAlmostEqual(rows["pymc"]["details"]["after"], 0.76, delta=0.03)
        self.assertAlmostEqual(rows["simpy"]["details"]["share"], 0.76, delta=0.045)

    def test_what_differs_each_time_averages_out_and_what_is_unknown_does_not(self):
        model = dict(quantities=dict(base=dict(low=0, high=1), noise=dict(low=0, high=1, each_time=True)), result="delay",
                     formula="base + noise", claim=["<", 1.2], occasions=10)
        rows = found(model, "pymc", "simpy")
        # The mean of ten even draws has a spread of 0.09, so base decides.
        self.assertAlmostEqual(rows["pymc"]["details"]["before"], 0.70, delta=0.02)
        self.assertAlmostEqual(rows["simpy"]["details"]["share"], 0.70, delta=0.045)
        self.assertEqual(list(rows["pymc"]["details"]["sure_after_measuring"]), ["base"])
        self.assertEqual(list(rows["simpy"]["details"]["thirds"]), ["base"])
        # On a single occasion the noise matters just as much, although nobody can measure it beforehand.
        rows = found(model | dict(occasions=1), "pymc", "simpy")
        self.assertEqual(list(rows["pymc"]["details"]["sure_after_measuring"]), ["base"])
        self.assertIn("hinges about equally on", rows["simpy"]["details"]["says"])

    def test_what_the_answer_hinges_on_is_named_only_when_it_shows(self):
        for formula, limit, words in (
                ("a + 0.1*b", 0.5, "hinges on a. It holds in over 99% of runs when a is low"),
                ("(a - 0.5)**2 + 0.001*b", 0.04, "hinges on a. .*, over 99% when it is in the middle"),
                ("a + b", 1, "hinges about equally on (a and b|b and a)[.]"),
                ("a + b", 3, "makes little difference")):
            with self.subTest(formula=formula, limit=limit):
                self.assertRegex(found(two(formula, ["<", limit]), "simpy")["simpy"]["details"]["says"], words)

    def test_a_choice_moves_for_the_search_and_stays_put_for_the_odds(self):
        price = dict(low=25, high=40, best=32.5, unit="EUR", choice=True)
        model = dict(quantities=dict(price=price, people=dict(low=8, high=14), clay=dict(low=6, high=9)), result="profit", unit="EUR",
                     formula="people*(price - clay) - 180", claim=[">=", 150])
        rows = {name: row["details"] for name, row in found(model).items()}
        self.assertEqual(rows["sympy"]["flips"]["price"], [37.5])
        self.assertEqual(rows["scipy"]["best"]["at"]["price"], 40)
        # The claim needs people*(price - clay) >= 330.
        people, clay = np.meshgrid(np.linspace(8, 14, 2001), np.linspace(6, 9, 2001))
        for name, key in (("pymc", "before"), ("simpy", "share")):
            self.assertAlmostEqual(rows[name][key], (people * (32.5 - clay) >= 330).mean(), delta=0.04)
            odds = rows[name]["choices"]["price"]
            self.assertEqual((odds["best"]["value"], odds["worst"]), (40, dict(value=25, chance=0)))
            self.assertAlmostEqual(odds["best"]["chance"], (people * (40 - clay) >= 330).mean(), delta=0.04)
            self.assertRegex(rows[name]["says"], "[Ww]ith price 32.5 EUR, .* Price 40 EUR gives the best odds, 6[0-9]%, and price 25 EUR the worst, under 1%[.]$")
        self.assertEqual(sorted(rows["simpy"]["thirds"]), ["clay", "people"])
        # Results say nothing about a choice, so its range stays whole even where a condition links the two.
        reported = model | dict(data=[dict(of="people", values=[9, 10, 9, 11, 10])]) | {"while": ["people*price < 400"]}
        rows = {name: row["details"] for name, row in found(reported, "scipy", "pymc").items()}
        self.assertEqual(rows["scipy"]["worst"]["at"]["price"], 25)
        self.assertLess(rows["pymc"]["after"], rows["pymc"]["choices"]["price"]["best"]["chance"])
        # Of a + b below 0.6, a share of 1 - (1/3 / 0.6)**2 lies above 1/3, which is what a price of 3 needs.
        narrow = dict(quantities=dict(price=dict(low=1, high=3, choice=True), a=dict(low=0, high=1, best=0.1), b=dict(low=0, high=1, best=0.1)),
                      result="takings", formula="price*(a + b)", claim=[">=", 1]) | {"while": ["a + b < 0.6"]}
        for name, row in found(narrow, "pymc", "simpy").items():
            odds = row["details"]["choices"]["price"]
            self.assertEqual((odds["best"]["value"], odds["worst"]), (3, dict(value=1, chance=0)))
            self.assertAlmostEqual(odds["best"]["chance"], 0.691, delta=0.04)
        cornered = model | dict(quantities=model["quantities"] | dict(price=price | dict(best=39.99), people=dict(low=8, high=14, best=8)))
        cornered["while"] = ["people < 805*(40 - price)"]
        self.assertIn("With price 39.99 EUR: The while conditions rule out", ask(cornered, "sympy")["message"])

    def test_a_loan_paid_monthly_for_thirty_years(self):
        def payment(rate):
            return 240_000 * rate / 12 / (1 - (1 + rate / 12)**-360)

        model = dict(quantities=dict(rate=dict(low=0.03, high=0.05)), result="payment", unit="EUR",
                     formula="240000*rate/12/(1 - (1 + rate/12)**-360)", claim=["<", 1200])
        rows = found(model)
        details = {name: row["details"] for name, row in rows.items()}
        flip, = details["sympy"]["flips"]["rate"]
        self.assertAlmostEqual(payment(flip), 1200, delta=0.01)
        self.assertAlmostEqual(rows["z3"]["counterexample"]["assignments"]["rate"], flip, delta=1e-4)
        self.assertAlmostEqual(details["scipy"]["worst"]["value"], payment(0.05), delta=0.01)
        self.assertAlmostEqual(details["pymc"]["before"], (flip - 0.03) / 0.02, delta=0.02)
        self.assertAlmostEqual(details["simpy"]["share"], (flip - 0.03) / 0.02, delta=0.045)

    def test_a_chance_as_the_result_averages_to_the_plain_odds(self):
        # 14 goals in 20 games leave a gamma distribution, so goals in 5 more games are negative binomial.
        rate = "5*goals_a_game"
        rows = found(dict(quantities=dict(goals_a_game=dict(low=0, high=2)), result="chance_of_three_goals", unit="percent", claim=[">", 50],
                          formula=f"100*(1 - exp(-{rate})*(1 + {rate} + ({rate})**2/2))", data=[dict(of="goals_a_game", events=14, over=20)]))
        odds = 100 * (1 - sum(comb(14 + k, k) * 0.8**15 * 0.2**k for k in range(3)))
        for name in ("pymc", "simpy"):
            self.assertAlmostEqual(rows[name]["details"]["average"], odds, delta=2)
        self.assertRegex(rows["pymc"]["details"]["says"], "Chance of three goals averages (68|69|70) percent, with a 95% chance that it is between")
        self.assertRegex(rows["simpy"]["details"]["says"], "The runs average (67|68|69|70|71) percent, and nine in ten gave")

    def test_a_full_plane_written_out_term_by_term(self):
        def term(k):
            ways = "*".join(str(190 - i) for i in range(k)) + "/(" + "*".join(str(i + 1) for i in range(k)) + ")*" if k else ""
            return f"{ways}no_shows**{k}*(1 - no_shows)**{190 - k}"

        model = dict(quantities=dict(no_shows=dict(low=0.04, high=0.09)), result="chance_all_get_a_seat", claim=[">", 0.5],
                     formula="1 - (" + " + ".join(map(term, range(10))) + ")")
        share = np.linspace(0.04, 0.09, 2001)
        seated = 1 - sum(comb(190, k) * share**k * (1 - share)**(190 - k) for k in range(10))
        rows = {name: row["details"] for name, row in found(model).items()}
        self.assertAlmostEqual(rows["simpy"]["average"], seated.mean(), delta=0.02)
        self.assertAlmostEqual(rows["sympy"]["flips"]["no_shows"][0], share[seated > 0.5][0], delta=1e-4)
        self.assertAlmostEqual(rows["scipy"]["worst"]["value"], seated[0], places=4)

    def test_a_condition_is_said_with_the_claim_and_not_with_the_odds(self):
        for name, row in found(QUEUE, "pymc", "simpy").items():
            self.assertRegex(row["details"]["says"], "wait is below 6 min( at|[.])")

    def test_odds_stay_the_same_after_a_restart(self):
        # The first process compiles the sampler. The second reads it back from disk.
        model = two("a - b", [">", 0], low=0.1, data=[dict(of="a", yes=8, total=12), dict(of="b", values=[0.52, 0.41, 0.47, 0.6])])
        with TemporaryDirectory() as folder:
            file = Path(folder, "request.json")
            file.write_text(json.dumps(request(model, "pymc")))
            runs = [subprocess.run([sys.executable, "-m", "milfoil", str(file)], env=os.environ | dict(PYTENSOR_FLAGS=f"base_compiledir={folder}"),
                                   cwd=EXAMPLE.parents[2], capture_output=True, text=True, check=True).stdout for _ in range(2)]
        self.assertIn('"after"', runs[0])
        self.assertEqual(*runs)

    def test_pymc_works_on_one_check_at_a_time(self):
        busy, most = [], []

        def check(claim):
            busy.append(claim.id)
            most.append(len(busy))
            sleep(0.02)
            busy.pop()
            return Evidence("pymc", claim.id, "uncertainty", "inconclusive", {})

        with patch("formalgen.solvers.pymc.pymc", check), ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(lambda _: found(TANK, "pymc")["pymc"]["status"], range(6)))
        self.assertEqual((rows, most), (["inconclusive"] * 6, [1] * 6))

    def test_unsettled_odds_and_missing_engines_are_reported_as_such(self):
        model = json.loads(EXAMPLE.read_text())["claims"][0]["parameters"]["model"]
        # PyMC's own check, which works with any ArviZ that pyproject allows. Before ArviZ 1 there is no arviz_stats.
        with patch("formalgen.solvers.pymc._settled", return_value=(1.3, 4000.0)):
            row = found(model, "pymc")["pymc"]
        self.assertEqual((row["status"], row["details"]["says"]), ("inconclusive", "Before your results, your ranges put the chance that lead is "
                                                                   "above 0 at 50%. Learning from your results did not settle, so what to believe "
                                                                   "after them is left out."))
        with patch("formalgen.solver_minimums.import_module", side_effect=ImportError("No module named simpy")):
            self.assertEqual(found(TANK, "simpy")["simpy"]["status"], "unavailable")

    def test_a_trimmed_response_keeps_what_each_solver_found(self):
        response = ask(two("sin(40*a) + sin(30*b)", ["<", 0.5], high=9), "sympy", "z3", "scipy")
        rows = {row["solver"]: row["details"] for row in response["result"]["profiles"]["mathematical_possibility"][0]["evidence"]}
        self.assertEqual(len(rows["sympy"]["flips"]["a"]), 20)
        self.assertRegex(rows["sympy"]["says"], "at a [0-9.]+ or [0-9.]+ or [0-9.]+ and [0-9]+ more places")
        for details in rows.values():
            details["padding"] = "x" * LIMIT
        seen = json.loads(excerpt(response))["evidence"]["checks"]
        self.assertEqual({row["solver"]: row["details"] for row in seen}, {name: dict(says=details["says"]) for name, details in rows.items()})

    def test_a_model_has_its_own_claim_and_wording(self):
        row, = ask(TANK, "scipy", assumptions=["Constant rates."])["result"]["profiles"]["mathematical_possibility"]
        self.assertEqual(row["claim"], dict(
            id="answer", statement="Volume is at most 19 L", assumptions=["volume = 12 + 4*(inflow - 2)", "Constant rates."],
            domain=dict(inflow=dict(low=3, best=3.25, high=4)), units=dict(inflow="L/s", volume="L"), question="mathematical_possibility"))
        for message, response in {
                "Leave out statement": ask(TANK, statement="The tank never spills."),
                "interval cannot read a model": ask(TANK, "interval"),
                "no other solver parameters": ask(TANK, "z3", parameters=dict(model=TANK, z3={})),
                "Supply parameters.model": ask(TANK, "sympy", parameters=dict(sympy=TANK), statement="It fits."),
                "nonempty text": ask(TANK, "z3", parameters=dict(z3={}))}.items():
            with self.subTest(message=message):
                self.assertFalse(response["ok"])
                self.assertIn(message, response["message"])


if __name__ == "__main__":
    unittest.main()
