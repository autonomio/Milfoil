"""SimPy and PyMC code beside a small model: what it finds, what it may do and how it is held against the formula."""

import contextlib
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from formalgen import fuller_model, fuller_run, milfoil as solving
from formalgen.small_model import Model
from formalgen.solvers import Plain
from milfoil import agent
from milfoil.__main__ import main
from milfoil.inquiry import SOLVER_GUIDE, solver_bindings, solver_guide

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "examples/milfoil/fuller.json").read_text())
(POND, POND_CODE), (SALES, SALES_CODE) = ((claim["parameters"]["model"], claim["parameters"]["fuller"]) for claim in EXAMPLE["claims"])
WAIT = dict(quantities=dict(minutes_between=dict(low=2, high=3, unit="minutes"), minutes_to_serve=dict(low=1.25, high=1.8, unit="minutes")),
            result="average_wait", unit="minutes", claim=["<", 3], formula="minutes_to_serve**2/(minutes_between - minutes_to_serve)")


def request(model, **fuller):
    """One claim on one model, with code for some of its solvers."""
    parameters = dict(model=model) | (dict(fuller=fuller) if fuller else {})
    return dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=list(fuller) or ["simpy"])])])


def ask(model, **fuller):
    """The evidence for each solver, and the claim it answers."""
    response = agent.run(request(model, **fuller))
    if not response["ok"]:
        raise AssertionError(response["message"])
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return {row["solver"]: row for row in claim["evidence"]}, claim["claim"]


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


class FullerModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(solving, "FULLER", ("simpy", "pymc")))

    def simpy(self, model, code, **more):
        return ask(model, simpy=dict(code=code, **more))[0]["simpy"]

    def refused(self, words, model, **fuller):
        response = agent.run(request(model, **fuller))
        self.assertEqual((response["ok"], response.get("error")), (False, "invalid_request"))
        self.assertRegex(response["message"], words)

    def test_steps_that_feed_each_other_are_played_out_and_held_against_the_formula(self):
        row = ask(POND, **POND_CODE)[0]["simpy"]
        rng = np.random.default_rng(5)
        fish, growth, caught = np.full(100_000, 300.0), rng.uniform(0.4, 0.7, 100_000), rng.uniform(0.3, 0.45, 100_000)
        for _ in range(6):
            fish = fish + 200
            fish = (fish + growth * fish * (1 - fish / 1000)) * (1 - caught)
        details = row["details"]
        self.assertAlmostEqual(details["share"], (fish > 500).mean(), delta=0.05)
        self.assertAlmostEqual(details["average"], fish.mean(), delta=8)
        # The formula lets every year add as many fish as the first, so it allows none of this.
        self.assertGreater(details["allowed"][0], 1000)
        self.assertEqual((row["status"], details["outside"], details["small"]["status"]), ("inconclusive", True, "supported"))
        self.assertRegex(details["says"], "^Played out step by step, fish after six years is above 500 in 565 of 1,000 runs[.].* It hinges on share caught.*"
                                          "The formula alone gives over 99%, from .* The two disagree, so this counts as undecided[.]$")

    def test_two_rivals_stop_undercutting_when_their_prices_meet(self):
        model = dict(quantities=dict(cost=dict(low=1.6, high=2.1), weeks=dict(low=1, high=4)), result="price", unit="euros", claim=["<", 2],
                     formula="max(cost, 2.5 - 0.05*52/weeks/2)")
        row = self.simpy(model, """prices = [2.40, 2.60]
def bakery(me, other):
    while True:
        yield env.timeout(weeks)
        if prices[other] < prices[me] and prices[me] - 0.05 >= cost:
            prices[me] = prices[me] - 0.05
env.process(bakery(0, 1))
env.process(bakery(1, 0))
env.run(until=52)
price = min(prices)
""")
        self.assertEqual(row["details"]["spread"], [2.4, 2.4, 2.4])
        self.assertIn("in 0 of 1,000 runs. Every run gives 2.4 euros.", row["details"]["says"])

    def test_a_queue_with_breakdowns_uses_quantities_the_formula_left_out(self):
        rows, claim = ask(WAIT, simpy=dict(quantities=dict(time_between_failures=dict(low=1, high=3, unit="hours")), code="""till = PriorityResource(env, 1)
waits = []
def customer():
    came = env.now
    with till.request(priority=1) as turn:
        yield turn
        waits.append(env.now - came)
        yield env.timeout(exponential(minutes_to_serve))
def door():
    while True:
        yield env.timeout(exponential(minutes_between))
        env.process(customer())
def failures():
    while True:
        yield env.timeout(exponential(60 * time_between_failures))
        with till.request(priority=0) as down:
            yield down
            yield env.timeout(exponential(7.5))
env.process(door())
env.process(failures())
env.run(until=480)
average_wait = mean(waits)
"""))
        details = rows["simpy"]["details"]
        self.assertEqual((claim["domain"]["time_between_failures"], claim["units"]["time_between_failures"]), (dict(low=1.0, best=2.0, high=3.0), "hours"))
        # A separate simulation in plain Python gives 42% for this shop.
        self.assertAlmostEqual(details["share"], 0.42, delta=0.05)
        self.assertGreater(details["small"]["share"], details["share"] + 0.15)
        self.assertEqual(set(details["thirds"]), {"minutes_between", "minutes_to_serve", "time_between_failures"})

    def test_code_that_follows_the_formula_gives_the_formula_s_answer(self):
        row = self.simpy(WAIT, "average_wait = minutes_to_serve**2/(minutes_between - minutes_to_serve)")
        for key in ("share", "average", "spread", "thirds"):
            self.assertEqual(row["details"][key], row["details"]["small"][key], key)
        self.assertFalse(row["details"]["outside"])

    def test_a_trend_and_its_swing_are_learned_from_the_reported_months(self):
        first = agent.run(request(SALES, **SALES_CODE))
        claim, = (claim for group in first["result"]["profiles"].values() for claim in group)
        details = claim["evidence"][0]["details"]
        # What a textbook gives for the next point on a fitted line: 116.4, and a 70% chance of topping 115.
        x, y = np.arange(12), np.array(SALES_CODE["pymc"]["data"]["sales"])
        slope, start = np.polyfit(x, y, 1)
        self.assertAlmostEqual(details["average"], start + slope * 12, delta=0.4)
        self.assertAlmostEqual(details["after"], 0.70, delta=0.03)
        self.assertAlmostEqual(details["learned"]["monthly_rise"][0], slope, delta=0.05)
        self.assertRegex(details["says"], "^Before your results, the starting guesses in the code put the chance that sales next month is above 115 "
                                          "thousand euros at [0-9]+%[.] Your results on this case, 12 numbers in sales, moved it to (69|70|71)%[.] .*"
                                          "monthly rise at 2[.]8.* The formula alone gives 58%[.]$")
        self.assertIn("Reported sales: 82, 85, 91, 88, 94, 99, 97, 103, 104, 110, 108, 115", claim["claim"]["assumptions"])
        # The repeat finds the model already compiled. It must still match to the last digit.
        self.assertEqual(agent.run(request(SALES, **SALES_CODE)), first)

    def test_a_model_that_leaves_out_the_trend_is_not_believed(self):
        row = ask(SALES, pymc=dict(SALES_CODE["pymc"], code="""level = Normal("level", 100, 50)
spread = HalfNormal("monthly_swing", 20)
Normal("sales", level, spread, observed=data["sales"])
sales_next_month = Normal("next_month", level, spread)
"""))[0]["pymc"]
        self.assertEqual((row["status"], row["details"]["unlike_the_results"]), ("inconclusive", dict(sales=["trend"])))
        self.assertIn("seldom have the trend of sales, so this counts as undecided", row["details"]["says"])

    def test_the_form_draws_what_the_code_found_and_the_formula_keeps_only_its_numbers(self):
        model = solving.CARDS["simpy"].model
        module = sys.modules[model.__module__]
        def drawing(claim):
            evidence = model(claim)
            return replace(evidence, details=dict(evidence.details, shows=dict(runs=[1.5, 2.5])))
        with patch.object(module, model.__name__, drawing):
            row = self.simpy(WAIT, "average_wait = minutes_to_serve**2/(minutes_between - minutes_to_serve)")
        self.assertNotIn("shows", row["details"]["small"])
        self.assertEqual(row["details"]["small"]["share"], row["details"]["share"])

    def test_a_chance_is_read_from_the_runs_that_end_in_a_yes(self):
        def flood(claim):
            model = dict(quantities=dict(storms=dict(low=4, high=6), risk=dict(low=0.05, high=0.07)), result="chance_of_a_flood", claim=claim,
                         formula="1 - exp(-storms*risk)")
            return self.simpy(model, "chance_of_a_flood = 0\nfor storm in range(poisson(storms)):\n    if chance(risk):\n        chance_of_a_flood = 1")
        # About 26 in 100 years flood. A share of runs is no verdict here: 74% of them end without a flood.
        for claim, status in ((["<", 0.1], "counterexample"), (["<", 0.5], "supported"), ([">", 0.1], "supported"), (["<", 0.26], "inconclusive")):
            row = flood(claim)
            self.assertEqual(row["status"], status, claim)
            self.assertRegex(row["details"]["says"], "^Played out step by step, 2[0-9]{2} of 1,000 runs end in a yes, which puts chance of a flood at 0[.]2")

    def test_a_chance_in_percent_is_still_one_where_its_name_says_percent(self):
        # The words leave the unit out, as the name says it, but each run's 0 or 100 is still a no or a yes.
        flood = Model(dict(quantities=dict(risk=dict(low=0.05, high=0.07)), result="flood_percent", unit="percent", claim=["<", 50],
                           formula="100 * risk"))
        self.assertEqual(flood.unit, "")
        self.assertTrue(fuller_model._chance(flood, np.array([0.0, 100.0, 0.0])))

    def test_the_reader_is_told_what_only_the_formula_uses(self):
        row = self.simpy(WAIT, "average_wait = minutes_to_serve")
        self.assertRegex(row["details"]["says"], " Only the formula uses minutes between[.]$")

    def test_a_choice_stays_at_its_best_value_and_the_formula_steers_it(self):
        model = dict(quantities=dict(sold=dict(low=40, high=60), baked=dict(low=30, high=70, best=50, choice=True)), result="left_over", claim=["<", 5], formula="baked - sold")
        says = self.simpy(model, "left_over = baked - sold")["details"]["says"]
        self.assertRegex(says, "^With baked 50, played out step by step, left over is below 5 in .* By the formula, baked [0-9]+ gives the best odds")

    def test_what_the_code_may_not_do_is_refused_before_anything_runs(self):
        with patch.object(fuller_model, "_isolated", side_effect=AssertionError("ran")):
            for code, words in {
                "import os\naverage_wait = 1": "leave imports out", "average_wait = open('x')": "open is not available", "average_wait = env.__class__": "__class__ is not available",
                "average_wait = env._queue": "_queue is not available", "average_wait = (lambda: 1)()": "call a function by its name", "average_wait = sorted([1], key=lambda x: x)": "key is not an argument that can be named", "x = [lambda: 1]\naverage_wait = 1": "Lambda is not available", "average_wait = f'{env}'": "JoinedStr is not available",
                "average_wait = '{0.a}'.format(env)": "[.]format is not available", "class A: pass\naverage_wait = 1": "ClassDef is not available", "average_wait = _step(-9)": "_step is not available",
                "average_wait = simpy.Resource(env, 1)": "write Resource instead of simpy.Resource", "average_wait = getattr(env, 'now')": "getattr is not available",
                "try:\n    x = 1\nexcept:\n    x = 2\naverage_wait = x": "except works with Interrupt only", "average_wait = 1 +": "Python cannot read the code", "yield 1\naverage_wait = 1": "outside function",
                "wait = 1": "never sets average_wait", "average_wait = " + "[" * 40 + "1" + " for a in [1]]" * 40: "nested too deeply",
            }.items():
                with self.subTest(code=code[:40]):
                    self.refused(words, WAIT, simpy=dict(code=code))
            for code in ("average_wait = data['x'].tofile('y')", "average_wait = Normal('a', 0, 1).eval()", "average_wait = Normal('a', 0, 1, transform=1)", "average_wait = Normal.dist(0, 1)"):
                with self.subTest(code=code):
                    self.refused("not available|cannot be named|can be named", WAIT, pymc=dict(code=code, data=dict(x=[1, 2])))

    def test_mistakes_beside_the_code_are_explained(self):
        good = dict(code="average_wait = 1")
        self.refused("must be a list of reported numbers", WAIT, pymc=dict(good, data=dict(x=["a"])))
        self.refused("Put the reported numbers beside the code in 1 to 20 named lists", WAIT, pymc=good)
        self.refused("minutes_between is already in the model", WAIT, simpy=dict(good, quantities=dict(minutes_between=dict(low=1, high=9))))
        self.refused("monthly_swing differs each time.*Draw it where it is used", SALES, simpy=dict(code="sales_next_month = level_now + monthly_rise + monthly_swing"))
        self.refused("takes steps for simpy or code for simpy or pymc", WAIT, scipy=good)
        self.refused("Line 1: data has no y, only x", WAIT, pymc=dict(code="Normal('x', 0, 1, observed=data['y'])\naverage_wait = 1", data=dict(x=[1, 2])))
        lone = request(WAIT, simpy=good)
        lone["claims"][0]["stages"] = [dict(solvers=["pymc"])]
        self.assertIn("each scheduled on the same claim", agent.run(lone)["message"])
        # A quantity given twice in the same way does no harm, and one that differs each time may share its name with a draw.
        self.assertEqual(self.simpy(WAIT, "average_wait = minutes_between", quantities=dict(minutes_between=dict(low=2, high=3)))["status"], "supported")
        self.assertNotIn("error", self.simpy(SALES, "monthly_swing = normal(0, 3)\nsales_next_month = level_now + monthly_rise + monthly_swing")["details"])

    def test_code_that_never_ends_or_fails_is_an_error_with_a_reason(self):
        with patch.object(fuller_model, "SECONDS", 3):
            for code, words in {
                "while True:\n    x = 1\naverage_wait = x": "Stopped after 200,000 steps in run 1",
                "def f():\n    while True:\n        try:\n            yield env.timeout(0)\n        except Interrupt:\n            pass\nenv.process(f())\nenv.run()\naverage_wait = 1": "Stopped after 200,000 steps",
                "average_wait = 7 ** 7 ** 9 % 10": "stopped after 3 seconds of computing", "average_wait = [1, 2]": "must end as one number", "def f():\n    average_wait = 1\nf()": "outside any function",
                # The work inside a built-in is counted too, one step for each item it walks, so steps stop it, not seconds.
                "average_wait = sum(range(10 ** 9)) * 0 + 1": "Stopped after 200,000 steps in run 1",
                "x = [0] * 300000\nx.sort()\naverage_wait = 1": "Stopped after 200,000 steps in run 1",
                "average_wait = len(list(zip(range(10 ** 9), range(10 ** 9))))": "Stopped after 200,000 steps in run 1",
                "def f():\n    yield env.timeout(1)\n    x = [1][5]\nenv.process(f())\nenv.run()\naverage_wait = 1": "Line 3: IndexError", "average_wait = mean([])": "no number in 1,000 of 1,000 runs",
            }.items():
                with self.subTest(code=code[:40]):
                    row = self.simpy(WAIT, code)
                    self.assertEqual(row["status"], "error")
                    self.assertRegex(row["details"]["error"], f"^The simpy code failed[.] .*{words}.* or leave it out if it failed before$")

    def test_a_process_that_takes_too_much_memory_is_stopped(self):
        with patch.object(fuller_model, "MEMORY", 200 << 20):
            # Doubling a list walks no built-in, so only memory stops it.
            row = self.simpy(WAIT, "x = [0]\nfor i in range(28):\n    x = x + x\n    y = x + x\naverage_wait = len(x)")
        self.assertRegex(row["details"]["error"], "GB of memory")

    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the watch read memory through ps, which a sandbox refuses to start. libproc is read instead. The lists
        # come to about 400 MB, and the code ends by itself where nothing stops it.
        with patch.object(fuller_model, "MEMORY", 100 << 20), refused_ps(fuller_model):
            row = self.simpy(WAIT, "x = [0]\nfor i in range(24):\n    x = x + x\n    y = x + x\naverage_wait = len(x)")
        self.assertRegex(row["details"].get("error", ""), "GB of memory")

    def test_the_code_runs_without_this_process_s_settings(self):
        seen = {}

        def start(command, **options):
            seen.update(options["env"], command=command)
            raise ValueError("enough")
        with patch.dict(os.environ, SECRET_KEY="hidden"), patch.object(fuller_model.subprocess, "Popen", start):
            self.assertIn("enough", self.simpy(WAIT, "average_wait = 1")["details"]["error"])
        self.assertNotIn("SECRET_KEY", seen)
        self.assertNotEqual(seen["HOME"], os.environ.get("HOME"))
        self.assertIn("-P", seen["command"])

    def test_a_built_in_takes_a_step_for_each_item_it_walks(self):
        step = fuller_run._counter()
        self.assertEqual(step(0, range(5)), range(5))  # What it walks comes back as it was, counted.
        self.assertEqual(list(step(0, zip("ab", "cd"))), [("a", "c"), ("b", "d")])
        self.assertIs(step(0, 2.5), 2.5)  # A number walks nothing.
        for given in (range(fuller_run.STEPS + 1), range(10 ** 20), zip(range(10 ** 9), range(10 ** 9))):
            with self.subTest(given=given), self.assertRaises(fuller_run.Stopped):
                fuller_run._counter()(0, given)
        # Code within the limit runs as before: a loop of 1,000 passes over a sum of 100 values each time.
        self.assertNotIn("error", self.simpy(WAIT, "x = list(range(100))\nfor i in range(1000):\n    y = sum(x)\naverage_wait = 1")["details"])

    def test_a_spread_past_1e154_is_still_a_spread(self):
        # 4,000 runs that all give -4e300: their spread is 0, though its squares would overflow, and the formula's -1
        # lies far from them, so the two disagree.
        m = Model(dict(quantities=dict(x=dict(low=0, high=1)), result="kept", formula="0 * x - 1", claim=[">=", -1])).decided()
        self.assertEqual(fuller_model._luck(np.full(4000, -4e300)), 0.0)
        self.assertTrue(fuller_model._allowed(m, np.full(4000, -4e300), False)[0]["outside"])
        self.assertAlmostEqual(fuller_model._luck(np.array([3e300, -3e300])) / 1e300, 3 * 1.25 * 3 / 2 ** 0.5)
        # Results without an end could be anywhere: nothing says they agree with the formula.
        self.assertEqual(fuller_model._luck(np.array([1.0, np.inf])), float("inf"))
        self.assertTrue(fuller_model._allowed(m, np.array([-1.0, np.inf]), False)[0]["outside"])

    def test_rounding_never_decides_a_comparison(self):
        price = 2.60 - 0.05 - 0.05 - 0.05 - 0.05
        self.assertLess(2.40, price)
        for kinds, parts, truth in ((("Lt",), (2.40, price), False), (("LtE",), (price, 2.40), True), (("Eq",), (price, 2.40), True), (("NotEq",), (price, 2.40), False),
                                    (("Lt", "Lt"), (1, 2, 3), True), (("Lt", "Lt"), (1, 2, 2), False), (("In",), (1, [1]), True), (("Is",), (None, None), True)):
            self.assertIs(fuller_run.compare(kinds, *parts), truth, (kinds, parts))


class WhereItRunsTests(unittest.TestCase):
    def test_it_is_off_unless_this_computer_s_own_desk_or_command_line_turns_it_on(self):
        self.assertEqual(solving.FULLER, ())
        response = agent.run(request(POND, **POND_CODE))
        self.assertEqual((response["ok"], response["error"]), (False, "invalid_request"))
        self.assertIn("only on a local desk or the command line", response["message"])
        # Off here, a solver that runs only on this computer is left out as well, like the code beside the model. A card's
        # own guide still comes wherever its solver runs, but not when and how to write code beside the model.
        anywhere = {name: says for name, says in SOLVER_GUIDE.items() if solving.CARDS[name].hosted}
        guides = {name: solving.CARDS[name].guide for name in ("simpy", "pymc") if solving.CARDS[name].guide}
        bindings = solver_bindings(["simpy", "pymc"])
        # Input in a card's own plain shape is parsed and never evaluated, so its format comes here too, and only that.
        plain = {name: solving.CARDS[name].code.plain.format for name in ("simpy", "pymc") if solving.CARDS[name].code.plain}
        self.assertEqual(bindings.pop("fuller", {}), plain)
        self.assertEqual((solver_guide(), list(bindings), bindings.get("guides", {})), (anywhere, ["model"] + ["guides"] * bool(guides), guides))
        with patch.object(solving, "main", lambda argv: solving.FULLER):
            self.assertEqual(sorted(main([])), sorted(solving.CODE) if os.name == "posix" else [])
        self.assertEqual(solving.FULLER, ())  # On only while a command runs.
        hosted = "import milfoil.hosted\nfrom formalgen import milfoil\nprint(milfoil.FULLER)"
        run = subprocess.run([sys.executable, "-c", hosted], capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout.splitlines()[-1], "()")

    def test_a_desk_that_takes_code_tells_the_agent_and_the_picker(self):
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            self.assertEqual(list(solver_bindings(["sympy", "simpy"])["fuller"]), ["simpy"])
            self.assertNotIn("fuller", solver_bindings(["sympy", "coolprop"]))
            guide = solver_guide()
        for name in ("simpy", "pymc"):
            always, also, *cannot = guide[name]
            self.assertTrue(also.startswith("Can also "))
            self.assertEqual([always, *cannot], SOLVER_GUIDE[name])
        self.assertEqual(guide["z3"], SOLVER_GUIDE["z3"])

    def test_input_in_a_plain_shape_of_its_own_is_taken_on_every_desk_and_code_only_where_code_runs(self):
        name = next(name for name in solving.CODE if not solving.CARDS[name].code.plain)
        one = solving.CARDS[name]
        # Without a plain shape of its own, a card takes nothing beside the model where code does not run, and the refusal
        # speaks of code only where code was sent.
        with self.assertRaisesRegex(ValueError, f"^{one.library} takes nothing beside the model on this desk. Leave fuller out$"):
            solving._check_fuller({name: {"steps": {}}}, {name})
        with self.assertRaisesRegex(ValueError, "^Code beside a model runs only on a local desk or the command line. Leave fuller out$"):
            solving._check_fuller({name: {"code": "x = 1"}}, {name})
        plain = Plain(field="table", format='{"table":[...]}. A table of steps.', reads=lambda value, quantities: [])
        with patch.dict(solving.CARDS, {name: replace(one, code=replace(one.code, plain=plain))}):
            # Never evaluated, so a desk that refuses code still tells the agent about it, and takes it.
            self.assertEqual(solver_bindings([name])["fuller"], {name: plain.format})
            solving._check_fuller({name: {"table": []}}, {name})
            with self.assertRaisesRegex(ValueError, "^Code beside a model runs only on a local desk or the command line. Send table in its place"):
                solving._check_fuller({name: {"code": "x = 1"}}, {name})
            with self.assertRaisesRegex(ValueError, f"^fuller takes (.* or )?table for {name}( or .*)?, each scheduled on the same claim$"):
                solving._check_fuller({name: {"table": []}}, set())
            with patch.object(solving, "FULLER", (name,)):
                self.assertEqual(solver_bindings([name])["fuller"], {name: f"{plain.format} In place of table: {one.code.format}"})
                solving._check_fuller({name: {"code": "x = 1"}}, {name})
        self.assertNotIn("fuller", solver_bindings([name]))


if __name__ == "__main__":
    unittest.main()
