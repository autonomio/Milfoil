"""PyMC: what you believed before your results, what moved it and what to believe now, and the draws it hands the page."""

import ast
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from formalgen import fuller_model, milfoil as solving
from formalgen.solvers import _pymc_draws as draws
from formalgen.solvers.pymc import ENOUGH, FORMAT, SHOWN, _diagnosed, _moved, _observed, _picked
from milfoil import agent

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples/milfoil/fuller.json").read_text())
SALES, SALES_CODE = (EXAMPLE["claims"][1]["parameters"][key] for key in ("model", "fuller"))
SHIFT = dict(quantities=dict(early=dict(low=0, high=1), split=dict(low=0, high=1)), result="lead", formula="early - split", claim=[">", 0],
             data=[dict(of="early", yes=8, total=10), dict(of="split", yes=7, total=10)])
TILL = dict(quantities=dict(seconds_to_serve=dict(low=75, high=110, unit="s"), minutes_between_customers=dict(low=2, high=3, unit="minutes")),
            result="average_wait", unit="minutes", claim=["<", 3], formula="(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
            **{"while": ["seconds_to_serve/60 < minutes_between_customers"]})
# Results so tight that only about 300 of the draws from before them explain each one on its own.
TIGHT = dict(quantities=dict(old_share=dict(low=0, high=1), new_share=dict(low=0, high=1)), result="gain", formula="new_share - old_share",
             claim=[">", 0], data=[dict(of="old_share", yes=2950, total=10000), dict(of="new_share", yes=3000, total=10000)])
# The result that moves the odds has 57 draws' worth on its own. The other one pulls the other way.
DROPPED = dict(quantities=dict(faulty_share=dict(low=0, high=1), pass_share=dict(low=0, high=1)), result="margin",
               formula="pass_share - faulty_share", claim=[">", 0.5], data=[dict(of="faulty_share", yes=2, total=2000), dict(of="pass_share", yes=5, total=10)])


def twenty():
    """Twelve parts and twenty results of 200 measurements each, whose own odds differ by less than the draws can tell."""
    parts, rng = [f"part_{i}" for i in range(12)], np.random.default_rng(7)
    return dict(quantities={name: dict(low=0, high=10, unit="kg") for name in parts}, result="total_weight", unit="kg", formula=" + ".join(parts),
                claim=[">", 60], data=[dict(of=parts[i % 12], values=[round(float(v), 3) for v in rng.normal(5 + 0.1 * (i % 12), 2, 200)])
                                       for i in range(20)])


def ask(model, **fuller):
    """PyMC's evidence on one claim."""
    parameters = dict(model=model) | (dict(fuller=fuller) if fuller else {})
    response = agent.run(dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=["pymc"])])]))
    if not response["ok"]:
        raise AssertionError(response["message"])
    row, = (row for group in response["result"]["profiles"].values() for claim in group for row in claim["evidence"])
    return row


def truncated(dist, low, high):
    """A distribution kept between low and high, as weights on a fine grid."""
    grid = np.linspace(low, high, 20001)
    density = dist.pdf(grid)
    return grid, density / density.sum()


def mean_of(values, low, high):
    """The true value behind measurements with an unknown spread, kept inside a range: Student t."""
    from scipy import stats

    values = np.asarray(values, float)
    return truncated(stats.t(len(values) - 1, values.mean(), values.std(ddof=1) / np.sqrt(len(values))), low, high)


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats"), "needs the solvers extra")
class SentenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shift, cls.till = ask(SHIFT), ask(TILL)

    def test_it_says_the_odds_before_what_moved_them_and_where_they_stand_now(self):
        details = self.shift["details"]
        # Uniform before the results: early - split > 0 holds half the time. Each result alone is a Beta posterior against a
        # uniform other: 8 of 10 leaves P(early > split) = E[early] = 9/12, and 7 of 10 leaves P(split < early) = 1 - 8/12.
        self.assertAlmostEqual(details["before"], 0.5, delta=0.01)
        self.assertAlmostEqual(details["each_result_alone"][0], 9 / 12, delta=0.02)
        self.assertAlmostEqual(details["each_result_alone"][1], 1 - 8 / 12, delta=0.02)
        # After both results the odds are 68.23% exactly. They come from the sampler's chain, which differs from one
        # computer to the next, so they are held to the exact answer and not to this computer's number. Before and each
        # result alone come from the draws before the results, which are the same everywhere.
        self.assertAlmostEqual(details["after"], 0.682, delta=0.03)
        self.assertRegex(details["says"], "^Before your results, your ranges put the chance that lead is above 0 at 50%[.] "
                                          "Your results on this case, 8 of 10 for early and 7 of 10 for split, moved it to [0-9]+%[.] "
                                          "On its own, 8 of 10 for early would give 7[45]%, "
                                          "and 7 of 10 for split would give 3[34]%[.] Lead averages .* It takes for granted that before the results "
                                          "every value in your ranges was as likely as the next, that the results come from this case and none was "
                                          "left out, and that each try had the same chance, whatever the others did[.]$")

    def test_without_results_it_says_nothing_has_moved_the_odds_and_what_to_measure(self):
        self.assertEqual(self.till["status"], "inconclusive")
        self.assertRegex(self.till["details"]["says"], "^Before any results, your ranges put the chance that average wait is below 3 minutes "
                                                       "at 6[0-9]%[.] Nothing reported on this case has moved it yet[.] Measure seconds to serve "
                                                       "first[.] .* It takes for granted that every value in your ranges is as likely as the next[.]$")

    def test_the_draws_give_back_its_odds_and_the_hundred_on_show(self):
        for row, count in ((self.shift, 4000), (self.till, 5000)):
            shows = row["details"]["shows"]
            self.assertEqual((shows["count"], shows["enough"], len(shows["show"])), (count, ENOUGH, SHOWN))
            # What each draw is worth: the chain's effective draws shared among those sent, whatever this computer's chain.
            effective = row["details"].get("effective_draws", count)
            self.assertLess(abs(shows["worth"] - min(1, effective / count)), 2e-3)
            self.assertTrue(0 < shows["worth"] <= 1)
            seen = draws.weigh(shows, 1.0)
            self.assertLessEqual(abs(seen["odds"] - row["details"].get("after", row["details"]["before"])), 0.5 / count)
            self.assertEqual(seen["show"], shows["show"])
            values, holds = draws.unpack(shows)
            self.assertEqual(list(values), [column["name"] for column in shows["columns"]])
            # Whether the claim holds is sent, not worked out again: a draw within one step of the limit could read the other way.
            self.assertGreater(np.mean(holds == (values[shows["columns"][-1]["name"]] > 0 if row is self.shift else
                                                 values["average_wait"] < 3)), 0.999)
        self.assertEqual(self.shift["details"]["shows"]["seen"], ["8 of 10 for early", "7 of 10 for split"])
        before = self.shift["details"]["shows"]["before"]
        self.assertEqual((before["odds"], len(before["results"]), len(before["holds"])), (self.shift["details"]["before"], SHOWN, SHOWN))
        self.assertEqual(self.till["details"]["shows"]["columns"][0], dict(low=75, high=110, best=92.5, unit="s", name="seconds_to_serve"))

    def test_the_draws_stay_near_45_kb_however_many_unknowns_there_are(self):
        # The desk keeps each check's details.shows in the thread. A turn may ask PyMC twelve times, and the page fetches
        # the thread again at each revision. With twelve unknowns and no results, PyMC sends 1,153 of its 20,000 draws.
        twelve = [f"part_{i}" for i in range(12)]
        rows = [self.shift, self.till, ask(dict(quantities={name: dict(low=0, high=10, unit="kg") for name in twelve}, result="total_weight",
                                                unit="kg", formula=" + ".join(twelve), claim=[">", 60]))]
        for row in rows:
            self.assertLess(len(json.dumps(row["details"]["shows"])), 46_000, row["details"]["says"])
        self.assertEqual([row["details"]["shows"]["count"] for row in rows], [4000, 5000, 1153])

    def test_fewer_draws_sent_still_give_its_odds_and_say_how_many_pymc_drew(self):
        # n unknowns from 0 to 10 and their sum, with no results: with four columns or more, fewer draws are sent.
        for n in (3, 4, 6, 12):
            names = [f"part_{i}" for i in range(n)]
            details = ask(dict(quantities={name: dict(low=0, high=10) for name in names}, result="total", formula=" + ".join(names),
                               claim=[">", 5 * n + 1.3]))["details"]
            shows = details["shows"]
            self.assertEqual((shows["drawn"], shows["odds"]), (20_000, details["before"]))
            self.assertLess(shows["count"], shows["drawn"])
            self.assertLessEqual(abs(draws.weigh(shows, 1.0)["odds"] - details["before"]), 0.5 / shows["count"], n)

    def test_a_reading_weighed_on_the_page_gives_what_pymc_learns_from_it(self):
        shows = self.shift["details"]["shows"]
        values, _ = draws.unpack(shows)
        weighed = draws.weigh(shows, draws.ring(values["early"], 0.9, 0.05))
        learned = ask(SHIFT | dict(data=[*SHIFT["data"], dict(of="early", values=[0.9], sd=0.05)]))["details"]["after"]
        self.assertGreater(weighed["worth"], ENOUGH)
        self.assertAlmostEqual(weighed["odds"], learned, delta=0.03)
        # A reading so sharp that fewer than 200 draws' worth fit it gives no odds: PyMC has to draw again.
        self.assertEqual(draws.weigh(shows, draws.ring(values["early"], 0.9, 0.001))["odds"], None)
        till = self.till["details"]["shows"]
        values, _ = draws.unpack(till)
        # Without results, a ring is a measurement the small model takes as values with an sd, so both must agree.
        weighed = draws.weigh(till, draws.ring(values["seconds_to_serve"], 80, 3))
        learned = ask(TILL | dict(data=[dict(of="seconds_to_serve", values=[80], sd=3)]))["details"]["after"]
        self.assertAlmostEqual(weighed["odds"], learned, delta=0.03)

    def test_the_same_question_gives_the_same_draws(self):
        self.assertEqual(json.dumps(ask(SHIFT)), json.dumps(self.shift))

    def test_after_a_restart_it_gives_the_same_evidence_byte_for_byte(self):
        # A new process reads back the sampler this one compiled and left on disk.
        script = f"import json, sys\nsys.path.insert(0, {str(ROOT / 'tests')!r})\nfrom test_solver_pymc import SHIFT, ask\nprint(json.dumps(ask(SHIFT)))"
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT, timeout=600)
        self.assertEqual(done.stdout.strip(), json.dumps(self.shift), done.stderr[-2000:])

    def test_what_is_usual_can_be_put_in_without_running_pymc_again(self):
        till = self.till["details"]["shows"]
        values, _ = draws.unpack(till)
        five = [80, 86, 90, 95, 104]
        self.assertGreater(draws.covered(five, 75, 110), 0.95)
        weighed = draws.weigh(till, draws.usual(values["seconds_to_serve"], five))
        # The same by plain counting: what is usual drawn by its own five points, the other quantity even.
        rng = np.random.default_rng(3)
        serve = np.interp(rng.random(400_000), [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1], [74, 80, 86, 90, 95, 104, 113])
        between = rng.uniform(2, 3, serve.size)
        inside = (serve >= 75) & (serve <= 110) & (serve / 60 < between)
        wait = (serve / 60) ** 2 / (between - serve / 60)
        self.assertAlmostEqual(weighed["odds"], np.mean(wait[inside] < 3), delta=0.02)
        low, high = draws.room(till)
        self.assertLess(low, weighed["odds"])
        self.assertLess(weighed["odds"], high)


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats"), "needs the solvers extra")
class OnItsOwnTests(unittest.TestCase):
    """A result's own odds are said only where about 2,000 draws' worth stand behind each, and only for results that pull
    clearly more than the rest. Otherwise the sentence names every result, plainly."""

    def plainly(self, model, said):
        details = ask(model)["details"]
        self.assertRegex(details["says"], f"^Before your results, your ranges put the chance that .* at [0-9]+%[.] Your results on this case, "
                                          f"{said}, moved it to [a-z0-9 ]+%[.] ")
        self.assertNotIn("On its own", details["says"])
        return details["each_result_alone"]

    def test_results_too_tight_for_the_draws_are_named_plainly(self):
        # On its own, each would give 30.0% and 70.5% exactly. The draws had 302 and 322 draws' worth for them, and gave 28% and 65%.
        self.assertEqual(self.plainly(TIGHT, "2,950 of 10,000 for old share and 3,000 of 10,000 for new share"), [None, None])

    def test_the_result_that_moved_the_odds_is_never_left_out(self):
        # 2 of 2,000 on its own gives 49.9%, and moved the odds from 13% to 51%. The other, named alone before, gives 5.6%.
        alone = self.plainly(DROPPED, "2 of 2,000 for faulty share and 5 of 10 for pass share")
        self.assertIsNone(alone[0])
        self.assertAlmostEqual(alone[1], 0.0564, delta=0.02)

    def test_results_whose_own_odds_differ_by_less_than_the_draws_can_tell_are_named_plainly(self):
        alone = self.plainly(twenty(), "200 measurements of part 0 averaging 4.736, 200 measurements of part 1 averaging 4.941, "
                                       "200 measurements of part 2 averaging 4.82 and 17 more")
        self.assertEqual(alone, [None] * 20)

    def test_results_are_named_first_only_where_they_pull_more_than_the_draws_can_be_off(self):
        rows = [dict(of=name, yes=3, total=10) for name in ("first", "second", "third")]
        said = SimpleNamespace(data=rows)
        moved = lambda *alone: _moved(said, alone, 0.5, 0.7)  # noqa: E731
        # Every result is said first, and then the own odds of those set apart.
        plain = "Your results on this case, 3 of 10 for first, 3 of 10 for second and 3 of 10 for third, moved it to 70%."
        # Two set clearly apart from the third: both are named, in the order reported, since they pull alike.
        self.assertEqual(moved((0.62, 0.011), (0.61, 0.011), (0.52, 0.011)), f"{plain} On its own, "
                         "3 of 10 for first would give 62%, and 3 of 10 for second would give 61%.")
        self.assertEqual(moved((0.61, 0.011), (0.62, 0.011), (0.52, 0.011)), f"{plain} On its own, "
                         "3 of 10 for first would give 61%, and 3 of 10 for second would give 62%.")
        # One set clearly apart: that one alone.
        self.assertEqual(moved((0.55, 0.01), (0.8, 0.01), (0.54, 0.01)), f"{plain} On its own, "
                         "3 of 10 for second would give 80%.")
        # None set apart, or one result's own odds unknown: every result, plainly, and nothing more.
        self.assertEqual(moved((0.62, 0.011), (0.61, 0.011), (0.6, 0.011)), plain)
        self.assertEqual(moved((0.9, 0.01), None, (0.52, 0.01)), plain)

    def test_a_result_it_does_not_name_is_still_said(self):
        # The reviewer's case: a*b above 0.5, with 90 of 100 for a and 59 of 100 for b. Exactly, the odds are 15.3% before,
        # 43.9% with a alone, 14.6% with b alone and 70.1% with both. The draws gave 15.6%, 45.5%, 14.3% and 70.6%. Only a
        # pulls far enough on its own to be named, and b, which decides the answer together with it, is said as well.
        said = SimpleNamespace(data=[dict(of="a", yes=90, total=100), dict(of="b", yes=59, total=100)])
        self.assertEqual(_moved(said, [(0.455207, 0.011), (0.143466, 0.008)], 0.156, 0.70575),
                         "Your results on this case, 90 of 100 for a and 59 of 100 for b, moved it to 71%. "
                         "On its own, 90 of 100 for a would give 46%.")


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats"), "needs the solvers extra")
class HandedOverTests(unittest.TestCase):
    def test_code_beside_the_model_hands_over_its_own_unknowns(self):
        with patch.object(solving, "FULLER", ("pymc",)):
            row = ask(SALES, **SALES_CODE)
        details = row["details"]
        shows = details["shows"]
        self.assertEqual([column["name"] for column in shows["columns"]],
                         ["level_in_first_month", "monthly_rise", "monthly_swing", "sales_next_month"])
        self.assertTrue(all(column.get("own") for column in shows["columns"][:3]))
        self.assertLessEqual(abs(draws.weigh(shows, 1.0)["odds"] - details["after"]), 0.5 / shows["count"])
        values, _ = draws.unpack(shows)
        self.assertAlmostEqual(float(np.mean(values["monthly_rise"])), details["learned"]["monthly_rise"][0], delta=0.01)
        self.assertIn("It takes for granted the rules and starting guesses in the code, and that no reported number was left out. "
                      "The formula alone gives 58%.", details["says"])
        # The form draws what the code found, and reads the formula's odds from the small model's numbers: here from before,
        # because the results sit beside the code and not in the small model.
        self.assertNotIn("shows", details["small"])
        self.assertEqual(round(details["small"].get("after", details["small"]["before"]) * 100), 58)

    def test_code_beside_the_model_names_only_the_lists_it_observes(self):
        # PyMC's own example of groups. route only says which group each number of minutes came from.
        model = dict(quantities=dict(usual_minutes=dict(low=25, high=55, unit="minutes"),
                                     daily_swing=dict(low=-8, high=8, unit="minutes", each_time=True)),
                     result="minutes_tomorrow", unit="minutes", formula="usual_minutes + daily_swing", claim=["<", 45])
        code = FORMAT.split(":\n", 1)[1]
        with patch.object(solving, "FULLER", ("pymc",)):
            details = ask(model, pymc=dict(code=code, data={"minutes": [31, 35, 29, 44, 47, 41], "route": [0, 0, 0, 1, 1, 1]}))["details"]
        self.assertRegex(details["says"], "^Before your results, the starting guesses in the code put the chance that .* at [0-9]+%[.] "
                                          "Your results on this case, 6 numbers in minutes, moved it to [0-9]+%[.] ")
        self.assertEqual(details["shows"]["seen"], ["6 numbers in minutes"])
        # Through a name set from the list, too.
        tree = ast.parse('seen = data["minutes"]\nNormal("minutes", route[data["route"]], swing, observed=seen)')
        self.assertEqual(_observed(list(ast.walk(tree)), {"minutes": [], "route": []}), ["minutes"])

    def test_a_choice_hands_over_its_odds_at_each_step(self):
        price = dict(low=25, high=40, best=32.5, unit="EUR", choice=True)
        model = dict(quantities=dict(price=price, people=dict(low=8, high=14), clay=dict(low=6, high=9)), result="profit", unit="EUR",
                     formula="people*(price - clay) - 180", claim=[">=", 150], data=[dict(of="people", values=[9, 10, 9, 11, 10])])
        details = ask(model)["details"]
        steps = details["shows"]["choices"]["price"]
        self.assertEqual([value for value, _ in steps], np.linspace(25, 40, 11).tolist())
        self.assertEqual(dict(steps)[32.5], details["after"])
        self.assertEqual(dict(steps)[40], details["choices"]["price"]["best"]["chance"])
        self.assertNotIn("price", [column["name"] for column in details["shows"]["columns"]])


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats"), "needs the solvers extra")
class DiagnosticsTests(unittest.TestCase):
    def test_it_never_loads_matplotlib(self):
        # The whole of ArviZ loads matplotlib, whose font cache can fail on a busy Mac. Code beside the model is learned
        # here in this process, so that what it loads can be seen too. The check against a published posterior loads the
        # same statistics, without its 30-second fit.
        script = f"""
import json, sys
from importlib import import_module
from unittest.mock import patch
from formalgen import fuller_model, milfoil as solving, solver_posterior
from formalgen.solvers import card
for name in ("pymc", "numpy", solver_posterior._STATISTICS):
    import_module(name)
sys.path.insert(0, {str(ROOT / "tests")!r})
from test_solver_pymc import SALES, SALES_CODE, SHIFT, ask

def here(job):
    return json.loads(json.dumps(card(job["solver"]).code.work(json.loads(json.dumps(job)))))

assert ask(SHIFT)["details"]["after"]
with patch.object(solving, "FULLER", ("pymc",)), patch.object(fuller_model, "_isolated", here):
    assert ask(SALES, **SALES_CODE)["details"]["learned"]
print(sorted(name for name in sys.modules if name.split(".")[0] in ("matplotlib", "arviz", "arviz_plots")))
"""
        run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=900)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.assertEqual(run.stdout.splitlines()[-1], "[]")

    def test_where_the_draws_do_not_settle_it_still_says_what_you_believed_before(self):
        always = solving.CARDS["pymc"].always
        self.assertTrue(always.startswith("Always says what you believed before your results and, once its draws settle, "), always)
        unsettled = "Learning from your results did not settle, so what to believe after them is left out."
        with patch("formalgen.solvers.pymc._settled", return_value=(1.3, 4000.0)):
            row = ask(SHIFT)
        self.assertEqual((row["status"], row["details"]["says"]),
                         ("inconclusive", f"Before your results, your ranges put the chance that lead is above 0 at 50%. {unsettled}"))
        # Code beside the model, its process stood in for: half of its draws from before the results are above 115.
        got = dict(before=[110.0, 120.0] * 2000, after=[116.0] * 4000, r_hat=1.3, effective_draws=4000.0, odd={}, learned={}, drawn={})
        with patch.object(solving, "FULLER", ("pymc",)), patch.object(fuller_model, "_isolated", return_value=got):
            row = ask(SALES, **SALES_CODE)
        self.assertEqual((row["status"], row["details"]["says"]), ("inconclusive", "Before your results, the starting guesses in the code put the "
                                                                   f"chance that sales next month is above 115 thousand euros at 50%. {unsettled}"))

    def test_its_own_diagnostics_agree_with_arviz(self):
        import arviz_stats

        rng = np.random.default_rng(1)
        for chains in (rng.normal(size=(4, 1000)), np.cumsum(rng.normal(size=(4, 1000)), axis=1) * 0.2 + rng.normal(size=(4, 1000)),
                       rng.normal(size=(4, 999)) + np.arange(4)[:, None] * 0.3, rng.integers(0, 5, size=(4, 1000)).astype(float)):
            for mine, theirs in zip(_diagnosed(chains), (arviz_stats.rhat(chains), arviz_stats.ess(chains))):
                self.assertAlmostEqual(mine / float(theirs), 1, places=9)

    def test_the_hundred_on_show_stand_at_each_hundredth(self):
        results = np.random.default_rng(2).normal(size=4000)
        picks = _picked(results)
        self.assertEqual(np.sort(results)[(np.arange(100) * 40 + 20)].tolist(), results[picks].tolist())
        heavy = np.where(results > 0, 3.0, 1.0)
        self.assertGreater(np.mean(results[_picked(results, heavy)] > 0), 0.7)

    def test_what_a_stranger_says_is_usual_keeps_its_share_below_each_of_the_five_points(self):
        grid = np.linspace(-100, 300, 400_001)

        def below(five):
            weight = draws.usual(grid, five)
            return [float(weight[grid < point].sum() / weight.sum()) for point in five]
        for five in ([-9, -3.5, 0, 3.5, 10], [80, 86, 90, 95, 104], [1, 2, 5, 8, 20]):
            np.testing.assert_allclose(below(five), [0.05, 0.25, 0.5, 0.75, 0.95], atol=2e-3, err_msg=str(five))
        self.assertEqual(draws.usual(np.array([-0.5]), [1, 2, 5, 8, 20]).tolist(), [0.0], "A spread of counts never goes below 0")
        # The cases at exactly 0 have no draws to stand on: the rest keep their shares among themselves.
        np.testing.assert_allclose(below([0, 1, 2, 4, 9]), [0, 0.2 / 0.95, 0.45 / 0.95, 0.7 / 0.95, 0.9 / 0.95], atol=2e-3)


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats"), "needs the solvers extra")
class WorkedQuestionTests(unittest.TestCase):
    """Eight questions from different fields. Each has a second answer worked out exactly, without PyMC."""

    def agrees(self, model, exact, words=None):
        row = ask(model)
        self.assertAlmostEqual(row["details"]["after"], exact, delta=0.03)
        if words:
            self.assertRegex(row["details"]["says"], words)
        return row

    def test_everyday_life_is_my_morning_bus_late_less_than_a_quarter_of_the_time(self):
        from scipy import stats

        # Buses like this one are late on 5% to 60% of mornings. This one was late on 7 of the last 20.
        model = dict(quantities=dict(late_share=dict(low=0.05, high=0.6)), result="chance_late_tomorrow", claim=["<", 0.25],
                     formula="late_share", data=[dict(of="late_share", yes=7, total=20)])
        beta = stats.beta(8, 14)
        self.agrees(model, (beta.cdf(0.25) - beta.cdf(0.05)) / (beta.cdf(0.6) - beta.cdf(0.05)), "7 of 20 for late share, moved it to 1[0-9]%")

    def test_rules_does_the_water_in_my_tap_meet_the_legal_limit_for_lead(self):
        # The EU limit for lead in drinking water is 10 µg/L. Six samples from this tap.
        values = [8.1, 9.4, 7.2, 10.5, 8.8, 9.9]
        model = dict(quantities=dict(lead_level=dict(low=0, high=30, unit="µg/L")), result="lead_in_my_water", unit="µg/L", claim=["<", 10],
                     formula="lead_level", data=[dict(of="lead_level", values=values)])
        grid, weight = mean_of(values, 0, 30)
        self.agrees(model, weight[grid < 10].sum(), "the measurements scatter around one true value[.]$")

    def test_health_has_the_new_inhaler_halved_my_attacks(self):
        from scipy import stats

        # 9 attacks in the 60 days before the inhaler, 2 in the 45 days since.
        model = dict(quantities=dict(attacks_a_day_before=dict(low=0.01, high=0.5), attacks_a_day_now=dict(low=0.01, high=0.5)),
                     result="share_of_attacks_left", formula="attacks_a_day_now/attacks_a_day_before", claim=["<", 0.5],
                     data=[dict(of="attacks_a_day_before", events=9, over=60), dict(of="attacks_a_day_now", events=2, over=45)])
        grid, weight = truncated(stats.gamma(10, scale=1 / 60), 0.01, 0.5)
        now = stats.gamma(3, scale=1 / 45)
        row = self.agrees(model, weight @ ((now.cdf(np.clip(0.5 * grid, 0.01, 0.5)) - now.cdf(0.01)) / (now.cdf(0.5) - now.cdf(0.01))),
                          "the events came at a steady rate[.]$")
        # Each result's own odds, 74.6% and 15.0% exactly, stand on 2,352 draws' worth or more: they are said.
        self.assertRegex(row["details"]["says"], "On its own, 2 in 45 for attacks a day now would give 7[45]%, and 9 in 60 for attacks a day "
                                                 "before would give 1[45]%[.]")

    def test_money_does_the_new_shop_page_earn_back_what_it_costs(self):
        from scipy import stats

        # 20,000 visitors a month, 35 EUR margin a sale, 3,000 EUR a month for the redesign. 48 and 63 sales per 1,000 visitors.
        model = dict(quantities=dict(old_rate=dict(low=0, high=0.2), new_rate=dict(low=0, high=0.2)), result="extra_profit_a_month", unit="EUR",
                     formula="(new_rate - old_rate)*20000*35", claim=[">", 3000],
                     data=[dict(of="old_rate", yes=48, total=1000), dict(of="new_rate", yes=63, total=1000)])
        grid, weight = truncated(stats.beta(49, 953), 0, 0.2)
        new = stats.beta(64, 938)
        row = self.agrees(model, weight @ ((new.cdf(0.2) - new.cdf(np.minimum(grid + 3000 / 700_000, 0.2))) / new.cdf(0.2)))
        self.assertRegex(row["details"]["says"], "On its own, 48 of 1,000 for old rate would give 7[23]%, and 63 of 1,000 for new rate would give "
                                                 "3[01]%[.]")

    def test_engineering_does_the_cable_hold_with_a_safety_factor_of_one_and_a_half(self):
        from scipy import stats

        # Four pull tests, each good to 1.5 kN. The load is anywhere from 25 to 35 kN.
        tests = [52.1, 49.8, 53.4, 51.0]
        model = dict(quantities=dict(breaking_strength=dict(low=40, high=60, unit="kN"), load=dict(low=25, high=35, unit="kN")),
                     result="safety_factor", formula="breaking_strength/load", claim=[">=", 1.5], data=[dict(of="breaking_strength", values=tests, sd=1.5)])
        grid, weight = truncated(stats.norm(np.mean(tests), 0.75), 40, 60)
        self.agrees(model, np.mean([weight[grid >= 1.5 * load].sum() for load in np.linspace(25, 35, 2001)]), "4 measurements of breaking strength")

    def test_relationships_am_i_the_one_who_starts_most_of_our_calls(self):
        from scipy import stats

        # Between friends one side starts 20% to 90% of calls. I started 22 of our last 30.
        model = dict(quantities=dict(share_i_start=dict(low=0.2, high=0.9)), result="share_of_calls_i_start", claim=[">", 0.6],
                     formula="share_i_start", data=[dict(of="share_i_start", yes=22, total=30)])
        beta = stats.beta(23, 9)
        row = self.agrees(model, (beta.cdf(0.9) - beta.cdf(0.6)) / (beta.cdf(0.9) - beta.cdf(0.2)))
        # The push. A doubter: is a friendship where one side starts 85% of the calls as common as an even one? A stranger,
        # asked cold how many of 100 calls the friend picked by a coin starts: 20, 37, 50, 63 or 80 at the five points.
        # Put in from the draws PyMC handed over, it lands inside the room the answer left itself.
        shows, five = row["details"]["shows"], [0.2, 0.37, 0.5, 0.63, 0.8]
        pushed = draws.weigh(shows, draws.usual(draws.unpack(shows)[0]["share_i_start"], five))["odds"]
        grid = np.linspace(0.2, 0.9, 70001)
        weight = beta.pdf(grid) * draws.usual(grid, five)
        # The push weighs the sampler's chain, which differs from one computer to the next. Over 41 chains it stayed within
        # 0.0162 of the exact answer 39 times, and came to -0.0282 and +0.0229 the other two: a heavier tail than its spread
        # of 0.0083 suggests. So it is held half as wide again as the other chains are.
        self.assertAlmostEqual(pushed, weight[grid > 0.6].sum() / weight.sum(), delta=0.045)
        low, high = draws.room(shows)
        self.assertTrue(low - 0.02 <= pushed <= high + 0.02)

    def test_taste_do_people_like_the_new_recipe_better(self):
        # Eight people rated the old recipe and eight others the new one, from 1 to 10.
        old, new = [6, 7, 5, 6, 7, 6, 5, 7], [7, 8, 6, 8, 7, 9, 7, 8]
        model = dict(quantities=dict(old_rating=dict(low=1, high=10), new_rating=dict(low=1, high=10)), result="gain_in_rating",
                     formula="new_rating - old_rating", claim=[">", 0.5], data=[dict(of="old_rating", values=old), dict(of="new_rating", values=new)])
        grid, weight = mean_of(old, 1, 10)
        later, chance = mean_of(new, 1, 10)
        above = np.cumsum(chance[::-1])[::-1]
        row = self.agrees(model, weight @ np.append(above, 0)[np.searchsorted(later, grid + 0.5, side="right")])
        self.assertRegex(row["details"]["says"], "On its own, 8 measurements of new rating averaging 7.5 would give 6[67]%, and 8 measurements of "
                                                 "old rating averaging 6.125 would give 3[78]%[.]")

    def test_nature_are_there_fewer_than_400_fish_in_the_pond(self):
        from scipy import stats

        # 50 fish were marked and let go. Of 40 caught later, 8 had a mark.
        model = dict(quantities=dict(share_marked=dict(low=0.02, high=0.6)), result="fish_in_the_pond", formula="50/share_marked",
                     claim=["<", 400], data=[dict(of="share_marked", yes=8, total=40)])
        beta = stats.beta(9, 33)
        self.agrees(model, (beta.cdf(0.6) - beta.cdf(0.125)) / (beta.cdf(0.6) - beta.cdf(0.02)), "8 of 40 for share marked")


if __name__ == "__main__":
    unittest.main()
