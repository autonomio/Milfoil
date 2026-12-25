"""SimPy plays out steps in time beside the small model: their shape and caps, the replay rule against SimPy itself,
worked questions held against a second way to each answer, where the steps run, and the record code hands over."""

from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats

from formalgen import milfoil as solving
from formalgen.solvers import _simpy_steps as steps, cards
from milfoil import agent
from milfoil.inquiry import solver_bindings

ROOT = Path(__file__).resolve().parents[1]
WORKED = {case["name"]: case for case in json.loads((ROOT / "tests/fixtures/simpy_worked.json").read_text())}
CARD = cards()["simpy"]
QUEUE = """desks = Resource(env, 1)
waits = []
def visitor():
    came = env.now
    with desks.request() as turn:
        yield turn
        waits.append(env.now - came)
        yield env.timeout(exponential(minutes_to_serve))
def door():
    while True:
        yield env.timeout(exponential(minutes_between))
        env.process(visitor())
env.process(door())
env.run(until=480)
average_wait = mean(waits)
"""
WAIT = dict(quantities=dict(minutes_between=dict(low=2, high=3, unit="minutes"), minutes_to_serve=dict(low=1.25, high=1.8, unit="minutes")),
            result="average_wait", unit="minutes", claim=["<", 3], formula="minutes_to_serve**2/(minutes_between - minutes_to_serve)")


def request(model, **fuller):
    return dict(version="milfoil/v1", operation="evaluate",
                claims=[dict(id="answer", parameters=dict(model=model, fuller=dict(simpy=fuller)) if fuller else dict(model=model),
                             stages=[dict(solvers=["simpy"])])])


def ask(model, **fuller):
    """SimPy's evidence on one claim, with steps or code beside the model."""
    response = agent.run(request(model, **fuller))
    if not response["ok"]:
        raise AssertionError(response["message"])
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return claim["evidence"][0]


def worked(name, **more):
    case = WORKED[name]
    return ask(case["model"], steps=case["steps"], **more)


@cache
def once(name):
    """A worked question's evidence, played once for every test that only reads it."""
    return worked(name)


@cache
def doubted():
    """The till with its doubt worked in: how uneven the time at the till is becomes a quantity of its own."""
    case = json.loads(json.dumps(WORKED["till"]))
    case["steps"]["steps"][0]["uneven"] = "how_uneven_at_till"
    more = dict(how_uneven_at_till=dict(low=0.4, high=0.8))
    return case["model"], case["steps"], more, ask(case["model"], steps=case["steps"], quantities=more)


@cache
def coded():
    with patch.object(solving, "FULLER", ("simpy", "pymc")):
        return ask(WAIT, code=QUEUE)


def holds(claim, value):
    op, limit = claim
    return value < limit if op == "<" else value <= limit if op == "<=" else value > limit if op == ">" else value >= limit


def close(found, expected, runs, other):
    """Within three errors of luck of each other: SimPy's runs and the second method's."""
    p = min(max(expected, 0.01), 0.99)
    return abs(found - expected) <= 3 * math.sqrt(p * (1 - p) / runs + (p * (1 - p) / other if other else 0)) + 0.005


class WorkedTests(unittest.TestCase):
    """Eight questions from different fields. Each has a second way to its answer that uses neither SimPy nor the replay
    rule, worked out in tests/fixtures/simpy_worked.json; two of them are exact."""

    def test_each_worked_question_agrees_with_a_second_way_to_it(self):
        for name, case in WORKED.items():
            with self.subTest(name):
                row = once(name)
                details, says, second = row["details"], row["details"]["says"], case["second"]
                shows = details["shows"]
                self.assertTrue(close(details["share"], second["share"], 1000, second["runs"]), (name, details["share"], second["share"]))
                held = re.search(r"At your best guess it holds on (\d+) of (\d+) ", says)
                self.assertTrue(close(int(held[1]) / int(held[2]), second["best"], int(held[2]), second["days"]), (name, held[0], second["best"]))
                run = case["steps"].get("run", "day")
                self.assertRegex(says, f"^Played out one by one, .* An ordinary {run} gives .*(; the biggest miss gives|, and even the closest call) ")
                self.assertRegex(says, "( On that .* it began | That .* ran long from the start| Its longest gap began| Its (longest|shortest) was one at)")
                self.assertRegex(says, "( The early sign: when .* the claim fails in [\\d,]+ of those [\\d,]+ runs, against [\\d,]+ of all 1,000[.]|"
                                       " No early sign stands out: | Nearly every run misses the claim, [\\d,]+ of 1,000, so no early sign is needed)")
                self.assertRegex(says, " It takes for granted that ")
                self.assertEqual((shows["kind"], shows["checked"]["differ"]), ("steps", 0))
                self.assertLessEqual(len(json.dumps(shows)), solving.SHOWS)

    def test_the_two_exact_second_ways_give_what_the_fixture_says(self):
        # Eight turns in a row, each a gamma with unevenness 0.6, add up to one gamma.
        k = 1 / 0.6**2
        self.assertAlmostEqual(stats.gamma.cdf(75, 8 * k, scale=8 / k), WORKED["bookclub"]["second"]["best"], places=3)
        grid = np.linspace(6, 10, 401)
        self.assertAlmostEqual(float(np.mean(stats.gamma.cdf(75, 8 * k, scale=grid / k))), WORKED["bookclub"]["second"]["share"], places=3)

        # No silence of 30 days in a year of messages that come at random, every 12 days on average.
        def no_silence(m, x=30.0, T=365.0, dt=0.05):
            n, w = int(round(T / dt)), int(round(x / dt))
            kernel = np.exp(-(np.arange(1, w + 1) - 0.5) * dt / m) / m * dt
            u = np.zeros(n + 1)
            for i in range(n + 1):
                k = min(i, w)
                u[i] = (math.exp(-i * dt / m) if i * dt < x else 0.0) + (kernel[:k] @ u[i - 1::-1][:k] if k else 0.0)
            return u[n]
        self.assertAlmostEqual(no_silence(12.0), WORKED["friend"]["second"]["best"], delta=0.003)


class ReplayTests(unittest.TestCase):
    def test_the_replay_rule_gives_simpy_s_own_times_to_the_last_digit(self):
        import simpy

        r, runs, people = random.Random(11), 0, 0
        for case in range(60):
            rows = [{"name": f"step {k}", "takes": r.choice([0.5, 1, 2, 3, 5, 8]), "places": r.choice([0, 1, 1, 2, 3]),
                     "uneven": r.choice([0, 0, 0.5, 1, 2])} | ({"share": r.choice([0.3, 0.5])} if r.random() < 0.25 else {})
                    for k in range(r.randint(1, 4))]
            if r.random() < 0.2:
                come = {"together": r.choice([5, 20, 60])}
            else:
                come = {"every": r.choice([0.5, 1, 2, 4]), "uneven": r.choice([0, 0, 1, 2]), "until": r.choice([60, 240])}
                if r.random() < 0.3:
                    come["busier"] = [[30, 90, r.choice([0.5, 3])]]
            plan = steps.parse({"unit": "min", "come": come, "steps": rows, "measure": {"of": "time in", "take": "average"}}, {})
            world = steps.numbers(plan, {})
            for run in range(2):
                luck = steps.draw(plan, world, run, steps.expected(world))
                real, _ = steps.play(simpy, plan, world, luck)
                self.assertTrue(steps.same(real, steps.replay(plan, world, luck)), (case, run, come, rows))
                runs, people = runs + 1, people + len(real["came"])
        self.assertGreater(people, 10_000)

    def test_each_person_keeps_their_luck_whatever_else_changes(self):
        plan = steps.parse(WORKED["till"]["steps"], {"minutes_between": {}, "seconds_at_till": {}})
        one = steps.draw(plan, steps.numbers(plan, {"minutes_between": 2.5, "seconds_at_till": 92.5}), 3, 200)
        other = steps.draw(plan, steps.numbers(plan, {"minutes_between": 2, "seconds_at_till": 110}), 3, 300)
        self.assertTrue(all(np.array_equal(a, b[:200]) for a, b in zip(one, other)))


class ShapeTests(unittest.TestCase):
    STEPS = {"unit": "min", "come": {"every": 2, "until": 480}, "steps": [{"name": "till", "takes": 1.5}],
             "measure": {"of": "wait", "take": "average"}}

    def refused(self, words, **change):
        spec = json.loads(json.dumps(self.STEPS))
        for key, value in change.items():
            *path, last = key.split("__")
            place = spec
            for part in path:
                place = place[int(part)] if part.isdigit() else place[part]
            if value is None:
                del place[last]
            else:
                place[last] = value
        with self.assertRaisesRegex(ValueError, words):
            steps.numbers(steps.parse(spec, {"a": {}}), {"a": 1.0})

    def test_steps_keep_to_their_shape(self):
        self.refused("^steps needs unit, come, measure and optional steps, run$", extra=1)
        self.refused("^come needs until, the time when no one else comes, or count", come__count=10)
        self.refused("^steps lists up to 6 steps", steps=[{"name": f"s{k}", "takes": 1} for k in range(7)])
        self.refused("^Give each step a name of its own$", steps=[{"name": "till", "takes": 1}, {"name": "till", "takes": 2}])
        self.refused("^A gap is the time between one coming and the next, so it needs come every$", come={"together": 5},
                     measure={"of": "gap", "take": "longest"})
        self.refused("^Nobody waits where every step has room for all. Give a step places$", steps=[{"name": "till", "takes": 1, "places": 0}])
        self.refused("^measure needs of, take, p and optional at$", measure={"of": "wait", "take": "percentile"})
        self.refused("busier lists up to 6 stretches", come__busier=[[0, 1, 2]] * 7)
        self.refused("places", steps__0__places=1.5)
        self.refused("uneven", steps__0__uneven=3)
        self.refused("more than 3,000|up to 3,000|3,000", come={"together": 3001})

    def test_nothing_in_the_steps_is_evaluated(self):
        for bad in ("__import__('os').system('true')", "open('x')", "a.real", "lambda: 1", "[1][0]", "b"):
            with self.subTest(bad):
                self.refused("^till takes: ", steps__0__takes=bad)

    def test_the_steps_and_the_result_give_time_in_the_same_unit(self):
        case = WORKED["till"]
        response = agent.run(request(case["model"], steps=case["steps"] | {"unit": "s"}))
        self.assertEqual((response["ok"], response.get("message")),
                         (False, "The steps give a time in s, but the result is in min. Write the steps and the result in the same unit"))
        # Two ways of writing one unit are the same unit, and play the same runs.
        self.assertEqual(ask(case["model"], steps=case["steps"] | {"unit": "minutes"})["details"]["shows"]["days"], once("till")["details"]["shows"]["days"])


class CapTests(unittest.TestCase):
    def test_caps_count_people_and_events_never_seconds(self):
        crowd = dict(quantities=dict(minutes_between=dict(low=0.01, high=0.02)), result="average_wait", unit="min",
                     formula="0.001**2 / (minutes_between - 0.001)", claim=["<", 3])
        row = ask(crowd, steps={"unit": "min", "come": {"every": "minutes_between", "until": 480},
                                "steps": [{"name": "till", "takes": 0.001}], "measure": {"of": "wait", "take": "average"}})
        self.assertEqual(row["status"], "error")
        self.assertRegex(row["details"]["error"], "3,000")
        busy = dict(quantities=dict(minutes_between=dict(low=0.5, high=0.6)), result="average_wait", unit="min",
                    formula="0.6 * 0.1**2 / (minutes_between - 0.1)", claim=["<", 3])
        row = ask(busy, steps={"unit": "min", "come": {"every": "minutes_between", "until": 1000},
                               "steps": [{"name": f"step {k}", "takes": 0.1} for k in range(6)], "measure": {"of": "wait", "take": "average"}})
        self.assertEqual(row["status"], "error")
        self.assertRegex(row["details"]["error"], "more than 20,000 events")


class SameTests(unittest.TestCase):
    def test_the_same_steps_give_the_same_evidence_byte_for_byte_here_and_in_a_fresh_process(self):
        case = WORKED["emergency"]
        digest = lambda row: sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        here = [digest(worked("emergency")) for _ in range(2)]
        script = ("import json, sys\nfrom hashlib import sha256\nfrom milfoil import agent\n"
                  f"case = json.loads({json.dumps(json.dumps(case))})\n"
                  "request = dict(version='milfoil/v1', operation='evaluate', claims=[dict(id='answer', parameters=dict(model=case['model'], "
                  "fuller=dict(simpy=dict(steps=case['steps']))), stages=[dict(solvers=['simpy'])])])\n"
                  "claim, = (c for group in agent.run(request)['result']['profiles'].values() for c in group)\n"
                  "print(sha256(json.dumps(claim['evidence'][0], sort_keys=True).encode()).hexdigest())\n")
        fresh = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()[-1]
        self.assertEqual(here, [fresh, fresh])


class WhereTests(unittest.TestCase):
    def test_a_hosted_desk_plays_steps_and_refuses_code(self):
        case = WORKED["bookclub"]
        script = ("import json\nimport milfoil.hosted\nfrom formalgen import milfoil as solving\nfrom milfoil import agent\n"
                  "from milfoil.inquiry import solver_bindings\n"
                  f"case = json.loads({json.dumps(json.dumps(case))})\n"
                  "def run(fuller):\n"
                  "    return agent.run(dict(version='milfoil/v1', operation='evaluate', claims=[dict(id='answer', parameters=dict("
                  "model=case['model'], fuller=dict(simpy=fuller)), stages=[dict(solvers=['simpy'])])]))\n"
                  "played, refused = run(dict(steps=case['steps'])), run(dict(code='minutes_until_all_have_spoken = 8 * minutes_each'))\n"
                  "claim, = (c for group in played['result']['profiles'].values() for c in group)\n"
                  "print(json.dumps(dict(fuller=solving.FULLER, bindings=solver_bindings(['simpy'])['fuller'], says=claim['evidence'][0]['details']['says'], "
                  "refused=[refused['ok'], refused.get('message')])))\n")
        found = json.loads(subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()[-1])
        self.assertEqual((found["fuller"], found["bindings"]), ([], {"simpy": CARD.code.plain.format}))
        self.assertRegex(found["says"], "^Played out one by one, minutes until all have spoken is at most 75 min in ")
        self.assertEqual(found["refused"][0], False)
        self.assertRegex(found["refused"][1], "only on a local desk or the command line. Send steps in its place, or leave fuller out")

    def test_where_code_runs_the_agent_is_told_of_both(self):
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            told = solver_bindings(["simpy"])
        self.assertEqual(told["fuller"]["simpy"], f"{CARD.code.plain.format} In place of steps: {CARD.code.format}")
        self.assertEqual(told["guides"]["simpy"], f"{CARD.guide} {CARD.code.guide}")


class RecordTests(unittest.TestCase):
    def test_without_steps_it_says_that_it_only_draws_the_formula(self):
        row = ask(WORKED["till"]["model"])
        self.assertRegex(row["details"]["says"], "^With no steps to play out, these are draws of the formula. ")
        self.assertEqual((row["details"]["shows"]["kind"], len(row["details"]["shows"]["runs"])), ("formula", 1000))

    def test_code_that_asks_for_places_hands_over_the_same_kind_of_record(self):
        row = coded()
        says, shows = row["details"]["says"], row["details"]["shows"]
        self.assertRegex(says, "^Played out step by step, average wait is below 3 minutes in ")
        self.assertRegex(says, " An ordinary run gives [\\d.]+ minutes; the biggest miss gives [\\d.]+ minutes[.] Its longest wait, ")
        self.assertRegex(says, "( The early sign: when \\d+ or more are waiting at [\\d.]+ on the clock, | No early sign stands out: )")
        self.assertEqual((shows["kind"], len(shows["runs"]), sorted(shows["lines"])), ("code", 1000, sorted({str(shows["ordinary"]), str(shows["worst"])})))

    def test_a_doubt_worked_in_reruns_from_what_was_returned(self):
        # The answer names what it takes for granted. Worked in as a quantity of its own, the rerun no longer takes it.
        before, after = once("till"), doubted()[3]
        self.assertIn("that time at the till varies as much as pure chance makes it", before["details"]["says"])
        self.assertNotIn("pure chance", after["details"]["says"])
        self.assertGreater(after["details"]["share"], before["details"]["share"] + 0.05)


@unittest.skipUnless(shutil.which("node"), "needs node")
class FormTests(unittest.TestCase):
    """The living form, driven in node on checks SimPy has just returned. Each kept run replays there to SimPy's own
    number, and a pulled world gives what Python's replay gives for it: the same people with the same luck live it again."""

    def pulls(self, model, spec, more, row):
        shows = row["details"]["shows"]
        plan = steps.parse(spec, {name: {} for name in [*model["quantities"], *more]})
        luck = steps.unpacked(shows["luck"]["data"], shows["luck"]["people"], len(shows["luck"]["columns"]))
        best = {name: float(text) for name, text in shows["world"].items()}
        uneven = lambda world: [world.get("uneven"), *(step["uneven"] for step in world["steps"])]
        found = []
        for name, ends in shows["ranges"].items():
            for value in ends if name in best else ():
                world = steps.numbers(plan, best | {name: value})
                try:
                    if uneven(world) != uneven(steps.numbers(plan, best)):
                        raise ValueError("Too few people drawn: the luck was kept for another unevenness")
                    days = [steps.taken(plan, steps.each(plan, world, steps.replay(plan, world, day)), shows["whole"]) for day in luck]
                    found.append(dict(world={name: value}, expect=sum(holds(shows["claim"], day) for day in days)))
                except ValueError as error:
                    self.assertIn("Too few people drawn", str(error))
                    found.append(dict(world={name: value}, expect="nothing"))
        unused = next((name for name in model["quantities"] if name not in best), "nobody_uses_this")
        return found + [dict(world={unused: 1.0}, expect="unused")]

    def test_the_form_replays_each_kept_run_and_a_pulled_world_as_python_does(self):
        with TemporaryDirectory() as folder:
            files, kinds = [], []
            cases = [(name, WORKED[name]["model"], WORKED[name]["steps"], {}, once(name)) for name in ("till", "friend", "bookclub", "server")]
            for name, model, spec, more, row in [*cases, ("till, doubted", *doubted())]:
                pulls = self.pulls(model, spec, more, row)
                kinds += [pull["expect"] if isinstance(pull["expect"], str) else "count" for pull in pulls]
                files.append(Path(folder) / f"{len(files)}.json")
                files[-1].write_text(json.dumps(dict(name=name, check=row, claim={}, model=model, pulls=pulls)))
            for name, row in (("code", coded()), ("formula", ask(WORKED["till"]["model"]))):
                files.append(Path(folder) / f"{len(files)}.json")
                files[-1].write_text(json.dumps(dict(name=name, check=row, claim={}, model=WORKED["till"]["model"], pulls=[])))
            run = subprocess.run([shutil.which("node"), "tests/solver_simpy_form.mjs", *map(str, files)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stdout.splitlines()[-1:]), (0, ["0 problems"]), run.stdout + run.stderr)
        self.assertEqual(set(kinds), {"count", "nothing", "unused"})


if __name__ == "__main__":
    unittest.main()
