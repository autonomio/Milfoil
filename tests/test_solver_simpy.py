"""SimPy plays out steps in time beside the small model: their shape and caps, the replay rule against SimPy itself,
worked questions held against a second way to each answer, where the steps run, and the record code hands over."""

import base64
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

from formalgen import fuller_model, milfoil as solving
from formalgen.small_model import Model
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


# Who needs the x-ray is luck, and on some days nobody does: such a day gives no number.
XRAY = (dict(quantities=dict(minutes_at_xray=dict(low=4, high=6, unit="min"), minutes_at_desk=dict(low=0.8, high=1.2, unit="min")),
             result="average_wait_at_xray", unit="min", formula="minutes_at_xray * 0.1 + minutes_at_desk * 0", claim=["<", 1.5]),
        {"unit": "min", "come": {"every": 1, "count": 10, "who": "patients"},
         "steps": [{"name": "desk", "takes": "minutes_at_desk", "places": 1}, {"name": "x-ray", "takes": "minutes_at_xray", "places": 1, "share": 0.1}],
         "measure": {"of": "wait", "take": "average", "at": "x-ray"}})


# A rate busiest inside its range, at x 1.5, and at neither end.
INSIDE = (dict(quantities=dict(x=dict(low=1, high=2, best=1.1), minutes_at_desk=dict(low=0.5, high=1.0, unit="min")), result="average_wait",
               unit="min", formula="minutes_at_desk / (0.2 + (x - 1.5)**2)", claim=["<", 5]),
          {"unit": "min", "come": {"every": "0.2 + (x - 1.5)**2", "until": 60}, "steps": [{"name": "desk", "takes": "minutes_at_desk"}],
           "measure": {"of": "wait", "take": "average"}})


# The review's light first day: a day at the best guess of 1 min between plays well within the budget, but the runs come
# as often as every 0.45 min, and six steps nobody needs leave each one three events.
LIGHT = (dict(quantities=dict(minutes_between=dict(low=0.45, high=1.0, best=1.0, unit="min"), minutes_per_step=dict(low=0.001, high=0.002, unit="min")),
              result="longest_gap", unit="min", formula="3 * minutes_per_step * minutes_between", claim=["<", 9]),
         {"unit": "min", "come": {"every": "minutes_between", "until": 1300},
          "steps": [{"name": f"s{k}", "takes": "minutes_per_step", "places": 0, "share": 0.00001} for k in range(6)],
          "measure": {"of": "gap", "take": "longest"}})


# Issue 213's count: fewer than 1 waits over 10 min, on a stretch so short that on many days nobody comes. Such a day
# counts 0, and a count of people in minutes would be held against a limit in minutes.
QUIET = (dict(quantities=dict(minutes_between=dict(low=15, high=25, unit="min"), minutes_at_desk=dict(low=4, high=6, unit="min")),
              result="people_waiting_over_10", formula="minutes_at_desk / minutes_between", claim=["<", 1]),
         {"unit": "min", "come": {"every": "minutes_between", "until": 30}, "steps": [{"name": "desk", "takes": "minutes_at_desk"}],
          "measure": {"of": "wait", "take": "count over", "than": 10}})


# A hundred each day, so that a share in percent is k / 100 * 100, a rounding step off k for some k: 28 of 100 is
# 28.000000000000004, which is at most 28%.
TIE = (dict(quantities=dict(minutes_at_desk=dict(low=4, high=6, unit="min")), result="share_waiting_over_1", unit="%",
            formula="minutes_at_desk * 10", claim=["<=", 28]),
       {"unit": "min", "come": {"together": 100}, "steps": [{"name": "desk", "takes": "minutes_at_desk", "places": 60}],
        "measure": {"of": "wait", "take": "share over", "than": 1}})


# Bunched comings in a busier stretch. A time read from the stretch's clock can land SimPy's clock one rounding step past
# it, and a gap of 0 then brings the next one at a time just before the clock, as on day 9.
BUNCHED = (dict(quantities=dict(minutes_at_desk=dict(low=0.15, high=0.25, unit="min")), result="average_wait", unit="min",
                formula="minutes_at_desk * 2", claim=["<", 3]),
           {"unit": "min", "come": {"every": 0.7, "until": 60, "uneven": 2, "busier": [[0, 60, 3]]},
            "steps": [{"name": "desk", "takes": "minutes_at_desk"}], "measure": {"of": "wait", "take": "average"}})


# Issue 227: a door that closes 22/3 min in. In six digits, the eighths of the day the early sign is read at come to a day
# a little longer than every day there is. Pulled to 9 min, the strip must take longer days.
DOOR = (dict(quantities=dict(minutes_open=dict(low=6, high=9, best=22 / 3, unit="min"), minutes_between=dict(low=0.5, high=1.5, unit="min"),
                             minutes_at_desk=dict(low=0.3, high=0.6, unit="min")),
             result="average_wait", unit="min", formula="minutes_at_desk / minutes_between + 0 * minutes_open", claim=["<", 0.2]),
        {"unit": "min", "come": {"every": "minutes_between", "until": "minutes_open"}, "steps": [{"name": "desk", "takes": "minutes_at_desk", "places": 1}],
         "measure": {"of": "wait", "take": "average"}})


# Every day ends alike, with no set length: 81 people a minute apart, nobody uneven, at a desk of 0.01 min. Each day ends at
# 81.01 min, and in six digits the eighths of that come to 81.0104.
FLAT = (dict(quantities=dict(minutes_at_desk=dict(low=0.009, high=0.011, best=0.01, unit="min")), result="longest_wait", unit="min",
             formula="minutes_at_desk * 0", claim=["<", 1]),
        {"unit": "min", "come": {"every": 1, "uneven": 0, "count": 81}, "steps": [{"name": "desk", "takes": "minutes_at_desk", "places": 1, "uneven": 0}],
         "measure": {"of": "wait", "take": "longest"}})

# A pull past 1,000 (finding 1 of the fifth review). Customers come every 5 min until the till shuts, at 600 to 1,200 min,
# 900 at the best guess, to one till of 2 to 6 min. At the best guess a time of coming reads in three characters, and
# pulled to 1,200 in five.
BIG_PULL = (dict(quantities=dict(minutes_open=dict(low=600, high=1200, best=900, unit="min"), minutes_at_till=dict(low=2, high=6, best=4, unit="min")),
                 result="longest_wait", unit="min", formula="minutes_at_till * minutes_open / 100", claim=["<", 30]),
            {"unit": "min", "come": {"every": 5, "until": "minutes_open", "who": "customers"},
             "steps": [{"name": "till", "takes": "minutes_at_till", "places": 1}], "measure": {"of": "wait", "take": "longest"}})


# Issue 213's code: someone who gives up after waiting 5 minutes leaves the line then.
# Exact values past six digits (finding 4 of the fourth review). Ten come half a minute apart, with no unevenness, to a desk
# that takes exactly 1 min, so each waits half a minute longer than the one before. The claim's limit, the time a count is
# over and p each have seven digits or more, and so do runs of code, and draws of a formula, beside a limit.
EXACT = {"unit": "min", "come": {"every": 0.5, "uneven": 0, "count": 10},
         "steps": [{"name": "desk", "takes": "1 + 0 * minutes_spare", "places": 1, "uneven": 0}]}
EXACTLY = dict(quantities=dict(minutes_spare=dict(low=0, high=1, unit="min")), formula="6 + 4 * minutes_spare")
CLOSE = dict(quantities=dict(minutes_between=dict(low=1.5, high=2.5, unit="min")), result="result", unit="min", claim=["<", 3])
EXACT_CASES = [
    ("over 0.9999999", EXACTLY | dict(result="waiting_long", unit="", claim=["<", 9]), EXACT | {"measure": {"of": "wait", "take": "count over", "than": 0.9999999}}),
    ("below 6.0000001", EXACTLY | dict(result="waiting_long", unit="", claim=["<", 6.0000001]), EXACT | {"measure": {"of": "wait", "take": "count over", "than": 1.5}}),
    ("50.00004th", EXACTLY | dict(result="middle_wait", unit="min", claim=["<", 2.25], formula="2 + minutes_spare / 2"),
     EXACT | {"measure": {"of": "wait", "take": "percentile", "p": 50.00004}}),
]


GIVEUP = """desks = Resource(env, 1)
waits = []
def visitor():
    came = env.now
    with desks.request() as turn:
        got = yield turn | env.timeout(5)
        waits.append(env.now - came)
        if turn in got:
            yield env.timeout(exponential(minutes_to_serve))
def door():
    while True:
        yield env.timeout(exponential(minutes_between))
        env.process(visitor())
env.process(door())
env.run(until=480)
longest_wait = max(waits)
average_wait = mean(waits)
"""
# The busier runs miss, as their waits run long, so the runs show which way the claim misses and the line is told.
GIVING = dict(quantities=dict(minutes_between=dict(low=0.9, high=1.1, unit="min"), minutes_to_serve=dict(low=1.0, high=1.4, unit="min")),
              result="average_wait", unit="min", formula="2.5 * minutes_to_serve / minutes_between", claim=["<", 3])


# Issue 227: the same giving up without a with block. The code can't call cancel(), but it can take the request out of the
# line itself, as SimPy's own cancel() does.
LEAVE = GIVEUP.replace("""    with desks.request() as turn:
        got = yield turn | env.timeout(5)
        waits.append(env.now - came)
        if turn in got:
            yield env.timeout(exponential(minutes_to_serve))
""", """    turn = desks.request()
    got = yield turn | env.timeout(5)
    waits.append(env.now - came)
    if turn in got:
        yield env.timeout(exponential(minutes_to_serve))
        desks.release(turn)
    else:
        desks.queue.remove(turn)
""")

# A desk with two places, granted at once, then one nurse, slower than people come. Patient k asks for the nurse at k + 0.5
# and waits k times as long as the nurse's time goes past a minute, so the nurse's line forms at 1.5, behind the first.
NURSE = """desk = Resource(env, capacity=2)
nurse = Resource(env, capacity=1)
waits = []
def patient():
    with desk.request() as turn:
        yield turn
        yield env.timeout(0.5)
    asked = env.now
    with nurse.request() as turn:
        yield turn
        waits.append(env.now - asked)
        yield env.timeout(3.5 if minutes_with_nurse > 3 else 2.5)
def door():
    for k in range(31):
        env.process(patient())
        yield env.timeout(1)
env.process(door())
env.run(until=200)
average_nurse_wait = mean(waits)
"""
NURSING = dict(quantities=dict(minutes_with_nurse=dict(low=2.5, high=3.5, unit="min")), result="average_nurse_wait", unit="min",
               formula="10 * minutes_with_nurse", claim=["<", 30])
# A till that a customer comes to every 1.5 to 2.5 min. Code does not say what its result measures: a claim may miss on
# the busy runs, as an average wait held below a limit does, or on the quiet ones, with little waiting.
TILL = """till = Resource(env, capacity=1)
waits = []
served = [0.0]
def customer():
    came = env.now
    with till.request() as turn:
        yield turn
        waits.append(env.now - came)
        took = exponential(minutes_per_customer)
        yield env.timeout(took)
        served[0] = served[0] + took
def door():
    while True:
        yield env.timeout(exponential(minutes_between))
        env.process(customer())
env.process(door())
env.run(until=120)
idle_minutes = 120 - served[0]
average_wait = mean(waits)
"""
TILLING = dict(quantities=dict(minutes_between=dict(low=1.5, high=2.5, unit="min"), minutes_per_customer=dict(low=0.8, high=1.2, unit="min")), unit="min")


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
def xray():
    return ask(XRAY[0], steps=XRAY[1])


@cache
def inside():
    return ask(INSIDE[0], steps=INSIDE[1])


@cache
def quiet():
    return ask(QUIET[0], steps=QUIET[1])


@cache
def tie():
    return ask(TIE[0], steps=TIE[1])


@cache
def bunched():
    return ask(BUNCHED[0], steps=BUNCHED[1])


@cache
def door():
    return ask(DOOR[0], steps=DOOR[1])


@cache
def flat():
    return ask(FLAT[0], steps=FLAT[1])


@cache
def big_pull():
    return ask(BIG_PULL[0], steps=BIG_PULL[1])


@cache
def drawn():
    """The till's model without steps: draws of the formula."""
    return ask(WORKED["till"]["model"])


def handed(model, spec, runs):
    """What these steps beside this model hand SimPy's child, with fewer runs."""
    whole = fuller_model._job("simpy", dict(steps=spec), Model(model).decided())
    return whole | dict(runs=runs, drawn={name: values[:runs] for name, values in whole["drawn"].items()})


def job(name, runs, model=None, **change):
    """What a worked question hands its child, with fewer runs: enough to see what a cap does, at a fraction of the cost.
    Another model, or a change to the steps, may stand in for its own."""
    case = WORKED[name]
    return handed(model or case["model"], case["steps"] | change, runs)


def played(name, runs, model=None, **change):
    """What a worked question says and shows from fewer runs: its verdict, its words and its details."""
    model = model or WORKED[name]["model"]
    sent = job(name, runs, model, **change)
    return steps.read(Model(model), Model(model).decided(), sent, steps.work(sent))[:3]


def counting():
    """SimPy's own runs, each counted with its events."""
    real, counted = steps.play, []

    def play(*args, **kwargs):
        record, events = real(*args, **kwargs)
        counted.append(events)
        return record, events
    return patch.object(steps, "play", play), counted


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
    """The claim's test as the page and the small model make it: a gap below a billionth of the scale is the limit. The
    limit comes as text."""
    op, limit, scale = claim[0], float(claim[1]), claim[2]
    if abs(value - limit) <= 1e-9 * scale:
        return op in ("<=", ">=")
    return value < limit if op == "<" else value <= limit if op == "<=" else value > limit if op == ">" else value >= limit


def close(found, expected, runs, other):
    """Within three errors of luck of each other: SimPy's runs and the second method's."""
    p = min(max(expected, 0.01), 0.99)
    return abs(found - expected) <= 3 * math.sqrt(p * (1 - p) / runs + (p * (1 - p) / other if other else 0)) + 0.005


def seldom(count, days, chance):
    """How seldom luck alone gives this count of so many days, or one further out on the same side of the chance. With few
    days and a chance near 0 or 1, three errors of luck are no measure of it: the count is held against the chance exactly."""
    odds = [math.comb(days, k) * chance**k * (1 - chance) ** (days - k) for k in range(days + 1)]
    return min(math.fsum(odds[:count + 1]), math.fsum(odds[count:]))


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
                # The days at the best guess are as few as the server's 11, so their count is held against the chance itself.
                self.assertGreater(seldom(int(held[1]), int(held[2]), second["best"]), 0.001, (name, held[0], second["best"]))
                run = case["steps"].get("run", "day")
                self.assertRegex(says, f"^Played out one by one, .* An ordinary {run} gives .*(; the biggest miss gives|, and even the closest call) ")
                self.assertRegex(says, "( On that .* it began | That .* ran long from the start| Its longest gap began| Its (longest|shortest) was one at)")
                self.assertRegex(says, "( The early sign: when .* the claim fails in [\\d,]+ of those [\\d,]+ runs, against [\\d,]+ of all 500[.] "
                                       "Those 500 runs had no part in picking it[.]| No early sign stands out: |"
                                       " Nearly every run misses the claim, [\\d,]+ of 1,000, so no early sign is needed)")
                self.assertRegex(says, " It takes for granted that ")
                self.assertEqual((shows["kind"], shows["checked"]["differ"]), ("steps", 0))
                # The page keeps each person's luck in at most KEPT values, for as many days as the words count.
                luck = shows["luck"]
                self.assertEqual((int(held[2]), luck["days"]), (len(shows["days"]), len(shows["days"])))
                self.assertLessEqual(luck["days"] * luck["people"] * len(luck["columns"]), steps.KEPT)
                self.assertLessEqual(len(json.dumps(shows)), 64 << 10)
                self.assertLessEqual(shows["checked"]["events"], steps.BUDGET)

    def test_a_pull_to_either_end_of_a_range_replays_on_every_kept_day(self):
        # The page keeps each day's luck for as many people as the busiest corner of the ranges is likely to bring. The
        # review's pull of the till to 2 min between customers, the busy end of its range, ran out of luck on its second day.
        for name, case in WORKED.items():
            with self.subTest(name):
                shows = once(name)["details"]["shows"]
                plan = steps.parse(case["steps"], list(case["model"]["quantities"]))
                luck = steps.unpacked(shows["luck"]["data"], shows["luck"]["people"], len(shows["luck"]["columns"]))
                best = {key: float(text) for key, text in shows["world"].items()}
                for key, ends in shows["ranges"].items():
                    for world in (steps.numbers(plan, best | {key: value}) for value in (ends if key in best else ())):
                        for day in luck:
                            steps.replay(plan, world, day)  # Too few people drawn, where the luck runs out.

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

    def test_the_events_of_a_run_are_counted_from_its_luck_as_simpy_plays_them(self):
        import simpy

        r = random.Random(5)
        for case in range(80):
            rows = [{"name": f"step {k}", "takes": r.choice([0, 0.5, 1, 2, 5]), "places": r.choice([0, 1, 1, 2]),
                     "uneven": r.choice([0, 0.5, 1, 2])} | ({"share": r.choice([0.01, 0.3, 1])} if r.random() < 0.4 else {})
                    for k in range(r.randint(1, 4))]
            come = r.choice([{"together": r.choice([1, 20])}, {"every": r.choice([0.5, 2]), "count": r.choice([1, 50]), "uneven": r.choice([0, 1, 2])},
                             {"every": r.choice([0.5, 1, 4]), "uneven": r.choice([0, 1, 2]), "until": r.choice([1, 60, 240]),
                              "busier": r.choice([[], [[30, 90, 0.5]], [[30, 90, 3], [100, 140, 2]]])}])
            plan = steps.parse({"unit": "min", "come": come, "steps": rows, "measure": {"of": "time in", "take": "average"}}, {})
            world = steps.numbers(plan, {})
            for run in range(2):
                _, events = steps.play(simpy, plan, world, steps.draw(plan, world, run, steps.expected(world)))
                self.assertEqual(steps.count_events(plan, world, run), events, (case, run, come, rows))

    def test_a_bunched_run_never_waits_back_in_time(self):
        import simpy

        # Issue 213: a time read from a busier stretch's clock can land SimPy's clock one rounding step past it. A gap of 0
        # after it then asked SimPy for a negative delay, which it refuses, and that one run failed the whole claim.
        model, spec = BUNCHED
        plan = steps.parse(spec, list(model["quantities"]))
        world = steps.numbers(plan, {"minutes_at_desk": 0.2})
        luck = steps.draw(plan, world, 9, steps.expected(world))
        record, _ = steps.play(simpy, plan, world, luck)
        pieces, steady, door = steps._clock(world), 0.0, []
        for gap in luck[0][:len(record["came"])]:
            steady = steady + int(gap) / steps.GRAIN * world["every"]
            door.append(steps._day_time(pieces, steady))
        self.assertTrue(any(came > at for came, at in zip(record["came"], door)))  # One came a rounding step after the door's time.
        self.assertEqual(record["came"], sorted(record["came"]))
        self.assertTrue(steps.same(record, steps.replay(plan, world, luck)))
        self.assertEqual(steps.work(handed(model, spec, 20))["checked"]["differ"], 0)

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
        refused = lambda spec, model=case["model"]: agent.run(request(model, steps=spec))
        response = refused(case["steps"] | {"unit": "s"})
        self.assertEqual((response["ok"], response.get("message")),
                         (False, "The steps give a time in s, but the result is in min. Write the steps and the result in the same unit"))
        # The till in seconds, against its result in minutes. Each way of writing seconds is seconds, and a unit the steps do
        # not know could be anything, so it is never taken for a time in another.
        seconds = case["steps"] | {"come": case["steps"]["come"] | {"every": "minutes_between * 60", "until": 28800},
                                   "steps": [case["steps"]["steps"][0] | {"takes": "seconds_at_till"}]}
        known = "ms, s, min, h, day, week, month or year, or in full, such as minutes"
        for unit in ("secs.", "sec.", "second(s)", "hr."):
            self.assertEqual(refused(seconds | {"unit": unit}).get("message"), f"The steps give a time in {unit.removesuffix('.')}, but the result "
                                                                                "is in min. Write the steps and the result in the same unit")
        for unit in ("Sekunden", "segundos", "fortnights"):
            self.assertEqual(refused(seconds | {"unit": unit}).get("message"),
                             f"The steps give a time in {unit}, which is not a unit of time they know. Write it as {known}")
        self.assertEqual(refused(seconds | {"unit": " "}).get("message"), f"The steps give their times in no unit. Write it as {known}")
        for unit in ("minutes waited", "Minuten"):
            self.assertEqual(refused(case["steps"], case["model"] | {"unit": unit}).get("message"),
                             f"The result is in {unit}, which the steps do not know as a unit of time. Write the result's unit as {known}")
        self.assertEqual(refused(seconds | {"unit": "s"}, case["model"] | {"unit": "min."}).get("message"),
                         "The steps give a time in s, but the result is in min. Write the steps and the result in the same unit")

    def test_a_share_or_a_count_reads_its_times_in_a_unit_the_steps_know(self):
        # So do the words. The review's appeals said "it began 78  in" with no unit, and "78 fortnights in" for a year
        # worked out in days.
        appeals, known = WORKED["appeals"], "ms, s, min, h, day, week, month or year, or in full, such as minutes"
        for unit, words in (("", "The steps give their times in no unit"),
                            ("fortnights", "The steps give a time in fortnights, which is not a unit of time they know")):
            response = agent.run(request(appeals["model"], steps=appeals["steps"] | {"unit": unit}))
            self.assertEqual((response["ok"], response.get("message")), (False, f"{words}. Write it as {known}"))

    def test_a_count_is_a_number_of_people_never_a_time_or_a_share(self):
        # Issue 213: a count of people in min was held against a limit in minutes, and reported in minutes.
        model, spec = QUIET
        for unit in ("min", "minutes", "h.", "%", "percent"):
            with self.subTest(unit):
                response = agent.run(request(model | {"unit": unit}, steps=spec))
                self.assertEqual((response["ok"], response.get("message")),
                                 (False, f"The steps count people, but the result is in {unit.removesuffix('.')}. Let the result be the count itself"))
        self.assertTrue(agent.run(request(model, steps=spec))["ok"])

    def test_p_runs_from_0_to_100_with_both_ends(self):
        # Issue 213: the format says p from 0 to 100, and 0 and 100 were refused.
        for p, at in ((0, 1.0), (50, 2.0), (100, 3.0)):
            plan = steps.parse(self.STEPS | {"measure": {"of": "wait", "take": "percentile", "p": p}}, {})
            self.assertEqual(steps.taken(plan, [3.0, 1.0, 2.0]), at)
        for p in (-1, 100.5, "50", True):
            with self.subTest(p):
                self.refused("^measure p must be a number from 0 to 100$", measure={"of": "wait", "take": "percentile", "p": p})

    def test_a_result_whose_name_says_its_unit_is_still_in_it(self):
        # Its words leave the unit out. The review's average_wait_minutes in minutes was told to give the result a unit of time.
        till = WORKED["till"]["model"]
        for result, unit in (("average_wait_minutes", "minutes"), ("average_wait_in_min", "min"), ("wait_min", "min")):
            self.assertEqual(job("till", 20, till | {"result": result, "unit": unit})["claim"], ["<", 3])
        # A share in percent was read as a fraction, against a claim of 90.
        appeals = WORKED["appeals"]["model"]
        percent = appeals | {"result": "share_decided_in_time_percent", "unit": "percent"}
        self.assertEqual(played("appeals", 20, percent)[2]["share"], played("appeals", 20)[2]["share"])

    def test_ways_of_writing_one_unit_play_the_same_runs_and_a_full_stop_after_it_is_none_in_the_words(self):
        # The review's till in min. said "it began 17 min. in, when 37 came to the till in 57 min., where 23 is usual".
        plain = played("till", 20)
        self.assertEqual(played("till", 20, unit="minutes")[2]["shows"]["days"], plain[2]["shows"]["days"])
        self.assertEqual(played("till", 20, unit="min."), plain)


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

    def test_one_claim_plays_at_most_its_budget_of_events(self):
        # Every event SimPy plays is counted, at the best guess and across the ranges.
        played, counted = counting()
        with played:
            got = steps.work(job("till", 20))
        plays, first = len(counted), counted[0]
        self.assertEqual((got["checked"]["events"], got["checked"]["runs"]), (sum(counted), plays))
        # Where runs like the first at the best guess would pass the budget, it says so after that one, before the rest.
        with played, patch.object(steps, "BUDGET", first * plays - 1):
            counted.clear()
            with self.assertRaisesRegex(ValueError, f"^One day at your best guess plays {first:,} events, and {plays:,} runs like it would play "
                                                    f"more than {first * plays - 1:,} in all[.] Play a shorter stretch"):
                steps.work(job("till", 20))
        self.assertEqual(len(counted), 1)
        # Runs across the ranges that come busier than the best guess are counted as they play, and stop at the budget.
        busy = job("till", 20)
        busy["drawn"]["minutes_between"] = [1.2] * 20
        with played:
            counted.clear()
            steps.work(busy)
            many = sum(counted)
        self.assertGreater(many, first * plays)
        budget = (many + first * plays) // 2
        with played, patch.object(steps, "BUDGET", budget):
            counted.clear()
            with self.assertRaisesRegex(ValueError, f"^These steps play more than {budget:,} events in all[.] Play a shorter stretch"):
                steps.work(busy)
        self.assertLess(sum(counted), budget)

    def test_runs_that_would_take_the_claim_past_its_budget_are_refused_before_they_are_played(self):
        # The review's light first day passed the check after that day, so the runs went ahead, and the budget stopped them
        # after about 15 CPU-s. Their luck says so before any is played: the claim is refused after the one day at the best
        # guess, in the words the budget stops a claim with.
        played, counted = counting()
        with played, self.assertRaisesRegex(ValueError, f"^These steps play more than {steps.BUDGET:,} events in all[.] Play a shorter stretch, "
                                                        "such as the busiest hour, or fewer people$"):
            steps.work(handed(*LIGHT, 1000))
        self.assertEqual(len(counted), 1)
        # Only where the count shows it. Runs that end on the budget's last event answer as before, and with one event less
        # the claim is refused before any run across the ranges is played.
        busy = job("till", 20)
        busy["drawn"]["minutes_between"] = [1.2] * 20
        with played:
            counted.clear()
            got = steps.work(busy)
        total, days = sum(counted), len(counted) - 20
        with played, patch.object(steps, "BUDGET", total):
            self.assertEqual(steps.work(busy), got)
        with played, patch.object(steps, "BUDGET", total - 1):
            counted.clear()
            with self.assertRaisesRegex(ValueError, f"^These steps play more than {total - 1:,} events in all[.]"):
                steps.work(busy)
        self.assertEqual(len(counted), days)

    def test_a_busier_stretch_brings_more_only_until_the_door_closes(self):
        def bound(until, *busier):
            plan = steps.parse({"unit": "min", "come": {"every": 1, "until": until, "busier": list(busier)}, "steps": [{"name": "till", "takes": 0.5}],
                                "measure": {"of": "wait", "take": "average"}}, {})
            return steps.expected(steps.numbers(plan, {}))
        # The review's stretch starts long after the door closes at 5 min. Nobody more comes, and every run drew luck for
        # 3,001 people all the same.
        self.assertEqual(bound(5, [10_000, 999_999_999, 999_999]), bound(5))
        # Twice as often from 3 min, with the door closing at 5, brings as many as 7 min at the usual rate.
        self.assertEqual(bound(5, [3, 10, 2]), bound(7))

    def test_a_corner_of_the_ranges_that_is_no_world_is_passed_over(self):
        # No run draws the very end of a range, so a corner that is no world refused the claim for nothing. The review's
        # three: a rush whose times as often may start at 0, a rush whose start and end may meet at 20 min, and a door
        # that may close at 0. In the last, no corner at all is a world, and the best guess alone sizes the luck.
        desk, wait = [{"name": "desk", "takes": "minutes_at_desk"}], {"of": "wait", "take": "average"}

        def claim(more, come, formula="minutes_at_desk / minutes_between"):
            quantities = dict(minutes_at_desk=dict(low=0.3, high=0.5, unit="min")) | more
            used = "".join(f" + 0 * {name}" for name in more if name != "minutes_between")
            model = dict(quantities=quantities, result="average_wait", unit="min", claim=["<", 2], formula=formula + used)
            return model, {"unit": "min", "come": come, "steps": desk, "measure": wait}
        between = dict(minutes_between=dict(low=0.9, high=1.1, unit="min"))
        cases = {
            "rush": claim(between | dict(rush=dict(low=0, high=3)), {"every": "minutes_between", "until": 60, "busier": [[30, 40, "rush"]]}),
            "window": claim(between | dict(rush_from=dict(low=10, high=20), rush_to=dict(low=20, high=30)),
                            {"every": "minutes_between", "until": 60, "busier": [["rush_from", "rush_to", 2]]}),
            "door": claim(dict(door=dict(low=0, high=60), gap=dict(low=0.9, high=1.1)), {"every": "gap", "until": "door"}, "minutes_at_desk"),
            "no corner": claim(dict(x=dict(low=0, high=1)), {"every": 1, "until": "240 * x * (1 - x)"}, "minutes_at_desk"),
        }
        for name, (model, spec) in cases.items():
            with self.subTest(name):
                sent = handed(model, spec, 200)
                got = steps.work(sent)
                status, says = steps.read(Model(model), Model(model).decided(), sent, got)[:2]
                self.assertIn(status, ("supported", "inconclusive", "counterexample"))
                self.assertRegex(says, "^Played out one by one, average wait is below 2 min in [\\d,]+ of [\\d,]+ runs")
                self.assertLessEqual(len(got["days"]) * got["people"] * len(got["columns"]), steps.KEPT)
        # A best guess that is no world is still refused.
        model, spec = cases["door"]
        model["quantities"]["door"]["best"] = 0
        with self.assertRaisesRegex(ValueError, "^come until must be above 0$"):
            steps.work(handed(model, spec, 20))

    def test_a_rate_busiest_inside_its_range_replays_there_too(self):
        # The review's rate is busiest at x 1.5, inside its range from 1 to 2. Luck kept for the corners alone held 47 days
        # of 212 people, and a pull to 1.5, which brings about 300, ran out on every day. The runs' own worlds count too now.
        model, spec = INSIDE
        shows = inside()["details"]["shows"]
        luck, plan = shows["luck"], steps.parse(spec, list(model["quantities"]))
        self.assertLessEqual(luck["days"] * luck["people"] * len(luck["columns"]), steps.KEPT)
        kept = steps.unpacked(luck["data"], luck["people"], len(luck["columns"]))
        best = {key: float(text) for key, text in shows["world"].items()}
        for x in np.linspace(1, 2, 21):
            world = steps.numbers(plan, best | {"x": float(x)})
            for day in kept:
                steps.replay(plan, world, day)  # Too few people drawn, where the luck runs out.

    def test_a_count_that_peaks_between_the_worlds_drawn_keeps_luck_for_its_peak(self):
        # Finding 7 of the fourth review: a count, or all at once, brings exactly its number, so luck was kept for the most
        # that any world drawn brings. floor() of this hump reaches 240 only at its top, x = 1.5, where no world drawn lands:
        # 239 were kept, and the page said that world brings more people than the luck holds. With too little luck, Python's
        # replay played the count short without a word, and all at once raised an IndexError.
        hump = "floor(40 + 200 * (1 - 4 * (x - 1.5)**2))"
        model = dict(quantities=dict(x=dict(low=1, high=2, best=1.1), minutes_at_desk=dict(low=0.3, high=0.5, unit="min")),
                     result="average_wait", unit="min", formula="minutes_at_desk * x", claim=["<", 1])
        for come in ({"every": 0.3, "count": hump}, {"together": hump}):
            with self.subTest(come=come):
                spec = {"unit": "min", "come": come, "steps": [{"name": "desk", "takes": "minutes_at_desk", "places": 2}],
                        "measure": {"of": "wait", "take": "average"}}
                sent = handed(model, spec, 100)
                got, plan = steps.work(sent), steps.parse(spec, list(model["quantities"]))
                day = steps.unpacked(got["luck"], got["people"], len(got["columns"]))[0]
                top = steps.numbers(plan, sent["fixed"] | sent["best"] | {"x": 1.5})
                self.assertEqual(len(steps.replay(plan, top, day)["came"]), 240)
                with self.assertRaisesRegex(ValueError, "Too few people drawn"):
                    steps.replay(plan, top, [column[:239] for column in day])

    def test_the_luck_kept_for_the_page_never_passes_its_cap(self):
        with patch.object(steps, "KEPT", 2_000):
            got = steps.work(job("till", 20))
        days, people, width = len(got["days"]), got["people"], len(got["columns"])
        self.assertLessEqual(days * people * width, 2_000)
        self.assertEqual(len(base64.b64decode(got["luck"])), 2 * days * people * width)
        # With room for less than one day, it says so after that day, before the runs across the ranges.
        played, counted = counting()
        with played, patch.object(steps, "KEPT", 300):
            with self.assertRaisesRegex(ValueError, "^One day at your best guess brings [\\d,]+ customers, too many to keep each one's luck for "
                                                    "the page[.] Play a shorter stretch"):
                steps.work(job("till", 20))
        self.assertEqual(len(counted), 1)

    def test_the_formulas_of_the_steps_have_400_parts_in_all(self):
        def spec(terms):
            # every, uneven, until, places and uneven are one part each; a sum of n names is 2n - 1 more.
            return {"unit": "min", "come": {"every": 1, "until": 10}, "measure": {"of": "wait", "take": "average"},
                    "steps": [{"name": "till", "takes": "+".join(["a"] * terms)}]}
        steps.parse(spec(198), {"a": {}})
        with self.assertRaisesRegex(ValueError, "^The formulas in the steps have 402 parts in all, more than the 400 they may have together"):
            steps.parse(spec(199), {"a": {}})
        # The review's steps: every number a formula of 395 parts.
        big = "+".join(["a/99"] * 99)
        many = {"unit": "min", "come": {"every": f"({big})/2", "count": 950, "uneven": f"({big})/a"}, "measure": {"of": "time in", "take": "average"},
                "steps": [{"name": f"step {k}", "takes": f"({big})/20", "places": 1} for k in range(6)]}
        with self.assertRaisesRegex(ValueError, "^The formulas in the steps have [\\d,]+ parts in all"):
            steps.parse(many, {"a": {}})

    def test_no_legal_steps_make_the_record_too_big_for_the_desk(self):
        """The largest details.shows any legal steps can make, worked out from the caps, as in the note beside KEPT."""
        number = len('"-1.2345678901234567e-300", ')
        part = len('["name", "' + "q" * 40 + '"], ')  # A quantity's name is the longest part, at 40 letters.
        luck = 4 * math.ceil(2 * steps.KEPT / 3)  # KEPT values of 16 bits, as base64.
        rule = steps.PARTS * part + steps.STEPS * (104 + 60) + 200  # Every part, and each step's name and keys.
        days = (steps.DAYS + 7) * number  # The days at the best guess and the marks.
        quantities = 24 * (2 * len('"' + "q" * 40 + '": ') + 3 * number)  # The world at the best guess and the ranges.
        words = (steps.STEPS + 4) * 104 + 1_000  # Step names, unit, run, plural and who; measure, claim, began, sign and checked.
        self.assertLess(luck + rule + days + quantities + words, 96 << 10)
        self.assertLess(96 << 10, solving.SHOWS)
        # The review's three steps at the caps now say why in words, small enough to send.
        fixed = dict(quantities=dict(a=dict(low=1, high=1.2), b=dict(low=0.9, high=1.1)), result="average_time", unit="min", formula="a * b", claim=["<", 5])
        wide = [{"name": f"step {k}", "takes": 0.05, "places": 0, "share": 0.4} for k in range(6)]
        for come in ({"every": 0.5, "count": 3000}, {"every": 0.5, "until": 1300}):
            row = ask(fixed, steps={"unit": "min", "come": come, "steps": wide, "measure": {"of": "time in", "take": "average"}})
            self.assertEqual(row["status"], "error")
            self.assertRegex(row["details"]["error"], "^The simpy steps failed[.] ValueError: One day at your best guess plays [\\d,]+ events, "
                                                      "and 1,001 runs like it would play more than 4,000,000 in all[.] ")
            self.assertLess(len(json.dumps(row)), 4096)


class WordsTests(unittest.TestCase):
    """What the words say, each held against the runs they speak of."""

    def test_places_left_out_are_named_in_what_it_takes_for_granted(self):
        # The clinic with no places given: the observation, where anyone can sit, becomes one chair.
        case = WORKED["clinic"]
        known = {name: {} for name in case["model"]["quantities"]}
        best = {name: (row["low"] + row["high"]) / 2 for name, row in case["model"]["quantities"].items()}

        def granted(drop):
            spec = json.loads(json.dumps(case["steps"]))
            for k in drop:
                del spec["steps"][k]["places"]
            plan = steps.parse(spec, known)
            return steps.granted(plan, steps.numbers(plan, best))
        self.assertIn("; that the check-in desk, the vaccinator and the observation each have one place, as the steps give none; ", granted([0, 1, 2]))
        self.assertIn("; that the observation has one place, as the steps give none; ", granted([2]))
        self.assertNotIn("one place", granted([]))

    def test_runs_with_no_number_are_left_out_of_the_tally_and_never_called_the_closest_call(self):
        row = xray()
        says, shows = row["details"]["says"], row["details"]["shows"]
        days = shows["days"]
        numbered = [day for day in days if day is not None]
        fine, none = sum(holds(shows["claim"], day) for day in numbered), len(days) - len(numbered)
        self.assertGreater(none, 0)
        self.assertIn(f" At your best guess it holds on {fine} of {len(numbered)} days; on {none} more, nobody reached the x-ray, so they give "
                      "no number. ", says)
        # So do the 1,000 runs across the ranges, whose share counts only the runs with a number.
        held, known, more = map(int, re.search(" in (\\d+) of (\\d+) runs; in (\\d+) more, nobody reached the x-ray, so they give no number[.] ",
                                               says).groups())
        self.assertEqual(known + more, 1000)
        self.assertAlmostEqual(row["details"]["share"], held / known, places=6)
        self.assertNotIn("nan", says)
        # The ordinary day is the middle of those with a number, and the biggest miss is one of them that misses.
        self.assertEqual(days[shows["ordinary"]], sorted(numbered)[(len(numbered) - 1) // 2])
        self.assertFalse(holds(shows["claim"], days[shows["worst"]]))
        self.assertIn(f" the biggest miss gives {Model(XRAY[0]).decided().reading(days[shows['worst']])}. ", says)
        # How that day began speaks of the x-ray, whose wait is measured.
        self.assertRegex(says, " On that day it began [\\d.]+ min in, when .* at the x-ray")

    def test_a_count_of_nobody_is_0(self):
        # Issue 213: fewer than 1 waits over 10 min. A run in which nobody came gave no number, so it was left out of the
        # share, and where such runs were more than half, as when the door shuts after 10 min, the claim was refused.
        model, spec = QUIET
        short = ask(model, steps=spec | {"come": spec["come"] | {"until": 10}})
        self.assertRegex(short["details"].get("says", short["details"].get("error")), "^Played out one by one, people waiting over 10 is below 1 in [\\d,]+ of 1,000 runs[.] ")
        row = quiet()
        says, shows = row["details"]["says"], row["details"]["shows"]
        self.assertRegex(says, "^Played out one by one, people waiting over 10 is below 1 in [\\d,]+ of 1,000 runs[.] At your best guess it holds on [\\d,]+ of 100 days[.] ")
        self.assertNotIn("nobody came", says)
        # The days on which nobody came count 0, as the page replays them.
        plan = steps.parse(spec, list(model["quantities"]))
        world = steps.numbers(plan, {name: float(text) for name, text in shows["world"].items()})
        luck = steps.unpacked(shows["luck"]["data"], shows["luck"]["people"], len(shows["luck"]["columns"]))
        empty = [d for d, day in enumerate(luck) if not steps.replay(plan, world, day)["came"]]
        self.assertGreater(len(empty), 10)
        self.assertEqual({shows["days"][d] for d in empty}, {0})

    def test_how_the_biggest_miss_began_is_said_only_the_way_the_claim_misses(self):
        # Issue 214: for an average wait above 1 min, the biggest miss is the day with the shortest waits, yet it was said to
        # have begun when a line formed; and the friend's shortest longest silence was said to have lasted twice the usual.
        for name, claim in (("till", [">", 1.0]), ("friend", [">", 35])):
            with self.subTest(name):
                status, says, details = played(name, 100, WORKED[name]["model"] | {"claim": claim})
                self.assertRegex(says, "; the biggest miss gives ")
                self.assertEqual(details["shows"]["began"], {})
                self.assertNotRegex(says, " it began | ran long from the start| Its longest gap began| Its (longest|shortest) was one at")
        # A time held below a limit misses where times run long, and so does a share within a time held above one. A count
        # within a time falls when fewer come as well as when they wait longer, so it misses neither way for sure.
        for take, op, long in (("average", "<", True), ("longest", "<=", True), ("percentile", ">", False), ("share within", ">=", True),
                               ("share within", "<", False), ("count over", "<", True), ("share over", ">", False), ("count within", ">", False),
                               ("count within", "<=", False)):
            self.assertEqual(steps._misses_long({"measure": {"take": take}}, op), long, (take, op))

    def test_a_count_within_a_time_held_above_a_limit_is_not_read_as_missing_long(self):
        # Finding 1 of the fourth review: at a quiet till, the days with fewer than 180 served within 1 min are those when
        # fewer came, with less waiting at every eighth than the days that hold. Yet the biggest miss was told as a line that
        # formed, and those days were said to look like the rest. The share within 1 min does miss on more waiting.
        quantities = dict(minutes_between=dict(low=2, high=3, unit="min"), seconds_at_till=dict(low=25, high=35, unit="s"))
        for take, unit, claim, long in (("count within", "", [">=", 180], False), ("share within", "%", [">=", 97], True)):
            with self.subTest(take):
                model = dict(quantities=quantities, result="served_soon", unit=unit, claim=claim,
                             formula="480 / minutes_between * (1 - seconds_at_till / 60 / minutes_between)")
                spec = {"unit": "min", "come": {"every": "minutes_between", "until": 480, "who": "customers"},
                        "steps": [{"name": "till", "takes": "seconds_at_till / 60", "places": 1}], "measure": {"of": "wait", "take": take, "than": 1}}
                says = ask(model, steps=spec)["details"]["says"]
                self.assertRegex(says, "; the biggest miss gives ")
                self.assertEqual(" it began " in says, long, says)
                if not long:
                    self.assertNotIn(" No early sign stands out", says)

    def test_no_sign_is_said_to_stand_out_where_none_was_looked_for(self):
        # Issue 214: the levels of waiting are weighed at or past a level, which cannot show runs that miss with less waiting,
        # as an average wait above 1 min does; and for gaps held above a limit, every level is passed over. Yet runs that miss
        # were said to look much like the rest.
        for name, claim in (("till", [">", 1.0]), ("friend", [">", 35])):
            with self.subTest(name):
                status, says, details = played(name, 100, WORKED[name]["model"] | {"claim": claim})
                self.assertRegex(says, "; the biggest miss gives ")
                self.assertNotIn(" No early sign stands out", says)
        # The till's own claim, below 3 min, weighs them the way it misses, and says so where nothing stands out.
        m = Model(WORKED["till"]["model"]).decided()
        results = np.where(np.arange(1000) % 10 < 3, 4.0, 1.0)
        level = [[float(k % 7), 0, 0, 0, 0, 0, 0] for k in range(1000)]
        marks, when = [60.0 * j for j in range(1, 8)], lambda mark: f"{mark:g} min in"
        self.assertEqual(steps.sign(m, results, level, marks, when, False, "min")[0][:27], " No early sign stands out: ")
        self.assertEqual(steps.sign(m, results, level, marks, when, False, "min", toward=False), ("", None))
        friend = Model(WORKED["friend"]["model"] | {"claim": [">", 35]}).decided()
        self.assertEqual(steps.sign(friend, np.where(np.arange(1000) % 10 < 3, 20.0, 50.0), level, marks, when, True, "days"), ("", None))

    def test_what_is_usual_counts_the_busier_stretches_and_only_the_share_of_that_step(self):
        import simpy

        # The cafe's morning the review read: its line began 16 min in, and the busier stretch, 60 to 120 min at 1.8 times
        # as often, lies inside it. By the steps' own rates, one comes every 1.1 min, and 1.8 times as many while busier.
        case = WORKED["cafe"]
        plan = steps.parse(case["steps"], list(case["model"]["quantities"]))
        best = steps.numbers(plan, {name: (row["low"] + row["high"]) / 2 for name, row in case["model"]["quantities"].items()})
        record, _ = steps.play(simpy, plan, best, steps.draw(plan, best, 95, steps.expected(best)))
        said, how = steps.began(plan, best, record, "min")
        usual = ((how["until"] - how["at"]) + 0.8 * max(0.0, min(how["until"], 120) - max(how["at"], 60))) / 1.1
        self.assertEqual(how["came"], 174)
        self.assertAlmostEqual(how["usual"], usual, places=9)
        self.assertIn(f" 174 came to the barista in {steps._round(how['until'] - how['at'])} min, where 136 is usual,", said)
        # Whether one needs the x-ray has nothing to do with the doctor after it: everyone who comes reaches the doctor.
        spec = {"unit": "min", "come": {"every": 1, "until": 120, "uneven": 0}, "measure": {"of": "wait", "take": "longest"},
                "steps": [{"name": "x-ray", "takes": 0, "places": 0, "share": 0.5}, {"name": "doctor", "takes": 1.2, "places": 1, "uneven": 0}]}
        plan = steps.parse(spec, {})
        world = steps.numbers(plan, {})
        record, _ = steps.play(simpy, plan, world, steps.draw(plan, world, 0, steps.expected(world)))
        said, how = steps.began(plan, world, record, "min")
        self.assertAlmostEqual(how["usual"], how["until"] - how["at"], places=9)
        self.assertNotIn(" is usual", said)

    def test_how_a_miss_began_is_left_unsaid_where_the_one_it_picks_needed_no_step(self):
        # The review's till, where half the customers need the till and the measure takes the shortest. The one it picks
        # needed none of the steps, which once failed the claim with "max() iterable argument is empty".
        till = WORKED["till"]["steps"]["steps"][0]
        for of in ("wait", "done", "time in"):
            with self.subTest(of):
                status, says, details = played("till", 20, steps=[till | {"share": 0.5}], measure={"of": of, "take": "shortest"})
                self.assertEqual(details["shows"]["began"], {})
                self.assertNotRegex(says, " On that day it began | Its shortest was one at ")

    def test_the_early_sign_is_counted_on_runs_that_had_no_part_in_picking_it(self):
        m = Model(WORKED["till"]["model"]).decided()  # Average wait below 3 min: a run that gives 4 misses it.
        # Runs in pairs. Three pairs in ten miss. On the first of each pair, 6 waiting at the first mark goes with a miss; on
        # the second, it goes with three misses in twenty pairs, and with one pair in ten that holds.
        pair = np.arange(1000) // 2
        miss = pair % 10 < 3
        results = np.where(miss, 4.0, 1.0)
        first = np.arange(1000) % 2 == 0
        waiting = np.where(first, np.where(miss, 6, 0), np.where(miss & (pair % 20 < 3) | (pair % 10 == 5), 6, 0))
        signs = [[float(w), 0, 0, 0, 0, 0, 0] for w in waiting]
        said, sign = steps.sign(m, results, signs, [60.0 * j for j in range(1, 8)], lambda mark: f"{mark:g} min in", False, "min")
        self.assertEqual(said, " The early sign: when 6 or more are waiting 60 min in, the claim fails in 75 of those 125 runs, against 150 of all "
                               "500. Those 500 runs had no part in picking it.")
        self.assertEqual((sign["runs"], sign["failed"], sign["all"], sign["all_failed"]), (125, 75, 500, 150))
        # Where the sign that was picked tells nothing on the other runs, no sign stands out.
        waiting = np.where(first, np.where(miss, 6, 0), np.where(~miss & (pair % 10 == 5), 6, 0))
        said, sign = steps.sign(m, results, [[float(w), 0, 0, 0, 0, 0, 0] for w in waiting], [60.0 * j for j in range(1, 8)],
                                lambda mark: f"{mark:g} min in", False, "min")
        self.assertEqual((said[:31], sign), (" No early sign stands out: unti", None))

    def test_the_format_says_where_luck_stops(self):
        self.assertIn("No one time or gap goes past 32 times its average.", CARD.code.plain.format)
        self.assertEqual(steps.GRAIN * 32, 65536)


class SameTests(unittest.TestCase):
    def test_the_same_steps_give_the_same_evidence_byte_for_byte_here_and_in_a_fresh_process(self):
        case = WORKED["emergency"]
        digest = lambda row: sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        # Played once here, after or before the other questions, and once in a process of its own.
        here = [digest(once("emergency"))] * 2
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
        row = drawn()
        self.assertRegex(row["details"]["says"], "^With no steps to play out, these are draws of the formula. ")
        self.assertEqual((row["details"]["shows"]["kind"], len(row["details"]["shows"]["runs"])), ("formula", 1000))
        # So the card promises a run, a miss and an early sign only with steps, and the sign only where one stands out.
        self.assertEqual(CARD.always, "With steps, it brings back an ordinary run, a bad one and how it began, and the early sign with its "
                                      "odds where one stands out.")
        self.assertNotIn(" early sign", row["details"]["says"])

    def test_code_that_asks_for_places_hands_over_the_same_kind_of_record(self):
        row = coded()
        says, shows = row["details"]["says"], row["details"]["shows"]
        self.assertRegex(says, "^Played out step by step, average wait is below 3 minutes in ")
        self.assertRegex(says, " An ordinary run gives [\\d.]+ minutes; the biggest miss gives [\\d.]+ minutes[.] Its longest wait, ")
        self.assertRegex(says, "( The early sign: when \\d+ or more are waiting at [\\d.]+ on the clock, | No early sign stands out: )")
        self.assertEqual((shows["kind"], len(shows["runs"]), sorted(shows["lines"])), ("code", 1000, sorted({str(shows["ordinary"]), str(shows["worst"])})))

    def test_someone_who_gives_up_waits_only_until_they_leave(self):
        from formalgen.solvers import simpy as solver

        # Issue 213: one who gave up after 5 min was read as waiting to the end of the run, so a wait of 471 min was said,
        # and they were counted as waiting at every mark after they left.
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            row = ask(GIVING, code=GIVEUP)
        says, shows = row["details"]["says"], row["details"]["shows"]
        rows, = shows["lines"][str(shows["worst"])]
        self.assertTrue(any(granted is None and left is not None for _, granted, left in rows))
        longest = float(re.search(" Its longest wait, ([\\d.]+), came at the end of a line that formed at ", says)[1])
        self.assertLessEqual(longest, 5)
        # Waiting at each mark: one who gave up at 6 min, one granted a place at 7, and one still waiting when the run ends.
        got = solver._record(dict(claim=["<", 5.5], scale=5.0), [5.0], [[[[1.0, None, 6.0], [2.0, 7.0, 8.0], [3.0, None, None]]]], [480.0])
        self.assertEqual(got["signs"], [[1] * 7])

    def test_someone_who_leaves_the_line_by_the_queue_waits_only_until_they_leave(self):
        # Issue 227: one who left by taking their request out of the queue was read as waiting to the end of the run. The
        # longest wait read 118 where a with block read 5, and 94 rows of the worst run were never closed.
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            row = ask(GIVING, code=LEAVE)
        says, shows = row["details"]["says"], row["details"]["shows"]
        longest = float(re.search(" Its longest wait, ([\\d.]+), came at the end of a line that formed at ", says)[1])
        self.assertLessEqual(longest, 5)
        # Only those still within their 5 min when the run ends are still waiting then.
        rows, = shows["lines"][str(shows["worst"])]
        self.assertTrue(any(granted is None and left is not None for _, granted, left in rows))
        self.assertEqual([asked for asked, granted, left in rows if granted is None and left is None and asked < 480 - 5], [])

    def test_code_tells_how_a_bad_run_began_only_where_its_runs_show_the_way_it_misses(self):
        # Finding 1 of the fourth review: the line behind the biggest miss was told, and the lack of a sign said, as if a
        # miss came with more waiting. Idle time held below 50 min misses on the quiet runs, which had a third of the
        # waiting of the rest, yet they were said to look much like it. An average wait held above 1 min misses there too.
        slow = "minutes_per_customer**2 / (minutes_between - minutes_per_customer)"
        for result, claim, formula, told in (("idle_minutes", ["<", 50], "120 * (1 - minutes_per_customer / minutes_between)", False),
                                             ("average_wait", [">", 1], slow, False), ("average_wait", ["<", 1.5], slow, True)):
            with self.subTest(result=result, claim=claim), patch.object(solving, "FULLER", ("simpy", "pymc")):
                says = ask(TILLING | dict(result=result, formula=formula, claim=claim), code=TILL)["details"]["says"]
                self.assertRegex(says, "; the biggest miss gives ")
                self.assertEqual(" Its longest wait, " in says, told, says)
                if not told:
                    self.assertNotIn(" No early sign stands out", says)

    def test_the_line_behind_the_longest_wait_is_walked_back_within_its_own_place(self):
        # Finding 2 of the fourth review: the line was walked back over every place's requests at once. Each patient's turn
        # at the desk, granted at once, stopped it where the one who waited longest asked for the nurse, at 30.5.
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            row = ask(NURSING, code=NURSE)
        self.assertIn(" Its longest wait, 75, came at the end of a line that formed at 1.5 on its clock: 30 asked for a place in that "
                      "stretch, where 4.5 is usual.", row["details"]["says"])

    def test_what_a_run_noted_is_kept_as_it_was_when_the_run_ended(self):
        import gc
        from formalgen.solvers import simpy as solver

        # Python closes the with block of one still waiting after the run, at no set time, and that takes their request
        # out of the line. What the runs hand over is the same whenever the collector comes, or if it never does.
        whole = fuller_model._job("simpy", dict(code=GIVEUP), Model(GIVING).decided())
        job = whole | dict(runs=3, drawn={name: values[:3] for name, values in whole["drawn"].items()})
        found, before = [], gc.get_threshold()
        try:
            for threshold in (0, 1):
                gc.collect()
                gc.set_threshold(threshold)
                found.append(solver._play(job))
        finally:
            gc.set_threshold(*before)
        self.assertEqual(found[0], found[1])
        self.assertTrue(any(granted is None and left is None for places in found[0]["lines"].values() for rows in places for _, granted, left in rows))

    def test_a_request_that_leaves_the_queue_by_any_means_leaves_the_line_then(self):
        import simpy
        from formalgen.solvers import simpy as solver

        # One holds the only place from 0 to 10, and nine wait for it. The code takes them out of the queue each way a list
        # allows. One taken out and put back at once, as when the line is put in another order, is still in it.
        env, places = simpy.Environment(), []
        desk = solver._logged(simpy.Resource, places, env)(env, 1)
        rows, = places
        holding, asked, queue = desk.request(), [desk.request() for _ in range(9)], desk.queue

        def leaving():
            yield env.timeout(1)
            queue.remove(asked[0])
            yield env.timeout(1)
            queue.pop(0)
            yield env.timeout(1)
            queue[0:1] = []
            yield env.timeout(1)
            queue[0] = queue[0]
            queue.insert(0, queue.pop(1))
            yield env.timeout(1)
            kept = [queue.pop(0), queue.pop(0)]
            queue.clear()
            queue.extend(kept)
            yield env.timeout(1)
            moved = [queue.pop(), queue.pop()]
            queue.append(moved[1])
            queue.append(moved[0])

        def ending():
            yield env.timeout(10)
            desk.release(holding)
        env.process(leaving())
        env.process(ending())
        env.run(until=20)
        self.assertEqual([row[2] for row in rows[1:]], [1, 2, 3, None, None, 5, 5, 5, 5])
        self.assertEqual([row[1] for row in rows[1:]], [None] * 4 + [10] + [None] * 4)
        queue *= 0
        self.assertEqual((list(desk.queue), rows[4][2]), ([], 20))

    def test_each_run_of_code_keeps_the_digits_its_verdict_needs(self):
        # In four digits a run of 2.99996 read 3, which misses a claim below 3 on the page and holds in the sentence.
        with patch.object(solving, "FULLER", ("simpy", "pymc")):
            row = ask(WAIT, code="average_wait = 2.99996 + 0 * minutes_between * minutes_to_serve\n")
        shows = row["details"]["shows"]
        self.assertEqual({float(value) for value in shows["runs"]}, {2.99996})
        self.assertTrue(all(holds(shows["claim"], float(value)) for value in shows["runs"]))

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

    def pulls(self, model, spec, more, row, also=()):
        """Each end of each range, and any other pulls asked for, with what Python's replay of the kept luck gives there."""
        shows = row["details"]["shows"]
        plan = steps.parse(spec, {name: {} for name in [*model["quantities"], *more]})
        luck = steps.unpacked(shows["luck"]["data"], shows["luck"]["people"], len(shows["luck"]["columns"]))
        best = {name: float(text) for name, text in shows["world"].items()}
        uneven = lambda world: [world.get("uneven"), *(step["uneven"] for step in world["steps"])]
        found = []
        ends = [{name: value} for name, both in shows["ranges"].items() for value in (both if name in best else ())]
        for moved in [*ends, *also]:
            world = steps.numbers(plan, best | moved)
            try:
                if uneven(world) != uneven(steps.numbers(plan, best)):
                    raise ValueError("Too few people drawn: the luck was kept for another unevenness")
                days = [steps.taken(plan, steps.each(plan, world, steps.replay(plan, world, day)), shows["whole"]) for day in luck]
                found.append(dict(world=moved, expect=sum(holds(shows["claim"], day) for day in days), known=sum(math.isfinite(day) for day in days)))
            except ValueError as error:
                self.assertIn("Too few people drawn", str(error))
                found.append(dict(world=moved, expect="nothing"))
        unused = next((name for name in model["quantities"] if name not in best), "nobody_uses_this")
        return found + [dict(world={unused: 1.0}, expect="unused")]

    def test_the_form_replays_each_kept_run_and_a_pulled_world_as_python_does(self):
        with TemporaryDirectory() as folder:
            files, kinds = [], []
            cases = [(name, WORKED[name]["model"], WORKED[name]["steps"], {}, once(name)) for name in ("till", "friend", "bookclub", "server")]
            # The rate busiest inside its range, pulled there; and the till pulled past its busy end, where the luck runs out
            # and the page says so.
            also = {"inside": [{"x": 1.5}, {"x": 1.25}], "till": [{"minutes_between": 1.0}]}
            # Days on which nobody came and count 0, days at a tie with the claim's limit, a bunched day that would have gone back
            # in time, and a pull that takes the times past 1,000.
            more_cases = [("x-ray", *XRAY, {}, xray()), ("inside", *INSIDE, {}, inside()), ("quiet", *QUIET, {}, quiet()), ("tie", *TIE, {}, tie()),
                          ("bunched", *BUNCHED, {}, bunched()), ("door", *DOOR, {}, door()), ("flat", *FLAT, {}, flat()),
                          ("big pull", *BIG_PULL, {}, big_pull()),
                          *((name, model, spec, {}, ask(model, steps=spec)) for name, model, spec in EXACT_CASES)]
            for name, model, spec, more, row in [*cases, ("till, doubted", *doubted()), *more_cases]:
                pulls = self.pulls(model, spec, more, row, also.get(name, ()))
                if name in also:
                    self.assertEqual([pull["expect"] == "nothing" for pull in pulls[-1 - len(also[name]):-1]], [name == "till"] * len(also[name]))
                kinds += [pull["expect"] if isinstance(pull["expect"], str) else "count" for pull in pulls]
                files.append(Path(folder) / f"{len(files)}.json")
                files[-1].write_text(json.dumps(dict(name=name, check=row, claim={}, model=model, pulls=pulls)))
            with patch.object(solving, "FULLER", ("simpy", "pymc")):
                close = ask(CLOSE | dict(formula="minutes_between + 1"), code="result = 3 - 1e-7 if chance(0.5) else 3 + 1e-7\n")
            for name, row in (("code", coded()), ("formula", drawn()), ("code, close", close),
                              ("formula, close", ask(CLOSE | dict(formula="3 + (minutes_between - 2) / 1000000")))):
                files.append(Path(folder) / f"{len(files)}.json")
                files[-1].write_text(json.dumps(dict(name=name, check=row, claim={}, model=WORKED["till"]["model"], pulls=[])))
            run = subprocess.run([shutil.which("node"), "tests/solver_simpy_form.mjs", *map(str, files)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stdout.splitlines()[-1:]), (0, ["0 problems"]), run.stdout + run.stderr)
        self.assertEqual(set(kinds), {"count", "nothing", "unused"})


if __name__ == "__main__":
    unittest.main()
