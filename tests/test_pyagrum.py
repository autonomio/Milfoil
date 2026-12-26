"""pyAgrum as a solver: its binding, its guards, a repeat giving the same answer, and its arithmetic checked against
pyAgrum's own and against hand counting."""

from copy import deepcopy
import hashlib
from itertools import islice, product
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

from formalgen.solver_evidence import Claim
from formalgen.solvers import pyagrum as engine
from formalgen.solvers import _pyagrum_run as work

sys.path.insert(0, str(Path(__file__).parent))
from test_pyagrum_questions import WHICKHAM, boiler, car, whickham, wifi  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
# The first redraw of the Whickham counts begins so, and the first three hash so, on a Mac and on Linux alike.
FIRST = [74, 43, 1, 0]
DIGEST = "00f0e097b1ca5718dbdcccd83dd7e6ddd5f0e1f3b96faae21d3ce4d17fac8e2b"


def ask(binding, claim_id="question"):
    return engine.run(Claim(claim_id, "A question", parameters=binding))


def refused(test, binding, *words):
    """The binding is turned down with words that say what to change, and nothing runs."""
    with patch.object(engine, "_isolated", side_effect=AssertionError("ran")):
        found = ask(binding)
    test.assertEqual(found.status, "error", binding)
    for word in words:
        test.assertIn(word, found.details["reason"])
    return found.details["reason"]


def simple(**effect):
    """Made up: 100 people, a cause and an effect."""
    binding = {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
               "counts": [{"x": a, "y": b, "n": n} for (a, b), n in {("no", "no"): 30, ("no", "yes"): 20, ("yes", "no"): 15,
                                                                      ("yes", "yes"): 35}.items()],
               "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", 0]}}
    binding["effect"].update(effect)
    return binding


def even_fixes(a=0.1, b=0.1):
    """Made up: two fixes, each mending one of two faults, that take as long. Where the two faults are as likely, the fixes
    cost the same, before checking the sign and after either answer: the sign tells nothing."""
    return {"things": {"fault": ["a", "b", "c"], "sign": ["no", "yes"]}, "arrows": ["fault -> sign"],
            "chances": [{"of": "fault", "chances": {"a": a, "b": b, "c": round(1 - a - b, 10)}},
                        *({"of": "sign", "given": {"fault": f}, "chances": {"no": 0.5, "yes": 0.5}} for f in "abc")],
            "diagnose": {"cause": "fault", "checks": {"sign": 1},
                         "fixes": {"mend a": {"takes": 1, "works": {"a": 1, "b": 0, "c": 0}},
                                   "mend b": {"takes": 1, "works": {"a": 0, "b": 1, "c": 0}}},
                         "if_it_fails": 11.1, "unit": "minutes", "claim": ["a", "<", 0.5]}}


class Binding(unittest.TestCase):
    """What the agent writes is checked before anything runs, and every refusal says what to change."""

    def test_the_drawing(self):
        refused(self, {**simple(), "arrows": ["x -> y", "y -> x"]}, "circle", "x -> y -> x")
        refused(self, {**simple(), "arrows": ["x => y"]}, "cause -> effect")
        refused(self, {**simple(), "arrows": ["x -> z"]}, "'z'", "hidden")
        refused(self, {**simple(), "arrows": ["x -> y", "x -> y"]}, "drawn twice")
        refused(self, {**simple(), "arrows": ["x -> x"]}, "itself")
        refused(self, {**simple(), "things": {"x": ["no", "yes"], "y": ["no", "no"]}}, "twice")
        refused(self, {**simple(), "things": {"x": ["no"], "y": ["no", "yes"]}}, "2 to 12 states")
        refused(self, {**simple(), "hidden": {"x": ["x", "y"]}}, "one of the things")
        refused(self, {**simple(), "hidden": {"h": ["x"]}}, "2 to 6 different things")

    def test_the_numbers(self):
        missing = simple()
        missing["counts"] = missing["counts"][:3]
        refused(self, missing, "No count for x yes and y yes", "0 where nobody was seen")
        doubled = simple()
        doubled["counts"].append(dict(doubled["counts"][0]))
        refused(self, doubled, "counted twice")
        negative = simple()
        negative["counts"][0]["n"] = -1
        refused(self, negative, "whole number")
        partial = simple()
        partial["things"]["z"] = ["no", "yes"]
        partial["arrows"].append("z -> y")
        refused(self, partial, "y is counted but its cause z is not. Count z too, or give y as chances")
        stated = {"things": {"x": ["no", "yes"], "y": ["no", "yes"]}, "arrows": ["x -> y"],
                  "chances": [{"of": "x", "chances": {"no": 0.5, "yes": 0.5}},
                              {"of": "y", "given": {"x": "no"}, "chances": {"no": 0.6, "yes": 0.6}},
                              {"of": "y", "given": {"x": "yes"}, "chances": {"no": 0.5, "yes": 0.5}}],
                  "effect": simple()["effect"]}
        refused(self, stated, "add up to 1.2, not 1")
        stated["chances"][1]["chances"] = {"no": 0.4, "yes": 0.6}
        del stated["chances"][2]
        refused(self, stated, "No chances of y given x yes")
        stated["chances"].append({"of": "y", "given": {"x": "yes"}, "chances": {"no": {"low": 0.2, "high": 0.4}, "yes": {"low": 0.6, "high": 0.8}}})
        refused(self, stated, "more than one range")
        stated["chances"][2]["chances"] = {"no": {"low": 0.2, "high": 1}, "yes": 0.4}
        refused(self, stated, "reaches 1")
        stated["chances"][2]["chances"] = {"no": float("nan"), "yes": 0.4}
        refused(self, stated, "no NaN")

    def test_the_question(self):
        refused(self, simple(of="z"), "'z' is not one of the things")
        refused(self, simple(doing="maybe"), "not a state of x")
        refused(self, simple(instead="yes"), "two different states")
        refused(self, simple(claim=["=", 0]), "<, <=, > or >=")
        refused(self, {**simple(), "hidden": {"h": {"affects": ["x", "y"], "strength": {"common": 0.5, "changes": 2}}}},
                "The strength of h, common, must be a number from 1.01 to 100")
        named = whickham()  # One number is refused in the question's own words for its two groups and what happened to them.
        named["hidden"] = {"other": {"affects": ["smokes", "died"], "strength": 2}}
        refused(self, named, 'The strength of other is two numbers, as {"common":3,"changes":2}: common is at most how many times '
                "as common everything not drawn is among smokers as among non-smokers, or the other way round, and changes is at "
                "most how many times it changes the chance that they died within 20 years, each from 1.01 to 100. One number "
                "would hide two separate assumptions")
        both = simple()
        both["wait"] = boiler()["wait"]
        refused(self, both, "exactly one thing")
        refused(self, {**wifi(), "hidden": {"h": ["cable_slow", "router_hot"]}}, "hidden is not part of it")
        question = wifi()
        question["diagnose"]["seen"] = {"cable_slow": "maybe"}
        refused(self, question, "not a state of cable_slow")
        question = wifi()
        del question["diagnose"]["if_it_fails"]
        refused(self, question, "fixes and if_it_fails together")
        waiting = boiler()
        waiting["wait"]["chance"] = [0.1, 0.2]
        refused(self, waiting, "one for each of the 4 periods")
        waiting = boiler()
        waiting["wait"]["after"] = "later"
        refused(self, waiting, "act anyway")

    def test_a_list_or_object_where_a_name_or_operator_belongs_says_what_to_change(self):
        # Issues 191 and 198: each was looked up among names, and raised "unhashable type" out of run().
        refused(self, simple(of=["smokes"]), 'effect of: ["smokes"] is not one of the things: x and y')
        refused(self, simple(claim=[[">"], 0]), 'Write the claim of the effect as [">", 0], with <, <=, > or >=')
        refused(self, simple(on={"name": "y"}), 'effect on: {"name": "y"} is not one of the things: x and y')
        refused(self, simple(outcome=["yes"]), 'effect outcome: ["yes"] is not a state of y: no or yes')
        refused(self, {**simple(), "hidden": {"h": [["x"], "y"]}}, "hidden h lists 2 to 6 different things it could influence")
        refused(self, {**simple(), "hidden": {"h": {"affects": ["x", {"y": 1}], "strength": {"common": 2, "changes": 2}}}},
                "hidden h lists 2 to 6 different things it could influence, from x and y")
        for where, value, words in ((("chances", 0, "of"), ["fault"], 'chances of ["fault"]: that is not one of the things: '),
                                    (("diagnose", "cause"), ["fault"], 'diagnose cause: ["fault"] is not one of the things'),
                                    (("diagnose", "claim", 1), [">"], 'Write the claim of the diagnosis as ["fuse", ">", 0.5]'),
                                    (("diagnose", "claim", 0), ["mesh"], 'The claim names ["mesh"], which is not a state of the cause')):
            question = wifi()
            *path, last = where
            place = question
            for key in path:
                place = place[key]
            place[last] = value
            refused(self, question, words)
        waiting = boiler()
        waiting["wait"]["claim"] = [{"op": ">"}, 0]
        refused(self, waiting, 'Write the claim of waiting as [">", 0], with <, <=, > or >=')

    def test_no_value_of_a_binding_is_looked_up_before_it_is_known_to_be_text(self):
        # Each value of an effect, with chances and with a strength, a diagnosis and a wait, written in turn as a list or an
        # object: each is refused in words, and none raises anything else.
        strong = {**simple(), "hidden": {"h": {"affects": ["x", "y"], "strength": {"common": 2, "changes": 2}}}}
        ranged = boiler()
        ranged["wait"].update(act_cost={"low": 2000, "high": 3000}, gain={"low": 100, "high": 150})

        def places(value, path=()):
            yield path
            for key, item in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
                yield from places(item, (*path, key))

        for binding in (simple(), whickham(), strong, wifi(), car(), boiler(), ranged):
            for path in list(places(binding))[1:]:
                for value in (["smokes"], [[">"], 0], {"a": 1}):
                    changed = deepcopy(binding)
                    place = changed
                    for key in path[:-1]:
                        place = place[key]
                    place[path[-1]] = value
                    try:
                        engine.check(changed)
                    except engine._Wrong as wrong:
                        self.assertNotIn("unhashable", str(wrong))
                    except Exception as error:
                        self.fail(f"{'/'.join(map(str, path))} as {json.dumps(value)}: {type(error).__name__}: {error}")

    def test_nothing_that_reads_a_file_or_runs_code_gets_through(self):
        refused(self, {**simple(), "file": "/etc/passwd"}, "file is not part of it")
        refused(self, {**simple(), "code": "import os"}, "code is not part of it")
        refused(self, {"wait": {**boiler()["wait"], "script": "x"}}, "script is not part of it")
        refused(self, {**simple(), "things": {"x": ["no", "__import__('os')"], "y": ["no", "yes"]}}, "plain words")
        refused(self, {**simple(), "things": {"x{a|b}": ["no", "yes"], "y": ["no", "yes"]}}, "cannot name a thing")
        refused(self, {**simple(), "labels": {"x": "<script>"}}, "plain words")
        refused(self, {**simple(), "things": {"x": ["no", "yes; rm -rf"], "y": ["no", "yes"]}}, "plain words")
        job = engine.check(whickham())

        def plain(value):
            if isinstance(value, dict):
                return all(isinstance(key, str) and plain(item) for key, item in value.items())
            if isinstance(value, list):
                return all(plain(item) for item in value)
            return value is None or type(value) in (str, int, float, bool)

        self.assertTrue(plain(job))
        self.assertEqual(set(job), {"kind", "things", "arrows", "hidden", "labels", "counted", "counts", "stated", "rows", "seconds",
                                    "question", "ranges", "work"})

    def test_sizes_are_limited_before_anything_runs(self):
        many = {f"t{i}": ["a", "b"] for i in range(13)}
        refused(self, {**simple(), "things": many}, "2 to 12 names")
        refused(self, {**simple(), "things": {"x": [f"s{i}" for i in range(13)], "y": ["no", "yes"]}}, "2 to 12 states")
        wide = {f"t{i}": [f"s{j}" for j in range(12)] for i in range(5)}
        refused(self, {**simple(), "things": wide, "arrows": []}, "combinations", "100,000")
        table = {name: [f"s{j}" for j in range(12)] for name in "abcd"}
        refused(self, {**simple(), "things": table, "arrows": ["a -> d", "b -> d", "c -> d"]}, "table of 20,736")
        nodes = {f"t{i}": ["a", "b"] for i in range(12)}
        arrows = [f"t{i} -> t{j}" for i in range(12) for j in range(i + 1, 12)][:31]
        refused(self, {**simple(), "things": nodes, "arrows": arrows}, "up to 30 arrows")
        hidden = {f"h{i}": ["x", "y"] for i in range(5)}
        refused(self, {**simple(), "hidden": hidden}, "up to 4 causes")
        checks = {f"c{i}": 1 for i in range(9)}
        question = wifi()
        question["diagnose"]["checks"] = checks
        refused(self, question, "1 to 8 things")
        waiting = boiler()
        waiting["wait"].update(periods=[f"p{i}" for i in range(13)], chance=[0.1] * 13)
        refused(self, waiting, "1 to 12 periods")
        ranged = boiler()
        ranged["wait"].update(chance=[{"low": 0.01, "high": 0.05}] * 4, act_cost={"low": 2000, "high": 3000},
                              wrong_cost={"low": 3000, "high": 4000}, gain={"low": 100, "high": 150})
        refused(self, ranged, "at most 6 ranges")
        refused(self, {**simple(), "padding": "x" * 300_000}, "256,000")
        crowd = simple()
        crowd["counts"][0]["n"] = 999_931  # With the other 70, one more than the margins may draw again.
        refused(self, crowd, "add up to 1,000,001", "at most 1,000,000", "chances")
        crowd["counts"][0]["n"] -= 1
        self.assertEqual(len(engine.check(crowd)["counts"]), 4)


class Guards(unittest.TestCase):
    """pyAgrum runs in a process of its own, with its memory watched from outside, its time limited, and its tables checked."""

    def test_pyagrum_takes_chances_adding_up_to_1_2_unless_its_own_check_is_called(self):
        import pyagrum as gum

        bn = gum.fastBN("x{no|yes}->y{no|yes}")
        bn.cpt("x").fillWith([0.6, 0.6])
        bn.cpt("y")[{"x": "no"}] = [0.5, 0.5]
        bn.cpt("y")[{"x": "yes"}] = [0.5, 0.5]
        gum.LazyPropagation(bn).makeInference()  # No complaint at all.
        self.assertTrue(any("more than 1" in problem for problem in bn.check()))
        drawing = work.Drawing(engine.check(simple()))
        bad = {"x": np.array([0.6, 0.6]), "y": np.array([[0.5, 0.5], [0.5, 0.5]])}
        with self.assertRaisesRegex(work.Problem, "pyAgrum's own check of the tables found: .*more than 1"):
            work._network(drawing, bad)

    def test_every_network_goes_through_that_check(self):
        calls = []
        real = work._network

        def counted(*args):
            calls.append(1)
            return real(*args)

        with patch.object(work, "_network", counted):
            work.solve(json.loads(json.dumps(engine.check(car()))))
        self.assertGreater(len(calls), 1000)  # The question, its pulls and every redraw of the records.

    def test_memory_watched_from_outside_stops_the_process(self):
        with patch.object(engine, "MEMORY", 50 << 20):
            found = ask(car())
        self.assertEqual(found.status, "error")
        self.assertIn("more than 50 MB of memory", found.details["reason"])

    def test_memory_is_watched_where_ps_cannot_run(self):
        # On macOS the watch read memory through ps, which is set-user-ID: under a sandbox it reads nothing, the watch saw 0,
        # and a question past MEMORY ran to its end, "supported" where it should have been stopped.
        def refused(args, **kwargs):
            if args[:1] == ["ps"]:
                return engine.subprocess.CompletedProcess(args, 1, "", "ps: Operation not permitted")
            return run(args, **kwargs)

        run = engine.subprocess.run
        with patch.object(engine, "MEMORY", 50 << 20), patch.object(engine.subprocess, "run", refused):
            found = ask(car())
        self.assertEqual(found.status, "error")
        self.assertIn("more than 50 MB of memory", found.details["reason"])

    def test_computing_time_is_limited_by_the_process_itself(self):
        with patch.object(engine, "SECONDS", 1):
            found = ask(car())
        self.assertEqual(found.status, "error")
        self.assertTrue(found.details["reason"].startswith("pyAgrum reached its limit of 1 second of computing and was stopped. "
                                                           "The work was counted before it ran"), found.details["reason"])

    def test_the_process_starts_with_nothing_of_this_one(self):
        seen = {}

        class Started(Exception):
            pass

        def popen(args, **kwargs):
            seen.update(args=args, **kwargs)
            raise Started

        with patch.object(engine.subprocess, "Popen", popen), self.assertRaises(Started):
            engine._isolated(engine.check(simple()))
        self.assertEqual(seen["args"][1:3], ["-B", "-P"])
        self.assertTrue(seen["args"][3].endswith("formalgen/solvers/_pyagrum_run.py"))
        self.assertEqual(set(seen["env"]), {"PATH", "HOME", "TMPDIR", "LANG", "PYTHONUSERBASE", "OPENBLAS_NUM_THREADS",
                                            "OMP_NUM_THREADS", "MPLBACKEND", "MPLCONFIGDIR"})
        self.assertEqual(seen["env"]["HOME"], seen["cwd"])
        self.assertTrue(seen["start_new_session"])

    def test_without_pyagrum_it_says_so(self):
        with patch.object(engine, "find_spec", return_value=None):
            found = ask(simple())
        self.assertEqual((found.status, found.details["reason"]), ("unavailable", "pyAgrum is not installed. It comes with milfoil[solvers]"))

    def test_where_pyagrum_cannot_be_imported_the_cards_still_load_and_it_says_so(self):
        script = ("import json, sys; sys.modules['pyagrum'] = None; from formalgen.solvers import cards; "
                  "from formalgen.solver_evidence import Claim; found = cards()['pyagrum'].run(Claim('q', 'A question', "
                  "parameters=json.loads(sys.stdin.read()))); print(len(cards()) > 1, found.status, found.details['reason'])")
        shown = subprocess.run([sys.executable, "-c", script], cwd=ROOT, input=json.dumps(simple()), capture_output=True, text=True,
                               check=True).stdout
        self.assertEqual(shown.strip(), "True unavailable pyAgrum is not installed. It comes with milfoil[solvers]")

    def test_the_card_finds_its_run_again_by_name_and_runs_only_locally(self):
        from formalgen.solvers import card
        found = card("pyagrum")
        self.assertIs(getattr(engine, found.run.__name__), found.run)
        self.assertEqual((found.kind, found.order, found.library, found.hosted, found.packages), ("causal", 70, "pyAgrum", False, ("pyagrum",)))
        self.assertEqual((found.binding, found.guide), (engine.FORMAT, engine.GUIDE))

    def test_importing_the_process_s_module_loads_no_engine(self):
        script = "import sys; import formalgen.solvers._pyagrum_run, formalgen.solvers.pyagrum; print('pyagrum' in sys.modules, 'numpy' in sys.modules)"
        shown = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        self.assertEqual(shown.split(), ["False", "False"])

    def test_following_paths_is_limited_in_steps(self):
        # Twelve common causes of x and y, each a cause of every later one: tens of thousands of open paths.
        causes = [f"z{i:02d}" for i in range(12)]
        edges = [(a, b) for i, a in enumerate(causes) for b in causes[i + 1:]] + [(z, end) for z in causes for end in "xy"]
        start = time.process_time()
        found, cut = work._paths(edges, "x", "y")
        self.assertTrue(cut)
        self.assertEqual(len(found), work.PATHS)
        self.assertEqual([len(path["path"]) for path in found], sorted(len(path["path"]) for path in found))  # Shortest first.
        self.assertEqual(found[0]["path"], ["x", "z00", "y"])
        with patch.object(work, "PATHS", 10**9):
            found, cut = work._paths(edges, "x", "y")
        self.assertTrue(cut)  # Then the steps stop it.
        self.assertLess(time.process_time() - start, 20)


class Repeat(unittest.TestCase):
    """The same question gives the same evidence, byte for byte, in this process and in a fresh one, and on every computer:
    these tests run on a Mac here and on Linux in CI."""

    def test_the_redraws_are_pinned_the_same_on_every_computer(self):
        job = engine.check(whickham())
        first = np.stack(list(islice(work._redraws(work.Drawing(job), job["counts"]), 3)))
        self.assertTrue((first.sum(axis=1) == 1314).all())
        self.assertEqual(first[0, :4].tolist(), FIRST)
        self.assertEqual(hashlib.sha256(first.astype("<i8").tobytes()).hexdigest(), DIGEST)

    def test_a_redraw_is_each_person_named_by_the_top_bits_of_one_word_as_in_plain_python(self):
        job = engine.check(whickham())
        names = job["counted"]
        counted = dict(zip(product(*(job["things"][name] for name in names)), job["counts"]))
        lined = sorted(counted)  # People lined up by the names of their states, whatever order the binding gives.
        people = [cell for cell in lined for _ in range(counted[cell])]
        bits, words, drawn = (len(people) - 1).bit_length(), iter(np.random.PCG64(work.SEED).random_raw(10_000).tolist()), []
        while len(drawn) < len(people):
            top = next(words) >> (64 - bits)
            if top < len(people):
                drawn.append(people[top])
        mine = {cell: drawn.count(cell) for cell in counted}
        engine_s = next(work._redraws(work.Drawing(job), job["counts"]))
        self.assertEqual(dict(zip(counted, engine_s.tolist())), mine)

    def test_the_draws_are_counted_against_a_limit(self):
        job = engine.check(whickham())
        with patch.object(work, "DRAWS", 50 * 1314):
            with self.assertRaisesRegex(work.Problem, "^Drawing 1,314 people again 1,000 times took more than 65,700 draws$"):
                list(work._redraws(work.Drawing(job), job["counts"]))

    def test_what_pyagrum_s_compiled_code_returns_is_cut_to_twelve_digits_before_anything_reads_it(self):
        self.assertEqual(work._same(0.1 + 0.2), 0.3)  # 0.30000000000000004: only its last bit differs from 0.3.
        self.assertEqual(str(work._same(-0.0)), "0.0")
        job = engine.check(car())
        drawing, question = work.Drawing(job), job["question"]
        bn = work._network(drawing, work._tables(drawing, work._joint(drawing, job["counts"]))[0])
        now, checks, _ = work._checks(bn, drawing, question, question["seen"])
        given = [*work._belief(bn, drawing, question["cause"], question["seen"]).values(), now["cost"],
                 *(row["bits"] for row in checks.values()), *(p for row in checks.values() for p in row["answers"].values())]
        waiting = engine.check(boiler())["question"]
        given += [work._wait_best(waiting)[0], *(work._wait_plan(waiting, k) for k in range(5))]
        self.assertEqual(given, [float(f"{value:.12g}") for value in given])
        self.assertGreater(len(set(given)), 10)

    def test_of_two_fixes_that_cost_the_same_the_first_by_name_is_taken_whatever_the_last_bits(self):
        # pyAgrum's own costs for these two fixes differ in their last bits on a Mac, 10.99 and 10.989999999999998, so
        # its pick between them could differ on another computer.
        swapped = even_fixes()
        fixes = swapped["diagnose"]["fixes"]
        fixes["mend a"]["works"], fixes["mend b"]["works"] = fixes["mend b"]["works"], fixes["mend a"]["works"]
        for binding in (even_fixes(), swapped):
            found = ask(binding)
            self.assertEqual(found.details["now"]["fix"], "mend a")
            self.assertEqual(found.details["checks"]["sign"]["after"], {"no": "mend a", "yes": "mend a"})
            self.assertIn("mend a at once", found.details["says"])
        self.assertEqual(ask(even_fixes(0.09, 0.11)).details["now"]["fix"], "mend b")  # No tie: the cheaper one.

    def test_where_acting_now_costs_the_same_as_waiting_it_acts_now_whatever_the_last_bits(self):
        even = {"wait": {"act": "fix the roof", "risk": "it leaks", "periods": ["this year"], "act_cost": 20, "chance": [0.1],
                         "wrong_cost": 200, "gain": 0, "after": "nothing", "unit": "pounds", "claim": [">", 0]}}
        found = ask(even)
        self.assertEqual((found.details["plan"], found.details["plans"]), (["act"], [20, 20]))
        self.assertTrue(found.details["says"].startswith("Best to fix the roof now: 20 pounds on average"))
        even["wait"]["act_cost"] = 20.5
        self.assertEqual(ask(even).details["plan"], ["wait"])

    def test_same_answer_here_and_in_fresh_processes(self):
        here = [json.dumps(ask(whickham()).__dict__, sort_keys=True) for _ in range(2)]
        script = ("import json; from formalgen.solver_evidence import Claim; from formalgen.solvers import pyagrum; "
                  "import sys; sys.path.insert(0, 'tests'); from test_pyagrum_questions import whickham; "
                  "print(json.dumps(pyagrum.run(Claim('question', 'A question', parameters=whickham())).__dict__, sort_keys=True))")
        fresh = [subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
                 for _ in range(2)]
        self.assertEqual(here[0], here[1])
        self.assertEqual(fresh[0], fresh[1])
        self.assertEqual(here[0], fresh[0])

    def test_the_order_of_keys_never_changes_the_answer(self):
        binding = whickham()
        shuffled = deepcopy(binding)
        shuffled["things"] = dict(reversed(list(binding["things"].items())))
        shuffled["counts"] = list(reversed(binding["counts"]))
        shuffled["arrows"] = list(reversed(binding["arrows"]))
        self.assertEqual(json.dumps(ask(binding).__dict__), json.dumps(ask(shuffled).__dict__))

    def test_the_order_of_states_never_changes_the_margins(self):
        binding = whickham()
        turned = deepcopy(binding)
        turned["things"] = {name: list(reversed(states)) for name, states in binding["things"].items()}
        self.assertEqual(ask(binding).details["margins"], ask(turned).details["margins"])
        records = car()
        turned = deepcopy(records)
        turned["things"] = {name: list(reversed(states)) for name, states in records["things"].items()}
        self.assertEqual(ask(records).details["margins"], ask(turned).details["margins"])


def _joint_of(bn, names):
    """Every combination's chance in a network, by multiplying its tables: no pyAgrum inference."""
    joint = np.zeros([bn.variable(name).domainSize() for name in names])
    for index in product(*(range(bn.variable(name).domainSize()) for name in names)):
        at = {name: bn.variable(name).label(i) for name, i in zip(names, index)}
        joint[index] = np.prod([bn.cpt(name)[{k: at[k] for k in [name, *(bn.variable(p).name() for p in bn.parents(name))]}] for name in names])
    return joint


class Formula(unittest.TestCase):
    """The formula pyAgrum's do-calculus finds, worked out on the chances as seen, gives what pyAgrum itself gives on its network."""

    def test_on_five_kinds_of_drawing(self):
        import pyagrum as gum

        gum.initRandom(7)
        drawings = {"hold two": ("a->x;b->x;a->y;b->y;x->y", []), "through": ("x->m->y", [("u", ["x", "y"])]),
                    "napkin": ("w->z->x->y", [("u1", ["w", "x"]), ("u2", ["w", "y"])]), "nothing between": ("x;z->y", []),
                    "plain": ("x->y", [])}
        for name, (arcs, latent) in drawings.items():
            bn = gum.fastBN(arcs, 2)
            bn.generateCPTs()
            names = sorted(bn.names())
            job = dict(things={n: list(bn.variable(n).labels()) for n in names}, arrows=[[bn.variable(a).name(), bn.variable(b).name()] for a, b in bn.arcs()],
                       hidden={h: dict(affects=c, strength=None) for h, c in latent}, counted=[], counts=None,
                       stated={}, question=dict(of="x", on="y", doing="1", instead="0", outcome="1"))
            drawing = work.Drawing(job)
            cm = gum.CausalModel(bn, latent, True) if latent else gum.CausalModel(bn)
            impact = gum.CausalImpact(cm, on={"y"}, doing={"x"})
            self.assertTrue(impact.isIdentified(), name)
            mine = work._formula(impact.toDict(), _joint_of(bn, names), drawing, "x", "y", "1", ["1", "0"])
            _, theirs, _ = gum.causalImpact(cm, on="y", doing="x")
            for state in ("0", "1"):
                at = {"y": "1", **({"x": state} if "x" in theirs.names else {})}
                rest = [n for n in theirs.names if n not in at]
                values = {round(theirs[{**at, **dict(zip(rest, labels))}], 12) for labels in product(*(bn.variable(n).labels() for n in rest))}
                self.assertEqual(len(values), 1, name)
                self.assertAlmostEqual(mine[state], values.pop(), places=10, msg=name)

    def test_holding_and_cutting_by_hand(self):
        found = ask(whickham())
        pulls = found.details["shows"]["pulls"]
        cut = next(p for p in pulls if p["pull"] == "cut" and p["arrow"] == ["smokes", "died"])
        everyone, smokers = 1314, sum(sd + sa for sd, sa, _, _ in WHICKHAM.values())
        # Dying hears a copy of smoking drawn as smoking is drawn overall (Janzing and others, 2013).
        died = sum(sum(row) / everyone * (row[0] / (row[0] + row[1]) * smokers + row[2] / (row[2] + row[3]) * (everyone - smokers))
                   / everyone for row in WHICKHAM.values())
        self.assertAlmostEqual(cut["fair_compare"]["yes"], died, delta=1e-4)  # Smoking no longer matters: both alike.
        self.assertAlmostEqual(cut["fair_compare"]["no"], died, delta=1e-4)
        among = {s: sum((row[0] + row[1] if s else row[2] + row[3]) for row in WHICKHAM.values()) for s in (1, 0)}
        plain = {s: sum((row[0] + row[1] if s else row[2] + row[3]) / among[s] * (row[0] / (row[0] + row[1]) * smokers
                        + row[2] / (row[2] + row[3]) * (everyone - smokers)) / everyone for row in WHICKHAM.values()) for s in (1, 0)}
        self.assertAlmostEqual(cut["compare"]["yes"], plain[1], delta=1e-4)  # Only age's link is left: 21% against 33%.
        self.assertAlmostEqual(cut["compare"]["no"], plain[0], delta=1e-4)
        other = next(p for p in pulls if p["pull"] == "cut" and p["arrow"] == ["age", "died"])
        self.assertEqual(other["compare"], found.details["shows"]["fair"])  # Cutting age from dying leaves the fair comparison.
        self.assertEqual([t[:2] for t in cut["threads"]], [["age", "died"], ["age", "smokes"]])
        self.assertTrue(all(t[2] == "link" for t in cut["threads"]))
        hold = next(p for p in pulls if p["pull"] == "hold" and p["held"] == ["age"])
        self.assertTrue(hold["fair"])
        self.assertEqual(hold["threads"], [["smokes", "died", "causal"]])
        self.assertAlmostEqual(hold["compare"]["yes"], found.details["fair"]["yes"], delta=1e-4)


class Answers(unittest.TestCase):
    """What the evidence says in other shapes of question, each checked by hand."""

    def test_a_cause_nobody_measured_with_a_strength_bounds_the_ratio(self):
        binding = whickham()
        binding["hidden"] = {"other": {"affects": ["smokes", "died"], "strength": {"common": 2, "changes": 2}}}
        found = ask(binding)
        fair, margins = found.details["fair"], found.details["margins"]
        # Within each age, the share who smoke and who do not. Each arm of the comparison is an average over the ages, and
        # the cause not drawn can lean one way at one age and the other way at another.
        rows = binding["counts"]
        shares = [[sum(r["n"] for r in rows if r["age"] == age and r["smokes"] == s) / sum(r["n"] for r in rows if r["age"] == age)
                   for s in ("yes", "no")] for age in binding["things"]["age"]]
        least, most = work.arms(shares, 2, 2)
        factor = 2 * 2 / (2 + 2 - 1)  # common * changes / (common + changes - 1), Ding and VanderWeele 2016.
        self.assertTrue(least < 1 / factor and most > factor, (least, most))  # Wider than their bound for one group.
        self.assertAlmostEqual(found.details["bounded"][0], min(fair["yes"] / fair["no"] * least, margins["bounded"][0]), places=4)
        self.assertAlmostEqual(found.details["bounded"][1], max(fair["yes"] / fair["no"] * most, margins["bounded"][1]), places=4)
        self.assertEqual(found.status, "inconclusive")  # From 0.67 to 2 times as high: it could be the same.
        self.assertIn("If, with age held equal, everything not drawn were at most 2 times as common among smokers as among "
                      "non-smokers, or the other way round, and changed the chance that they died within 20 years at most 2-fold, "
                      "that chance would be from 0.67 to 2 times as high among smokers as among non-smokers, so it could be the "
                      "same.", found.details["says"])
        low, high = found.details["bounded"]
        self.assertAlmostEqual(found.details["room"][0], low - 1, places=4)  # The difference, with the chance among non-smokers free.
        self.assertAlmostEqual(found.details["room"][1], 1 - 1 / high, places=4)
        binding["hidden"]["other"]["strength"] = {"common": 1.2, "changes": 1.1}
        found = ask(binding)
        self.assertEqual(found.status, "supported")
        self.assertLess(found.details["bounded"][0], 1.004)  # 1.0034: by the factor alone it would have been 1.011.
        binding["effect"]["claim"] = [">", 0.01]  # Against another number it holds only with that chance left free, and so not here.
        found = ask(binding)
        self.assertEqual(found.status, "inconclusive")
        self.assertIn("That bounds only the ratio", found.details["says"])

    def test_the_e_value_matches_the_published_example(self):
        self.assertAlmostEqual(work.tipping(3.9), 7.26, places=2)  # VanderWeele and Ding 2017: 3.9 gives 7.26.
        self.assertAlmostEqual(work.tipping(1 / 3.9), 7.26, places=2)

    def test_ranges_are_tried_at_every_corner_and_match_running_each(self):
        binding = boiler()
        binding["wait"]["chance"] = [0.03, 0.05, 0.12, {"low": 0.2, "high": 0.4}]
        found = ask(binding)
        direct = []
        for value in (0.2, 0.3, 0.4):
            single = boiler()
            single["wait"]["chance"] = [0.03, 0.05, 0.12, value]
            direct.append(ask(single).details["saving"])
        self.assertAlmostEqual(found.details["room"][0], min(direct), places=2)
        self.assertAlmostEqual(found.details["room"][1], max(direct), places=2)
        self.assertEqual(found.details["ranges"], [{"what": "wait chance in winter 4", "low": 0.2, "mid": 0.3, "high": 0.4}])

    def test_chances_of_only_0_and_1_are_a_rule_whose_effect_is_said_to_follow_from_it(self):
        def both(c_on, rule=((1, 0), (1, 0), (1, 0), (0, 1))):
            """Made up: A switches on at the next update only where B and C both start on, a candidate rule as a truth table."""
            rows = [{"of": "a_next", "given": {"b": b, "c": c}, "chances": {"off": off, "on": on}}
                    for (b, c), (off, on) in zip(product(("off", "on"), repeat=2), rule)]
            return {"things": {name: ["off", "on"] for name in ("a_next", "b", "c")}, "arrows": ["b -> a_next", "c -> a_next"],
                    "labels": {"a_next": "A at the next update", "b": "B at the start", "c": "C at the start"},
                    "chances": [{"of": "b", "chances": {"off": 0.5, "on": 0.5}},
                                {"of": "c", "chances": {"off": 0.5 if isinstance(c_on, dict) else 1 - c_on, "on": c_on}}, *rows],
                    "effect": {"of": "b", "doing": "on", "instead": "off", "on": "a_next", "outcome": "on", "claim": [">", 0]}}

        made_up = ask(both({"low": 0.01, "high": 0.99, "best": 0.5}))
        self.assertAlmostEqual(made_up.details["difference"], 0.5)
        says = made_up.details["says"]
        self.assertTrue(says.startswith("Every chance of A at the next update given its causes is 0 or 1"), says)
        self.assertIn("not a measured effect", says)
        self.assertIn("C at the start is an even split", says)
        self.assertTrue(any("a rule" in note for note in made_up.limitations), made_up.limitations)
        grounded = ask(both(0.3)).details["says"]
        self.assertIn("not a measured effect", grounded)
        self.assertNotIn("even split", grounded)
        # One chance that is not 0 or 1 makes it a chance, worded as before.
        chance = ask(both(0.3, ((1, 0), (1, 0), (1, 0), (0.2, 0.8))))
        self.assertNotIn("measured effect", chance.details["says"])
        self.assertFalse(any("a rule" in note for note in chance.limitations))
        # Made-up chances that are not 0 or 1, beside a cause at an even split: the size follows from the chances chosen.
        chosen = ask(both({"low": 0.01, "high": 0.99, "best": 0.5}, ((0.9, 0.1), (0.9, 0.1), (0.9, 0.1), (0.1, 0.9))))
        says = chosen.details["says"]
        self.assertTrue(says.startswith("Nothing was counted and C at the start is an even split"), says)
        self.assertIn("not a measured effect", says)
        self.assertNotIn("a rule", says)

    def test_a_drawing_without_a_path_says_doing_changes_nothing(self):
        binding = simple()
        binding["things"]["z"] = ["no", "yes"]
        binding["arrows"] = ["z -> y"]
        binding["counts"] = [{"x": a, "y": b, "z": c, "n": 10 + i} for i, (a, b, c) in enumerate(product(("no", "yes"), repeat=3))]
        found = ask(binding)
        self.assertEqual(found.details["fair"]["yes"], found.details["fair"]["no"])
        self.assertIn("In the drawing nothing leads from x to y", found.details["says"])
        self.assertEqual(found.status, "counterexample")

    def test_a_longer_calculation_when_neither_holding_nor_going_through_works(self):
        import pyagrum as gum

        gum.initRandom(3)
        bn = gum.fastBN("w{no|yes}->z{no|yes}->x{no|yes}->y{no|yes}")
        bn.generateCPTs()
        names = sorted(bn.names())
        rows = [{name: label for name, label in zip(names, labels)} | {"n": int(round(10_000 * p))}
                for labels, p in zip(product(*(("no", "yes") for _ in names)), _joint_of(bn, names).ravel())]
        binding = {"things": {name: ["no", "yes"] for name in names}, "arrows": ["w -> z", "z -> x", "x -> y"],
                   "hidden": {"u1": ["w", "x"], "u2": ["w", "y"]}, "counts": rows,
                   "effect": {"of": "x", "doing": "yes", "instead": "no", "on": "y", "outcome": "yes", "claim": [">", -1]}}
        found = ask(binding)
        self.assertEqual(found.details["way"], "formula")
        self.assertIn("Worked out as if everybody were put in each group", found.details["says"])
        cm = gum.CausalModel(bn, [("u1", ["w", "x"]), ("u2", ["w", "y"])], True)
        _, theirs, _ = gum.causalImpact(cm, on="y", doing="x")
        self.assertAlmostEqual(found.details["fair"]["yes"], theirs[{"x": "yes", "y": "yes", "z": "no"}], delta=0.01)

    def test_nobody_in_a_group_means_nothing_to_compare(self):
        binding = simple()
        binding["counts"] = [{**row, "n": 0} if row["x"] == "yes" else row for row in binding["counts"]]
        found = ask(binding)
        self.assertEqual(found.status, "inconclusive")
        self.assertIn("The numbers put nobody among those with x yes", found.details["says"])

    def test_a_diagnosis_without_fixes_ranks_checks_by_what_they_tell_for_their_cost(self):
        binding = wifi()
        for key in ("fixes", "if_it_fails", "unit"):
            del binding["diagnose"][key]
        found = ask(binding)
        prior = [.35, .15, .30, .20]

        def bits(yes):
            total = 0.0
            for answer in (0, 1):
                joint = [p * (y if answer else 1 - y) for p, y in zip(prior, yes)]
                marginal = sum(joint)
                total += sum(j * np.log2(j / (marginal * p)) for j, p in zip(joint, prior) if j > 0)
            return total

        from test_pyagrum_questions import SIGNS

        for check, (yes, cost) in SIGNS.items():
            self.assertAlmostEqual(found.details["checks"][check]["bits"], bits(yes), places=4)
        best = max(SIGNS, key=lambda c: bits(SIGNS[c][0]) / SIGNS[c][1])
        self.assertEqual(found.details["first"], best)
        self.assertIsNone(found.details["now"])
        self.assertEqual(found.details["shows"]["unit"], "")
        binding["diagnose"]["unit"] = "minutes"  # What the checks cost is counted in, with nothing to fix.
        counted = ask(binding)
        self.assertEqual((counted.details["first"], counted.details["shows"]["unit"]), (best, "minutes"))

    def test_what_is_already_seen_moves_the_belief_as_bayes_by_hand(self):
        binding = wifi()
        binding["diagnose"]["seen"] = {"cable_slow": "yes"}
        binding["diagnose"]["checks"].pop("cable_slow")
        found = ask(binding)
        joint = [p * y for p, y in zip([.35, .15, .30, .20], [.05, .60, .95, .90])]
        self.assertAlmostEqual(found.details["belief"]["provider's line is overloaded"], joint[2] / sum(joint), places=4)
        self.assertNotIn("cable_slow", found.details["checks"])

    def test_a_number_s_noun_follows_it_so_1_point_and_never_1_times(self):
        self.assertEqual((engine._side(0.0099), engine._side(-0.012), engine._side(0.12)),
                         ("1 point higher", "1.2 points lower", "12 points higher"))
        self.assertEqual(engine._margin([-0.0099, 0.12], 0.05, 1),
                         " (from 1 point lower to 12 points higher in 95% of 1 redraw of the counts)")
        self.assertEqual(engine._margin([0.01, 0.12], 0.05, 1000), " (1 to 12 in 95% of 1,000 redraws of the counts)")
        self.assertEqual([engine._times(value) for value in (1.3, 7.26, 1.04, 0.96, 1.0004, 150.3, 99.7, 1234.5, 3e-05)],
                         ["1.3", "7.3", "1.04", "0.96", "1.0004", "150", "100", "1,200", "0.00003"])

    def test_a_form_too_large_to_send_is_dropped_and_the_answer_kept(self):
        with patch.object(engine, "SHOWN", 400):
            found = ask(whickham())
        self.assertEqual(set(found.details["shows"]), {"kind", "drawing", "dropped"})
        self.assertTrue(found.details["shows"]["dropped"])
        self.assertEqual(found.details["says"], ask(whickham()).details["says"])

    def test_what_people_and_agents_read_is_in_sentences(self):
        for text in (engine.ASKS, engine.ALWAYS, engine.CANNOT, engine.GUIDE, engine.FORMAT):
            self.assertTrue(text[:1].isupper() and text.endswith((".", "?")) and text == text.strip(), text[:60])
        self.assertTrue(engine.ASKS.endswith("?"))
        self.assertLess(len(engine.GUIDE) + len(engine.FORMAT), 6000)

    def test_every_answer_tells_what_it_leans_on_and_where_a_push_goes(self):
        found = ask(whickham())
        first = found.details["leans_on"][0]
        self.assertEqual(first["path"], ["hidden", "something_else"])
        self.assertEqual(first["put"], {"affects": ["died", "smokes"], "strength": {"common": "times as common",
                                                                                     "changes": "times the chance"}})
        pushed = whickham()
        pushed["hidden"] = {"something_else": {"affects": ["died", "smokes"], "strength": {"common": 1.5, "changes": 1.5}}}
        self.assertIsNotNone(ask(pushed).details["bounded"])
        fixing = ask(wifi()).details["leans_on"]
        self.assertEqual([row["path"] for row in fixing], [["things", "fault"], ["chances", 0, "chances", "neighbours crowd the channel"],
                                                           ["arrows"], ["diagnose", "if_it_fails"], ["diagnose", "fixes"]])
        self.assertEqual(fixing[-1]["now"]["change the channel"],
                         {"takes": 10, "works": {"neighbours crowd the channel": 1, "router overheats": 0,
                                                 "provider's line is overloaded": 0, "one device hogs the line": 0}})
        pushed = wifi()
        pushed["diagnose"]["fixes"] = fixing[-1]["now"]
        self.assertEqual(ask(pushed).details["first"], ask(wifi()).details["first"])
        waiting = ask(boiler()).details["leans_on"][0]
        self.assertEqual((waiting["path"], waiting["now"]), (["wait", "after"], "nothing"))
        self.assertIn("The arrows are a belief", ask(whickham()).limitations[0])


if __name__ == "__main__":
    unittest.main()
