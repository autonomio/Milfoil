from contextlib import closing, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_world import Chat
from benchmark.information_decisions import benchmark
from formalgen import simulation
from formalgen.inference import Investigation, change, entropy_bits, investigate, score, trial_information
from formalgen.phenomena import report
from formalgen.preferences import Preferences
from formalgen.solver_evidence import Evidence
from formalgen.solvergen import evaluate_plan, main

EXAMPLES = Path(__file__).parents[1] / "examples/solvergen"
PLAN = EXAMPLES / "information-routing.json"
DESIGN = EXAMPLES / "investigation.json"


class ForecastTests(unittest.TestCase):
    def test_replanning_avoids_redundant_experiments(self):
        self.assertEqual(benchmark(), {"declared": 12.5, "cheapest": 4.5, "information": 3})

    def test_entropy_gain_surprise_and_change_are_distinct(self):
        before = {"a": .9, "b": .1}
        self.assertAlmostEqual(entropy_bits(before), .4689955935892812)
        self.assertAlmostEqual(score(before, "b")["surprise_bits"], math.log2(10))
        after = change(before, {"b": .5, "a": .5})
        self.assertLess(after["reduction_bits"], 0)
        self.assertGreater(after["kl_bits"], 0)
        learning = report("learning")["information"]
        self.assertEqual(learning["forecast"]["surprise_bits"], 2)
        self.assertLess(learning["change"]["reduction_bits"], 0)
        impossible = report("learning", dict(prior=0, rate=1, outcome=1))
        self.assertEqual(impossible["information"]["change"]["kl_bits"], "infinity")
        json.dumps(impossible, allow_nan=False)

    def test_forecast_validation(self):
        for law in ({}, {"a": False}, {"a": .9}, {"a": math.nan}, {"a": 2, "b": -1}):
            with self.assertRaises(ValueError):
                entropy_bits(law)
        for mutate in ("cost", "hypothesis", "outcome"):
            design = json.loads(DESIGN.read_text())
            test = design["tests"]["long"]
            if mutate == "cost":
                test["cost"] = 0
            elif mutate == "hypothesis":
                test["likelihoods"].pop("fast")
            else:
                test["likelihoods"]["slow"] = {"other": 1}
            with self.assertRaises(ValueError):
                investigate(**design)

    def test_information_per_cost_and_conditioning(self):
        from formalgen.equation_catalog import lookup
        from formalgen.information import calculate

        with redirect_stdout(StringIO()) as out:
            main(["investigate", str(DESIGN)])
        ranked = json.loads(out.getvalue())["ranking"]
        self.assertEqual([x["test"] for x in ranked], ["short", "long", "control"])
        self.assertGreater(ranked[1]["expected_bits"], ranked[0]["expected_bits"])
        self.assertEqual(ranked[-1]["expected_bits"], 0)
        joint = [[.4, .1], [.1, .4]]
        catalog = calculate(lookup("information/information-gain"), {"p": joint, "unit": "bits"})
        self.assertAlmostEqual(ranked[0]["expected_bits"], catalog["value"])
        spec = json.loads(DESIGN.read_text())
        study = Investigation(**spec)
        event = study.observe("short", "high")
        self.assertEqual(event["posterior"], {"slow": .2, "fast": .8})
        self.assertAlmostEqual(event["change"]["kl_bits"], ranked[0]["expected_bits"])
        self.assertLess(study.rank()[0]["expected_bits"], ranked[1]["expected_bits"])
        with self.assertRaises(ValueError):
            study.observe("short", "high")
        study.observe("control", None)
        self.assertEqual(study.report()["posterior"], event["posterior"])

    def test_impossible_outcomes_do_not_create_certainty(self):
        spec = json.loads(DESIGN.read_text())
        spec["tests"]["short"]["likelihoods"] = dict.fromkeys(spec["prior"], {"high": 0, "low": 1})
        result = investigate(**spec, observations=[dict(test="short", outcome="high")])
        self.assertIsNone(result["posterior"])
        self.assertEqual(result["ranking"], [])
        self.assertEqual(result["history"][0]["status"], "impossible")
        json.dumps(result, allow_nan=False)

    def test_trial_information(self):
        self.assertAlmostEqual(trial_information(0, 0, 1)["expected_bits"], 1 - .5 / math.log(2))
        self.assertLess(trial_information(50, 100, 1)["expected_bits"], .01)
        with self.assertRaises(ValueError):
            trial_information(0, 1, math.inf)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.chat = Chat(self.enterContext(closing(sqlite3.connect(":memory:"))))
        self.policy = Preferences(self.chat, self.root, "test")

    def test_preference_log_loss_is_pre_answer_and_excludes_nonlabels(self):
        p = self.policy
        pair = ("fix", "local", "shared")
        for i in range(3):
            token = p.choose(*pair)["id"]
            answer = p.feedback(token, "local", "chat")
            self.assertAlmostEqual(answer["information"]["probability"], (i + 1) / (i + 2))
        summary = p.report("fix")["information"]
        self.assertEqual(summary, dict(scored=3, log_loss_bits=2, saved_vs_uniform_bits=1))
        p.feedback(p.choose(*pair)["id"], "shared", "once")
        self.assertEqual(p.report("fix")["information"], summary)
        changed = p.feedback(p.choose(*pair)["id"], "shared", "correction")
        self.assertAlmostEqual(changed["information"]["probability"], .2)
        self.assertEqual(changed["model"]["observations"], 1)
        p.feedback(p.choose(*pair)["id"], "shared", "rule")
        self.assertEqual(p.report("fix")["information"]["scored"], 4)
        self.assertEqual(p.test_order(*pair, costs=(2, 1))["test_first"], "shared")

    def test_routing_preserves_evidence_and_receipts(self):
        plan = json.loads(PLAN.read_text())
        ordinary = deepcopy(plan)
        ordinary["claims"][0]["parameters"].pop("investigation")
        expected = evaluate_plan(ordinary)["profiles"]["mathematical_possibility"][0]
        record = self.chat.verify(PLAN, "range", "source.range")
        result = self.chat.receipt(record["receipt"])["result"]
        self.assertEqual(result["evidence"], json.loads(json.dumps(expected["evidence"])))
        first, second = result["investigation"]["history"]
        self.assertEqual((first["test"], second["test"]), ("interval", "z3"))
        self.assertEqual(first["change"]["kl_bits"], 1)
        self.assertEqual(second["expected_bits"], 0)
        self.assertEqual(self.policy.report("range")["decisions"], 0)

    def test_unavailable_and_prerequisite_failure_do_not_train(self):
        plan = json.loads(PLAN.read_text())
        plan["claims"][0]["stages"] = [dict(solvers=["interval"]),
                                      dict(solvers=["z3"], requires_support=["interval"])]
        missing = Evidence("interval", "range", "bound", "unavailable", {})
        with patch("formalgen.solvergen._evaluate_backend", return_value=missing) as run:
            profile = evaluate_plan(plan)["profiles"]["mathematical_possibility"][0]
        self.assertEqual(run.call_count, 1)
        self.assertEqual([x["status"] for x in profile["evidence"]], ["unavailable", "skipped"])
        self.assertEqual(profile["investigation"]["prior"], profile["investigation"]["posterior"])

    def test_design_sets_and_freezes_the_simulation_point(self):
        spec = json.loads(DESIGN.read_text())
        spec["points"] = {name: dict(parameters={}, inputs={"x": i})
                          for i, name in enumerate(spec["tests"], 1)}
        plan = dict(simulator="test", meshes=[{}, {}], question="test", assumptions=[], scope="fixture",
                    readouts=[dict(name="value", prediction="x")])
        candidate = dict(path=[], maps=[])
        with patch.object(simulation, "simulators", return_value=["test"]), patch.object(
                simulation.c, "ask", side_effect=[plan, {"script": "", "scope": "fixture"}]) as ask:
            report = simulation.test(None, candidate, self.root, design=spec)
            self.assertEqual(report["investigation"]["selected"], "short")
            self.assertEqual(report["expected"]["value"], 2)
            self.assertEqual(simulation.test(None, candidate, self.root, design={}), report)
            self.assertEqual(ask.call_count, 2)
