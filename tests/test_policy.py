from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formalgen import simulation, supervisor
from formalgen.inference import investigate
from formalgen.solvergen import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/solvergen/adaptive-investigation.json"


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(EXAMPLE.read_text())
        self.episodes = self.spec["policy"]["episodes"]

    def test_matched_replay_tracks_realized_prediction_per_cost(self):
        with redirect_stdout(StringIO()) as out:
            main(["investigate", str(EXAMPLE)])
        result = json.loads(out.getvalue())
        policy = result["policy"]
        self.assertEqual(result["ranking"][0]["test"], "quick")
        self.assertEqual(policy["next_test"], "precise")
        self.assertEqual([r["chosen_test"] for r in policy["history"]], ["quick"] * 2 + ["precise"] * 4)
        self.assertAlmostEqual(policy["adaptive"]["saved_bits"], 3.34046246)
        self.assertEqual(policy["adaptive"]["cost"], 18)
        self.assertEqual(policy["fixed"]["per_cost"]["saved_bits"], 0)
        self.assertEqual(result["posterior"], self.spec["prior"])
        self.assertFalse(result["history"])

    def test_no_future_information_and_recovery(self):
        before = investigate(**self.spec)["policy"]
        for episode in self.episodes[3:]:
            episode["validation"] = "high" if episode["validation"] == "low" else "low"
        after = investigate(**self.spec)["policy"]
        self.assertEqual(before["history"][:3], after["history"][:3])
        self.assertEqual(before["history"][3]["chosen_test"], after["history"][3]["chosen_test"])
        self.assertLess(after["recent_bits_per_cost"]["gain"], 0)
        self.assertEqual(after["next_test"], "quick")

    def test_matched_frequency_table_includes_incorrect_predictions(self):
        from benchmark.information_decisions import matched_trials

        result = matched_trials()
        self.assertEqual(result["episodes"], 1000)
        self.assertAlmostEqual(result["fixed"]["per_cost"]["saved_bits"], 0)
        self.assertGreater(result["adaptive"]["bits_per_cost"], .1)
        self.assertLess(result["fixed"]["gain"]["bits_per_cost"], .15)

    def test_no_credit_for_missing_or_duplicate_evidence(self):
        self.episodes[0]["outcomes"]["quick"] = None
        self.episodes[1]["validation"] = None
        del self.episodes[3:]
        result = investigate(**self.spec)["policy"]
        self.assertEqual(result["scored_in_window"], 1)
        self.assertEqual(result["strategy"], "per_cost")
        self.assertEqual(result["adaptive"]["cost"], 1)
        self.episodes.append(deepcopy(self.episodes[-1]))
        with self.assertRaisesRegex(ValueError, "unique"):
            investigate(**self.spec)

    def test_invalid_study_is_rejected(self):
        for change in (dict(window=True), dict(window=1), dict(validation={}), dict(episodes=123)):
            with self.assertRaises(ValueError):
                investigate(**(self.spec | dict(policy=self.spec["policy"] | change)))
        with self.assertRaisesRegex(ValueError, "independent"):
            investigate(**self.spec, observations=[dict(test="quick", outcome="high")])
        self.spec["policy"]["validation"]["00"] = dict(low=1, high=0)
        with self.assertRaisesRegex(ValueError, "full support"):
            investigate(**self.spec)

    def test_null_policy_uses_ordinary_supervision_on_first_run_and_restart(self):
        self.spec["policy"] = None
        self.spec["points"] = {name: dict(parameters={}, inputs={"x": i})
                               for i, name in enumerate(self.spec["tests"], 1)}
        point, selection = simulation.design_point(**self.spec)
        self.assertNotIn("policy", selection)
        plan = dict(**point, readouts=[dict(name="value", unit="m", rtol=.01)], mesh_rtol=.01)
        report = dict(status="passed", investigation=selection, model_sha256=supervisor.digest({}),
                      meshes=[dict(readouts={"value": 1})] * 2)
        with TemporaryDirectory() as folder, patch.object(supervisor, "start_test", return_value={"returncode": 0}):
            root = Path(folder)
            supervisor.save(root / "plan.json", plan)
            supervisor.save(root / "expected.json", {"value": 1})
            supervisor.save(root / "report.json", report)
            self.assertEqual(supervisor.supervise_test(None, {}, root, design=self.spec), report)
            del self.spec["policy"]
            self.assertEqual(supervisor.supervise_test(None, {}, root, design=self.spec), report)

    def test_supervisor_enforces_frozen_choice_and_ordinary_verdict(self):
        self.spec["points"] = {name: dict(parameters={}, inputs={"x": i})
                                for i, name in enumerate(self.spec["tests"], 1)}
        plan = dict(simulator="test", meshes=[{}, {}], question="test", assumptions=[], scope="fixture",
                    readouts=[dict(name="value", unit="m", prediction="x", rtol=.01)], mesh_rtol=.01)
        script = """import json
with open("results.json", "w") as f:
    json.dump({"meshes": [{"readouts":{"value":1}}]*2}, f)
"""
        candidate = dict(path=[], maps=[])

        def start(folder, api):
            saved = supervisor.load(folder / "input.json")
            simulation.test(None, **saved)
            return dict(returncode=0)

        with TemporaryDirectory() as folder, patch.object(supervisor, "start_test", side_effect=start), \
                patch.object(simulation, "simulators", return_value=["test"]), \
                patch.object(simulation.c, "ask", side_effect=[plan, {"script": script}]) as ask:
            report = supervisor.supervise_test(None, candidate, folder, design=self.spec)
            self.assertEqual(report["status"], "numerical_mismatch")
            self.assertEqual(report["expected"], {"value": 2})
            self.assertEqual(report["investigation"]["selected"], "precise")
            self.assertNotIn("episodes", json.dumps(ask.call_args_list[0].args[3]))
            self.assertEqual(supervisor.supervise_test(None, candidate, folder, design=self.spec), report)
            self.assertEqual(ask.call_count, 2)
            revised = deepcopy(self.spec)
            revised["policy"]["episodes"] = []
            with self.assertRaisesRegex(ValueError, "new test folder"):
                supervisor.supervise_test(None, candidate, folder, design=revised)
            with self.assertRaisesRegex(ValueError, "new test folder"):
                supervisor.supervise_test(None, candidate, folder, design=self.spec | {"policy": None})
            plan["inputs"]["x"] = 1
            supervisor.save(Path(folder) / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "frozen"):
                supervisor.supervise_test(None, candidate, folder, design=self.spec)
