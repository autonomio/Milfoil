"""Check the behavior canon, including rival mechanisms with indistinguishable totals."""

import json
from itertools import product
from pathlib import Path
import unittest

from milfoil import agent, equation, predict, run_experiment
from milfoil.inquiry import lens_spec
from milfoil.workbench import experiments


class BehaviorTests(unittest.TestCase):
    def test_partition_and_relabeling(self):
        for o, s, a, b in product((0, 0.25, 0.8, 1), repeat=4):
            rates = dict(opportunity=o, state=s, if_present=a, if_absent=b)
            result = predict("behavior", rates)
            other = predict("57", dict(opportunity=o, state=1-s, if_present=b, if_absent=a))
            self.assertAlmostEqual(result["action"], other["action"])
            self.assertAlmostEqual(result["with_state"], other["without_state"])
            self.assertAlmostEqual(result["with_state"] + result["state_only"], o*s)
            self.assertAlmostEqual(result["action"] + result["state_only"] + other["state_only"], o)
            self.assertTrue(0 <= result["action"] <= o)
        for key in rates:
            for value in (None, False, -0.01, 1.01):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    predict("behavior", rates | {key: value})

    def test_sources_and_calibration_reach_agent_and_desk(self):
        result = agent.run(dict(version="milfoil/v1", operation="phenomenon", name="behavior", check=True))["result"]
        canon = result["canon"]
        self.assertEqual(canon, lens_spec("behavior")["canon"])
        self.assertEqual(list(canon), ["conditions", "experience", "action", "adaptation", "transformation"])
        self.assertIn("SN 36.6", canon["experience"]["contemplative_observation"])
        efforts = canon["transformation"]["right_efforts"]
        self.assertEqual([efforts[k][s].split(":")[0] for k in ("unwanted", "wanted") for s in ("absent", "present")],
                         ["prevent", "abandon", "cultivate", "sustain"])
        study = result["observations"]
        self.assertEqual((study["kind"], study["reports"]), ("calibration", 7827))
        self.assertAlmostEqual(study["estimated_action"], 0.47676)
        self.assertEqual(study["reported_action"], 0.48)

    def test_catalog_examples(self):
        cases = {
            "response": (dict(opportunity=1, state="1/2", if_present="3/4", if_absent="1/4"), "1/2"),
            "transition": (dict(initial="1/2", enter="1/2", leave="3/10"), "3/5"),
            "expectation": (dict(prior="1/2", rate="1/2", outcome=0), "1/4"),
            "habit": (dict(trace="1/2", rate="1/2", action=1), "3/4"),
            "action-log-odds": (dict(intercept=-1, m=2, motivation=1, a=1, ease=2,
                                     u=1, prompt=1, interaction=-1), 2),
            "discount": (dict(reward=1, rate="1/60", delay=60), "1/2"),
            "matching": (dict(sensitivity="1/2", log_reinforcement_ratio=2, log_bias=1), 2),
        }
        refs = [key for layer in lens_spec("behavior")["canon"].values() for key in layer["equations"]]
        self.assertCountEqual(refs, ["behavior/" + key for key in cases])
        for key, (point, expected) in cases.items():
            with self.subTest(equation=key):
                check = dict(bounds={k: [v, v] for k, v in point.items()}, target=[expected, expected])
                result = equation("behavior/" + key, check=check, dimensions=True)
                self.assertEqual(result["dimensions"]["status"], "supported")
                self.assertEqual(result["checks"][0]["status"], "supported")
                self.assertTrue(result["equation"]["source"]["locator"])
        path = Path(__file__).parents[1] / "examples/equations/behavior-response.json"
        checks = equation("behavior/response", check=json.loads(path.read_text()))["checks"]
        self.assertEqual(checks[0]["details"]["enclosure"], ["1/4", "1/2"])

    def test_distinguishing_observations(self):
        source = experiments()["Urge and response"]
        comparison = run_experiment(source)["result"]["comparison"]["identical_by_display"]
        self.assertEqual(comparison["action"], [["different_response", "fewer_urges"]])
        self.assertEqual(comparison["state_only"], [])
        rows = run_experiment(experiments()["Starting and continuing"])["result"]["rows"]
        results = {(r["inputs"]["initial"], r["inputs"]["steps"]): r["predictions"] for r in rows}
        for case in ("initiation", "persistence"):
            self.assertAlmostEqual(results[0.5, 1][case]["active"], 0.6)
        self.assertLess(results[0.5, 8]["initiation"]["active"], results[0.5, 8]["persistence"]["active"])
        self.assertGreater(results[0, 1]["initiation"]["active"], results[0, 1]["persistence"]["active"])

    def test_action_can_initialize_follow_up(self):
        source = experiments()["Urge and response"]
        source["steps"] = [dict(name="later", model="switching", links={"initial": "action"})]
        source["fixed"].update({"later.enter": 0.5, "later.leave": 0.3, "later.steps": 1})
        source["displays"].append("later.active")
        rows = run_experiment(source)["result"]["rows"]
        self.assertAlmostEqual(rows[-1]["predictions"]["reference"]["later.active"], 0.6)
