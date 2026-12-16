"""Check the behavior canon, including rival mechanisms with indistinguishable totals."""

import json
from itertools import combinations, product
from pathlib import Path
import unittest

from milfoil import agent, equation, predict, replay, run_experiment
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
            self.assertAlmostEqual(result["reported"], o*s)
            self.assertEqual(result["missed"], 0)
            self.assertEqual(result["reported_action_min"], result["with_state"])
            self.assertEqual(result["reported_action_max"], result["with_state"])
            self.assertTrue(0 <= result["action"] <= o)
        for key in rates:
            for value in (None, False, -0.01, 1.01):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    predict("behavior", rates | {key: value})

    def test_report_bounds_are_attainable_without_independence(self):
        # Ten windows. Three with the state, four without, three ineligible.
        # Fix who acts and enumerate every way to assign the positive reports.
        for a, b, hits, false in product(range(4), range(5), range(4), range(5)):
            result = predict(57, dict(opportunity=.7, state=3/7, if_present=a/3, if_absent=b/4,
                                      sensitivity=hits/3, false_positive=false/4))
            overlaps = [sum(i < a for i in yes) + sum(i < b for i in no)
                        for yes in combinations(range(3), hits) for no in combinations(range(4), false)]
            self.assertAlmostEqual(result["reported"], (hits + false) / 10)
            self.assertAlmostEqual(result["missed"], (3 - hits) / 10)
            self.assertAlmostEqual(result["reported_action_min"], min(overlaps) / 10)
            self.assertAlmostEqual(result["reported_action_max"], max(overlaps) / 10)
        rare = predict(57, dict(opportunity=1, state=1, if_present=1, if_absent=0, sensitivity=1e-20))
        self.assertEqual(rare["reported_action_min"], 1e-20)
        for name in ("sensitivity", "false_positive"):
            for value in (None, False, -0.01, 1.01):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    predict(57, dict(opportunity=1, state=0, if_present=1, if_absent=0) | {name: value})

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
            "report": (dict(opportunity="4/5", state="1/4", sensitivity="3/5", false_positive="1/20"), "3/20"),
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
        self.assertAlmostEqual(results[0.5, 1]["initiation"]["entries"], 0.25)
        self.assertAlmostEqual(results[0.5, 1]["persistence"]["exits"], 0.05)
        self.assertLess(results[0.5, 8]["initiation"]["active"], results[0.5, 8]["persistence"]["active"])
        self.assertGreater(results[0, 1]["initiation"]["active"], results[0, 1]["persistence"]["active"])

    def test_entries_exits_and_later_evenings(self):
        self.assertEqual(predict(29, dict(initial=1, enter=1, leave=1, steps=7)),
                         dict(active=0, entries=3, exits=4))
        self.assertEqual(predict(29, dict(initial=.5, enter=1, leave=1, steps=0)),
                         dict(active=.5, entries=0, exits=0))
        study = agent.run(dict(version="milfoil/v1", operation="phenomenon", name="29", check=True))["result"]["observations"]
        self.assertAlmostEqual(study["forecast_mean"], .09950854216634)
        self.assertAlmostEqual(study["observed_mean"], 203/3490)

    def test_behavior_experiments_replay_and_separate_rivals(self):
        studies = experiments()

        def cases(name):
            receipt = run_experiment(studies[name])
            self.assertEqual(replay(receipt), receipt)
            return [row["predictions"] for row in receipt["result"]["rows"]]

        reports = cases("Noticing an urge")[-1]
        self.assertEqual(reports["more_urges"]["reported"], reports["better_detection"]["reported"])
        self.assertGreater(reports["more_urges"]["action"], reports["better_detection"]["action"])
        self.assertEqual(reports["better_detection"]["action"], reports["reference"]["action"])
        traces = cases("Repetition without reward")[-1]
        self.assertAlmostEqual(traces["reward_absent"]["next_expectation"], .5 * .75**8)
        self.assertAlmostEqual(traces["action_repeated"]["next_expectation"], 1 - .5 * .75**8)
        times = cases("Return after a lapse")
        self.assertLess(times[0]["rising"]["event"], times[-1]["rising"]["event"])
        self.assertGreater(times[0]["falling"]["event"], times[-1]["falling"]["event"])
        self.assertAlmostEqual(times[0]["constant"]["event"], times[-1]["constant"]["event"])
        reminder = cases("Who gets a reminder")[1]
        self.assertAlmostEqual(reminder["mostly_occasional"]["association"], -.2)
        self.assertAlmostEqual(reminder["mostly_occasional"]["effect"], .1)
        self.assertAlmostEqual(reminder["equal_offer"]["bias"], 0)

    def test_action_can_initialize_follow_up(self):
        source = experiments()["Urge and response"]
        source["steps"] = [dict(name="later", model="switching", links={"initial": "action"})]
        source["fixed"].update({"later.enter": 0.5, "later.leave": 0.3, "later.steps": 1})
        source["displays"].append("later.active")
        rows = run_experiment(source)["result"]["rows"]
        self.assertAlmostEqual(rows[-1]["predictions"]["reference"]["later.active"], 0.6)
