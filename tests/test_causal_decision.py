"""Learning the world and improving one future choice have different rankings."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

from milfoil import compile_experiment, fork, replay, run_experiment
from milfoil.agent import run
from milfoil.findings import excerpt
from milfoil.inquiry import Intervention
from milfoil.manifest import read_document, template


def couple():
    return read_document(Path(__file__).resolve().parents[1] / "examples/experiments/couple.yaml")


def alternatives():
    doc = couple()
    doc["design"]["objective"] = "decision"
    # Assignment gives listening .5 or .75, support .625, and planning 0 or .375.
    doc["worlds"]["actions"] = dict(listen=dict(successes=4, total=8, otherwise=[.5, 1]),
                                    support_goal=dict(successes=1, total=4, otherwise=[.75]),
                                    plan_together=dict(successes=0, total=4, otherwise=[0, .5]))
    return doc


def shifts(**counts):
    """The study a thread builds from reported counts."""
    actions = [dict(name=name, successes=s, total=n) for name, (s, n) in counts.items()]
    spec = Intervention(outcome="On time", basis="observed", objective="decision", actions=actions)
    return run_experiment(spec.request("Which shift?")["document"])


def trial(receipt, test, *results):
    return run_experiment(fork(receipt, observation=[dict(test=test, value=v, count=n) for v, n in results]))


class CausalDecisionTests(unittest.TestCase):
    def test_information_can_be_positive_with_no_decision_value(self):
        doc = couple()
        original = run_experiment(doc)
        self.assertNotIn("objective", original["plan"]["manifest"]["design"])
        self.assertEqual(original["result"]["worlds"]["next_intervention"], "listen")
        doc["design"]["objective"] = "decision"
        response = run(dict(version="milfoil/v1", operation="experiment", action="run", document=doc))
        receipt = response["result"]
        self.assertEqual(receipt, replay(receipt))
        result = receipt["result"]
        self.assertEqual(result["design"]["ranking"], original["result"]["design"]["ranking"])
        self.assertGreater(result["design"]["ranking"][0]["expected_bits"], 0)
        self.assertEqual(result["design"]["information_next_test"], "0:listen")
        self.assertIsNone(result["worlds"]["next_intervention"])
        choice = result["worlds"]["decision"]
        self.assertEqual(choice, json.loads(excerpt(response))["worlds"]["decision"])
        self.assertEqual(choice["robust"], ["listen"])
        self.assertEqual(choice["best_expected"], ["listen"])
        self.assertEqual(choice["actions"]["listen"]["optimal_worlds"], 8)
        self.assertEqual(choice["actions"]["listen"]["unique_best_worlds"], 5)
        self.assertEqual(choice["actions"]["listen"]["worst_regret"], 0)
        self.assertEqual(choice["actions"]["plan_together"]["worst_regret"], .375)
        self.assertEqual(choice["perfect_information_value"], 0)
        self.assertTrue(all(probe["value"] == 0 for probe in choice["ranking"]))
        with self.assertRaisesRegex(ValueError, "frozen next test"):
            fork(receipt, observation=dict(test="0:listen", value=1))

    def test_useful_reading_changes_action_and_fork_uses_frozen_test(self):
        doc = alternatives()
        doc["sweep"] = dict(retain=0)
        receipt = run_experiment(doc)
        study = receipt["result"]["design"]
        self.assertEqual(study["information_next_test"], "0:plan_together")
        self.assertEqual(study["next_test"], "0:listen")
        choice = receipt["result"]["worlds"]["decision"]
        self.assertEqual(choice["robust"], [])
        self.assertEqual(choice["minimax_regret"], ["listen", "support_goal"])
        self.assertEqual(choice["best_expected"], ["listen", "support_goal"])
        self.assertEqual(choice["actions"]["listen"]["expected_success"], .625)
        self.assertEqual(choice["perfect_information_value"], 1 / 16)
        probe = choice["ranking"][0]
        self.assertEqual(probe["value"], 1 / 64)
        self.assertEqual(probe["best_if_1"], ["listen"])
        self.assertEqual(probe["best_if_0"], ["support_goal"])
        with self.assertRaisesRegex(ValueError, "frozen next test"):
            fork(receipt, observation=dict(test="0:plan_together", value=0))
        for value in (0, 1):
            child = fork(receipt, observation=dict(test="0:listen", value=value))
            updated = run_experiment(child)["result"]["worlds"]["decision"]
            self.assertEqual(updated["best_expected"], probe[f"best_if_{value}"])
            self.assertGreater(updated["perfect_information_value"], 0)
            # Another success could settle on listening. After a failure only several trials could.
            self.assertEqual((updated["next_test"], updated.get("batch_test")),
                             ("0:listen", None) if value else (None, "0:listen"))

    def test_a_batch_is_named_when_no_single_trial_can_change_the_choice(self):
        start = shifts(early=(5, 8), split=(1, 8), late=(6, 8))
        design, choice = start["result"]["design"], start["result"]["worlds"]["decision"]
        self.assertTrue(all(row["value"] == 0 for row in choice["ranking"]))
        self.assertIsNone(design["next_test"])
        self.assertEqual((design["batch_test"], choice["batch_test"]), ("0:late", "0:late"))
        self.assertEqual(choice["assumption_values"][0], dict(assumption="late", value=1 / 32))
        self.assertEqual(choice["best_expected"], ["late"])
        # One failure leaves the choice alone. Enough of them change it.
        once = trial(start, "0:late", (0, 1))["result"]["worlds"]["decision"]
        self.assertEqual(once["best_expected"], ["late"])
        often = trial(start, "0:late", (1, 2), (0, 6))
        self.assertEqual(often["result"]["worlds"]["decision"]["best_expected"], ["early"])
        self.assertEqual(replay(often), often)
        with self.assertRaisesRegex(ValueError, "frozen next test"):
            trial(start, "0:split", (1, 1))
        # Nothing can change a choice that leads in every world.
        settled = shifts(early=(7, 10), split=(4, 10), late=(0, 4))["result"]
        self.assertEqual(settled["worlds"]["decision"]["perfect_information_value"], 0)
        self.assertIsNone(settled["design"]["next_test"])
        self.assertNotIn("batch_test", settled["design"])

    def test_the_reader_sees_the_trials_so_far_and_what_to_repeat(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        start = shifts(early=(8, 10), split=(7, 10), late=(1, 10))
        failed = trial(start, "0:early", (0, 1))
        more = trial(failed, "0:early", (None, 1), (1, 7), (0, 3))
        batch = shifts(early=(5, 8), split=(1, 8), late=(6, 8))
        run = subprocess.run([node, str(Path(__file__).with_name("causal_evidence.mjs"))], timeout=60, text=True,
                             input=json.dumps([start, failed, more, batch]), capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        start, failed, more, batch = map("\n".join, json.loads(run.stdout))
        self.assertNotIn("Trials so far", start)
        self.assertNotIn("repeats an earlier trial", start)
        self.assertIn("Trials so far · early 0 of 1\n", failed)
        self.assertIn("This repeats an earlier trial. Best untried · split\n", failed)
        self.assertIn("Trials so far · early 7 of 11\n", more)
        self.assertIn("This repeats an earlier trial. No untried test would help.\n", more)
        self.assertIn("Enough trials of late could, by up to 3.125 percentage points.\n", batch)

    def test_no_prior_and_positive_support(self):
        doc = alternatives()
        design = doc.pop("design")
        choice = run_experiment(doc)["result"]["worlds"]["decision"]
        self.assertNotIn("best_expected", choice)
        self.assertNotIn("perfect_information_value", choice)
        self.assertEqual(choice["world_count"], 4)
        self.assertEqual(choice["actions"]["listen"]["worst_regret"], .125)
        names = compile_experiment(doc)["manifest"]["hypotheses"]
        design["prior"] = {k: .5 if "listen=0.5" in k else 0 for k in names}
        doc["design"] = design
        choice = run_experiment(doc)["result"]["worlds"]["decision"]
        self.assertEqual(choice["world_count"], 2)
        self.assertEqual(choice["robust"], ["support_goal"])
        self.assertEqual(choice["actions"]["listen"]["expected_regret"], .125)
        self.assertIsNone(choice["next_test"])

    def test_best_on_average_can_have_greater_worst_regret(self):
        doc = alternatives()
        doc["worlds"]["actions"]["support_goal"]["successes"] = 0  # Assignment gives 9/16.
        names = compile_experiment(doc)["manifest"]["hypotheses"]
        doc["design"]["prior"] = {k: 7/16 if "listen=0.5" in k else 1/16 for k in names}
        choice = run_experiment(doc)["result"]["worlds"]["decision"]
        self.assertEqual(choice["minimax_regret"], ["listen"])
        self.assertEqual(choice["best_expected"], ["support_goal"])
        self.assertEqual(choice["perfect_information_value"], 3 / 128)
        self.assertIsNone(choice["next_test"])

    def test_eligibility_cost_and_contradiction(self):
        doc = alternatives()
        doc["design"]["probes"]["listen"]["cost"] = 2
        choice = run_experiment(doc)["result"]["worlds"]["decision"]
        self.assertEqual(choice["ranking"][0]["value_per_cost"], 1 / 128)
        doc["design"]["require_targets"] = True
        doc["targets"] = dict(listen=dict(min=.9))
        blocked = run_experiment(doc)["result"]["worlds"]["decision"]
        self.assertEqual(blocked["ranking"], [])
        self.assertIsNone(blocked["next_test"])
        doc = alternatives()
        doc["worlds"]["actions"]["plan_together"]["otherwise"] = [0]
        doc["design"]["observations"] = [dict(test="0:plan_together", value=1)]
        result = run_experiment(doc)["result"]
        self.assertTrue(result["design"]["conflict"])
        self.assertIsNone(result["worlds"]["decision"])
        self.assertIsNone(result["design"]["next_test"])

    def test_decision_selection_requires_a_compatible_study(self):
        for other in (dict(policy={}), dict(preference={})):
            doc = alternatives()
            doc["design"].update(other)
            with self.assertRaisesRegex(ValueError, "decision objective"):
                compile_experiment(doc)
        doc = template("causation")
        doc["design"] = dict(alternatives()["design"], prior={"a": .5, "b": .5})
        with self.assertRaisesRegex(ValueError, "decision objective"):
            compile_experiment(doc)
