"""One-rate challenges keep the observed counts and the other mechanisms fixed."""

import json
from pathlib import Path
import unittest

from milfoil import compile_experiment, replay, run_experiment
from milfoil.findings import excerpt, LIMIT
from milfoil.manifest import read_document


def couple():
    return read_document(Path(__file__).resolve().parents[1] / "examples/experiments/couple.yaml")


def decide(doc):
    return run_experiment(doc)["result"]["worlds"]["decision"]


class CausalSensitivityTests(unittest.TestCase):
    def test_loss_in_one_world_and_loss_on_average_have_different_thresholds(self):
        doc = couple()
        doc["sweep"] = dict(retain=0)
        receipt = run_experiment(doc)
        self.assertEqual(receipt, replay(receipt))
        decision = receipt["result"]["worlds"]["decision"]
        checks = decision["sensitivity"]["listen"]
        first = checks["robustness"][0]
        self.assertEqual(first["assumption"], "listen")
        self.assertEqual(first["direction"], "below")
        self.assertEqual(first["boundary"], 9 / 16)
        self.assertEqual(first["distance"], 0)
        self.assertEqual(first["counterexample_rate"], .56)
        self.assertEqual(first["chosen_success"], .665)
        self.assertEqual(first["rival_success"], 2 / 3)
        self.assertEqual(first["max_regret"], .375)
        mean = checks["expected"][0]
        self.assertEqual(mean["boundary"], 17 / 32)
        self.assertEqual(mean["distance"], 3 / 16)
        self.assertEqual(mean["rival"], "support_goal")
        self.assertTrue(all(item["value"] == 0 for item in decision["assumption_values"]))
        # Rebuild the proposed interventions with the same counts. Equality ties.
        group = doc["worlds"]["actions"]["listen"]
        group["otherwise"] = [first["boundary"]]
        self.assertEqual(decide(doc)["robust"], ["listen"])
        group["otherwise"] = [first["counterexample_rate"]]
        self.assertEqual(decide(doc)["robust"], [])
        self.assertEqual(decide(doc)["best_expected"], ["listen"])
        group["otherwise"] = [mean["boundary"]]
        self.assertEqual(decide(doc)["best_expected"], ["listen", "support_goal"])
        group["otherwise"] = [mean["counterexample_rate"]]
        self.assertEqual(decide(doc)["best_expected"], ["support_goal"])

    def test_nearest_change_can_raise_a_rival_and_never_uses_an_excluded_world(self):
        doc = couple()
        doc["worlds"]["actions"].update(listen=dict(successes=9, total=12), support_goal=dict(successes=2, total=4))
        names = compile_experiment(doc)["manifest"]["hypotheses"]
        doc["design"]["prior"] = {name: .25 if "listen=transfer" in name else 0 for name in names}
        first, second, last = decide(doc)["sensitivity"]["listen"]["robustness"]
        self.assertEqual(first["assumption"], "support_goal")
        self.assertEqual(first["distance"], .15)
        self.assertEqual(first["boundary"], .8)
        self.assertEqual(last["distance"], .25)
        for probe in (first, second):
            self.assertEqual(probe["direction"], "above")
            self.assertGreater(probe["counterexample_rate"], probe["boundary"])
            self.assertGreater(probe["rival_success"], probe["chosen_success"])
            self.assertIn("listen=transfer", probe["world"])

    def test_endpoints_can_tie_without_strict_reversal(self):
        doc = couple()
        del doc["design"]
        doc["displays"] = ["a", "b"]
        doc["worlds"]["actions"] = dict(a=dict(total=8, successes=8), b=dict(total=8, successes=0))
        result = decide(doc)
        self.assertEqual(result["sensitivity"], {"a": {"robustness": []}})
        self.assertNotIn("assumption_values", result)
        doc["displays"] = ["b"]
        self.assertEqual(decide(doc)["sensitivity"], {"b": {"robustness": []}})

    def test_value_of_one_rate_respects_correlations_and_existing_losses(self):
        doc = couple()
        doc["worlds"]["actions"] = dict(listen=dict(successes=4, total=8, otherwise=[.5, 1]),
                                        support_goal=dict(successes=1, total=4, otherwise=[.75]),
                                        plan_together=dict(successes=0, total=4, otherwise=[0, .5]))
        independent = decide(doc)
        self.assertEqual(set(independent["sensitivity"]), {"listen", "support_goal"})
        loss, = independent["sensitivity"]["listen"]["robustness"]
        self.assertIn("listen=0.5", loss["world"])
        self.assertNotIn("counterexample_rate", loss)
        self.assertGreater(loss["rival_success"], loss["chosen_success"])
        self.assertEqual([v["value"] for v in independent["assumption_values"]], [1 / 16, 0, 0])
        names = compile_experiment(doc)["manifest"]["hypotheses"]
        doc["design"]["prior"] = {name: .5 if ("listen=1.0" in name) == ("plan_together=0.5" in name)
                                  else 0 for name in names}
        ranking = decide(doc)["assumption_values"]
        self.assertEqual([(v["assumption"], v["value"]) for v in ranking],
                         [("listen", 1 / 16), ("plan_together", 1 / 16), ("support_goal", 0)])

    def test_wide_ties_retain_a_challenge_for_every_choice_in_the_excerpt(self):
        doc = couple()
        doc["displays"] = [f"a{i}" for i in range(6)]
        doc["worlds"]["actions"] = {a: dict(total=8, successes=4) for a in doc["displays"]}
        doc["design"]["probes"] = {a: dict(law="bernoulli", cost=1) for a in doc["displays"]}
        response = dict(ok=True, result=run_experiment(doc))
        text = excerpt(response)
        self.assertLessEqual(len(text), LIMIT)
        summary = json.loads(text)
        self.assertIn("worlds", summary["abridged"])
        self.assertEqual(set(summary["worlds"]["decision"]["sensitivity"]), set(doc["displays"]))
