"""Observational equivalence, intervention contrasts and measurement selection."""

import json
from pathlib import Path
import unittest

from milfoil import compile_experiment, fork, replay, run_experiment
from milfoil.agent import run
from milfoil.findings import excerpt
from milfoil.looking import _chances, compared
from milfoil.manifest import read_document


def couple():
    return read_document(Path(__file__).resolve().parents[1] / "examples/experiments/couple.yaml")


class CausalWorldTests(unittest.TestCase):
    def test_same_observations_and_two_mechanisms_per_action(self):
        doc = couple()
        response = run(dict(version="milfoil/v1", operation="experiment", action="run", document=doc))
        receipt = response["result"]
        self.assertEqual(receipt, replay(receipt))
        result = receipt["result"]
        self.assertEqual(json.loads(excerpt(response))["worlds"], result["worlds"])
        self.assertEqual(result["worlds"]["basis"], "illustrative")
        self.assertEqual(result["worlds"]["baseline"], 16 / 24)
        self.assertEqual(result["worlds"]["effect_bounds"]["listen"], [-9 / 24, 7 / 24])
        predictions = result["rows"][0]["predictions"]
        self.assertEqual(len(predictions), 8)
        for world, row in predictions.items():
            for name, group in doc["worlds"]["actions"].items():
                s, n = group["successes"], group["total"]
                other = s / n if f"{name}=transfer" in world else (16 - s) / (24 - n)
                # Remove the imputed outcomes. Every world recovers the same observed cell.
                self.assertAlmostEqual(24 * row[name] - (24 - n) * other, s)
        self.assertEqual(result["worlds"]["next_intervention"], "listen")
        self.assertAlmostEqual(result["design"]["ranking"][0]["expected_bits"], .0456256468174)

    def test_opposite_effects_from_one_observed_difference(self):
        doc = couple()
        doc["worlds"] = dict(basis="illustrative", outcome="Practice", actions=dict(
            reminder=dict(successes=45, total=100, otherwise=[.45, .75]),
            none=dict(successes=65, total=100, otherwise=[.35, .65])))
        doc["displays"] = ["reminder", "none"]
        del doc["design"]
        result = run_experiment(doc)["result"]
        rows = result["rows"][0]["predictions"]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows["none=0.35|reminder=0.75"], dict(reminder=.60, none=.50))
        self.assertEqual(rows["none=0.65|reminder=0.45"], dict(reminder=.45, none=.65))
        self.assertIsNone(result["worlds"]["next_intervention"])

    def test_the_figure_keeps_to_the_explanations_still_open(self):
        doc = couple()
        doc["worlds"]["actions"]["listen"].update(successes=8)
        first = run_experiment(doc)
        rows = _chances(first, 0)["items"]
        self.assertEqual((rows[0]["values"], rows[0]["detail"]), ([70.8, 85.4, 100], "8 of 8 assumed."))
        failed = run_experiment(fork(first, observation=dict(test="0:listen", value=0)))
        rows = _chances(failed, 0)["items"]
        self.assertEqual((rows[0]["values"], rows[0]["detail"]), ([70.8] * 3, "8 of 8 assumed, then 0 of 1 more."))
        self.assertTrue(compared(failed).startswith("The chance is 70.8% with listen, 62.5 to 70.8% with "))
        # Results no explanation allows leave no average. The marks return to the records.
        for action in doc["worlds"]["actions"].values():
            action.update(successes=action["total"])
        doc["design"]["observations"] = [dict(test="0:listen", value=0)]
        contradicted = run_experiment(doc)
        self.assertIsNone(contradicted["result"]["worlds"]["decision"])
        figure = _chances(contradicted, 0)
        self.assertEqual([row["values"] for row in figure["items"]], [[100] * 3] * 3)
        self.assertIn("nearest its own record", figure["description"])
        # An inquiry saved before studies held a decision still opens.
        del contradicted["result"]["worlds"]["decision"]
        self.assertEqual(_chances(contradicted, 0), figure)

    def test_counterfactual_rates_in_scientific_notation(self):
        doc = couple()
        doc["worlds"]["actions"]["listen"]["otherwise"] = [1e-5, 5e-324]
        receipt = run_experiment(doc)
        rows = receipt["result"]["rows"][0]["predictions"]
        self.assertEqual({row["listen"] for row in rows.values()}, {(7 + 16 * 1e-5) / 24, 7 / 24})
        self.assertEqual(replay(receipt), receipt)

    def test_prior_cost_and_indistinguishable_worlds(self):
        doc = couple()
        doc["sweep"] = dict(retain=0)
        doc["design"]["probes"]["listen"]["cost"] = 3
        self.assertEqual(run_experiment(doc)["result"]["worlds"]["next_intervention"], "plan_together")
        doc = couple()
        names = compile_experiment(doc)["manifest"]["hypotheses"]
        doc["design"]["prior"] = {k: .25 if "listen=transfer" in k else 0 for k in names}
        self.assertEqual(run_experiment(doc)["result"]["worlds"]["next_intervention"], "plan_together")
        for group in doc["worlds"]["actions"].values():
            group["successes"] = 4
        result = run_experiment(doc)["result"]
        self.assertTrue(all(r["expected_bits"] == 0 for r in result["design"]["ranking"]))
        self.assertIsNone(result["worlds"]["next_intervention"])

    def test_only_a_measurement_updates_world_weights(self):
        receipt = run_experiment(couple())
        for value in (1, 0, None):
            child = fork(receipt, observation=dict(test="0:listen", value=value))
            result = run_experiment(child)["result"]
            weights = result["design"]["posterior"]
            mass = sum(v for k, v in weights.items() if "listen=transfer" in k)
            self.assertAlmostEqual(mass, {1: 21 / 37, 0: 3 / 11, None: .5}[value])
            # Another trial of the same action can teach the most. A missing result sends it to the back.
            self.assertEqual(result["worlds"]["next_intervention"], "plan_together" if value is None else "listen")
            self.assertEqual(result["design"].get("untried_test"), None if value is None else "0:plan_together")
            child["worlds"]["actions"]["listen"]["successes"] -= 1
            with self.assertRaisesRegex(ValueError, "measurement basis"):
                compile_experiment(child)

    def test_invalid_inputs_fail_before_execution(self):
        for update in (dict(total=0), dict(successes=True), dict(successes=9), dict(successes=-1),
                       dict(otherwise=[]), dict(otherwise=[.5, .5]), dict(otherwise=[1.1]),
                       dict(otherwise=[True]), dict(otherwise=[i / 17 for i in range(17)])):
            doc = couple()
            doc["worlds"]["actions"]["listen"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                compile_experiment(doc)
        for update in (dict(model="heat"), dict(controls={"listen": [1]}), dict(displays=["effect"]),
                       dict(hypotheses={"made_up": {"listen": 1}}), dict(worlds=None)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                compile_experiment(couple() | update)
        doc = couple()
        doc["design"]["probes"]["listen"] = dict(sigma=1, cost=1)
        with self.assertRaisesRegex(ValueError, "Bernoulli"):
            compile_experiment(doc)
