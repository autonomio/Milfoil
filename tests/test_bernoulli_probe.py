"""Use predicted probabilities directly when the observation is a single binary report."""

import unittest

from milfoil.experiments import compile_experiment, fork, replay, run_experiment
from milfoil.manifest import template


def reports():
    return dict(version="milfoil/experiment/v1", model="channel", fixed={},
                question="Can a random ballot reveal a split vote?",
                controls={"flip": [0, .1, .5]}, displays=["output_one"],
                hypotheses={"unanimous": {"input_one": 0}, "split": {"input_one": 3 / 7}},
                design=dict(prior={"unanimous": .5, "split": .5}, cost_unit="ballot",
                            probes={"output_one": dict(law="bernoulli", cost=1)}))


class BernoulliProbeTests(unittest.TestCase):
    def test_ranking_uses_laws_from_the_sweep_and_replays(self):
        source = reports()
        receipt = run_experiment(compile_experiment(source))
        result = receipt["result"]
        design = result["design"]
        self.assertEqual(design["next_test"], "0:output_one")
        for i, row in enumerate(result["rows"]):
            probe = design["tests"][f"{i}:output_one"]
            for h, predictions in row["predictions"].items():
                self.assertEqual(probe["likelihoods"][h]["at_or_above"], predictions["output_one"])
        clean, noisy, random = design["ranking"]
        self.assertAlmostEqual(clean["expected_bits"], .256981, places=5)
        self.assertAlmostEqual(noisy["expected_bits"], .11373, places=5)
        self.assertEqual(random["expected_bits"], 0)
        self.assertEqual(replay(receipt), receipt)
        for value, expected in ((None, .5), (1, 1), (0, 4 / 11)):
            child = fork(receipt, observation={"test": "0:output_one", "value": value})
            posterior = run_experiment(child)["result"]["design"]["posterior"]
            self.assertAlmostEqual(posterior["split"], expected)

    def test_impossible_held_out_outcome_has_infinite_loss(self):
        source = reports()
        source["controls"]["flip"] = [0, 1]
        source["hypotheses"]["split"]["input_one"] = 1
        source["design"].update(observations=[dict(test="0:output_one", value=1)],
                                holdout=[dict(test="1:output_one", value=1)])
        score = run_experiment(source)["result"]["design"]["holdout"]
        self.assertEqual(score["prior_loss_bits"], 1)
        self.assertEqual(score["loss_bits"], "infinity")
        self.assertIsNone(score["saved_bits"])

    def test_reject_ambiguous_probes_invalid_readings_and_out_of_range_predictions(self):
        source = reports()
        source["design"]["probes"]["output_one"]["sigma"] = 1
        with self.assertRaises(ValueError):
            compile_experiment(source)
        for field in ("observations", "holdout"):
            source = reports()
            source["design"][field] = [dict(test="0:output_one", value=.3)]
            with self.assertRaisesRegex(ValueError, "Bernoulli observation"):
                compile_experiment(source)
        source = template("balance")
        source.update(fixed=dict(initial=12, duration=4, outflow=2, capacity=20), controls={},
                      hypotheses={"low": {"inflow": 3}, "high": {"inflow": 4}}, displays=["volume"],
                      design=dict(prior={"low": .5, "high": .5}, cost_unit="probe",
                                  probes={"volume": dict(law="bernoulli", cost=1)}))
        with self.assertRaisesRegex(ValueError, "probabilities"):
            run_experiment(source)
