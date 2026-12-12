from fractions import Fraction
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from formalgen.equation_catalog import check_equation, lookup
from formalgen.unit_catalog import check_dimensions


EXAMPLES = Path(__file__).parents[1] / "examples/equations"


class MLTrainingCatalogTests(unittest.TestCase):
    def assert_range(self, name, bounds, target):
        record = lookup("ml-training/" + name)
        self.assertTrue(record["source"]["revision"])
        self.assertTrue(record["source"]["locator"])
        self.assertEqual(check_dimensions(record)["status"], "supported")
        result = check_equation(record, bounds, target)
        self.assertEqual(result["checks"][0]["details"]["enclosure"], result["target"])
        if find_spec("z3"):
            self.assertEqual([item["status"] for item in result["checks"]], ["supported"] * 3)

    def test_examples(self):
        for name, file in (("training-energy", "ml-training-energy.json"),
                           ("block-attention-macs", "ml-block-attention.json"),
                           ("scaling-loss", "ml-scaling-loss.json")):
            with self.subTest(equation=name):
                self.assert_range(name, **json.loads((EXAMPLES / file).read_text()))

    def test_published_fit_inverse_power_bounds(self):
        bounds = json.loads((EXAMPLES / "ml-scaling-loss.json").read_text())["bounds"]
        # Hoffmann et al. (10). For x^(-p/q), raise both positive bounds to q.
        for key, x, p, q in (("parameter_factor", 7_000_000_000, 17, 50),
                             ("data_factor", 140_000_000_000, 7, 25)):
            with self.subTest(factor=key):
                lo, hi = map(Fraction, bounds[key])
                self.assertGreater(lo, 0)
                self.assertLessEqual(lo**q * x**p, 1)
                self.assertGreaterEqual(hi**q * x**p, 1)

    def test_training_cost_and_metrics(self):
        cases = (
            ("shared-macs", {"width": 64, "layers": 2, "vocab": 65}, 102464),
            ("causal-attention-macs", {"width": 64, "layers": 2, "context": 6144}, 786560),
            ("training-flops", {"tokens": 100, "shared_macs": 102464, "attention_macs": 786560}, 533414400),
            ("training-time", {"tokens": 12000, "throughput": 400}, 30),
            ("token-throughput", {"tokens": 12000, "elapsed_time": 30}, 400),
            ("mean-loss", {"total_nll": 210, "targets": 100}, "2.1"),
            ("accuracy", {"correct": 41, "targets": 100}, "0.41"),
        )
        for name, values, expected in cases:
            with self.subTest(equation=name):
                self.assert_range(name, {k: [v, v] for k, v in values.items()}, [expected, expected])

    def test_energy_over_budget_has_a_witness(self):
        record = lookup("ml-training/training-energy")
        bounds = json.loads((EXAMPLES / "ml-training-energy.json").read_text())["bounds"]
        checks = check_equation(record, bounds, [0, 120000])["checks"]
        self.assertEqual(checks[0]["status"], "counterexample")
        if find_spec("z3"):
            self.assertEqual(checks[-1]["status"], "counterexample")
