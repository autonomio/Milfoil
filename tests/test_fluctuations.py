import math
import unittest

from formalgen.phenomena import fluctuations


class FluctuationsTests(unittest.TestCase):
    def test_absorption_and_one_way_walks(self):
        for start, p, hit, steps in [(0, 1, 0, 0), (5, 0, 1, 0), (2, 1, 1, 3), (2, 0, 0, 2)]:
            self.assertEqual(fluctuations.predict(start, 5, p),
                             {"upper_probability": hit, "mean_steps": steps})

    def test_fair_and_nearly_fair_walks(self):
        for p in (0.5, math.nextafter(0.5, 0), math.nextafter(0.5, 1)):
            result = fluctuations.predict(2, 8, p)
            self.assertAlmostEqual(result["upper_probability"], 0.25)
            self.assertAlmostEqual(result["mean_steps"], 12)

    def test_strong_bias(self):
        result = fluctuations.predict(1, 1_000_000, 0.01)
        self.assertAlmostEqual(result["mean_steps"], 1 / 0.98)
        self.assertAlmostEqual(result["upper_probability"], 0)

    def test_domain(self):
        for args in [(-1, 2, 0.5), (3, 2, 0.5), (0, 0, 0.5), (1.5, 2, 0.4),
                     (1, 2.5, 0.4), (1, 1_000_001, 0.5), (1, 2, -0.1), (1, 2, 1.1)]:
            with self.assertRaises(ValueError):
                fluctuations.predict(*args)

    def test_references(self):
        for check in fluctuations.checks():
            self.assertTrue(check["passed"], check)
