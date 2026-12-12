import unittest
from math import e

from formalgen.phenomena import model, predict


class GrowthTests(unittest.TestCase):
    def test_equilibria_and_domain(self):
        def step(**kwargs):
            return predict("growth", model("growth").SPEC["example"] | kwargs)

        self.assertEqual(step(initial=0)["population"], 0)
        self.assertEqual(step(initial=100)["saturation"], 1)
        self.assertEqual(step(years=0), step(rate_per_year=0))
        self.assertEqual(step(years=1e300)["population"], 100)
        tiny = step(initial=1e-250, capacity=1e250, rate_per_year=1, years=1)
        self.assertAlmostEqual(tiny["population"] / 1e-250, e)
        for kwargs in (dict(initial=-1), dict(initial=101), dict(initial=0, capacity=0),
                       dict(rate_per_year=-1), dict(years=-1)):
            with self.assertRaises(ValueError):
                step(**kwargs)

    def test_household_internet_access(self):
        obs = model("growth").observations()
        self.assertEqual([c["year"] for c in obs["cases"]], list(range(2011, 2016)))
        self.assertAlmostEqual(obs["mean_absolute_pp"], 0.6982426145)
        self.assertEqual(obs["linear_mean_absolute_pp"], 3)
