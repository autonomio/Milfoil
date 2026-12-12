import unittest
from math import nextafter

from formalgen.phenomena import predict, report
from formalgen.phenomena.cascade import SPEC


class CascadeTests(unittest.TestCase):
    def run_case(self, **changes):
        return predict("cascade", {**SPEC["example"], **changes})

    def test_synchronous_wave_and_threshold(self):
        self.assertEqual(self.run_case(nodes=8, radius=1, seeds=1), {"active": 8, "rounds": 4})
        self.assertEqual(self.run_case(), {"active": 24, "rounds": 11})
        for change in (dict(radius=3), dict(spacing=5), dict(threshold=nextafter(0.5, 1))):
            self.assertEqual(self.run_case(**change), {"active": 2, "rounds": 0})

    def test_partial_and_stationary_states(self):
        result = self.run_case(nodes=8, radius=1, seeds=3, spacing=2, threshold=1)
        self.assertEqual(result, {"active": 5, "rounds": 1})
        for seeds in (0, 24):
            self.assertEqual(self.run_case(seeds=seeds), {"active": seeds, "rounds": 0})

    def test_domain_and_references(self):
        for change in (dict(radius=12), dict(seeds=1.5), dict(nodes=1025), dict(spacing=0),
                       dict(seeds=3, spacing=12), dict(threshold=0), dict(threshold=1.1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_case(**change)
        checks = report("cascade", check=True)["reference_checks"]
        self.assertTrue(checks and all(case["passed"] for case in checks))
