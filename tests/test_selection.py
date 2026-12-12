import unittest

from formalgen.phenomena import report, selection


class SelectionTests(unittest.TestCase):
    def test_reference_checks(self):
        checks = report("selection", check=True)["reference_checks"]
        self.assertEqual(len(checks), 3)
        for check in checks:
            self.assertTrue(check["passed"], check)

    def test_absorbing_states_and_equilibria(self):
        for x in (0, 0.5, 1):
            self.assertEqual(selection.predict(x, 1, -1, 24)["frequency_A"], x)
        self.assertEqual(selection.predict(0.7, 0, 0, 12)["frequency_A"], 0.7)
        self.assertEqual(selection.predict(0.7, 3, 5, 0)["frequency_A"], 0.7)

    def test_swapping_strategies(self):
        a = selection.predict(0.2, -3, 2, 8)["frequency_A"]
        b = selection.predict(0.8, -2, 3, 8)["frequency_A"]
        self.assertAlmostEqual(a + b, 1.0, places=10)
        self.assertTrue(0.2 < a < 0.4)

    def test_domain(self):
        for args in ((-0.1, 1, 1, 1), (1.1, 1, 1, 1), (0.5, 1, 1, -1),
                     (0.5, -5, 0, 5), (0.5, 0, 5, 5)):
            with self.assertRaises(ValueError):
                selection.predict(*args)
