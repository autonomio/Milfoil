from math import pi
import unittest

from formalgen.phenomena import oscillation, predict, report


class OscillationTests(unittest.TestCase):
    def test_static_and_resonant_response(self):
        inputs = oscillation.SPEC["example"]
        static = predict("oscillation", dict(inputs, drive=0))
        self.assertAlmostEqual(static["amplitude_m"], 3 / 8)
        self.assertEqual(static["speed_m_s"], 0)
        self.assertEqual(static["lag_rad"], 0)
        peak = predict("oscillation", inputs)
        self.assertAlmostEqual(peak["speed_peak_rad_s"], 2)
        self.assertAlmostEqual(peak["lag_rad"], pi / 2)
        self.assertAlmostEqual(peak["speed_m_s"], 3)
        for w in (1, 3):
            self.assertLess(predict("oscillation", dict(inputs, drive=w))["speed_m_s"], peak["speed_m_s"])

    def test_domain(self):
        for field in oscillation.SPEC["inputs"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                predict("oscillation", {**oscillation.SPEC["example"], field: -1 if field == "drive" else 0})

    def test_reference_and_measurement(self):
        result = report("oscillation", check=True)
        self.assertTrue(all(c["passed"] for c in result["reference_checks"]))
        observation = result["observations"]
        self.assertEqual(observation["observed_Hz"], 1044)
        self.assertAlmostEqual(observation["predicted_Hz"], 1056.325, places=3)
