import unittest

from formalgen.phenomena import predict, report


class HysteresisTests(unittest.TestCase):
    def test_round_trip(self):
        previous = 0
        trace = []
        for signal in (0, 1, 2, 0, -1, -2, 0):
            step = predict("hysteresis", dict(signal=signal, lower=-1, upper=1, previous=previous))
            previous = step["state"]
            trace.append((previous, step["switched"]))
        self.assertEqual(trace, [(0, 0), (0, 0), (1, 1), (1, 0), (1, 0), (0, 1), (0, 0)])

    def test_domain(self):
        for lower, upper, previous in ((1.5, 1, 0), (2, 1, 1), (0, 1, 0.5)):
            with self.assertRaises(ValueError):
                predict("hysteresis", dict(signal=0, lower=lower, upper=upper, previous=previous))

    def test_reference_checks(self):
        checks = report("hysteresis", check=True)["reference_checks"]
        self.assertTrue(checks)
        for check in checks:
            self.assertTrue(check["passed"], check)
