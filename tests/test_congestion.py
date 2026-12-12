import unittest

from formalgen.phenomena import predict, report


class CongestionTests(unittest.TestCase):
    def test_reference_checks(self):
        checks = report("congestion", check=True)["reference_checks"]
        self.assertTrue(checks and all(c["passed"] for c in checks), checks)

    def test_zero_load(self):
        self.assertEqual(predict("congestion", dict(arrival_rate=0, service_rate=2)),
                         dict(utilization=0, mean_wait_s=0, mean_total_s=0.5, mean_waiting=0))

    def test_near_capacity(self):
        result = predict("congestion", dict(arrival_rate=999_999, service_rate=1_000_000))
        self.assertEqual(result["mean_total_s"], 1)
        self.assertAlmostEqual(result["mean_waiting"], 999_998.000001)

    def test_invalid_or_unstable(self):
        for arrival, service in ((-1, 1), (0, 0), (1, 1), (2, 1), (0, 1e-320)):
            with self.subTest(arrival=arrival, service=service), self.assertRaises(ValueError):
                predict("congestion", dict(arrival_rate=arrival, service_rate=service))
