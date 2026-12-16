import unittest

from formalgen.phenomena import model, predict


class LearningTests(unittest.TestCase):
    def test_signed_error_and_rate_limits(self):
        for outcome in (0, 1):
            for rate, expected in ((0, 0.25), (0.5, 0.125 + outcome / 2), (1, outcome)):
                result = predict("learning", dict(prior=0.25, rate=rate, outcome=outcome))
                self.assertEqual(result, dict(prediction_error=outcome - 0.25, next_expectation=expected,
                                              expected_all=expected))

    def test_invalid_trial(self):
        for change in (dict(rate=-1), dict(rate=1.1), dict(prior=-0.1), dict(prior=2),
                       dict(outcome=0.5), dict(outcome=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                predict("learning", model("learning").SPEC["example"] | change)

    def test_reported_initial_rates(self):
        cases = model("learning").observations()["cases"]
        self.assertEqual([c["fitted_rate"] for c in cases], [0.07, 0.12, 0.31])
        self.assertAlmostEqual(cases[-1]["if_returned"], 0.655)
        self.assertAlmostEqual(cases[-1]["if_withheld"], 0.345)
