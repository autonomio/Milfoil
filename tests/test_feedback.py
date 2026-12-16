import unittest

from formalgen.phenomena import feedback


class FeedbackTests(unittest.TestCase):
    def test_command_limits(self):
        for measured, expected in ((290, 15), (297, 6), (300, 0), (304, 0)):
            self.assertEqual(feedback.predict(300, measured, 2, 15)["power_W"], expected)
        self.assertEqual(feedback.predict(300, 290, 0, 15)["power_W"], 0)
        self.assertEqual(feedback.predict(300, 290, 2, 0)["power_W"], 0)

    def test_domain(self):
        for key in feedback.SPEC["inputs"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                feedback.predict(**{**feedback.SPEC["example"], key: -1000})

    def test_closed_loops(self):
        for case in feedback.checks():
            self.assertTrue(case["passed"], case)
