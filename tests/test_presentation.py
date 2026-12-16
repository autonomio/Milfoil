"""Values on the desk read in the asker's terms. Receipts keep the lens's own units."""

import unittest

from milfoil.presentation import axis, case_names, count, preference, text


class PresentationTests(unittest.TestCase):
    def test_the_question_sets_the_temperature_scale(self):
        self.assertEqual(preference("My room is 21 °C at 22:00"), "C")
        self.assertEqual(preference("It is 70°F outside"), "F")
        self.assertEqual(preference("Keep the probe below 4 kelvin"), "K")
        self.assertIsNone(preference("How long until the tank is full?"))

    def test_kelvin_reads_as_celsius_in_everyday_ranges_only(self):
        night = axis("K", [278.75, 294.15])
        self.assertEqual(night["unit"], "°C")
        self.assertEqual(text(289.85, night), "16.7 °C")
        # Values close together keep one more decimal, so they stay distinguishable.
        self.assertEqual(text(289.85, axis("K", [289.85, 294.15])), "16.70 °C")
        self.assertEqual(text(268.15, axis("K", [268.15, 294.15])), "−5.0 °C")
        self.assertEqual(axis("K", [5800, 6000])["unit"], "K")
        self.assertEqual(axis("K", [289.85, 294.15], "K")["unit"], "K")
        self.assertEqual(text(294.15, axis("K", [289.85, 294.15], "F")), "69.80 °F")

    def test_long_times_read_as_hours_and_minutes(self):
        night = axis("s", [0, 32400])
        self.assertEqual(night["unit"], "h")
        self.assertEqual(text(32400, night), "9 h")
        self.assertEqual(text(8160, night), "2 h 16 min")
        self.assertEqual(text(150, axis("s", [0, 150])), "2 min 30 s")

    def test_large_values_take_a_prefix_and_never_more_than_four_figures(self):
        power = axis("W", [12000, 48000])
        self.assertEqual(power["unit"], "kW")
        self.assertEqual(text(24000, power), "24.0 kW")
        self.assertEqual(text(20.3912, axis("°C", [20.3912, 20.4987])), "20.39 °C")

    def test_negative_zero_and_minus_signs(self):
        span = axis("m", [-3, 3])
        self.assertEqual(text(-0.001, span), "0.00 m")
        self.assertEqual(text(-3, span), "−3.00 m")

    def test_cases_are_named_by_what_sets_them_apart(self):
        inputs = dict(G="W/K", power_W="W")
        names = case_names({"G20": dict(G=20), "G50": dict(G=50)}, inputs)
        self.assertEqual(names, {"G20": "G 20 W/K", "G50": "G 50 W/K"})
        self.assertEqual(case_names({"reading_high": {}, "reading_low": {}}, inputs),
                         {"reading_high": "Reading high", "reading_low": "Reading low"})
        # Names that would collide keep the receipt's own keys.
        self.assertEqual(case_names({"a1": dict(G=20), "a2": dict(G=20)}, inputs), {"a1": "a1", "a2": "a2"})

    def test_small_counts_are_words(self):
        self.assertEqual([count(n) for n in (2, 4, 12)], ["two", "four", "12"])


if __name__ == "__main__":
    unittest.main()
