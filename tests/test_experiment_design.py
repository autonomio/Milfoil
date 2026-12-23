import json
import math
import unittest
from unittest.mock import patch

from formalgen.phenomena import heat, oscillation
from milfoil.experiment_design import Design, MAX_DESIGN_CELLS


PRIOR = {"slow": .5, "fast": .5}
PROBES = {"temperature_K": dict(sigma=1.6, cost=1), "outflow_W": dict(sigma=6, cost=5)}
UNITS = heat.SPEC["outputs"]


def thermal(times=(2,), **config):
    design = Design(PRIOR, PROBES, UNITS, point_count=len(times), cost_unit="minute", **config)
    for i, t in enumerate(times):
        forecasts = {h: heat.predict(320, 300, g, 20, 0, t) for h, g in (("slow", 1), ("fast", 3))}
        design.add(i, {"time_s": t}, forecasts)
    return design.report()


def matched():
    episodes = []
    for i, label in enumerate(["slow", "fast", "slow"]):
        # These synthetic trials make only the more expensive probe predictive.
        outcome = "below" if label == "slow" else "at_or_above"
        outcomes = dict.fromkeys(("0:temperature_K", "0:outflow_W"), outcome)
        episodes.append(dict(id=str(i), outcomes=outcomes, validation=label))
    return dict(validation={"slow": dict(slow=.95, fast=.05), "fast": dict(slow=.05, fast=.95)},
                episodes=episodes, window=2)


class ExperimentDesignTests(unittest.TestCase):
    def test_fixed_threshold_is_per_probe_and_applies_to_holdout(self):
        design = Design(PRIOR, {"x": dict(sigma=1, cost=1, threshold=0), "y": dict(sigma=1, cost=1)},
                        {"x": "m", "y": "m"}, holdout=[dict(test="1:x", value=0)])
        for i in range(2):
            design.add(i, {"t": i}, dict(slow=dict(x=i, y=i), fast=dict(x=i+1, y=i+1)))
        result = design.report()
        self.assertEqual(result["tests"]["1:x"]["threshold"], 0)
        self.assertEqual(result["tests"]["1:y"]["threshold"], 1.5)
        self.assertEqual(result["holdout"]["history"][0]["outcome"], "at_or_above")

    def test_multiple_thresholds_keep_small_tails_and_reject_invalid_menus(self):
        def detector(cuts, **options):
            probe = dict(sigma=1, cost=1, thresholds=cuts)
            return Design(PRIOR, {"x": probe}, {"x": "m"}, **options)

        design = detector([-10, -9, 0, 1e-18, 9, 10], holdout=[dict(test="0:x", value=9)])
        design.add(0, {}, {"slow": {"x": 0}, "fast": {"x": 1}})
        result = design.report()
        law = result["tests"]["0:x"]["likelihoods"]["slow"]
        self.assertGreater(law["bin_1"], 0)
        self.assertEqual(law["bin_1"], law["bin_5"])
        self.assertGreater(law["bin_3"], 0)
        self.assertEqual(result["holdout"]["history"][0]["outcome"], "bin_5")
        for cuts in ([], [1], [1, 1], [2, 1], [0, math.nan], [False, 1], [0, math.inf]):
            with self.assertRaises(ValueError):
                detector(cuts)
        with self.assertRaises(ValueError):
            Design(PRIOR, {"x": dict(sigma=1, cost=1, threshold=0, thresholds=[0, 1])}, {"x": "m"})
        with self.assertRaises(ValueError):
            detector([0, 1], point_count=MAX_DESIGN_CELLS // 4 + 1)

    def test_equal_oscillator_amplitudes_only_phase_separates(self):
        probes = {"amplitude_m": dict(sigma=.1, cost=1), "lag_rad": dict(sigma=.2, cost=2)}
        design = Design({"soft": .5, "stiff": .5}, probes, oscillation.SPEC["outputs"])
        forecasts = {h: oscillation.predict(2, 1, k, 3, 2) for h, k in (("soft", 6), ("stiff", 10))}
        design.add(0, {"drive": 2}, forecasts)
        report = design.report()
        self.assertEqual(report["next_test"], "0:lag_rad")
        phase = report["tests"]["0:lag_rad"]
        self.assertEqual(phase["unit"], "rad")
        self.assertEqual(phase["controls"], {"drive": 2})
        self.assertAlmostEqual(phase["threshold"], math.pi / 2)
        self.assertGreater(report["ranking"][0]["expected_bits"], .99)
        self.assertEqual(report["ranking"][1]["expected_bits"], 0)
        self.assertEqual(report["posterior"], report["prior"])
        self.assertFalse(report["history"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), design.report())

    def test_cost_ranking_and_posterior_use_the_observation_once(self):
        before = thermal()
        quick, precise = before["ranking"]
        self.assertLess(quick["expected_bits"], precise["expected_bits"])
        self.assertGreater(quick["bits_per_cost"], precise["bits_per_cost"])
        self.assertEqual(before["cost_unit"], "minute")
        threshold = before["tests"][quick["test"]]["threshold"]
        after = thermal(observations=[dict(test=quick["test"], value=threshold)])
        self.assertEqual(after["history"][0]["outcome"], "at_or_above")
        self.assertEqual(after["history"][0]["forecast"], quick["forecast"])
        self.assertAlmostEqual(after["posterior"]["slow"], .84734671125)
        self.assertEqual((after["next_test"], after["untried_test"]), (quick["test"], precise["test"]))
        self.assertLess(after["ranking"][1]["expected_bits"], precise["expected_bits"])
        missing = thermal(observations=[dict(test=row["test"], value=None) for row in before["ranking"]])
        self.assertIsNone(missing["next_test"])
        self.assertEqual(missing["posterior"], PRIOR)
        self.assertTrue(all(row["status"] == "missing" for row in missing["history"]))

    def test_held_out_scores_freeze_forecasts_and_keep_negative_savings(self):
        observations = [dict(test="0:temperature_K", value=319)]
        holdout = [dict(test=f"{i}:temperature_K", value=320) for i in (1, 2)]
        good = thermal((2, 3, 4), observations=observations, holdout=holdout)
        self.assertEqual(good["holdout"]["scored"], 2)
        self.assertAlmostEqual(good["holdout"]["saved_bits"], 1.366908645)
        self.assertAlmostEqual(good["holdout"]["history"][1]["forecast"]["at_or_above"], .81552821960)
        self.assertEqual({r["test"] for r in good["ranking"]}, {"0:outflow_W", "0:temperature_K"})
        holdout[0]["value"] = 300
        bad = thermal((2, 3, 4), observations=observations, holdout=holdout)
        self.assertLess(bad["holdout"]["saved_bits"], 0)
        self.assertEqual(good["holdout"]["history"][1], bad["holdout"]["history"][1])
        self.assertEqual(good["posterior"], bad["posterior"])
        self.assertEqual(good["ranking"], bad["ranking"])
        for row in holdout:
            row["value"] = None
        missing = thermal((2, 3, 4), observations=observations, holdout=holdout)
        self.assertIsNone(missing["holdout"]["saved_bits"])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            thermal((2, 2, 4), observations=observations, holdout=holdout)

    def test_a_test_repeats_until_a_reading_fails(self):
        name, other = "0:temperature_K", "0:outflow_W"
        readings = [dict(test=name, value=v) for v in (319, 300, 319)]
        repeated = thermal(observations=readings)
        counted = thermal(observations=[readings[1], readings[0] | dict(count=2)])
        for h in PRIOR:
            self.assertAlmostEqual(counted["posterior"][h], repeated["posterior"][h])
        self.assertEqual([e.get("count") for e in counted["history"]], [None, 2])
        self.assertGreater(repeated["posterior"]["slow"], thermal(observations=readings[:1])["posterior"]["fast"])
        failed = thermal(observations=[*readings, dict(test=name, value=None)])
        self.assertEqual(failed["posterior"], repeated["posterior"])
        self.assertEqual([r["test"] for r in failed["ranking"]], [other])
        self.assertNotIn("untried_test", failed)
        retried = thermal(observations=[dict(test=name, value=None), readings[0]])
        self.assertEqual(retried["posterior"], thermal(observations=readings[:1])["posterior"])
        self.assertIn(name, [r["test"] for r in retried["ranking"]])
        with patch("milfoil.experiment_design.MAX_DESIGN_CELLS", 8):
            with self.assertRaisesRegex(ValueError, "Count identical results"):
                thermal(observations=readings * 2)

    def test_an_equal_untried_test_comes_first(self):
        probes = {"a": dict(sigma=1, cost=1), "b": dict(sigma=1, cost=1)}
        design = Design(PRIOR, probes, dict.fromkeys(probes, "m"), observations=[dict(test="0:a", value=1.5)])
        design.add(0, {}, dict(slow=dict(a=1, b=1), fast=dict(a=2, b=2)))
        report = design.report()
        self.assertEqual([r["test"] for r in report["ranking"]], ["0:b", "0:a"])
        self.assertEqual(report["ranking"][0]["bits_per_cost"], report["ranking"][1]["bits_per_cost"])
        self.assertNotIn("untried_test", report)

    def test_projected_repeats_are_not_unseen_inputs(self):
        held = [dict(test="1:temperature_K", value=316)]
        for observed in ([], [dict(test="0:outflow_W", value=22)]):
            design = Design(PRIOR, PROBES, UNITS, observations=observed, holdout=held)
            for i in range(2):
                predictions = {h: heat.predict(320, 300, g, 20, 0, 2) for h, g in (("slow", 1), ("fast", 3))}
                design.add(i, {"a": i, "b": 2 - i}, predictions, inputs={"time_s": 2})
            if observed:
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    design.report()
            else:
                self.assertIsNone(design.report()["next_test"])

    def test_replay_changes_the_next_action_without_changing_the_scientific_ranking(self):
        policy = matched()
        initial = thermal()
        learned = thermal(policy=policy)
        self.assertEqual(learned["ranking"], initial["ranking"])
        self.assertEqual(learned["posterior"], PRIOR)
        self.assertEqual(learned["next_test"], "0:outflow_W")
        self.assertEqual(learned["decision_basis"], "matched_validation")
        self.assertEqual([row["chosen_test"] for row in learned["policy"]["history"]],
                         ["0:temperature_K", "0:temperature_K", "0:outflow_W"])
        policy["episodes"][0]["validation"] = None
        policy["episodes"][2]["outcomes"]["0:outflow_W"] = None
        incomplete = thermal(policy=policy)
        self.assertEqual(incomplete["policy"]["scored_in_window"], 1)
        self.assertEqual(incomplete["next_test"], initial["next_test"])
        self.assertEqual(incomplete["decision_basis"], "expected_bits_per_cost")

    def test_replay_work_is_bounded_before_prediction(self):
        policy = matched()
        law = dict.fromkeys(map(str, range(10_000)), .0001)
        policy["validation"] = dict.fromkeys(PRIOR, law)
        for episode in policy["episodes"]:
            episode["validation"] = "0"
        with self.assertRaisesRegex(ValueError, "forecast cells"):
            Design(PRIOR, PROBES, UNITS, policy=policy, point_count=1)

    def test_input_order_does_not_change_ties_and_zero_gain_cannot_win(self):
        probes = {"z": dict(sigma=1, cost=1), "a": dict(sigma=1, cost=1)}
        design = Design(PRIOR, probes, dict.fromkeys(probes, "m"))
        row = dict.fromkeys(probes, 1)
        design.add(1, {}, dict(slow=row, fast=dict.fromkeys(probes, 2)))
        design.add(0, {}, dict(slow=row, fast=dict.fromkeys(probes, 2)))
        row["a"] = 9
        self.assertEqual([r["test"] for r in design.report()["ranking"]], ["0:a", "0:z", "1:a", "1:z"])
        design = Design(PRIOR, probes, dict.fromkeys(probes, "m"))
        design.add(0, {}, dict.fromkeys(PRIOR, row))
        self.assertIsNone(design.report()["next_test"])

    def test_bad_configuration_rejected_before_any_predictions(self):
        sample = dict(test="0:temperature_K", value=300)
        for change in (
            dict(prior={"slow": 1, "fast": 0}), dict(prior={"slow": .9, "fast": .5}),
            dict(probes={}), dict(units={}), dict(cost_unit=" "), dict(point_count=True),
            dict(point_count=1 + MAX_DESIGN_CELLS // 4),
            dict(probes={"outflow_W": dict(sigma=0, cost=1)}),
            dict(probes={"outflow_W": dict(sigma=True, cost=1)}),
            dict(probes={"outflow_W": dict(sigma=1, cost=math.inf)}),
            dict(probes={"outflow_W": dict(sigma=1, cost=1, threshold=True)}),
            dict(probes={"outflow_W": dict(sigma=1, cost=1, threshold=math.inf)}),
            dict(probes={"outflow_W": dict(law="bernoulli", cost=1, threshold=0)}),
            dict(holdout=[sample, sample]), dict(observations=[sample], holdout=[sample]),
            dict(observations=[sample | dict(count=0)]), dict(observations=[sample | dict(count=True)]),
            dict(holdout=[sample | dict(count=2)]), dict(proposed=["1:temperature_K"]),
            dict(observations=[sample | dict(value=math.nan)]), dict(holdout=[sample | dict(value=False)]),
            dict(observations=[sample | dict(test="1:temperature_K")]), dict(observations=[{}]),
            dict(observations=[sample], policy=matched()), dict(policy=matched() | dict(window=1)),
            dict(policy=matched() | dict(validation={})), dict(policy=matched() | dict(preference="fast")),
            dict(policy=matched() | dict(episodes=matched()["episodes"] * 2)),
            dict(policy=matched() | dict(episodes=[dict(id="1", outcomes={}, validation="slow")])),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Design(**(dict(prior=PRIOR, probes=PROBES, units=UNITS, point_count=1) | change))

    def test_incomplete_or_unrepresentable_forecasts_fail_closed(self):
        design = Design(PRIOR, PROBES, UNITS, point_count=2)
        row = dict(temperature_K=310, outflow_W=5)
        for bad in ({}, dict(slow=row), dict(slow=row, fast={}), dict(slow=row, fast=row | dict(outflow_W=True))):
            with self.assertRaises(ValueError):
                design.add(0, {}, bad)
        design.add(0, {}, dict.fromkeys(PRIOR, row))
        with self.assertRaises(ValueError):
            design.add(0, {}, dict.fromkeys(PRIOR, row))
        with self.assertRaises(ValueError):
            design.report()
        design.add(1, {}, dict(slow=row, fast=row | dict(outflow_W=1000)))
        with self.assertRaisesRegex(ValueError, "underflow"):
            design.report()
