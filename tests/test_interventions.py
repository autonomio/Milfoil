"""Executable contrasts for the phenomenon catalog."""

import json
from math import exp, isclose, pi
import unittest

from formalgen.phenomena import FAMILIES, MODELS, model, predict
from formalgen.phenomena.interventions import intervention


def sweep(example):
    (axis, values), = example["controls"].items()
    return [predict(example["model"], {**example["fixed"], axis: value}) for value in values]


class InterventionTests(unittest.TestCase):
    def test_complete_replayable_contrasts(self):
        self.assertEqual(len(MODELS), 56)
        for name in MODELS:
            with self.subTest(model=name):
                spec = model(name).SPEC
                example = intervention(name)
                number = FAMILIES[name]["number"]
                self.assertEqual(example, intervention(number))
                self.assertEqual(example, intervention(int(number)))
                self.assertEqual(example, json.loads(json.dumps(example, allow_nan=False)))
                self.assertEqual(example["model"], name)
                self.assertTrue(example["name"] and example["description"] and example["agency"])
                self.assertEqual(example["domain"], spec["domain"])
                self.assertIn(example["kind"], {"control", "simulation", "observation"})
                self.assertEqual(example["units"], {"inputs": spec["inputs"], "outputs": spec["outputs"]})

                (axis, values), = example["controls"].items()
                self.assertGreaterEqual(len(values), 2)
                self.assertEqual(len(set(values)), len(values))
                self.assertNotIn(axis, example["fixed"])
                self.assertEqual({**example["fixed"], axis: values[0]}, spec["example"])
                roles = example["roles"]
                self.assertEqual(roles.keys(), spec["inputs"].keys())
                self.assertEqual(roles[axis], "control")
                for key in example["fixed"]:
                    self.assertIn(roles[key], {"fixed", "uncertain"})

                displays = example["displays"]
                self.assertTrue(displays)
                self.assertEqual(len(set(displays)), len(displays))
                self.assertTrue(all(spec["outputs"][key] for key in displays))
                baseline, *alternatives = sweep(example)
                for other in alternatives:
                    self.assertTrue(any(not isclose(baseline[key], other[key]) for key in displays))

    def test_returned_examples_are_independent(self):
        example = intervention("oscillation")
        original = json.loads(json.dumps(example))
        example["fixed"].clear()
        example["controls"]["drive"].append(42)
        example["displays"].clear()
        example["roles"].clear()
        example["units"]["inputs"].clear()
        example["units"]["outputs"].clear()
        self.assertEqual(intervention(19), original)

    def test_resolution_and_native_limits(self):
        for invalid in (0, 57, True, 2.0, "002", "unknown"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                intervention(invalid)
        heat = intervention("heat")
        for missing_or_invalid in ({}, {"C": 0}, {"C": float("inf")}):
            with self.subTest(values=missing_or_invalid), self.assertRaises(ValueError):
                predict("heat", {**heat["fixed"], **missing_or_invalid})

    def test_drive_distinguishes_displacement_and_speed_peaks(self):
        example = intervention("oscillation")
        self.assertEqual(example["kind"], "control")
        self.assertEqual(example["roles"]["damping"], "uncertain")
        self.assertEqual(example["displays"], ["amplitude_m", "lag_rad", "speed_m_s"])
        results = sweep(example)
        peak = max(results, key=lambda row: row["speed_m_s"])
        self.assertEqual(peak, results[0])
        self.assertAlmostEqual(peak["lag_rad"], pi / 2)
        self.assertGreater(max(row["amplitude_m"] for row in results), peak["amplitude_m"])

    def test_double_capacity_at_fixed_conductance(self):
        example = intervention("02")
        self.assertEqual(example["kind"], "simulation")
        self.assertEqual(example["controls"], {"C": [20, 40]})
        for result, elapsed in zip(sweep(example), (1, 0.5), strict=True):
            self.assertAlmostEqual(result["temperature_K"], 300 + 20 * exp(-elapsed))
            self.assertAlmostEqual(result["outflow_W"], 40 * exp(-elapsed))

    def test_observation_context_and_policy_changes(self):
        renewal = intervention("renewal")
        self.assertEqual(renewal["kind"], "observation")
        older, younger = sweep(renewal)
        self.assertGreater(older["event"], younger["event"])
        self.assertEqual([r["try_unknown"] for r in sweep(intervention("decision"))], [1, 0])
        self.assertEqual([r["active"] for r in sweep(intervention("cascade"))], [24, 2])
        self.assertEqual([r["throughput"] for r in sweep(intervention("routing"))], [5, 6, 6])
