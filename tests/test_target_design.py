"""Operational targets restrict recommendations, not recorded evidence."""

import unittest

from milfoil.experiments import compile_experiment, replay, run_experiment
from milfoil.manifest import Manifest, digest


def tank(**design):
    return dict(version="milfoil/experiment/v1", question="When can the volume change be measured?",
                model="balance", fixed=dict(initial=0, outflow=0, capacity=15), controls=dict(duration=[1, 2, 3]),
                hypotheses=dict(slow=dict(inflow=1), fast=dict(inflow=3)), displays=["change", "volume"],
                targets=dict(volume=dict(min=2, max=6)), sweep=dict(retain=0),
                design=dict(probes=dict(change=dict(sigma=1, cost=1)), cost_unit="reading",
                            prior=dict(slow=.5, fast=.5), **design))


class TargetDesignTests(unittest.TestCase):
    def test_explicit_opt_in_preserves_existing_v1_manifest_and_ranking(self):
        source = tank()
        original = run_experiment(source)
        manifest = original["plan"]["manifest"]
        self.assertNotIn("require_targets", manifest["design"])
        self.assertEqual(digest(Manifest.model_validate(source).model_dump()), original["plan"]["manifest_id"])
        self.assertEqual(run_experiment(tank(require_targets=False)), original)
        self.assertEqual(original["result"]["design"]["next_test"], "2:change")
        with self.assertRaisesRegex(ValueError, "at least one target"):
            compile_experiment(tank(require_targets=True) | {"targets": {}})

    def test_only_shared_feasible_points_even_without_retained_rows(self):
        receipt = run_experiment(tank(require_targets=True))
        self.assertEqual(replay(receipt), receipt)
        result = receipt["result"]
        self.assertFalse(result["rows"])
        self.assertTrue(receipt["plan"]["manifest"]["design"]["require_targets"])
        design = result["design"]
        self.assertEqual(design["target_excluded_points"], [0, 2])
        self.assertEqual([row["test"] for row in design["ranking"]], ["1:change"])
        self.assertEqual(design["next_test"], "1:change")
        self.assertEqual(len(design["tests"]), 3)

    def test_preserve_observations_and_holdout_scoring(self):
        inputs = dict(observations=[dict(test="2:change", value=8)], holdout=[dict(test="0:change", value=3)])
        before = run_experiment(tank(**inputs))["result"]["design"]
        after = run_experiment(tank(require_targets=True, **inputs))["result"]["design"]
        for key in ("history", "holdout", "posterior"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(after["next_test"], "1:change")
        # Two different controls project to the same reserved two-second hold.
        source = tank(require_targets=True, holdout=[dict(test="1:change", value=6)])
        source["controls"] = dict(base=[1, 2, 4], extra=[0, 1])
        source["projections"] = dict(duration=dict(terms=dict(base=1, extra=1)))
        blocked = run_experiment(source)["result"]["design"]
        self.assertEqual(blocked["target_excluded_points"], [0, 3, 4, 5])
        self.assertIsNone(blocked["next_test"])
        self.assertEqual(blocked["ranking"], [])

    def test_policy_compares_only_permitted_tests_and_keeps_incomplete_episodes(self):
        validation = dict(slow=dict(a=.9, b=.1), fast=dict(a=.1, b=.9))
        outcomes = dict.fromkeys(["0:change", "1:change", "2:change"], "below")
        episodes = [dict(id="full", outcomes=outcomes, validation="a"),
                    dict(id="partial", outcomes=outcomes | {"2:change": None}, validation="a")]
        source = tank(require_targets=True, policy=dict(episodes=episodes, validation=validation))
        report = run_experiment(source)["result"]["design"]
        self.assertEqual(report["next_test"], "1:change")
        self.assertEqual(set(report["policy"]["tests"].values()), {"1:change"})
        self.assertEqual(report["policy"]["scored_in_window"], 1)
        source["targets"]["volume"] = {"max": 2}
        report = run_experiment(source)["result"]["design"]
        self.assertIsNone(report["next_test"])
        self.assertEqual(report["ranking"], [])

    def test_ineligible_preference_cannot_restore_an_excluded_tied_test(self):
        preference = dict(version="milfoil/preference/v1", context="experiment.timing", when="default",
                          options={"0:volume": "early", "1:volume": "late"},
                          labels=[dict(revision=1, source="rule", choice="late")])
        source = tank(preference=preference)
        source["fixed"] = dict(inflow=1, outflow=0, capacity=15)
        source["hypotheses"] = dict(slow=dict(initial=0), fast=dict(initial=2))
        source["design"]["probes"] = dict(volume=dict(sigma=1, cost=1))
        source["targets"] = dict(change=dict(max=1))
        self.assertEqual(run_experiment(source)["result"]["design"]["next_test"], "1:volume")
        source["design"]["require_targets"] = True
        report = run_experiment(source)["result"]["design"]
        self.assertEqual(report["preference"]["reason"], "ineligible")
        self.assertEqual(report["next_test"], "0:volume")
