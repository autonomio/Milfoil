from contextlib import closing, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from codex_world import Chat, main
from formalgen.preferences import Preferences
from milfoil.agent import run
from milfoil.experiment_cli import main as experiment_cli
from milfoil.experiment_preferences import apply_preference, snapshot, validate_preference
from milfoil.experiments import fork, replay, run_experiment


PAIR = ("experiment.timing", "early", "late")
OPTIONS = {"0:temperature_K": "early", "1:temperature_K": "late"}
PROBES = {"temperature_K": dict(sigma=1, cost=1)}


def study(**design):
    # An insulated body at zero power yields equally informative early and late readings.
    return dict(version="milfoil/experiment/v1", question="When should we measure?", model="heat",
                fixed=dict(G=0, C=20, power_W=0, bath_K=300), controls=dict(time_s=[1, 2]),
                hypotheses=dict(cold=dict(initial_K=300), hot=dict(initial_K=302)),
                displays=["temperature_K"], design=dict(probes=PROBES, cost_unit="probe",
                                                        prior=dict(cold=.5, hot=.5), **design))


class ExperimentPreferenceTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, CODEX_WORLD_HOME=str(root)))
        self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        self.store = Preferences(Chat(self.db), root, "private-chat")

    def answer(self, choice="late", source="chat", when="default"):
        decision = self.store.choose(*PAIR, when=when)
        self.store.feedback(decision["id"], choice, source)

    def export(self, when="default"):
        before = self.db.total_changes
        data = snapshot(self.store, PAIR[0], OPTIONS, when=when)
        self.assertEqual(self.db.total_changes, before)
        self.assertNotIn("private-chat", json.dumps(data))
        return json.loads(json.dumps(data))

    def test_unresolved_tie_exposes_a_neutral_card_and_scientific_recommendation(self):
        self.answer()
        self.answer(source="once")
        self.answer("-", "defer")
        data = self.export()
        self.assertEqual(data["labels"], [dict(revision=1, source="chat", choice="late")])
        report = run_experiment(study(preference=data))["result"]["design"]
        self.assertEqual(report["scientific_next_test"], "0:temperature_K")
        self.assertIsNone(report["next_test"])
        self.assertEqual(report["preference"]["reason"], "ask")
        self.assertEqual(report["preference"]["card"]["options"], [*OPTIONS, "It depends", "Neither"])

    def test_first_card_answer_resolves_one_decision_without_training_on_replay(self):
        pending = run_experiment(study(preference=self.export()))
        before = pending["result"]["design"]
        self.assertIsNone(before["next_test"])
        self.answer(source="card")
        selected = "1:temperature_K"
        child = fork(pending, choice=selected)
        path = Path(os.environ["CODEX_WORLD_HOME"]) / "pending.json"
        path.write_text(json.dumps(pending))
        with redirect_stdout(StringIO()) as out:
            experiment_cli(["fork", str(path), "--choose", selected])
        self.assertEqual(child, json.loads(out.getvalue()))
        args = dict(version="milfoil/v1", operation="experiment", action="fork",
                    document=pending, choice=selected)
        self.assertEqual(run(args)["result"], child)
        self.assertFalse(run(args | dict(action="run"))["ok"])
        decided = run_experiment(child)
        self.assertEqual(replay(decided), decided)
        after = decided["result"]["design"]
        self.assertEqual(after["next_test"], selected)
        self.assertEqual(after["preference"]["reason"], "explicit")
        for field in ("ranking", "posterior", "tests", "history", "scientific_next_test"):
            self.assertEqual(before[field], after[field])
        observed = fork(decided, observation=dict(test=selected, value=302))
        self.assertIsNone(observed["design"]["choice"])
        self.assertGreater(run_experiment(observed)["result"]["design"]["posterior"]["hot"], .5)
        fresh = self.export()
        self.assertEqual(len(fresh["labels"]), 1)
        self.assertIsNone(run_experiment(study(preference=fresh))["result"]["design"]["next_test"])

    def test_explicit_choice_cannot_bypass_measurement_eligibility(self):
        pending = run_experiment(study(preference=self.export()))
        test = "1:temperature_K"
        with self.assertRaises(ValueError):
            fork(pending, choice=test, observation=dict(test=test, value=302))
        with self.assertRaises(ValueError):
            fork(pending, choice="3:temperature_K")
        with self.assertRaises(ValueError):
            run_experiment(study(choice=test))
        child = fork(pending, choice=test)
        child["design"]["holdout"] = [dict(test=test, value=301)]
        with self.assertRaisesRegex(ValueError, "tie"):
            run_experiment(child)

    def test_learned_choice_replays_without_a_store_or_changes_to_scientific_evidence(self):
        for _ in range(3):
            self.answer()
        data = self.export()
        self.assertEqual([r["revision"] for r in data["labels"]], [3, 2, 1])
        self.answer("early", "correction")
        self.assertEqual(len(self.export()["labels"]), 1)
        self.answer("-", "reset")
        self.assertFalse(self.export()["labels"])
        with patch.object(Preferences, "model", side_effect=AssertionError("unexpected memory access")):
            receipt = run_experiment(study(preference=data))
            self.assertEqual(replay(receipt), receipt)
            original = run_experiment(study())["result"]["design"]
        result = receipt["result"]["design"]
        self.assertEqual(result["preference"]["reason"], "prediction")
        self.assertIn("3 of 3", result["preference"]["explanation"])
        self.assertEqual(result["next_test"], "1:temperature_K")
        self.assertEqual(result["scientific_next_test"], original["next_test"])
        for field in ("ranking", "posterior", "tests", "history"):
            self.assertEqual(original[field], result[field])

    def test_rule_inheritance_exception_and_reset(self):
        self.answer(source="rule")
        inherited = self.export("urgent")
        self.assertEqual(inherited["when"], "default")
        self.answer("early", "rule", "urgent")
        with self.assertRaisesRegex(ValueError, "condition"):
            snapshot(self.store, PAIR[0], OPTIONS)
        scoped = self.export("urgent")
        result = run_experiment(study(preference=scoped))["result"]["design"]
        self.assertEqual(result["preference"]["reason"], "rule")
        self.assertIn("when urgent", result["preference"]["explanation"])
        self.assertEqual(result["next_test"], "0:temperature_K")
        self.answer("-", "reset", "urgent")
        self.assertEqual(inherited, self.export("urgent"))

    def test_command_exports_only_a_scoped_active_window(self):
        for _ in range(18):
            self.answer()
        with redirect_stdout(StringIO()) as out:
            main(["private-chat", "--snapshot", PAIR[0], "0:temperature_K", "early",
                  "1:temperature_K", "late", "--when", "default"])
        data = json.loads(out.getvalue())
        self.assertEqual(data, self.export())
        self.assertEqual(len(data["labels"]), 16)
        validate_preference(data, PROBES, 2)

    def test_preference_cannot_override_a_better_test_a_reserved_test_or_policy(self):
        self.answer(source="rule")
        data = self.export()
        unequal = study()
        unequal["fixed"]["G"] = 1
        value = [dict(test="1:temperature_K", value=301)]
        validation = dict(cold=dict(yes=.1, no=.9), hot=dict(yes=.9, no=.1))
        # A trial leaves the tie intact, so the rule still decides whether to repeat it.
        repeat = apply_preference(run_experiment(study(observations=value))["result"]["design"], data)
        self.assertEqual((repeat["next_test"], repeat["untried_test"]), ("1:temperature_K", "0:temperature_K"))
        for manifest in (unequal, study(holdout=value), study(policy=dict(episodes=[], validation=validation))):
            report = run_experiment(manifest)["result"]["design"]
            original = deepcopy(report)
            result = apply_preference(report, data)
            self.assertEqual(report, original)
            self.assertEqual(result["preference"]["reason"], "ineligible")
            self.assertEqual(result["next_test"], report["next_test"])

    def test_reject_duplicate_counts_invalid_scope_unknown_tests_and_non_user_signals(self):
        self.answer()
        data = self.export()
        row = data["labels"][0]
        for change in (dict(version="other"), dict(context="raw chat"), dict(when=None), dict(score=.99),
                       dict(options={"0:temperature_K": "early", "3:temperature_K": "late"}),
                       dict(options=dict.fromkeys(OPTIONS, "early")), dict(labels=[row, row]),
                       dict(labels=[row | dict(source="solver")]), dict(labels=[row | dict(choice="unknown")]),
                       dict(labels=[row | dict(forecast="late")]),
                       dict(labels=[row | dict(revision=True)]), dict(labels=[row | dict(text="raw chat")]),
                       dict(labels=[row | dict(source="rule", forecast="late")])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_preference(data | change, PROBES, 2)
