"""Causal questions through ordinary automatic and attached inquiries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil.inquiry import Inquiry, Reply, codex_turn, context_for
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import inquiry_view

from test_inquiry import automatic, codex_calls, fake_codex, send, wait_for_answer


QUESTION = "We shipped on time on 8/10 early, 7/10 split and 1/10 late shifts. Which shift should we use?"


def proposal(objective="decision", **overrides):
    actions = [dict(name=name, successes=count, total=10)
               for name, count in zip(("early", "split", "late"), (8, 7, 1))]
    spec = dict(outcome="On time", basis="observed", actions=actions, objective=objective)
    setup = dict(lenses=[], solvers=[], rubric="One on-time shipment",
                 basis="Compare the reported shifts under selection and transfer.", intervention=spec)
    return dict(prepare=setup | overrides, checks=[], answer=None)


def conclusion():
    reply = automatic(discussion=False)
    reply["answer"].update(title="Try the early shift", insight="A late shipment would favor switching.",
                           findings=[dict(check=0, statement="Early leads under equal weights.", reading=None)])
    return reply


class CausalInquiryTests(unittest.TestCase):
    def desk(self, design=None):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text=QUESTION, design=design)
        return desk

    def test_ordinary_turn_runs_and_replays_before_interpretation(self):
        home = fake_codex(self, dict(reply=proposal()), dict(reply=conclusion()))
        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        send(desk, "turn", text=QUESTION)
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        first, second = codex_calls(home)
        self.assertIn("prepare.intervention", first["prompt"])
        schema = first["schema"]["$defs"]
        self.assertIn("intervention", schema["_Preparation"]["required"])
        self.assertIn("contrast", schema["_Canvas"]["required"])
        self.assertFalse(json.loads(first["prompt"].splitlines()[-1])["models"])
        context = json.loads(second["prompt"].splitlines()[-1])
        self.assertEqual(context["design"]["lenses"], ["causation"])
        check, = context["checks"]
        self.assertEqual(check["request"]["document"]["question"], QUESTION)
        result = json.loads(check["result_excerpt"])
        decision = result["worlds"]["decision"]
        self.assertEqual(decision["world_count"], 8)
        self.assertEqual(decision["best_expected"], ["early"])
        self.assertEqual(decision["ranking"][0]["best_if_0"], ["split"])
        self.assertTrue(decision["sensitivity"]["early"]["expected"])
        self.assertEqual(result["design"]["decision_basis"], "value_per_cost")
        self.assertFalse(book["design"]["lenses"])
        turn, = book["turns"]
        self.assertNotIn("intervention", turn["formulation"])
        self.assertTrue(turn["replayed"])
        self.assertTrue(replay(unpack(pack(book, desk.layout))[0])[0]["matched"])
        analyses = inquiry_view(desk.state())["execution"][0]["checks"][0]["analyses"]
        self.assertEqual(analyses["assumption_sensitivity"], "ran")
        events = desk.events.read()
        self.assertEqual([e["status"] for e in events if e["status"] in ("prepared", "replayed", "checks_saved")],
                         ["prepared", "replayed", "checks_saved"])
        self.assertNotIn(QUESTION, json.dumps(events))

    def test_information_or_unweighted_comparison_with_explicit_setup(self):
        design = dict(lenses=["causation"], solvers=[], rubric="Keep this")
        for objective in ("information", "comparison"):
            desk = self.desk(design)
            send(desk, "respond", reply=proposal(objective, **design))
            self.assertEqual(context_for(desk.book)["design"], design)
            check, = desk.book["turns"][0]["checks"]
            result = check["response"]["result"]["result"]
            if objective == "information":
                self.assertEqual(result["worlds"]["next_intervention"], "late")
                self.assertEqual(result["worlds"]["decision"]["next_test"], "0:early")
            else:
                self.assertNotIn("design", result)
                self.assertNotIn("best_expected", result["worlds"]["decision"])

    def test_intervention_resumes_a_reopened_turn_without_a_live_reporter(self):
        database = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        desk = Inquiry(database)
        send(desk, "turn", text=QUESTION)
        desk.db.close()
        resumed = Inquiry(database)
        self.addCleanup(resumed.db.close)
        self.assertIsNone(resumed.activity)
        resumed._respond(Reply.model_validate(proposal()))
        self.assertTrue(resumed.book["turns"][0]["replayed"])
        self.assertEqual([e["status"] for e in resumed.events.read()][-7:],
                         ["resume", "prepared", "checking", "executed", "replaying", "replayed", "checks_saved"])

    def test_cannot_bypass_other_selected_lenses(self):
        desk = self.desk()
        send(desk, "respond", reply=proposal(lenses=["balance"]))
        self.assertTrue(desk.book["turns"][0]["partial"])
        self.assertTrue(context_for(desk.book)["manifest_schema"])
        with self.assertRaisesRegex(ValueError, "balance"):
            send(desk, "respond", reply=conclusion())

    def test_incompatible_or_invalid_setup_never_runs(self):
        with patch("milfoil.agent.run") as engine:
            desk = self.desk(dict(lenses=["balance"], solvers=[], rubric=""))
            with self.assertRaisesRegex(ValueError, "exclude causation"):
                send(desk, "respond", reply=proposal(lenses=["balance"]))
            desk = self.desk()
            for change in (dict(name="split"), dict(total=0), dict(successes=11)):
                reply = proposal()
                reply["prepare"]["intervention"]["actions"][0].update(change)
                with self.assertRaises(ValueError):
                    send(desk, "respond", reply=reply)
            self.assertNotIn("formulation", desk.book["turns"][0])
            self.assertFalse(desk.book["turns"][0]["checks"])
            engine.assert_not_called()

    def test_qualitative_contrast_is_uncomputed_and_portable(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Will starting earlier help our shipments?")
        reply = automatic()
        reply["no_run"] = dict(kind="clarification", reason="No shipment data.")
        contrast = dict(explanation="More time helps.", alternative="Early shifts may get simpler orders.",
                        test="Compare similar orders. A persistent advantage favors extra time.")
        reply["answer"]["contrast"] = contrast | dict(test="")
        with self.assertRaisesRegex(ValueError, "distinguish"):
            send(desk, "respond", reply=reply)
        reply["answer"]["contrast"] = contrast
        send(desk, "respond", reply=reply)
        turn, = unpack(pack(desk.book, desk.layout))[0]["turns"]
        self.assertEqual(turn["answer"]["contrast"], contrast)
        self.assertIn("evidence", [s["kind"] for s in inquiry_view(desk.state())["sections"]])
        self.assertFalse(turn["checks"])
        self.assertEqual(turn["no_run"]["kind"], "clarification")
