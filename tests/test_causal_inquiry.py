"""Causal questions through ordinary automatic and attached inquiries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil.inquiry import Inquiry, Reply, codex_turn, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import inquiry_view
from milfoil.world import continuation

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


def report(quote, outcome="failure", turn=1, check=0, test="0:early"):
    return dict(checks=[], answer=None, follow_up=dict(turn=turn, check=check, test=test,
                                                      quote=quote, outcome=outcome))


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

    def test_ordinary_failure_changes_choice_and_next_test_then_learns_again(self):
        quote = "The early shift missed the deadline."
        revised = conclusion()
        revised["answer"]["findings"][0]["statement"] = "Split now leads."
        home = fake_codex(self, *(dict(reply=r) for r in (
            proposal(), conclusion(), report(quote), revised,
            report("Split missed too.", turn=2, test="0:split"), conclusion())))
        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        for text in (QUESTION, quote + " Now what?", "Split missed too."):
            send(desk, "turn", text=text)
            book = wait_for_answer(desk)
            self.assertEqual(book["phase"], "ready", book["error"])
        calls = codex_calls(home)
        self.assertIn("follow_up", calls[0]["schema"]["required"])
        prompts = [json.loads(c["prompt"].splitlines()[-1]) for c in calls]
        item, = prompts[2]["open_tests"]
        self.assertEqual(item["test"], "0:early")
        self.assertNotIn(QUESTION, json.dumps(item))
        self.assertEqual(prompts[3]["follow_up"]["previous"], item)
        self.assertEqual(prompts[4]["open_tests"][0]["test"], "0:split")
        self.assertEqual(len(prompts[4]["open_tests"]), 1)
        runs = [t["checks"][0]["response"]["result"] for t in book["turns"]]
        self.assertEqual([r["result"]["worlds"]["decision"]["best_expected"] for r in runs],
                         [["early"], ["split"], ["early"]])
        self.assertEqual([len(r["plan"]["manifest"]["design"]["observations"]) for r in runs], [0, 1, 2])
        for old, new in zip(runs, runs[1:]):
            self.assertEqual(new["plan"]["manifest"]["parent"], old["run_id"])
            self.assertNotEqual(new["result"]["design"]["posterior"], old["result"]["design"]["posterior"])
        state = continuation(book)["research_state"]
        self.assertEqual(state["evidence"][0]["premise_claim_ids"], [state["claims"][1]["id"]])
        self.assertTrue(all(r["matched"] for r in replay(unpack(pack(book, desk.layout))[0])))

    def completed(self, setup=None):
        desk = self.desk()
        send(desk, "respond", reply=setup or proposal())
        send(desk, "respond", reply=conclusion())
        return desk

    def test_success_survives_reopen_and_never_reuses_an_observation(self):
        desk = self.completed()
        text = "Early arrived on time."
        send(desk, "turn", text=text)
        reply = report(text, "success")
        send(desk, "respond", reply=reply)
        with self.assertRaisesRegex(ValueError, "once"):
            send(desk, "respond", reply=reply)
        turn = unpack(pack(desk.book, desk.layout))[0]["turns"][-1]
        self.assertEqual(len(turn["checks"]), 1)
        self.assertIsNone(turn["checks"][0]["response"]["result"]["result"]["design"]["next_test"])
        send(desk, "respond", reply=conclusion())
        self.assertNotIn("open_tests", inquiry_view(desk.state()))
        send(desk, "turn", text=text)
        with self.assertRaisesRegex(ValueError, "open test"):
            send(desk, "respond", reply=reply)
        send(desk, "respond", reply=automatic())
        send(desk, "fork", layout=dict(focus=0))
        self.assertEqual(inquiry_view(desk.state())["open_tests"][0]["test"], "0:early")

    def test_report_must_match_text_and_frozen_test(self):
        desk = self.completed()
        text = "Early was late."
        send(desk, "turn", text=text)
        for bad in (report("It was late."), report(text, test="0:split"), report(text, turn=0),
                    report(text, check=-1), report(text, "alternative"), report(text) | proposal()):
            with self.assertRaises(ValueError):
                send(desk, "respond", reply=bad)
            self.assertNotIn("follow_up", desk.book["turns"][-1])
        send(desk, "respond", reply=report(text))
        send(desk, "respond", reply=conclusion())
        book = json.loads(json.dumps(desk.book))
        book["turns"][-1]["follow_up"]["outcome"] = "success"
        with self.assertRaisesRegex(ValueError, "reported observation"):
            unpack(book)
        send(desk, "turn", text=text)
        with self.assertRaisesRegex(ValueError, "Already reported"):
            send(desk, "respond", reply=report(text, turn=2, test="0:split"))

    def failed_update(self, desk, text="Early was late."):
        """A binary follow-up saved with its updated study turned into a failed receipt."""
        send(desk, "turn", text=text)
        send(desk, "respond", reply=report(text))
        check = desk.book["turns"][-1]["checks"][0]
        check["response"] = dict(version="milfoil/v1", ok=False, error="execution_error", message="Stopped.")
        check["receipt_id"] = digest([check["request"], check["response"]])
        return desk

    def test_an_archive_with_a_failed_update_is_rejected_as_incomplete(self):
        book = json.loads(json.dumps(self.failed_update(self.completed()).book))
        with self.assertRaisesRegex(ValueError, "updated causal study did not complete"):
            unpack(book)

    def test_a_failed_update_never_asks_for_a_finding_it_cannot_have(self):
        desk = self.completed()
        text = "Early was late."
        send(desk, "turn", text=text)
        failure = dict(version="milfoil/v1", ok=False, error="execution_error", message="Stopped.")
        with patch("milfoil.inquiry.agent.run", return_value=failure):
            with self.assertRaisesRegex(ValueError, "Stopped"):
                send(desk, "respond", reply=report(text))
        turn = desk.book["turns"][-1]
        self.assertFalse(turn["checks"])
        self.assertNotIn("follow_up", turn)
        send(desk, "respond", reply=automatic())
        self.assertEqual(inquiry_view(desk.state())["open_tests"][0]["test"], "0:early")
        desk = self.failed_update(self.completed())
        without = conclusion()
        without["answer"]["findings"] = []
        for reply in (conclusion(), without):
            with self.assertRaisesRegex(ValueError, "updated causal study did not complete"):
                send(desk, "respond", reply=reply)
        self.assertIsNone(desk.book["turns"][-1]["answer"])

    def test_information_trial_across_upgrade_requires_identical_prior_results(self):
        with patch("milfoil.experiments._code_id", return_value=digest("previous release")):
            desk = self.completed(proposal("information"))
        item, = inquiry_view(desk.state())["open_tests"]
        self.assertEqual(item["test"], "0:late")
        previous = desk.book["turns"][0]["checks"][0]["response"]["result"]
        text = "Late arrived on time."
        send(desk, "turn", text=text)
        reply = report(text, "success", test="0:late")
        with patch("milfoil.follow_up.run_experiment", return_value={"result": {}}):
            with self.assertRaisesRegex(ValueError, "no longer reproduces"):
                send(desk, "respond", reply=reply)
        self.assertFalse(desk.book["turns"][-1]["checks"])
        send(desk, "respond", reply=reply)
        send(desk, "respond", reply=conclusion())
        with patch("milfoil.follow_up.run_experiment") as run:
            book = unpack(pack(desk.book, desk.layout))[0]
            run.assert_not_called()
        updated = book["turns"][-1]["checks"][0]["response"]["result"]
        self.assertEqual(updated["plan"]["manifest"]["parent"], previous["run_id"])
        self.assertNotEqual(updated["plan"]["measurement_basis"], previous["plan"]["measurement_basis"])

    def test_selection_alone_cannot_report_an_outcome(self):
        desk = self.completed()
        selection = desk.book["turns"][0]["answer"]["choices"][0]
        send(desk, "turn", choice=0)
        with self.assertRaisesRegex(ValueError, "verbatim"):
            send(desk, "respond", reply=report(selection))

    def test_illustrations_and_retired_premises_never_become_open_tests(self):
        setup = proposal()
        setup["prepare"]["intervention"]["basis"] = "illustrative"
        self.assertNotIn("open_tests", inquiry_view(self.completed(setup).state()))
        desk = self.completed()
        prior = continuation(desk.book)["research_state"]["claims"][0]["id"]
        send(desk, "turn", text="Early was late.")
        send(desk, "respond", reply=report("Early was late."))
        send(desk, "respond", reply=conclusion())
        send(desk, "turn", text="Those original records were incorrect.")
        correction = automatic()
        correction["answer"]["supersedes"] = [prior]
        send(desk, "respond", reply=correction)
        self.assertNotIn("open_tests", inquiry_view(desk.state()))
        self.assertFalse(continuation(desk.book)["research_state"]["claims"])

    def test_qualitative_update_after_an_unrelated_turn(self):
        desk = self.desk()
        reply = automatic()
        contrast = dict(explanation="Time helps.", alternative="Easier orders arrive early.",
                        test="Compare similar orders.")
        reply["answer"]["contrast"] = contrast
        send(desk, "respond", reply=reply)
        send(desk, "turn", text="What does selection mean?")
        send(desk, "respond", reply=automatic())
        send(desk, "turn", text="We matched orders. The advantage disappeared.")
        self.assertEqual(context_for(desk.book)["open_tests"][0]["contrast"], contrast)
        update = report("The advantage disappeared.", "alternative", check=None, test=None)
        with self.assertRaisesRegex(ValueError, "revised contrast"):
            send(desk, "respond", reply=update | automatic())
        reply["answer"]["contrast"] = contrast | dict(test="Compare workloads on the same day.")
        send(desk, "respond", reply=update | reply)
        turn = unpack(pack(desk.book, desk.layout))[0]["turns"][-1]
        self.assertFalse(turn["checks"])
        self.assertEqual(turn["follow_up"]["outcome"], "alternative")
        item, = inquiry_view(desk.state())["open_tests"]
        self.assertEqual(item["turn"], 3)
        self.assertEqual(item["contrast"], reply["answer"]["contrast"])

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
