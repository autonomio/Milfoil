"""Cross-check operational events against saved inquiry evidence."""

from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil import execution
from milfoil.activity import EventLog
from milfoil.inquiry import Inquiry, Reply, _Completion, context_for, parse_reply
from milfoil.manifest import canonical, digest
from milfoil.portable import pack, unpack
from milfoil.workbench import experiments, inquiry_view, verify, verify_main

from test_inquiry import ACTIONS, DESIGN, answer, automatic, checks, send, tank, wait_for_answer, without_lenses
from test_research_turn import batch, prepare


WORK = dict(kind="comparison", checks=[0], method="Compare private rows", result="Private difference")


PLAN = dict(kind=WORK["kind"], checks=WORK["checks"], method=WORK["method"],
            alternative="Native ranking", evidence="Missing fixed cutoff", reason="Respect the detector")


def justify(*entries):
    return dict(checks=[], answer=None, justify=list(entries))


def reference(path):
    """A batch whose one check takes a number from the saved check 0 along path."""
    doc = experiments()["Tank capacity"]
    return dict(answer=None, checks=[dict(purpose="Start from the saved run", request_json=canonical(dict(
        version="milfoil/v1", operation="experiment", action="run",
        document=doc | dict(fixed=doc["fixed"] | dict(initial={"$check": 0, "path": path})))))])


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.desk = Inquiry(self.home / "desk.sqlite")
        self.addCleanup(self.desk.db.close)
        send(self.desk, "turn", text="Private question", design=dict(lenses=["balance"], solvers=[], rubric=""))
        send(self.desk, "respond", reply=prepare(DESIGN))

    def test_receipt_identity_privacy_and_cli(self):
        send(self.desk, "respond", reply=checks())
        reply = answer(discussion=False)
        reply["answer"]["derivations"] = [WORK]
        send(self.desk, "respond", reply=justify(PLAN))
        view = inquiry_view(send(self.desk, "respond", reply=reply))
        events = self.desk.events.read()
        self.assertEqual(len({e["attempt"] for e in events}), 1)
        self.assertEqual([e["status"] for e in events], [
            "turn", "prepared", "checking", "executed", "replaying", "replayed",
            "checks_saved", "justified", "validating", "ready"])
        for secret in ("Private question", DESIGN["rubric"], WORK["method"], WORK["result"], PLAN["evidence"],
                       PLAN["reason"], PLAN["alternative"], "Test the limit"):
            self.assertNotIn(secret, canonical(events))
        record, = view["execution"]
        checked, = record["checks"]
        turn, = view["thread"]["turns"]
        check, = turn["checks"]
        receipt = check["response"]["result"]
        self.assertEqual(record["origins"], dict(lenses="researcher", solvers="agent", rubric="agent"))
        self.assertEqual(events[1]["setup_id"], digest(turn["formulation"]))
        self.assertEqual(events[2]["request_id"], digest(check["request"]))
        self.assertEqual(events[3]["run_id"], receipt["run_id"])
        self.assertEqual(events[3]["solvers"], [dict(solver="interval", status="counterexample", count=1)])
        self.assertEqual(events[3]["models"], ["balance"])
        self.assertEqual(events[3]["target_outcomes"], {"counterexample": 1})
        self.assertEqual(events[5]["receipt_id"], checked["receipt_id"])
        self.assertEqual(events[-1]["turn_id"], turn["id"])
        self.assertEqual(events[-1]["derivations"][0]["declaration_id"], digest(WORK))
        work, = record["derivations"]
        self.assertEqual(work["source"], "agent_reported")
        self.assertEqual(work["reason"], PLAN["reason"])
        self.assertEqual(work["justification_id"], events[-3]["justification_id"])
        self.assertEqual(events[-3]["justification_id"], digest(PLAN))
        self.assertEqual(events[-3]["receipt_ids"], work["receipt_ids"])
        self.assertEqual(work["receipt_ids"], [check["receipt_id"]])
        self.assertEqual(record["replay_scope"], "checks_only")
        doc = pack(self.desk.book, self.desk.layout)
        self.assertNotIn(events[0]["attempt"], canonical(doc))
        with patch("milfoil.agent.run") as engine:
            self.assertEqual(verify(doc, evidence=True)["execution"], [record])
            engine.assert_not_called()
        path = self.home / "test.milfoil"
        path.write_text(canonical(doc))
        with patch("sys.stdout", new_callable=StringIO) as out:
            verify_main([str(path), "--evidence", "--replay"])
        report = json.loads(out.getvalue())
        self.assertEqual(report["execution"], [record])
        self.assertTrue(report["replay"][0]["matched"])

    def test_rejections_do_not_create_receipts_or_echo_secrets(self):
        for data in ({}, dict(reply={"secret": "PRIVATE"}), dict(reply=dict(
                checks=[dict(purpose="PRIVATE", request_json="PRIVATE")], answer=None))):
            with self.assertRaises(ValueError):
                send(self.desk, "respond", **data)
        events = self.desk.events.read()
        self.assertEqual(sum(e["status"] == "reply_rejected" for e in events), 3)
        self.assertEqual(events[-2]["status"], "check_rejected")
        self.assertNotIn("PRIVATE", canonical(events))
        self.assertFalse(self.desk.book["turns"][0]["checks"])

    def test_a_result_path_that_is_not_there_names_the_step_and_what_is_there(self):
        saved = [dict(receipt_id="r", response=dict(ok=True, result=dict(plan=dict(rows=[1, 2]), run_id="x", count=3)))]
        for path, said in [(["nope"], 'the result of check 0 has no key "nope". Its keys are "plan", "run_id" and "count"'),
                           (["plan", "row"], 'the result of check 0 at ["plan"] has no key "row". Its one key is "rows"'),
                           (["plan", "rows", 5], 'at ["plan", "rows"] is a list of 2, so the next step is an index from 0 '
                                                 'to 1, not 5'),
                           (["plan", "rows", "first"], 'is a list of 2, so the next step is an index from 0 to 1, not "first"'),
                           (["count", "value"], 'at ["count"] is a number, so the path ends there and has no step "value"')]:
            with self.subTest(path=path), self.assertRaises(ValueError) as caught:
                execution.resolve({"$check": 0, "path": path}, saved)
            self.assertEqual(str(caught.exception).split(": ", 1)[0], "Unknown result path in check 0")
            self.assertIn(said, str(caught.exception))
        many = [dict(receipt_id="r", response=dict(ok=True, result={f"k{i}": i for i in range(30)}))]
        with self.assertRaisesRegex(ValueError, '"k23" and 6 more$'):
            execution.resolve({"$check": 0, "path": ["k99"]}, many)

    def test_a_refusal_keeps_its_message_and_says_when_a_reply_comes_back_unchanged(self):
        send(self.desk, "respond", reply=checks())
        before = canonical(pack(self.desk.book, self.desk.layout))
        bad = reference(["result", "nowhere"])
        with self.assertRaisesRegex(ValueError, 'has no key "nowhere". Its keys are ') as first:
            send(self.desk, "respond", reply=bad)
        self.assertNotIn("same as the one refused", str(first.exception))
        rejected, refused = self.desk.events.read()[-2:]
        self.assertEqual((rejected["status"], refused["status"]), ("check_rejected", "reply_rejected"))
        for event in (rejected, refused):
            self.assertIn('has no key "nowhere"', event["message"])
        self.assertNotIn("unchanged", refused)
        with self.assertRaisesRegex(ValueError, "^This reply is the same as the one refused just before it.*no key"):
            send(self.desk, "respond", reply=bad)
        again = self.desk.events.read()
        self.assertEqual(again[-2]["draft_id"], rejected["draft_id"])
        self.assertTrue(again[-1]["unchanged"])
        # A failed check keeps what the engine said too.
        doc = experiments()["Tank capacity"]
        with self.assertRaises(ValueError):
            send(self.desk, "respond", reply=batch(doc | dict(fixed=doc["fixed"] | dict(capacity=-5))))
        failed = next(e for e in reversed(self.desk.events.read()) if e["status"] == "check_failed")
        self.assertIn("Positive capacity", failed["message"])
        # A message is cut short, and the saved inquiry never holds one.
        self.assertTrue(all(len(e.get("message", "")) <= 600 for e in self.desk.events.read()))
        self.assertEqual(canonical(pack(self.desk.book, self.desk.layout)), before)

    def test_an_event_saved_before_messages_were_kept_still_reads(self):
        old = dict(attempt="a" * 24, thread="t", turn=1, status="reply_rejected", error="ValueError", at=1.0)
        self.desk.db.execute("INSERT INTO events(body) VALUES (?)", (json.dumps(old),))
        self.desk.db.commit()
        read = EventLog(self.desk.db, self.desk.lock, recover=False).read()[-1]
        self.assertEqual({k: v for k, v in read.items() if k != "seq"}, old)
        self.assertNotIn("message", read)

    def test_the_turn_loop_says_a_reply_is_unchanged_and_offers_the_saved_checks_at_the_last_try(self):
        bad = reference(["result", "nowhere"])
        steps = iter([prepare(DESIGN), checks(), bad, bad, bad])
        corrections = []

        def respond(context):
            corrections.append(context.get("correction"))
            return Reply.model_validate(next(steps))
        desk = Inquiry(responder=respond)
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Apply both", design=DESIGN)
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "interrupted")
        self.assertIn('has no key "nowhere"', book["error"])
        first, second = corrections[3:]
        self.assertIn('has no key "nowhere". Its keys are', first)
        self.assertNotIn("same as the one refused", first)
        self.assertNotIn("last try", first)
        self.assertIn("This reply is the same as the one refused just before it", second)
        self.assertIn("This is the last try. If these checks cannot be mended, send checks [] and answer from the 1 "
                      "checks already saved", second)
        refused = [e for e in desk.events.read() if e["status"] == "reply_rejected"]
        self.assertEqual([e.get("unchanged", False) for e in refused], [False, True, True])

    def test_declarations_validate_both_live_and_on_import(self):
        send(self.desk, "respond", reply=checks())
        reply = answer(discussion=False)
        for changes in (dict(checks=[]), dict(checks=[0, 0]), dict(checks=[1]), dict(checks=[-1]),
                        dict(checks=[False]), dict(method=" "), dict(result="")):
            reply["answer"]["derivations"] = [WORK | changes]
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                send(self.desk, "respond", reply=reply)
        reply["answer"]["derivations"] = [WORK]
        with self.assertRaisesRegex(ValueError, "Justify"):
            send(self.desk, "respond", reply=reply)
        send(self.desk, "respond", reply=justify(PLAN))
        send(self.desk, "respond", reply=reply)
        forged = deepcopy(self.desk.book)
        turn, = forged["turns"]
        turn["answer"]["derivations"][0]["checks"] = [1]
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "indices"):
            unpack(forged)

    def test_prior_step_is_separate_and_bound_to_the_actual_method(self):
        for invalid in [justify(PLAN), checks() | dict(justify=[PLAN]), justify(PLAN | dict(checks=[]))]:
            with self.assertRaises(ValueError):
                send(self.desk, "respond", reply=invalid)
        send(self.desk, "respond", reply=checks())
        reply = answer(discussion=False)
        reply["answer"].pop("derivations")
        with self.assertRaisesRegex(ValueError, "derivations"):
            send(self.desk, "respond", reply=reply)
        for key in ("method", "alternative", "evidence", "reason"):
            with self.assertRaises(ValueError):
                send(self.desk, "respond", reply=justify(PLAN, PLAN | {key: " "}))
        self.assertIn("justify", _Completion.model_json_schema()["required"])
        self.assertEqual(context_for(self.desk.book)["justifications"], [])
        send(self.desk, "respond", reply=justify(PLAN))
        with self.assertRaisesRegex(ValueError, "already"):
            send(self.desk, "respond", reply=justify(PLAN))
        for work in ([], [WORK | dict(method="changed")], [WORK | dict(kind="external")], [WORK, WORK]):
            reply["answer"]["derivations"] = work
            with self.assertRaisesRegex(ValueError, "Justify"):
                send(self.desk, "respond", reply=reply)
        desk = Inquiry(self.home / "desk.sqlite")
        self.addCleanup(desk.db.close)
        self.assertEqual(context_for(desk.book)["justifications"], [PLAN])
        reply["answer"]["derivations"] = [WORK]
        send(desk, "respond", reply=reply)
        doc = deepcopy(desk.book)
        turn, = doc["turns"]
        turn["justifications"][0]["method"] = "changed"
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "Justify"):
            unpack(doc)
        del turn["justifications"]  # An older file has no evidence of a prior step.
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        info = verify(doc, evidence=True)["execution"][0]["derivations"][0]
        self.assertNotIn("justification_id", info)

    def test_automatic_preprocessing_and_postprocessing(self):
        first = PLAN | dict(kind="external", checks=[], method="Prepare input")
        reply = tank()
        reply["answer"]["derivations"] = [WORK | dict(kind="external", checks=[], method=first["method"]), WORK]
        steps = iter([justify(first), checks(), justify(PLAN), reply])
        contexts = []
        def respond(context):
            contexts.append(context["justifications"])
            return Reply.model_validate(next(steps))
        desk = Inquiry(responder=respond)
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Apply both", design=DESIGN)
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        self.assertEqual(contexts, [[], [first], [first], [first, PLAN]])
        self.assertEqual(len(verify(pack(book, desk.layout), evidence=True)["execution"][0]["derivations"]), 2)

    def test_legacy_and_explicit_empty_disclosure_and_no_run(self):
        self.enterContext(without_lenses())
        with self.assertRaisesRegex(ValueError, "derivations"):
            parse_reply(answer(choices=ACTIONS), {})
        reply = answer()
        reply["answer"]["derivations"] = [WORK | dict(kind="external", checks=[])]
        with self.assertRaisesRegex(ValueError, "computational turn"):
            send(self.desk, "respond", reply=reply)
        send(self.desk, "respond", reply=justify(PLAN | dict(kind="external", checks=[])))
        send(self.desk, "respond", reply=answer())
        send(self.desk, "turn", text="Discuss")
        reply["answer"]["derivations"] = []
        send(self.desk, "respond", reply=reply)
        first, second = verify(pack(self.desk.book, self.desk.layout), evidence=True)["execution"]
        self.assertIsNone(first["derivations"])
        self.assertEqual(second["derivations"], [])
        self.assertEqual(second["no_run"], "discussion")
        self.assertFalse(second["receipt_ids"])

    def test_sampling_and_resuming_before_answer(self):
        doc = experiments()["Tank capacity"]
        doc["sweep"] = dict(mode="sample", budget=2, seed=13, retain=2)
        send(self.desk, "respond", reply=batch(doc))
        desk = Inquiry(self.home / "desk.sqlite")
        self.addCleanup(desk.db.close)
        state = send(desk, "respond", reply=answer(discussion=False))
        events = desk.events.read()
        self.assertEqual(events[-3]["status"], "resume")
        self.assertNotEqual(events[-1]["attempt"], events[0]["attempt"])
        self.assertEqual(sum(e["status"] == "executed" for e in events), 1)
        check, = inquiry_view(state)["execution"][0]["checks"]
        self.assertEqual(check["analyses"]["trends"], "sampled_grid")
        self.assertEqual(check["analyses"]["cutoff_grid"], "not_requested")
        result = desk.book["turns"][0]["checks"][0]["response"]["result"]["result"]
        self.assertIn("Sampled", result["targets"]["scope"])

    def test_measurement_record_links_to_the_selected_test_without_its_name(self):
        with without_lenses():
            send(self.desk, "respond", reply=answer())
        send(self.desk, "turn", text="Compare", design=dict(lenses=["heat"], solvers=[], rubric="Test"))
        send(self.desk, "respond", reply=prepare(self.desk.book["design"] | dict(solvers=["sympy"])))
        prepared = self.desk.events.read()[-1]
        self.assertEqual(prepared["solvers"], ["sympy"])
        self.assertEqual(prepared["origins"]["solvers"], "agent")
        # The chosen solver reads one small model beside the experiment: whether the body starts above the bath.
        warmer = dict(quantities=dict(initial=dict(low=318, high=322, unit="K"), bath=dict(low=299, high=301, unit="K")),
                      result="difference", unit="K", formula="initial - bath", claim=[">", 0])
        reply = batch(experiments()["Heat transfer"])
        reply["checks"].append(dict(purpose="Does it start warmer?", request_json=canonical(dict(
            version="milfoil/v1", operation="evaluate",
            claims=[dict(id="answer", parameters=dict(model=warmer), stages=[dict(solvers=["sympy"])])]))))
        send(self.desk, "respond", reply=reply)
        check = self.desk.book["turns"][-1]["checks"][0]
        design = check["response"]["result"]["result"]["design"]
        event = next(e for e in self.desk.events.read() if e["status"] == "executed")
        self.assertEqual(event["measurement"]["next_test_id"], digest(design["next_test"]))
        self.assertNotIn(design["next_test"], canonical(event))
        summary = inquiry_view(self.desk.state())["execution"][-1]["checks"][0]
        self.assertLessEqual(summary.items(), event.items())
