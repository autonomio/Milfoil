"""Researcher decisions, evidence and recovery through the shared inquiry contract."""

from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from milfoil.inquiry import Inquiry, Reply, codex_turn, context_for, parse_reply
from milfoil.manifest import digest
from milfoil.workbench import API, experiments, inquiry_view, serve


DESIGN = dict(lenses=["balance"], solvers=["interval"], rubric="At most 19 L")
PLOT = dict(kind="plot", title="Volume after four seconds", check=0, display="volume")
ACTIONS = ["Raise inflow", "Lower outflow", "Extend the run", "Change initial volume"]


DISCUSSION = dict(kind="discussion", reason="Review the existing setup.")


def answer(*elements, choices=("Inflow", "Duration"), discussion=True):
    return dict(checks=[], no_run=DISCUSSION if discussion else None, answer=dict(
        title="Tank capacity", insight="Check the upper inflow.", elements=list(elements),
        **({} if discussion else {"derivations": []}),
        proposal=DESIGN, question="What should we vary?", choices=list(choices),
        context="Keep outflow fixed.", journal=dict(
            principle="Conservation of volume", remark="With constant flows, V(t) = V₀ + (inflow − outflow)t.")))


def checks():
    request = dict(version="milfoil/v1", operation="experiment", action="run",
                   document=experiments()["Tank capacity"])
    return dict(checks=[dict(purpose="Test the limit", request_json=json.dumps(request))], answer=None)


def send(desk, action, **data):
    return desk.update(dict(action=action, revision=desk.revision, **data))


def wait_for_answer(desk):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        book = desk.state()["thread"]
        if book["phase"] not in ("thinking", "checking"):
            return book
        sleep(.01)
    raise AssertionError("Research turn timed out")


class InquiryTests(unittest.TestCase):
    def test_sections_preserve_element_indices_and_old_decisions(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Trace the path")
        passage = dict(kind="text", title="A finding", text="Water returns to the tank.")
        network = dict(kind="map", title="The loop", nodes=[dict(name="Tank", detail="Storage", related=[])])
        options = ["One", "Two", "Three", "Four", "Five"]
        reply = answer(passage, network, passage, choices=options)
        reply["answer"]["files"] = [dict(path="notes.txt", content="Trial")]
        state = send(desk, "respond", reply=reply)
        original = digest(state["thread"])
        sections = inquiry_view(state)["sections"]
        self.assertEqual([s["kind"] for s in sections], ["lead", "text", "text", "files", "setup"])
        self.assertEqual([s["element"] for s in sections[:3]], [1, 0, 2])
        self.assertEqual(digest(state["thread"]), original)
        self.assertFalse(inquiry_view(send(desk, "view", layout=dict(page="path")))["sections"])
        past = inquiry_view(send(desk, "view", layout=dict(page="current", focus=0)))
        self.assertEqual(past["sections"][-1]["kind"], "review")
        self.assertEqual(past["thread"]["turns"][0]["answer"]["choices"], options)

    def test_long_inquiry_keeps_the_decision_path_across_sessions(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        desk = Inquiry(path)
        with closing(desk.db):
            send(desk, "turn", text="How much will the tank hold?")
            send(desk, "respond", reply=answer())
            self.assertEqual(desk.book["design"]["lenses"], [])
            lenses = ["balance", "heat", "diffusion", "advection", "phase", "delay", "feedback", "radiation"]
            design = DESIGN | dict(lenses=lenses, solvers=["interval", "z3"])
            send(desk, "configure", design=design)
            for i in range(40):
                send(desk, "turn", choice=i % 2, text=f"Trial {i}")
                send(desk, "respond", reply=answer())
            send(desk, "view", layout=dict(page="path", focus=1, status=False))
            self.assertEqual(desk.layout["focus"], 1)
            saved = send(desk, "finish")["thread"]
            with self.assertRaises(ValueError):
                send(desk, "turn", choice=0)
            send(desk, "new")
            send(desk, "turn", text="A different question")
            send(desk, "respond", reply=answer())

        desk = Inquiry(path)
        self.addCleanup(desk.db.close)
        self.assertEqual(len(desk.state()["library"]), 2)
        self.assertEqual(send(desk, "open", thread=saved["id"])["thread"], saved)
        self.assertEqual(len(saved["turns"]), 41)
        previous = None
        for turn in saved["turns"]:
            self.assertEqual(turn["previous"], previous)
            previous = digest({k: v for k, v in turn.items() if k != "id"})
            self.assertEqual(turn["id"], previous)
        self.assertEqual(saved["turns"][0]["design"]["lenses"], [])
        self.assertEqual(saved["turns"][-1]["design"], design)
        send(desk, "resume")
        send(desk, "turn", choice=0, text="Only on weekends")
        context = context_for(desk.book)
        self.assertNotIn(saved["title"], json.dumps(context))
        self.assertEqual(context["selected"], "Inflow")
        self.assertEqual(context["input"], "Only on weekends")
        self.assertEqual(context["design"], design)
        self.assertEqual([template["model"] for template in context["templates"]], lenses)
        self.assertEqual(context["research_state"]["focus"]["synthesis"], "Keep outflow fixed.")
        self.assertEqual(context["research_state"]["focus"]["selection"], "Duration")

    def test_unselected_lenses_and_solvers_never_reach_the_engine(self):
        for design in (DESIGN | dict(lenses=[]), DESIGN | dict(solvers=[])):
            with self.subTest(design=design), patch("milfoil.inquiry.agent.run") as run:
                desk = Inquiry()
                self.addCleanup(desk.db.close)
                send(desk, "turn", text="Does it fit?", design=design)
                before = desk.state()
                with self.assertRaises(ValueError):
                    send(desk, "respond", reply=checks())
                run.assert_not_called()
                self.assertEqual(desk.state(), before)

    def test_invalid_steps_do_not_modify_the_pending_turn(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="How much water?", design=DESIGN)
        before = desk.state()
        bad_map = dict(kind="map", title="Flow", nodes=[dict(name="A", detail="Rate", related=[1])])
        for change in (dict(action="turn", text="Another question"), dict(action="view", layout={"focus": 3}),
                       dict(action="respond", reply=answer(bad_map)),
                       dict(action="respond", reply=answer(PLOT, discussion=False))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                desk.update(dict(revision=before["revision"], **change))
            self.assertEqual(desk.state(), before)
        send(desk, "respond", reply=checks())
        with self.assertRaises(ValueError):
            send(desk, "respond", reply=answer(PLOT | dict(display="invented"), discussion=False))
        linked = dict(kind="map", title="Flow", nodes=[dict(name="Inflow", detail="Rate", related=[1]),
                                                        dict(name="Tank", detail="Volume", related=[])])
        send(desk, "respond", reply=answer(PLOT, linked, discussion=False))
        for selection in (dict(element=0, index=2, case="baseline"), dict(element=1, node=1)):
            state = send(desk, "view", layout=dict(inspect=selection))
            self.assertEqual(state["layout"]["inspect"], selection)
        for selection in (dict(element=0, index=9, case="baseline"), dict(element=1, node=2)):
            with self.assertRaises(ValueError):
                send(desk, "view", layout=dict(inspect=selection))
        self.assertEqual(send(desk, "view", layout=dict(page="path"))["layout"]["inspect"], {})
        with self.assertRaises(ValueError):
            send(desk, "turn", choice=2)

    def test_generated_journal_is_required_but_legacy_turns_stay_intact(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="How does the volume change?")
        legacy = answer(choices=ACTIONS)
        note = legacy["answer"].pop("journal")
        with self.assertRaisesRegex(ValueError, "journal"):
            parse_reply(legacy, {})
        send(desk, "respond", reply=legacy)
        self.assertNotIn("journal", desk.book["turns"][0]["answer"])
        send(desk, "turn", choice=0)
        self.assertNotIn("prior_journal", context_for(desk.book))
        for field in ("principle", "remark"):
            reply = answer()
            reply["answer"]["journal"][field] = " "
            with self.assertRaisesRegex(ValueError, "journal"):
                send(desk, "respond", reply=reply)
        send(desk, "view", layout=dict(page="journal"))
        state = inquiry_view(send(desk, "respond", reply=answer()))
        self.assertEqual(state["layout"]["page"], "journal")
        self.assertEqual(state["sections"], [])
        self.assertEqual(state["thread"]["turns"][1]["answer"]["journal"], note)
        send(desk, "turn", choice=1)
        self.assertNotIn(note["remark"], json.dumps(context_for(desk.book)))

    def test_only_generated_answers_require_four_distinct_actions(self):
        for choices in (ACTIONS[:3], [*ACTIONS, "Drain the tank"], [*ACTIONS[:3], " "],
                        [*ACTIONS[:3], " RAISE   inflow "], [*ACTIONS[:3], "D) Drain the tank"],
                        [*ACTIONS[:3], "x" * 65]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                parse_reply(answer(choices=choices), {})
            self.assertEqual(Reply.model_validate(answer(choices=choices)).answer.choices, choices)
        raw = answer(choices=ACTIONS)
        raw["answer"]["question"] = " "
        with self.assertRaises(ValueError):
            parse_reply(raw, {})

    def test_automatic_codex_retry_interprets_the_existing_receipt(self):
        prompts = []

        def fake_cli(command, prompt, *args, **kwargs):
            self.assertEqual(command[command.index("--model") + 1], "gpt-6.3-astra")
            self.assertIn('model_reasoning_effort="ultra"', command)
            self.assertNotIn("multi_agent", command)
            prompts.append(prompt)
            if len(prompts) == 2:
                return 1
            reply = checks() if len(prompts) == 1 else answer(choices=ACTIONS, discussion=False)
            if reply["answer"]:
                reply["answer"]["derivations"] = []
            if len(prompts) == 3:
                reply["answer"]["choices"].pop()
            Path(command[command.index("--output-last-message") + 1]).write_text(json.dumps(reply))
            return 0

        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        self.assertEqual(desk.state()["agent"], "GPT-6.3 Astra · Ultra")
        with patch("milfoil.inquiry.run_codex", side_effect=fake_cli):
            send(desk, "turn", text="Can inflow exceed 3.5 L/s?", design=DESIGN)
            paused = wait_for_answer(desk)
            self.assertEqual(paused["phase"], "interrupted")
            check, = paused["turns"][0]["checks"]
            self.assertEqual(check["receipt_id"], digest([check["request"], check["response"]]))
            receipt = check["response"]["result"]
            self.assertEqual(receipt["result"]["surfaces"]["baseline"]["hits"], 7)
            send(desk, "retry")
            book = wait_for_answer(desk)
            self.assertEqual(book["phase"], "ready", book["error"])
        turn, = book["turns"]
        self.assertEqual(turn["checks"], [check])
        self.assertEqual(turn["answer"]["elements"][0]["display"], "volume")
        self.assertEqual(turn["answer"]["choices"], ACTIONS)
        self.assertEqual(len(prompts), 4)
        self.assertIn(receipt["run_id"], prompts[2])
        self.assertIn(receipt["run_id"], prompts[3])
        self.assertIn("four distinct actions", json.loads(prompts[3].splitlines()[-1])["correction"])
        attempts = [e for e in desk.events.read() if e["status"] in ("turn", "retry")]
        self.assertEqual([e["route"] for e in attempts], ["local", "local"])
        self.assertNotEqual(attempts[0]["attempt"], attempts[1]["attempt"])

    def test_motion_is_data_and_the_playhead_is_shared(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Show the motion")
        mark = dict(pen=5, x=50, y=70, dx=350, dy=0, path="M0 0h50", label="Position")
        drawing = dict(kind="drawing", title="Travel", description="Illustration", marks=[mark])
        for bad in (dict(path="<script>"), dict(dx=800), dict(pen=9)):
            with self.assertRaises(ValueError):
                send(desk, "respond", reply=answer(drawing | dict(marks=[mark | bad])))
        turn, = send(desk, "respond", reply=answer(drawing))["thread"]["turns"]
        selection = dict(element=0, progress=50)
        state = send(desk, "view", layout=dict(inspect=selection))
        self.assertEqual(state["layout"]["inspect"], selection)
        self.assertEqual(state["thread"]["turns"], [turn])
        with self.assertRaises(ValueError):
            send(desk, "view", layout=dict(inspect=selection | dict(progress=101)))
        send(desk, "turn", text="What happens here?")
        self.assertEqual(context_for(desk.book)["inspected"], dict(title="Travel", element=0, progress=50))

    def test_waiting_turn_can_be_reopened_and_retried_under_codex(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        attached = Inquiry(path)
        with closing(attached.db):
            saved = send(attached, "turn", text="How much will the tank hold?")["thread"]
        respond = Mock(return_value=Reply.model_validate(answer(choices=ACTIONS)))
        desk = Inquiry(path, responder=respond)
        self.addCleanup(desk.db.close)
        self.assertEqual(desk.book["phase"], "interrupted")
        send(desk, "new")
        self.assertEqual(send(desk, "open", thread=saved["id"])["thread"]["phase"], "interrupted")
        respond.assert_not_called()
        send(desk, "retry")
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        turn, = book["turns"]
        self.assertEqual(turn["input"], saved["title"])
        respond.assert_called_once()

    def test_http_shared_revision_and_export(self):
        server = self.enterContext(serve(0))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(path=API + "/inquiry", data=None, status=200, **headers):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                if data is None:
                    conn.request("GET", path, headers=headers)
                else:
                    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
                response = conn.getresponse()
                body = response.read()
                self.assertEqual(response.status, status, body[:400])
                return json.loads(body) if body else None

        self.assertIn("inquiry", request(API + "/schema"))
        self.assertIn("balance", request(API + "/inquiry/catalog")["lenses"])
        self.assertFalse(request(API + "/inquiry/research-state")["continue_research"])
        request(API + "/inquiry/contribution", status=400)
        initial = request()
        self.assertFalse(initial["layout"]["left"] or initial["layout"]["right"])
        revision = initial["revision"]
        request(status=304, **{"If-None-Match": f'"{revision}"'})
        ask = dict(action="turn", revision=revision, text="Can the tank exceed 19 L?", design=DESIGN)
        waiting = request(data=ask)
        self.assertEqual(waiting["sections"], [])
        request(data=ask, status=409)
        self.assertEqual(request()["thread"]["phase"], "waiting")
        checked = request(data=dict(action="respond", revision=waiting["revision"], reply=checks()))
        ready = request(data=dict(action="respond", revision=checked["revision"], reply=answer(PLOT, discussion=False)))
        self.assertEqual(ready["thread"]["phase"], "ready")
        self.assertEqual(ready["drawings"]["0"]["figure"]["y"], "volume")
        self.assertEqual([s["kind"] for s in ready["sections"]], ["lead", "evidence", "setup"])
        self.assertEqual(ready["sections"][0]["element"], 0)
        self.assertEqual(request()["drawings"], ready["drawings"])
        state = request(API + "/inquiry/research-state")
        self.assertTrue(state["continue_research"])
        self.assertEqual(state["research_state"]["claims"], request(API + "/inquiry/contribution")["claims"])
        self.assertEqual(request(API + "/inquiry/export"), ready["thread"])
        events = request(API + "/inquiry/events")["events"]
        self.assertEqual(events[0]["route"], "attached")
        self.assertEqual(events[-1]["receipt_ids"], ready["execution"][0]["receipt_ids"])
