"""Researcher decisions, evidence and recovery through the shared inquiry contract."""

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from formalgen.phenomena import model
from milfoil import looking, presentation
from milfoil.activity import Cancelled
from milfoil.inquiry import Inquiry, Reply, _calculate, _design, codex_turn, context_for, parse_reply
from milfoil.manifest import digest
from milfoil.resolvent import record_for
from milfoil.workbench import API, experiments, inquiry_view, serve


DESIGN = dict(lenses=["balance"], solvers=["interval"], rubric="At most 19 L")
PLOT = dict(kind="plot", title="Volume after four seconds", check=0, display="volume")
ACTIONS = ["Raise inflow", "Lower outflow", "Extend the run", "Change initial volume"]


DISCUSSION = dict(kind="discussion", reason="Review the existing setup.")
# Two lenses in one run. What the tank holds is what the heater has to warm.
JOINED = dict(version="milfoil/experiment/v1", kind="simulation", model="balance", question="How warm is the tank after an hour?",
              fixed={"initial": 12, "outflow": 2, "duration": 4, "capacity": 20, "water.initial_K": 290, "water.bath_K": 330,
                     "water.G": 20, "water.power_W": 0, "water.time_s": 3600},
              controls=dict(inflow=["2", "3", "4"]), displays=["water.temperature_K"],
              steps=[dict(name="water", model="heat", links=dict(C=dict(
                  output="volume", times=4186, plus=0, whole=False, reason="Each litre takes 4186 J to warm by one kelvin.")))])
# Shared by the local and hosted CLI fixtures.
RPC = r'''
def emit(**data):
    print(json.dumps(data), flush=True)

def start():
    assert args[:3] == ["app-server", "--listen", "stdio://"]
    assert json.loads(input())["method"] == "initialize"
    emit(id=1, result={})
    assert json.loads(input())["method"] == "initialized"
    thread = json.loads(input())
    assert thread["method"] == "thread/start"
    prefs = thread["params"]
    assert prefs["ephemeral"] and prefs["approvalPolicy"] == "never" and prefs["sandbox"] == "read-only"
    effort = next(json.loads(v.partition("=")[2]) for v in args if v.startswith("model_reasoning_effort="))
    emit(id=thread["id"], result=dict(thread=dict(id="thread"), model=prefs["model"], reasoningEffort=effort,
                                      sandbox=dict(type="readOnly"), approvalPolicy="never"))
    turn = json.loads(input())
    assert turn["method"] == "turn/start"
    data = turn["params"]
    assert data["threadId"] == "thread" and data["model"] == prefs["model"] and data["effort"] == effort
    emit(id=turn["id"], result=dict(turn=dict(id="turn", status="inProgress")))
    return data["model"], data["input"][0]["text"], data["outputSchema"]

def event(method, **params):
    emit(method=method, params=dict(threadId="thread", turnId="turn", **params))

def finish(reply):
    event("item/completed", item=dict(type="agentMessage", phase="final_answer", text=json.dumps(reply)))
    event("thread/status/changed", status=dict(type="idle"))
    event("turn/completed", turn=dict(id="turn", status="completed"))
    sys.stdin.read()
'''

CODEX = RPC + r'''
import fcntl, json, os, signal, sys, time
from pathlib import Path

args = sys.argv[1:]
home = Path(sys.argv[0]).parent
assert not (Path(os.environ["CODEX_HOME"]) / "config.toml").exists()
if args == ["--version"]:
    print("codex-cli 0.177.4")
    sys.exit(0)
if args == ["login", "status"]:
    print("Logged in using ChatGPT")
    sys.exit(0)
model, prompt, schema = start()
with open(home / "calls.jsonl", "a") as log:
    print(json.dumps(dict(args=args, model=model, prompt=prompt, schema=schema)), file=log)
step = json.loads((home / "plan.json").read_text())[len((home / "calls.jsonl").read_text().splitlines()) - 1]
if step.get("orphan"):
    # A child that ignores SIGTERM shares this lock until the whole session stops.
    lock = open(home / "orphan", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not os.fork():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(30)
        os._exit(0)
for _ in range(step.get("events", 0)):
    event("item/started", item=dict(type="reasoning"))
    time.sleep(step.get("pause", 0))
for delta in step.get("writing", []):
    event("item/agentMessage/delta", itemId="answer", delta=delta)
time.sleep(step.get("silent", 0))
if "exit" in step:
    print(step.get("stderr", "Codex failed"), file=sys.stderr)
    sys.exit(step["exit"])
if step.get("error"):
    event("thread/status/changed", status=dict(type="systemError"))
    event("error", willRetry=step.get("retry", False), error=dict(message="HTTP 429 Secret"))
for state in step.get("probes", []):
    probe = json.loads(input())
    assert probe["method"] == "thread/read" and probe["params"] == dict(threadId="thread", includeTurns=False)
    if state:
        emit(id=probe["id"], result=dict(thread=dict(id="thread", status=dict(type=state))))
if step.get("close"):
    sys.stdout.close()
    os.close(1)
    time.sleep(30)
finish(step["reply"])
'''


def fake_codex(test, *plan):
    """Answer automatic turns with the scripted CLI instead of the researcher's Codex sign-in."""
    home = Path(test.enterContext(TemporaryDirectory()))
    (home / "plan.json").write_text(json.dumps(plan))
    codex = home / "codex"
    codex.write_text(f"#!{sys.executable}\n{CODEX}")
    codex.chmod(0o700)
    # The solvers run in this process, and PyTensor keeps compiled code under the first home it sees, so it keeps its own.
    test.enterContext(patch.dict(os.environ, HOME=str(home), CODEX_HOME=str(home / ".codex"), MILFOIL_CODEX=str(codex),
                                 PYTENSOR_FLAGS=os.environ.get("PYTENSOR_FLAGS",
                                                               f"base_compiledir={Path.home() / '.pytensor'}")))
    return home


def codex_calls(home):
    return [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]


def assert_session_stopped(test, home):
    import fcntl

    deadline = monotonic() + 2
    with (home / "orphan").open() as lock:
        while True:
            try:
                return fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if monotonic() > deadline:
                    test.fail("A Codex child outlived its session")
                sleep(.01)


def reading(lens, check, display, quantities):
    """What an agent writes for one lens. The quantities keep their own names and units, given as a dict."""
    return dict(lens=lens, check=check, display=display, blind="It cannot see what nobody measured.",
                stands=[dict(quantity=key, means=presentation.label(key), unit=unit[:24]) for key, unit in quantities.items()],
                sees=f"When we look at this topic through {lens}, what we see is that {presentation.label(display)} follows "
                     "what goes in and what comes out.")


# The one reading a turn about the tank owes.
TANK = reading("balance", 0, "volume", dict(inflow="L/s", outflow="L/s", initial="L", duration="s", capacity="L", volume="L"))


def readings(turn):
    """Every reading a turn owes, from its own runs, for tests about something else."""
    alone, together = {}, None
    due = _design(turn)["lenses"]
    for check, lenses, receipt in looking.runs(turn["checks"]):
        plan = receipt["plan"]
        display = next(iter(plan["displays"]))
        if len(lenses) == 1:
            alone.setdefault(lenses[0], reading(lenses[0], check, display, plan["inputs"] | model(lenses[0]).SPEC["outputs"]))
        elif set(due) <= set(lenses):
            together = dict(check=check, display=display, sees="When we look through all of them at once, what we see is that "
                                                               "each one sets the limits of the next.")
    return dict(through=[alone[lens] for lens in due if lens in alone], together=together)


def without_lenses():
    """Let a turn answer without looking, as any could before every lens had to run. Saved inquiries hold such turns.

    For tests about something else: a saved thread, the provider's process, the page."""
    return patch.multiple("milfoil.looking", require=Mock(), cover=Mock(), account=Mock())


def answer(*elements, choices=("Inflow", "Duration"), discussion=True):
    return dict(checks=[], no_run=DISCUSSION if discussion else None, answer=dict(
        title="Tank capacity", insight="Check the upper inflow.", elements=list(elements),
        **({} if discussion else {"derivations": []}),
        proposal=DESIGN, question="What should we vary?", choices=list(choices),
        reasons=[f"It shows what {choice.strip().lower() or 'this'} changes." for choice in choices],
        context="Keep outflow fixed.", journal=dict(
            principle="Conservation of volume", remark="With constant flows, V(t) = V₀ + (inflow − outflow)t.")))


def automatic(*elements, discussion=True):
    """A native reply: four actions and disclosed derivations."""
    reply = answer(*elements, choices=ACTIONS, discussion=discussion)
    reply["answer"].update(derivations=[], through=[] if discussion else [TANK], together=None)
    return reply


# What the tank's run found, with what its interval claim found, as every answer says of its chosen solvers.
TANK_FOUND = dict(check=0, reading=None, statement="The tank passes 19 L once inflow exceeds 3.75 L/s. Interval "
                                                   "encloses the final volume in 16 to 20 L over inflows of 3 to 4 L/s.")


def tank(*elements):
    """A native answer about the tank's run."""
    reply = automatic(*elements, discussion=False)
    reply["answer"]["findings"] = [TANK_FOUND]
    return reply


def prepare(design):
    return dict(checks=[], answer=None, prepare=dict(**design, basis="Compare outcomes under the stated inputs."))


def checks():
    request = dict(version="milfoil/v1", operation="experiment", action="run",
                   document=experiments()["Tank capacity"])
    return dict(checks=[dict(purpose="Test the limit", request_json=json.dumps(request))], answer=None)


def look(desk):
    """Look at the open turn through one lens, as its answer requires."""
    send(desk, "respond", reply=prepare(DESIGN))
    send(desk, "respond", reply=checks())


def found(desk, reply):
    """An answer that says nothing of its findings, on a turn that chose solvers, with one for each run in the words of
    its own record, for tests about something else. An answer says what every chosen solver found."""
    turn = desk.book["turns"][-1]
    runs = [index for index, check in enumerate(turn["checks"])
            if check["response"]["ok"] and check["request"]["operation"] in ("experiment", "evaluate")]
    if not isinstance(reply, dict) or not reply.get("answer") or "findings" in reply["answer"] or not runs \
            or not _design(turn)["solvers"]:
        return reply
    return reply | dict(answer=reply["answer"] | dict(findings=[dict(reading=None, check=index, statement=record_for(
        turn["checks"][index], turn.get("replayed"))["claim"]["statement"][:1024]) for index in runs]))


def send(desk, action, **data):
    """An answer that says nothing of the lenses gets the readings of its turn's own runs, and one that says nothing of
    its findings gets them from its records."""
    reply = data.get("reply")
    if isinstance(reply, dict) and reply.get("answer") and "through" not in reply["answer"]:
        reply = reply | dict(answer=reply["answer"] | readings(desk.book["turns"][-1]))
    if reply is not None:
        data["reply"] = found(desk, reply)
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
    def test_desktop_and_hosted_turns_make_the_same_correction(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from milfoil import chat
        from milfoil.hosted import Workspace, Shares

        bad = tank()
        del bad["answer"]["elements"]
        turn = (prepare(DESIGN), checks(), bad, tank())
        home = fake_codex(self, *[dict(reply=r) for r in turn * 3])
        self.enterContext(patch.dict(os.environ, PATH=str(home) + os.pathsep + os.environ["PATH"]))
        cli = home / ".codex"
        cli.mkdir()
        (cli / "auth.json").write_text("private")
        (cli / "config.toml").write_text("never import")
        server = self.enterContext(serve(0, responder=codex_turn))
        Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True).start()
        self.addCleanup(server.shutdown)

        def settings(body=None):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as client:
                client.request("POST" if body else "GET", API + "/settings",
                               json.dumps(body) if body else None, {"Content-Type": "application/json"})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                return json.load(response)

        before = settings()
        self.assertTrue(before["accounts"]["codex"]["external"])
        change = dict(model="gpt-6.2-sol", effort="high", instructions="Use SI", language="French")
        saved = settings(dict(revision=before["revision"], action="save", changes=change))
        shares = Shares(home)
        self.addCleanup(shares.db.close)
        hosted = Workspace(home / "123", shares)
        self.addCleanup(hosted.inquiry.db.close)
        self.addCleanup(hosted.repositories.close)
        self.assertFalse(hosted.settings()["accounts"]["codex"].get("external"))
        hosted.apply(dict(revision=hosted.revision, action="save", changes=change))
        for desk in (server.inquiry, hosted.inquiry):
            self.assertEqual(desk.agent_label, saved["agent"])
            send(desk, "turn", text="Question")
            self.assertEqual(wait_for_answer(desk)["phase"], "ready")
        with patch("sys.stdin", StringIO("Question")), redirect_stdout(StringIO()) as out:
            chat.main(["--thread", "parity"])
        self.assertEqual(json.loads(out.getvalue())["title"], bad["answer"]["title"])
        calls = codex_calls(home)
        self.assertEqual(len(calls), 12)
        contexts = [json.loads(call["prompt"].splitlines()[-1]) for call in calls]
        for call, context in zip(calls, contexts):
            self.assertEqual(call["model"], change["model"])
            self.assertIn('model_reasoning_effort="high"', call["args"])
            self.assertEqual(context["researcher_preferences"], dict(language="French", instructions="Use SI"))
        corrections = [context["correction"] for context in contexts if "correction" in context]
        self.assertEqual((len(corrections), len(set(corrections))), (3, 1))
        self.assertEqual((cli / "auth.json").read_text(), "private")

    def test_sections_preserve_element_indices_and_old_decisions(self):
        self.enterContext(without_lenses())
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
        self.enterContext(without_lenses())
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        desk = Inquiry(path)
        with closing(desk.db):
            send(desk, "turn", text="How much will the tank hold?")
            send(desk, "respond", reply=answer())
            self.assertEqual(desk.book["design"]["lenses"], [])
            lenses = ["balance", "heat", "diffusion", "advection", "phase", "delay"]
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
        self.enterContext(without_lenses())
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
        short = tank()
        short["answer"]["choices"].pop()
        home = fake_codex(self, dict(reply=checks()), dict(exit=1, stderr="Not logged in"),
                          dict(reply=short), dict(reply=tank()))
        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        self.assertEqual(desk.state()["agent"], "GPT-6.3 Astra · Ultra")
        send(desk, "turn", text="Can inflow exceed 3.5 L/s?", design=DESIGN)
        paused = wait_for_answer(desk)
        self.assertEqual((paused["phase"], paused["error"]), ("interrupted", "Sign in again in Settings and retry."))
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
        calls = codex_calls(home)
        for call in calls:
            args = call["args"]
            self.assertEqual(call["model"], "gpt-6.3-astra")
            self.assertIn('model_reasoning_effort="ultra"', args)
            self.assertNotIn("multi_agent", args)
        prompts = [call["prompt"] for call in calls]
        self.assertEqual(len(prompts), 4)
        self.assertIn(receipt["run_id"], prompts[2])
        self.assertIn(receipt["run_id"], prompts[3])
        self.assertIn("four distinct short choices", json.loads(prompts[3].splitlines()[-1])["correction"])
        attempts = [e for e in desk.events.read() if e["status"] in ("turn", "retry")]
        self.assertEqual([e["route"] for e in attempts], ["local", "local"])
        self.assertNotEqual(attempts[0]["attempt"], attempts[1]["attempt"])
        failure, = [e for e in desk.events.read() if e["status"] == "provider_error"]
        self.assertEqual((failure["reason"], failure["exit_code"]), ("authentication", 1))

    def test_unfinished_writing_recovers_from_saved_checks_without_repeating_work(self):
        writing = dict(writing=["Private fragment"] * 400, orphan=True, silent=1, exit=1)
        home = fake_codex(self, dict(reply=checks()), writing, dict(reply=tank()))
        desk = Inquiry(responder=codex_turn, monitored=True)
        self.addCleanup(desk.db.close)
        with patch("milfoil.codex_session.monotonic", side_effect=range(1000)):
            send(desk, "turn", text="Which inflow?", design=DESIGN)
            book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        assert_session_stopped(self, home)
        check, = book["turns"][0]["checks"]
        first, stalled, recovery = [json.loads(c["prompt"].splitlines()[-1]) for c in codex_calls(home)]
        self.assertFalse(first["checks"])
        self.assertEqual(stalled["checks"], recovery["checks"])
        self.assertEqual(recovery["checks"][0]["receipt_id"], check["receipt_id"])
        self.assertIn("concise", recovery["correction"])
        self.assertIsNone(recovery["rejected_reply"])
        events = desk.events.read()
        warning, = [e for e in events if e["status"] == "provider_warning"]
        self.assertEqual(warning["reason"], "unfinished_answer")
        self.assertEqual(warning["writing_seconds"], 180)
        self.assertEqual(sum(e["status"] == "executed" for e in events), 1)
        self.assertEqual(sum(e["status"] == "replayed" for e in events), 1)
        self.assertNotIn("Private fragment", json.dumps([events, recovery, book]))

    def test_writing_recovery_is_bounded_even_when_the_connection_stays_active(self):
        writing = dict(writing=[" "] * 200, reply=automatic(discussion=False))
        home = fake_codex(self, dict(reply=checks()), writing, writing, writing)
        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        with patch("milfoil.codex_session.monotonic", side_effect=range(1000)):
            send(desk, "turn", text="Which inflow?", design=DESIGN)
            book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "interrupted")
        self.assertIn("without finishing", book["error"])
        self.assertEqual(len(codex_calls(home)), 4)
        self.assertTrue(book["turns"][0]["replayed"])
        self.assertIsNone(book["turns"][0]["answer"])

    def test_only_active_answer_writing_counts_toward_recovery(self):
        from milfoil.codex_session import CodexSession
        from milfoil.turn_stream import TurnStream

        stream = TurnStream("model", "high", None, interpreting=True)
        session = CodexSession(stream, "", {})
        session.thread, session.turn = "thread", "turn"

        def emit(method, **params):
            session.event(dict(method=method, params=dict(threadId="thread", turnId="turn", **params)))

        def write(n, text="word"):
            for _ in range(n):
                emit("item/agentMessage/delta", itemId="answer", delta=text)

        with patch("milfoil.codex_session.monotonic", side_effect=[*range(90), *range(1500, 1700)]):
            write(90)
            write(90)  # A long quiet interval between active stretches costs nothing.
            emit("item/reasoning/textDelta")
            write(2)
            with self.assertRaisesRegex(ValueError, "without finishing"):
                write(1)
        with patch("milfoil.codex_session.monotonic", side_effect=range(1000)):
            emit("item/started", item=dict(type="agentMessage", phase="commentary"))
            write(220)
            emit("item/started", item=dict(type="agentMessage", phase="final_answer"))
            write(1, '{"answer":{"fi')
            write(1, 'les": [ {')
            write(220)
            stream.interpreting = False
            emit("item/started", item=dict(type="agentMessage", phase="final_answer"))
            write(220)

    def test_local_codex_reports_progress_and_cancel_stops_its_whole_session(self):
        self.enterContext(without_lenses())
        home = fake_codex(self, dict(events=2, silent=30, orphan=True), dict(reply=automatic()))
        database = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        server = self.enterContext(serve(0, database=database, responder=codex_turn))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(path=API + "/inquiry", data=None, status=200):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                if data is None:
                    conn.request("GET", path)
                else:
                    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
                response = conn.getresponse()
                body = response.read()
                self.assertEqual(response.status, status, body[:400])
                return json.loads(body)

        self.assertIsNone(request()["progress"])
        request(data=dict(action="turn", revision=request()["revision"], text="Private test question"))
        deadline = monotonic() + 5
        while (live := request(API + "/inquiry/progress"))["progress"]["status"] != "reasoning":
            self.assertLess(monotonic(), deadline)
            sleep(.01)
        self.assertEqual(live["progress"].keys(), {"status", "elapsed", "idle", "attempt", "cancelling", "steps", "worker"})
        self.assertEqual(live["progress"]["worker"]["state"], "active")
        # The notebook times each step of this attempt from these, so they carry no content.
        steps = live["progress"]["steps"]
        self.assertEqual([s["status"] for s in steps], ["turn", "connecting", "starting", "working", "reasoning"])
        self.assertTrue(all(s.keys() == {"status", "elapsed"} for s in steps))
        self.assertEqual(request()["progress"]["attempt"], live["progress"]["attempt"])
        # Another desk on this database must not close the attempt still running here.
        with serve(0, database=database, responder=codex_turn) as other:
            self.assertEqual(other.inquiry.events.read()[-1]["status"], "reasoning")
        start = monotonic()
        request(data=dict(action="cancel", revision=live["revision"]))
        stopped = wait_for_answer(server.inquiry)
        self.assertLess(monotonic() - start, 3)
        self.assertEqual((stopped["phase"], stopped["error"]), ("interrupted", str(Cancelled())))
        self.assertIsNone(stopped["turns"][-1]["answer"])
        assert_session_stopped(self, home)
        self.assertIsNone(request(API + "/inquiry/progress")["progress"])
        request(data=dict(action="retry", revision=request()["revision"]))
        self.assertEqual(wait_for_answer(server.inquiry)["phase"], "ready")
        events = request(API + "/inquiry/events")["events"]
        self.assertEqual([e["status"] for e in events], [
            "turn", "connecting", "starting", "working", "reasoning", "cancelling", "cancelled", "retry",
            "connecting", "starting", "working", "writing", "received", "provider_complete", "validating", "ready"])
        self.assertEqual({(e["route"], e["model"], e["effort"]) for e in events}, {("local", "gpt-6.3-astra", "ultra")})
        self.assertEqual(events[0]["attempt"], live["progress"]["attempt"])
        self.assertNotIn("Private test question", json.dumps(events))

    def test_step_times_skip_samples_of_a_continuing_status(self):
        import sqlite3
        from threading import RLock
        from milfoil.activity import Activity, EventLog

        log = EventLog(sqlite3.connect(":memory:"), RLock())
        clock = iter(range(0, 1000, 31))
        with patch("milfoil.activity.monotonic", lambda: next(clock)):
            activity = Activity(log, dict(id="thread", turns=[{}]), dict(route="automatic"), "turn")
            for _ in range(3):
                activity.report("reasoning")
            activity.report("checking", index=1, count=2, request_id="sha256:private")
            steps = activity.snapshot()["steps"]
        self.assertEqual([e["status"] for e in log.read()], ["turn", "reasoning", "reasoning", "reasoning", "checking"])
        self.assertEqual(steps, [dict(status="turn", elapsed=31), dict(status="reasoning", elapsed=62),
                                 dict(status="checking", elapsed=155, index=1, count=2)])

    def test_this_desk_lists_its_experiments_while_they_run_and_never_logs_them(self):
        fake_codex(self, dict(reply=checks()), dict(events=4, pause=.2, reply=tank(PLOT)))
        desk = Inquiry(responder=codex_turn, monitored=True)
        self.addCleanup(desk.db.close)
        running = []

        def watch(check, request, activity, index):
            running.append(activity.snapshot())
            return _calculate(check, request, activity, index)

        with patch("milfoil.inquiry._calculate", watch):
            send(desk, "turn", text="Private test question", design=DESIGN)
            deadline = monotonic() + 5
            while not any(s["status"] == "checks_saved" for s in (desk.progress()["progress"] or {}).get("steps", [])):
                self.assertLess(monotonic(), deadline)
                sleep(.01)
            saved = desk.progress()["progress"]
            self.assertEqual(wait_for_answer(desk)["phase"], "ready")
        live, = running
        self.assertEqual(live["batch"], ["Test the limit"])
        self.assertEqual({k: v for k, v in live["steps"][-1].items() if k != "elapsed"},
                         dict(status="checking", index=1, count=1))
        self.assertNotIn("batch", saved)
        statuses = [s["status"] for s in saved["steps"]]
        self.assertEqual(statuses[statuses.index("checking"):statuses.index("checks_saved") + 1],
                         ["checking", "executed", "replaying", "replayed", "checks_saved"])
        self.assertTrue(all(s.keys() <= {"status", "elapsed", "index", "count", "failed", "complete"}
                            for s in saved["steps"]))
        self.assertNotIn("Test the limit", json.dumps(desk.events.read()))

    def test_silent_active_turn_and_missed_probe_keep_running_until_confirmed_stall(self):
        self.enterContext(without_lenses())
        home = fake_codex(self, dict(probes=["active", "idle", None, "idle", "active", "active", "active"],
                                     reply=automatic()), dict(probes=["idle", "idle"], orphan=True))
        desk = Inquiry(responder=codex_turn, monitored=True)
        self.addCleanup(desk.db.close)
        # Move the observation clock through a twenty-minute model silence.
        with patch("milfoil.turn_stream._HEARTBEAT", .1), patch("milfoil.activity.monotonic", lambda: monotonic()*1200):
            send(desk, "turn", text="Keep reasoning")
            book = wait_for_answer(desk)
            self.assertEqual(book["phase"], "ready", book["error"])
            beats = [e for e in desk.events.read() if e["status"] == "heartbeat"]
            self.assertIn("unconfirmed", {e["worker"]["state"] for e in beats})
            self.assertGreaterEqual(beats[-1]["idle"], 1200)
            self.assertEqual(beats[-1]["worker"]["state"], "active")
            send(desk, "turn", choice=0)
            stopped = wait_for_answer(desk)
        self.assertEqual(stopped["phase"], "interrupted")
        assert_session_stopped(self, home)
        failure, = [e for e in desk.events.read() if e["status"] == "provider_error"]
        self.assertEqual(failure["reason"], "stalled")
        self.assertIsNone(desk.progress()["progress"])

    def test_codex_recovers_from_retryable_errors_and_stops_on_exit_or_broken_connection(self):
        home = fake_codex(self, dict(error=True, retry=True, probes=["systemError", "active"], reply=automatic()),
                          dict(error=True), dict(exit=0, orphan=True), dict(close=True))
        with patch("milfoil.turn_stream._HEARTBEAT", .1):
            self.assertTrue(codex_turn({}).answer)
        with self.assertRaisesRegex(RuntimeError, "usage limit"):
            codex_turn({})
        start = monotonic()
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "connection"):
                codex_turn({})
        assert_session_stopped(self, home)
        self.assertLess(monotonic()-start, 5)

    def test_desktop_progress_observes_only_its_own_turn_without_retrying(self):
        self.enterContext(without_lenses())
        from contextlib import redirect_stdout
        from io import StringIO
        from milfoil import chat

        database = Path(self.enterContext(TemporaryDirectory())) / "chats.sqlite"
        def watch(name):
            with patch.object(chat, "chat_database", return_value=database), redirect_stdout(StringIO()) as out:
                chat.main(["--thread", name, "--progress"])
            return json.loads(out.getvalue())

        self.assertIsNone(watch("first"))
        self.assertFalse(database.exists())
        desk = Inquiry(database, responder=codex_turn, thread_id=digest("first")[7:31])
        self.addCleanup(desk.db.close)
        home = fake_codex(self, dict(probes=["active"] * 4, reply=automatic()))
        with patch("milfoil.turn_stream._HEARTBEAT", .1):
            thread = Thread(target=send, args=(desk, "turn"), kwargs=dict(text="Do not log this"))
            thread.start()
            deadline = monotonic() + 5
            while not (progress := watch("first")) or progress.get("worker", {}).get("state") != "active":
                self.assertLess(monotonic(), deadline)
                sleep(.02)
            self.assertEqual((progress["status"], progress["worker"]["state"]), ("working", "active"))
            self.assertIsNone(watch("second"))
            self.assertNotIn("Do not log this", json.dumps(progress))
            thread.join(5)
        self.assertEqual(watch("first")["status"], "ready")
        self.assertEqual(len(codex_calls(home)), 1)

    def test_local_codex_failures_say_what_to_do(self):
        home = fake_codex(self)
        with (patch.dict(os.environ, MILFOIL_CODEX=str(home / "missing")),
              self.assertRaisesRegex(RuntimeError, "Codex CLI is unavailable")):
            codex_turn({})

    def test_motion_is_data_and_the_playhead_is_shared(self):
        self.enterContext(without_lenses())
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

    def test_delete_removes_an_inquiry_and_its_history_but_never_its_forks(self):
        self.enterContext(without_lenses())
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        desk = Inquiry(path)
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="How full is the tank?")
        send(desk, "respond", reply=answer())
        source = desk.book["id"]
        fork = send(desk, "fork", layout={"focus": 0})["thread"]["id"]
        send(desk, "open", thread=source)
        send(desk, "turn", text="And after an hour?")
        with self.assertRaisesRegex(ValueError, "Wait for the current turn"):
            send(desk, "delete", thread=fork)
        send(desk, "respond", reply=answer())
        rows = {"inquiries": "id", "events": "json_extract(body, '$.thread')", "claim_views": "thread"}

        def stored(key):
            return {table: desk.db.execute(f"SELECT count(*) FROM {table} WHERE {column}=?", (key,)).fetchone()[0]
                    for table, column in rows.items()}

        self.assertTrue(all(stored(source).values()))
        state = send(desk, "delete", thread=source)
        # The open inquiry gives way to a new one. The library stays open where the delete began.
        self.assertEqual((state["thread"]["phase"], state["layout"]["page"]), ("empty", "current"))
        self.assertEqual([(e["id"], e["origin"]["thread"]) for e in state["library"]], [(fork, source)])
        self.assertFalse(any(stored(source).values()))
        self.assertTrue(stored(fork)["claim_views"])
        self.assertEqual(desk.db.execute("SELECT id FROM deleted").fetchall(), [(source,)])
        with self.assertRaisesRegex(ValueError, "Unknown inquiry"):
            send(desk, "delete", thread=source)
        send(desk, "open", thread=fork)
        self.assertEqual(len(desk.book["turns"]), 1)
        restarted = Inquiry(path)
        self.enterContext(closing(restarted.db))
        self.assertEqual([e["id"] for e in restarted.state()["library"]], [fork])
        bound = Inquiry(path, thread_id=fork)
        self.enterContext(closing(bound.db))
        with self.assertRaisesRegex(ValueError, "bound to a single thread"):
            send(bound, "delete", thread=fork)
        send(desk, "new")
        state = send(desk, "delete", thread=fork)
        self.assertEqual((state["library"], state["thread"]["id"]), ([], desk.book["id"]))

    def test_waiting_turn_can_be_reopened_and_retried_under_codex(self):
        self.enterContext(without_lenses())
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

    def test_an_interrupted_question_can_be_asked_again_in_other_words(self):
        self.enterContext(without_lenses())
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        attached = Inquiry(path)
        with closing(attached.db):
            send(attached, "turn", text="How much will the tnak hold?")
        done = Reply.model_validate(answer(choices=ACTIONS))
        respond = Mock(side_effect=[done, RuntimeError("The connection dropped"), done])
        desk = Inquiry(path, responder=respond)
        self.addCleanup(desk.db.close)
        self.assertEqual(desk.book["phase"], "interrupted")
        send(desk, "turn", text="How much will the tank hold?")
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        turn, = book["turns"]
        self.assertEqual((turn["input"], book["title"]), ("How much will the tank hold?", "How much will the tank hold?"))
        # Once answered, the turn stands. A later interruption gives way only for the question it cut off.
        send(desk, "turn", text="And at twice the inflow?")
        self.assertEqual(wait_for_answer(desk)["phase"], "interrupted")
        send(desk, "turn", text="And at three times the inflow?")
        book = wait_for_answer(desk)
        self.assertEqual(respond.call_count, 3)
        self.assertEqual([t["input"] for t in book["turns"]], ["How much will the tank hold?", "And at three times the inflow?"])
        self.assertEqual(book["title"], "How much will the tank hold?")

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
        # An attached agent reports nothing to monitor or cancel.
        self.assertIsNone(request(API + "/inquiry/progress")["progress"])
        request(data=dict(action="cancel", revision=waiting["revision"]), status=400)
        checked = request(data=dict(action="respond", revision=waiting["revision"], reply=checks()))
        # The notebook gives each saved experiment its first line and curves before the answer.
        preview = checked["previews"]["0"]
        self.assertEqual(preview.keys(), {"case", "x", "y", "note"})
        self.assertRegex(preview["note"], r"^Volume rises from [\d.]+ L to [\d.]+ L as inflow goes from ")
        ready = request(data=dict(action="respond", revision=checked["revision"], reply=tank(PLOT)))
        self.assertEqual(ready["thread"]["phase"], "ready")
        self.assertEqual(ready["drawings"]["0"]["figure"]["y"], "volume")
        # The canvas reads in the asker's units. The receipt keeps the lens's own.
        figure = ready["drawings"]["0"]["figure"]
        self.assertEqual((figure["display"]["x"]["unit"], figure["display"]["y"]["unit"]), ("L/s", "L"))
        self.assertRegex(figure["note"], r"^Volume rises from [\d.]+ L to [\d.]+ L as inflow goes from [\d.]+ L/s ")
        self.assertEqual([s["kind"] for s in ready["sections"]], ["lead", "lens", "evidence", "setup"])
        # The plot is the reading's own, so it stands with the reading and not under the headline.
        self.assertEqual([s["element"] for s in ready["sections"][:2]], [None, 0])
        self.assertEqual(request()["drawings"], ready["drawings"])
        # A rerun asks the engine again with other givens. The saved turn and the revision stay as they were.
        thread = ready["thread"]["id"]
        again = request(API + "/inquiry/rerun", dict(thread=thread, turn=0, element=0, fixed={"initial": 10}))
        self.assertTrue(again["ok"])
        self.assertEqual((again["fixed"], again["case"]), ({"initial": 10}, "baseline"))
        # Solver verdicts belong to saved turns. A rerun is the engine alone.
        self.assertEqual(again["receipt"]["plan"]["manifest"]["claims"], [])
        self.assertNotIn("evidence", again["receipt"]["result"])
        self.assertRegex(again["figure"]["note"], r"^Volume rises from 14\.00 L to 18\.00 L ")
        refused = request(API + "/inquiry/rerun", dict(thread=thread, turn=0, element=0, fixed={"capacity": 18}))
        self.assertEqual((refused["ok"], refused["fixed"]), (False, {"capacity": 18}))
        self.assertRegex(refused["message"], r"^Outside the Accumulation and conservation lens at inflow ")
        request(API + "/inquiry/rerun", dict(thread="elsewhere", turn=0, element=0, fixed={"initial": 10}), status=409)
        for bad in (dict(element=4), dict(turn=3), dict(turn=-1), dict(fixed=[]), dict(extra=1), dict(case=2)):
            request(API + "/inquiry/rerun", dict(thread=thread, turn=0, element=0, fixed={"initial": 10}) | bad, status=400)
        self.assertEqual(request()["revision"], ready["revision"])
        state = request(API + "/inquiry/research-state")
        self.assertTrue(state["continue_research"])
        self.assertEqual(state["research_state"]["claims"], request(API + "/inquiry/contribution")["claims"])
        read = dict(revision=ready["revision"], operation="find", query="", offset=0, include_retired=False)
        page = request(API + "/inquiry/recall", read)
        self.assertEqual(page["items"][0]["id"], state["research_state"]["claims"][0]["id"])
        request(API + "/inquiry/recall", read | dict(revision="stale"), status=409)
        request(API + "/inquiry/recall", read | dict(offset=-1), status=400)
        self.assertEqual(request()["revision"], ready["revision"])
        self.assertEqual(request(API + "/inquiry/export"), ready["thread"])
        events = request(API + "/inquiry/events")["events"]
        self.assertEqual(events[0]["route"], "attached")
        self.assertEqual(events[-3]["receipt_ids"], ready["execution"][0]["receipt_ids"])
        self.assertEqual([e["route"] for e in events[-2:]], ["rerun", "rerun"])
        self.assertEqual([e["status"] for e in events[-2:]], ["executed", "invalid_request"])
        self.assertEqual(events[-2]["run_id"], again["receipt"]["run_id"])
