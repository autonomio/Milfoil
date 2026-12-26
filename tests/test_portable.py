"""Portable inquiries must round-trip without replacing or re-running a saved inquiry."""

from contextlib import closing, redirect_stdout
from copy import deepcopy
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from formalgen.milfoil import main
from milfoil import __version__, agent
from test_inquiry import DISCUSSION, found, without_lenses
from milfoil.inquiry import Inquiry, Reply
from milfoil.manifest import canonical, digest
from milfoil.portable import _check_receipt, compare_receipt, judge, pack, replay, unpack
from milfoil.workbench import API, Conflict, experiments, serve


DESIGN = dict(lenses=["balance"], solvers=["interval"], rubric="At most 19 L")
PLOT = dict(kind="plot", title="Tank volume", check=0, display="volume")
POINT = dict(element=0, case="baseline", index=2)


def send(desk, action, **data):
    if "reply" in data:
        data["reply"] = found(desk, data["reply"])
    return desk.update(dict(action=action, revision=desk.revision, **data))


def answer(desk, *elements):
    result = dict(title="Tank capacity", insight="Inspect the highest inflow.",
                  elements=list(elements), proposal=DESIGN, question="What next?",
                  choices=["Lower inflow", "Change duration"], context="Fixed outflow", derivations=[],
                  reasons=["Less inflow shows the margin.", "Another duration shows the trend."])
    send(desk, "respond", reply=dict(checks=[], no_run=None if elements else DISCUSSION, answer=result))


def study(desk):
    doc = experiments()["Tank capacity"]
    doc["fixed"]["initial"] = 12.0  # Re-encoding as an integer would change the receipt.
    request = dict(version="milfoil/v1", operation="experiment", action="run", document=doc)
    check = dict(purpose="Test the range", request_json=canonical(request))
    send(desk, "turn", text=doc["question"], design=DESIGN)
    send(desk, "respond", reply=dict(checks=[check], answer=None))
    answer(desk, PLOT)
    send(desk, "view", layout=dict(inspect=POINT))
    send(desk, "turn", choice=0, text="By 0.25 L/s")
    answer(desk)
    send(desk, "view", layout=dict(focus=0, inspect=POINT))
    return deepcopy(desk.book)


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "desk.sqlite"
        self.desk = Inquiry(self.path)
        self.enterContext(closing(self.desk.db))
        self.original = study(self.desk)
        self.file = pack(self.original, self.desk.layout)

    def test_round_trip_and_offline_verification(self):
        self.assertEqual(self.file["version"], "milfoil/inquiry-file/v1")
        self.assertEqual(self.file["milfoil_version"], __version__)
        self.assertEqual(self.file["file_id"], digest({k: v for k, v in self.file.items() if k != "file_id"}))
        path = self.root / "study.milfoil"
        path.write_text(canonical(self.file))
        with patch("milfoil.agent.run") as run:
            thread, view, report = unpack(json.loads(path.read_bytes()))
            self.assertEqual(canonical(thread), canonical(self.original))
            self.assertEqual(view, dict(page="current", focus=0, inspect=POINT))
            self.assertEqual((report["valid"], report["legacy"], report["turns"], report["checks"]),
                             (True, False, 2, 1))
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["verify", str(path)]), 0)
            self.assertEqual(json.loads(output.getvalue())["file_id"], self.file["file_id"])
            run.assert_not_called()
        with patch("milfoil.agent.run", return_value={"ok": False, "message": "Unavailable"}):
            self.assertFalse(replay(thread)[0]["matched"])

    @staticmethod
    def _engine(change):
        """An engine that `change` edits, as a newer Milfoil would differ from the one that made a receipt."""
        real = agent.run

        def newer(request):
            response = deepcopy(real(request))
            change(response["result"])
            return response

        return patch("milfoil.agent.run", side_effect=newer)

    def _replay_under(self, change):
        with self._engine(change):
            return replay(self.original)

    def test_a_receipt_from_another_milfoil_with_the_same_results_is_reproduced_not_a_mismatch(self):
        exact, = replay(self.original)
        self.assertEqual((exact["matched"], exact["reproduced"], exact["outcome"]), (True, True, "matched"))

        def newer(result):
            result["plan"]["engine"] |= dict(milfoil="0.1.0.dev9999", code="sha256:other")
            result["plan"]["engine"]["dependencies"]["newsolver"] = "1.0"

        row, = self._replay_under(newer)
        self.assertEqual((row["matched"], row["reproduced"], row["outcome"]), (False, True, "older_engine"))
        self.assertIn(f"made by Milfoil {__version__} and this is Milfoil 0.1.0.dev9999", row["reason"])
        self.assertIn("this engine also records newsolver", row["reason"])
        self.assertIn("every result comes out the same", row["reason"])
        path = self.root / "study.milfoil"
        path.write_text(canonical(self.file))
        with self._engine(newer), redirect_stdout(StringIO()):
            self.assertEqual(main(["verify", str(path), "--replay"]), 0)

    def test_a_receipt_from_another_milfoil_with_other_results_names_what_differs(self):
        def newer(result):
            result["plan"]["engine"]["milfoil"] = "0.1.0.dev9999"
            result["result"]["surfaces"]["baseline"]["count"] += 1

        row, = self._replay_under(newer)
        self.assertEqual((row["matched"], row["reproduced"], row["outcome"]), (False, False, "older_engine_changed"))
        self.assertIn("the results differ in surfaces", row["reason"])

    def test_the_same_engine_giving_another_result_is_a_mismatch(self):
        def drifted(result):
            result["result"]["surfaces"]["baseline"]["count"] += 1

        row, = self._replay_under(drifted)
        self.assertEqual((row["matched"], row["reproduced"], row["outcome"]), (False, False, "mismatch"))

    def test_an_evaluation_whose_solver_writes_more_keeps_its_verdict(self):
        def evidence(status, says):
            return dict(profiles=dict(mathematical_possibility=[dict(
                claim=dict(id="answer", question="mathematical_possibility"),
                evidence=[dict(claim_id="answer", solver="sympy", status=status, details=dict(says=says))])]))

        recorded = dict(ok=True, version="milfoil/v1", result=evidence("counterexample", "Flips at 221 W."))
        richer = dict(ok=True, version="milfoil/v1", result=evidence("counterexample", "It comes down to 220.725 W."))
        outcome, reason = compare_receipt(recorded, richer)
        self.assertEqual(outcome, "details_changed")
        self.assertIn("reaches the verdict it recorded", reason)
        self.assertEqual(compare_receipt(recorded, dict(richer, result=evidence("supported", "Holds.")))[0], "mismatch")

    def test_an_evaluation_names_its_engine_and_a_receipt_made_before_that_still_reads_and_matches(self):
        request = dict(version="milfoil/v1", operation="evaluate", claims=[dict(
            id="answer", stages=[dict(solvers=["sympy"])], parameters=dict(model=dict(
                formula="2 * x - 1", result="margin", unit="m", claim=[">=", 0],
                quantities=dict(x=dict(low=0, best=1, high=2, unit="m")))))])
        response = agent.run(request)
        engine = response["result"]["engine"]
        self.assertEqual((engine["milfoil"], engine["dependencies"]["sympy"] is not None), (__version__, True))
        self.assertEqual(engine, agent.run(request)["result"]["engine"])  # Replay in the same runtime still matches.
        design = dict(lenses=[], solvers=["sympy"], rubric="")
        older = deepcopy(response)
        del older["result"]["engine"]
        for recorded in (response, older):  # Both a receipt with its engine and one made before engines read.
            check = dict(purpose="Margin", request=request, response=recorded, receipt_id=digest([request, recorded]))
            _check_receipt(check, design, [])
            self.assertEqual(judge(check, response), (True, "matched", "Exact receipt match"))
        newer = deepcopy(response)
        newer["result"]["engine"]["milfoil"] = "0.1.0.dev9999"
        check = dict(purpose="Margin", request=request, response=response, receipt_id=digest([request, response]))
        matched, outcome, reason = judge(check, newer)
        self.assertEqual((matched, outcome), (False, "older_engine"))
        self.assertIn(f"made by Milfoil {__version__} and this is Milfoil 0.1.0.dev9999", reason)
        newer["result"]["profiles"]["mathematical_possibility"][0]["evidence"][0]["status"] = "supported"
        self.assertEqual(judge(check, newer)[1], "older_engine_changed")
        broken = deepcopy(response)
        broken["result"]["engine"] = "made here"
        with self.assertRaises(ValueError):
            _check_receipt(dict(check, response=broken, receipt_id=digest([request, broken])), design, [])

    def test_journal_survives_import_and_fork_without_rewriting_old_turns(self):
        send(self.desk, "turn", text="What if inflow doubles?")
        note = dict(principle="Volume balance", remark="Doubling inflow keeps outflow fixed in this model.")
        result = self.original["turns"][-1]["answer"] | dict(journal=note)
        send(self.desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=result))
        send(self.desk, "view", layout=dict(page="journal"))
        doc = pack(self.desk.book, self.desk.layout)
        copy = self.desk.import_file(doc, self.desk.revision)
        self.assertEqual(copy["layout"]["page"], "journal")
        turns = copy["thread"]["turns"]
        self.assertEqual(turns[:-1], self.original["turns"])
        self.assertEqual(turns[-1]["answer"]["journal"], note)
        self.assertEqual(send(self.desk, "fork", layout=dict(focus=1))["thread"]["turns"], turns[:2])

    def test_hashes_are_checked_independently(self):
        edited = deepcopy(self.file)
        edited["thread"]["design"]["rubric"] = "At most 20 L"
        with self.assertRaises(ValueError):
            unpack(edited)
        for part in ("answer", "parent", "receipt"):
            with self.subTest(part=part):
                thread = deepcopy(self.original)
                first, second = thread["turns"]
                if part == "answer":
                    second["answer"]["title"] = "Revised"
                elif part == "parent":
                    second["previous"] = digest("another parent")
                    second["id"] = digest({k: v for k, v in second.items() if k != "id"})
                else:
                    first["checks"][0]["receipt_id"] = digest("another receipt")
                    first["id"] = digest({k: v for k, v in first.items() if k != "id"})
                    second["previous"] = first["id"]
                    second["id"] = digest({k: v for k, v in second.items() if k != "id"})
                with self.assertRaises(ValueError):
                    unpack(thread)

    def test_fork_and_restart_preserve_original_and_both_branches(self):
        branch = send(self.desk, "fork")["thread"]
        self.assertNotEqual(branch["id"], self.original["id"])
        self.assertEqual(branch["origin"]["kind"], "fork")
        self.assertEqual(branch["origin"]["turn"], 1)
        self.assertEqual(branch["turns"], self.original["turns"][:1])
        send(self.desk, "turn", choice=1, text="Only two seconds")
        answer(self.desk)
        continued = self.desk.book
        self.assertEqual(continued["turns"][1]["previous"], self.original["turns"][0]["id"])
        self.assertEqual(continued["turns"][1]["selected"], "Change duration")
        latest = send(self.desk, "fork")["thread"]
        self.assertEqual(latest["turns"], continued["turns"])
        reopened = Inquiry(self.path)
        with closing(reopened.db):
            for saved in (self.original, continued, latest):
                self.assertEqual(send(reopened, "open", thread=saved["id"])["thread"], saved)

    def test_import_continues_from_the_saved_answer_without_modifying_its_source(self):
        state = self.desk.import_file(self.file, self.desk.revision)
        self.assertEqual(state["layout"]["inspect"], POINT)
        self.assertEqual(state["layout"]["focus"], 0)
        self.assertEqual(state["thread"]["origin"]["file_id"], self.file["file_id"])
        send(self.desk, "turn", choice=1, text="Try a shorter run")
        answer(self.desk)
        copy, _, _ = unpack(pack(self.desk.book, self.desk.layout))
        self.assertEqual(copy["turns"][-1]["previous"], self.original["turns"][-1]["id"])
        self.assertEqual(send(self.desk, "open", thread=self.original["id"])["thread"], self.original)

    def test_unfinished_file_requires_explicit_retry(self):
        send(self.desk, "turn", text="What if it rains?")
        responder = Mock()
        with serve(0, pack(self.desk.book, self.desk.layout), responder=responder) as server:
            restored = server.inquiry.book
            self.assertEqual(restored["phase"], "interrupted")
            self.assertEqual(restored["turns"], self.desk.book["turns"])
        responder.assert_not_called()

    def test_stale_writer_cannot_undo_a_newer_turn(self):
        other = Inquiry(self.path)
        with closing(other.db):
            send(self.desk, "turn", text="New observation")
            answer(self.desk)
            with self.assertRaises(Conflict):
                send(other, "finish")
            self.assertEqual(send(other, "open", thread=self.original["id"])["thread"], self.desk.book)

    def test_open_does_not_interrupt_another_writer_or_let_a_late_answer_replace_it(self):
        responder = Mock(return_value=Reply(checks=[], no_run=DISCUSSION, answer=self.original["turns"][-1]["answer"]))
        self.desk.responder = responder
        with patch("milfoil.inquiry.Thread"):
            send(self.desk, "turn", text="Next question")
        other = Inquiry(self.path)
        with closing(other.db):
            send(other, "open", thread=self.original["id"])
            stored, = other.db.execute("SELECT body FROM inquiries").fetchone()
            self.assertEqual(stored, canonical(self.desk.book))
            send(other, "retry")
            answer(other)
            send(other, "finish")
            self.desk._advance()
            self.assertEqual(self.desk.book["phase"], "interrupted")
            self.assertIn("Reopen", self.desk.book["error"])
            self.assertEqual(send(self.desk, "open", thread=self.original["id"])["thread"], other.book)

    def test_http_import_creates_copies_and_never_dispatches_implicitly(self):
        responder = Mock()
        server = self.enterContext(serve(0, database=self.path, responder=responder))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(route="", body=None, revision=None, status=200):
            headers = {"Content-Type": "application/json"}
            if revision:
                headers["If-Match"] = f'"{revision}"'
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                conn.request("GET" if body is None else "POST", API + "/inquiry" + route, body, headers)
                response = conn.getresponse()
                data = response.read()
                self.assertEqual(response.status, status, data[:400])
                return data

        before = json.loads(request())
        rev = before["revision"]
        archive = request("/file?revision=" + rev)
        legacy = request("/export")
        self.assertEqual(json.loads(legacy), self.original)
        with patch("milfoil.agent.run") as run:
            self.assertTrue(json.loads(request("/verify", legacy))["legacy"])
            self.assertFalse(json.loads(request("/verify", archive))["legacy"])
            request("/import", archive, status=409)
            request("/import", archive, "stale", status=409)
            request("/import", archive[:-1], rev, 400)
            request("/import", legacy.replace(b"By 0.25", b"By 0.50"), rev, 400)
            self.assertEqual(json.loads(request()), before)
            ids = {self.original["id"]}
            for payload in (archive, legacy):
                state = json.loads(request("/import", payload, rev))
                imported = state["thread"]
                self.assertNotIn(imported["id"], ids)
                self.assertEqual(imported["origin"]["kind"], "import")
                self.assertEqual(imported["origin"]["thread"], self.original["id"])
                self.assertEqual(canonical(imported["turns"]), canonical(self.original["turns"]))
                ids.add(imported["id"])
                self.assertEqual({row["id"] for row in state["library"]}, ids)
                request("/file?revision=" + rev, status=409)
                rev = state["revision"]
            run.assert_not_called()
        replayed, = json.loads(request("/replay", archive))["replay"]
        self.assertEqual((replayed["turn"], replayed["check"], replayed["matched"]), (1, 1, True))
        self.assertEqual(json.loads(request()), state)
        self.assertEqual(send(server.inquiry, "open", thread=self.original["id"])["thread"], self.original)
        responder.assert_not_called()
