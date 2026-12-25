"""Local claim discovery is isolated by thread, revision and worker attempt."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil import _claim_reader, chat, claim_store
from milfoil.inquiry import Inquiry, Recall, Reply, context_for, parse_reply
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.resolvent import contribution
from milfoil.world import WORLD_BYTES, check_update, claim_reader, continuation, size
from test_inquiry import answer, send, without_lenses
from test_research_turn import prepare
from test_thread_world import DESIGN, tank


def finding(name, premises=(), supersedes=()):
    reply = answer(discussion=False)
    reply["answer"].update(findings=[dict(check=0, statement=name, reading=None,
                                           premise_claim_ids=list(premises))],
                           supersedes=list(supersedes))
    return reply


def recall(operation, query, offset=0):
    return dict(checks=[], answer=None, fetch=[], recall=dict(operation=operation, query=query,
                                                            offset=offset, include_retired=False))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.home / "desk.sqlite"
        self.desk = Inquiry(self.path)
        self.addCleanup(self.desk.db.close)

    def save(self, rate, name, premises=(), supersedes=()):
        send(self.desk, "turn", text="PRIVATE PROMPT", design=DESIGN)
        send(self.desk, "respond", reply=tank(rate))
        send(self.desk, "respond", reply=finding(name, premises, supersedes))
        return continuation(self.desk.book)["research_state"]["claims"][0]["id"]

    def test_pinned_resolvent_reader(self):
        # autonomio/resolvent scripts/claim_reader.py, core 1.24.0. MIT notice in data/.
        self.assertEqual(sha256(Path(_claim_reader.__file__).read_bytes()).hexdigest(),
                         "a5a7c2acfbe0e8420d75e1aa007bc3763312f9d9fe7df3599a043d21c5ac9ee8")

    def test_worker_reads_beyond_both_snapshots_without_mutating_the_ledger(self):
        key = self.save(3, "The original calibration passed at 16 L.")
        send(self.desk, "turn", text="Save a report")
        large = answer()
        large["answer"]["files"] = [dict(path="report.txt", content="x" * (WORLD_BYTES - 1024))]
        send(self.desk, "respond", reply=large)
        book = self.desk.book
        self.assertFalse(continuation(book)["research_state"]["claims"])
        snapshot = deepcopy(book)
        seen = []

        def worker(ctx):
            seen.append(ctx)
            self.assertNotIn("PRIVATE PROMPT", json.dumps(ctx))
            self.assertLessEqual(size(ctx["research_state"]) + size(ctx.get("recalled", [])), WORLD_BYTES)
            if len(seen) == 1:
                self.assertTrue(ctx["research_state"]["coverage"]["omitted"])
                return parse_reply(recall("find", "calibration"), ctx)
            if len(seen) == 2:
                self.assertEqual(ctx["recalled"][0]["items"][0]["id"], key)
                return parse_reply(recall("inspect", key), ctx)
            details = json.loads(ctx["recalled"][1]["text"])
            self.assertEqual(details["source"]["locator"], book["turns"][0]["checks"][0]["receipt_id"])
            self.assertEqual(details["response"], book["turns"][0]["checks"][0]["response"])
            return Reply.model_validate(answer())

        desk = Inquiry(self.path, responder=worker, thread_id=book["id"])
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Recall the calibration")
        self.assertEqual(desk.book["phase"], "ready", desk.book["error"])
        self.assertEqual(len(seen), 3)
        self.assertEqual(desk.book["turns"][:-1], snapshot["turns"])
        self.assertNotIn("recalled", desk.book["turns"][-1])
        self.assertEqual(seen[-1]["recalled"][0]["revision"], snapshot["turns"][-1]["id"])
        self.assertNotIn("recalled", context_for(desk.book))
        with self.assertRaises(ValueError):
            claim_reader(dict(id="other", turns=[])).read("inspect", key)

    def test_premises_corrections_and_closed_exports(self):
        first = self.save(3, "Calibration")
        second = self.save(4, "Comparison", [first])
        before, _, _ = unpack(pack(self.desk.book, self.desk.layout))
        reader = claim_reader(before)
        self.assertEqual(reader.read("expand", first)["items"][0]["id"], second)
        self.assertEqual(reader.read("expand", second)["items"][0]["direction"], "outgoing")
        state = continuation(before)["research_state"]
        self.assertEqual(contribution(before, state)["evidence"][0]["premise_claim_ids"], [first])
        budget = sum(size(state[k][0]) + 2 for k in ("claims", "evidence", "sources"))
        with patch("milfoil.world.INITIAL_CLAIM_BYTES", budget):
            compact = continuation(before, worker=True)["research_state"]
            self.assertFalse(compact["claims"])
            self.assertTrue(compact["coverage"]["omitted"])
        last = self.save(2, "Corrected calibration", supersedes=[first])
        restored, _, _ = unpack(pack(self.desk.book, self.desk.layout))
        current = claim_reader(restored)
        self.assertEqual([x["id"] for x in current.read("find", "")["items"]], [last])
        self.assertEqual(current.read("expand", last)["items"], [])
        retired, = current.read("expand", last, include_retired=True)["items"]
        self.assertEqual((retired["relation"], retired["state"], retired["id"]), ("correction_turn", "retired", first))
        self.assertEqual(current.read("inspect", second, include_retired=True)["state"], "retired")
        self.assertEqual(reader.read("inspect", first)["state"], "active")
        self.assertEqual([c["id"] for c in continuation(restored)["research_state"]["claims"]], [last])

    def test_invalid_claims_and_circular_dependencies_are_rejected(self):
        first = self.save(3, "A")
        second = self.save(4, "B", [first])
        send(self.desk, "turn", text="Try invalid references")
        send(self.desk, "respond", reply=tank(3))
        for premises in ([second], [second, second], ["other-thread"], [first]):
            with self.subTest(premises=premises), self.assertRaises(ValueError):
                send(self.desk, "respond", reply=finding("C", premises))
        forged = deepcopy(self.desk.book)
        forged["turns"].pop()
        forged["phase"] = "ready"
        turn = forged["turns"][-1]
        turn["answer"]["findings"][0]["premise_claim_ids"] = ["other-thread"]
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "premise"):
            unpack(forged)

    def test_duplicate_receipts_keep_the_first_finding_and_cannot_disagree_on_support(self):
        first = self.save(3, "Calibration")
        second = self.save(4, "First reading", [first])
        book = deepcopy(self.desk.book)
        turn = book["turns"][-1]
        turn["checks"].append(deepcopy(turn["checks"][0]))
        findings = turn["answer"]["findings"]
        findings.append(dict(findings[0], check=1, statement="Second reading"))
        check_update(turn, book["turns"][:-1])
        detail = json.loads(claim_reader(book).read("inspect", second)["text"])
        self.assertEqual(detail["claim"], continuation(book)["research_state"]["claims"][0])
        findings[1]["premise_claim_ids"] = []
        with self.assertRaisesRegex(ValueError, "agree on their premises"):
            check_update(turn, book["turns"][:-1])

    def test_cli_reads_only_the_requested_thread(self):
        def call(name, *args):
            with redirect_stdout(StringIO()) as out, patch("sys.stdin", StringIO("Question")):
                chat.main(["--thread", name, *args])
            return json.loads(out.getvalue())

        script = [prepare(DESIGN), tank(3), finding("Calibration")]
        self.enterContext(patch("milfoil.chat.chat_database", return_value=self.path))
        with patch("milfoil.chat.codex_turn", side_effect=[Reply.model_validate(r) for r in script]):
            key = call("alpha")["claims"][0]["id"]
        with patch("milfoil.chat.publish_chat") as publish:
            with patch.object(Inquiry, "_restore", side_effect=AssertionError("Fetched full thread")):
                self.assertEqual(call("alpha", "--find", "calibration")["items"][0]["id"], key)
            self.assertEqual(call("beta", "--find", "")["total"], 0)
            self.assertEqual(call("alpha", "--expand", key)["items"], [])
            self.assertEqual(json.loads(call("alpha", "--inspect", key)["text"])["claim"]["id"], key)
            publish.assert_not_called()

    def test_worker_must_retrieve_an_omitted_claim_before_citing_it(self):
        key = self.save(3, "Earlier calibration")
        steps = iter([tank(4), finding("Depends on calibration", [key]),
                      recall("find", "calibration"), finding("Depends on calibration", [key])])
        contexts = []

        def worker(ctx):
            contexts.append(ctx)
            raw = next(steps)
            return parse_reply(raw, ctx) if "recall" in raw else Reply.model_validate(raw)

        desk = Inquiry(self.path, responder=worker, thread_id=self.desk.book["id"])
        self.addCleanup(desk.db.close)
        with patch("milfoil.world.INITIAL_CLAIM_BYTES", 0):
            send(desk, "turn", text="Use calibration")
        self.assertEqual(desk.book["phase"], "ready", desk.book["error"])
        self.assertIn("Use recall", contexts[2]["correction"])
        self.assertEqual(contexts[-1]["recalled"][0]["items"][0]["id"], key)
        self.assertEqual(continuation(desk.book)["research_state"]["evidence"][0]["premise_claim_ids"], [key])

    def test_recall_is_exclusive_and_bounded(self):
        with self.assertRaisesRegex(ValueError, "on its own"):
            parse_reply(recall("find", "") | dict(fetch=["https://example.org"]), {})
        calls = []

        def loop(ctx):
            calls.append(ctx)
            return Recall(operation="find", query="", offset=0, include_retired=False)

        desk = Inquiry(responder=loop, thread_id="a"*24)
        self.addCleanup(desk.db.close)
        with patch("milfoil.inquiry.MAX_READS", 2):
            send(desk, "turn", text="Repeat")
        self.assertEqual(desk.book["phase"], "interrupted")
        self.assertIn("Read budget", desk.book["error"])
        self.assertEqual(len(calls[-1]["recalled"]), 2)

    def test_index_matches_frozen_reader_without_loading_the_ledger(self):
        first = self.save(3, "Étalon outlet")
        with patch.object(claim_store, "_history", side_effect=AssertionError("Rebuilt on append")):
            second = self.save(4, "Outlet comparison", [first])
        thread = self.desk.book["id"]

        def compare():
            db = self.desk.db
            raw, = db.execute("SELECT body FROM inquiries WHERE id=?", (thread,)).fetchone()
            expected = claim_reader(json.loads(raw))
            trace = []
            db.set_trace_callback(trace.append)
            try:
                for history in (False, True):
                    for op, query in (("find", "ÉTALON outlet outlet"), ("find", ""),
                                      ("find", "missing"), ("expand", second), ("inspect", first)):
                        args = dict(include_retired=history, max_bytes=1024, limit=1)
                        if op != "find" and not history and expected.claims[query]["state"] != "active":
                            with self.assertRaises(ValueError):
                                claim_store.read(db, thread, op, query, **args)
                            continue
                        offset = 0
                        while offset is not None:
                            page = claim_store.read(db, thread, op, query, offset=offset, **args)
                            self.assertEqual(page, expected.read(op, query, offset=offset, **args))
                            offset = page["next_offset"]
            finally:
                db.set_trace_callback(None)
            self.assertFalse(any("FROM inquiries" in sql for sql in trace))
            details = [sql for sql in trace if "SELECT detail" in sql]
            self.assertTrue(details and all(first in sql for sql in details))
            self.assertTrue(any("FROM claim_terms" in sql for sql in trace))
            self.assertTrue(any("FROM claim_edges" in sql for sql in trace))

        compare()
        self.save(2, "Corrected outlet", supersedes=[first])
        compare()
        self.save(3, "Reintroduced calibration")
        compare()
        self.assertEqual(claim_store.read_saved(self.path, thread, "find", "étalon")["total"], 0)

    def test_old_databases_backfill_once_and_old_writers_invalidate_the_index(self):
        first = self.save(3, "First calibration")
        before = deepcopy(self.desk.book)
        thread = before["id"]
        second = self.save(4, "Following observation", [first])
        path = self.home / "legacy.sqlite"
        legacy = sqlite3.connect(path)
        self.addCleanup(legacy.close)
        legacy.execute("CREATE TABLE inquiries(id TEXT PRIMARY KEY, updated REAL, title TEXT, body TEXT)")
        with legacy:
            legacy.execute("INSERT INTO inquiries VALUES (?,1,'',?)", (thread, json.dumps(before)))
        self.assertEqual(claim_store.read_saved(path, thread, "find", "")["total"], 1)
        with legacy:
            legacy.execute("UPDATE inquiries SET body=?", (json.dumps(self.desk.book),))
        page = claim_store.read_saved(path, thread, "find", "observation")
        self.assertEqual(page["items"][0]["id"], second)
        self.assertEqual(page["revision"], self.desk.book["turns"][-1]["id"])
        self.assertEqual(claim_store.read(legacy, thread, "find", "", book=before)["total"], 1)
        with patch.object(claim_store, "update_index", side_effect=AssertionError("Repeated backfill")):
            self.assertEqual(claim_store.read_saved(path, thread, "expand", first)["items"][0]["id"], second)
        with legacy:
            legacy.execute("DELETE FROM inquiries WHERE id=?", (thread,))
        self.assertEqual(claim_store.read_saved(path, thread, "find", "")["total"], 0)
        for table in ("claim_docs", "claim_terms", "claim_edges", "claim_views"):
            self.assertEqual(legacy.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

    def test_identical_receipts_are_scoped_and_a_failed_save_rolls_back(self):
        first = self.save(3, "Original")
        original = self.desk.book["id"]
        send(self.desk, "new")
        another = self.desk.book["id"]
        self.assertEqual(self.save(3, "Alternate"), first)
        self.assertEqual(claim_store.read_saved(self.path, original, "find", "alternate")["total"], 0)
        self.assertEqual(claim_store.read_saved(self.path, another, "find", "original")["total"], 0)
        db = self.desk.db
        before = db.execute("SELECT body FROM inquiries WHERE id=?", (another,)).fetchone()
        with patch.object(claim_store, "update_index", side_effect=sqlite3.OperationalError("abort")):
            with self.assertRaises(sqlite3.OperationalError):
                send(self.desk, "turn", text="Not committed", design=DESIGN)
        self.assertEqual(db.execute("SELECT body FROM inquiries WHERE id=?", (another,)).fetchone(), before)
        self.assertEqual(db.execute("SELECT valid FROM claim_views WHERE thread=?", (another,)).fetchone(), (1,))

    def test_selective_search_starts_from_terms_even_without_statistics(self):
        key = self.save(3, "Distinctive")
        db, thread = self.desk.db, self.desk.book["id"]
        scope, = db.execute("SELECT scope FROM claim_views WHERE thread=?", (thread,)).fetchone()
        with db:
            db.executemany("INSERT INTO claim_docs(scope,id,active,statement) VALUES (?,?,1,'Other')",
                           ((scope, str(i)) for i in range(5000)))
            db.execute("UPDATE claim_views SET amount=amount+5000 WHERE thread=?", (thread,))
        # A document-first join exceeds this VM instruction budget by orders of magnitude.
        db.set_progress_handler(lambda: 1, 2000)
        try:
            page = claim_store.read(db, thread, "find", "distinctive missing")
        finally:
            db.set_progress_handler(None, 0)
        self.assertEqual([r["id"] for r in page["items"]], [key])
