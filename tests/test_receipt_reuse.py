"""Reproduce the dependent-check pattern and audit the public calculation boundaries."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import milfoil
from milfoil import agent
from milfoil.inquiry import Inquiry, Reply, context_for
from milfoil.manifest import canonical, digest
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import serve
from test_agent import cli, example, request
from test_inquiry import DESIGN, answer, checks, send, wait_for_answer


def batch(document, partial=False):
    return dict(answer=None, partial=partial, checks=[dict(purpose="Private purpose", request_json=canonical(document))])


def point():
    return example("agent") | dict(check=False)


def bound():
    doc = json.loads(checks()["checks"][0]["request_json"])
    doc["document"]["targets"]["volume"]["max"] = {"$check": 0, "path": ["prediction", "outputs", "volume"]}
    return doc


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(Path, "home", return_value=Path(home)))

    def desk(self, responder=None):
        desk = Inquiry(responder=responder)
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Private brief", design=DESIGN)
        return desk

    def test_partial_turn_validation_and_reuse(self):
        desk = self.desk()
        send(desk, "respond", reply=batch(point(), True))
        first = deepcopy(desk.book["turns"][0]["checks"][0])
        self.assertEqual(context_for(desk.book)["checks"][0]["receipt_id"], first["receipt_id"])
        unpack(pack(desk.book, desk.layout))
        with patch.object(agent, "run") as run:
            for reply in [answer(), answer(discussion=False), batch(point()), batch(point() | dict(name="heat"), True),
                          batch(point(), True) | dict(checks=checks()["checks"] * 12)]:
                with self.assertRaises(ValueError):
                    send(desk, "respond", reply=reply)
            for ref in [{"$check": i, "path": ["prediction"]} for i in (-1, True, 0, 1)] + [
                    {"$check": 0, "path": ["unknown"]}, {"$check": 0, "path": ["prediction"], "value": 4}]:
                doc = bound()
                doc["document"]["targets"]["volume"]["max"] = ref
                with self.assertRaises(ValueError):
                    send(desk, "respond", reply=batch(doc))
            run.assert_not_called()
        self.assertEqual(desk.book["turns"][0]["checks"], [first])
        with patch.object(agent, "run", wraps=agent.run) as run:
            send(desk, "respond", reply=batch(bound()))
            send(desk, "respond", reply=answer(discussion=False))
            self.assertEqual(run.call_count, 2)
        turn = desk.book["turns"][0]
        second = turn["checks"][1]
        self.assertEqual(second["request"]["document"]["targets"]["volume"]["max"], 16)
        self.assertEqual(second["source_receipt_ids"], [first["receipt_id"]])
        executed = [e for e in desk.events.read() if e["status"] in ("executed", "replayed")]
        self.assertEqual([e["index"] for e in executed], [1, 1, 2, 2])
        self.assertEqual(len({e["call_id"] for e in executed}), 4)
        self.assertEqual(executed[2]["source_receipt_ids"], [first["receipt_id"]])
        self.assertEqual(cli("", "--events")[1]["events"], [])
        self.assertTrue(all(c["matched"] for c in replay(desk.book)))
        self.assertEqual([e["route"] for e in cli("", "--events")[1]["events"]], ["verification"] * 2)
        for key in ("template", "source_receipt_ids"):
            book = deepcopy(desk.book)
            t = book["turns"][0]
            c = t["checks"][1]
            if key == "template":
                c[key]["document"]["targets"]["volume"]["max"]["path"][-1] = "change"
            else:
                c[key] = [c["receipt_id"]]
            t["id"] = digest({k: v for k, v in t.items() if k != "id"})
            with self.assertRaisesRegex(ValueError, "binding"):
                unpack(book)

    def test_automatic_ranking_then_experiment(self):
        ranking = request("investigate", **example("investigation"))
        replies = iter([batch(ranking, True), checks(), answer(discussion=False)])
        desk = self.desk(lambda context: Reply.model_validate(next(replies)))
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        self.assertTrue(all(c["matched"] for c in replay(book)))

    def test_attached_cli_and_stale_revision(self):
        server = self.enterContext(serve(0, no_sync=True))
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        desk = server.inquiry
        send(desk, "turn", text="Private brief", design=DESIGN)
        args = ["--inquiry", f"{server.server_port}/{desk.revision}", "--purpose", "Private purpose"]
        status, response = cli(canonical(point()), *args, "--partial")
        self.assertEqual(status, 0, response)
        self.assertEqual(response, desk.book["turns"][0]["checks"][0]["response"])
        self.assertEqual(cli(canonical(bound()), *args)[0], 2)
        self.assertEqual(len(desk.book["turns"][0]["checks"]), 1)
        self.assertEqual(cli("", "--events")[1]["events"], [])

    def test_distinct_calls_same_receipt_no_payload_or_nested_calls(self):
        doc = point()
        result = agent.run(doc)
        self.assertEqual(cli(canonical(doc)), (0, result))
        agent.run(dict(operation="Private operation"))
        milfoil.run_experiment(bound_for_cli := json.loads(checks()["checks"][0]["request_json"])["document"])
        events = cli("", "--events")[1]["events"]
        self.assertEqual(len(events), 4)
        self.assertEqual(len({e["call_id"] for e in events}), 4)
        self.assertEqual([e["receipt_id"] for e in events[:2]], [digest([doc, result])] * 2)
        self.assertEqual(events[2]["status"], "invalid_request")
        self.assertEqual(events[3]["operation"], "run_experiment")
        for secret in ("Private", "duration", bound_for_cli["question"]):
            self.assertNotIn(secret, canonical(events))
