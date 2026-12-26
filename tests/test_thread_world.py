"""Research state is a projection of exactly one committed thread prefix."""

from contextlib import closing, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil import chat
from milfoil.artifacts import build_folder
from milfoil.inquiry import Inquiry, Reply, _Completion, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.resolvent import contribution, record_for, validate
from milfoil.world import continuation, size, WORLD_BYTES
from test_inquiry import answer, send, without_lenses
from test_research_turn import batch, prepare


def tank(rate):
    """A run of the tank at one inflow, with the bound its chosen solver checks at that inflow."""
    bound = dict(id="tank-limit", statement=f"The final volume is at most 19 L at an inflow of {rate} L/s.",
                 units=dict(inflow="L/s", volume="L"), parameters=dict(interval=dict(
                     box=dict(inflow=[str(rate)] * 2), expression=["+", 12, ["*", 4, ["-", "inflow", 2]]], target=[0, 19])),
                 stages=[dict(solvers=["interval"])])
    return batch(dict(version="milfoil/experiment/v1", model="balance", kind="simulation",
                      question="Final volume?", fixed=dict(initial=12, outflow=2, duration=4, capacity=30),
                      controls=dict(inflow=[rate]), displays=["volume"], targets=dict(volume=dict(max=19)),
                      claims=[bound]))


DESIGN = dict(lenses=["balance"], solvers=["interval"], rubric="At most 19 L")


def concluded(rate=3):
    """The answer to a run of the tank: the volume it ends at, and whether Interval finds that within the limit."""
    reply = answer(discussion=False)
    volume = 12 + 4 * (rate - 2)
    reply["answer"]["findings"] = [dict(check=0, reading=dict(row=0, case="baseline", display="volume"), statement=(
        f"At an inflow of {rate} L/s the tank ends at {volume} L, and Interval finds that "
        f"{'within' if volume <= 19 else 'over'} the 19 L limit"))]
    return reply


def finish(desk, *supersedes):
    reply = concluded(desk.book["turns"][-1]["checks"][0]["request"]["document"]["controls"]["inflow"][0])
    reply["answer"].update(supersedes=list(supersedes), context="Use the ideal tank.")
    send(desk, "respond", reply=reply)


class ThreadWorldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.desk = Inquiry(self.home / "desk.sqlite")
        self.addCleanup(self.desk.db.close)

    def test_correction_retains_audit_but_only_current_scope_reaches_next_worker(self):
        desk = self.desk
        send(desk, "turn", text="First private prompt", design=DESIGN)
        send(desk, "respond", reply=tank(4))
        self.assertFalse(continuation(desk.book)["continue_research"])
        finish(desk)
        first = continuation(desk.book)
        original, = first["research_state"]["claims"]
        self.assertEqual(original["envelope"]["assertion"]["value"]["number"]["decimal"], "20")
        send(desk, "turn", text="Correction, inflow was 3 L/s.")
        context = context_for(desk.book)
        self.assertTrue(context["continue_research"])
        self.assertNotIn("First private prompt", json.dumps(context))
        self.assertEqual(context["research_state"], first["research_state"])
        send(desk, "respond", reply=tank(3))
        with self.assertRaisesRegex(ValueError, "active claim"):
            finish(desk, "another-thread")
        self.assertEqual(continuation(desk.book), first)
        finish(desk, original["id"])
        state = continuation(desk.book)["research_state"]
        claim, = state["claims"]
        self.assertEqual(claim["envelope"]["assertion"]["value"]["number"]["decimal"], "16")
        self.assertNotEqual(original["id"], claim["id"])
        self.assertEqual(state["sources"][0]["locator"], desk.book["turns"][1]["checks"][0]["receipt_id"])
        self.assertFalse(state["evidence"][0]["independent"])
        self.assertEqual(state["provenance"]["revision"], desk.book["turns"][-1]["id"])
        self.assertEqual(len(unpack(pack(desk.book, desk.layout))[0]["turns"]), 2)
        with closing(Inquiry(self.home / "desk.sqlite").db) as db:
            self.assertEqual(continuation(json.loads(db.execute("SELECT body FROM inquiries").fetchone()[0])),
                             continuation(desk.book))
        send(desk, "fork", layout=dict(focus=0))
        branch = continuation(desk.book)["research_state"]
        self.assertEqual(branch["claims"], [original])
        self.assertNotEqual(branch["provenance"]["thread"], state["provenance"]["thread"])
        send(desk, "new")
        self.assertEqual(continuation(desk.book)["research_state"]["claims"], [])

    def test_correction_can_name_a_live_claim_outside_the_worker_budget(self):
        desk = self.desk
        send(desk, "turn", text="First run", design=DESIGN)
        send(desk, "respond", reply=tank(4))
        finish(desk)
        original = continuation(desk.book)["research_state"]["claims"][0]["id"]

        send(desk, "turn", text="Save a large file")
        reply = answer()
        reply["answer"]["files"] = [dict(path="report.txt", content="x" * (WORLD_BYTES - 1024))]
        send(desk, "respond", reply=reply)
        state = continuation(desk.book)["research_state"]
        self.assertTrue(state["coverage"]["omitted"])
        self.assertEqual(state["claims"], [])

        send(desk, "turn", text=f"Correct {original} to 3 L/s")
        send(desk, "respond", reply=tank(3))
        finish(desk, original)
        restored, _, _ = unpack(pack(desk.book, desk.layout))
        with patch("milfoil.world.WORLD_BYTES", 2 * WORLD_BYTES):
            claim, = continuation(restored)["research_state"]["claims"]
            self.assertNotEqual(claim["id"], original)
        send(desk, "turn", text="Another correction")
        send(desk, "respond", reply=tank(2))
        with self.assertRaisesRegex(ValueError, "active claim"):
            finish(desk, original)

    def test_budget_counts_utf8_and_never_orphans_a_claim_or_resurrects_files(self):
        self.assertEqual(WORLD_BYTES, 524288)
        desk = self.desk
        send(desk, "turn", text="Run", design=DESIGN)
        send(desk, "respond", reply=tank(3))
        finish(desk)
        for n in range(14):
            send(desk, "turn", text="Continue")
            reply = answer()
            reply["answer"]["files"] = [dict(path="large.txt", content="ä" * (270000 if n else 1)),
                                        dict(path="kept.txt", content="ä" * 10000)]
            send(desk, "respond", reply=reply)
        state = continuation(desk.book)["research_state"]
        self.assertGreater(size(state), 8192)
        self.assertLessEqual(size(state), WORLD_BYTES)
        self.assertEqual([f["path"] for f in state["files"]], ["kept.txt"])
        self.assertTrue(state["coverage"]["omitted"])
        self.assertEqual(state["claims"][0]["evidence_ids"], [state["evidence"][0]["id"]])
        self.assertEqual(state["evidence"][0]["source_ids"], [state["sources"][0]["id"]])
        with patch("milfoil.world.WORLD_BYTES", 800):
            state = continuation(desk.book)["research_state"]
            self.assertEqual([state[k] for k in ("claims", "evidence", "sources")], [[], [], []])

    def test_canary_protocol_definitions(self):
        # Canary ea94705, src/canary/resolvent_envelope_1_5.json, canonical $defs.
        schema = json.loads((Path(chat.__file__).parent / "data/resolvent-1.5.json").read_bytes())
        self.assertEqual(schema["properties"]["claims"]["items"]["properties"]["envelope"],
                         {"$ref": "#/$defs/envelope"})
        found, pending = {}, ["envelope", "study"]
        while pending:
            name = pending.pop()
            if name not in found:
                found[name] = schema["$defs"][name]
                pending.extend(re.findall(r"#/\$defs/(\w+)", json.dumps(found[name])))
        self.assertEqual(digest(found), "sha256:dbe565d5d53bc0d69d754f558ab2fa6fec84f14366f674ea82745f1c3b86ea7e")

    def test_findings_select_the_winner_and_endpoint_instead_of_the_first_display(self):
        self.assertIn("findings", _Completion.model_json_schema()["$defs"]["_Canvas"]["required"])
        desk = self.desk
        send(desk, "turn", text="Who wins?", design=dict(lenses=["voting"], solvers=["interval"], rubric="Borda"))
        # B scores one point on each ABC ballot and two on each BCA ballot, beside two CBA ballots.
        score = dict(id="borda-b", statement="B scores 11 to 12 Borda points with three or four ABC ballots.",
                     units=dict(abc="ballots", borda_b="points"), parameters=dict(interval=dict(
                         box=dict(abc=[3, 4]), expression=["+", "abc", 8], target=[11, 12])),
                     stages=[dict(solvers=["interval"])])
        send(desk, "respond", reply=batch(dict(version="milfoil/experiment/v1", model="voting",
             kind="simulation", question="Borda winner after the correction?",
             fixed=dict(acb=0, bac=0, bca=3, cab=0, cba=2), controls=dict(abc=[3, 4]),
             displays=["borda_a", "borda_b", "borda_c"], claims=[score])))
        reply = answer(discussion=False)
        reading = dict(row=1, case="baseline", display="borda_b")
        finding = dict(check=0, statement="With four ABC ballots, B wins the Borda vote.", reading=reading)
        reply["answer"]["findings"] = [finding]
        send(desk, "respond", reply=reply)
        state = continuation(desk.book)["research_state"]
        claim, = state["claims"]
        self.assertTrue(claim["statement"].startswith(finding["statement"]))
        self.assertTrue(claim["statement"].endswith("borda_b = 12 points"))
        envelope = claim["envelope"]
        self.assertEqual(envelope["outcome"], dict(name="borda_b", unit="points"))
        number = envelope["assertion"]["value"]["number"]
        self.assertEqual(number["decimal"], "12")
        self.assertEqual(json.loads(envelope["scope"]["asserted"]["conditions"][-1].split("=", 1)[1]), reading)
        self.assertEqual(contribution(desk.book, state)["claims"], [claim])
        doc = pack(desk.book, desk.layout)
        self.assertEqual(json.loads(build_folder(doc)["research-state.json"])["research_state"], state)
        self.assertEqual(continuation(unpack(doc)[0])["research_state"], state)
        self.assertNotIn(finding["statement"], state["evidence"][0]["summary"])

    def test_findings_stay_with_their_checks_and_leave_the_receipts_intact(self):
        desk = self.desk
        send(desk, "turn", text="Compare", design=DESIGN)
        docs = [json.loads(tank(rate)["checks"][0]["request_json"])["document"] for rate in (3, 4)]
        send(desk, "respond", reply=batch(*docs))
        checks = deepcopy(desk.book["turns"][0]["checks"])
        findings = [dict(check=1, statement="At 4 L/s, the 20 L result exceeds the limit.", reading=None),
                    dict(check=0, statement="At 3 L/s, the 16 L result meets the limit.", reading=None)]
        reply = answer(discussion=False)
        reply["answer"]["findings"] = findings
        send(desk, "respond", reply=reply)
        state = continuation(desk.book)["research_state"]
        for i, claim in enumerate(state["claims"]):
            self.assertEqual(claim["statement"], findings[1 - i]["statement"])
            self.assertEqual(claim["envelope"]["assertion"]["value"],
                             dict(type="qualitative", text=claim["statement"]))
            self.assertEqual(state["sources"][i]["locator"], checks[i]["receipt_id"])
        self.assertEqual(desk.book["turns"][0]["checks"], checks)

    def test_invalid_finding_bindings_never_enter_a_live_or_imported_world(self):
        desk = self.desk
        send(desk, "turn", text="Measure", design=DESIGN)
        send(desk, "respond", reply=tank(3))
        reply = answer(discussion=False)
        reading = dict(row=0, case="baseline", display="volume")
        good = dict(check=0, statement="The final volume is below the limit.", reading=reading)
        for invalid in ([], [good, good], [good | dict(check=1)], [good | dict(statement=" ")],
                        *([good | dict(reading=reading | patch)] for patch in
                          [dict(row=-1), dict(row=1), dict(case="absent"), dict(display="lost")])):
            reply["answer"]["findings"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finding"):
                send(desk, "respond", reply=reply)
            self.assertFalse(continuation(desk.book)["continue_research"])
        reply["answer"]["findings"] = [good]
        send(desk, "respond", reply=reply)
        forged = deepcopy(desk.book)
        turn = forged["turns"][0]
        turn["answer"]["findings"][0]["reading"]["row"] = 42
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "finding"):
            unpack(forged)

    def test_a_saved_turn_with_fewer_findings_than_studies_opens_but_a_new_one_is_refused(self):
        from milfoil.workbench import inquiry_view
        from milfoil.world import claim_reader
        from test_causal_inquiry import QUESTION, conclusion, proposal, report

        other = self.desk
        send(other, "turn", text="Compare", design=DESIGN)
        docs = [json.loads(tank(rate)["checks"][0]["request_json"])["document"] for rate in (2, 3, 4, 5)]
        send(other, "respond", reply=batch(*docs))
        reply = answer(discussion=False)
        reply["answer"]["findings"] = [dict(check=0, statement="At 2 L/s the tank stays below the limit.",
                                            reading=None)]
        with self.assertRaisesRegex(ValueError, r"exactly one finding per experiment check: \[0, 1, 2, 3\]"):
            send(other, "respond", reply=reply)
        extra = deepcopy(other.book["turns"][0]["checks"][1:])

        # A turn saved by a path that never held it to the rule: four studies, one finding.
        path = self.home / "saved.sqlite"
        desk = Inquiry(path)
        send(desk, "turn", text=QUESTION)
        send(desk, "respond", reply=proposal())
        send(desk, "respond", reply=conclusion())
        book = deepcopy(desk.book)
        desk.db.close()
        turn = book["turns"][0]
        turn["checks"] += extra
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        stored = json.dumps(book)
        with closing(Inquiry(path).db) as db, db:
            db.execute("UPDATE inquiries SET body=? WHERE id=?", (stored, book["id"]))

        desk = Inquiry(path)
        self.addCleanup(desk.db.close)
        item = next(i for i in inquiry_view(desk.state())["open_tests"] if i["test"] == "0:early")
        self.assertNotIn("tried", item)
        claims = continuation(desk.book)["research_state"]["claims"]
        self.assertEqual(len(claims), 4)
        self.assertEqual(claims[0]["statement"], "Early leads under equal weights.")
        self.assertEqual([c["statement"][-4:] for c in claims[1:]], ["16 L", "20 L", "24 L"])
        claim_reader(desk.book).read("find", "early")
        self.assertEqual(desk.db.execute("SELECT body FROM inquiries").fetchone()[0], stored)

        # Repeated trials of its study still count.
        text = "Early arrived on time."
        send(desk, "turn", text=text)
        self.assertIn("0:early", [i["test"] for i in context_for(desk.book)["open_tests"]])
        send(desk, "respond", reply=report(text, "success"))
        send(desk, "respond", reply=conclusion())
        item = next(i for i in inquiry_view(desk.state())["open_tests"] if i["test"] == "0:early")
        self.assertEqual(item["tried"], dict(successes=1, total=1, reported=[text]))
        self.assertEqual(json.loads(desk.db.execute("SELECT body FROM inquiries").fetchone()[0])["turns"][0], turn)

    def test_canary_calculated_envelope_matches_state_archive_and_contribution(self):
        desk = self.desk
        send(desk, "turn", text="Measure", design=DESIGN)
        send(desk, "respond", reply=tank(3.0))
        # A run as a turn saved before an answer said what each chosen solver found records it, with no interpretation.
        with patch("milfoil.inquiry._found"):
            desk.update(dict(action="respond", revision=desk.revision, reply=answer(discussion=False)))
        state = continuation(desk.book)["research_state"]
        claim, = state["claims"]
        # Built from this receipt by canary.claim_envelopes.build at ea94705.
        expected = json.loads((Path(__file__).parent / "fixtures/canary-envelope-1.5.json").read_bytes())
        # The receipt IDs may vary across execution backends.
        expected["provenance"].update(evidence_ids=[state["evidence"][0]["id"]],
                                      source_ids=[state["sources"][0]["id"]])
        self.assertEqual(claim["envelope"], expected)
        self.assertTrue(claim["statement"].endswith("volume = 16 L"))
        self.assertEqual(contribution(desk.book, state)["claims"], [claim])
        doc = pack(desk.book, desk.layout)
        archive = json.loads(build_folder(doc)["research-state.json"])
        self.assertEqual(archive["research_state"]["claims"], [claim])
        older = json.loads(build_folder(doc | {"milfoil_version": "0.1.0.dev25+local"})["research-state.json"])
        self.assertTrue(older["research_state"]["claims"][0]["statement"].endswith("volume = 16.0 L"))

    def test_calculated_numbers_have_whole_spans_or_an_explicit_unknown(self):
        desk = self.desk
        send(desk, "turn", text="Measure", design=DESIGN)
        send(desk, "respond", reply=tank(3.0))
        check = deepcopy(desk.book["turns"][0]["checks"][0])
        prediction = check["response"]["result"]["result"]["rows"][0]["predictions"]["baseline"]
        for value, decimal in [(-0.0, "0"), (-1.25, "-1.25"), (1e-5, "0.00001")]:
            prediction["volume"] = value
            record = record_for(check, True)
            validate(record)
            number = record["claim"]["envelope"]["assertion"]["value"]["number"]
            self.assertEqual(number["decimal"], decimal)
            record["claim"]["statement"] = record["claim"]["statement"].replace(decimal + " L", decimal + "e2 L")
            with self.assertRaisesRegex(ValueError, "statement"):
                validate(record)
        prediction["volume"] = 1e-45
        record = record_for(check, True)
        validate(record)
        self.assertEqual(record["claim"]["envelope"]["assertion"]["value"]["number"]["state"], "unknown")

    def test_upstream_schema_and_receipt_links(self):
        schema = Path(chat.__file__).parent / "data/resolvent-1.5.json"
        self.assertEqual(sha256(schema.read_bytes()).hexdigest(),
                         "9338fc7b131d0cdf1b27e5796abcff8c8225cc89d79ff36616d82a2b1f8fe937")
        desk = self.desk
        send(desk, "turn", text="Run", design=DESIGN)
        send(desk, "respond", reply=tank(3))
        finish(desk)
        record = record_for(desk.book["turns"][0]["checks"][0], True)
        validate(record)
        for path, change in [(("claim", "class"), "invented"), (("evidence", "independent"), True),
                             (("source", "id"), "another"), (("claim", "statement"), "wrong number")]:
            forged = deepcopy(record)
            forged[path[0]][path[1]] = change
            with self.assertRaises(ValueError):
                validate(forged)
        state = continuation(desk.book)["research_state"]
        payload = contribution(desk.book, state)
        self.assertEqual(payload["schema_version"], "1.5")
        self.assertEqual(payload["claims"], state["claims"])
        self.assertIn(record["source"]["locator"], payload["method_metadata"]["parameters"])
        self.assertEqual(payload, contribution(unpack(pack(desk.book, desk.layout))[0], state))
        forged = deepcopy(desk.book)
        turn = forged["turns"][0]
        turn["answer"]["supersedes"] = ["other"]
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "active claim"):
            unpack(forged)

    def test_chat_outputs_only_fresh_claims_in_the_same_envelope(self):
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        turns = [prepare(DESIGN), tank(3.0), concluded(), answer()]
        self.enterContext(patch("milfoil.chat.codex_turn", side_effect=[Reply.model_validate(t) for t in turns]))

        def call(*args):
            with patch("sys.stdin", StringIO("Question")), redirect_stdout(StringIO()) as out:
                chat.main(["--thread", "test", *args])
            return json.loads(out.getvalue())

        first = call()
        self.assertEqual(len(first["claims"]), 1)
        self.assertIn("envelope", first["claims"][0])
        self.assertEqual(call()["claims"], [])
        state = call("--state")["research_state"]
        contribution = call("--contribution")
        for key in ("claims", "evidence", "sources"):
            self.assertEqual(first[key], state[key])
            self.assertEqual(first[key], contribution[key])

    def test_cli_reopens_only_the_bound_chat_and_never_reads_the_last_other_thread(self):
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        contexts = []

        def respond(context):
            contexts.append(context)
            return Reply.model_validate(answer())

        def call(name, *args):
            with patch.dict("os.environ", CODEX_THREAD_ID=name), patch("sys.stdin", StringIO(name + " marker")), \
                    patch("milfoil.chat.codex_turn", side_effect=respond), redirect_stdout(StringIO()) as out:
                chat.main(list(args))
            return json.loads(out.getvalue())

        call("alpha")
        state = call("alpha", "--state")
        call("beta")
        call("alpha")
        self.assertEqual([c["continue_research"] for c in contexts], [False, False, True])
        self.assertNotIn("alpha marker", json.dumps(contexts[1]))
        self.assertNotIn("beta marker", json.dumps(contexts[2]))
        self.assertEqual(state["research_state"], contexts[2]["research_state"])
        self.assertEqual(len(list(self.home.glob("**/threads.sqlite"))), 1)
        self.assertFalse(call("gamma", "--state")["continue_research"])
        self.assertEqual(call("alpha", "--contribution")["claims"], [])
