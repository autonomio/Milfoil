"""Ordinary reports update private Resolvent records without becoming simulation evidence."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from milfoil import _answers, claim_store
from milfoil.causal_memory import CausalHistory
from milfoil.inquiry import Inquiry, codex_turn, context_for
from milfoil.portable import pack, unpack
from milfoil.resolvent import contribution
from milfoil.workbench import inquiry_view
from milfoil.world import claim_reader, continuation
from test_causal_inquiry import report
from test_inquiry import automatic, codex_calls, fake_codex, send, wait_for_answer, without_lenses


TIMING = "The handoff happens too late."
OWNERSHIP = "Responsibility is unclear."
FIRST = "An earlier handoff resolved the delay."
SECOND = "The delay persisted until we assigned an owner."


def proposal(first=TIMING, second=OWNERSHIP, test="Try an earlier handoff."):
    reply = automatic()
    predictions = {TIMING: "The delay disappears.", OWNERSHIP: "The delay persists."}
    reply["answer"]["contrast"] = dict(explanation=first, alternative=second, test=test,
                                       predictions=dict(explanation=predictions[first], alternative=predictions[second]))
    return reply


def result(quote=FIRST, outcome="explanation", turn=1):
    return report(quote, outcome, turn=turn, check=None, test=None) | proposal(
        OWNERSHIP, TIMING, "Repeat the earlier handoff with another team.")


class CausalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.desk = Inquiry()
        self.addCleanup(self.desk.db.close)

    def submit(self, text, reply):
        send(self.desk, "turn", text=text)
        send(self.desk, "respond", reply=reply)

    def models(self):
        return inquiry_view(self.desk.state())["causal_models"]

    def read(self, op, query, **options):
        book = self.desk.book
        page = claim_store.read(self.desk.db, book["id"], op, query, **options)
        self.assertEqual(page, claim_reader(book).read(op, query, **options))
        return page

    def test_native_forecasts_and_report_survive_change_of_topic(self):
        self.assertEqual(sha256(Path(_answers.__file__).read_bytes()).hexdigest(),
                         "d9f3c4cdd737e502cb9f5601b1785f034a5456191469452fd520bfb9fb27dd98")
        home = fake_codex(self, *(dict(reply=r) for r in (proposal(), result(), automatic(), automatic())))
        desk = Inquiry(responder=codex_turn)
        self.addCleanup(desk.db.close)
        for text in ("What causes the delays?", "Private aside. " + FIRST, "Another topic", "Plan tomorrow's shift"):
            send(desk, "turn", text=text)
            book = wait_for_answer(desk)
            self.assertEqual(book["phase"], "ready", book["error"])
        calls = codex_calls(home)
        self.assertIn("predictions", calls[0]["schema"]["$defs"]["_Contrast"]["required"])
        memory = json.loads(calls[-1]["prompt"].splitlines()[-1])
        latest, earlier = memory["causal_models"]
        self.assertEqual(earlier["report"]["quote"], FIRST)
        self.assertNotIn("Private aside", json.dumps(memory))
        self.assertEqual(earlier["explanation"]["prediction"], "The delay disappears.")
        self.assertEqual(latest["alternative"]["standing"], "favored")
        self.assertEqual(latest["explanation"]["standing"], "challenged")
        self.assertEqual([t["turn"] for t in memory["open_tests"]], [2])
        state = continuation(book)["research_state"]
        self.assertFalse(state["claims"])
        self.assertNotIn(FIRST, json.dumps(contribution(book, state)))

    def test_report_and_interpretation_have_distinct_sources_and_joint_premises(self):
        self.submit("Why?", proposal())
        self.submit(FIRST, result())
        _, model = self.models()
        observation = model["report"]["id"]
        assessment = model["report"]["assessment"]
        self.assertIn(observation, [r["id"] for r in self.read("find", "resolved")["items"]])
        detail = json.loads(self.read("inspect", observation)["text"])
        self.assertEqual(detail["source"]["kind"], "conversation")
        self.assertEqual(detail["source"]["excerpt"], FIRST)
        self.assertFalse(detail["evidence"]["independent"])
        self.assertEqual(detail["claim"]["class"], "observed_fact")
        self.assertNotIn("answers", detail["claim"])
        decision = json.loads(self.read("inspect", assessment)["text"])
        self.assertEqual(decision["claim"]["class"], "derived_inference")
        self.assertEqual(decision["claim"]["answers"][0]["values"], ["The delay disappears."])
        self.assertEqual(decision["source"]["kind"], "model")
        premises = {r["id"] for r in self.read("expand", assessment)["items"] if r["direction"] == "outgoing"}
        self.assertEqual(premises, {observation, model["explanation"]["forecast_id"],
                                    model["alternative"]["forecast_id"]})

    def test_disagreement_is_preserved_and_inconclusive_reports_cast_no_vote(self):
        self.submit("Why?", proposal())
        self.submit(FIRST, result())
        self.submit(SECOND, result(SECOND, "explanation", turn=2))
        text = "We could not tell whether the delay changed."
        self.submit(text, result(text, "inconclusive", turn=3))
        models = self.models()
        self.assertEqual({m["explanation"]["standing"] for m in models}, {"mixed"})
        self.assertEqual(models[1]["report"]["outcome"], "inconclusive")
        self.assertEqual(models[3]["report"]["quote"], FIRST)
        book = unpack(pack(self.desk.book, self.desk.layout))[0]
        self.assertEqual(list(reversed(CausalHistory(book["turns"]).active().values())), models)
        send(self.desk, "fork", layout=dict(focus=1))
        self.assertEqual(self.models()[0]["alternative"]["standing"], "favored")
        self.assertEqual(self.read("find", "persisted")["total"], 0)

    def test_retraction_reopens_test_and_retires_dependent_comparisons(self):
        self.submit("Why?", proposal())
        self.submit(FIRST, result())
        self.submit(SECOND, result(SECOND, "explanation", turn=2))
        model = self.models()[-1]
        key = model["report"]["id"]
        correction = automatic()
        correction["answer"]["supersedes"] = [key]
        self.submit("Disregard the first report.", correction)
        original, = self.models()
        self.assertNotIn("report", original)
        self.assertEqual(original["explanation"]["standing"], "unresolved")
        self.assertEqual(inquiry_view(self.desk.state())["open_tests"][0]["turn"], 1)
        with self.assertRaises(ValueError):
            self.read("inspect", key)
        self.assertEqual(self.read("inspect", key, include_retired=True)["state"], "retired")
        self.assertEqual(self.read("find", "resolved")["total"], 0)
        self.assertEqual(self.read("find", "persisted")["total"], 0)
        unpack(pack(self.desk.book, self.desk.layout))

    def test_same_message_correction_replaces_the_report_once(self):
        self.submit("Why?", proposal())
        self.submit(FIRST, result())
        old = self.models()[-1]["report"]["id"]
        corrected = result(SECOND, "alternative")
        corrected["answer"]["supersedes"] = [old]
        self.submit("Correction. " + SECOND, corrected)
        current, previous = self.models()
        self.assertEqual(current["explanation"]["standing"], "favored")
        self.assertEqual(previous["report"]["quote"], SECOND)
        self.assertNotEqual(previous["report"]["id"], old)
        unpack(pack(self.desk.book, self.desk.layout))

    def test_transfer_is_provisional_and_depends_on_the_original_assessment(self):
        self.submit("Why?", proposal())
        self.submit(FIRST, result())
        prior = self.models()[-1]["report"]
        another = proposal(test="Try moving the inventory handoff earlier.")
        another["answer"]["contrast"]["based_on_reports"] = [prior["id"]]
        self.submit("Should we change the inventory handoff too?", another)
        transferred = self.models()[0]
        self.assertEqual(transferred["root"], 3)
        self.assertEqual(transferred["explanation"]["standing"], "unresolved")
        self.assertIn(prior["assessment"], [i["id"] for i in
                      self.read("expand", transferred["alternative"]["id"])["items"]])
        correction = automatic()
        correction["answer"]["supersedes"] = [prior["id"]]
        self.submit("That earlier report was wrong.", correction)
        self.assertEqual([m["turn"] for m in self.models()], [1])
        send(self.desk, "turn", text="Use that again")
        with self.assertRaisesRegex(ValueError, "active earlier reports"):
            send(self.desk, "respond", reply=another)

    def test_previous_index_backfills_older_contrasts_on_first_read(self):
        self.submit("Why?", proposal())
        db = self.desk.db
        with db:
            db.execute("ALTER TABLE claim_views DROP COLUMN models")
            for name in ("claim_edges", "claim_terms", "claim_docs"):
                db.execute("DELETE FROM " + name)
            db.execute("UPDATE claim_views SET amount=0")
        self.assertEqual(self.read("find", "persists")["total"], 1)
        self.assertEqual(self.read("find", "")["total"], 4)

    def test_invalid_predictions_and_wrong_corrections_never_commit(self):
        send(self.desk, "turn", text="What is happening?")
        for value in ("", " The delay disappears. "):
            bad = proposal()
            bad["answer"]["contrast"]["predictions"]["alternative"] = value
            with self.assertRaisesRegex(ValueError, "distinct observable"):
                send(self.desk, "respond", reply=bad)
        send(self.desk, "respond", reply=proposal())
        send(self.desk, "turn", text="Correction")
        before = deepcopy(self.desk.book)
        for key in ("C-unknown", self.models()[0]["alternative"]["id"]):
            wrong = automatic()
            wrong["answer"]["supersedes"] = [key]
            with self.assertRaisesRegex(ValueError, "active reports"):
                send(self.desk, "respond", reply=wrong)
        self.assertEqual(before, self.desk.book)

    def test_infeasible_test_remains_an_open_question_without_an_observation_slot(self):
        reply = proposal(test="No safe comparison is available.")
        reply["answer"]["contrast"]["predictions"] = None
        self.submit("Why?", reply)
        self.assertNotIn("open_tests", inquiry_view(self.desk.state()))
        self.assertEqual(self.models()[0]["explanation"]["standing"], "unresolved")

    def test_legacy_comparison_has_no_retroactive_forecasts_and_memory_is_bounded(self):
        old = proposal()
        del old["answer"]["contrast"]["predictions"]
        self.submit("Why?", old)
        self.submit(FIRST, result())
        self.assertNotIn("forecast_id", self.models()[-1]["alternative"])
        large = proposal(test="x" * 25000)
        self.submit("Other", large)
        send(self.desk, "turn", text="Revisit")
        context = context_for(self.desk.book)
        self.assertTrue(context["causal_models_omitted"])
        self.assertTrue(self.read("find", "resolved")["items"])
