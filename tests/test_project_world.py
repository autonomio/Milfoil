"""A thread can start from a project's Resolvent world model and build on its claims."""

from contextlib import closing, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from milfoil import chat
from milfoil.inquiry import Recall, Reply, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.project_world import VIEW_BYTES, ProjectWorld
from milfoil.sync import chat_database
from milfoil.world import WORLD_BYTES, claim_reader, continuation, size
from test_causal_inquiry import QUESTION, conclusion, proposal, report
from test_inquiry import answer, without_lenses
from test_research_turn import prepare
from test_thread_world import DESIGN, tank


def key(kind, n):
    return f"{kind}-{n:032x}"


OUTFLOW, PAINT = key("C", 1), key("C", 2)


def exported(*statements, revision="a" * 40, locators={}, withdrawn=(), premises={}):
    """The parts of Resolvent's research-state export that a thread reads."""
    ids = [key("C", n) for n in range(1, len(statements) + 1)]
    return dict(
        kind="resolvent.research-state", repository="demo/tanks", build=dict(source_revision=revision),
        claims=[dict(id=c, statement=text, uncertainty="medium", evidence_ids=[key("E", n)],
                     state="withdrawn" if c in withdrawn else "active", **{"class": "derived_inference"})
                for n, (c, text) in enumerate(zip(ids, statements), 1)],
        evidence=[dict(id=key("E", n), claim_ids=[c], source_ids=[key("S", n)], premise_claim_ids=premises.get(c, []))
                  for n, c in enumerate(ids, 1)],
        sources=[dict(id=key("S", n), locator=locators.get(c, f"report {n}")) for n, c in enumerate(ids, 1)],
        questions=[dict(id=key("Q", 1), state="open", question="How large must the tank be?", claim_ids=[])])


STATEMENTS = ("The tank outflow stays at 2 L/s.", "The paint is blue.")


def find(query):
    return Recall(operation="find", query=query, offset=0, include_retired=False)


def concluded(*premises):
    reply = answer(discussion=False)
    reply["answer"]["findings"] = [dict(check=0, statement="The tank stays below its limit.", reading=None,
                                        premise_claim_ids=list(premises))]
    return reply


class ProjectWorldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        self.contexts = []

    def call(self, *args, replies=(), world=None, text="Does the tank outflow hold?"):
        replies = iter(replies)

        def respond(context):
            self.contexts.append(deepcopy(context))
            reply = next(replies)
            return reply if isinstance(reply, Recall) else Reply.model_validate(reply)

        if world:
            path = self.home / "world.json"
            path.write_text(json.dumps(world))
            args = ("--world", str(path), *args)
        with (patch("sys.stdin", StringIO(text)), patch("milfoil.chat.codex_turn", side_effect=respond),
              redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as self.errors):
            chat.main(["--thread", "test", *args])
        return json.loads(out.getvalue())

    def start(self, *premises, rate=3, **options):
        return self.call(replies=[prepare(DESIGN), tank(rate), concluded(*premises)],
                         world=exported(*STATEMENTS, **options))

    def book(self):
        with closing(sqlite3.connect(chat_database())) as db:
            return json.loads(db.execute("SELECT body FROM inquiries").fetchone()[0])

    def test_a_new_thread_starts_from_the_project_and_its_finding_rests_on_a_project_claim(self):
        first = self.start(OUTFLOW)
        opening = self.contexts[0]
        self.assertTrue(opening["continue_research"])
        world = opening["research_state"]["world"]
        self.assertEqual([c["id"] for c in world["claims"]], [OUTFLOW, PAINT])
        self.assertEqual((world["repository"], world["revision"]), ("demo/tanks", "a" * 40))
        self.assertEqual((world["omitted"], world["unexported"]), (False, 0))
        self.assertEqual(world["questions"], ["How large must the tank be?"])
        self.assertEqual(opening["research_state"]["claims"], [])
        # Only this turn's calculation is fresh. The project claim stays a premise.
        self.assertEqual(len(first["claims"]), 1)
        self.assertEqual(first["evidence"][0]["premise_claim_ids"], [OUTFLOW])
        self.assertEqual(first["world"]["claims"], {OUTFLOW: STATEMENTS[0]})
        run, = self.call("--contribution", "--by-turn")
        self.assertEqual(run["evidence"][0]["premise_claim_ids"], [OUTFLOW])
        self.assertEqual([c["id"] for c in run["claims"]], [first["claims"][0]["id"]])
        self.assertEqual(run["method_metadata"]["world"],
                         {k: first["world"][k] for k in ("repository", "revision", "state_id")})

    def test_the_saved_thread_reads_without_its_project(self):
        finding = self.start(OUTFLOW)["claims"][0]["id"]
        state = self.call("--state")["research_state"]
        self.assertEqual([c["id"] for c in state["claims"]], [finding])
        self.assertEqual(state["world"]["claims"], [dict(id=OUTFLOW, statement=STATEMENTS[0])])
        book, _, _ = unpack(pack(self.book(), dict(page="current", focus=None, inspect={})))
        self.assertEqual(continuation(book)["research_state"], state)
        for operation, query in [("--find", "tank"), ("--expand", finding), ("--expand", OUTFLOW)]:
            page = self.call(operation, query)
            self.assertEqual(page, claim_reader(book).read(operation[2:], query))
            self.assertTrue(page["items"])
        for change, reason in [(dict(claims={OUTFLOW: STATEMENTS[0], PAINT: STATEMENTS[1]}), "no finding relies on"),
                               (dict(withdrawn=[PAINT]), "still held")]:
            forged = deepcopy(book)
            turn = forged["turns"][0]
            turn["world"].update(change)
            turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                unpack(forged)

    def test_each_turn_sees_the_current_project_without_repeating_its_own_findings(self):
        first = self.start()
        with self.assertRaises(SystemExit):
            self.call(replies=[answer()])
        self.assertIn("Supply its current state with --world", self.errors.getvalue())
        # The next export carries this thread's admitted finding and one from another chat.
        world = exported(*STATEMENTS, "The tank stays below its limit.", "The tank inlet is shut.", revision="b" * 40,
                         locators={key("C", 3): first["sources"][0]["locator"]})
        self.call(replies=[answer()], world=world, text="Continue")
        state = self.contexts[-1]["research_state"]
        self.assertEqual({c["id"] for c in state["world"]["claims"]}, {OUTFLOW, PAINT, key("C", 4)})
        self.assertEqual([c["id"] for c in state["claims"]], [first["claims"][0]["id"]])
        self.assertEqual(state["world"]["revision"], "b" * 40)
        self.assertEqual([t["world"]["revision"][0] for t in self.book()["turns"]], ["a", "b"])

    def test_each_turn_is_a_run_and_a_correction_returns_the_same_run_without_the_claim(self):
        world = exported(*STATEMENTS)
        claims = []
        for rate, premises in ((3, []), (4, lambda: claims[:1]), (5, [])):
            replies = [prepare(DESIGN), tank(rate), concluded(*(premises() if callable(premises) else premises))]
            claims.append(self.call(replies=replies, world=world, text=f"Rate {rate}?")["claims"][0]["id"])
        first, second, third = self.call("--contribution", "--by-turn")
        self.assertEqual([len(run["claims"]) for run in (first, second, third)], [1, 1, 1])
        self.assertEqual([run["parent_run_id"] for run in (first, second, third)], [None, first["id"], second["id"]])
        self.assertEqual(second["evidence"][0]["premise_claim_ids"], [f"{first['id']}#{claims[0]}"])
        self.assertEqual([run["title"] for run in (first, second, third)], ["Rate 3?", "Rate 4?", "Rate 5?"])
        # Retiring the first finding also takes the one that rests on it. The third is untouched.
        reply = answer(discussion=True)
        reply["answer"]["supersedes"] = claims[:1]
        self.call(replies=[reply], world=world, text="The first rate was wrong")
        corrected = self.call("--contribution", "--by-turn")
        self.assertEqual([run["id"] for run in corrected], [first["id"], second["id"], third["id"]])
        self.assertEqual([len(run["claims"]) for run in corrected], [0, 0, 1])
        self.assertTrue(corrected[0]["handoff"]["no_claims_reason"])
        self.assertEqual(corrected[2], third)

    def test_a_finding_the_project_withdrew_leaves_its_own_thread(self):
        first = self.start()
        own = key("C", 3)
        world = exported(*STATEMENTS, "The tank stays below its limit.", withdrawn=[own],
                         locators={own: first["sources"][0]["locator"]})
        merged = exported(*STATEMENTS, "The tank stays below its limit.", "Merged.", withdrawn=[own],
                          locators=dict.fromkeys((own, key("C", 4)), first["sources"][0]["locator"]))
        # Another active claim that keeps the calculation also keeps the finding.
        self.assertFalse({first["claims"][0]["id"]} & ProjectWorld(merged).withdrawn)
        self.call(replies=[answer()], world=world, text="Continue")
        self.assertEqual(self.contexts[-1]["research_state"]["claims"], [])
        # Its run follows the project, so sending it again cannot bring the claim back.
        self.assertEqual([len(run["claims"]) for run in self.call("--contribution", "--by-turn")], [0])
        # Once withdrawn here, a better wording of the same calculation arrives as a project claim.
        self.call(replies=[answer()], world=merged, text="Continue again")
        state = self.contexts[-1]["research_state"]
        self.assertEqual((state["claims"], state["world"]["withdrawn"]), ([], []))
        self.assertIn(key("C", 4), [c["id"] for c in state["world"]["claims"]])
        # Repeating the calculation makes the finding the thread's own again.
        self.start()
        self.call(replies=[answer()], world=merged, text="Continue once more")
        state = self.contexts[-1]["research_state"]
        self.assertEqual([c["id"] for c in state["claims"]], [first["claims"][0]["id"]])
        self.assertNotIn(key("C", 4), [c["id"] for c in state["world"]["claims"]])

    def test_recall_names_an_admitted_finding_once(self):
        first = self.start()
        finding, copy, built = first["claims"][0]["id"], key("C", 3), key("C", 4)
        world = exported(*STATEMENTS, "The tank stays below its limit.", "The tank needs no valve.",
                         locators={copy: first["sources"][0]["locator"]}, premises={built: [copy]})
        links = Recall(operation="expand", query=finding, offset=0, include_retired=False)
        record = Recall(operation="inspect", query=copy, offset=0, include_retired=False)
        self.call(replies=[find("tank"), links, record, answer()], world=world, text="Continue")
        found, linked, asked = self.contexts[-1]["recalled"]
        self.assertEqual({c["id"] for c in found["items"]}, {finding, OUTFLOW, built})
        # What another chat built on the project's copy leads to the thread's own finding.
        self.assertEqual([c["id"] for c in linked["items"]], [built])
        self.assertEqual(json.loads(asked["text"])["claim"], world["claims"][2])

    def test_a_withdrawn_project_claim_retires_the_findings_that_rest_on_it(self):
        finding = self.start(OUTFLOW)["claims"][0]["id"]
        world = exported(*STATEMENTS, revision="b" * 40, withdrawn=[OUTFLOW])
        self.call(replies=[find("tank"), answer()], world=world, text="Continue")
        state = self.contexts[-1]["research_state"]
        self.assertEqual(state["claims"], [])
        self.assertTrue(state["coverage"]["omitted"])
        self.assertEqual([c["id"] for c in state["world"]["claims"]], [PAINT])
        self.assertEqual({c["id"]: c["statement"] for c in state["world"]["withdrawn"]},
                         {OUTFLOW: STATEMENTS[0], finding: "The tank stays below its limit."})
        self.assertEqual(self.contexts[-1]["recalled"][0]["items"], [])
        # The thread remembers, so later reads, exports and archives need no project file.
        history = self.call("--find", "tank", "--include-retired")
        self.assertEqual({c["id"]: c["state"] for c in history["items"]}, {finding: "retired", OUTFLOW: "retired"})
        self.assertEqual(claim_reader(self.book()).read("find", "tank", include_retired=True), history)
        saved = self.call("--state")["research_state"]
        self.assertEqual((saved["claims"], saved["world"]["claims"]), ([], []))
        self.assertEqual(saved["world"]["withdrawn"], [OUTFLOW])
        self.assertEqual([len(run["claims"]) for run in self.call("--contribution", "--by-turn")], [0])
        unpack(pack(self.book(), dict(page="current", focus=None, inspect={})))
        # The project finds new support for its claim, and a new finding can rest on it again.
        again = self.start(OUTFLOW, rate=4, revision="c" * 40)["claims"][0]["id"]
        self.assertEqual(self.contexts[-1]["research_state"]["world"]["withdrawn"], [])
        found = self.call("--find", "tank")
        self.assertEqual({c["id"] for c in found["items"]}, {finding, again, OUTFLOW})
        self.assertEqual(claim_reader(self.book()).read("find", "tank"), found)

    def test_a_finding_returns_to_its_run_with_the_project_claim_it_rests_on(self):
        first = self.start(OUTFLOW)["claims"][0]["id"]
        self.call(replies=[answer()], world=exported(*STATEMENTS, withdrawn=[OUTFLOW]), text="Continue")
        self.assertEqual([len(run["claims"]) for run in self.call("--contribution", "--by-turn")], [0])
        second = self.start(OUTFLOW, rate=4)["claims"][0]["id"]
        third = self.start(first, rate=5)["claims"][0]["id"]
        runs = self.call("--contribution", "--by-turn")
        self.assertEqual([[c["id"] for c in run["claims"]] for run in runs], [[first], [second], [third]])
        self.assertEqual(runs[2]["evidence"][0]["premise_claim_ids"], [f"{runs[0]['id']}#{first}"])

    def test_a_desk_without_the_project_knows_what_an_unfinished_turn_lost(self):
        self.start(OUTFLOW)
        with self.assertRaises(SystemExit):
            self.call(world=exported(*STATEMENTS, withdrawn=[OUTFLOW]), text="Continue")
        self.assertEqual(context_for(self.book())["research_state"]["claims"], [])

    def lose_study(self):
        """Propose a trial. Return the project's state once it has withdrawn the study behind it."""
        study = self.call(replies=[proposal(), conclusion()], world=exported(*STATEMENTS), text=QUESTION)
        own = key("C", 3)
        return exported(*STATEMENTS, "Early leads.", withdrawn=[own], locators={own: study["sources"][0]["locator"]})

    def test_a_study_the_project_withdrew_has_no_open_test(self):
        world, said = self.lose_study(), "Early was late. Now what?"
        # An updated study would rest on the withdrawn finding, so no answer could follow.
        self.call(replies=[report("Early was late."), answer()], world=world, text=said)
        self.assertNotIn("open_tests", self.contexts[-2])
        self.assertIn("open test", self.contexts[-1]["correction"])

    def test_a_retry_drops_the_update_of_a_study_withdrawn_meanwhile(self):
        world, said = self.lose_study(), "Early was late. Now what?"
        with self.assertRaises(SystemExit):
            self.call(replies=[report("Early was late.")], world=exported(*STATEMENTS), text=said)
        self.assertTrue(self.book()["turns"][-1]["checks"])
        self.call("--retry", replies=[answer()], world=world)
        _, turn = self.book()["turns"]
        self.assertEqual((turn["input"], turn["checks"], "follow_up" in turn), (said, [], False))

    def test_project_claims_left_without_support_are_not_offered(self):
        # The project still lists claims 3 and 4 as active. Claim 5 keeps a second line of evidence.
        rests = {key("C", 3): [OUTFLOW], key("C", 4): [key("C", 3)], key("C", 5): [OUTFLOW]}
        world = exported(*STATEMENTS, "Rests on it.", "Rests on that.", "Has more.", withdrawn=[OUTFLOW], premises=rests)
        world["claims"][4]["evidence_ids"].append(key("E", 2))
        self.assertEqual(ProjectWorld(world).claims.keys(), {PAINT, key("C", 5)})

    def test_rare_shared_words_rank_above_common_ones(self):
        statements = [f"The level of the tank at site {n} is the same as the level of the other tank." for n in range(50)]
        world = ProjectWorld(exported(*statements, "Valve corrosion."))
        near = world.view("What is the effect of corrosion on the level of the tank?", [])["claims"][0]
        self.assertEqual(near["statement"], "Valve corrosion.")

    def test_the_order_of_the_file_counts_too(self):
        # A project lists its best guesses first. Some share no word with the request.
        crowd = [f"Tank reading {n} at site {n}. " + "x" * 400 for n in range(1000)]
        best_first = exported(*crowd, "Quartz valve leaks.")
        best_first["claims"].reverse()
        shown = ProjectWorld(best_first).view("Tank reading at site 7", [])["claims"]
        self.assertEqual([c["id"] for c in shown[:2]], [key("C", 8), key("C", 1001)])
        # Resolvent's own export is in ID order, which says nothing about the request.
        by_id = ProjectWorld(exported("Quartz valve leaks.", *crowd)).view("Tank reading at site 7", [])["claims"]
        self.assertNotIn(key("C", 1), {c["id"] for c in by_id})

    def test_only_claims_the_worker_saw_can_support_a_finding(self):
        world = exported(*STATEMENTS)
        self.call(replies=[prepare(DESIGN), tank(3), concluded(key("C", 9)), concluded()], world=world)
        self.assertIn("recall", self.contexts[-1]["correction"])
        reply = concluded()
        reply["answer"]["supersedes"] = [OUTFLOW]
        self.call(replies=[prepare(DESIGN), tank(4), reply, concluded()], world=world)
        self.assertIn("this thread", self.contexts[-1]["correction"])

    def test_a_large_world_stays_within_the_view_and_recall_reaches_the_rest(self):
        statements = [f"Tank reading {n} at site {n}. " + "x" * 400 for n in range(1000)] + ["Quartz valve leaks."]
        valve = key("C", 1001)
        part = exported(*statements) | dict(coverage=dict(omitted_record_counts=dict(claims=12)))
        self.call(replies=[find("leaks"), prepare(DESIGN), tank(3), concluded(valve)], world=part,
                  text="Tank reading at site 7")
        world = self.contexts[0]["research_state"]["world"]
        self.assertEqual((world["omitted"], world["unexported"]), (True, 12))
        self.assertLessEqual(size(world["claims"]), VIEW_BYTES)
        self.assertLessEqual(size(self.contexts[0]["research_state"]), WORLD_BYTES)
        self.assertEqual(world["claims"][0]["id"], key("C", 8))
        self.assertNotIn(valve, {c["id"] for c in world["claims"]})
        self.assertEqual(self.book()["turns"][0]["world"]["claims"], {valve: statements[-1]})

    def test_a_thread_stays_with_its_project_even_under_a_new_name(self):
        self.start(OUTFLOW)
        moved = exported(*STATEMENTS, withdrawn=[OUTFLOW]) | dict(repository="example/tanks")
        other = moved | dict(claims=moved["claims"][1:], repository="demo/pumps")
        with self.assertRaises(SystemExit):
            self.call(replies=[answer()], world=other)
        for part in ("demo/tanks", "demo/pumps", "another --thread"):
            self.assertIn(part, self.errors.getvalue())
        self.assertEqual(len(self.book()["turns"]), 1)
        # The claims this thread relies on show that it is the same project, whatever their state.
        for world in (moved, exported(*STATEMENTS) | dict(repository="example/tanks")):
            self.call(replies=[answer()], world=world, text="Continue")
        self.assertEqual([t["world"]["repository"] for t in self.book()["turns"]],
                         ["demo/tanks", "example/tanks", "example/tanks"])

    def test_a_new_name_alone_does_not_show_the_same_project(self):
        self.start()
        with self.assertRaises(SystemExit):
            self.call(replies=[answer()], world=exported(*STATEMENTS) | dict(repository="example/tanks"))
        self.assertIn("another --thread", self.errors.getvalue())

    def test_an_empty_world_is_refused(self):
        # A shell passes one when the variable that names the file is unset.
        for action in ((), ("--find", "tank")):
            with self.subTest(action), self.assertRaises(SystemExit):
                self.call("--world", "", *action, replies=[answer()])
            self.assertIn("after --world", self.errors.getvalue())
        self.assertEqual(self.contexts, [])

    def test_a_file_that_is_not_a_world_model_is_refused(self):
        renamed, unsure, untyped = (exported(*STATEMENTS) for _ in range(3))
        renamed["claims"][0]["id"] = "claim 1"
        del unsure["claims"][0]["uncertainty"], untyped["claims"][0]["class"]
        for state in ({}, [], dict(claims=[]), exported(*STATEMENTS) | dict(build={}), renamed, unsure, untyped,
                      exported(*STATEMENTS) | dict(repository=None), exported(*STATEMENTS, revision="main")):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "Resolvent world model"):
                ProjectWorld(state)


if __name__ == "__main__":
    unittest.main()
