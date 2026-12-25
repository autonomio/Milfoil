"""Causal questions through ordinary automatic and attached inquiries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formalgen.inference import Investigation
from milfoil.inquiry import Inquiry, Reply, codex_turn, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import inquiry_view
from milfoil.world import continuation

from test_inquiry import automatic, codex_calls, fake_codex, look, reading, send, wait_for_answer, without_lenses


QUESTION = "We shipped on time on 8/10 early, 7/10 split and 1/10 late shifts. Which shift should we use?"


def proposal(objective="decision", **overrides):
    actions = [dict(name=name, successes=count, total=10)
               for name, count in zip(("early", "split", "late"), (8, 7, 1))]
    spec = dict(outcome="On time", basis="observed", actions=actions, objective=objective)
    setup = dict(lenses=[], solvers=[], rubric="One on-time shipment",
                 basis="Compare the reported shifts under selection and transfer.", intervention=spec)
    return dict(prepare=setup | overrides, checks=[], answer=None)


def illustrated():
    """A study of counts made up for illustration, with the solver the turn chooses beside it."""
    setup = proposal(solvers=["sympy"])
    setup["prepare"]["intervention"]["basis"] = "illustrative"
    return setup


# What SymPy works out beside the study: the early shift's share on time stays above the late shift's over the ranges
# ten shipments of each allow.
GAP = dict(checks=[dict(purpose="Does the early shift stay ahead of the late one?", request_json=json.dumps(dict(
    version="milfoil/v1", operation="evaluate", claims=[dict(id="gap", parameters=dict(model=dict(
        quantities=dict(early=dict(low=0.7, high=0.9), late=dict(low=0.05, high=0.2)), result="gap",
        formula="early - late", claim=[">", 0])), stages=[dict(solvers=["sympy"])])])))], answer=None)
GAP_SAID = dict(check=1, statement="SymPy finds the early shift's share on time above the late one's over their ranges.",
                reading=None)


def conclusion(actions=("early", "split", "late"), found=()):
    reply = automatic(discussion=False)
    reply["answer"].update(through=[reading("causation", 0, actions[0], dict.fromkeys(actions, ""))],
                           title="Try the early shift", insight="A late shipment would favor switching.",
                           findings=[dict(check=0, statement="Early leads under equal weights.", reading=None), *found])
    return reply


def report(quote, outcome="failure", turn=1, check=0, test="0:early", trials=None):
    item = dict(turn=turn, check=check, test=test, quote=quote, outcome=outcome)
    if trials:
        item.update(outcome=None, trials=dict(zip(("successes", "total"), trials)))
    return dict(checks=[], answer=None, follow_up=item)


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
        self.assertLessEqual({"outcome", "trials"}, set(calls[0]["schema"]["$defs"]["_FollowUp"]["required"]))
        prompts = [json.loads(c["prompt"].splitlines()[-1]) for c in calls]
        item, = prompts[2]["open_tests"]
        self.assertEqual(item["test"], "0:early")
        self.assertNotIn(QUESTION, json.dumps(item))
        self.assertEqual(prompts[3]["follow_up"]["previous"], item)
        again, split = prompts[4]["open_tests"]
        self.assertEqual((again["test"], again["recommended"]), ("0:early", True))
        self.assertEqual(again["tried"], dict(successes=0, total=1, reported=[quote]))
        self.assertEqual((split["test"], split["recommended"]), ("0:split", False))
        self.assertNotIn("tried", split)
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
        item, = inquiry_view(desk.state())["open_tests"]
        self.assertEqual(item["tried"], dict(successes=1, total=1, reported=[text]))
        # The study from the first turn is closed. The same words are not a second trial of the updated one.
        for turn, error in ((1, "open test"), (2, "Already reported")):
            send(desk, "turn", text=text)
            with self.assertRaisesRegex(ValueError, error):
                send(desk, "respond", reply=report(text, "success", turn))
            look(desk)
            send(desk, "respond", reply=automatic(discussion=False))
        send(desk, "turn", text=f"Remember? {text}")
        with self.assertRaisesRegex(ValueError, "Already reported"):
            send(desk, "respond", reply=report(text, "success", 2))
        look(desk)
        send(desk, "respond", reply=automatic(discussion=False))
        send(desk, "fork", layout=dict(focus=0))
        self.assertEqual(inquiry_view(desk.state())["open_tests"][0]["test"], "0:early")

    def tell(self, desk, text, turn=None, **result):
        send(desk, "turn", text=text)
        send(desk, "respond", reply=report(text, turn=turn or len(desk.book["turns"]) - 1, **result))
        receipt = desk.book["turns"][-1]["checks"][0]["response"]["result"]
        send(desk, "respond", reply=conclusion(list(receipt["plan"]["displays"])))
        return receipt

    def test_more_trials_of_one_action_add_up_one_by_one_or_together(self):
        desk = self.completed()
        self.tell(desk, "Early was late.")
        self.tell(desk, "Early again, on time.", outcome="success")
        # Split was the best untried test after the first failure. It can report although the advice has moved on.
        self.assertEqual([(i["test"], i["recommended"]) for i in inquiry_view(desk.state())["open_tests"]],
                         [("0:early", True), ("0:split", False)])
        batch = "Ten more early shifts, seven on time."
        grouped = self.tell(desk, batch, trials=(7, 10))
        self.assertEqual(desk.book["turns"][-1]["formulation"]["basis"],
                         "Update On time after 0:early (7 of 10 succeeded).")
        early = inquiry_view(desk.state())["open_tests"][0]
        self.assertEqual(early["tried"], dict(successes=8, total=12, reported=[
            batch, "Early again, on time.", "Early was late."]))
        single = self.completed()
        for i, value in enumerate([0, 1] + [1] * 7 + [0] * 3):
            alone = self.tell(single, f"Early shift {i}.", outcome="success" if value else "failure")
        for world, p in alone["result"]["design"]["posterior"].items():
            self.assertAlmostEqual(grouped["result"]["design"]["posterior"][world], p)
        self.assertEqual(len(inquiry_view(single.state())["open_tests"][0]["tried"]["reported"]), 3)
        final = self.tell(desk, "Split was late.", test="0:split")
        self.assertEqual(len(final["plan"]["manifest"]["design"]["observations"]), 5)
        self.assertNotIn("proposed", final["plan"]["manifest"]["design"])
        self.assertTrue(all(r["matched"] for r in replay(unpack(pack(desk.book, desk.layout))[0])))
        book = json.loads(json.dumps(desk.book))
        book["turns"][3]["follow_up"]["trials"]["successes"] = 9
        with self.assertRaisesRegex(ValueError, "reported observation"):
            unpack(book)

    def test_the_figure_of_a_causal_reading_compares_the_choices(self):
        def shown(desk):
            view = inquiry_view(desk.state())
            look, = [section for section in view["sections"] if section["kind"] == "lens"]
            figure = desk.book["turns"][-1]["answer"]["elements"][look["element"]]
            self.assertEqual(figure["references"][0]["value"], 53.3)
            return [(row["label"], row["values"], row["detail"]) for row in figure["items"]], view["previews"]["0"]["note"]

        desk = self.completed()
        split, late = ("Split", [53.3, 61.7, 70], "7 of 10 reported."), ("Late", [10, 31.7, 53.3], "1 of 10 reported.")
        note = "The chance is 53.3 to 80% with early, 53.3 to 70% with split and 10 to 53.3% with late."
        self.assertEqual(shown(desk), ([("Early", [53.3, 66.7, 80], "8 of 10 reported."), split, late], note))
        # A curve through a single setting is a dot, so none is offered.
        self.assertFalse(any(e["kind"] == "plot" for e in desk.book["turns"][-1]["answer"]["elements"]))
        self.tell(desk, "Ten more early shifts, seven on time.", trials=(7, 10))
        self.assertEqual(shown(desk), ([("Early", [53.3, 68.6, 80], "8 of 10 reported, then 7 of 10 more."), split, late], note))
        self.assertEqual(unpack(pack(desk.book, desk.layout))[0]["turns"], desk.book["turns"])
        # Without weights there is no average, so the mark is the record itself.
        rows, _ = shown(self.completed(proposal("comparison")))
        self.assertEqual([values for _, values, _ in rows], [[53.3, 80, 80], [53.3, 70, 70], [10, 10, 53.3]])

    def test_a_batch_reports_a_study_no_single_trial_could_change(self):
        setup = proposal()
        for action, count in zip(setup["prepare"]["intervention"]["actions"], (5, 1, 6)):
            action.update(successes=count, total=8)
        desk = self.completed(setup)
        item, = inquiry_view(desk.state())["open_tests"]
        self.assertEqual((item["test"], item["recommended"], item["best_expected"]), ("0:late", True, ["late"]))
        result = self.tell(desk, "Late shifts were on time once in eight.", test="0:late", trials=(1, 8))
        self.assertEqual(result["result"]["worlds"]["decision"]["best_expected"], ["early"])

    def test_counts_must_be_possible_and_belong_to_a_measured_test(self):
        desk = self.completed()
        text = "Early was on time twice."
        send(desk, "turn", text=text)
        both = report(text, trials=(2, 2))
        both["follow_up"]["outcome"] = "success"
        for bad in (report(text, trials=(3, 2)), report(text, trials=(0, 0)), report(text, trials=(-1, 2)),
                    report(text, trials=(2, 10**9 + 1)), report(text, None), both,
                    report(text, trials=(2, 2), check=None, test=None)):
            with self.subTest(bad=bad["follow_up"]), self.assertRaises(ValueError):
                send(desk, "respond", reply=bad)
            self.assertNotIn("follow_up", desk.book["turns"][-1])
        send(desk, "respond", reply=report(text, trials=(2, 2)))

    def test_a_second_study_in_the_same_turn_keeps_its_own_trials(self):
        desk = self.completed()
        text = "Early was late."
        send(desk, "turn", text=text + " Which carrier?")
        send(desk, "respond", reply=report(text))
        request = json.loads(json.dumps(desk.book["turns"][0]["checks"][0]["request"])
                             .replace("early", "air").replace("split", "rail").replace("late", "sea"))
        send(desk, "respond", reply=dict(checks=[dict(purpose="Compare carriers", request_json=json.dumps(request))],
                                         answer=None))
        both = conclusion()
        both["answer"]["findings"].append(dict(check=1, statement="Air leads.", reading=None))
        send(desk, "respond", reply=both)
        self.tell(desk, "Air was on time.", check=1, test="0:air", outcome="success")
        tried = {(i["turn"], i["check"], i["test"]): i.get("tried") for i in inquiry_view(desk.state())["open_tests"]}
        self.assertEqual(tried[3, 0, "0:air"], dict(successes=1, total=1, reported=["Air was on time."]))
        self.assertEqual(tried[2, 0, "0:early"], dict(successes=0, total=1, reported=[text]))

    def test_withdrawing_an_update_reopens_the_study_it_came_from(self):
        desk = self.completed()
        self.tell(desk, "Early was late.")
        self.tell(desk, "Ten early, seven on time.", trials=(7, 10))
        wrong = continuation(desk.book)["research_state"]["claims"][0]["id"]
        send(desk, "turn", text="Those ten were split shifts.")
        look(desk)
        correction = automatic(discussion=False)
        correction["answer"]["supersedes"] = [wrong]
        send(desk, "respond", reply=correction)
        early, split = inquiry_view(desk.state())["open_tests"]
        self.assertEqual((early["turn"], early["tried"]), (2, dict(successes=0, total=1, reported=["Early was late."])))
        self.assertEqual((split["turn"], split["test"]), (2, "0:split"))
        corrected = self.tell(desk, "Ten split, seven on time.", turn=2, test="0:split", trials=(7, 10))
        self.assertEqual([(o["test"], o["value"], o.get("count", 1))
                          for o in corrected["plan"]["manifest"]["design"]["observations"]],
                         [("0:early", 0, 1), ("0:split", 1, 7), ("0:split", 0, 3)])
        self.assertTrue(all(r["matched"] for r in replay(unpack(pack(desk.book, desk.layout))[0])))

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
        look(desk)
        send(desk, "respond", reply=automatic(discussion=False))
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

    def test_an_upgrade_may_improve_the_advice_but_not_the_findings(self):
        class Once(Investigation):
            """The previous release closed a test after one result."""

            def __init__(self, *args, repeatable):
                super().__init__(*args)

        with (patch("milfoil.experiments._code_id", return_value=digest("previous release")),
              patch("milfoil.experiment_design.Investigation", Once)):
            desk = self.completed()
            before = self.tell(desk, "Early was late.")
        self.assertEqual({row["test"] for row in before["result"]["design"]["ranking"]}, {"0:split", "0:late"})
        self.assertEqual(before["result"]["design"]["next_test"], "0:split")
        after = self.tell(desk, "Early again, on time.", outcome="success")
        self.assertEqual(after["plan"]["manifest"]["parent"], before["run_id"])
        self.assertEqual(len(after["plan"]["manifest"]["design"]["observations"]), 2)
        self.assertIn("0:early", {row["test"] for row in after["result"]["design"]["ranking"]})
        self.assertTrue(replay(unpack(pack(desk.book, desk.layout))[0])[-1]["matched"])

    def test_selection_alone_cannot_report_an_outcome(self):
        desk = self.completed()
        selection = desk.book["turns"][0]["answer"]["choices"][0]
        send(desk, "turn", choice=0)
        with self.assertRaisesRegex(ValueError, "verbatim"):
            send(desk, "respond", reply=report(selection))

    def test_made_up_counts_never_stand_in_for_a_solver(self):
        # Milfoil builds and runs an intervention's study itself, so one of observed counts may carry a turn that
        # chooses no solver. Counts made up for illustration settle nothing about the question, so a turn with them
        # still chooses one, and works it before it answers.
        desk = self.desk()
        made_up = illustrated()
        made_up["prepare"]["solvers"] = []
        with self.assertRaisesRegex(ValueError, "Counts made up for illustration settle nothing about this question.*"
                                                "Choose at least one solver now"):
            send(desk, "respond", reply=made_up)
        turn, = desk.book["turns"]
        self.assertNotIn("formulation", turn)
        self.assertFalse(turn["checks"])
        send(desk, "respond", reply=illustrated())
        with self.assertRaisesRegex(ValueError, "one stage of sympy. Every chosen solver runs on every research turn"):
            send(desk, "respond", reply=conclusion())
        send(desk, "respond", reply=GAP)
        self.assertEqual(send(desk, "respond", reply=conclusion(found=[GAP_SAID]))["thread"]["phase"], "ready")
        self.assertEqual(desk.book["turns"][0]["formulation"]["solvers"], ["sympy"])

    def test_illustrations_and_retired_premises_never_become_open_tests(self):
        illustration = self.desk()
        for reply in (illustrated(), GAP, conclusion(found=[GAP_SAID])):
            send(illustration, "respond", reply=reply)
        self.assertNotIn("open_tests", inquiry_view(illustration.state()))
        desk = self.completed()
        prior = continuation(desk.book)["research_state"]["claims"][0]["id"]
        send(desk, "turn", text="Early was late.")
        send(desk, "respond", reply=report("Early was late."))
        send(desk, "respond", reply=conclusion())
        send(desk, "turn", text="Those original records were incorrect.")
        look(desk)
        correction = automatic(discussion=False)
        correction["answer"].update(supersedes=[prior], findings=[
            dict(check=0, statement="The tank can pass 19 L.", reading=None)])
        send(desk, "respond", reply=correction)
        self.assertNotIn("open_tests", inquiry_view(desk.state()))
        claim, = continuation(desk.book)["research_state"]["claims"]
        self.assertIn("The tank can pass 19 L.", claim["statement"])

    def test_qualitative_update_after_an_unrelated_turn(self):
        desk = self.desk()
        look(desk)
        reply = automatic(discussion=False)
        contrast = dict(explanation="Time helps.", alternative="Easier orders arrive early.",
                        test="Compare similar orders.")
        reply["answer"]["contrast"] = contrast
        send(desk, "respond", reply=reply)
        send(desk, "turn", text="What does selection mean?")
        look(desk)
        send(desk, "respond", reply=automatic(discussion=False))
        send(desk, "turn", text="We matched orders. The advantage disappeared.")
        self.assertEqual(context_for(desk.book)["open_tests"][0]["contrast"], contrast)
        # The report comes first and alone, so the lenses look at it too.
        update = report("The advantage disappeared.", "alternative", check=None, test=None)
        send(desk, "respond", reply=update)
        with self.assertRaisesRegex(ValueError, "once"):
            send(desk, "respond", reply=update)
        self.assertEqual(context_for(desk.book)["follow_up"]["report"], update["follow_up"])
        unpack(pack(desk.book, desk.layout))
        look(desk)
        with self.assertRaisesRegex(ValueError, "Revise the contrast"):
            send(desk, "respond", reply=automatic(discussion=False))
        reply["answer"]["contrast"] = contrast | dict(test="Compare workloads on the same day.")
        send(desk, "respond", reply=reply)
        turn = unpack(pack(desk.book, desk.layout))[0]["turns"][-1]
        self.assertEqual(len(turn["checks"]), 1)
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
        self.enterContext(without_lenses())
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
