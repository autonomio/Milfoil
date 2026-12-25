"""Research setup, compiled execution, and explicit non-computational replies."""

from contextlib import closing
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from formalgen.phenomena import FAMILIES
from formalgen.milfoil import CARDS
from milfoil import agent, run_experiment
from milfoil.inquiry import Inquiry, Reply, context_for
from milfoil.manifest import canonical, digest, template
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import experiments

from test_causal_inquiry import QUESTION, conclusion, proposal, report
from test_inquiry import DESIGN, JOINED, PLOT, answer, automatic, checks, prepare, send, wait_for_answer, without_lenses


def batch(*docs, limits=()):
    return dict(checks=[dict(purpose=doc["question"], request_json=canonical(
        dict(version="milfoil/v1", operation="experiment", action="run", document=doc))) for doc in docs],
        limits=list(limits), answer=None)


def shared(doc, *stages, limits=()):
    """An experiment beside checks of one small model, one check per list of solvers or of stages."""
    model = dict(quantities=dict(inflow=dict(low=3, high=4, unit="L/s")), result="volume", unit="L",
                 formula="12 + 4*(inflow - 2)", claim=["<=", 19])
    reply = batch(doc, limits=limits)
    reply["checks"] += [dict(purpose="Does it hold?", request_json=canonical(dict(
        version="milfoil/v1", operation="evaluate", claims=[dict(
            id=f"answer-{i}", parameters=dict(model=model),
            stages=rows if isinstance(rows[0], dict) else [dict(solvers=rows)])]))) for i, rows in enumerate(stages)]
    return reply


class ResearchTests(unittest.TestCase):
    def desk(self, design=None):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="What changes?", design=design)
        return desk

    def test_automatic_agent_recovers_from_a_missing_run_and_an_invalid_proposal(self):
        contexts = []
        invalid = experiments()["Tank capacity"]
        invalid["cutoffs"] = {"volume": [19]}
        replies = iter([automatic(discussion=False), prepare(DESIGN), batch(invalid), checks(),
                        automatic(PLOT, discussion=False), prepare(DESIGN), checks(), automatic(discussion=False)])

        def provider(context):
            contexts.append(context)
            return Reply.model_validate(next(replies))

        desk = Inquiry(responder=provider)
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Does the tank always stay within 19 L?")
        book = wait_for_answer(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        self.assertIn("Choose one to six lenses with prepare", contexts[1]["correction"])
        self.assertEqual(contexts[2]["design"], DESIGN)
        self.assertIn("balance", contexts[2]["models"])
        self.assertNotIn("correction", contexts[2])
        self.assertIn("cutoffs", contexts[3]["correction"])
        self.assertEqual(contexts[3]["rejected_reply"]["checks"], batch(invalid)["checks"])
        self.assertIn("counterexample", contexts[4]["checks"][0]["result_excerpt"])
        self.assertFalse(book["design"]["lenses"])
        self.assertTrue(book["turns"][0]["replayed"])
        self.assertTrue(replay(unpack(pack(book, desk.layout))[0])[0]["matched"])
        send(desk, "turn", text="Compare to the last run")
        self.assertEqual(wait_for_answer(desk)["phase"], "ready")
        self.assertEqual(len(contexts), 8)
        self.assertEqual(contexts[-1]["research_state"]["sources"][0]["locator"], book["turns"][0]["checks"][0]["receipt_id"])

    def test_any_catalog_lens_can_run_with_its_actual_inputs(self):
        for name in FAMILIES:
            with self.subTest(lens=name):
                desk = self.desk()
                doc = template(name)
                setup = dict(lenses=[name], solvers=[], rubric=doc["question"])
                send(desk, "respond", reply=prepare(setup))
                send(desk, "respond", reply=batch(doc))
                turn = desk.book["turns"][0]
                self.assertTrue(turn["replayed"])
                result = turn["checks"][0]["response"]["result"]
                self.assertEqual(result["plan"]["nodes"][0]["model"], name)
                self.assertGreater(result["result"]["model_calls"], 0)
                self.assertTrue(context_for(desk.book)["plot_sources"])

    def test_choices_are_fixed_before_execution_and_omissions_are_explicit(self):
        mandatory = DESIGN | dict(lenses=["balance", "heat"], solvers=["interval", "information"])
        desk = self.desk(mandatory)
        for override in (dict(lenses=["heat"]), dict(solvers=["information"]), dict(rubric="Other objective")):
            with self.assertRaisesRegex(ValueError, "unchanged"):
                send(desk, "respond", reply=prepare(mandatory | override))
        heat, tank = (experiments()[k] for k in ("Heat transfer", "Tank capacity"))
        limits = [dict(item="information", reason="Nothing here concerns entropy.")]
        with patch("milfoil.agent.run") as engine:
            for proposal, error in [
                    (batch(tank, limits=limits), "Run heat on its own"),
                    (batch(tank, limits=[*limits, dict(item="heat", reason="Nothing is warm here.")]), "Run heat on its own"),
                    (batch(tank, JOINED, limits=limits), "Run heat on its own"),
                    (batch(tank, heat, limits=limits), "joins balance and heat"),
                    (batch(tank, heat, JOINED), "information"),
                    (batch(tank, heat, JOINED, limits=[*limits, dict(item="heat", reason="X")]), "specific limitation"),
                    (batch(tank, heat, JOINED, limits=[dict(item="information", reason=" ")]), "specific limitation")]:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    send(desk, "respond", reply=proposal)
            engine.assert_not_called()
        send(desk, "respond", reply=batch(tank, heat, JOINED, limits=limits))
        send(desk, "respond", reply=answer(PLOT, discussion=False))
        doc = pack(desk.book, desk.layout)
        self.assertEqual(unpack(doc)[0]["turns"][0]["limits"], limits)
        forged = deepcopy(doc["thread"])
        turn = forged["turns"][0]
        turn["limits"] = []
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "information"):
            unpack(forged)

    def test_a_selected_general_solver_runs_whenever_a_turn_calculates(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["z3", "simpy"], rubric="At most 19 L"))
        context = context_for(desk.book)
        # Code does not run here, but input in a selected card's own plain shape is parsed and never evaluated, so its format comes.
        plain = {name: CARDS[name].code.plain.format for name in desk.book["design"]["solvers"] if CARDS[name].code and CARDS[name].code.plain}
        self.assertEqual(context["bindings"].pop("fuller", {}), plain)
        # A selected solver with a guide of its own adds guides before its binding.
        guided = sorted(name for name in desk.book["design"]["solvers"] if CARDS[name].guide)
        self.assertEqual(list(context["bindings"]), ["model", *(["guides"] if guided else []), "z3"])
        self.assertEqual(sorted(context["bindings"].get("guides", {})), guided)
        self.assertNotIn("interval", context["solvers"])
        tank = experiments()["Tank capacity"] | dict(claims=[])
        excuse = [dict(item=name, reason="It does not fit.") for name in ("z3", "simpy")]
        late = [dict(solvers=["z3"]), dict(solvers=["simpy"], requires_support=["z3"])]
        with patch("milfoil.agent.run") as engine:
            for proposal in (batch(tank), batch(tank, limits=excuse), shared(tank, ["simpy"]), shared(tank, ["simpy"], limits=excuse[:1]),
                             shared(tank, ["z3"], ["simpy"]), shared(tank, late)):
                with self.assertRaisesRegex(ValueError, "one evaluate claim with parameters.model"):
                    send(desk, "respond", reply=proposal)
            with self.assertRaisesRegex(ValueError, "requested solvers"):
                send(desk, "respond", reply=shared(tank, ["z3", "simpy", "pymc"]))
            engine.assert_not_called()
        send(desk, "respond", reply=shared(tank, ["z3", "simpy"]))
        # The solver's own tests check its digits. Here it is enough that its finding reached the turn.
        self.assertIn("The nearest case where it fails is inflow ", context_for(desk.book)["checks"][1]["result_excerpt"])
        send(desk, "respond", reply=answer(PLOT, discussion=False))
        self.assertTrue(desk.book["turns"][0]["replayed"])
        saved = unpack(pack(desk.book, desk.layout))[0]
        self.assertEqual([row["matched"] for row in replay(saved)], [True, True])
        send(desk, "turn", text="And tomorrow?")
        claims = context_for(desk.book)["research_state"]["claims"]
        self.assertTrue(any("Volume is at most 19 L reported z3: The nearest case" in claim["statement"] for claim in claims))

    def test_a_selected_solver_joins_a_causal_study_and_its_update(self):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text=QUESTION, design=dict(lenses=[], solvers=["sympy"], rubric=""))
        for text, study, early in ((None, proposal(solvers=["sympy"]), 10), ("Early was late.", report("Early was late."), 11)):
            if text:
                send(desk, "turn", text=text)
            send(desk, "respond", reply=study)
            with self.assertRaisesRegex(ValueError, "one evaluate claim with parameters.model"):
                send(desk, "respond", reply=conclusion())
            model = dict(quantities={name: dict(low=0, high=1) for name in ("early", "split")}, result="lead", formula="early - split",
                         claim=[">", 0], data=[dict(of="early", yes=8, total=early), dict(of="split", yes=7, total=10)])
            send(desk, "respond", reply=dict(answer=None, checks=[dict(purpose="Is early better?", request_json=canonical(dict(
                version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=dict(model=model),
                                                                         stages=[dict(solvers=["sympy"])])])))]))
            send(desk, "respond", reply=conclusion())
        saved = unpack(pack(desk.book, desk.layout))[0]
        self.assertEqual([len(turn["checks"]) for turn in saved["turns"]], [2, 2])
        self.assertTrue(all(row["matched"] for row in replay(saved)))

    def test_a_turn_saved_before_that_rule_still_opens(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["z3"], rubric="At most 19 L"))
        limits = [dict(item="z3", reason="No linear claim.")]
        with patch("milfoil.inquiry.GENERAL", ()):
            send(desk, "respond", reply=batch(experiments()["Tank capacity"] | dict(claims=[]), limits=limits))
        send(desk, "respond", reply=answer(PLOT, discussion=False))
        self.assertEqual(unpack(pack(desk.book, desk.layout))[0]["turns"][0]["limits"], limits)

    def test_disconnected_lens_and_solver_errors_cannot_pass_as_checks(self):
        desk = self.desk(dict(lenses=["feedback", "heat"], solvers=[], rubric="Temperature"))
        thermostat = experiments()["Thermostat"]
        thermostat.update(displays=["power_W"], targets={})
        with self.assertRaisesRegex(ValueError, "output of room"):
            send(desk, "respond", reply=batch(thermostat))
        desk = self.desk(DESIGN)
        tank = experiments()["Tank capacity"]
        solver_only = dict(version="milfoil/v1", operation="evaluate", claims=tank["claims"])
        with self.assertRaisesRegex(ValueError, "experiment manifest"):
            send(desk, "respond", reply=dict(checks=[dict(purpose="Capacity", request_json=canonical(solver_only))],
                                             answer=None))
        tank["claims"][0]["parameters"]["interval"]["expression"] = ["?", 0, 0]
        with self.assertRaisesRegex(ValueError, "interval"):
            send(desk, "respond", reply=batch(tank))
        self.assertEqual(desk.book["turns"][0]["checks"], [])

    def test_repeated_unavailable_solver_is_not_a_verified_replay(self):
        desk = self.desk(DESIGN)
        response = agent.run(json.loads(checks()["checks"][0]["request_json"]))
        profiles = response["result"]["result"]["evidence"]["profiles"]
        next(c for group in profiles.values() for c in group)["evidence"][0]["status"] = "unavailable"
        with patch("milfoil.agent.run", return_value=response):
            send(desk, "respond", reply=checks())
        self.assertFalse(desk.book["turns"][0]["replayed"])
        events = {e["status"]: e for e in desk.events.read()}
        self.assertEqual(events["executed"]["analyses"]["solver_checks"], "incomplete")
        self.assertFalse(events["replayed"]["complete"])

    def test_no_result_after_divergent_replay(self):
        desk = self.desk(DESIGN)
        original = agent.run(json.loads(checks()["checks"][0]["request_json"]))
        with patch("milfoil.agent.run", side_effect=[original, {"ok": False}]):
            with self.assertRaisesRegex(ValueError, "did not reproduce"):
                send(desk, "respond", reply=checks())
        self.assertFalse(desk.book["turns"][0]["checks"])
        failure, = [e for e in desk.events.read() if e["status"] == "replay_failed"]
        self.assertNotEqual(failure["receipt_id"], failure["repeated_id"])
        self.assertFalse(any(e["status"] == "checks_saved" for e in desk.events.read()))

    def test_no_silent_bypass_or_mixed_discussion(self):
        desk = self.desk(DESIGN)
        with self.assertRaisesRegex(ValueError, "Look at the topic through balance before answering"):
            send(desk, "respond", reply=answer(discussion=False))
        with self.assertRaisesRegex(ValueError, "specific"):
            send(desk, "respond", reply=answer() | dict(no_run=dict(kind="clarification", reason=" ")))
        send(desk, "respond", reply=checks())
        with self.assertRaisesRegex(ValueError, "no_run"):
            send(desk, "respond", reply=answer())
        other = self.desk()
        for reply in (answer(), answer(discussion=False)):
            with self.assertRaisesRegex(ValueError, "Choose one to six lenses with prepare"):
                send(other, "respond", reply=reply)
        # A turn saved before every lens had to run still opens.
        with without_lenses():
            send(other, "respond", reply=answer())
        self.assertEqual(unpack(pack(other.book, other.layout))[0]["turns"][0]["no_run"]["kind"], "discussion")

    def test_ordered_trends_and_roundoff_warnings_never_change_membership(self):
        from math import nextafter, inf
        from milfoil.surface import Surface

        surface = Surface(["wait"], {"wait": {"max": 180}}, {"line": 2, "rate": 4}, regular=True, retain=1)
        for i, wait in enumerate([20, 40, 40, 30, 70, 90, 150, nextafter(180, inf)]):
            surface.add(i, {"line": i // 4, "rate": i % 4}, {"wait": wait}, 1)
        report = surface.report()
        self.assertEqual(report["trends"]["wait"], dict(rises=4, falls=1, ties=1, reversals=1))
        self.assertEqual(report["near_target"]["wait"]["index"], 7)
        self.assertEqual(report["hits"], 7)
        compressed = Surface(["wait"], {}, {"rate": 4}, regular=False, retain=1)
        compressed.add(0, {}, {"wait": 5}, 4)
        self.assertFalse(compressed.report()["trends"])
        self.assertEqual(compressed.report()["observed_cutoffs"]["wait"]["levels"],
                         [dict(threshold=5, hits=4)])
        self.assertEqual(report["observed_cutoffs"]["wait"]["count"], 7)

    def test_screen_competing_cases_even_without_priors_or_retained_rows(self):
        doc = experiments()["Heat transfer"]
        doc.pop("design")
        doc.update(targets={"outflow_W": {"max": 30}}, sweep={"retain": 0})
        result = run_experiment(doc)["result"]
        self.assertEqual(result["rows"], [])
        self.assertNotIn("design", result)
        screen = result["comparison"]
        self.assertEqual(screen["identical_by_display"], {"outflow_W":[], "temperature_K":[["large","small"]]})
        self.assertEqual(screen["common_hits"], 2)
        self.assertEqual(screen["common_example"]["controls"], {"time_s":10})
