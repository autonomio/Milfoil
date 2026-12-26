"""Research setup, compiled execution, and explicit non-computational replies."""

from contextlib import closing
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from formalgen.phenomena import FAMILIES
from formalgen.milfoil import CARDS, GENERAL
from milfoil import agent, run_experiment
from milfoil.findings import evidence_rows
from milfoil.inquiry import INSTRUCTIONS, Inquiry, Reply, _Completion, codex_turn, context_for
from milfoil.manifest import canonical, digest, template
from milfoil.portable import pack, replay, unpack
from milfoil.workbench import experiments, inquiry_view
from milfoil.world import continuation

from test_causal_inquiry import QUESTION, conclusion, proposal, report
from test_inquiry import (DESIGN, JOINED, PLOT, answer, automatic, checks, codex_calls, fake_codex, look, prepare,
                          send, tank, wait_for_answer, without_lenses)


def batch(*docs, limits=()):
    return dict(checks=[dict(purpose=doc["question"], request_json=canonical(
        dict(version="milfoil/v1", operation="experiment", action="run", document=doc))) for doc in docs],
        limits=list(limits), answer=None)


def entropy(reply):
    """A batch with a claim for the information solver of its own: the inflow settles the tank's final volume, so
    knowing it leaves nothing uncertain about the volume."""
    reply["checks"].append(dict(purpose="Knowing the inflow settles the volume", request_json=canonical(dict(
        version="milfoil/v1", operation="evaluate", claims=[dict(
            id="entropy", statement="Knowing the inflow leaves nothing uncertain about the final volume.",
            parameters=dict(information=dict(variables="IV", unit="bits", assumptions=[
                dict(coefficients={"H(V|I)": 1}, op="==", rhs=0)], target=dict(
                coefficients={"I(I;V)": 1, "H(V)": -1}, op=">=", rhs=0))), stages=[dict(solvers=["information"])])]))))
    return reply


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


# A question from the literature. Studies give the models their ranges, and the solvers answer it.
COFFEE = "Does coffee raise blood pressure?"
RISE = "A rise in systolic pressure above 0 mmHg"
CAFFEINE = dict(version="milfoil/experiment/v1", model="balance", kind="simulation",
                question="How much caffeine is in the body over four hours?",
                fixed=dict(initial=0, outflow=15, duration=4, capacity=400), controls=dict(inflow=[40, 60, 80]),
                displays=["volume"])
# The rise a cup brings, as trials report it, less what a daily habit takes off it.
CUP = dict(quantities=dict(rise=dict(low=2, high=8, unit="mmHg"), tolerance=dict(low=0, high=0.8)),
           result="systolic_change", unit="mmHg", formula="rise * (1 - tolerance)", claim=[">", 0])
# What four trials measured after a cup. PyMC cannot decide on the ranges alone, and these let it.
TRIALS = [dict(of="rise", values=[3.1, 4.2, 2.8, 5.0])]
# How thick blood is at body temperature, which sets how hard the heart pushes: the part of the question a fluid's
# state could answer. CoolProp knows no blood, so it reads the water that carries blood's cells, which is far thinner.
BLOOD = dict(id="blood",
             statement="Water, which carries blood's cells, is as thick as blood at body temperature: 3 to 4 mPa s.",
             parameters=dict(coolprop=dict(fluid="Water", output="V", state=dict(T=310, P=101325), target=[0.003, 0.004])),
             stages=[dict(solvers=["coolprop"])])
# What CoolProp computes of water's thickness at body temperature, against the target BLOOD sets.
WATERY = "computed 0.00069333 Pa-s for Water at P 101325 and T 310, outside the claim's target of 0.003 to 0.004"
TRIED = dict(solver="coolprop",
             tried="The thickness of blood at body temperature, with water standing in for the plasma that carries its "
                   "cells.",
             why="CoolProp knows pure fluids and their mixtures, and water there is five times thinner than blood.",
             alternative="z3")
# That coffee says no more about the rise than the caffeine it brings, where caffeine carries all of its effect.
THROUGH = dict(id="through", statement="Coffee tells no more about the rise than the caffeine it brings.",
               parameters=dict(information=dict(variables="CKR", unit="bits", assumptions=[
                   dict(coefficients={"I(C;R|K)": 1}, op="==", rhs=0)], target=dict(
                   coefficients={"I(C;R)": 1, "I(K;R)": -1}, op="<=", rhs=0))),
               stages=[dict(solvers=["information"])])
# The rise a cup brings, enclosed over its whole range, against a rise of at least 1 mmHg. Interval cannot decide it.
SPAN = dict(box=dict(rise=[2, 8], tolerance=[0, "4/5"]), expression=["*", "rise", ["-", 1, "tolerance"]], target=[1, 8])


def run(*requests):
    """One batch of an experiment document or evaluations, each its own check."""
    return dict(checks=[dict(purpose=doc.get("question", "Does it hold?"), request_json=canonical(
        doc if doc.get("operation") else dict(version="milfoil/v1", operation="experiment", action="run", document=doc)))
        for doc in requests], answer=None)


def evaluate(*claims):
    return dict(version="milfoil/v1", operation="evaluate", claims=list(claims))


def model(*solvers, data=()):
    return dict(id="answer", parameters=dict(model=CUP | (dict(data=list(data)) if data else {})),
                stages=[dict(solvers=list(solvers))])


def played(*solvers):
    """The one model every general solver reads where SimPy is among them. SimPy plays out steps, so it is a clinic's
    wait, with the steps beside it."""
    return dict(id="answer", parameters=dict(model=CLINIC, fuller=dict(simpy=dict(steps=CLINIC_STEPS))),
                stages=[dict(solvers=list(solvers))])


def pause(**change):
    return dict(checks=[], answer=None, pause=TRIED | change)


def said(check, statement):
    """A finding: what a check found about the question, its solvers' work included."""
    return dict(check=check, statement=statement, reading=None)


# What the caffeine run found, as every answer about it says.
INTAKE = said(0, "Four hours in, 100 to 260 mg of caffeine remain in the body at intakes of 40 to 80 mg an hour.")
# What the solvers found on the cup's model over its ranges, on the claim about caffeine, and with the trials' results.
CUP_SAID = ("SymPy puts a cup's rise at 3 mmHg at its best guess, and no single quantity within its range takes it to 0 "
            "or below.")
THROUGH_SAID = ("Information proves that where caffeine carries all of coffee's effect, coffee tells no more about the rise "
                "than the caffeine it brings.")
TRIALS_SAID = ("With four trials' rises averaging 3.8 mmHg, PyMC puts a cup's rise at 2.3 mmHg, 95% likely between 0.8 "
               "and 4.2 mmHg, and SymPy agrees.")
BLOOD_SAID = ("CoolProp puts water at body temperature at 0.69 mPa s, five times thinner than blood, so it cannot stand in "
              "for it.")


def concluded(*findings, native=False):
    """An answer that says what the run and each chosen solver found."""
    reply = automatic(PLOT, discussion=False) if native else answer(PLOT, discussion=False)
    reply["answer"]["findings"] = [INTAKE, *findings]
    return reply


def settled(desk, seconds=60):
    """An automatic turn once it stops. Each batch runs and replays every solver, so allow a busy machine its time."""
    deadline = monotonic() + seconds
    while (book := desk.state()["thread"])["phase"] in ("thinking", "checking"):
        if monotonic() > deadline:
            raise AssertionError("Research turn timed out")
        sleep(.01)
    return book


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
                        tank(PLOT), prepare(DESIGN), checks(), tank()])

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
                setup = dict(lenses=[name], solvers=["sympy"], rubric=doc["question"])
                send(desk, "respond", reply=prepare(setup))
                send(desk, "respond", reply=shared(doc, ["sympy"]))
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
                    (batch(tank, heat, JOINED), "Send information a claim of its own"),
                    # A chosen solver runs, so no limit excuses it, and a lens runs or is broken.
                    (batch(tank, heat, JOINED, limits=limits), "never excuse a chosen solver. Run information"),
                    (entropy(batch(tank, heat, JOINED, limits=[dict(item="heat", reason="Nothing is warm here.")])),
                     "Limits excuse nothing on a new turn")]:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    send(desk, "respond", reply=proposal)
            engine.assert_not_called()
        send(desk, "respond", reply=entropy(batch(tank, heat, JOINED)))
        send(desk, "respond", reply=answer(PLOT, discussion=False))
        doc = pack(desk.book, desk.layout)
        self.assertEqual(unpack(doc)[0]["turns"][0]["limits"], [])
        # A saved turn keeps the limits it was saved with, and they still have to account for what did not run.
        forged = deepcopy(doc["thread"])
        turn = forged["turns"][0]
        turn["limits"] = limits
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "specific limitation"):
            unpack(forged)

    def test_a_selected_general_solver_runs_whenever_a_turn_calculates(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["z3", "scipy"], rubric="At most 19 L"))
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
        excuse = [dict(item=name, reason="It does not fit.") for name in ("z3", "scipy")]
        late = [dict(solvers=["z3"]), dict(solvers=["scipy"], requires_support=["z3"])]
        with patch("milfoil.agent.run") as engine:
            for proposal in (batch(tank), shared(tank, ["scipy"]), shared(tank, ["z3"], ["scipy"]), shared(tank, late)):
                with self.assertRaisesRegex(ValueError, "one evaluate claim with parameters.model"):
                    send(desk, "respond", reply=proposal)
            for proposal in (batch(tank, limits=excuse), shared(tank, ["scipy"], limits=excuse[:1])):
                with self.assertRaisesRegex(ValueError, "never excuse a chosen solver"):
                    send(desk, "respond", reply=proposal)
            with self.assertRaisesRegex(ValueError, "requested solvers"):
                send(desk, "respond", reply=shared(tank, ["z3", "scipy", "pymc"]))
            engine.assert_not_called()
        send(desk, "respond", reply=shared(tank, ["z3", "scipy"]))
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
        # Chosen by the researcher's setup, or by the study itself where that names none, its update works it too.
        for design in (dict(lenses=[], solvers=["sympy"], rubric=""), None):
            with self.subTest(design=design):
                desk = Inquiry()
                self.enterContext(closing(desk.db))
                send(desk, "turn", text=QUESTION, design=design)
                for text, study, early in ((None, proposal(solvers=["sympy"]), 10),
                                           ("Early was late.", report("Early was late."), 11)):
                    if text:
                        send(desk, "turn", text=text)
                    send(desk, "respond", reply=study)
                    with self.assertRaisesRegex(ValueError, "one evaluate claim with parameters.model"):
                        send(desk, "respond", reply=conclusion())
                    model = dict(quantities={name: dict(low=0, high=1) for name in ("early", "split")}, result="lead",
                                 formula="early - split", claim=[">", 0],
                                 data=[dict(of="early", yes=8, total=early), dict(of="split", yes=7, total=10)])
                    send(desk, "respond", reply=dict(answer=None, checks=[dict(purpose="Is early better?", request_json=canonical(
                        dict(version="milfoil/v1", operation="evaluate", claims=[dict(
                            id="answer", parameters=dict(model=model), stages=[dict(solvers=["sympy"])])])))]))
                    concluded = conclusion()
                    concluded["answer"]["findings"].append(dict(check=1, reading=None, statement=(
                        "SymPy cannot decide whether early beats split: the small lead it finds at the middle of what "
                        "the counts allow flips within their range.")))
                    send(desk, "respond", reply=concluded)
                saved = unpack(pack(desk.book, desk.layout))[0]
                self.assertEqual([len(turn["checks"]) for turn in saved["turns"]], [2, 2])
                self.assertEqual(saved["turns"][1]["formulation"]["solvers"], ["sympy"])
                self.assertTrue(all(row["matched"] for row in replay(saved)))

    def test_a_turn_saved_before_that_rule_still_opens(self):
        from milfoil import inquiry

        desk = self.desk(dict(lenses=["balance"], solvers=["z3"], rubric="At most 19 L"))
        limits = [dict(item="z3", reason="No linear claim.")]
        # A desk from before the rule took limits for any selected solver, as saved turns are still checked.
        earlier = inquiry._coverage
        # Nor did its answer have to say what the solver found.
        with (patch("milfoil.inquiry._coverage", lambda *args, **flags: earlier(*args, **flags | dict(new=False))),
              patch("milfoil.inquiry._found")):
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


class SolversAlwaysWork(unittest.TestCase):
    """A chosen solver is used, on the question's own claim, and the answer says what it found. One that cannot take
    the question pauses the turn with an alternative."""

    def desk(self, design=None, path=":memory:"):
        desk = Inquiry(path)
        self.enterContext(closing(desk.db))
        send(desk, "turn", text=COFFEE, design=design)
        return desk

    def test_a_research_turn_chooses_its_solvers_before_it_calculates(self):
        self.assertNotIn("Use [] if the experiment alone answers it", INSTRUCTIONS)
        desk = self.desk()
        with self.assertRaisesRegex(ValueError, "Choose at least one solver"):
            send(desk, "respond", reply=prepare(dict(lenses=["balance"], solvers=[], rubric=RISE)))
        desk = self.desk(dict(lenses=["balance"], solvers=[], rubric=RISE))
        # A request of another kind beside the run does not let a setup without solvers calculate either.
        point = dict(version="milfoil/v1", operation="phenomenon", name="balance",
                     inputs=dict(initial=0, inflow=60, outflow=15, duration=4, capacity=400))
        with patch("milfoil.agent.run") as engine:
            for batch_ in (run(CAFFEINE), run(CAFFEINE, point)):
                with (self.subTest(checks=len(batch_["checks"])),
                      self.assertRaisesRegex(ValueError, "Choose solvers before calculating")):
                    send(desk, "respond", reply=batch_)
            engine.assert_not_called()
        send(desk, "respond", reply=prepare(dict(lenses=["balance"], solvers=["sympy"], rubric=RISE)))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))
        self.assertEqual(send(desk, "respond", reply=concluded(said(1, CUP_SAID)))["thread"]["phase"], "ready")

    def test_every_chosen_solver_runs_and_limits_never_excuse_one(self):
        self.assertNotIn("Put limits on the final batch", " ".join(INSTRUCTIONS.split()))
        desk = self.desk(dict(lenses=["balance"], solvers=["information"], rubric=RISE))
        excuse = run(CAFFEINE) | dict(limits=[dict(item="information", reason="Nothing here is about entropy.")])
        with patch("milfoil.agent.run") as engine:
            with self.assertRaisesRegex(ValueError, "never excuse a chosen solver"):
                send(desk, "respond", reply=excuse)
            with self.assertRaisesRegex(ValueError, r"limits excuse nothing, so send limits \[\]"):
                send(desk, "respond", reply=excuse | dict(partial=True))
            with self.assertRaisesRegex(ValueError, "Send information a claim of its own"):
                send(desk, "respond", reply=run(CAFFEINE))
            engine.assert_not_called()
        send(desk, "respond", reply=run(CAFFEINE, evaluate(THROUGH)))
        send(desk, "respond", reply=concluded(said(1, THROUGH_SAID)))
        self.assertTrue(all(row["matched"] for row in replay(unpack(pack(desk.book, desk.layout))[0])))

    def test_a_research_turn_never_answers_from_studies_alone(self):
        # Studies give the models their ranges. The instructions offer no answer from them, and no_run is always null.
        self.assertIn("never the answer by themselves", INSTRUCTIONS)
        self.assertIs(_Completion.model_fields["no_run"].annotation, type(None))
        desk = self.desk()
        studies = answer() | dict(no_run=dict(kind="discussion", reason="Trials report a small rise after a cup."))
        with self.assertRaisesRegex(ValueError, "Choose one to six lenses with prepare"):
            send(desk, "respond", reply=studies)
        # Nor from the studies and an experiment alone: its solvers are chosen and work on the question first.
        desk = self.desk(dict(lenses=["balance"], solvers=[], rubric=RISE))
        with self.assertRaisesRegex(ValueError, "Look at the topic through balance before answering"):
            send(desk, "respond", reply=studies)
        with self.assertRaisesRegex(ValueError, "Choose solvers before calculating"):
            send(desk, "respond", reply=run(CAFFEINE))
        send(desk, "respond", reply=prepare(dict(lenses=["balance"], solvers=["sympy"], rubric=RISE)))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))
        self.assertEqual(send(desk, "respond", reply=concluded(said(1, CUP_SAID)))["thread"]["phase"], "ready")
        self.assertNotIn("no_run", desk.book["turns"][0])

    def test_a_solver_this_desk_cannot_run_pauses_with_one_it_runs(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "clingo"], rubric=RISE))
        # Nothing can be sent to it here, so the turn does not answer without it, and its pause waits on no attempt.
        with self.assertRaisesRegex(ValueError, "This desk cannot run clingo"):
            send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))
        local = dict(solver="clingo", tried="Nothing could be sent to it, because this desk does not run clingo.",
                     why="It runs only on a local desk or the command line.", alternative="z3")
        for change in (dict(alternative="pyagrum"), dict(alternative="sympy"), dict(alternative=None)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Offer as alternative"):
                send(desk, "respond", reply=dict(checks=[], answer=None, pause=local | change))
        entry, = send(desk, "respond", reply=dict(checks=[], answer=None, pause=local))["thread"]["turns"][0]["pauses"]
        self.assertEqual((entry["seen"], entry["check"]),
                         ("clingo runs only on a local desk or the command line, not on this one.", None))
        self.assertEqual(send(desk, "resume")["thread"]["design"]["solvers"], ["sympy", "z3"])
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy", "z3"))))
        found = said(1, CUP_SAID + " Z3 finds no case inside the ranges where it is not above 0.")
        self.assertEqual(send(desk, "respond", reply=concluded(found))["thread"]["phase"], "ready")

    def test_a_solver_this_desk_cannot_run_pauses_when_every_one_it_runs_is_chosen(self):
        runs = [name for name, card in CARDS.items() if card.offered and card.hosted]
        desk = self.desk(dict(lenses=["balance"], solvers=[*runs, "clingo"], rubric=RISE))
        everything = run(CAFFEINE, evaluate(played(*(name for name in runs if name in GENERAL))), evaluate(THROUGH),
                         evaluate(BLOOD))
        # No solver is left to take its place, and still the turn does not answer without it.
        with self.assertRaisesRegex(ValueError, "This desk cannot run clingo.*alternative null"):
            send(desk, "respond", reply=everything)
        local = dict(solver="clingo", tried="Nothing could be sent to it, because this desk does not run clingo.",
                     why="It runs only on a local desk or the command line.", alternative="z3")
        with self.assertRaisesRegex(ValueError, "none is left to take clingo's place. Send alternative null"):
            send(desk, "respond", reply=dict(checks=[], answer=None, pause=local))
        # What it offers is to run the question where clingo runs, or to answer without it. The person decides.
        away = dict(checks=[], answer=None, pause=local | dict(alternative=None))
        entry, = send(desk, "respond", reply=away)["thread"]["turns"][0]["pauses"]
        self.assertEqual((entry["alternative"], entry["seen"], entry["check"]),
                         (None, "clingo runs only on a local desk or the command line, not on this one.", None))
        # A reply in words keeps it chosen, so the turn asks again before it answers.
        send(desk, "turn", text="I will run this question with the command line later.")
        with self.assertRaisesRegex(ValueError, "This desk cannot run clingo"):
            send(desk, "respond", reply=everything)
        send(desk, "respond", reply=away)
        # Answering without it leaves it in the setup, for a desk that runs it.
        book = send(desk, "resume")["thread"]
        self.assertEqual(book["design"]["solvers"], [*runs, "clingo"])
        self.assertEqual([entry["accepted"] for entry in book["turns"][0]["pauses"]], [False, True])
        send(desk, "respond", reply=everything)
        found = said(1, CUP_SAID + " Z3, SciPy and SimPy find it above 0 across the ranges, and PyMC could not decide on "
                                   "them alone.")
        reply = concluded(found, said(2, THROUGH_SAID), said(3, BLOOD_SAID))
        self.assertEqual(send(desk, "respond", reply=reply)["thread"]["phase"], "ready")
        self.assertTrue(all(row["matched"] for row in replay(unpack(pack(desk.book, desk.layout))[0])))

    def test_a_solver_not_installed_here_pauses_when_every_one_it_runs_is_chosen(self):
        runs = [name for name, card in CARDS.items() if card.offered and card.hosted]
        desk = self.desk(dict(lenses=["balance"], solvers=runs, rubric=RISE))
        everything = run(CAFFEINE, evaluate(played(*(name for name in runs if name in GENERAL))), evaluate(THROUGH),
                         evaluate(BLOOD))
        found = said(1, CUP_SAID + " Z3, SciPy and SimPy find it above 0 across the ranges, and PyMC could not decide on "
                                   "them alone.")

        # This desk knows CoolProp by its card, but its package is not installed.
        def without(name, *rest):
            if name.split(".")[0] == "CoolProp":
                raise ModuleNotFoundError("No module named 'CoolProp'")
            return import_module(name, *rest)

        with patch("formalgen.solver_thermo.import_module", without):
            send(desk, "respond", reply=everything)
            self.assertEqual([row["status"] for row in evidence_rows(desk.book["turns"][0]["checks"][3]["response"]["result"])],
                             ["unavailable"])
            # It cannot work on the question here and nothing is left to take its place, so the turn does not answer
            # without it, and its pause offers none.
            with self.assertRaisesRegex(ValueError, "coolprop has not worked on this question.*alternative null"):
                send(desk, "respond", reply=concluded(found, said(2, THROUGH_SAID)))
            with self.assertRaisesRegex(ValueError, "none is left to take coolprop's place. Send alternative null: the "
                                                    "person then installs it with Milfoil's solvers extra"):
                send(desk, "respond", reply=pause())
            missing = pause(alternative=None, why="CoolProp is not installed on this desk, so it read nothing it was sent.")
            entry, = send(desk, "respond", reply=missing)["thread"]["turns"][0]["pauses"]
            self.assertEqual((entry["alternative"], entry["attempt"], entry["check"], entry["seen"]),
                             (None, "unavailable", 3, "CoolProp could not run: No module named 'CoolProp'"))
            # The person installs it, or answers without it, which keeps it in the setup for a desk that has it.
            self.assertEqual(send(desk, "resume")["thread"]["design"]["solvers"], runs)
            self.assertEqual(send(desk, "respond", reply=concluded(found, said(2, THROUGH_SAID)))["thread"]["phase"],
                             "ready")
            # Its saved file says so too: every check repeats, and the one CoolProp could not run stays unverified.
            self.assertEqual([(row["matched"], row["reason"]) for row in replay(unpack(pack(desk.book, desk.layout))[0])],
                             [(True, "Exact receipt match")] * 3 + [(False, "coolprop unavailable")])

    def test_a_solver_in_a_stage_that_was_skipped_has_not_run(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["interval", "information"], rubric=RISE))
        # Information runs only once Interval holds the claim, and Interval cannot decide it.
        gate = dict(id="gate", statement="A cup raises systolic pressure by at least 1 mmHg.",
                    parameters=dict(interval=SPAN, information=THROUGH["parameters"]["information"]),
                    stages=[dict(solvers=["interval"]), dict(solvers=["information"], requires_support=["interval"])])
        with patch("milfoil.agent.run") as engine:
            with self.assertRaisesRegex(ValueError, "Send information a claim of its own"):
                send(desk, "respond", reply=run(CAFFEINE, evaluate(gate)))
            engine.assert_not_called()
        send(desk, "respond", reply=run(CAFFEINE, evaluate(gate), evaluate(THROUGH)))
        self.assertEqual([(row["solver"], row["status"]) for check in desk.book["turns"][0]["checks"]
                          for row in evidence_rows(check["response"]["result"])],
                         [("interval", "inconclusive"), ("information", "skipped"), ("information", "supported")])
        span = said(1, "Interval encloses a cup's rise in 0.4 to 8 mmHg, so it cannot say the rise is at least 1 mmHg.")
        # A finding on the check that skipped it says nothing information found.
        with self.assertRaisesRegex(ValueError, "Say in answer.findings what information found about this question: "
                                                "one finding keyed to check 2"):
            send(desk, "respond", reply=concluded(span))
        self.assertEqual(send(desk, "respond", reply=concluded(span, said(2, THROUGH_SAID)))["thread"]["phase"], "ready")

    def test_an_answer_says_what_each_chosen_solver_found(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "pymc"], rubric=RISE))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy", "pymc"))))
        with self.assertRaisesRegex(ValueError, "Say in answer.findings what sympy found about this question: one "
                                                "finding keyed to check 1"):
            send(desk, "respond", reply=concluded())
        # One finding for the model says what each solver found there, the one that could not decide included.
        found = said(1, CUP_SAID + " PyMC gives a rise above 0 over 99% on the ranges alone, but with no trial result "
                                   "to move it, it could not decide.")
        self.assertEqual(send(desk, "respond", reply=concluded(found))["thread"]["phase"], "ready")
        # It is what later turns remember of that check, beside what the solvers reported.
        claims = continuation(desk.book)["research_state"]["claims"]
        self.assertIn(found["statement"], [claim["statement"] for claim in claims])
        self.assertTrue(all(row["matched"] for row in replay(unpack(pack(desk.book, desk.layout))[0])))

    def test_a_chosen_solver_pauses_only_after_an_attempt_and_with_an_alternative(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "coolprop"], rubric=RISE))
        for change, says in ((dict(), "Before pausing coolprop"), (dict(solver="z3"), "Pause only a chosen solver"),
                             (dict(alternative="sympy"), "Offer as alternative"),
                             (dict(alternative="clingo"), "Offer as alternative"), (dict(why=" "), "six words or more"),
                             (dict(tried="."), "six words or more"), (dict(why="It does not fit."), "six words or more"),
                             (dict(why="Would you like Z3 to check whether the same results hold?"), "not a question")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, says):
                send(desk, "respond", reply=pause(**change))
        with self.assertRaisesRegex(ValueError, "Send pause alone"):
            send(desk, "respond", reply=run(CAFFEINE) | dict(pause=TRIED))
        # CoolProp knows no blood, so it reads the water that carries blood's cells and cannot meet blood's thickness.
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy")), evaluate(BLOOD)))
        book = send(desk, "respond", reply=pause())["thread"]
        self.assertEqual(book["phase"], "waiting")
        entry, = book["turns"][0]["pauses"]
        self.assertEqual({key: entry[key] for key in TRIED}, TRIED)
        self.assertEqual(entry["check"], 2)
        self.assertEqual(entry["seen"], f"CoolProp {WATERY}: {BLOOD['statement']}")
        with self.assertRaisesRegex(ValueError, "waits for the researcher"):
            send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))
        # Taking the alternative swaps it in for the paused solver, and the turn goes on to run it.
        book = send(desk, "resume")["thread"]
        self.assertEqual((book["phase"], book["design"]["solvers"]), ("waiting", ["sympy", "z3"]))
        self.assertTrue(book["turns"][0]["pauses"][0]["accepted"])
        self.assertEqual(context_for(book)["design"]["solvers"], ["sympy", "coolprop", "z3"])
        with self.assertRaisesRegex(ValueError, "one stage of sympy, z3"):
            send(desk, "respond", reply=run(evaluate(model("z3"))))
        send(desk, "respond", reply=run(evaluate(model("sympy", "z3"))))
        send(desk, "respond", reply=concluded(said(3, CUP_SAID + " Z3 finds no case inside the ranges where it is not "
                                                                 "above 0.")))
        doc = pack(desk.book, desk.layout)
        self.assertTrue(all(row["matched"] for row in replay(unpack(doc)[0])))
        self.assertEqual([e["status"] for e in desk.events.read()].count("paused"), 1)
        forged = deepcopy(doc["thread"])
        turn = forged["turns"][0]
        turn["pauses"][0]["accepted"] = False
        turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "Invalid pause at turn 1"):
            unpack(forged)

    def test_a_pause_shows_what_its_solver_computed(self):
        # A claim that sets water at body temperature 0 to 1 kg/m3 dense. CoolProp computes 993 kg/m3, and the pause shows
        # the person that reading against the claim's target: a finding against the claim, not indecision. Its attempt
        # stays inconclusive, as the engine marks the run: one point of an equation of state cannot tell a false claim
        # from a target tighter than the model, or from a fluid that stands in for another.
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "coolprop"], rubric=RISE))
        light = dict(id="light", statement="Water at body temperature is 0 to 1 kg/m3 dense.",
                     parameters=dict(coolprop=BLOOD["parameters"]["coolprop"] | dict(output="D", target=[0, 1])),
                     stages=[dict(solvers=["coolprop"])])
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy")), evaluate(light)))
        entry, = send(desk, "respond", reply=pause())["thread"]["turns"][0]["pauses"]
        self.assertEqual((entry["check"], entry["attempt"]), (2, "inconclusive"))
        self.assertEqual(entry["seen"], "CoolProp computed 993.38 kg/m^3 for Water at P 101325 and T 310, outside the "
                                        "claim's target of 0 to 1: Water at body temperature is 0 to 1 kg/m3 dense.")
        row, = (row for row in evidence_rows(desk.book["turns"][0]["checks"][2]["response"]["result"]))
        self.assertEqual((row["status"], row["details"]["within_target"]), ("inconclusive", False))

    def test_a_reading_writes_what_it_cannot_format_as_it_came(self):
        # Only a number is written to its figures. Anything else in a row's target or state is written as it came, so
        # a pause never fails on how a solver wrote what it computed.
        from milfoil.inquiry import _reading
        self.assertEqual(_reading(dict(value=1.5, unit="K", target=["low", "high"], within_target=False)),
                         "computed 1.5 K, outside the claim's target of low to high")
        self.assertEqual(_reading(dict(value=2.0, fluid="Water", state=dict(T="warm", P=101325.0))),
                         "computed 2 for Water at T warm and P 101325")
        self.assertIsNone(_reading(dict(value=True)))

    def test_a_solver_that_held_a_claim_of_the_question_is_not_paused(self):
        # CoolProp holds water's density at body temperature and misses blood's thickness with water's. It took the
        # question, so a pause citing the claim it missed is refused, and its finding says what it found.
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "coolprop"], rubric=RISE))
        dense = dict(id="dense", statement="Water at body temperature is 990 to 1000 kg/m3 dense.",
                     parameters=dict(coolprop=BLOOD["parameters"]["coolprop"] | dict(output="D", target=[990, 1000])),
                     stages=[dict(solvers=["coolprop"])])
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy")), evaluate(dense, BLOOD)))
        statuses = [row["status"] for row in evidence_rows(desk.book["turns"][0]["checks"][2]["response"]["result"])]
        self.assertEqual(statuses, ["supported", "inconclusive"])
        with self.assertRaisesRegex(ValueError, "coolprop held a claim you sent it on this turn, so it has taken this "
                                                "question and is not paused"):
            send(desk, "respond", reply=pause())
        self.assertFalse(desk.book["turns"][0].get("pauses"))
        book = send(desk, "respond", reply=concluded(said(1, CUP_SAID), said(2, BLOOD_SAID)))["thread"]
        self.assertEqual(book["phase"], "ready", book["error"])

    def test_a_request_its_solver_could_not_read_is_no_attempt(self):
        # A binding that names a fluid CoolProp does not know fails, and so does one without its state, and the engine
        # refuses a claim that names CoolProp twice in one stage. CoolProp reads none of them, so none is an attempt.
        coolprop = BLOOD["parameters"]["coolprop"]
        for broken, says in (
                (BLOOD | dict(parameters=dict(coolprop=dict(coolprop, fluid="Nope"))), "Correct coolprop for blood"),
                (BLOOD | dict(parameters=dict(coolprop={key: value for key, value in coolprop.items() if key != "state"})),
                 "Correct coolprop for blood"),
                (BLOOD | dict(stages=[dict(solvers=["coolprop", "coolprop"])]), "Correct the evaluate request")):
            desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "coolprop"], rubric=RISE))
            with self.subTest(broken=broken):
                with self.assertRaisesRegex(ValueError, says):
                    send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy")), evaluate(broken)))
                with self.assertRaisesRegex(ValueError, "Before pausing coolprop.*is no attempt"):
                    send(desk, "respond", reply=pause())
                # Once it reads the question's own claim and cannot meet it, the pause stands.
                send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy")), evaluate(BLOOD)))
                entry, = send(desk, "respond", reply=pause())["thread"]["turns"][0]["pauses"]
                self.assertEqual(entry["check"], 2)

    def test_a_solver_milfoil_itself_fails_on_pauses_after_two_different_claims(self):
        # A fault in Milfoil once CoolProp has read the whole binding: it cannot ask the library which version it is.
        broken = AttributeError("module 'CoolProp.CoolProp' has no attribute 'get_global_param_string'")
        failing = "Milfoil itself failed running coolprop for {}: AttributeError: " + str(broken)
        coolprop = BLOOD["parameters"]["coolprop"]
        room = BLOOD | dict(id="room", statement="Water at room temperature is as thick as blood: 3 to 4 mPa s.",
                            parameters=dict(coolprop=coolprop | dict(state=dict(T=298.15, P=101325))))
        with patch("formalgen.solver_thermo._source", side_effect=broken):
            desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "coolprop"], rubric=RISE))
            # A request that CoolProp or the engine could not read is still no attempt.
            for malformed in (BLOOD | dict(parameters=dict(coolprop=coolprop | dict(fluid="Nope"))),
                              BLOOD | dict(parameters=dict(coolprop={k: v for k, v in coolprop.items() if k != "state"})),
                              BLOOD | dict(stages=[dict(solvers=["coolprop", "coolprop"])])):
                with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, "^Correct "):
                    send(desk, "respond", reply=run(evaluate(malformed), CAFFEINE, evaluate(model("sympy"))))
            with self.assertRaisesRegex(ValueError, "Before pausing coolprop"):
                send(desk, "respond", reply=pause())
            # A claim it read that Milfoil failed on is no fault of what was sent. One alone is no attempt yet, nor the
            # same claim again under another name.
            for claim in (BLOOD, BLOOD | dict(id="again")):
                with self.assertRaisesRegex(ValueError, re.escape(failing.format(claim["id"]))):
                    send(desk, "respond", reply=run(evaluate(claim), CAFFEINE, evaluate(model("sympy"))))
                with self.assertRaisesRegex(ValueError, "Before pausing coolprop"):
                    send(desk, "respond", reply=pause())
            # Once Milfoil fails on a second claim it read, the pause stands, with the error in Milfoil's own words. One
            # whose save fails answers for none of them.
            with self.assertRaisesRegex(ValueError, re.escape(failing.format("room"))):
                send(desk, "respond", reply=run(evaluate(room), CAFFEINE, evaluate(model("sympy"))))
            with patch.object(Inquiry, "_commit", side_effect=sqlite3.OperationalError("database is locked")):
                with self.assertRaises(sqlite3.OperationalError):
                    send(desk, "respond", reply=pause())
            entry, = send(desk, "respond", reply=pause())["thread"]["turns"][0]["pauses"]
            self.assertEqual((entry["attempt"], entry["check"], entry["alternative"], entry["seen"]),
                             ("error", None, "z3", f"CoolProp failed on 2 different claims it read: AttributeError: {broken}"))
            # A reply in words keeps it chosen, and another pause waits on two more failures.
            send(desk, "turn", text="Keep CoolProp: the update that mends it is out.")
            with self.assertRaisesRegex(ValueError, "Before pausing coolprop"):
                send(desk, "respond", reply=pause())
            # Where every solver this desk runs is chosen, none is left to take its place, and the person may answer
            # without it.
            runs = [name for name, card in CARDS.items() if card.offered and card.hosted]
            desk = self.desk(dict(lenses=["balance"], solvers=runs, rubric=RISE))
            for claim in (BLOOD, room):
                with self.assertRaisesRegex(ValueError, re.escape(failing.format(claim["id"]))):
                    send(desk, "respond", reply=run(evaluate(claim)) | dict(partial=True))
            with self.assertRaisesRegex(ValueError, "none is left to take coolprop's place. Send alternative null: the "
                                                    "person then tells you how to go on"):
                send(desk, "respond", reply=pause())
            entry, = send(desk, "respond", reply=pause(alternative=None))["thread"]["turns"][0]["pauses"]
            self.assertEqual((entry["attempt"], entry["alternative"]), ("error", None))
            send(desk, "resume")
            send(desk, "respond", reply=run(CAFFEINE, evaluate(played(*(name for name in runs if name in GENERAL))),
                                            evaluate(THROUGH)))
            found = said(1, CUP_SAID + " Z3, SciPy and SimPy find it above 0 across the ranges, and PyMC could not "
                                       "decide on them alone.")
            self.assertEqual(send(desk, "respond", reply=concluded(found, said(2, THROUGH_SAID)))["thread"]["phase"],
                             "ready")

    def test_a_researcher_can_answer_a_pause_in_words(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "desk.sqlite"
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy", "pymc"], rubric=RISE), path)
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy", "pymc"))))
        undecided = dict(solver="pymc", tried="The rise a cup brings, less what a daily habit takes off it, over its "
                                              "ranges.",
                         why="It needs measured results to move its chance, and the question gave it none.",
                         alternative="z3")
        # SymPy held the claim, so it took the question. PyMC could not decide it on the ranges alone.
        with self.assertRaisesRegex(ValueError, "sympy held a claim you sent it"):
            send(desk, "respond", reply=dict(checks=[], answer=None, pause=undecided | dict(solver="sympy")))
        entry, = send(desk, "respond", reply=dict(checks=[], answer=None, pause=undecided))["thread"]["turns"][0]["pauses"]
        self.assertEqual(entry["check"], 1)
        self.assertTrue(entry["seen"].startswith("PyMC could not decide: Before any results"))
        # A pause waits for the researcher on any desk that reopens it.
        reopened = Inquiry(path, responder=Mock())
        self.assertEqual(reopened.book["phase"], "waiting")
        reopened.db.close()
        for action, data in (("resume", dict(text="Keep it")), ("turn", dict(text=""))):
            with self.assertRaisesRegex(ValueError, "Take the solver the pause offers, or answer the pause in words"):
                send(desk, action, **data)
        words = "Keep PyMC: four trials measured rises of 3.1, 4.2, 2.8 and 5.0 mmHg after a cup."
        book = send(desk, "turn", text=words)["thread"]
        entry, = book["turns"][0]["pauses"]
        self.assertEqual((entry["reply"], entry["accepted"], book["phase"]), (words, False, "waiting"))
        self.assertEqual(book["design"]["solvers"], ["sympy", "pymc"])
        self.assertEqual(context_for(book)["pauses"], book["turns"][0]["pauses"])
        # The check the first pause cited is not a new attempt.
        with self.assertRaisesRegex(ValueError, "Before pausing pymc"):
            send(desk, "respond", reply=dict(checks=[], answer=None, pause=undecided))
        # With the trials' results it decides.
        send(desk, "respond", reply=run(evaluate(model("sympy", "pymc", data=TRIALS))))
        send(desk, "respond", reply=concluded(said(1, CUP_SAID + " PyMC could not decide on the ranges alone."),
                                              said(2, TRIALS_SAID)))
        self.assertTrue(all(row["matched"] for row in replay(unpack(pack(desk.book, desk.layout))[0])))

    def test_an_answer_may_suggest_solvers_for_the_next_turn(self):
        desk = self.desk(dict(lenses=["balance"], solvers=["sympy"], rubric=RISE))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))
        adds = "It would find the largest and smallest rise the ranges allow."
        reply = concluded(said(1, CUP_SAID))
        for offered, says in (([dict(solver="sympy", adds=adds)], "not selected"),
                              ([dict(solver="clingo", adds=adds)], "not selected"),
                              ([dict(solver="scipy", adds=" ")], "one plain sentence"),
                              ([dict(solver="scipy", adds=adds)] * 2, "once")):
            reply["answer"]["suggestions"] = offered
            with self.subTest(offered=offered), self.assertRaisesRegex(ValueError, says):
                send(desk, "respond", reply=reply)
        reply["answer"]["suggestions"] = [dict(solver="scipy", adds=adds)]
        state = send(desk, "respond", reply=reply)
        self.assertEqual(state["thread"]["turns"][0]["answer"]["suggestions"], [dict(solver="scipy", adds=adds)])
        self.assertIn("setup", [section["kind"] for section in inquiry_view(state)["sections"]])
        # A suggestion is offered, never selected: the next turn adds it only when the researcher does.
        self.assertEqual(state["thread"]["design"]["solvers"], ["sympy"])
        send(desk, "configure", design=dict(lenses=["balance"], solvers=["sympy", "scipy"], rubric=RISE))
        send(desk, "turn", text="And for someone who drinks it every day?")
        with self.assertRaisesRegex(ValueError, "one stage of sympy, scipy"):
            send(desk, "respond", reply=run(CAFFEINE, evaluate(model("sympy"))))

    def test_a_reported_outcome_is_looked_at_with_solvers_too(self):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Will starting earlier help our shipments?", design=dict(lenses=["balance"], solvers=[],
                                                                                       rubric=""))
        look(desk)
        reply = tank()
        contrast = dict(explanation="Time helps.", alternative="Easier orders arrive early.", test="Compare similar orders.")
        reply["answer"]["contrast"] = contrast
        send(desk, "respond", reply=reply)
        send(desk, "turn", text="We matched orders. The advantage disappeared.")
        send(desk, "respond", reply=report("The advantage disappeared.", "alternative", check=None, test=None))
        # The report came first and alone. The turn then chooses its solvers like any other before it calculates.
        with patch("milfoil.agent.run") as engine:
            with self.assertRaisesRegex(ValueError, "Choose solvers before calculating"):
                send(desk, "respond", reply=batch(experiments()["Tank capacity"] | dict(claims=[])))
            engine.assert_not_called()
        look(desk)
        reply["answer"]["contrast"] = contrast | dict(test="Compare workloads on the same day.")
        self.assertEqual(send(desk, "respond", reply=reply)["thread"]["phase"], "ready")

    def test_an_alternative_every_request_for_which_is_refused_pauses_again(self):
        # On a hosted desk, which cannot run pyAgrum, the researcher took z3 in its place, and every model the agent wrote
        # for z3 put a result on a quantity with no range. Z3 is never dropped by itself: the turn pauses it again, with
        # the last refusal and what is left.
        fixed = CUP | dict(quantities=CUP["quantities"] | dict(tolerance=dict(low=0.5, high=0.5)),
                           data=[dict(of="tolerance", values=[0.4, 0.6])])
        unbound = run(evaluate(dict(id="answer", parameters=dict(model=fixed), stages=[dict(solvers=["z3"])])))
        away = dict(checks=[], answer=None, pause=dict(
            solver="pyagrum", tried="Nothing could be sent to it, because this desk does not run pyagrum.",
            why="It runs only on a local desk or the command line.", alternative="z3"))
        start = (prepare(dict(lenses=["balance"], solvers=["pyagrum"], rubric=RISE)), run(CAFFEINE) | dict(partial=True), away,
                 unbound, unbound, unbound)
        for answered, ending in (("resume", (run(evaluate(model("sympy"))), concluded(said(1, CUP_SAID), native=True))),
                                 ("turn", (concluded(native=True),))):
            with self.subTest(answered=answered):
                home = fake_codex(self, *[dict(reply=reply) for reply in (*start, *ending)])
                desk = Inquiry(responder=codex_turn)
                self.enterContext(closing(desk.db))
                send(desk, "turn", text=COFFEE, design=dict(lenses=[], rubric="", solvers=["pyagrum"]))
                book = settled(desk)
                self.assertEqual(book["phase"], "waiting", book["error"])
                send(desk, "resume")
                book = settled(desk)
                self.assertEqual(book["phase"], "waiting", book["error"])
                first, again = book["turns"][0]["pauses"]
                self.assertTrue(first["accepted"])
                self.assertEqual((again["solver"], again["attempt"], again["check"], again["alternative"]),
                                 ("z3", "refused", None, "sympy"))
                self.assertIn("tolerance is fixed at 0.5", again["seen"])
                self.assertIn("could not be bound", again["why"])
                # Taking sympy runs it in z3's place; a reply in words answers without z3, and either way the turn ends.
                if answered == "resume":
                    send(desk, "resume")
                else:
                    send(desk, "turn", text="Answer without Z3.")
                book = settled(desk)
                self.assertEqual(book["phase"], "ready", book["error"])
                self.assertEqual(len(codex_calls(home)), len(start) + len(ending))
                self.assertTrue(all(row["matched"] for row in replay(unpack(pack(book, desk.layout))[0])))

    def test_a_question_from_the_literature_is_answered_by_working_its_solvers(self):
        studies = automatic()
        studies["no_run"] = dict(kind="discussion", reason="Trials report a small rise after a cup.")
        suggested = concluded(said(1, CUP_SAID + " PyMC could not decide on the ranges alone."), said(2, TRIALS_SAID),
                              native=True)
        suggested["answer"]["suggestions"] = [dict(solver="scipy", adds="It would find the largest and smallest rise.")]
        daily = model("sympy", "pymc", "scipy", data=TRIALS)
        swapped = said(3, "With the trials' results, SciPy puts a daily drinker's rise between 0.5 and 5.4 mmHg, Z3 "
                          "finds no case where it is not above 0, PyMC gives a rise above 0 over 99% and SymPy places "
                          "it at 2.3 mmHg.")
        home = fake_codex(self, *[dict(reply=reply) for reply in (
            studies, prepare(dict(lenses=["balance"], solvers=[], rubric=RISE)),
            prepare(dict(lenses=["balance"], solvers=["sympy", "pymc"], rubric=RISE)), run(CAFFEINE),
            run(CAFFEINE, evaluate(model("sympy", "pymc"))), run(evaluate(model("sympy", "pymc", data=TRIALS))),
            concluded(native=True), suggested,
            run(CAFFEINE, evaluate(daily), evaluate(BLOOD)), pause(),
            run(evaluate(model("sympy", "pymc", "scipy"))),
            run(evaluate(model("sympy", "pymc", "scipy", "z3", data=TRIALS))),
            concluded(swapped, native=True))])
        desk = Inquiry(responder=codex_turn)
        self.enterContext(closing(desk.db))
        send(desk, "turn", text=COFFEE)
        book = settled(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        corrections = [json.loads(call["prompt"].splitlines()[-1]).get("correction", "") for call in codex_calls(home)]
        # Neither studies alone, nor a setup without a solver, nor an answer silent on what its solvers found answered
        # it. The answer came once each solver had worked on the question.
        self.assertIn("Choose one to six lenses with prepare", corrections[1])
        self.assertIn("Choose at least one solver", corrections[2])
        self.assertIn("one stage of sympy, pymc", corrections[4])
        self.assertIn("what sympy found about this question", corrections[7])
        first = book["turns"][0]
        self.assertEqual([c["request"]["operation"] for c in first["checks"]], ["experiment", "evaluate", "evaluate"])
        # The studies' results let PyMC decide what it could not on the ranges alone.
        self.assertEqual([row["status"] for check in first["checks"] for row in evidence_rows(check["response"]["result"])
                          if row["solver"] == "pymc"], ["inconclusive", "supported"])
        self.assertEqual(first["answer"]["suggestions"], suggested["answer"]["suggestions"])
        # The researcher adds the suggestion and picks a solver of their own, which cannot take the question.
        send(desk, "configure", design=dict(lenses=["balance"], solvers=["sympy", "pymc", "scipy", "coolprop"], rubric=RISE))
        send(desk, "turn", text="And for someone who drinks it every day?")
        book = settled(desk)
        self.assertEqual(book["phase"], "waiting", book["error"])
        entry, = book["turns"][1]["pauses"]
        self.assertEqual((entry["solver"], entry["alternative"], entry["check"]), ("coolprop", "z3", 2))
        self.assertEqual(entry["seen"], f"CoolProp {WATERY}: {BLOOD['statement']}")
        self.assertIn("pause", codex_calls(home)[-1]["schema"]["required"])
        send(desk, "resume")
        book = settled(desk)
        self.assertEqual(book["phase"], "ready", book["error"])
        calls = codex_calls(home)
        self.assertTrue(json.loads(calls[10]["prompt"].splitlines()[-1])["pauses"][0]["accepted"])
        self.assertIn("one stage of sympy, pymc, scipy, z3", json.loads(calls[11]["prompt"].splitlines()[-1])["correction"])
        self.assertEqual(book["design"]["solvers"], ["sympy", "pymc", "scipy", "z3"])
        self.assertEqual(len(calls), 13)
        self.assertTrue(all(row["matched"] for row in replay(unpack(pack(book, desk.layout))[0])))

    def test_chat_stops_at_a_pause_and_resume_takes_the_offered_solver(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from milfoil import chat

        database = Path(self.enterContext(TemporaryDirectory())) / "chats.sqlite"
        answered = concluded(said(2, "Z3 finds no case inside the ranges where a cup's rise is not above 0."), native=True)
        home = fake_codex(self, *[dict(reply=reply) for reply in (
            prepare(dict(lenses=["balance"], solvers=["coolprop"], rubric=RISE)), run(CAFFEINE, evaluate(BLOOD)),
            pause(), run(evaluate(model("z3"))), answered)])

        def ask(*flags, text=""):
            with (patch.object(chat, "chat_database", return_value=database), patch("sys.stdin", StringIO(text)),
                  redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err):
                try:
                    chat.main(["--thread", "coffee", *flags])
                except SystemExit as stop:
                    return stop.code, out.getvalue(), err.getvalue()
            return 0, out.getvalue(), err.getvalue()

        code, out, err = ask("--resume")
        self.assertEqual(code, 2)
        self.assertIn("No paused turn waits for an answer", err)
        code, out, err = ask(text=COFFEE)
        self.assertEqual(code, 2)
        # The person decides, never the agent that called milfoil chat.
        self.assertIn("Ask the person which they want; never resume on your own", err)
        self.assertIn("or answer without the paused one where it offers none, run milfoil chat --resume", err)
        self.assertEqual({key: json.loads(out)["paused"][key] for key in TRIED}, TRIED)
        code, out, err = ask("--resume")
        self.assertEqual((code, json.loads(out)["title"]), (0, answered["answer"]["title"]), err)
        self.assertEqual(len(codex_calls(home)), 5)
        # The agent at the desk is told the same, and so is one that works the desk through the skill.
        self.assertIn("Ask the person; never resume on your own", " ".join(INSTRUCTIONS.split()))
        skill = Path(__file__).parents[1] / "formalgen" / "skills" / "milfoil" / "SKILL.md"
        self.assertIn("never resume on your own", skill.read_text())


# A question about a loop, and what one turn sent for it: arrows of one step with no loop, the loop itself, and the effect
# of B on A with every chance an even split and a common cause the question never names.
LOOP_QUESTION = "Does gene A's activation require gene B in a three-gene feedback loop?"


def _arrow(text, source="Assumed for the illustrative loop."):
    return dict(arrow=text, basis="usual", source=source)


ONE_STEP = dict(id="first_activation", statement="the signal for activation of gene a keeps going", parameters=dict(aeon=dict(
    arrows=[_arrow("b_now -> a_next"), _arrow("c_now -> a_next")],
    calm=dict(called="absence of an activation signal", when=dict(a_next=False)),
    outside=dict(b_now=dict(basis="told", source="The question asks about holding B inactive.", **{"is": False}), c_now="open"),
    trouble=dict(called="the signal for activation of gene a", when=dict(a_next=True)))), stages=[dict(solvers=["aeon"])])
LOOP = dict(id="lasting_activity", statement="activity of gene a keeps going", parameters=dict(aeon=dict(
    arrows=[_arrow("gene_a -> gene_b"), _arrow("gene_b -> gene_c"), _arrow("gene_c -> gene_a"), _arrow("gene_b -> gene_a")],
    calm=dict(called="inactivity of gene a", when=dict(gene_a=False)),
    trouble=dict(called="activity of gene a", when=dict(gene_a=True)))), stages=[dict(solvers=["aeon"])])


def two(chance):
    """A row of chances for a thing with two states, active at chance: a number, or a range that leaves the rest of
    its best to inactive."""
    best = chance.get("best", (chance["low"] + chance["high"]) / 2) if isinstance(chance, dict) else chance
    return dict(active=chance, inactive=1 - best)


def effect_of_b(*rows, hidden=None, label="unmeasured common regulatory influence"):
    """What pyAgrum was asked of B and A, with the chances of b_now, c_now and a_next for each of its four causes."""
    rows = rows or [dict(low=1e-6, high=0.999999, best=0.5)] * 6
    given = [{}, {}, *({"b_now": b, "c_now": c} for b in ("inactive", "active") for c in ("inactive", "active"))]
    binding = dict(things={name: ["inactive", "active"] for name in ("a_next", "b_now", "c_now")},
                   arrows=["b_now -> a_next", "c_now -> a_next"],
                   chances=[dict(of=of, chances=two(chance), **(dict(given=cause) if cause else {}))
                            for of, cause, chance in zip(("b_now", "c_now", *["a_next"] * 4), given, rows)],
                   effect={"of": "b_now", "doing": "active", "instead": "inactive", "on": "a_next", "outcome": "active",
                           "claim": [">", 0]},
                   labels=dict(b_now="current activity of B", a_next="activation of A at the next update"))
    if hidden:
        binding["hidden"] = {"background": hidden}
        binding["labels"]["background"] = label
    return dict(id="activation_effect", statement="Activating B raises the chance that A becomes active next.",
                parameters=dict(pyagrum=binding), stages=[dict(solvers=["pyagrum"])])


# Chances of the kind a source or what is usual gives: B and C often on, and A switched on far more often with B.
SOURCED = (0.6, 0.5, 0.05, 0.3, 0.6, 0.9)
# A clinic's morning: patients come every 5 minutes and three nurses each spend about 12 minutes with one.
CLINIC = dict(quantities=dict(minutes_between=dict(low=4, high=6, unit="min"), care_minutes=dict(low=10, high=14, unit="min")),
              result="average_wait", unit="min", formula="care_minutes ** 4 / (3 * minutes_between) ** 3",
              claim=["<", 30])
CLINIC_STEPS = dict(unit="min", run="shift", come=dict(who="patients", every="minutes_between", until=480),
                    steps=[dict(name="nursing", takes="care_minutes", places=3)], measure={"of": "wait", "take": "average"})


class HollowBindings(unittest.TestCase):
    """A binding that passes its solver's rules and settles nothing about the question is sent back, saying what to
    change. Each shape here came from a real turn."""

    def desk(self, question, solvers):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        self.enterContext(patch.object(import_module("formalgen.milfoil"), "LOCAL", True))
        send(desk, "turn", text=question, design=dict(lenses=["balance"], solvers=solvers, rubric=RISE))
        return desk

    def refused(self, desk, claims, message):
        with (patch("milfoil.agent.run", side_effect=AssertionError("Milfoil ran a binding that settles nothing")),
              self.assertRaisesRegex(ValueError, message)):
            send(desk, "respond", reply=run(CAFFEINE, evaluate(*claims)))

    def test_simpy_counts_only_where_it_plays_out_steps(self):
        desk = self.desk("Will a clinic with 3 nurses keep waits under 30 minutes?", ["simpy"])
        drawn = dict(id="answer", parameters=dict(model=CLINIC), stages=[dict(solvers=["simpy"])])
        self.refused(desk, [drawn], r"SimPy plays out steps.*choose SymPy or SciPy")
        played = drawn | dict(parameters=dict(model=CLINIC, fuller=dict(simpy=dict(steps=CLINIC_STEPS))))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(played)))
        self.assertIn("Played out one by one", context_for(desk.book)["checks"][1]["result_excerpt"])

    def test_simpy_pauses_where_the_question_has_no_steps_to_play_out(self):
        desk = self.desk(COFFEE, ["sympy", "simpy"])
        drawn = dict(solver="simpy", tried="The rise a cup brings, as the one model the formula solvers read.",
                     why="A cup's rise in pressure has nobody who comes, waits or is served, so nothing plays out.",
                     alternative="scipy")
        with self.assertRaisesRegex(ValueError, "Before pausing simpy"):
            send(desk, "respond", reply=dict(checks=[], answer=None, pause=drawn))
        self.refused(desk, [model("sympy", "simpy")], "Where the question has no steps to play out, pause SimPy")
        entry, = send(desk, "respond", reply=dict(checks=[], answer=None, pause=drawn))["thread"]["turns"][0]["pauses"]
        self.assertEqual((entry["attempt"], entry["check"], entry["seen"]),
                         ("inconclusive", None, "SimPy found no steps to play out in the claim it was sent: "
                                                "Systolic change is above 0 mmHg"))

    def test_a_loop_question_puts_a_loop_to_aeon(self):
        desk = self.desk(LOOP_QUESTION, ["aeon"])
        self.refused(desk, [ONE_STEP], "The question is about a loop, but these AEON arrows have none")
        # The claim's own words say so too, where the question was asked in others.
        other = self.desk("Does gene A need gene B?", ["aeon"])
        self.refused(other, [ONE_STEP | dict(statement="the feedback keeps gene a on")], "about a loop")
        # Arrows without a loop answer a question that names none.
        send(other, "respond", reply=run(CAFFEINE, evaluate(ONE_STEP)))
        send(desk, "respond", reply=run(CAFFEINE, evaluate(LOOP)))
        self.assertIn("loop", context_for(desk.book)["checks"][1]["result_excerpt"])

    def test_pyagrum_refuses_an_effect_from_even_splits_alone(self):
        desk = self.desk(LOOP_QUESTION, ["pyagrum"])
        self.refused(desk, [effect_of_b(hidden=["b_now", "a_next"])], "Every chance in this pyAgrum binding is an even split")
        self.refused(desk, [effect_of_b(*[0.5] * 6)], "even split")
        # A range that leans one way, with nothing counted, is a sourced guess and is taken.
        send(desk, "respond", reply=run(CAFFEINE, evaluate(effect_of_b(*SOURCED[:5], dict(low=0.8, high=0.95)))))
        self.assertEqual(len(desk.book["turns"][0]["checks"]), 2)

    def test_pyagrum_refuses_a_common_cause_nobody_named(self):
        desk = self.desk(LOOP_QUESTION, ["pyagrum"])
        self.refused(desk, [effect_of_b(*SOURCED, hidden=["b_now", "a_next"])],
                     "hidden cause unmeasured common regulatory influence is named neither in the question")
        # Beside the same drawing without it, the reader sees what it changes.
        send(desk, "respond", reply=run(CAFFEINE, evaluate(effect_of_b(*SOURCED, hidden=["b_now", "a_next"]),
                                                           effect_of_b(*SOURCED) | dict(id="without_it"))))
        # A cause the question names, or one given a strength, and sourced chances alone, are all taken.
        named = self.desk(LOOP_QUESTION + " A shared regulatory signal may drive both.", ["pyagrum"])
        send(named, "respond", reply=run(CAFFEINE, evaluate(effect_of_b(*SOURCED, hidden=["b_now", "a_next"]))))
        for claim in (effect_of_b(*SOURCED, hidden=dict(affects=["b_now", "a_next"], strength=dict(common=2, changes=2))),
                      effect_of_b(*SOURCED)):
            fresh = self.desk(LOOP_QUESTION, ["pyagrum"])
            send(fresh, "respond", reply=run(CAFFEINE, evaluate(claim)))
            self.assertEqual(len(fresh.book["turns"][0]["checks"]), 2)

    def test_the_agent_is_told_to_bind_solvers_to_what_settles_the_question(self):
        skill = (Path(__file__).parents[1] / "formalgen" / "skills" / "milfoil" / "SKILL.md").read_text()
        desk = (Path(__file__).parents[1] / "docs" / "workbench.md").read_text()
        for told in (" ".join(INSTRUCTIONS.split()), skill, desk):
            for words in ("public reference values exist", "exposure and population", "send at least one corrected claim"):
                self.assertIn(words, told)
        # What only one solver does well is said where that solver is chosen, and in the skill and the desk's own guide.
        for told in (CARDS["scipy"].guide, skill, desk):
            self.assertIn("where the choice flips and the worst plausible case", told)
        for told in (CARDS["simpy"].guide, CARDS["aeon"].guide):
            self.assertIn("Milfoil sends back", told)
