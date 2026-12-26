"""Every turn looks at its topic through every lens, one at a time and then all together. Only a broken lens is missing."""

from copy import deepcopy
import json
import re
import unittest
from unittest.mock import patch

from milfoil.inquiry import Inquiry, context_for
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.workbench import board_turn, inquiry_view

from test_inquiry import JOINED, answer, prepare, reading, readings, send

BOTH = dict(lenses=["balance", "heat"], solvers=["sympy"], rubric="Explain it.")
TANK = dict(version="milfoil/experiment/v1", kind="simulation", model="balance", question="How full is the tank?",
            fixed=dict(initial=12, outflow=2, duration=4, capacity=20), controls=dict(inflow=["2", "3", "4"]), displays=["volume"])
WATER = dict(version="milfoil/experiment/v1", kind="simulation", model="heat", question="How fast does the water warm?",
             fixed=dict(C=50000, initial_K=290, bath_K=330, G=20, power_W=0), controls=dict(time_s=["0", "1800", "3600"]),
             displays=["temperature_K", "outflow_W"])


# The claim the chosen solver works on in every turn here: how full the tank can get.
FULL = dict(version="milfoil/v1", operation="evaluate", claims=[dict(
    id="full", parameters=dict(model=dict(
        quantities=dict(inflow=dict(low=2, high=4, unit="L/s")), result="volume", unit="L", formula="12 + 4*(inflow - 2)",
        claim=["<=", 20])), stages=[dict(solvers=["sympy"])])])


def run(*documents, partial=False):
    """A batch of experiments. The last batch of a turn works its chosen solver too, as every turn does."""
    checks = [dict(purpose=doc["question"], request_json=json.dumps(dict(
        version="milfoil/v1", operation="experiment", action="run", document=doc))) for doc in documents]
    if not partial:
        checks.append(dict(purpose="How full can the tank get?", request_json=json.dumps(FULL)))
    return dict(answer=None, partial=partial, checks=checks)


def broken(lens, topic="How one body warms another over an hour"):
    return dict(checks=[], answer=None, broken=[dict(lens=lens, topic=topic)])


class LookingTests(unittest.TestCase):
    def desk(self, design=BOTH, text="Why is the water still cold?"):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text=text, design=design)
        return desk

    def refused(self, desk, reply, *errors):
        before = desk.revision
        with self.assertRaises(ValueError) as caught:
            send(desk, "respond", reply=reply)
        for error in errors:
            self.assertIn(error, str(caught.exception))
        self.assertEqual(desk.revision, before)

    def test_each_lens_runs_on_its_own_and_one_run_joins_them(self):
        desk = self.desk()
        self.refused(desk, answer(discussion=False), "Look at the topic through balance and heat before answering")
        self.refused(desk, answer(), "Look at the topic through balance and heat before answering")
        self.refused(desk, run(TANK), "Run heat on its own")
        self.refused(desk, run(JOINED), "Run balance and heat on their own")
        self.refused(desk, run(TANK, WATER), "joins balance and heat")
        self.refused(desk, run(TANK, JOINED) | dict(limits=[dict(item="heat", reason="Nothing here is warm.")]), "Run heat on its own")
        send(desk, "respond", reply=run(TANK, WATER, partial=True))
        self.refused(desk, answer(discussion=False), "joins balance and heat")
        send(desk, "respond", reply=run(JOINED))
        self.assertEqual(send(desk, "respond", reply=answer(discussion=False))["thread"]["phase"], "ready")

    def test_the_figure_of_a_reading_follows_one_line(self):
        desk = self.desk()
        busy = WATER | dict(controls=WATER["controls"] | dict(initial_K=["280", "290"]),
                            fixed={k: v for k, v in WATER["fixed"].items() if k != "initial_K"})
        still = WATER | dict(controls={}, fixed=WATER["fixed"] | dict(time_s=60))
        # Said before anything runs, in an early batch too, while the turn has room to mend it.
        for partial in (True, False):
            self.refused(desk, run(TANK, busy, JOINED, partial=partial), "The run of heat on its own sweeps initial_K and time_s at once",
                         "sweep one input in controls, put what you compare in hypotheses")
        self.refused(desk, run(TANK, still, JOINED), "The run of heat on its own sweeps no input")
        crowd = JOINED | dict(controls=JOINED["controls"] | {"water.time_s": ["1800", "3600"]},
                              fixed={k: v for k, v in JOINED["fixed"].items() if k != "water.time_s"})
        self.refused(desk, run(TANK, WATER, crowd), "The run that joins the lenses sweeps inflow and water.time_s at once")
        # A wider sweep is welcome beside it. The reading rests on the one with a line.
        send(desk, "respond", reply=run(busy, TANK, WATER, JOINED))
        reply = answer(discussion=False)
        due = readings(desk.book["turns"][-1])
        reply["answer"] |= due
        self.refused(desk, reply, "Check 0 sweeps initial_K and time_s at once")
        due["through"][1]["check"] = 2
        send(desk, "respond", reply=reply | dict(answer=reply["answer"] | due))

    def test_an_early_batch_leaves_room_for_every_lens(self):
        desk = self.desk()
        extra = [TANK | dict(fixed=TANK["fixed"] | dict(initial=n)) for n in range(11)]
        self.refused(desk, run(*extra, partial=True), "This leaves room for 1 more checks, and the turn still owes 3",
                     "and one with the claims of the chosen solvers still to run")
        # The chosen solver's claim needs room of its own.
        self.refused(desk, run(*extra[:10], partial=True), "This leaves room for 2 more checks, and the turn still owes 3")
        send(desk, "respond", reply=run(*extra[:9], partial=True))
        send(desk, "respond", reply=run(WATER, JOINED))

    def test_a_reading_rests_on_its_own_lens_and_says_what_stands_for_what(self):
        desk = self.desk()
        still = WATER | dict(fixed=WATER["fixed"] | dict(bath_K=290))
        send(desk, "respond", reply=run(TANK, WATER, JOINED, still))
        due = readings(desk.book["turns"][-1])

        def change(edit):
            reply = answer(discussion=False)
            reply["answer"] |= deepcopy(due)
            edit(reply["answer"])
            return reply

        def heat(**values):
            return lambda a: a["through"][1].update(values)

        def stands(edit):
            return lambda a: edit(a["through"][1]["stands"])
        oscillation = reading("oscillation", 0, "volume", {})
        for edit, error in [
                (lambda a: a["through"].pop(), "Look at the topic through heat and give the reading in through"),
                (lambda a: a["through"].append(oscillation), "This turn does not look through oscillation"),
                (lambda a: a["through"].append(a["through"][0]), "Give each lens one reading"),
                (heat(sees=due["through"][0]["sees"].upper()), "Two readings say the same"),
                (heat(check=2), "check 2 is not a run of this lens alone. Its own runs are checks 1 and 3"),
                (heat(check=0), "check 0 is not a run of this lens alone"),
                (heat(check=9), "check 9 is not a run of this lens alone"),
                (heat(display="time_s"), "time_s is not a display of check 1. Choose outflow_W or temperature_K"),
                (heat(check=3, display="temperature_K"), "Check 3 gives heat the same result at every setting"),
                (heat(sees="Heat flows."), "say in sees what this lens shows"),
                (heat(blind=" "), "say in blind what it cannot see here"),
                (stands(lambda items: items.pop(0)), "say in stands what C is in this topic"),
                (stands(lambda items: items.append(items[0])), "stands names each quantity once"),
                (stands(lambda items: items.append(dict(quantity="wind", means="the wind", unit=""))), "stands names each quantity once"),
                (stands(lambda items: next(i for i in items if i["quantity"] == "power_W").update(unit="%")), "power_W never passes 1"),
                (stands(lambda items: items[0].update(unit="−1 to +1")), "C has a range as its unit"),
                (stands(lambda items: items[0].update(unit="shares of the gain together with the los")), "C is cut off after 'shares"),
                (stands(lambda items: items[0].update(means="how slowly " * 7 + "the")), "C is cut off after 'how slowly"),
                (lambda a: a.update(together=None), "Say in together what the lenses show when they are joined"),
                (lambda a: a["together"].update(check=1), "check 1 does not join the lenses"),
                (lambda a: a["together"].update(display="volume"), "choose water.temperature_K as display"),
                (stands(lambda items: items.remove(next(i for i in items if i["quantity"] == "temperature_K"))),
                 "The joined figure shows water.temperature_K, so say what temperature_K is in this topic in stands of the reading of heat"),
                (lambda a: a["together"].update(sees="All fits."), "together: say in sees")]:
            with self.subTest(error=error):
                self.refused(desk, change(edit), error)
        # One message names every fault, so one reply can mend them all.
        both = change(heat(blind="", sees="Heat."))
        both["answer"]["through"][0]["blind"] = ""
        self.refused(desk, both, "Reading of balance: say in blind", "Reading of heat: say in sees", "; say in blind")
        send(desk, "respond", reply=change(stands(lambda items: items[0].update(means="m" * 79, unit="u" * 39))))
        self.assertEqual([look["lens"] for look in desk.book["turns"][-1]["answer"]["through"]], ["balance", "heat"])

    def follow(self, desk):
        """Answer as an agent that does exactly what each refusal about stands asks, starting from the displays alone.

        Two rules contradict each other when one asks for a name in stands that the other then refuses."""
        reply = answer(discussion=False)
        due = readings(desk.book["turns"][-1])
        for look in due["through"]:
            look["stands"] = [item for item in look["stands"] if item["quantity"] == look["display"]]
        reply["answer"] |= due
        stands = {look["lens"]: look["stands"] for look in due["through"]}
        for _ in range(6):
            try:
                return send(desk, "respond", reply=reply)
            except ValueError as error:
                said = str(error)
            self.assertNotIn("stands names each quantity once", said)
            asked = [(lens, name) for lens, faults in re.findall(r"Reading of (\w+): ([^.]*)", said)
                     for names in re.findall(r"say in stands what (.+?) (?:is|are) in this topic", faults)
                     for name in re.split(r", | and ", names)]
            asked += [(lens, name) for name, lens in
                      re.findall(r"say what (\S+) is in this topic in stands of the reading of (\w+)\.", said)]
            self.assertTrue(asked, said)
            for lens, name in dict.fromkeys(asked):
                stands[lens].append(dict(quantity=name, means=f"the {name.replace('_', ' ')}", unit=""))
        self.fail("The refusals about stands never settle")

    def test_every_name_a_rule_asks_for_in_stands_is_one_it_accepts(self):
        # A control that only feeds a projection, such as a pump setting that sets the inflow.
        pump = dict(controls=dict(pump=["1", "1.5", "2"]), projections=dict(inflow=dict(offset=0, terms=dict(pump=2))))
        steady = {k: v for k, v in JOINED["fixed"].items() if k != "water.time_s"} | dict(inflow=3)
        later = JOINED | dict(fixed=steady, controls={"water.time_s": ["0", "1800", "3600"]})
        for name, documents in [("each run sweeps an input", (TANK, WATER, JOINED)),
                                ("a projection in every run", (TANK | pump, WATER, JOINED | pump)),
                                ("a projection only where they join", (TANK, WATER, JOINED | pump)),
                                ("the joined run sweeps a later lens", (TANK, WATER, later))]:
            with self.subTest(name):
                desk = self.desk()
                send(desk, "respond", reply=run(*documents))
                self.assertEqual(self.follow(desk)["thread"]["phase"], "ready")

    def test_the_control_behind_a_projection_is_named_where_the_joined_figure_runs_along_it(self):
        pump = dict(controls=dict(pump=["1", "1.5", "2"]), projections=dict(inflow=dict(offset=0, terms=dict(pump=2))))
        desk = self.desk()
        send(desk, "respond", reply=run(TANK | pump, WATER, JOINED | pump))
        reply = answer(discussion=False)
        reply["answer"] |= readings(desk.book["turns"][-1])
        self.refused(desk, reply, "The joined figure shows pump, so say what pump is in this topic in stands of the reading "
                                  "of balance.")
        reply["answer"]["through"][0]["stands"].append(dict(quantity="pump", means="the pump setting", unit=""))
        view = inquiry_view(send(desk, "respond", reply=reply))
        together = next(section for section in view["sections"] if section["kind"] == "together")
        self.assertEqual(view["drawings"][str(together["element"])]["figure"]["terms"]["pump"]["means"], "the pump setting")

    def test_the_page_opens_with_the_readings_in_the_words_of_the_topic(self):
        desk = self.desk()
        send(desk, "respond", reply=run(TANK, WATER, JOINED))
        reply = answer(dict(kind="text", title="What to do", text="Heat less water at a time."), discussion=False)
        reply["answer"] |= readings(desk.book["turns"][-1])
        look = reply["answer"]["through"][1]
        look["display"] = "temperature_K"
        look["stands"] = [item for item in look["stands"] if item["quantity"] not in ("time_s", "outflow_W", "temperature_K")] + [
            dict(quantity="time_s", means="patience", unit="days"),
            dict(quantity="temperature_K", means="the mood of the bath", unit="points")]
        view = inquiry_view(send(desk, "respond", reply=reply))
        lead, tank, heat, together, *rest = view["sections"]
        self.assertEqual([s["kind"] for s in (lead, tank, heat, together)], ["lead", "lens", "lens", "together"])
        self.assertEqual([s["kind"] for s in rest], ["text", "evidence", "setup"])
        self.assertEqual((heat["title"], together["title"]), ("Heat transfer and relaxation", "All together"))
        self.assertEqual(heat["sees"], reply["answer"]["through"][1]["sees"])
        self.assertIn(dict(quantity="temperature", means="the mood of the bath", unit="points"), heat["stands"])
        join, = together["joins"]
        self.assertEqual((join["to"], join["reason"]), ("Heat transfer and relaxation", "Each litre takes 4186 J to warm by one kelvin."))
        # Every reading has the figure of its own run, in the topic's words. The number itself is never converted.
        elements = view["thread"]["turns"][-1]["answer"]["elements"]
        self.assertEqual([elements[s["element"]]["check"] for s in (tank, heat, together)], [0, 1, 2])
        drawing = view["drawings"][str(heat["element"])]["figure"]
        self.assertTrue(drawing["note"].startswith("The mood of the bath rises from 290 points"), drawing["note"])
        self.assertEqual(drawing["terms"]["time_s"]["means"], "patience")
        # Its own words follow a quantity into the joined run.
        joined = view["drawings"][str(together["element"])]["figure"]
        self.assertEqual(joined["terms"]["water.temperature_K"]["means"], "the mood of the bath")
        thread = unpack(pack(desk.book, desk.layout))[0]
        self.assertEqual(thread["turns"][-1]["answer"]["through"], desk.book["turns"][-1]["answer"]["through"])

    def test_the_figure_of_a_reading_opens_on_what_moves(self):
        desk = self.desk(BOTH | dict(lenses=["heat"]))
        baths = {"A bath as warm as the water": dict(bath_K=290), "Bath at 270": dict(bath_K=270), "Bath at 340": dict(bath_K=340)}
        send(desk, "respond", reply=run(WATER | dict(
            hypotheses=baths, fixed={k: v for k, v in WATER["fixed"].items() if k != "bath_K"})))
        reply = answer(discussion=False)
        due = readings(desk.book["turns"][-1])
        look, = due["through"]
        look["display"] = "temperature_K"
        for item in look["stands"]:
            if item["quantity"] == "temperature_K":
                item.update(means="the mood of the bath", unit="points")
        reply["answer"] |= due
        state = send(desk, "respond", reply=reply)
        view = inquiry_view(state)
        element = next(s["element"] for s in view["sections"] if s["kind"] == "lens")
        drawing = view["drawings"][str(element)]
        # Nothing happens in the first case. The board opens the figure on the same one as the page.
        self.assertEqual(drawing["case"], "Bath at 340")
        lead = board_turn(desk, f"thread={state['thread']['id']}&turn=0")
        self.assertEqual((lead["index"], lead["drawing"]["case"]), (element, "Bath at 340"))
        # The cases keep the names the agent gave them, and the sentence takes a noun with its own article.
        self.assertEqual(sorted(drawing["figure"]["cases"].values()), sorted(baths))
        self.assertIn("the peak of the mood of the bath moves from", drawing["figure"]["note"])

    def test_one_lens_has_nothing_to_join(self):
        desk = self.desk(BOTH | dict(lenses=["balance"]))
        send(desk, "respond", reply=run(TANK))
        reply = answer(discussion=False)
        due = readings(desk.book["turns"][-1])
        self.assertIsNone(due["together"])
        reply["answer"] |= due | dict(together=dict(check=0, display="volume", sees="x" * 60))
        self.refused(desk, reply, "One lens has nothing to join")
        reply["answer"]["together"] = None
        send(desk, "respond", reply=reply)

    def test_a_turn_takes_six_lenses_at_most(self):
        six = ["balance", "heat", "oscillation", "diffusion", "phase", "delay"]
        seven = BOTH | dict(lenses=[*six, "advection"])
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        for action, data in (("configure", dict(design=seven)), ("turn", dict(text="Which?", design=seven))):
            with self.assertRaisesRegex(ValueError, "at most six lenses. This setup has 7"):
                send(desk, action, **data)
        send(desk, "turn", text="Which?")
        self.refused(desk, prepare(seven), "at most six lenses")
        study = dict(outcome="on_time", basis="illustrative", objective="comparison",
                     actions=[dict(name="early", successes=8, total=10), dict(name="late", successes=4, total=10)])
        reply = prepare(BOTH | dict(lenses=six))
        reply["prepare"]["intervention"] = study
        self.refused(desk, reply, "at most six lenses. This setup has 7")
        # A thread saved when a turn could hold any number opens as it was. Its next turn needs a smaller setup.
        with patch("milfoil.looking.MOST", 64):
            send(desk, "respond", reply=prepare(seven))
        saved = unpack(pack(desk.book, desk.layout))[0]
        self.assertEqual(len(saved["turns"][0]["formulation"]["lenses"]), 7)

    def test_a_failed_run_says_whether_the_lens_or_its_numbers_are_at_fault(self):
        desk = self.desk(BOTH | dict(lenses=["heat"]))
        wrong = WATER | dict(fixed=WATER["fixed"] | dict(C=-1))
        self.refused(desk, run(wrong), "heat itself works: its worked example", "Give it numbers from its domain")
        with patch("milfoil.ticket.fault", return_value="RuntimeError: boom"):
            self.refused(desk, run(wrong), "heat fails on its own worked example too, so it is broken. Report it in broken")

    def test_a_broken_lens_gets_a_ticket_and_the_turn_goes_on_without_it(self):
        desk = self.desk(text="Why is Aino's bath still cold after 40 minutes?")
        posted = []

        def github(path, method="GET", **data):
            if method == "POST":
                posted.append((path, data))
                return dict(number=7)
            return dict(items=[])
        self.enterContext(patch("milfoil.repository._api", github))
        self.enterContext(patch("milfoil.ticket.solving.LOCAL", True))
        faulty = self.enterContext(patch("milfoil.ticket.fault", side_effect=lambda lens: "boom" if lens == "heat" else None))
        self.refused(desk, broken("heat") | run(TANK), "Report broken lenses on their own")
        self.refused(desk, broken("oscillation"), "oscillation is not one to report")
        self.refused(desk, broken("balance"), "balance is not broken. It runs on its own worked example", "look through it")
        for topic in ("Why the bath of Aino stays cold", "Why my partner takes so long in there", "How it goes after 40 minutes there"):
            self.refused(desk, broken("heat", topic), "topic")
        # A good report beside a bad one waits for it, since a ticket cannot be taken back.
        pair = broken("heat")
        pair["broken"].append(dict(lens="balance", topic="How a store fills when more comes in than goes out"))
        self.refused(desk, pair, "balance is not broken")
        self.assertFalse(posted)
        state = send(desk, "respond", reply=broken("heat"))
        self.assertEqual((state["thread"]["phase"], len(posted)), ("waiting", 1))
        self.assertNotIn("Aino", json.dumps(posted))
        self.assertEqual(context_for(desk.book)["broken"], ["heat"])
        self.refused(desk, broken("heat"), "Report each broken lens of this turn once")
        send(desk, "respond", reply=run(TANK))
        view = inquiry_view(send(desk, "respond", reply=answer(discussion=False)))
        kinds = [s["kind"] for s in view["sections"]]
        self.assertEqual(kinds[:3], ["lead", "lens", "broken"])
        self.assertEqual((view["sections"][2]["url"], view["sections"][2]["fault"]),
                         ("https://github.com/autonomio/Milfoil/issues/7", "boom"))
        saved = unpack(pack(desk.book, desk.layout))[0]["turns"][-1]
        self.assertEqual([item["lens"] for item in saved["broken"]], ["heat"])
        # With every lens broken the answer has nothing to rest on and says so.
        faulty.side_effect = lambda lens: "boom"
        send(desk, "turn", text="And now?")
        for lens in BOTH["lenses"]:
            send(desk, "respond", reply=broken(lens))
        send(desk, "respond", reply=answer(discussion=False))
        turn = unpack(pack(desk.book, desk.layout))[0]["turns"][-1]
        self.assertEqual(turn["no_run"]["reason"], "Every lens this turn looks through is broken.")

    def test_a_file_cannot_pass_off_a_reading_that_rests_on_another_lens(self):
        desk = self.desk()
        send(desk, "respond", reply=run(TANK, WATER, JOINED))
        send(desk, "respond", reply=answer(discussion=False))
        book = deepcopy(desk.book)
        turn = book["turns"][-1]
        turn["answer"]["through"][1]["check"] = 0
        del turn["id"]
        turn["id"] = digest(turn)
        with self.assertRaisesRegex(ValueError, "Reading of heat: check 0 is not a run of this lens alone"):
            unpack(pack(book, desk.layout))


if __name__ == "__main__":
    unittest.main()
