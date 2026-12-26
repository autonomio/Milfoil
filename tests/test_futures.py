from copy import deepcopy
import json
import unittest

from milfoil.inquiry import fits
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.workbench import experiments, inquiry_view
from test_inquiry import Inquiry, answer, send, without_lenses

DESIGN = dict(lenses=["oscillation"], solvers=["sympy"], rubric="Keep the swing small")
# The chosen solver reads one small model of the swing at resonance beside the sweep.
SWING = dict(quantities=dict(force=dict(low=0.9, high=1.1, unit="N"), damping=dict(low=0.25, high=0.3, unit="N s/m"),
                             drive=dict(low=0.9, high=1.1, unit="rad/s")),
             result="peak_swing", unit="m", formula="force / (damping * drive)", claim=["<", 5])
FIGURE = dict(kind="plot", title="How far the mass swings", check=0, display="amplitude_m")
SOFT, STIFF = "1.5 N/m", "2 N/m"


def answered():
    """A turn whose figure shows a future for each spring the mass might hang on."""
    request = dict(version="milfoil/v1", operation="experiment", action="run", document=experiments()["Resonance sweep"])
    desk = Inquiry()
    send(desk, "turn", text="Which spring is it?", design=DESIGN)
    model = dict(version="milfoil/v1", operation="evaluate",
                 claims=[dict(id="answer", parameters=dict(model=SWING), stages=[dict(solvers=["sympy"])])])
    send(desk, "respond", reply=dict(checks=[dict(purpose="Drive the mass", request_json=json.dumps(request)),
                                             dict(purpose="How far can it swing?", request_json=json.dumps(model))], answer=None))
    return desk, send(desk, "respond", reply=answer(FIGURE, discussion=False))


def apart(state):
    """A reading at the point where two springs differ most: it matches the soft one."""
    rows = state["thread"]["turns"][0]["checks"][0]["response"]["result"]["result"]["rows"]
    swing = lambda row, k: row["predictions"][k]["amplitude_m"]
    index = max(range(len(rows)), key=lambda i: abs(swing(rows[i], SOFT) - swing(rows[i], STIFF)))
    row = rows[index]
    reading = dict(index=index, value=swing(row, SOFT), tolerance=abs(swing(row, SOFT) - swing(row, STIFF)) / 4)
    left = [k for k in row["predictions"] if abs(swing(row, k) - reading["value"]) <= reading["tolerance"]]
    return reading, row, left


class Reading(unittest.TestCase):
    def test_the_canvas_keeps_a_reading_in_engine_units(self):
        desk, state = answered()
        reading, _, _ = apart(state)
        state = send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=SOFT, reading=reading)))
        self.assertEqual(state["layout"]["inspect"]["reading"], reading)
        state = send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=SOFT)))
        self.assertNotIn("reading", state["layout"]["inspect"])

    def test_the_canvas_refuses_a_reading_it_could_not_place(self):
        desk, state = answered()
        good, _, _ = apart(state)
        for reading in (good | dict(index=10_000), good | dict(index=-1), good | dict(tolerance=0),
                        good | dict(tolerance=-.5), good | dict(value=float("nan")), good | dict(tolerance=float("inf")),
                        good | dict(value=True), good | dict(value="0.5"), good | dict(note="by eye"),
                        {k: v for k, v in good.items() if k != "tolerance"}, list(good.values())):
            with self.subTest(reading=reading), self.assertRaises(ValueError):
                send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=SOFT, reading=reading)))

    def test_fits_keeps_the_cases_within_the_tolerance(self):
        point = dict(predictions=dict(small=dict(t=290.0), large=dict(t=288.0), mid=dict(t=289.5)))
        self.assertEqual(fits(point, "t", dict(value=290.0, tolerance=.5)), ["small", "mid"])
        self.assertEqual(fits(point, "t", dict(value=289.0, tolerance=1.0)), ["small", "large", "mid"])
        self.assertEqual(fits(point, "t", dict(value=295.0, tolerance=.5)), [])


class NextTurn(unittest.TestCase):
    def test_the_next_turn_hears_which_futures_the_reading_leaves(self):
        desk, state = answered()
        reading, row, left = apart(state)
        self.assertIn(SOFT, left)
        self.assertNotIn(STIFF, left)
        send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=STIFF, reading=reading)))
        inspected = send(desk, "turn", text="So which is it?")["thread"]["turns"][-1]["inspected"]
        self.assertEqual(inspected["reading"], reading | dict(controls=row["controls"], fits=left))
        # The reading stands beside the point the reader inspected. It does not replace it.
        self.assertEqual((inspected["case"], inspected["index"]), (STIFF, 0))
        self.assertIn("value", inspected)

    def test_with_a_rerun_the_reading_waits_for_the_engine(self):
        desk, state = answered()
        reading, row, _ = apart(state)
        held = state["thread"]["turns"][0]["checks"][0]["request"]["document"]["fixed"]
        key = next(k for k, v in held.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v)
        send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=SOFT, fixed={key: held[key] * 1.5},
                                                    reading=reading)))
        inspected = send(desk, "turn", text="And with that?")["thread"]["turns"][-1]["inspected"]
        # The saved predictions belong to other givens, so they cannot say which futures remain.
        self.assertEqual(inspected["reading"], reading | dict(controls=row["controls"]))
        self.assertEqual(inspected["rerun"]["fixed"], {key: held[key] * 1.5})

    def test_a_file_cannot_claim_what_a_reading_left(self):
        desk, state = answered()
        reading, row, left = apart(state)
        stiff = row["predictions"][STIFF]["amplitude_m"]
        send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=SOFT, reading=reading)))
        send(desk, "turn", text="So which is it?")
        with without_lenses():
            done = send(desk, "respond", reply=answer(discussion=True))
        body = json.loads(json.dumps(pack(done["thread"], done["layout"])))

        def forged(change):
            # Digests are recomputed, so only the canvas check stands between the file and the desk.
            document = deepcopy(body)
            turn = document["thread"]["turns"][-1]
            change(turn["inspected"])
            turn["id"] = digest({k: v for k, v in turn.items() if k != "id"})
            return document | dict(file_id=digest({k: v for k, v in document.items() if k != "file_id"}))

        source, _, _ = unpack(forged(lambda ref: None))
        self.assertEqual(source["turns"][-1]["inspected"]["reading"]["fits"], left)
        for change in (lambda ref: ref["reading"].update(fits=[STIFF]),
                       lambda ref: ref["reading"].update(fits=left + [STIFF]),
                       lambda ref: ref["reading"].update(value=stiff),
                       lambda ref: ref["reading"].update(controls={"drive": -1}),
                       lambda ref: ref["reading"].update(note="by the window"),
                       lambda ref: ref["reading"].pop("tolerance"),
                       lambda ref: ref["reading"].pop("fits"),
                       lambda ref: ref["reading"].update(tolerance=0),
                       lambda ref: ref.update(reading=list(reading.values()))):
            with self.assertRaises(ValueError):
                unpack(forged(change))



class Notes(unittest.TestCase):
    def test_the_canvas_sends_every_futures_note_so_the_figure_keeps_one_size(self):
        """A figure keeps room for its longest note, so stepping to another future never resizes it."""
        desk, state = answered()
        for case in (SOFT, STIFF):
            state = send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case=case)))
            drawing = inquiry_view(state)["drawings"]["0"]
            self.assertIn(drawing["figure"]["note"], drawing["notes"])
            notes = drawing["notes"]
        self.assertEqual(len(notes), len(state["thread"]["turns"][0]["checks"][0]["response"]["result"]["result"]["surfaces"]))
        self.assertEqual(inquiry_view(state)["drawings"]["0"]["notes"], notes)


if __name__ == "__main__":
    unittest.main()
