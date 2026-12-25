from copy import deepcopy
import json
import unittest

from milfoil import agent, rerun
from milfoil.manifest import digest
from milfoil.portable import pack, unpack
from milfoil.workbench import _rerun, experiments, inquiry_view
from test_inquiry import DESIGN, PLOT, Inquiry, answer, checks, send, without_lenses


def saved(name):
    request = dict(version="milfoil/v1", operation="experiment", action="run", document=experiments()[name])
    return request, agent.run(request)["result"]


def answered():
    desk = Inquiry()
    send(desk, "turn", text="Can the tank exceed 19 L?", design=DESIGN)
    send(desk, "respond", reply=checks())
    return desk, send(desk, "respond", reply=answer(PLOT, discussion=False))


class Request(unittest.TestCase):
    def test_changes_only_the_givens_and_leaves_solver_claims_to_saved_turns(self):
        request, _ = saved("Tank capacity")
        changed = rerun.request(request, {"initial": 10.0, "outflow": 2.5})
        document = changed["document"]
        # Whole-number inputs stay whole, so a count reruns as a count.
        self.assertEqual(document["fixed"], request["document"]["fixed"] | {"initial": 10, "outflow": 2.5})
        self.assertIs(type(document["fixed"]["initial"]), int)
        self.assertEqual(document["claims"], [])
        self.assertEqual({k: v for k, v in document.items() if k not in ("fixed", "claims")},
                         {k: v for k, v in request["document"].items() if k not in ("fixed", "claims")})
        self.assertNotEqual(request["document"]["claims"], [])

    def test_a_control_held_at_one_value_is_a_given_too(self):
        # A question's own rates often come as one-value controls, such as 12 L a minute written "12/60".
        request, _ = saved("Tank capacity")
        document = request["document"]
        document["controls"] |= {"outflow": ["5/2"]}
        del document["fixed"]["outflow"]
        receipt = agent.run(request)["result"]
        self.assertEqual(rerun.held(request), {"outflow": 2.5} | document["fixed"])
        found = {g["key"]: g for g in rerun.givens(request, receipt)}
        self.assertEqual((found["outflow"]["value"], found["outflow"]["unit"]), (2.5, "L/s"))
        self.assertNotIn("inflow", found)
        changed = rerun.request(request, {"outflow": 3, "initial": 10})
        self.assertEqual(changed["document"]["controls"], document["controls"] | {"outflow": [3]})
        self.assertEqual(changed["document"]["fixed"], document["fixed"] | {"initial": 10})
        self.assertTrue(agent.run(changed)["ok"])
        with self.assertRaises(ValueError):
            rerun.request(request, {"inflow": 3})

    def test_refuses_givens_the_experiment_does_not_hold(self):
        request, _ = saved("Tank capacity")
        for fixed in ({}, {"inflow": 3}, {"nope": 1}, {"initial": float("nan")}, {"initial": float("inf")},
                      {"initial": True}, {"initial": "10"}, {"initial": None}):
            with self.subTest(fixed=fixed), self.assertRaises(ValueError):
                rerun.request(request, fixed)
        with self.assertRaises(ValueError):
            rerun.request(request | dict(operation="verify"), {"initial": 10})


class Givens(unittest.TestCase):
    def test_lists_each_given_in_the_readers_units_with_a_round_step(self):
        request, receipt = saved("Tank capacity")
        found = {g["key"]: g for g in rerun.givens(request, receipt)}
        self.assertEqual(list(found), list(request["document"]["fixed"]))
        initial = found["initial"]
        self.assertEqual((initial["label"], initial["value"], initial["unit"], initial["shown"]["unit"]),
                         ("initial", 12, "L", "L"))
        self.assertEqual((initial["step"], initial["min"], initial["max"], initial["whole"]), (1, 0, None, False))
        self.assertEqual(found["outflow"]["step"], .1)

    def test_temperatures_step_in_whole_degrees_and_zero_takes_the_lens_example(self):
        request, receipt = saved("Heat transfer")
        found = {g["key"]: g for g in rerun.givens(request, receipt, "metric")}
        self.assertEqual((found["initial_K"]["shown"]["unit"], found["initial_K"]["step"]), ("°C", 1))
        self.assertEqual(found["power_W"]["value"], 0)
        self.assertGreater(found["power_W"]["step"], 0)

    def test_shares_stay_between_zero_and_one_and_counts_stay_whole(self):
        shown = dict(scale=1, offset=0, digits=2, duration=False, unit="")
        self.assertEqual(rerun._adjust(.25, "probability of bit flip", shown)["max"], 1)
        self.assertIsNone(rerun._adjust(.25, "1/s share of the stock lost", shown)["max"])
        self.assertEqual(rerun._adjust(-3, "m/s signed", shown)["min"], None)
        whole = rerun._adjust(25, "individuals", shown)
        self.assertEqual((whole["whole"], whole["step"]), (True, 2))
        # A bare rate reads per second: "0 1/s" would read as "01/s".
        self.assertEqual(rerun._inline("1/s share of the stock lost"), "per s")
        self.assertEqual(rerun._inline("1/s"), "per s")
        self.assertEqual(rerun._inline("N s/m"), "N s/m")

    def test_refusals_name_the_lens_and_the_setting_where_the_sweep_left_it(self):
        request, receipt = saved("Tank capacity")
        response = agent.run(rerun.request(request, {"capacity": 18}))
        self.assertFalse(response["ok"])
        self.assertRegex(rerun.refusal(response["message"], receipt),
                         r"^Outside the Accumulation and conservation lens at inflow [\d.]+ L/s\. Nonnegative volumes")
        # A given held as a one-value control is no place along the sweep, and it reads as the reader set it.
        document = request["document"]
        document["controls"] |= {"outflow": ["5/2"]}
        del document["fixed"]["outflow"]
        receipt = agent.run(request)["result"]
        response = agent.run(rerun.request(request, {"outflow": 0}))
        said = rerun.refusal(response["message"], receipt, fixed={"outflow": 0})
        self.assertRegex(said, r"^Outside the Accumulation and conservation lens at inflow [\d.]+ L/s\. Nonnegative")
        self.assertEqual(rerun.refusal("Something else", receipt), "Something else")
        self.assertEqual(rerun.refusal(None, receipt), "The engine could not run these givens.")


class Canvas(unittest.TestCase):
    def test_a_rerun_redraws_one_figure_and_leaves_the_turn_as_saved(self):
        desk, state = answered()
        turn = state["thread"]["turns"][0]
        before = json.dumps(state["thread"], sort_keys=True)
        view = inquiry_view(state)
        self.assertEqual([g["key"] for g in view["givens"]["0"]], ["initial", "outflow", "duration", "capacity"])
        self.assertNotIn("rerun", view["drawings"]["0"])

        state = send(desk, "view", layout=dict(inspect=dict(element=0, index=2, case="baseline", fixed={"initial": 10})))
        self.assertEqual(state["layout"]["inspect"]["fixed"], {"initial": 10})
        drawn = inquiry_view(state)["drawings"]["0"]
        self.assertEqual(drawn["rerun"]["fixed"], {"initial": 10})
        self.assertEqual(drawn["rerun"]["case"], "baseline")
        self.assertRegex(drawn["rerun"]["figure"]["note"], r"^Volume rises from 14\.00 L to 18\.00 L ")
        self.assertRegex(drawn["figure"]["note"], r"^Volume rises from 16\.00 L to 20\.00 L ")
        self.assertEqual(json.dumps(state["thread"], sort_keys=True), before)

        # The engine's refusal is shown where the figure would be. The givens stay as the reader left them.
        state = send(desk, "view", layout=dict(inspect=dict(element=0, index=2, case="baseline", fixed={"capacity": 18})))
        self.assertRegex(inquiry_view(state)["drawings"]["0"]["rerun"]["error"], r"^Outside the ")
        with self.assertRaises(ValueError):
            _rerun(turn, 0, {"capacity": 18})

    def test_the_view_keeps_only_givens_the_experiment_holds(self):
        desk, state = answered()
        for fixed in ({"nope": 1}, {"initial": float("nan")}, {"initial": True}, {}):
            with self.subTest(fixed=fixed), self.assertRaises(ValueError):
                send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case="baseline", fixed=fixed)))
        state = send(desk, "view", layout=dict(inspect=dict(element=0, index=0, case="baseline")))
        self.assertNotIn("fixed", state["layout"]["inspect"])

    def test_the_next_turn_hears_which_givens_the_reader_changed(self):
        desk, _ = answered()
        send(desk, "view", layout=dict(inspect=dict(element=0, index=2, case="baseline", fixed={"initial": 10})))
        follow = send(desk, "turn", text="What does that mean?")
        inspected = follow["thread"]["turns"][-1]["inspected"]
        self.assertEqual(inspected["rerun"], dict(fixed={"initial": 10}, written_for={"initial": 12}))
        # The saved value belongs to other givens, so it is left out.
        self.assertNotIn("value", inspected)
        self.assertEqual((inspected["case"], inspected["index"], inspected["display"]), ("baseline", 2, "volume"))
        with without_lenses():
            done = send(desk, "respond", reply=answer(discussion=True))
        source, _, _ = unpack(json.loads(json.dumps(pack(done["thread"], done["layout"]))))
        self.assertEqual(source["turns"][-1]["inspected"]["rerun"], inspected["rerun"])

    def test_a_file_cannot_claim_a_rerun_the_canvas_could_not_show(self):
        desk, _ = answered()
        send(desk, "view", layout=dict(inspect=dict(element=0, index=2, case="baseline", fixed={"initial": 10})))
        send(desk, "turn", text="What does that mean?")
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

        unpack(forged(lambda ref: None))
        for change in (lambda ref: ref["rerun"].update(fixed={"nope": 1}, written_for={"nope": 1}),
                       lambda ref: ref["rerun"].update(fixed={"initial": "10"}),
                       lambda ref: ref["rerun"].update(written_for={"initial": 99}),
                       lambda ref: ref["rerun"].update(note="kept"),
                       lambda ref: ref.update(rerun=[10]),
                       lambda ref: ref.update(value=16.5)):
            with self.assertRaises(ValueError):
                unpack(forged(change))

    def test_a_saved_point_still_carries_its_value(self):
        desk, _ = answered()
        send(desk, "view", layout=dict(inspect=dict(element=0, index=2, case="baseline")))
        inspected = send(desk, "turn", text="Why there?")["thread"]["turns"][-1]["inspected"]
        self.assertNotIn("rerun", inspected)
        self.assertIsInstance(inspected["value"], (int, float))


if __name__ == "__main__":
    unittest.main()
