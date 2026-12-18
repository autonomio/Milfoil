"""A forecast from a lens that was judged on it carries its range to the agent and into the figure."""

import unittest
from unittest.mock import patch

from formalgen.phenomena import standing
from milfoil import agent
from milfoil.findings import excerpt, ranges
from milfoil.inquiry import context_for
from milfoil.manifest import canonical
from milfoil.workbench import Scene, View, _figure
from test_rerun import answered, saved

TANK = dict(version="milfoil/experiment/v1", model="balance", question="How full does the tank get?", displays=["volume"],
            fixed=dict(initial=10, inflow=0.5, outflow=0.2, capacity=100), controls=dict(duration=dict(start=0, step=10, count=13)),
            hypotheses=dict(tight=dict(turnover=0), leaking=dict(turnover=0.01)))
WITHIN = standing("balance")["ranges"][0]["within"] / 100


def run(**changes):
    response = agent.run(dict(version="milfoil/v1", operation="experiment", action="run", document=TANK | changes))
    assert response["ok"], response
    return response


def draw(response, case="tight", scene=None, display="volume"):
    figure = _figure(response["result"], View(case=case, display=display), scene or Scene())
    return figure, [mark for mark in figure["marks"] if mark["kind"] == "band"]


class ForTheAgent(unittest.TestCase):
    def test_retained_rows_include_ranges_without_predicting_again(self):
        from formalgen import phenomena

        with patch.object(phenomena, "predict", wraps=phenomena.predict) as predict:
            response = run(controls=dict(minutes=["1/2", 1, 2]), projections=dict(duration=dict(terms=dict(minutes=60))))
            result = response["result"]["result"]
            self.assertEqual(predict.call_count, result["model_calls"])
        for row in result["rows"]:
            for case, values in TANK["hypotheses"].items():
                inputs = TANK["fixed"] | values | row["inputs"]
                expected = phenomena.report("balance", inputs)["prediction"]["give_or_take"]
                self.assertEqual(row["forecast_ranges"][case]["volume"], expected["volume"])
        self.assertNotIn("forecast_ranges", run(displays=["change"])["result"]["result"]["rows"][0])

    def test_lowest_highest_and_last_forecast_have_their_range(self):
        response = run()
        before = canonical(response)
        found = ranges(response)
        self.assertEqual(canonical(response), before)
        self.assertEqual(found.keys(), {"tight", "leaking"})
        volume = found["tight"]["volume"]
        self.assertEqual(volume["judged_on"], standing("balance")["ranges"][0]["on"])
        self.assertEqual(volume["lowest"], {"at": {"duration": 0}, "from": 10, "to": 10})
        self.assertEqual(volume["last"]["at"], {"duration": 120})
        self.assertAlmostEqual(volume["last"]["to"] - volume["last"]["from"], 2 * WITHIN * .5 * 120, places=1)

    def test_a_control_in_other_units_has_the_same_range(self):
        told = ranges(run())["leaking"]["volume"]["last"]
        for control in ("minutes", "duration"):
            found = ranges(run(controls={control: ["1/2", 1, 2]}, projections=dict(duration=dict(terms={control: 60}))))
            self.assertEqual(found["leaking"]["volume"]["last"], told | dict(at={control: 2}))

    def test_a_linked_lens_and_an_output_nobody_judged_have_none(self):
        _, receipt = saved("Thermostat")
        self.assertEqual(ranges(dict(ok=True, result=receipt)), {})
        self.assertEqual(ranges(run(displays=["change"])), {})
        self.assertEqual(ranges(dict(ok=False, error="invalid_request", message="")), {})

    def test_they_come_beside_the_excerpt_which_stays_as_exported(self):
        desk, _ = answered()
        check, = context_for(desk.book)["checks"]
        response = desk.book["turns"][0]["checks"][0]["response"]
        self.assertEqual(check["give_or_take"], ranges(response))
        self.assertIn("volume", check["give_or_take"]["baseline"])
        self.assertEqual(check["result_excerpt"], excerpt(response))
        self.assertNotIn("give_or_take", check["result_excerpt"])


class Stated(unittest.TestCase):
    def test_a_stated_system_is_no_forecast_and_older_experiments_keep_their_bytes(self):
        response = run(stated=True)
        self.assertNotIn("forecast_ranges", response["result"]["result"]["rows"][-1])
        self.assertEqual(ranges(response), {})
        figure, bands = draw(response)
        self.assertEqual(bands, [])
        self.assertNotIn("nine of ten", figure["note"])
        plain = run()
        self.assertNotIn("stated", plain["result"]["plan"]["manifest"])
        self.assertEqual(run(stated=False)["result"]["plan"]["manifest_id"], plain["result"]["plan"]["manifest_id"])
        self.assertTrue(draw(plain)[1])


class Along(unittest.TestCase):
    """A figure runs along what its rows vary. A control held at one value is a given, not an axis."""

    def drawn(self, **controls):
        fixed = {k: v for k, v in TANK["fixed"].items() if k not in controls}
        return draw(run(fixed=fixed, controls=controls, projections=dict(duration=dict(terms=dict(minutes=60, seconds=1)))))[0]

    def test_a_projection_that_adds_up_the_varied_controls(self):
        figure = self.drawn(minutes=dict(start=0, step=1, count=3), seconds=[0, 30], inflow=["1/2"])
        self.assertEqual(figure["x"], "duration")
        self.assertIn("when duration is 150 s", figure["note"])
        target = run(fixed={k: v for k, v in TANK["fixed"].items() if k != "inflow"}, targets=dict(volume=dict(min=50)),
                     controls=dict(minutes=dict(start=0, step=1, count=3), seconds=[0, 30], inflow=["1/2"]),
                     projections=dict(duration=dict(terms=dict(minutes=60, seconds=1))))
        labels = [m["text"] for m in draw(target)[0]["marks"] if m["kind"] == "label"]
        self.assertIn("at least 50 L", labels)

    def test_the_one_control_that_varies(self):
        self.assertEqual(self.drawn(minutes=dict(start=0, step=1, count=3), seconds=[30], inflow=["1/2"])["x"], "minutes")

    def test_no_single_axis_when_the_rows_do_not_rise_along_one(self):
        figure = self.drawn(minutes=dict(start=0, step=1, count=3), seconds=[0, 30], inflow=["1/2", "1/4"])
        self.assertIsNone(figure["x"])


class InTheFigure(unittest.TestCase):
    def test_a_band_never_connects_different_growth_equations(self):
        forecast = run(model="growth", fixed=dict(initial=20, capacity=100, rate_per_year=.4),
                       controls=dict(years=[0, 1, 2]), hypotheses=dict(fitted=dict(shape=.05), other=dict(shape=.3)),
                       displays=["population"])
        self.assertEqual(set(ranges(forecast)), {"fitted"})
        self.assertEqual(len(draw(forecast, "fitted", display="population")[1]), 1)
        self.assertFalse(draw(forecast, "other", display="population")[1])
        sweep = run(model="growth", fixed=dict(initial=20, capacity=100, rate_per_year=.4, years=2),
                    controls=dict(shape=[.05, .3, 1]), hypotheses={}, displays=["population"])
        figure, bands = draw(sweep, "baseline", display="population")
        self.assertFalse(bands)
        self.assertNotIn("drawn as the band", figure["note"])

    def test_the_band_holds_the_curve_and_the_note_says_what_to_expect(self):
        response = run()
        figure, (band,) = draw(response)
        rows = response["result"]["result"]["rows"]
        upper, lower = band["points"][:len(rows)], band["points"][:len(rows) - 1:-1]
        for row, (x, high), (same, low) in zip(rows, upper, lower, strict=True):
            self.assertEqual({x, same}, {row["controls"]["duration"]})
            value = row["predictions"]["tight"]["volume"]
            self.assertAlmostEqual(high - value, WITHIN * .5 * x)
            self.assertAlmostEqual(value - low, WITHIN * .5 * x)
        self.assertEqual((band["case"], band["at"]), ("tight", 0))
        self.assertIn(f"At tight, expect {46 - WITHIN * 60:.5g} to {46 + WITHIN * 60:.5g} L when duration is 120 s.", figure["note"])
        self.assertIn(f"drawn as the band, held in nine of ten forecasts on {standing('balance')['ranges'][0]['on']}", figure["note"])

    def test_the_chart_leaves_room_for_the_range_of_every_case(self):
        response = run()
        shown = [draw(response, case)[0] for case in ("tight", "leaking")]
        self.assertEqual(shown[0]["reach"], shown[1]["reach"])
        self.assertNotEqual(*(draw(response, case)[1] for case in ("tight", "leaking")))
        self.assertAlmostEqual(shown[0]["reach"][1], 46 + WITHIN * 60)

    def test_a_long_sweep_keeps_its_ends(self):
        response = run(controls=dict(duration=dict(start=0, step="1/20", count=2401)), sweep=dict(retain=2401))
        _, (band,) = draw(response)
        self.assertLessEqual(len(band["points"]), 2048)
        self.assertEqual((band["points"][0][0], band["points"][-1][0]), (0, 0))
        self.assertEqual(max(x for x, _ in band["points"]), 120)

    def test_one_setting_has_a_range_in_words(self):
        response = run(fixed=TANK["fixed"] | dict(duration=120), controls={}, hypotheses={})
        figure, bands = draw(response, "baseline")
        self.assertEqual((bands, figure["reach"]), ([], None))
        self.assertIn(f"Expect {46 - WITHIN * 60:.5g} to {46 + WITHIN * 60:.5g} L. A range this wide held", figure["note"])

    def test_no_band_without_a_range_or_over_a_drawing_of_ones_own(self):
        figure, bands = draw(run(displays=["change"]), display="change")
        self.assertEqual((bands, figure["reach"]), ([], None))
        self.assertNotIn("xpect", figure["note"])
        figure, bands = draw(run(), scene=Scene(marks=[]))
        self.assertEqual((bands, figure["reach"]), ([], None))
        self.assertNotIn("band", figure["note"])
