from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formalgen import discovery, simulation
from formalgen.phenomena import model, report
from formalgen.solvergen import main


def candidates():
    def law(expression):
        return dict(maps=[dict(name="f", src="time", dst="distance", assignments={"y": expression})],
                    path=["f"], params={}, objects=[dict(name="time", fields={"x": "s"}),
                                                   dict(name="distance", fields={"y": "m"})])

    return {"linear": law("x"), "quadratic": law("x**2")}


def design(**overrides):
    options = dict(candidates=candidates(), points={"early": dict(inputs={"x": 1}, parameters={}),
                                                   "late": dict(inputs={"x": 3}, parameters={})},
                   prior={"linear": .5, "quadratic": .5}, readout="y", sigma=1,
                   costs={"early": 1, "late": 2}, cost_unit="minutes")
    return discovery.composition_design(**(options | overrides))


class DiscriminationTests(unittest.TestCase):
    def test_transfer_between_learning_and_cooling(self):
        from benchmark.information_decisions import transfer

        result = transfer()
        self.assertEqual(result["selected"], "compound")
        self.assertGreater(result["held_out_savings_bits"], 0)

    def test_real_composition_against_synthetic_mutation(self):
        example = Path(__file__).parents[1] / "examples/sunflower_bamboo"
        original = json.loads((example / "candidate.json").read_text())
        point = json.loads((example / "point.json").read_text())
        point.pop("scope")
        altered = deepcopy(original)
        altered["maps"][-1]["assignments"]["Delta_q"] = "0"
        study = discovery.composition_design({"parent": original, "mutant": altered}, {"witness": point},
                                             {"parent": .5, "mutant": .5}, sigma=.0001, readout="Delta_q",
                                             costs={"witness": 1}, cost_unit="run")
        _, report = simulation.design_point(**study)
        self.assertAlmostEqual(report["measurement"]["thresholds"]["witness"], .0002)
        self.assertEqual(report["measurement"]["unit"], "m")

    def test_description_cost_and_adverse_holdout(self):
        study = design(points={str(x): dict(inputs={"x": x}, parameters={}) for x in (2, 3)},
                       costs={"2": 1, "3": 1})

        def compare(value, **kwargs):
            options = dict(baseline="linear", unit="m", codes={"linear": "0", "quadratic": "1"})
            return discovery.compare_models(study, {"2": 4}, {"3": value}, **(options | kwargs))

        good, bad = compare(9), compare(3)
        self.assertEqual(good["selected"], "quadratic")
        self.assertEqual(good["selected"], bad["selected"])
        self.assertEqual(good["total_bits"], bad["total_bits"])
        self.assertGreater(good["held_out_savings_bits"], 0)
        self.assertLess(bad["held_out_savings_bits"], 0)
        self.assertFalse(bad["improves_baseline"])
        simpler = compare(9, codes={"linear": "0", "quadratic": "1000"})
        self.assertEqual(simpler["selected"], "linear")
        self.assertEqual(simpler["calibration_bits"], good["calibration_bits"])
        with self.assertRaisesRegex(ValueError, "prefix"):
            compare(9, codes={"linear": "0", "quadratic": "01"})
        with self.assertRaisesRegex(ValueError, "unit"):
            compare(9, unit="cm")
        with self.assertRaisesRegex(ValueError, "complete"):
            compare(None)
        options = dict(baseline="linear", unit="m", codes=good["codes"])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            discovery.compare_models(study, {"2": 4}, {"2": 4}, **options)
        point = dict(inputs={"x": 2}, parameters={})
        duplicate = design(points={"early": point, "late": point})
        with self.assertRaisesRegex(ValueError, "same input"):
            discovery.compare_models(duplicate, {"early": 4}, {"late": 4}, **options)

    def test_held_out_groups_and_cli(self):
        with redirect_stdout(StringIO()) as out:
            main(["phenomena", "growth", "--generalize", "2"])
        growth = json.loads(out.getvalue())["generalization"]
        self.assertEqual(growth["selected"], "logistic")
        self.assertEqual(growth["holdout"], ["2014", "2015"])
        self.assertAlmostEqual(growth["held_out_savings_bits"], 6.57419009)
        heat = report("heat", generalize=10)["generalization"]
        self.assertEqual(heat["holdout"], ["4", "5", "9", "10", "14", "15"])
        self.assertEqual(heat["selected"], "variable")
        self.assertAlmostEqual(heat["held_out_savings_bits"], 5.86569321)

    def test_forecast_selection_never_uses_measurements(self):
        observations = model("growth").observations()
        first = discovery.discriminate(observations, 2)
        self.assertEqual(first["selected"], "2015")
        self.assertAlmostEqual(first["ranking"][0]["expected_bits"], .66730156633)
        self.assertAlmostEqual(first["ranking"][-1]["expected_bits"], .01149438321)
        self.assertGreater(first["update"]["posterior"]["logistic"], .9)
        for row in observations["cases"]:
            row["observed_pct"] = 100
        flipped = discovery.discriminate(observations, 2)
        self.assertEqual(first["ranking"], flipped["ranking"])
        self.assertLess(flipped["update"]["posterior"]["logistic"], .1)

    def test_phenomenon_cli_and_noise(self):
        with redirect_stdout(StringIO()) as out:
            main(["phenomena", "heat", "--discriminate", "10"])
        result = json.loads(out.getvalue())["discrimination"]
        self.assertEqual(result["measurement"]["unit"], "W/m²")
        self.assertEqual(result["selected"], "15")
        self.assertGreater(result["update"]["posterior"]["variable"], .5)
        for sigma in (0, -1, True, float("inf")):
            with self.assertRaises(ValueError):
                report("growth", discriminate=sigma)
        with self.assertRaises(ValueError):
            report("learning", discriminate=1)

    def test_declared_units_and_model_identity(self):
        plans = candidates()
        plans["linear"]["objects"][-1]["fields"]["y"] = "cm"
        with self.assertRaisesRegex(ValueError, "units"):
            design(candidates=plans)
        point, selection = simulation.design_point(**design())
        self.assertEqual(point["inputs"], {"x": 3})
        self.assertEqual(selection["ranking"][-1]["expected_bits"], 0)
        self.assertEqual(selection["measurement"]["thresholds"]["late"], 6)
        changed = design()
        changed["points"]["late"]["inputs"]["x"] = 4
        with self.assertRaisesRegex(ValueError, "revised points"):
            simulation.design_point(**changed)
        self.assertIsNone(discovery.measured_outcome(selection["measurement"], "late", None))
        with self.assertRaises(ValueError):
            discovery.measured_outcome(selection["measurement"], "late", float("nan"))
        with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "revised"):
            simulation.test(None, {}, folder, design=design())

    def test_simulation_scores_measured_readout_without_changing_verdict(self):
        plan = dict(simulator="test", meshes=[{}, {}], question="test", assumptions=[], scope="fixture",
                    readouts=[dict(name="y", prediction="y", unit="m", rtol=.01)], mesh_rtol=.01)
        script = """import json
with open('results.json', 'w') as f:
    json.dump({'meshes':[{'readouts':{'y':9}}]*2}, f)
"""
        with TemporaryDirectory() as folder, patch.object(simulation, "simulators", return_value=["test"]), \
                patch.object(simulation.c, "ask", side_effect=[plan, {"script": script}]) as ask:
            result = simulation.test(None, candidates()["linear"], folder, design=design())
            self.assertEqual(result["status"], "numerical_mismatch")
            self.assertGreater(result["investigation"]["update"]["posterior"]["quadratic"], .99)
            self.assertEqual(result["expected"], {"y": 3})
            self.assertNotIn("measurement", ask.call_args.args[3]["plan"])
            self.assertEqual(json.loads((Path(folder) / "report.json").read_text()), result)
            changed = deepcopy(result["comparisons"])
            changed["y"]["mesh_change"] = .9
            simulation._update_design(result, changed, .01)
            self.assertEqual(result["investigation"]["update"]["status"], "missing")
