import contextlib
import io
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from formalgen.phenomena import MODELS, model, predict, report
from formalgen.phenomena.heat import conductance
from formalgen.solvergen import main


class PhenomenaTests(unittest.TestCase):
    def test_examples_and_independent_checks(self):
        for name in MODELS:
            with self.subTest(name=name):
                result = report(name, check=True)
                self.assertTrue(result["transfers"] and result["sources"])
                for transfer in result["transfers"]:
                    self.assertTrue(transfer["target"] and transfer["mapping"] and transfer["limit"])
                if "observations" in result:
                    obs = result["observations"]
                    self.assertIn(obs["kind"], ("comparison", "calibration"))
                    self.assertTrue(obs["source"] and obs["locator"] and obs["scope"])
                self.assertTrue(result["reference_checks"])
                self.assertEqual([c for c in result["reference_checks"] if not c["passed"]], [])
                json.dumps(result, allow_nan=False)

    def test_heat_reversal_equilibrium_and_isolation(self):
        def step(**kwargs):
            return predict("heat", model("heat").SPEC["example"] | kwargs)
        self.assertEqual(step(G=0, power_W=4)["temperature_K"], 322)
        self.assertEqual(step(G=1e18, power_W=1)["outflow_W"], 1)
        self.assertEqual(step(initial_K=300)["outflow_W"], 0)
        self.assertEqual(step(initial_K=290, time_s=0)["outflow_W"], -20)
        self.assertAlmostEqual(step()["temperature_K"], 307.35758882342884)
        for kwargs in (dict(C=0), dict(G=-1), dict(time_s=-1), dict(bath_K=-1), dict(power_W=-1),
                       dict(initial_K=True), dict(C=float("inf")), dict(unknown=3)):
            with self.assertRaises(ValueError):
                step(**kwargs)
        for power, drop, error in [(0, 0, "Unidentified"), (1, 0, "Inconsistent"), (-1, 2, "passive")]:
            with self.assertRaisesRegex(ValueError, error):
                conductance(power, drop)

    def test_npl_flux_comparison(self):
        obs = model("heat").observations()
        self.assertEqual([c["test"] for c in obs["cases"]], list(range(1, 16)))
        self.assertTrue(all(c["forms_agree"] and c["error_pct"] < 0 for c in obs["cases"]))
        self.assertAlmostEqual(obs["mean_absolute_pct"], 1.1938529354)
        self.assertAlmostEqual(obs["baseline_mean_absolute_pct"], 12.1098032125)

    def test_cli_custom_inputs(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / "in.json"
            path.write_text(json.dumps(model("heat").SPEC["example"] | {"time_s": 0}))
            main(["phenomena", "heat", "--input", str(path)])
            self.assertEqual(json.loads(out.getvalue())["prediction"]["outputs"]["outflow_W"], 40)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                path.write_text("null")
                main(["phenomena", "heat", "--input", str(path)])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "optional local study reader")
    def test_couples_transfer_uses_unseen_couples_and_adjacent_steps(self):
        import pandas as pd
        from scripts.check_couples_transfer import evaluate

        # The hash assigns 2 to training and 0 to evaluation. Only one adjacent
        # complete pair per split. Gaps, day changes and partial reports must drop.
        rows = []
        for couple, start in [(2, 36), (0, 71)]:
            for offset, scores in [(-start + 1, (5, 5)), (0, (2, 8)), (1, (3, 7)),
                                   (3, (6, 5)), (4, (7, 6)), (5, (8, None))]:
                for person, score in enumerate(scores):
                    rows.append(dict(couple_id=couple, participant_id=person, eventIndex=start+offset,
                                     eventName="Day", eventState="Ok", day_id=int(offset >= 4),
                                     RS1=score, RS3=score, RS4=None if score is None else 10-score))
        result = evaluate(pd.DataFrame(rows))
        self.assertEqual((result["train_transitions"], result["test_transitions"]), (1, 1))
        self.assertAlmostEqual(result["exchange_weight"], 1/6)
        self.assertEqual(result["equal_couple_rmse"]["exchange"], 0)
        self.assertEqual(result["equal_couple_rmse"]["persistence"], 1)
