"""SciPy's living form, driven in node with a small DOM stand-in, on what the solver has just returned."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from formalgen.solver_evidence import Claim

HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "fixtures" / "scipy_questions.json").read_text())
TILL = dict(quantities=dict(minutes_between_customers=dict(low=2, high=3, unit="minutes"), seconds_to_serve=dict(low=75, high=110, unit="seconds")),
            result="average_wait", unit="minutes", formula="(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
            claim=["<", 3])


class LivingFormTests(unittest.TestCase):
    def test_the_form_only_looks_up_what_scipy_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = {name: QUESTIONS[name] for name in ("caffeine", "bakery", "commute", "film_night", "workshop")}
        cases |= dict(till=dict(model=TILL), till_holds=dict(model=dict(TILL, claim=["<", 25])), till_nowhere=dict(model=dict(TILL, claim=["<", 0.2])))
        with tempfile.TemporaryDirectory() as box, patch.object(solving, "FULLER", solving.CODE):
            files = []
            for name, case in cases.items():
                parameters = dict(model=case["model"]) | ({"fuller": case["fuller"]} if "fuller" in case else {})
                found = solving._evaluate_backend("scipy", Claim(id=name, statement="x", parameters=parameters))
                self.assertNotEqual(found.status, "error", found.details)
                path = Path(box) / f"{name}.json"
                # Sorted keys, as a desk stores a check: the form must not lean on the order of a dict.
                path.write_text(json.dumps(dict(claim=name, solver=found.solver, status=found.status, details=found.details), sort_keys=True))
                files.append(str(path))
            run = subprocess.run([node, str(HERE / "solver_scipy_form.mjs"), *files], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
