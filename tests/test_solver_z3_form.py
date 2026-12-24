"""Z3's living form, driven in node with a small DOM stand-in, on what the solver has just returned."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from milfoil import agent

HERE = Path(__file__).parent
WORKED = json.loads((HERE / "fixtures" / "z3_worked.json").read_text())
TILL = {"quantities": {"minutes_between_customers": {"low": 2, "high": 3, "unit": "minutes"},
                       "seconds_to_serve": {"low": 75, "high": 110, "unit": "seconds"}},
        "result": "average_wait", "unit": "minutes", "formula": "(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
        "while": ["seconds_to_serve/60 < minutes_between_customers"], "claim": ["<", 3]}


def answer(model, code=None):
    parameters = dict(model=model) | (dict(fuller=dict(z3=dict(code=code))) if code else {})
    response = agent.run(dict(version="milfoil/v1", operation="evaluate",
                              claims=[dict(id="answer", parameters=parameters, stages=[dict(solvers=["z3"])])]))
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return claim["evidence"][0], claim["claim"]


class LivingFormTests(unittest.TestCase):
    def test_the_form_only_looks_up_what_z3_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        asks = dict(till=(TILL, None), till_proof=(TILL | {"claim": ["<", 25]}, None))
        asks |= {name: (WORKED[name]["model"], WORKED[name]["code"]) for name in ("tenancy", "doses", "seating", "circuits", "thermometers")}
        with tempfile.TemporaryDirectory() as box, patch.object(solving, "FULLER", ("z3",)):
            files = []
            for name, (model, code) in asks.items():
                check, claim = answer(model, code)
                self.assertIn("shows", check["details"], name)
                claim["domain"]["tip"] = dict(low=1, best=1, high=1)  # A quantity it held fixed, for the thread to move.
                path = Path(box) / f"{name}.json"
                path.write_text(json.dumps(dict(name=name, check=check, claim=claim)))
                files.append(str(path))
            run = subprocess.run([node, str(HERE / "solver_z3_form.mjs"), *files], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
