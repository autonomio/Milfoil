"""pyAgrum's living form, driven in node on evidence its solver has just returned."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from formalgen.solver_evidence import Claim
from formalgen.solvers import pyagrum as engine

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import test_pyagrum_questions as questions  # noqa: E402

ASKED = {"whickham": questions.whickham(), "whickham_without_age": questions.whickham(False), "oak": questions.oak(),
         "wifi": questions.wifi(), "boiler": questions.boiler(), "ticket": questions.ticket()}


class LivingForm(unittest.TestCase):
    def test_the_form_shows_only_what_pyagrum_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        with tempfile.TemporaryDirectory() as folder:
            for name, binding in ASKED.items():
                found = engine.run(Claim(name, name, parameters=binding))
                self.assertNotEqual(found.status, "error", found.details)
                evidence = {key: getattr(found, key) for key in ("solver", "claim_id", "kind", "status", "details", "limitations",
                                                                  "counterexample")}
                Path(folder, name + ".json").write_text(json.dumps(evidence), encoding="utf-8")
            run = subprocess.run([node, str(HERE / "pyagrum_form.mjs"), folder], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout, run.stdout)


if __name__ == "__main__":
    unittest.main()
