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


def unpriced(binding):
    """The same fault with no fix to price, as a desk turn once asked it: the check that tells the most for its cost."""
    return binding | {"diagnose": {key: value for key, value in binding["diagnose"].items() if key not in ("fixes", "if_it_fails")}}


def seen(binding, **already):
    """The same fault with some checks already answered when pyAgrum is asked."""
    ask = binding["diagnose"]
    return binding | {"diagnose": ask | {"seen": already, "checks": {name: cost for name, cost in ask["checks"].items() if name not in already}}}


ASKED = {"whickham": questions.whickham(), "whickham_without_age": questions.whickham(False), "oak": questions.oak(),
         "wifi": questions.wifi(), "wifi_unpriced": unpriced(questions.wifi()), "wifi_seen": seen(questions.wifi(), cable_slow="yes"),
         "boiler": questions.boiler(), "ticket": questions.ticket()}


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
