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
    @classmethod
    def setUpClass(cls):
        """What pyAgrum returned for each question, written once as the form reads it."""
        cls.node = shutil.which("node")
        if not cls.node:
            raise unittest.SkipTest("node is not installed")
        cls.folder = tempfile.TemporaryDirectory()
        cls.found = {}
        for name, binding in ASKED.items():
            found = cls.found[name] = engine.run(Claim(name, name, parameters=binding))
            evidence = {key: getattr(found, key) for key in ("solver", "claim_id", "kind", "status", "details", "limitations",
                                                              "counterexample")}
            Path(cls.folder.name, name + ".json").write_text(json.dumps(evidence), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def form(self, folder):
        return subprocess.run([self.node, str(HERE / "pyagrum_form.mjs"), folder], capture_output=True, text=True, timeout=120)

    def test_the_form_shows_only_what_pyagrum_returned(self):
        for found in self.found.values():
            self.assertNotEqual(found.status, "error", found.details)
        run = self.form(self.folder.name)
        self.assertEqual((run.returncode, run.stdout.strip()), (0, "0 problems"), run.stdout + run.stderr)

    def test_ten_problems_fail_it(self):
        # Issues 191, 197 and 198: "0 problems" was looked for anywhere in what the script printed, and "10 problems" holds
        # it too, while the script left with 0 whatever it found. Every sentence but the ticket's, swapped for words with no
        # number in them, makes ten: the glyph changes the words of each of the seven, finds no 30% in whickham's, and the
        # boiler's head is no longer its sentence, nor its numbers the claim's world.
        with tempfile.TemporaryDirectory() as folder:
            for name in ASKED:
                evidence = json.loads(Path(self.folder.name, name + ".json").read_text(encoding="utf-8"))
                if name != "ticket":
                    evidence["details"]["says"] = "Nothing here."
                Path(folder, name + ".json").write_text(json.dumps(evidence), encoding="utf-8")
            run = self.form(folder)
        lines = run.stdout.splitlines()
        self.assertEqual((run.returncode, lines[0], len(lines)), (1, "10 problems", 11), run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
