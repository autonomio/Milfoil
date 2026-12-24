"""AEON's living form, driven in node with a small DOM stand-in, on what the solver has just returned."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from formalgen.solver_evidence import Claim
from formalgen.solvers import aeon

HERE = Path(__file__).parent
WORKED = json.loads((HERE / "fixtures" / "aeon_worked.json").read_text())


def told(text, **more):
    return dict(arrow=text, basis="told", source="said so", **more)


CLASS = dict(arrows=[told("disrupting -> told_off"), told("told_off -> laughter"), told("laughter -> disrupting", needed=True),
                     told("has_job -| disrupting", alone=True)],
             outside={"has_job": "open"}, trouble=dict(called="the disruption", when={"disrupting": True}),
             calm=dict(called="a settled lesson", when={"disrupting": False}))
MANY = dict(arrows=[told("x -> y"), told("y -> x"), told("a -> x"), told("b ->? x"), told("c ->? x")],
            outside={name: "open" for name in "abc"}, trouble=dict(called="the trouble", when={"x": True}),
            calm=dict(called="calm", when={"x": False}))
# Three loops, two through x: a search stopped after 5 steps has found those two, after 1 step none.
THREE = dict(arrows=[told(text) for text in ("x -> y", "y -> x", "y -> z", "z -> y", "z -> x")],
             trouble=dict(called="the knot", when={"x": True}), calm=dict(called="calm", when={"x": False}))
# 64 loops through a, more than the 40 listed.
FIVE = dict(arrows=[told(f"{p} -> {q}") for p in "abcde" for q in "abcde" if p != q],
            rules={name: dict(rule="any", basis="told", source="said so") for name in "abcde"},
            trouble=dict(called="the crowd", when={"a": True}), calm=dict(called="calm", when={"a": False}))


@unittest.skipUnless(aeon.util.find_spec(aeon.ENGINE), "biodivine_aeon is not installed")
class LivingFormTests(unittest.TestCase):
    def test_the_form_only_looks_up_what_aeon_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = {name: (WORKED[name]["binding"], aeon.SEARCH) for name in ("quarrel", "rent", "school_refusal")} | dict(
            classroom=(CLASS, aeon.SEARCH), stopped=(THREE, 5), none_found=(THREE, 1), crowd=(FIVE, aeon.SEARCH),
            many=(MANY, aeon.SEARCH))
        with tempfile.TemporaryDirectory() as box:
            files = []
            for name, (binding, search) in cases.items():
                with patch.object(aeon, "SEARCH", search):
                    found = aeon.run(Claim(id=name, statement="it keeps going", parameters=binding))
                self.assertNotEqual(found.status, "error", found.details)
                path = Path(box) / f"{name}.json"
                path.write_text(json.dumps(dict(solver=found.solver, status=found.status, details=found.details)))
                files.append(str(path))
            self.assertIsNone(json.loads(Path(files[-1]).read_text())["details"]["shows"]["now"]["marks"])
            run = subprocess.run([node, str(HERE / "solver_aeon_form.mjs"), *files], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
