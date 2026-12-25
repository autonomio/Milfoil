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
# A trough between two settings, which cuts the stretch of a; and cos(14 pi q) turning at every setting, where the
# searches between the settings run out.
TROUGH = dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="score",
              formula="20 + b - 100 * max(0, 1 - 100 * abs(a - 0.53))", claim=[">=", 10])
WAVY = dict(quantities={f"q{i}": dict(low=0, high=1) for i in range(6)}, result="total",
            formula=" + ".join(f"cos(43.982297 * q{i})" for i in range(6)), claim=["<", 5])
THREADS = json.loads((HERE / "fixtures" / "thread_rules.json").read_text())
# Only units within 2 of 7,321.5 keep the contract. The plan found, 7,323.4995, would read 7,324 once tidied for the page
# and rounded again, and 7,324 breaks it: the page writes the plan as the words do.
NARROW = dict(model=dict(quantities=dict(price=dict(low=0.9, high=1.1, best=1, unit="EUR")), result="profit", unit="EUR",
                         formula="price * 3000 - 0.8 * 3000", claim=[">=", 500]),
              fuller=dict(scipy=dict(decide=dict(units=dict(low=0, high=10000, unit="units")),
                                     code="def plan(units):\n    need(abs(units - 7321.5) <= 2.0, \"the contract\")\n"
                                          "    return price * units - 0.8 * units\nprofit = plan(units=3000)")))

# No whole number lies between the floor and the ceiling, so no plan keeps both: the plan named is the closest, never the best.
APART = dict(model=dict(quantities=dict(price=dict(low=0.9, high=1.1, best=1, unit="EUR")), result="profit", unit="EUR",
                        formula="price * 300 - 0.8 * 300", claim=[">=", 50]),
             fuller=dict(scipy=dict(decide=dict(units=dict(low=0, high=1000, unit="units", whole=True)),
                                    code="def plan(units):\n    need(units >= 723.2, \"the floor\")\n    need(units <= 723.8, \"the ceiling\")\n"
                                         "    return price * units - 0.8 * units\nprofit = plan(units=0)")))


class LivingFormTests(unittest.TestCase):
    def test_the_form_only_looks_up_what_scipy_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = {name: QUESTIONS[name] for name in ("caffeine", "bakery", "commute", "film_night", "workshop")}
        cases |= dict(till=dict(model=TILL), till_holds=dict(model=dict(TILL, claim=["<", 25])), till_nowhere=dict(model=dict(TILL, claim=["<", 0.2])),
                      trough=dict(model=TROUGH), wavy=dict(model=WAVY), narrow=NARROW, apart=APART)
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
            # The thread's own claims, checked by SciPy too, as the desk hands both checks to the page.
            for name in ("till", "bill"):
                case = THREADS[name]
                found = solving._evaluate_backend("scipy", Claim(id=case["claim"]["id"], statement=case["claim"]["statement"],
                                                                 parameters=dict(model=case["model"])))
                self.assertNotEqual(found.status, "error", found.details)
                check = dict(claim=case["claim"]["id"], solver=found.solver, status=found.status, details=found.details)
                path = Path(box) / f"thread_{name}.json"
                path.write_text(json.dumps(dict(thread=dict(case, checks=[*case["checks"], check])), sort_keys=True))
                files.append(str(path))
            run = subprocess.run([node, str(HERE / "solver_scipy_form.mjs"), *files], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
