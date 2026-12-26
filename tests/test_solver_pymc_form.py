"""PyMC's living form, driven in node on checks PyMC has just returned, against the same weighing in Python."""

from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formalgen.solver_minimums import _odds
from formalgen.solvers import _pymc_draws as draws
from milfoil import agent

ROOT = Path(__file__).resolve().parents[1]
SHIFT = dict(quantities=dict(early=dict(low=0, high=1), split=dict(low=0, high=1)), result="lead", formula="early - split", claim=[">", 0],
             data=[dict(of="early", yes=8, total=10), dict(of="split", yes=7, total=10)])
TILL = dict(quantities=dict(seconds_to_serve=dict(low=75, high=110, unit="s"), minutes_between_customers=dict(low=2, high=3, unit="minutes")),
            result="average_wait", unit="minutes", claim=["<", 3], formula="(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
            **{"while": ["seconds_to_serve/60 < minutes_between_customers"]})
# Twelve unknowns and no results: PyMC sends fewer of its draws than it drew.
PARTS = dict(quantities={f"part_{i}": dict(low=0, high=10) for i in range(12)}, result="total", formula=" + ".join(f"part_{i}" for i in range(12)),
             claim=[">", 61.3])
# A limit with more digits than six, e times the log of 2: cut, or rounded to the result's range, the claim would read "at
# most 1.88417" or "at most 1.88", which a world at 1.884 does not keep.
HARVEST = dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="y", formula="exp(a)*log(1 + b)", claim=["<=", 1.88417038536372])
STALL = dict(quantities=dict(price=dict(low=25, high=40, best=32.5, unit="EUR", choice=True), people=dict(low=8, high=14), clay=dict(low=6, high=9)),
             result="profit", unit="EUR", formula="people*(price - clay) - 180", claim=[">=", 150])


def checked(model):
    """PyMC's check on a model, the claim it answered, and every check on that claim: SymPy's gives the thread its rule."""
    response = agent.run(dict(version="milfoil/v1", operation="evaluate", claims=[dict(id="answer", parameters=dict(model=model),
                                                                                       stages=[dict(solvers=["pymc", "sympy"])])]))
    claim, = (claim for group in response["result"]["profiles"].values() for claim in group)
    return next(row for row in claim["evidence"] if row["solver"] == "pymc"), claim["claim"], claim["evidence"]


@unittest.skipUnless(find_spec("pymc") and find_spec("arviz_stats") and shutil.which("node"), "needs the solvers extra and node")
class PymcFormTests(unittest.TestCase):
    def test_the_form_counts_and_weighs_only_what_pymc_drew(self):
        with TemporaryDirectory() as folder:
            files = []
            for name, model, choice in (("shift", SHIFT, None), ("till", TILL, None), ("stall", STALL, "price"), ("parts", PARTS, None),
                                        ("harvest", HARVEST, None)):
                check, claim, checks = checked(model)
                shows = check["details"]["shows"]
                # The limit as text only where the six digits of details would cut it.
                self.assertEqual(shows["claim"], [model["claim"][0], "1.88417038536" if name == "harvest" else model["claim"][1]])
                values, _ = draws.unpack(shows)
                rings = []
                for c, column in enumerate(shows["columns"]):
                    width = column["high"] - column["low"]
                    for value, give in ((column["low"] + 0.3 * width, width / 10), (column["low"] + 0.8 * width, width / 40),
                                        (column["low"] + 0.5 * width, width * 1e-6)):
                        got = draws.weigh(shows, draws.ring(values[column["name"]], value, give))
                        rings.append(dict(column=c, value=value, give=give, odds=got["odds"], worth=got["worth"], show=got["show"]))
                self.assertIn(None, [ring["odds"] for ring in rings])
                self.assertTrue(np.isfinite([ring["odds"] for ring in rings if ring["odds"] is not None]).all())
                # Every share of the draws PyMC hands over, as the solver's sentences word it, exact halves among them.
                worded = [[k / shows["count"], _odds(k / shows["count"])] for k in range(shows["count"] + 1)]
                path = Path(folder, f"{name}.json")
                path.write_text(json.dumps(dict(name=name, check=check, claim=claim, checks=checks, model=model, rings=rings, choice=choice,
                                                worded=worded)))
                files.append(str(path))
            run = subprocess.run(["node", str(ROOT / "tests/solver_pymc_form.mjs"), *files], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip().splitlines()[-1], "0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
