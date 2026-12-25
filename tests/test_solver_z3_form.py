"""Z3's living form, driven in node with a small DOM stand-in, on what the solver has just returned."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import z3 as engine

from formalgen import milfoil as solving
from formalgen.small_model import Model
from formalgen.solvers.z3 import _exact
from milfoil import agent

HERE = Path(__file__).parent
WORKED = json.loads((HERE / "fixtures" / "z3_worked.json").read_text())
# Claims SymPy wrote a rule for, so that Z3's mark is drawn on the thread the desk draws for them.
THREADS = json.loads((HERE / "fixtures" / "thread_rules.json").read_text())
RULES = {name: [check for check in case["checks"] if check["details"].get("shows", {}).get("rule")] for name, case in THREADS.items()}
TILL = {"quantities": {"minutes_between_customers": {"low": 2, "high": 3, "unit": "minutes"},
                       "seconds_to_serve": {"low": 75, "high": 110, "unit": "seconds"}},
        "result": "average_wait", "unit": "minutes", "formula": "(seconds_to_serve/60)**2/(minutes_between_customers - seconds_to_serve/60)",
        "while": ["seconds_to_serve/60 < minutes_between_customers"], "claim": ["<", 3]}
# Where the page's six digits are not the numbers Z3 worked with. An at most claim whose limit is met at a corner, past
# which the first exception lies a hair out; another met where a range ends on a number six digits cannot hold; x times y
# at most 1 on the unit square; a range only a millionth wide, which six digits shrink to one value; and one that ends
# on 0.9999999, where the only failing cases lie that six digits cannot hold.
EDGES = {
    "corner": {"quantities": {"a": {"low": 0, "high": 1}, "b": {"low": 0, "high": 1}}, "result": "y",
               "formula": "a**2 - 2*a*b + b**2 - 1", "claim": ["<=", 0]},
    "corner_end": {"quantities": {"x": {"low": 0.3333333333333333, "high": 1, "best": 0.4},
                                  "y": {"low": 0.14285714285714285, "high": 2, "best": 1.0714285714285714}},
                   "result": "r", "formula": "-2*y**4 + 3*x + -2*x*y + 0.5*x*y", "claim": ["<=", 2.7848812994585592]},
    "product": {"quantities": {"x": {"low": 0, "high": 1}, "y": {"low": 0, "high": 1}}, "result": "r", "formula": "x*y",
                "claim": ["<=", 1]},
    "collapsed": {"quantities": {"x": {"low": 1.0, "high": 1.000001}, "y": {"low": 0, "high": 1}}, "result": "r",
                  "formula": "(x - 1)*1e6 + y", "claim": ["<", 1.5]},
    "unwritten": {"quantities": {"x": {"low": 0, "high": 0.9999999}}, "result": "r", "formula": "abs(x - 0.99999975)", "claim": [">", 2e-7]},
}


def untrue(model, check):
    """What the answer shows that Z3, reading the user's own numbers and the page's six digits exactly, finds untrue: a
    case that holds, a box that holds a failing case, or a level the result is said never to reach that it reaches."""
    m, shows, wrong = Model(model), check["details"]["shows"], []
    exact = _exact(engine, m)
    if exact is None:
        return wrong
    def fails(at):
        solver = engine.Solver(ctx=exact.context)
        solver.add(*(exact.values[name] == exact.number(value) for name, value in ({**best, **at}).items()))
        solver.add(*exact.inside, *exact.sides, *exact.defined, exact.failing())
        return solver.check() == engine.sat

    best = {name: m.quantities[name]["best"] for name in m.free}
    names = list(shows.get("ranges", {}))  # A start's box and case list their values in this order.
    cases = [dict(zip(names, start["case"]["at"])) for start in shows.get("starts", []) if start.get("case")]
    cases += [shows["beyond"]["at"]] if (shows.get("beyond") or {}).get("at") else []
    cases += [check["counterexample"]["assignments"]] if check.get("counterexample") else []
    wrong += [f"the case {at} holds" for at in cases if not fails(at)]
    boxes = [dict(zip(names, start["box"])) for start in shows.get("starts", []) if start.get("box")]
    boxes += [shows["beyond"]["box"]] if (shows.get("beyond") or {}).get("box") else []
    for box in boxes:
        found, point = exact.ask({name: tuple(ends) for name, ends in box.items()}, *exact.sides, *exact.defined, exact.failing())
        wrong += [] if found == "none" else [f"the box {box} holds {point}"]
    never = (shows.get("closest") or {}).get("never")
    if never is not None:
        ranges = {name: (m.quantities[name]["low"], m.quantities[name]["high"]) for name in m.free}
        found, point = exact.ask(ranges, *exact.sides, *exact.defined, exact.failing("<" if m.op in ("<", "<=") else ">", never))
        wrong += [] if found == "none" else [f"it reaches {never} at {point}"]
    return wrong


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
        # Each with the rule the thread draws, where SymPy wrote one. Without one the thread ends at the last quantity.
        asks = dict(till=(TILL, None, RULES["till"]), till_proof=(TILL | {"claim": ["<", 25]}, None, RULES["till"]),
                    till_alone=(TILL, None, []))
        asks |= {name: (WORKED[name]["model"], WORKED[name]["code"], []) for name in ("tenancy", "doses", "seating", "circuits", "thermometers")}
        asks |= {f"thread_{name}": (case["model"], None, RULES[name]) for name, case in THREADS.items() if RULES[name] and name != "till"}
        asks |= {name: (model, None, []) for name, model in EDGES.items()}
        with tempfile.TemporaryDirectory() as box, patch.object(solving, "FULLER", ("z3",)):
            files = []
            for name, (model, code, rules) in asks.items():
                check, claim = answer(model, code)
                self.assertIn("shows", check["details"], name)
                if code is None:
                    self.assertEqual(untrue(model, check), [], name)
                claim["domain"]["tip"] = dict(low=1, best=1, high=1)  # A quantity it held fixed, for the thread to move.
                claim.setdefault("statement", model.get("result", name))
                path = Path(box) / f"{name}.json"
                path.write_text(json.dumps(dict(name=name, check=check, claim=claim, thread=dict(model=model, checks=[*rules, check]))))
                files.append(str(path))
            run = subprocess.run([node, str(HERE / "solver_z3_form.mjs"), *files], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
