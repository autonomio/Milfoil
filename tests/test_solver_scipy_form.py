"""SciPy's living form, driven in node with a small DOM stand-in, on what the solver has just returned."""

from functools import cmp_to_key
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from formalgen.solver_evidence import Claim
from formalgen.solvers import scipy as scipy_solver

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


# Four of the reviews' spikes and dips, where a stretch is one setting, or two settings alike to twelve digits, or narrower
# than the hundredths its range is shown in, or one of 112: the form must word each as the sentence does, never backwards
# or with one number twice, and name at most two.
SPIKE = dict(quantities=dict(a=dict(low=0, high=1, best=0.91)), result="r", claim=[">=", 20],
             formula="0.3 * sin(3 * a) + 104.107 * max(0, 1 - abs(a - 0.821274) / 0.000179536)")
DIPS = dict(quantities=dict(a=dict(low=0, high=1, best=0.505)), result="r", claim=["<=", -20],
            formula="0.5 * a + -73.3644 * max(0, 1 - abs(a - 0.404934) / 0.0130694) + -139.892 * max(0, 1 - abs(a - 0.476597) / 0.00375951)")
SLIT = dict(quantities=dict(a=dict(low=0, high=1, best=0.107), b=dict(low=0, high=1, best=0.5)), result="r", claim=[">=", -1.5],
            formula="0.5 * a + b + -95.594 * max(0, 1 - abs(a - 0.607142857143) / 3.23513e-06)")
TWINS = dict(quantities=dict(a=dict(low=0, high=1, best=0.852), b=dict(low=0, high=1, best=0.5)), result="r", claim=[">=", 20],
             formula="0.2 * cos(5 * a) + b + 134.224 * max(0, 1 - abs(a - 0.0714285714286) / 2.94926e-06)")
LINES = dict(
    spike=dict(a="At a 0.821274, the only a SciPy tried there that holds, even the worst it found was at least 20."),
    dips=dict(a="At every a SciPy tried from 0.474 to 0.479, even the worst it found was at most -20."),
    slit=dict(a="At every a SciPy tried up to 0.6, and from 0.61 on, even the worst it found was at least -1.5.",
              b="At b 0.491071428571, the only b SciPy tried there that holds, and at b 0.508928571429, the only b SciPy tried there "
                "that holds, and in 110 more stretches, even the worst it found was at least -1.5."),
    twins=dict(a="At a 0.0714285714286, the only a SciPy tried there that holds, even the worst it found was at least 20."))


def stretch_words(test, case, shows):
    """Each stretch of each quantity in SciPy's words, alone and as a second of its quantity: the form names them so. The
    shared model hands its words over, each checked here against the page's numbers. The code path has no room for them
    on its page, so they come from the sentence's rules on the page's numbers, as the form words them. None for the whole
    range."""
    said = {}
    for name, pairs in shows["holds"].items():
        decide = (shows.get("decide") or {}).get(name)
        row = decide or shows["quantities"][name]
        if "options" in row:
            continue
        if "holds_said" not in shows:
            row = dict(low=row["low"], high=row["high"], unit=row.get("unit") or "", whole=bool(row.get("whole")))
            if decide:
                say = lambda a, b, again, job=dict(decide={name: row}), name=name: scipy_solver._held_scope(job, name, a, b, again)
            else:
                say = lambda a, b, again, m=SimpleNamespace(quantities={name: row}), name=name: scipy_solver._scope(m, name, a, b, again)
            said[name] = [None if low <= row["low"] and high >= row["high"] else [say(low, high, False), say(low, high, True)] for low, high in pairs]
            continue
        words = shows["holds_said"][name]
        test.assertEqual(len(words), len(pairs), (case, name))
        for (low, high), where in zip(pairs, words):
            test.assertEqual(where is None, low <= row["low"] and high >= row["high"], (case, name, low, high, where))
            if where is None:
                continue
            # Never backwards, and one setting with every digit: six of them are the page's.
            ends = [float(number.replace(",", "")) for number in re.findall(r"(?:^| )(-?[\d,]+(?:\.\d+)?(?:e[-+]\d+)?)(?= |,|$)", where)]
            if where.startswith("from ") and " to " in where:
                test.assertLess(ends[0], ends[1], (case, name, where))
            if where.startswith("at "):
                test.assertEqual(low, high, (case, name, where))
                test.assertEqual(float(f"{ends[0]:.6g}"), low, (case, name, where))
        label = name.replace("_", " ")
        said[name] = [None if where is None else [f"at {label} {where[3:]}, the only {label} SciPy tried there that holds"] * 2
                      if where.startswith("at ") else [f"at every {label} SciPy tried {where}", where] for where in words]
    return said


def stretch_lines(shows, said):
    """How the form's line for each quantity must start: the two stretches nearest the reader's setting, picked as the
    sentence picks them, then how many more. The best plan's setting for a choice of a plan, as _held_said names it; the
    middle of a stretch for a choice of the shared model, as _choice_said; else the nearer end, as the shared sentence."""
    lines = {}
    for name, words in said.items():
        pairs = shows["holds"][name]
        if not words or None in words:
            continue
        decide = (shows.get("decide") or {}).get(name)
        row = decide or shows["quantities"][name]
        at = (decide["anyway"] if decide.get("best") is None else decide["best"]) if decide else row["best"]
        middle = not decide and shows["quantities"][name].get("choice")

        def away(pair):
            low, high = pair
            return abs(low + high - 2 * at) if middle else 0 if low <= at <= high else min(abs(at - low), abs(at - high))

        # Of two as near as the page's six digits can tell, the first.
        tie = 1e-6 * max(abs(row["low"]), abs(row["high"]), row["high"] - row["low"])
        order = lambda j, k: (away(pairs[j]) > away(pairs[k])) - (away(pairs[j]) < away(pairs[k])) if abs(away(pairs[j]) - away(pairs[k])) > tie else j - k
        nearest = sorted(range(len(pairs)), key=cmp_to_key(order))[:2]
        named, more = ", and ".join(words[k][1 if i else 0] for i, k in enumerate(nearest)), len(pairs) - len(nearest)
        lines[name] = named[0].upper() + named[1:] + (f", and in {more} more stretch{'es' if more > 1 else ''}" if more else "") + ", even the worst"
    return lines


class LivingFormTests(unittest.TestCase):
    def test_the_form_only_looks_up_what_scipy_returned(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = {name: QUESTIONS[name] for name in ("caffeine", "bakery", "commute", "film_night", "workshop")}
        cases |= dict(till=dict(model=TILL), till_holds=dict(model=dict(TILL, claim=["<", 25])), till_nowhere=dict(model=dict(TILL, claim=["<", 0.2])),
                      trough=dict(model=TROUGH), wavy=dict(model=WAVY), narrow=NARROW, apart=APART,
                      spike=dict(model=SPIKE), dips=dict(model=DIPS), slit=dict(model=SLIT), twins=dict(model=TWINS))
        with tempfile.TemporaryDirectory() as box, patch.object(solving, "FULLER", solving.CODE):
            files = []
            for name, case in cases.items():
                parameters = dict(model=case["model"]) | ({"fuller": case["fuller"]} if "fuller" in case else {})
                found = solving._evaluate_backend("scipy", Claim(id=name, statement="x", parameters=parameters))
                self.assertNotEqual(found.status, "error", found.details)
                path = Path(box) / f"{name}.json"
                # Sorted keys, as a desk stores a check: the form must not lean on the order of a dict. Beside it, how the
                # sentence words each stretch, and the lines the form must give.
                shows = found.details["shows"]
                words = stretch_words(self, name, shows)
                expected = stretch_lines(shows, words)
                if not shows.get("decide") and len(expected) == 1 and sum(map(len, shows["holds"].values())) == len(shows["holds"][next(iter(expected))]):
                    # One quantity held in stretches: the sentence names first the stretch the form's line names first.
                    (row, line), = expected.items()
                    self.assertIn(line.split(", and ")[0].removesuffix(", even the worst"), found.details["says"], name)
                check = dict(claim=name, solver=found.solver, status=found.status, details=found.details,
                             words=words, lines=dict(expected=expected, read=LINES.get(name, {})))
                path.write_text(json.dumps(check, sort_keys=True))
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
