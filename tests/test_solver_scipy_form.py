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
# A choice whose stretch up to 0.75 is wide, beside two narrow ones: a pull to 0.7 lies in it, nearer the middle of the
# next. Ten of the reviews' seeds whose stretch labels ran together. A price from 1,000,000 to 1,000,100 EUR, where six
# digits step by 10 EUR: one stretch up to 1,000,077.73, and two either side of a gap from 1,000,037.6 to 1,000,062.4.
# On the code path, four choices from 1,000,000 to 1,000,010, each with a stretch of its own.
WIDE = dict(quantities=dict(a=dict(low=0, high=1, best=0.057, choice=True)), result="r", claim=[">=", -1.5],
            formula="0.5 * a + -44.3452 * max(0, 1 - abs(a - 0.75883) / 0.00176754) + -70.9729 * max(0, 1 - abs(a - 0.826023) / 0.000103326)")
CROWDED = dict(quantities=dict(a=dict(low=0, high=1, best=0.387), b=dict(low=0, high=1, best=0.5)), result="r", claim=["<", 2.5],
               formula="0.3 * sin(3 * a) + b + 121.239 * max(0, 1 - abs(a - 0.392857142857) / 2.70825e-06)")
PRICE = dict(quantities=dict(price=dict(low=1000000, high=1000100, best=1000010, unit="EUR", choice=True)), result="r",
             formula="(price - 1000000) / 10", claim=["<=", 7.77777])
PRICES = dict(quantities=dict(price=dict(low=1000000, high=1000100, best=1000050, unit="EUR", choice=True)), result="r",
              formula="abs(price - 1000050) / 10", claim=[">=", 1.23456])
FAR = dict(model=dict(quantities={f"u{j}": dict(low=0, high=1, best=0.5) for j in range(4)}, result="load", formula="u0 + u1 + u2 + u3",
                      claim=["<=", 4.53]),
           fuller=dict(scipy=dict(decide={f"x{i}": dict(low=1000000.0, high=1000010.0) for i in range(4)},
                                  code="def plan(x0, x1, x2, x3):\n    return (x0 - 1000000.0) * 0.1 + (x1 - 1000000.0) * 0.11 + "
                                       "(x2 - 1000000.0) * 0.12 + (x3 - 1000000.0) * 0.13 + u0 + u1 + u2 + u3\n"
                                       "load = plan(x0=1000000.0, x1=1000000.0, x2=1000000.0, x3=1000000.0)")))
# A choice leant to 0.059, in a trough whose far end is short of the bar at 0.0714: the sentence finds -25.3 at the lean
# itself, and the bar 0.187.
LEANT = dict(quantities=dict(a=dict(low=0, high=1, best=0.059, choice=True), b=dict(low=0, high=1, best=0.5)), result="r", claim=[">=", -1.5],
             formula="0.2 * cos(5 * a) + b + -120.752 * max(0, 1 - abs(a - 0.0342421) / 0.0313817) + -90.6577 * max(0, 1 - abs(a - 0.481049) / 0.00930337)")
# A limit with more digits than the page's six, just above the worst found, e times the log of 2: cut to six digits, or
# to three, the claim would read "at most 1.88417" or "at most 1.88", which the worst found is not.
HARVEST = dict(quantities=dict(a=dict(low=0, high=1), b=dict(low=0, high=1)), result="y", formula="exp(a)*log(1 + b)", claim=["<=", 1.88417038536372])
# A limit that three digits write as 100, beside results that three digits put on it.
UPTIME = dict(quantities=dict(a=dict(low=0, high=1, best=0.6, unit="", choice=True)), result="uptime", unit="%", formula="99.9 + 0.1 * a",
              claim=[">=", 99.95])
# A bar at 7.779 beside a limit of 7.77777, which three digits both write 7.78.
DOSE = dict(quantities=dict(a=dict(low=0, high=9.90054545454545, best=2, choice=True), b=dict(low=0, high=1, best=0.5)), result="r",
            formula="a + 0 * b", claim=["<=", 7.77777])
# A result four ten-millionths over the limit, which the page's six digits would put on it: there it would keep the claim
# its bar breaks.
RIM = dict(quantities=dict(a=dict(low=0, high=1, best=0.5)), result="r", formula="7.7777704 + 0 * a", claim=["<=", 7.77777])
# Where a pull lies, as the reading must say it: inside, outside, or at an edge the words round in.
PULLS = dict(
    wide=[dict(row="a", value=0.7, starts="At every a SciPy tried up to 0.75, ", has="A 0.7 lies inside those stretches."),
          dict(row="a", value=0.755, starts="At every a SciPy tried up to 0.75, ",
               has="A 0.755 lies inside the stretch SciPy found to end at 0.75674198660")],
    price=[dict(row="price", value=1000079, has="Price 1,000,079 EUR lies outside that stretch. No bar stands at 1,000,079 EUR. "
                                                "The bars either side: 1,000,078.6 EUR"),
           dict(row="price", value=1000076, has="Price 1,000,076 EUR lies inside that stretch."),
           dict(row="price", value=1000077.5, has="Price 1,000,077.5 EUR lies inside that stretch, which SciPy found to end at 1,000,077.7")],
    prices=[dict(row="price", value=1000038.5, has="Price 1,000,039 EUR lies outside those stretches."),
            dict(row="price", value=1000060.5, has="Price 1,000,061 EUR lies outside those stretches.")],
    slit=[dict(row="b", value=0.0008, has="No bar stands at 0.001.")],
    bakery=[dict(row="loaves", value=3.5, has="Loaves 3.5 lies inside that stretch. No bar stands at 3.5."),
            dict(row="loaves", value=0.24, has="Loaves 0.2 lies inside that stretch. No bar stands at 0.2. The bars either side: 0, worst found")],
    # Each result beside the limit with the digits that keep it on its own side, and the limit as the claim gives it.
    harvest=[dict(row="a", value=1, has="the worst 1.884. Even the worst found is at most 1.88417038536.")],
    uptime=[dict(row="a", value=0.55, has="The bars either side: 0.5, worst found 99.95: at least 99.95 %; 0.57, worst found 99.96: at least 99.95 %.")],
    dose=[dict(row="a", value=7.779, has="a search found 7.779. The worst found is just over 7.77777.")])
LINES = dict(
    leant=dict(a="At the bar nearest what you lean to, 0.0714286, the worst found is 0.1874: at least -1.5."),
    harvest=dict(a="At every setting SciPy tried, even the worst it found was at most 1.88417038536. At the best guess, 0.5, the worst found is "
                   "1.143: at most 1.88417038536."),
    uptime=dict(a="At every a SciPy tried from 0.5 on, even the worst it found was at least 99.95 %. At the bar nearest what you lean to, "
                  "0.571429, the worst found is 99.96: at least 99.95 %."),
    dose=dict(a="At the bar nearest what you lean to, 2.12154545455, the worst found is 2.122: at most 7.77777."),
    rim=dict(a="At the best guess, 0.5, the worst found is 7.778: not at most 7.77777."),
    spike=dict(a="At a 0.821274, the only a SciPy tried there that holds, even the worst it found was at least 20."),
    dips=dict(a="At every a SciPy tried from 0.474 to 0.479, even the worst it found was at most -20."),
    slit=dict(a="At every a SciPy tried up to 0.6, and from 0.61 on, even the worst it found was at least -1.5.",
              b="At b 0.491071428571, the only b SciPy tried there that holds, and at b 0.508928571429, the only b SciPy tried there "
                "that holds, and in 110 more stretches, even the worst it found was at least -1.5."),
    twins=dict(a="At a 0.0714285714286, the only a SciPy tried there that holds, even the worst it found was at least 20."))


def stretches(shows):
    """Each stretch of each quantity as the page hands it: its ends as text, which the rounding of details leaves whole."""
    return {name: [[float(low), float(high)] for low, high in pairs] for name, pairs in shows["holds_at"].items()}


def stretch_words(test, case, shows):
    """Each stretch of each quantity in SciPy's words, alone and as a second of its quantity: the form names them so. The
    shared model hands its words over, each checked here against the page's own ends. The code path has no room for them
    on its page, so they come from the sentence's rules on the page's ends, as the form words them. None for the whole
    range."""
    said = {}
    for name, pairs in stretches(shows).items():
        decide = (shows.get("decide") or {}).get(name)
        row = decide or shows["quantities"][name]
        if "options" in row:
            continue
        row = dict(low=float(row["low"]), high=float(row["high"]), unit=row.get("unit") or "", whole=bool(row.get("whole")))
        if "holds_said" not in shows:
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
            # Never backwards, and one setting with every digit.
            ends = [float(number.replace(",", "")) for number in re.findall(r"(?:^| )(-?[\d,]+(?:\.\d+)?(?:e[-+]\d+)?)(?= |,|$)", where)]
            if where.startswith("from ") and " to " in where:
                test.assertLess(ends[0], ends[1], (case, name, where))
            if where.startswith("at "):
                test.assertEqual((low, high), (ends[0], ends[0]), (case, name, where))
            # The words come from the same ends the page is handed, so the form's labels and its place of a pull agree.
            test.assertEqual(scipy_solver._where(SimpleNamespace(quantities={name: row}), name, low, high), where, (case, name))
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
        pairs = stretches(shows)[name]
        if not words or None in words:
            continue
        decide = (shows.get("decide") or {}).get(name)
        given = decide or shows["quantities"][name]
        row = dict(low=float(given["low"]), high=float(given["high"]))
        at = float((decide["anyway"] if decide.get("best") is None else decide["best"]) if decide else shows["quantities"][name]["best"])
        middle = not decide and shows["quantities"][name].get("choice")

        def away(pair):
            low, high = pair
            return abs(low + high - 2 * at) if middle else 0 if low <= at <= high else min(abs(at - low), abs(at - high))

        # Of two as near as a millionth of the range can tell, the first.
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
                      spike=dict(model=SPIKE), dips=dict(model=DIPS), slit=dict(model=SLIT), twins=dict(model=TWINS),
                      wide=dict(model=WIDE), crowded=dict(model=CROWDED), price=dict(model=PRICE), prices=dict(model=PRICES), far=FAR,
                      leant=dict(model=LEANT), harvest=dict(model=HARVEST), uptime=dict(model=UPTIME), dose=dict(model=DOSE), rim=dict(model=RIM))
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
                if not shows.get("decide") and len(expected) == 1 and sum(map(len, stretches(shows).values())) == len(stretches(shows)[next(iter(expected))]):
                    # One quantity held in stretches: the sentence names first the stretch the form's line names first.
                    (row, line), = expected.items()
                    self.assertIn(line.split(", and ")[0].removesuffix(", even the worst"), found.details["says"], name)
                # The claim's limit as the sentence words it, which the form must write too.
                check = dict(claim=name, solver=found.solver, status=found.status, details=found.details, limit=f"{case['model']['claim'][1]:,.12g}",
                             words=words, lines=dict(expected=expected, read=LINES.get(name, {})), pulls=PULLS.get(name, []))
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
