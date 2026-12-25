"""Each solver is one card in formalgen/solvers. Everything else learns about solvers from the cards."""

import ast
from contextlib import closing
from dataclasses import fields, replace
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from formalgen import milfoil as solving
from formalgen.milfoil import BACKENDS, CARDS, CODE, GENERAL, Claim, Stage, _validate_plan, evaluate
from formalgen.solver_evidence import KINDS, Evidence
from formalgen.solvers import Card, Code, Files, _modules, card, cards
from milfoil import agent, inquiry
from milfoil.__main__ import main
from milfoil.workbench import API, ASSETS, forms, serve

ROOT = Path(__file__).parents[1]
POND = json.loads((ROOT / "examples/milfoil/fuller.json").read_text())["claims"][0]["parameters"]["model"]


def _sentence(text):
    return isinstance(text, str) and text[:1].isupper() and text.rstrip().endswith((".", "?")) and text == text.strip()


class CardTests(unittest.TestCase):
    def test_every_card_is_complete(self):
        self.assertTrue(cards())
        for name, one in cards().items():
            with self.subTest(name):
                self.assertIsInstance(one, Card)
                self.assertEqual(one.name, name)
                self.assertIn(one.kind, KINDS)
                self.assertIsInstance(one.order, int)
                self.assertTrue(one.library.strip())
                self.assertTrue(_sentence(one.asks) and one.asks.endswith("?"), one.asks)
                self.assertTrue(_sentence(one.always) and _sentence(one.cannot), (one.always, one.cannot))
                self.assertTrue(callable(one.model) or callable(one.run), "A solver reads a model or a binding of its own")
                self.assertIsInstance(one.binding, str)
                self.assertIsInstance(one.guide, str)
                self.assertTrue(not one.guide or _sentence(one.guide), one.guide)
                for flag in ("alone", "hosted", "offered"):
                    self.assertIsInstance(getattr(one, flag), bool, flag)
                self.assertTrue(all(isinstance(package, str) and package for package in one.packages), "Python packages it needs")
                if one.files:
                    self.assertIsInstance(one.files, Files)
                    self.assertTrue(callable(one.files.resolve) and callable(one.files.named))
                if one.code:
                    self.assertIsInstance(one.code, Code)
                    self.assertIsNotNone(one.model, "Code goes beside the model")
                    self.assertTrue(one.code.format.strip() and _sentence(one.code.also), one.code.also)
                    for part in ("prepare", "work", "read"):
                        self.assertTrue(callable(getattr(one.code, part)), part)
                    self.assertTrue(one.code.limits and all(_sentence(limit) for limit in one.code.limits))
                    self.assertEqual(one.code.fields[0], "quantities")
                    for table in ("words", "parts", "keys", "catches"):
                        self.assertIsInstance(getattr(one.code, table), frozenset, table)
                    self.assertTrue(all(isinstance(node, type) and issubclass(node, ast.AST) for node in one.code.nodes))
                    self.assertEqual(bool(one.code.catches), ast.ExceptHandler in one.code.nodes,
                                     "Code that may catch must say what it may catch")
                    self.assertTrue(one.code.remark is None or callable(one.code.remark))
                    self.assertTrue(_sentence(one.code.guide), "A solver with code says when to write it")

    def test_names_and_orders_are_unique(self):
        self.assertEqual(sorted(_modules()), sorted(cards()), "Every module in formalgen/solvers is one solver's card")
        helpers = [SimpleNamespace(name="z3"), SimpleNamespace(name="_z3_run")]
        with patch("formalgen.solvers.pkgutil.iter_modules", return_value=helpers):
            self.assertEqual(_modules(), ["z3"], "A solver's own helper was taken for a card")
        orders = [one.order for one in cards().values()]
        self.assertEqual(len(set(orders)), len(orders))
        self.assertEqual(orders, sorted(orders))
        self.assertTrue(all(re.fullmatch(r"[a-z][a-z0-9]*", name) for name in cards()), "Names are plain lowercase words")
        for name in cards():
            self.assertIs(card(name), cards()[name])
        for name in ("nothing", "__init__", ""):
            with self.assertRaises(KeyError):
                card(name)

    def test_a_card_has_every_field_a_solver_is_known_by(self):
        self.assertLessEqual({"name", "kind", "order", "asks", "always", "cannot", "model", "run", "binding", "guide", "code",
                              "alone", "hosted", "offered"}, {field.name for field in fields(Card)})

    def test_registries_come_from_the_cards(self):
        self.assertEqual(list(BACKENDS), list(cards()))
        self.assertEqual({name: kind for name, (_, kind) in BACKENDS.items()}, {name: one.kind for name, one in cards().items()})
        for name, (module, _) in BACKENDS.items():
            self.assertEqual(f"formalgen.{module}", (cards()[name].run or cards()[name].model).__module__)
        self.assertEqual(GENERAL, tuple(name for name, one in cards().items() if one.model))
        self.assertEqual(CODE, tuple(name for name, one in cards().items() if one.code))
        self.assertEqual(set(solving._ALONE), {name for name, one in cards().items() if one.alone})
        self.assertEqual(list(inquiry.SOLVERS), [name for name, one in cards().items() if not one.files])
        self.assertEqual(list(inquiry.SOLVER_GUIDE), [name for name, one in cards().items() if one.offered])
        self.assertEqual(inquiry.SOLVER_GUIDE, {name: [one.always, one.cannot] for name, one in cards().items() if one.offered})
        self.assertEqual(set(agent.Solver.__args__), set(cards()))
        with patch.object(solving, "FULLER", CODE), patch.object(solving, "LOCAL", True):
            bindings = inquiry.solver_bindings(list(inquiry.SOLVERS))
            guide = inquiry.solver_guide()
        plain = {name: f"{one.code.plain.format} In place of {one.code.plain.field}: " for name, one in cards().items() if one.code and one.code.plain}
        self.assertEqual(bindings["fuller"], {name: plain.get(name, "") + cards()[name].code.format for name in CODE if name in inquiry.SOLVERS})
        told = {name: " ".join(part for part in (one.guide, one.code.guide if one.code else "") if part) for name, one in cards().items()}
        self.assertEqual(bindings["guides"], {name: text for name, text in told.items() if text and name in inquiry.SOLVERS})
        self.assertEqual({name: one.binding for name, one in cards().items() if one.binding and name in inquiry.SOLVERS},
                         {name: text for name, text in bindings.items() if name not in ("model", "fuller", "guides")})
        for name in CODE:
            if cards()[name].offered:
                self.assertEqual(guide[name][1], cards()[name].code.also)

    def test_a_guide_goes_wherever_its_solver_runs_and_its_code_guide_only_where_code_runs(self):
        name = CODE[0]
        one = replace(cards()[name], guide="Use it well.", code=replace(cards()[name].code, guide="Write code for it."))
        with patch.dict(CARDS, {name: one}), patch.object(solving, "LOCAL", True):
            with patch.object(solving, "FULLER", ()):
                self.assertEqual(inquiry.solver_bindings([name])["guides"], {name: "Use it well."}, "A desk without code")
            with patch.object(solving, "FULLER", (name,)):
                self.assertEqual(inquiry.solver_bindings([name])["guides"], {name: "Use it well. Write code for it."})
                CARDS[name] = replace(one, guide="")
                self.assertEqual(inquiry.solver_bindings([name])["guides"], {name: "Write code for it."})
            with patch.object(solving, "FULLER", ()):
                self.assertNotIn("guides", inquiry.solver_bindings([name]), "Its code guide went to a desk without code")

    def test_the_agent_is_told_the_names_from_the_cards(self):
        offered = [name for name in GENERAL if cards()[name].offered]
        named = ", ".join(offered[:-1]) + " and " + offered[-1] if len(offered) > 1 else offered[0]
        self.assertIn(named + " read one small model", inquiry.INSTRUCTIONS)
        self.assertNotIn("<<", inquiry.INSTRUCTIONS)
        self.assertIn("Work out what the model leaves out: ask it as a question of its own and put it in the model. What stays "
                      "outside must not be able to change the answer.", " ".join(inquiry.INSTRUCTIONS.split()))
        self.assertIn("bindings.guides", inquiry.INSTRUCTIONS)


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.name = GENERAL[0]
        self.enterContext(patch.dict(solving.CARDS, {self.name: replace(CARDS[self.name], hosted=False)}))

    def test_a_local_solver_is_refused_on_a_hosted_desk(self):
        claim = Claim("answer", "A question", parameters={"model": {}})
        with patch.object(solving, "LOCAL", False):
            with self.assertRaisesRegex(ValueError, f"^{self.name} runs only on a local desk or the command line. Leave it out$"):
                _validate_plan(claim, (Stage((self.name,)),))
            response = agent.run(dict(version="milfoil/v1", operation="evaluate", claims=[
                dict(id="answer", parameters=dict(model=POND), stages=[dict(solvers=[self.name])])]))
        self.assertEqual((response["ok"], response["error"]), (False, "invalid_request"))
        self.assertIn("only on a local desk or the command line", response["message"])
        with patch.object(solving, "LOCAL", True):
            _validate_plan(claim, (Stage((self.name,)),))

    def test_a_local_solver_is_not_offered_on_a_hosted_desk(self):
        with patch.object(solving, "LOCAL", False):
            self.assertNotIn(self.name, inquiry.solver_guide())
            self.assertEqual(inquiry.solver_bindings([self.name]), {})
        with patch.object(solving, "LOCAL", True):
            self.assertIn(self.name, inquiry.solver_guide())
            self.assertIn("model", inquiry.solver_bindings([self.name]))

    def test_the_command_line_runs_local_solvers_while_it_runs(self):
        self.assertFalse(solving.LOCAL)
        with patch.object(solving, "main", lambda argv: solving.LOCAL):
            self.assertTrue(main([]))
        self.assertFalse(solving.LOCAL)
        hosted = "import milfoil.hosted\nfrom formalgen import milfoil\nprint(milfoil.LOCAL)"
        run = subprocess.run([sys.executable, "-c", hosted], capture_output=True, text=True, check=True, cwd=ROOT)
        self.assertEqual(run.stdout.splitlines()[-1], "False")


class ShowsTests(unittest.TestCase):
    def evidence(self, details):
        name = next(name for name, one in CARDS.items() if one.run and not one.files)
        one = CARDS[name]
        backend = SimpleNamespace(**{one.run.__name__: lambda claim: Evidence(name, claim.id, one.kind, "supported", details)})
        claim = Claim("shown", "A claim", parameters={name: {}})
        with patch("formalgen.milfoil.import_module", return_value=backend):
            return evaluate(claim, (Stage((name,)),))["evidence"][0]

    def test_what_a_form_needs_comes_in_a_small_object(self):
        shows = {"runs": [[1, 2.5], [3, 4.5]], "limit": 3}
        self.assertEqual(self.evidence({"says": "It holds.", "shows": shows})["details"]["shows"], shows)
        self.assertEqual(self.evidence({"says": "It holds."})["status"], "supported")
        for bad in ([1, 2], "runs", {"runs": "x" * solving.SHOWS}):
            with self.subTest(type(bad).__name__):
                found = self.evidence({"says": "It holds.", "shows": bad})
                self.assertEqual((found["status"], found["details"]),
                                 ("error", {"error": "details.shows must be a JSON object of at most 256 KB"}))


class FaultTests(unittest.TestCase):
    """A solver that says what to correct answers the request. Anything else it raises is Milfoil failing on its own."""

    def evidence(self, backend):
        name = next(name for name, one in CARDS.items() if one.run and not one.files)
        stub = SimpleNamespace(**{CARDS[name].run.__name__: backend})
        with patch("formalgen.milfoil.import_module", return_value=stub):
            return evaluate(Claim("faulty", "A claim", parameters={name: {}}), (Stage((name,)),))["evidence"][0]

    def test_milfoil_names_its_own_failure_and_never_a_request_to_correct(self):
        def raising(error):
            def backend(claim):
                raise error
            return backend

        self.assertEqual(self.evidence(raising(ValueError("Supply the fluid")))["details"], {"error": "Supply the fluid"})
        for error in (AttributeError("module 'CoolProp' has no attribute 'PropsSI'"), KeyError("version"),
                      ZeroDivisionError("division by zero")):
            with self.subTest(type(error).__name__):
                self.assertEqual(self.evidence(raising(error))["details"],
                                 {"error": str(error), "fault": type(error).__name__})
        # A backend that answers outside its contract has failed too, whatever it was sent.
        self.assertEqual(self.evidence(lambda claim: "supported")["details"],
                         {"error": "Backend returned evidence outside its contract", "fault": "RuntimeError"})

    def test_a_binding_a_solver_cannot_read_is_never_milfoil_failing(self):
        # An operator that is not text at all is a binding to correct, as one Information does not know is.
        for op in ("=>", {}, []):
            target = dict(coefficients={"I(X;Y)": 1}, op=op, rhs=0)
            claim = Claim("odd", "A claim", parameters={"information": dict(variables="XY", unit="bits", assumptions=[],
                                                                          target=target)})
            with self.subTest(op=op):
                self.assertEqual(evaluate(claim, (Stage(("information",)),))["evidence"][0]["details"],
                                 {"error": "Provide information coefficients and one of ==, >=, <=."})


class FormTests(unittest.TestCase):
    def test_living_forms_keep_to_the_rule(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        run = subprocess.run([node, str(ROOT / "tests/solver_forms.mjs")], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)

    def test_the_desk_serves_only_forms_named_after_a_solver(self):
        name = next(iter(CARDS))
        with TemporaryDirectory() as folder:
            for file in (f"{name}.js", f"{name}.css", "not-a-solver.js", f"{name}.mjs", "README.md"):
                (Path(folder) / file).write_text("")
            self.assertEqual(forms(Path(folder)), {f"solvers/{name}.js": "text/javascript", f"solvers/{name}.css": "text/css"})
        loader = (ROOT / "milfoil/web/solver-forms.js").read_text()
        rule = ("The page may turn, look up, count, weigh and replay what a solver returned.",
                "It may never search, prove, draw anything new or invent.")
        self.assertTrue(all(line in loader.split("\n\n")[0] for line in rule), "The rule heads the loader")
        self.assertTrue(all(line in (ROOT / "milfoil/web/solvers/README.md").read_text() for line in ("**" + rule[0],)))

    def test_the_catalog_says_which_solvers_have_a_form(self):
        name = next(iter(inquiry.SOLVERS))
        server = self.enterContext(serve(0))
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def request(path):
            with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
                conn.request("GET", path)
                response = conn.getresponse()
                body = response.read()
                self.assertEqual(response.status, 200, body[:400])
                return json.loads(body) if response.headers.get_content_type() == "application/json" else body

        catalog = request(API + "/inquiry/catalog")
        self.assertEqual(sorted(catalog["cards"], key=lambda key: catalog["cards"][key]["order"]), list(inquiry.SOLVERS))
        for key, one in catalog["cards"].items():
            self.assertEqual(one, dict(asks=CARDS[key].asks, library=CARDS[key].library, order=CARDS[key].order,
                                       form=f"solvers/{key}.js" in ASSETS, style=f"solvers/{key}.css" in ASSETS))
        with patch.dict(ASSETS, {f"solvers/{name}.js": "text/javascript"}):
            self.assertTrue(request(API + "/inquiry/catalog")["cards"][name]["form"])
        self.assertEqual(request(API + "/catalog")["trusted"], [key for key, one in CARDS.items() if one.files])
        self.assertIn(b"export function solverForms", request("/solver-forms.js"))


# Code outside formalgen/solvers that may still name a solver. Each solver's own name is otherwise in its card only.
# The binding a card runs may name its own solver. These name one for another reason.
NAMED = {
    # Other meanings of the same word: Lean and the algebra as Milfoil's own tools, an objective, a range, a kind of figure.
    "formalgen/composition.py": {"lean"},
    "formalgen/diagram.py": {"lean"},
    "formalgen/verification.py": {"lean"},
    "formalgen/lean_static.py": {"lean", "sympy", "z3"},
    "formalgen/fields.py": {"interval"},
    "formalgen/relationship_data.py": {"interval"},
    "formalgen/phenomena/__init__.py": {"information"},
    "formalgen/preferences.py": {"information"},
    "milfoil/follow_up.py": {"information"},
    "milfoil/looking.py": {"interval"},
    "milfoil/manifest.py": {"information"},
    "milfoil/visuals.py": {"interval"},
    "milfoil/behavior/__init__.py": {"scipy"},
    "milfoil/behavior/coding.py": {"interval"},
    "milfoil/behavior/mobility.py": {"interval"},
    "milfoil/web/visual-data.js": {"interval"},
    "milfoil/web/visual-kit.js": {"interval"},
    # Code that asks particular solvers for its own checks, and the router's saved weights.
    "formalgen/equation_catalog.py": {"information", "interval", "z3"},
    "formalgen/relationships.py": {"z3"},
    "formalgen/training.py": {"z3"},
    "formalgen/world.py": {"interval", "z3"},
    "formalgen/simulation.py": {"calculix"},
    "formalgen/testing.py": {"calculix"},
    # Bindings that a card's own binding calls, or that use another solver's library.
    "formalgen/solver_information.py": {"z3"},
    "formalgen/solver_posterior.py": {"pymc"},
}
# Files that once named solvers. Here not even a word may, except in these phrases, which mean something else.
SHARED = {
    "formalgen/milfoil.py": ("information per cost",),
    "formalgen/solver_minimums.py": (),
    "formalgen/fuller_model.py": (),
    "formalgen/fuller_run.py": (),
    "formalgen/world_sources.py": (),
    "formalgen/solver_evidence.py": (),
    # An objective, and what ranks measurements.
    "milfoil/inquiry.py": ('"information", "comparison"', "information to tell", "information gain"),
    # The schema agents read names the solvers that need a trusted plan. The check itself reads the cards.
    "milfoil/agent.py": ("information example", "information per unit cost", "lean and calculix require"),
    "milfoil/__main__.py": (),
    "milfoil/workbench.py": (),
    # SymPy is a dependency of all of Milfoil, not only of its solver.
    "milfoil/experiments.py": ('"numpy", "sympy"]',),
    "milfoil/web/app.js": (),
    "milfoil/web/desk.js": ("information per cost", "information gain"),
    "milfoil/web/desk.css": (),
    "milfoil/web/reading.js": (),
    "milfoil/web/sharing.js": (),
    "milfoil/web/notebook.js": (),
    "milfoil/web/solver-forms.js": (),
    # The claim's thread and the rule it works out, which any solver may return.
    "milfoil/web/thread.js": (),
    "milfoil/web/thread.css": (),
    "milfoil/web/rule.js": (),
    "milfoil/web/rerun.js": (),
    "milfoil/web/writes.js": (),
    "milfoil/portable.py": (),
}


class NameTests(unittest.TestCase):
    def test_nothing_outside_the_cards_names_a_solver(self):
        names = list(cards())
        either = "|".join(map(re.escape, names))
        quoted = re.compile(rf"""(["'`])({either})\1""")
        key = re.compile(rf"(?<![\w.$-])({either})\s*:(?!:)")
        words = re.compile("(?<![\\w-])(" + "|".join(map(re.escape, names + [one.library for one in cards().values()])) + ")(?![\\w-])",
                           re.IGNORECASE)
        own = {}
        for name, one in cards().items():
            for solve in (one.run, one.model):
                if solve:
                    own.setdefault(solve.__module__.replace(".", "/") + ".py", set()).add(name)
        found = {}
        for path in sorted(path for package in ("formalgen", "milfoil", "kernelplan") for suffix in ("py", "js", "css", "html")
                           for path in (ROOT / package).rglob(f"*.{suffix}")):
            relative = path.relative_to(ROOT).as_posix()
            if relative.startswith(("formalgen/solvers/", "milfoil/web/solvers/")) or "__pycache__" in relative:
                continue
            text = path.read_text()
            if relative in SHARED:
                named = {match.group(1).lower() for line in text.splitlines()
                         if not any(phrase in line.lower() for phrase in SHARED[relative]) for match in words.finditer(line)}
            else:
                named = {match.group(2) for match in quoted.finditer(text)}
                if path.suffix == ".js":
                    named |= {match.group(1) for match in key.finditer(text)}
                named -= NAMED.get(relative, set()) | own.get(relative, set())
            if named:
                found[relative] = sorted(named)
        self.assertEqual(found, {}, "Name a solver in its card, or say in NAMED or SHARED why this file may")
        self.assertTrue(all((ROOT / file).is_file() for file in [*NAMED, *SHARED]), "The lists name only files that exist")


if __name__ == "__main__":
    unittest.main()
